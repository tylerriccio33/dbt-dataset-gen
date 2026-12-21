"""Finds tables that derive from another by their columns, when no word in the name says so.

`acct_curr`, `crm_acct` or `ACCT_FINAL` may hold the rows of `acct`. Such a table has the id of
its base and some rare columns of it. Rare columns are those that few tables have. The columns
it adds give the role. Audit columns alone make a copy, and a period column makes it periodic.
A table of fewer columns is still a copy. The score, the weighed share of the smaller table that
both have, ranks the candidates. Two tables may each fit as the base of the other. Then the one
that best stands for the thing is the base, every time.
"""

import math
from collections import Counter
from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass

from dbt_dataset_gen.decisions import Decision
from dbt_dataset_gen.inference.evidence import Subject
from dbt_dataset_gen.inference.history import LOADS, find_versions
from dbt_dataset_gen.inference.markers import TableRole
from dbt_dataset_gen.inference.names import singular
from dbt_dataset_gen.inference.vocabulary import LIFECYCLES, PERIOD_WORDS
from dbt_dataset_gen.types import Family, SqlType

R = TableRole
# Columns that both tables have, other than ids and generic ones like `name`.
_LEAST_RARE = 1
_LEAST_SHARED = 2
# Columns that a table has besides audit ones. Fewer tell nothing.
_LEAST_COLUMNS = 3
_GENERIC_WEIGHT = 0.2
_SHOWN = 3
_AUDIT_WORDS = frozenset({
    *LOADS, *LIFECYCLES[1], "etl", "batch", "dw", "dwh", "edw", "ingest", "ingested", "ingestion",
    "extract", "extracted", "processed", "job", "hash", "checksum", "md5", "audit", "lineage",
})  # fmt: skip
_AUDIT_STARTS = ("source_sys", "record_source", "row_hash")
# Columns that many unrelated tables have.
_GENERIC = frozenset({
    "id", "name", "description", "code", "type", "type_code", "status", "status_code", "comment",
    "note", "notes", "remark", "value", "amount", "date", "text", "category", "category_code",
    "flag", "active_flag", "is_active", "deleted_flag", "key", "number", "sequence", "version",
    "currency_code", "country_code", "start_date", "end_date", "effective_date", "email",
    "phone", "phone_number", "first_name", "last_name", "full_name", "short_name", "long_name",
})  # fmt: skip
_TEXT = frozenset({Family.STRING})
_NUMBERS = frozenset({Family.INT, Family.DECIMAL, Family.FLOAT})
_DATES = frozenset({Family.DATE, Family.TIMESTAMP})
_IDS = ("_id", "_key")


@dataclass(frozen=True)
class Likeness:
    """How a table compares with a possible base, by normalized column names.

    `grain` is the id of the base. Both tables have the `shared` columns, and `rare` are those of
    them that tell most. The table adds `extra` columns, besides audit ones, and lacks `missing`
    ones. `role` is what that makes it, and `obstacle` why it is none.
    """

    subject: Subject
    base: Subject
    score: float
    grain: str | None
    shared: tuple[str, ...]
    rare: tuple[str, ...]
    extra: tuple[str, ...]
    missing: tuple[str, ...]
    role: TableRole
    obstacle: str | None

    @property
    def uid(self) -> str:
        """The id of the table that may derive from the base."""
        return self.subject.table.unique_id

    @property
    def base_uid(self) -> str:
        """The id of the base."""
        return self.base.table.unique_id

    def evidence(self) -> tuple[str, ...]:
        """Return the score and the columns that decide, as the report says them."""
        mine = _columns(self.subject)
        found = [
            f"shares {len(self.shared)} of {len(mine)} columns with {self.base.table.key}",
            f"score {self.score:.2f}",
        ]
        if self.grain is not None and self.grain in self.shared:
            found.append(f"{self.subject.names[self.grain]} is the id of {self.base.table.key}")
        if len(self.rare) > 0:
            found.append(f"rare columns {_listed(self.subject, self.rare[:_SHOWN])}")
        return tuple(found)

    def outcome(self) -> tuple[str, ...]:
        """Return what the columns besides those of the base make of the table."""
        if self.role == R.PERIODIC:
            return (f"{_listed(self.subject, self.extra)} tells the period",)
        if self.role == R.HISTORY:
            return ("its other columns version the rows",)
        if len(self.missing) > 0:
            return (f"it lacks {_listed(self.base, self.missing)}, so it copies fewer columns",)
        return ("it adds no columns but audit ones",)


@dataclass(frozen=True)
class Alike:
    """The base found for each table by its columns, and the candidates that lost, by table."""

    found: Mapping[str, Likeness]
    rejected: Mapping[str, tuple[Decision, ...]]


def find_alike(
    subjects: Sequence[Subject],
    fillable: Mapping[str, TableRole],
    bases: Collection[str],
    counts: Mapping[str, int],
) -> Alike:
    """Return the base of each `fillable` table among the `bases`, if columns show one.

    `fillable` holds the role that the name gives each table that may get a base. A table that
    becomes derived is no base, and a base derives from nothing, so no chain forms. `counts`
    holds the rows that the user asked for, which make a better base.
    """
    weights = _weights(subjects)
    ranks = {s.table.unique_id: i for i, s in enumerate(sorted(subjects, key=_uid))}
    candidates = [
        likeness
        for subject in subjects
        if _uid(subject) in fillable
        for base in subjects
        if _uid(base) in bases and base is not subject
        if (likeness := compare(subject, base, weights, fillable[_uid(subject)])) is not None
    ]

    def order(likeness: Likeness) -> tuple[bool, float, tuple[object, ...], int]:
        return (
            likeness.obstacle is not None,
            -likeness.score,
            _preference(likeness.base, counts, ranks),
            ranks[likeness.uid],
        )

    found: dict[str, Likeness] = {}
    rejected: dict[str, list[Decision]] = {}
    for likeness in sorted(candidates, key=order):
        why = likeness.obstacle
        why = _taken(likeness, found, counts, ranks) if why is None else why
        if why is None:
            found[likeness.uid] = likeness
            continue
        decision = Decision(
            likeness.subject.table.key,
            None,
            f"not derived from {likeness.base.table.key}",
            (*likeness.evidence(), why),
            rejected=True,
        )
        rejected.setdefault(likeness.uid, []).append(decision)
    return Alike(found, {uid: tuple(found) for uid, found in rejected.items()})


def _uid(subject: Subject) -> str:
    return subject.table.unique_id


def _taken(
    likeness: Likeness,
    found: Mapping[str, Likeness],
    counts: Mapping[str, int],
    ranks: Mapping[str, int],
) -> str | None:
    """Return why a table that fits its base still cannot derive from it, if it cannot."""
    uid, base = likeness.uid, likeness.base_uid
    if uid in found:
        return f"{found[uid].base.table.key} fits better"
    child = next((f for f in found.values() if f.base_uid == uid), None)
    if child is not None and child.uid == base:
        why = _better(likeness.subject, likeness.base, counts, ranks)
        return f"{likeness.subject.table.key} is the better base: {why}"
    if child is not None:
        return f"it is the base of {child.subject.table.key}"
    return None


def compare(
    subject: Subject, base: Subject, weights: Mapping[str, float], named: TableRole
) -> Likeness | None:
    """Return how `subject` compares with `base`, or None if they have too little in common.

    `named` is the role that the name gives `subject`.
    """
    mine, theirs = _columns(subject), _columns(base)
    shared = tuple(n for n in mine if n in theirs and _compatible(subject, base, n))
    grain, _ = _grain(base)
    smaller = mine if len(mine) <= len(theirs) else theirs
    score = _weight(shared, weights) / max(_weight(smaller, weights), 1e-9)
    has_grain = grain is not None and grain in shared
    if not has_grain and (len(shared) < _LEAST_SHARED or 2 * len(shared) < len(smaller)):
        return None
    # Ids join tables of all kinds, so only other columns tell that one copies another.
    rare = tuple(
        sorted((n for n in shared if n not in _GENERIC and not _is_id(n)), key=weights.__getitem__)
    )
    own = subject.own_id()
    extra = tuple(n for n in mine if n not in shared and subject.names[n] != own)
    missing = tuple(n for n in theirs if n not in shared)
    role, obstacle = _role(subject, base, extra, named)
    blocked = _obstacle(subject, base, grain, shared, rare)
    obstacle = obstacle if blocked is None else blocked
    return Likeness(subject, base, score, grain, shared, rare[::-1], extra, missing, role, obstacle)


def _obstacle(
    subject: Subject,
    base: Subject,
    grain: str | None,
    shared: Sequence[str],
    rare: Sequence[str],
) -> str | None:
    """Return why the columns that two tables share prove nothing, if they prove nothing."""
    if grain is None:
        return f"{base.table.key} has no id of its own"
    if grain not in shared:
        return f"it lacks {base.names[grain]}, the id of {base.table.key}"
    if len(_columns(subject)) < _LEAST_COLUMNS:
        return "it has too few columns to tell"
    if len(rare) < _LEAST_RARE:
        return "it shares no rare column besides ids"
    return None


def _role(
    subject: Subject, base: Subject, extra: Sequence[str], named: TableRole
) -> tuple[TableRole, str | None]:
    """Return the role that the columns besides those of the base make, or why there is none.

    A history by its columns stays one, and its versions are no columns of its own.
    """
    if named == R.HISTORY:
        found = find_versions(subject.table, subject.types)
        versions = {*found.starts, *found.ends, *found.loads, *found.flags, *found.counters}
        rest = [n for n in extra if subject.names[n] not in versions]
        return R.HISTORY, None if len(rest) == 0 else _own(subject, rest)
    if len(extra) == 0:
        return R.COPY, None
    periods = [n for n in extra if _is_period(n, subject.types[subject.names[n]])]
    if len(periods) == 1 and len(extra) == 1:
        event = next((s for s in (subject, base) if s.is_event), None)
        if event is not None:
            return R.PERIODIC, f"a {event.name.core[-1]} happens only once"
        return R.PERIODIC, None
    return R.COPY, _own(subject, extra)


def _own(subject: Subject, extra: Sequence[str]) -> str:
    more = "" if len(extra) <= _SHOWN else f" and {len(extra) - _SHOWN} more"
    return f"it has columns of its own: {_listed(subject, extra[:_SHOWN])}{more}"


def _is_period(name: str, sql_type: SqlType) -> bool:
    """Return whether a column added to the columns of a thing holds the period of a row."""
    words = set(name.split("_"))
    strong = not PERIOD_WORDS.isdisjoint(words) or "as_of" in name
    return strong and (sql_type.family in _DATES or not words.isdisjoint({"date", "period"}))


def _columns(subject: Subject) -> tuple[str, ...]:
    """Return the normalized names of the columns that are no audit columns."""
    return tuple(n for n in subject.names if not is_audit(n))


def is_audit(name: str) -> bool:
    """Return whether a normalized name tells when or how a load wrote a row: `load_dt`."""
    return name.startswith(_AUDIT_STARTS) or not _AUDIT_WORDS.isdisjoint(name.split("_"))


def _grain(subject: Subject) -> tuple[str | None, bool]:
    """Return the id that names the table, or else its declared key, or else a bare id.

    Also return whether the name of the table names the id.
    """
    core, words = subject.name.core, subject.name.words
    keyed = {c.name for c in subject.table.columns if c.unique or c.primary_key}
    ids = [n for n in subject.names if _is_id(n)]
    for name in ids:
        stem = tuple(singular(w) for w in name.split("_")[:-1])
        if len(stem) > 0 and stem in {core[-len(stem) :], words[-len(stem) :]}:
            return name, True
    found = next((n for n in ids if subject.names[n] in keyed), "id" if "id" in ids else None)
    return found, False


def _is_id(name: str) -> bool:
    return name.endswith(_IDS) or name == "id"


def _compatible(subject: Subject, base: Subject, name: str) -> bool:
    """Return whether two columns of the same name hold the same kind of values."""
    ours = subject.types[subject.names[name]].family
    theirs = base.types[base.names[name]].family
    pair = {ours, theirs}
    return (
        len(pair) == 1 or not _TEXT.isdisjoint(pair) or any(pair <= g for g in (_NUMBERS, _DATES))
    )


def _weights(subjects: Sequence[Subject]) -> dict[str, float]:
    """Return how much each name tells: more if fewer tables have it, and less if it is generic."""
    found = Counter(n for s in subjects for n in set(_columns(s)))
    total = len(subjects)
    return {
        name: math.log(1 + total / count) * (_GENERIC_WEIGHT if name in _GENERIC else 1)
        for name, count in found.items()
    }


def _weight(names: Iterable[str], weights: Mapping[str, float]) -> float:
    return sum(weights[n] for n in names)


def _preference(
    subject: Subject, counts: Mapping[str, int], ranks: Mapping[str, int]
) -> tuple[object, ...]:
    """Return the sort key that puts the table that best stands for the thing first."""
    _, named = _grain(subject)
    return (
        not named,
        len(subject.name.kinds) > 0,
        -counts.get(_uid(subject), 0),
        -len(_columns(subject)),
        len(subject.name.words),
        ranks[_uid(subject)],
    )


_REASONS = (
    "its id is named after it",
    "no word in its name marks it",
    "it has more rows",
    "it has more columns",
    "its name is shorter",
    "it comes first by name",
)


def _better(
    first: Subject, second: Subject, counts: Mapping[str, int], ranks: Mapping[str, int]
) -> str:
    """Return why `first` stands for the thing better than `second`."""
    pairs = zip(_preference(first, counts, ranks), _preference(second, counts, ranks), strict=True)
    return next(why for why, (a, b) in zip(_REASONS, pairs, strict=True) if a != b)


def _listed(subject: Subject, names: Iterable[str]) -> str:
    return ", ".join(subject.names[n] for n in names)
