"""Weighs what a marker word in a table name claims against the columns of the table."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from functools import cached_property

from dbt_dataset_gen.inference.code_values import KNOWN_CODES
from dbt_dataset_gen.inference.history import infer_history
from dbt_dataset_gen.inference.lines import counts_lines
from dbt_dataset_gen.inference.lookups import LookupColumns, describes_one, find_lookup
from dbt_dataset_gen.inference.markers import EVENT_WORDS, LIST_WORDS, Marker, TableRole
from dbt_dataset_gen.inference.names import TableName, singular
from dbt_dataset_gen.inference.vocabulary import LIFECYCLES
from dbt_dataset_gen.inference.words import is_id, normalize
from dbt_dataset_gen.manifest import SourceTable
from dbt_dataset_gen.types import Family, SqlType

R = TableRole
_DATES = frozenset({Family.DATE, Family.TIMESTAMP})
_NUMBERS = frozenset({Family.INT, Family.DECIMAL, Family.FLOAT})
_PERIODS = frozenset({"date", "day", "week", "month", "quarter", "year", "period"})
_MEASURES = frozenset({"rate", "amount", "balance", "price", "value"})
_AUDIT = frozenset({"load", "loaded", *LIFECYCLES[1]})
_LINES = ("line", "line_number", "line_item", "line_sequence", "item_number", "sequence_number")
_PAIR = 2


@dataclass(frozen=True)
class Subject:
    """A table to classify, with its name in parts."""

    table: SourceTable
    name: TableName
    types: Mapping[str, SqlType]

    @cached_property
    def names(self) -> dict[str, str]:
        """The columns by normalized name."""
        return {normalize(c.name): c.name for c in self.table.columns}

    @property
    def is_event(self) -> bool:
        """Whether the name of the table is something that happens once."""
        return self.name.core[-1] in EVENT_WORDS

    def own_id(self) -> str | None:
        """Return the id named after the whole table, like `page_view_id` in `page_view`."""
        whole = "_".join(self.name.words)
        return next((c for n, c in self.names.items() if n == f"{whole}_id"), None)

    @cached_property
    def id_stems(self) -> frozenset[str]:
        """What the ids and numbers of the table are of: `gl_acct` for `GL_ACCT_ID`."""
        return frozenset(
            "_".join(singular(w) for w in n.split("_")[:-1])
            for n in self.names
            if n.endswith(("_id", "_key", "_number"))
        )

    def identifies(self, thing: TableName) -> bool:
        """Return whether a column holds the id or the number of `thing`."""
        return "_".join(thing.core) in self.id_stems


@dataclass(frozen=True)
class Claim:
    """A role that a table may have: the word that says so, and the table it would derive from."""

    subject: Subject
    role: TableRole
    word: str | None
    marker: Marker
    base: Subject | None


@dataclass(frozen=True)
class Verdict:
    """Whether the columns bear out a claim, and the evidence."""

    holds: bool
    evidence: tuple[str, ...]
    lookup: LookupColumns | None = None


def weigh(claim: Claim) -> Verdict:
    """Return whether the columns allow the claimed role, and prove it if its word is vague."""
    verdict = _WEIGH[claim.role](claim)
    said = () if claim.word is None else (f"{claim.word} marks one",)
    if claim.role == R.HISTORY and verdict.holds and len(verdict.evidence) > 0:
        said = ()  # The columns say enough.
    return Verdict(verdict.holds, (*said, *verdict.evidence), verdict.lookup)


def _copy(claim: Claim) -> Verdict:
    subject, base = claim.subject, claim.base
    thing = " ".join(subject.name.core)
    if base is None:
        return Verdict(claim.marker.clear, (f"there is no other table of {thing}",))
    shared = len(subject.names.keys() & base.names.keys())
    evidence = f"shares {shared} of {len(subject.names)} columns with {base.table.key}"
    if subject.table.is_view:
        evidence += "; the catalog says it is a view"
    own = subject.own_id()
    if not claim.marker.clear and own is not None and own not in base.names.values():
        return Verdict(holds=False, evidence=(evidence, f"{own} is its own id"))
    return Verdict(2 * shared >= min(len(subject.names), len(base.names)) > 0, (evidence,))


def _history(claim: Claim) -> Verdict:
    subject = claim.subject
    found = infer_history(subject.table, subject.types)
    if found is not None and not found.rejected:
        return Verdict(holds=True, evidence=found.evidence)
    if claim.marker.clear:
        return Verdict(holds=True, evidence=())
    if claim.base is not None and subject.identifies(claim.base.name):
        return Verdict(holds=True, evidence=(f"it has the id of {claim.base.table.key}",))
    if found is not None:
        return Verdict(holds=False, evidence=found.evidence)
    why = "it has no dates of validity, and no id of a table that it could be about"
    return Verdict(holds=False, evidence=(why,))


def _periodic(claim: Claim) -> Verdict:
    subject = claim.subject
    if subject.is_event:
        return Verdict(holds=False, evidence=(f"a {subject.name.core[-1]} happens only once",))
    dates = [
        c
        for n, c in subject.names.items()
        if subject.types[c].family in _DATES or not _PERIODS.isdisjoint(n.split("_"))
    ]
    if len(dates) == 0:
        return Verdict(holds=False, evidence=("no column holds a date or a period",))
    return Verdict(holds=True, evidence=(f"{dates[0]} tells when",))


def _bridge(claim: Claim) -> Verdict:
    subject = claim.subject
    core, whole = "_".join(subject.name.core), "_".join(subject.name.words)
    ids: list[str] = []
    for name, column in subject.names.items():
        stem, _, last = name.rpartition("_")
        is_own = whole.endswith(stem) and not core.endswith(stem)
        if last in {"id", "key", "number"} and len(stem) > 0 and not is_own:
            ids.append(column)
    if len(ids) < _PAIR:
        return Verdict(holds=False, evidence=("it has no ids of two other tables",))
    return Verdict(holds=True, evidence=(f"joins {' and '.join(ids[:_PAIR])}",))


def _detail(claim: Claim) -> Verdict:
    subject = claim.subject
    line = next((c for n, c in subject.names.items() if n.endswith(_LINES)), None)
    others = [c.name for c in subject.table.columns if is_id(c.name)]
    if line is None:
        line = next(
            (
                c.name
                for c in subject.table.columns
                if counts_lines(c.name, subject.types[c.name])
                and (not is_id(c.name) or len(others) > 1)
            ),
            None,
        )
    if line is not None:
        return Verdict(holds=True, evidence=(f"{line} counts the lines",))
    if claim.base is not None and subject.identifies(claim.base.name):
        return Verdict(holds=True, evidence=(f"it has the id of {claim.base.table.key}",))
    return Verdict(holds=False, evidence=("it has no line number and no id of a parent table",))


def _aggregate(claim: Claim) -> Verdict:
    subject = claim.subject
    numbers = [c for c, t in subject.types.items() if t.family in _NUMBERS and not is_id(c)]
    if len(numbers) == 0:
        return Verdict(holds=False, evidence=("no column holds a total",))
    if not claim.marker.clear and claim.base is None:
        return Verdict(holds=False, evidence=("there is no table that it adds up",))
    return Verdict(holds=True, evidence=())


def _lookup(claim: Claim) -> Verdict:
    subject = claim.subject
    sure = claim.marker.clear
    found = find_lookup(subject.name, subject.table, subject.types, any_key=sure)
    if found is None:
        return Verdict(holds=False, evidence=("no column identifies a code",))
    key = " and ".join([*([found.kind] if found.kind is not None else []), found.keys[0]])
    evidence = (f"one row per {key}", *(f"{n} describes it" for n in found.labels))
    against = None if sure else _against_lookup(claim, found)
    if claim.base is not None and is_id(found.keys[0]):
        against = f"{claim.base.table.key} has a row for each {found.keys[0]}"
    if against is not None:
        return Verdict(holds=False, evidence=(*evidence, against))
    return Verdict(holds=True, evidence=evidence, lookup=found)


def _against_lookup(claim: Claim, found: LookupColumns) -> str | None:
    """Return why a table that only may be a lookup is none."""
    subject = claim.subject
    other = describes_one(found, subject.table)
    dated = [
        n
        for n, c in subject.names.items()
        if subject.types[c].family in _DATES and _AUDIT.isdisjoint(n.split("_"))
    ]
    measured = any(n.rsplit("_", maxsplit=1)[-1] in _MEASURES for n in subject.names)
    known = "_".join(subject.name.core) in KNOWN_CODES
    if other is not None:
        return f"{other} says that a row is about something else"
    if len(dated) > 0 and measured:
        return f"{dated[0]} dates a measure"
    if len(found.labels) == 0 and not (known and claim.word is not None):
        return "no column describes the code"
    if claim.word is None and subject.name.core[-1] not in LIST_WORDS and is_id(found.keys[0]):
        return "it has an id instead of a code"
    return None


_WEIGH: dict[TableRole, Callable[[Claim], Verdict]] = {
    R.COPY: _copy,
    R.HISTORY: _history,
    R.PERIODIC: _periodic,
    R.BRIDGE: _bridge,
    R.DETAIL: _detail,
    R.AGGREGATE: _aggregate,
    R.LOOKUP: _lookup,
}
