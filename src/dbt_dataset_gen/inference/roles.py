"""Decides what one row of each table is, and which table it derives from."""

from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace

from dbt_dataset_gen.decisions import Decision
from dbt_dataset_gen.errors import ManifestError
from dbt_dataset_gen.inference.code_values import KNOWN_CODES
from dbt_dataset_gen.inference.codes import key_stem
from dbt_dataset_gen.inference.evidence import Claim, Subject, Verdict, weigh
from dbt_dataset_gen.inference.history import infer_history
from dbt_dataset_gen.inference.lookups import LookupColumns, find_lookup
from dbt_dataset_gen.inference.markers import (
    DERIVED,
    LIST_WORDS,
    REPEATING,
    Marker,
    TableRole,
    noun,
)
from dbt_dataset_gen.inference.names import Part, TableName, parse_name, singular
from dbt_dataset_gen.inference.similarity import find_alike
from dbt_dataset_gen.inference.words import is_code, is_id, normalize
from dbt_dataset_gen.manifest import SourceTable
from dbt_dataset_gen.meta import TableMeta
from dbt_dataset_gen.types import SqlType

R = TableRole
# Which word decides if a name has several, like `acct_bal_dly_hist` or `txn_dtl_smry`.
_ORDER = (R.PERIODIC, R.HISTORY, R.BRIDGE, R.AGGREGATE, R.DETAIL, R.LOOKUP)
# Things with many rows of their own, although they also have codes.
_THINGS = frozenset({"product"})
# Roles of tables that hold the things themselves.
_THINGS_ROLES = frozenset({R.ENTITY, R.EVENT})
# Roles whose base can be told from the ids that the table holds.
_BY_ID = frozenset({R.PERIODIC, R.DETAIL})


@dataclass(frozen=True)
class TableKind:
    """What one row of a table is, and where the conclusion comes from.

    `entity` is the thing that the table is about, as words. `base` is the table that it derives
    from, if that is among the sources. `is_given` tells that the meta says so. `periods` holds
    what the name says of a periodic table, like `day`.
    """

    role: TableRole
    name: TableName
    entity: tuple[str, ...]
    base: str | None = None
    lookup: LookupColumns | None = None
    periods: frozenset[str] = frozenset()
    decisions: tuple[Decision, ...] = ()
    is_given: bool = False

    @property
    def is_derived(self) -> bool:
        """Whether the thing that the table is about has rows of its own elsewhere."""
        return self.role in DERIVED


@dataclass(frozen=True)
class Roles:
    """The kind of every table by id. No table is, directly or not, its own base."""

    kinds: Mapping[str, TableKind]

    def grain(self, uid: str) -> TableRole:
        """Return what one row is, where a copy has the rows of its base."""
        kind = self.kinds[uid]
        if kind.role == R.COPY:
            return R.ENTITY if kind.base is None else self.grain(kind.base)
        return kind.role

    def repeats_things(self, uid: str) -> bool:
        """Return whether a table has several rows for the same thing."""
        return self.grain(uid) in REPEATING

    def names_id(self, uid: str, column: str) -> bool:
        """Return whether the table is about what an id names, like `fact_txn` and `txn_id`.

        A bare `id` names the table that it is in.
        """
        stem = key_stem(column)
        if stem is None or len(stem) == 0:
            return stem is not None
        words = tuple(singular(w) for w in stem.split("_"))
        kind = self.kinds[uid]
        return any(name[-len(words) :] == words for name in (kind.entity, kind.name.words))

    def numbers_rows(self, uid: str, column: str) -> bool:
        """Return whether an id is of the rows and not of the thing: `acct_hist_id`."""
        stem, kind = key_stem(column), self.kinds[uid]
        if stem is None or len(stem) == 0:
            return stem is not None and self.grain(uid) != R.HISTORY
        words = tuple(singular(w) for w in stem.split("_"))
        return (
            kind.name.words[-len(words) :] == words
            and kind.entity[-len(words) :] != words
            and kind.name.stop < len(kind.name.words)
        )


def infer_roles(
    tables: Mapping[str, SourceTable],
    types: Mapping[str, Mapping[str, SqlType]],
    counts: Mapping[str, int] | None = None,
) -> Roles:
    """Return the kind of every table, from its meta, its name and its columns in that order.

    Columns that two tables share give a base to a table that the rest leaves without one.
    `counts` holds the rows that the user asked for: a larger table makes a better base.
    """
    subjects = [Subject(t, parse_name(t.name), types[uid]) for uid, t in tables.items()]
    kinds = {s.table.unique_id: _classify(s, subjects) for s in subjects}
    given: Mapping[str, int] = {} if counts is None else counts
    return Roles(
        _without_cycles(_with_sources(subjects, _with_alike(subjects, kinds, given), given))
    )


def _with_sources(
    subjects: Sequence[Subject], kinds: Mapping[str, TableKind], counts: Mapping[str, int]
) -> dict[str, TableKind]:
    """Return the kinds, with a base for each aggregate that its name does not tell.

    It is the table with the most rows that has every id and code of the aggregate. A table of
    things is the group, not the base. An event or detail that its totals name is the base.
    """
    found = dict(kinds)
    for subject in subjects:
        uid, kind = subject.table.unique_id, kinds[subject.table.unique_id]
        if kind.role != R.AGGREGATE or kind.is_given:
            continue
        if kind.base is not None and kinds[kind.base].role in {R.EVENT, R.DETAIL}:
            continue
        keys = {
            normalize(c.name) for c in subject.table.columns if is_id(c.name) or is_code(c.name)
        }
        options = [
            s
            for s in subjects
            if s is not subject
            and len(keys) > 0
            and kinds[s.table.unique_id].role not in {R.AGGREGATE, R.LOOKUP}
            and kinds[s.table.unique_id].base != uid
            and keys <= set(s.names)
        ]
        stems = {
            w
            for c in subject.table.columns
            if not (is_id(c.name) or is_code(c.name))
            for w in normalize(c.name).split("_")
        }
        if kind.base is not None:
            options = [
                s
                for s in options
                if kinds[s.table.unique_id].role in {R.EVENT, R.DETAIL}
                and not stems.isdisjoint(kinds[s.table.unique_id].entity)
            ]
        if len(options) == 0:
            continue
        base = max(options, key=lambda s: _bigger(s, kinds, counts))
        why = f"{base.table.key} has {', '.join(sorted(keys))}, and its name is in the totals"
        if kind.base is None:
            why = f"no table is named for it, and {base.table.key} has {', '.join(sorted(keys))}"
        decision = Decision(
            subject.table.key, None, f"aggregate, based on {base.table.key}", (why,)
        )
        kept = tuple(
            d for d in kind.decisions if not d.conclusion.startswith("aggregate, based on")
        )
        found[uid] = replace(kind, base=base.table.unique_id, decisions=(*kept, decision))
    return found


def _bigger(
    subject: Subject, kinds: Mapping[str, TableKind], counts: Mapping[str, int]
) -> tuple[int, bool]:
    """Return the sort key that puts the table with the most rows last."""
    uid = subject.table.unique_id
    return counts.get(uid, 0), kinds[uid].role in {R.EVENT, R.DETAIL}


def _with_alike(
    subjects: Sequence[Subject], kinds: Mapping[str, TableKind], counts: Mapping[str, int]
) -> dict[str, TableKind]:
    """Return the kinds, with a base for the tables whose columns show one."""
    free = {s.table.unique_id for s in subjects if s.table.meta == TableMeta()}
    fillable = {uid: k.role for uid, k in kinds.items() if uid in free and _is_fillable(k)}
    bases = {uid for uid, k in kinds.items() if uid in free and k.role in _THINGS_ROLES}
    alike = find_alike(subjects, fillable, bases, counts)
    found: dict[str, TableKind] = {}
    for uid, kind in kinds.items():
        lost = alike.rejected.get(uid, ())
        likeness = alike.found.get(uid)
        if likeness is None:
            found[uid] = replace(kind, decisions=(*kind.decisions, *lost))
            continue
        base = likeness.base.table
        decision = Decision(
            likeness.subject.table.key,
            None,
            f"{likeness.role}, based on {base.key}",
            (*likeness.evidence(), *likeness.outcome()),
        )
        kept = tuple(d for d in kind.decisions if d.rejected)
        entity = kinds[base.unique_id].entity if likeness.role == R.COPY else kind.entity
        found[uid] = TableKind(
            likeness.role,
            kind.name,
            entity,
            base=base.unique_id,
            decisions=(*kept, *lost, decision),
        )
    return found


def _is_fillable(kind: TableKind) -> bool:
    """Return whether the name leaves a table plain, or a history by its columns without a base."""
    if kind.base is not None:
        return False
    said = {p.marker.role for p in kind.name.parts if not p.is_version}
    decor = any(p.marker.decor for p in kind.name.parts)
    if kind.role == R.HISTORY:
        return R.HISTORY not in said
    return kind.role in _THINGS_ROLES and not decor


def _classify(subject: Subject, subjects: Sequence[Subject]) -> TableKind:
    meta = subject.table.meta
    if meta.role is not None or meta.base is not None:
        return _declared(subject, subjects)
    rejected: list[Decision] = []
    refuted: set[Part] = set()
    for claim in _claims(subject, subjects):
        verdict = weigh(claim)
        if verdict.holds:
            return _kind(claim, verdict, rejected)
        rejected.append(_rejection(claim, verdict))
        if claim.word is not None and not claim.marker.clear:
            refuted |= {p for p in subject.name.parts if p.marker.role == claim.role}
    return _plain(subject, rejected, refuted)


def _kind(claim: Claim, verdict: Verdict, rejected: Sequence[Decision]) -> TableKind:
    subject, base = claim.subject, claim.base if claim.role in DERIVED else None
    where = "" if base is None else f", based on {base.table.key}"
    decision = Decision(subject.table.key, None, f"{claim.role}{where}", verdict.evidence)
    return TableKind(
        role=claim.role,
        name=subject.name,
        entity=subject.name.core,
        base=None if base is None else base.table.unique_id,
        lookup=verdict.lookup,
        periods=frozenset(p.kind for p in subject.name.parts if p.marker.role == R.PERIODIC),
        decisions=(*rejected, decision),
    )


def _rejection(claim: Claim, verdict: Verdict) -> Decision:
    table = claim.subject.table.key
    return Decision(table, None, f"not {noun(claim.role)}", verdict.evidence, rejected=True)


def _plain(subject: Subject, rejected: Sequence[Decision], refuted: set[Part]) -> TableKind:
    """Return the kind of a table that holds the things themselves."""
    name = subject.name
    # A layer in front or a version says nothing about the thing, even without another table.
    entity = name.entity(
        frozenset(
            p
            for p in refuted
            if not p.marker.clear and not p.is_version and (p.marker.layer is None or p.index > 0)
        )
    )
    word = next((p for p in name.parts if p.marker.kind in {"fact", "log"}), None)
    role, why = R.ENTITY, None
    if word is not None:
        role, why = R.EVENT, f"{word.word} marks one"
    elif subject.is_event:
        role, why = R.EVENT, f"a {name.core[-1]} happens only once"
    else:
        word = next((p for p in name.parts if p.word in {"dim", "mstr", "mst", "master"}), None)
        why = None if word is None else f"{word.word} marks one"
    if why is not None:
        rejected = [*rejected, Decision(subject.table.key, None, role, (why,))]
    return TableKind(role, name, entity, decisions=tuple(rejected))


def _declared(subject: Subject, subjects: Sequence[Subject]) -> TableKind:
    """Return the kind that the meta of the table gives, with the rest read from its name."""
    table, meta = subject.table, subject.table.meta
    if meta.role == "none":
        decision = Decision(table.key, None, R.ENTITY, ("its meta turns the roles off",))
        return TableKind(R.ENTITY, subject.name, subject.name.words, decisions=(decision,))
    role = _named_role(subject) if meta.role is None else TableRole(meta.role)
    base = next((s for s in subjects if s.table.key == meta.base), None)
    evidence = ["its meta says so"]
    if meta.base is None and role in DERIVED:
        base = _find_base(subject, role, subjects)
    elif meta.base is not None and base is None:
        evidence.append(f"{meta.base} is not selected")
    lookup = None
    if role == R.LOOKUP:
        lookup = find_lookup(subject.name, table, subject.types, any_key=True)
    claim = Claim(subject, role, None, Marker(role, role), base)
    kind = _kind(claim, Verdict(holds=True, evidence=tuple(evidence), lookup=lookup), [])
    return replace(kind, is_given=meta.base is not None)


def _named_role(subject: Subject) -> TableRole:
    """Return the role for a table whose meta gives only a base."""
    said = {p.marker.role for p in subject.name.parts}
    return next((r for r in _ORDER if r in said and r in DERIVED), R.COPY)


def _claims(subject: Subject, subjects: Sequence[Subject]) -> Iterator[Claim]:
    """Yield what the table may be, the most likely first."""
    parts, core = subject.name.parts, subject.name.core
    is_list = core[-1] in LIST_WORDS or ("_".join(core) in KNOWN_CODES and core[-1] not in _THINGS)
    copies = [p for p in parts if p.marker.role == R.COPY]
    original = _find_original(subject, subjects) if len(copies) > 0 else None
    if original is not None:
        yield _claim(subject, _clearest(copies), original)
    for role in _ORDER:
        words = [p for p in parts if p.marker.role == role]
        if len(words) > 0:
            base = None
            if role in DERIVED:
                base = _find_base(subject, role, subjects)
            elif not is_list:
                base = _find_things(subject, subjects)
            yield _claim(subject, _clearest(words), base)
    if is_list:
        yield Claim(subject, R.LOOKUP, None, Marker(R.LOOKUP, "list"), None)
    if infer_history(subject.table, subject.types) is not None:
        base = _find_base(subject, R.HISTORY, subjects)
        yield Claim(subject, R.HISTORY, None, Marker(R.HISTORY, "history"), base)
    if len(copies) > 0 and original is None:
        yield _claim(subject, _clearest(copies), None)
    if subject.table.is_view and len(copies) == 0:
        yield Claim(subject, R.COPY, None, Marker(R.COPY, "view"), _find_things(subject, subjects))


def _claim(subject: Subject, part: Part, base: Subject | None) -> Claim:
    return Claim(subject, part.marker.role, part.word, part.marker, base)


def _clearest(parts: Sequence[Part]) -> Part:
    return next((p for p in parts if p.marker.clear), parts[0])


def _copy_kinds(name: TableName) -> frozenset[str]:
    return name.kinds & {p.kind for p in name.parts if p.marker.role == R.COPY}


def _find_original(subject: Subject, subjects: Sequence[Subject]) -> Subject | None:
    """Return the table with the same name but for the words that mark a copy or a layer."""
    mine = subject.name
    found = [
        s
        for s in subjects
        if s is not subject
        and s.name.core == mine.core
        and mine.kinds >= s.name.kinds
        and _copy_kinds(mine) >= mine.kinds - s.name.kinds
        and (s.name.kinds != mine.kinds or s.name.layer < mine.layer)
    ]
    return _closest(subject, found, nearest=True)


def _find_things(subject: Subject, subjects: Sequence[Subject]) -> Subject | None:
    """Return the table that holds the things themselves, like `cust` for `cust_lkp`."""
    plain = (
        s
        for s in subjects
        if s is not subject and s.name.core == subject.name.core and len(s.name.kinds) == 0
    )
    return next(plain, None)


def _find_base(subject: Subject, role: TableRole, subjects: Sequence[Subject]) -> Subject | None:
    """Return the table of the thing that `subject` is about, the one with the longest name."""
    mine = subject.name
    said = {p.kind for p in mine.parts if p.marker.role == role}
    rest = mine.kinds - _copy_kinds(mine) - said
    found: list[Subject] = []
    for other in subjects:
        name = other.name
        kinds = name.kinds - _copy_kinds(name)
        if name.core == mine.core:
            # Without a word for the role, only a table without versions can be the base.
            told_apart = len(said) > 0 or (
                name.kinds == mine.kinds and name.layer <= mine.layer and not _is_versioned(other)
            )
            if other is not subject and kinds <= rest and told_apart:
                found.append(other)
        elif len(kinds) == 0 and _is_named(subject, other, role):
            found.append(other)
    return _closest(subject, found, nearest=False)


def _is_named(subject: Subject, other: Subject, role: TableRole) -> bool:
    """Return whether `other`, a table of things, is what `subject` is about.

    Its name starts or ends the name of `subject`, and `subject` has its id. A role in `_BY_ID`
    also counts an id that shares a word with the name. `GL_BAL_MTHLY` has `GL_ACCT_ID`, so it is
    about `GL_ACCT`. The lines of `ORDER` have `ORDER_ID`, and their header is `ORDER_HEADER`.
    """
    mine, theirs = subject.name.core, other.name.core
    if len(theirs) < len(mine) and role != R.BRIDGE:
        ends = mine[: len(theirs)], mine[-len(theirs) :]
        if theirs in ends and subject.identifies(other.name):
            return True
    if role not in _BY_ID:
        return False
    if subject.identifies(other.name):
        return not set(mine).isdisjoint(theirs)
    return theirs[: len(mine)] == mine and subject.identifies(subject.name)


def _is_versioned(subject: Subject) -> bool:
    found = infer_history(subject.table, subject.types)
    return found is not None and not found.rejected


def _closest(subject: Subject, found: Sequence[Subject], *, nearest: bool) -> Subject | None:
    """Return the table with the longest name, preferably from the same source."""
    table, name = subject.table, subject.name
    # `acct_bkp_2024` copies `acct_bkp`, but the history of both is that of `acct`.
    most_copied = 1 if nearest else -1

    def closeness(other: Subject) -> tuple[int, int, bool, int, bool, int, bool, bool]:
        return (
            len(other.name.core),
            len(other.name.kinds - _copy_kinds(other.name)),
            other.name.core == name.core[-len(other.name.core) :],
            len(_copy_kinds(other.name)) * most_copied,
            other.name.layer == name.layer,
            -other.name.layer,
            other.table.source_name == table.source_name,
            other.table.schema == table.schema,
        )

    return max(found, key=closeness) if len(found) > 0 else None


def _without_cycles(kinds: Mapping[str, TableKind]) -> dict[str, TableKind]:
    """Return the kinds without the inferred bases that make a table derive from itself.

    Names alone never form a cycle, but a base from the meta can close one.

    Raises:
        ManifestError: If the meta alone forms a cycle.
    """
    found = dict(kinds)
    for uid in kinds:
        chain = [uid]
        while (base := found[chain[-1]].base) is not None and base not in chain:
            chain.append(base)
        if base is None:
            continue
        loop = chain[chain.index(base) :]
        guessed = [u for u in loop if not found[u].is_given]
        if len(guessed) == 0:
            msg = f"meta.dataset_gen.base forms a cycle: {sorted(loop)}"
            raise ManifestError(msg)
        kind = found[guessed[0]]
        last = kind.decisions[-1]
        why = "the base that the meta gives to another table would form a cycle"
        lost = Decision(last.table, None, f"not {last.conclusion}", (why,), rejected=True)
        kept = Decision(last.table, None, kind.role, last.evidence)
        found[guessed[0]] = replace(kind, base=None, decisions=(*kind.decisions[:-1], lost, kept))
    return found
