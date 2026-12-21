from collections.abc import Collection, Iterable, Mapping, Sequence
from dataclasses import dataclass, replace

from dbt_dataset_gen.catalog import Catalog, Ref
from dbt_dataset_gen.checks import all_checks, mentions
from dbt_dataset_gen.inference.markers import TableRole
from dbt_dataset_gen.inference.references import Reference, find_references
from dbt_dataset_gen.inference.words import is_code, is_id, normalize
from dbt_dataset_gen.manifest import ColumnSpec, SourceTable
from dbt_dataset_gen.types import Family, SqlType, holds

type _Rank = tuple[bool, bool, bool, bool, bool, bool, int]

UNBOUNDED = 2**31
# Why a column takes the values of another, by the first item of their ranks that differs.
_ADVANTAGES = (
    "this table is empty",
    "that table lists the codes",
    "that table holds the thing itself",
    "that column has a declared key",
    "that table is named after it",
    "this table has an id of its own",
    "that table has more rows",
)


@dataclass(frozen=True)
class Matches:
    """How columns relate across tables by name and by declared relationship.

    `names` holds what each column means, and `homes` ranks the columns that mean the same, best
    source of values first. The `owned` ids identify the rows of their table, for the reason given;
    other ids point elsewhere. Children need specific values from the `demanded` columns. `lengths`
    holds, for each name, the longest text that fits its columns and their children. The
    `references` are ids like `parent_acct_id` that hold the ids of a shorter one.
    """

    names: Mapping[Ref, str]
    homes: Mapping[str, Sequence[Ref]]
    ranks: Mapping[Ref, _Rank]
    owned: Mapping[Ref, str]
    demanded: frozenset[Ref]
    lengths: Mapping[str, int]
    references: Mapping[Ref, Reference]

    def pointer(self, ref: Ref) -> Reference | None:
        """Return what a column refers to by the end of its name, unless something prevents it."""
        found = self.references.get(ref)
        return found if found is not None and found.obstacle is None else None

    def without(self, ref: Ref, why: str) -> "Matches":
        """Return the matches where a column refers to nothing by its name, for the reason given."""
        found = replace(self.references[ref], obstacle=why)
        return replace(self, references={**self.references, ref: found})

    def namesakes(self, ref: Ref) -> Sequence[Ref]:
        """Return the columns that mean the same, the home first."""
        return self.homes[self.names[ref]]

    def peer(self, ref: Ref, earlier: Collection[str]) -> Ref | None:
        """Return the best column with the same name in a table that comes `earlier`."""
        return next((r for r in self.namesakes(ref) if r[0] in earlier), None)

    def advantage(self, peer: Ref, ref: Ref) -> str:
        """Return why `ref` takes the values of `peer` and not the other way round."""
        ours, theirs = self.ranks[ref], self.ranks[peer]
        if ours < theirs:
            return "other columns put that table first"
        reasons = zip(_ADVANTAGES, ours, theirs, strict=True)
        return next((why for why, a, b in reasons if a != b), "it comes first in the manifest")

    def length(self, ref: Ref) -> int:
        """Return the longest text that a column can share with its namesakes."""
        return self.lengths[self.names[ref]]


def declared_parents(tables: Iterable[SourceTable]) -> dict[str, set[str]]:
    """Return the tables that each table references."""
    return {
        t.unique_id: {
            c.relationship.parent
            for c in t.columns
            if c.relationship is not None and c.relationship.parent is not None
        }
        for t in tables
    }


def match_columns(catalog: Catalog, order: Sequence[str]) -> Matches:
    """Return how columns relate; `order` lists parents before children."""
    names = catalog.meanings
    homes: dict[str, list[Ref]] = {}
    for ref, _ in catalog.columns():
        homes.setdefault(names[ref], []).append(ref)
    ranks = {ref: _rank(catalog, ref) for ref, _ in catalog.columns()}
    for refs in homes.values():
        refs.sort(key=ranks.__getitem__)
    owned = {
        ref: reason
        for refs in homes.values()
        for ref in refs
        if is_id(ref[1]) and (reason := _why_owned(catalog, ref, refs)) is not None
    }
    demanded = _demanded(catalog, order)
    named = {r for r in owned if catalog.roles.names_id(*r) or catalog.roles.numbers_rows(*r)}
    references = {
        ref: replace(found, obstacle=_obstacle(catalog, found, demanded))
        for ref, found in find_references(names, homes, owned, named).items()
    }
    owned = {
        r: why
        for r, why in owned.items()
        if r not in references or references[r].obstacle is not None
    }
    lengths = _shared_lengths(catalog, homes)
    return Matches(names, homes, ranks, owned, demanded, lengths, references)


def _demanded(catalog: Catalog, order: Sequence[str]) -> frozenset[Ref]:
    """Return the columns of which children need specific values; `order` has parents first."""
    demanded: set[Ref] = set()
    for uid in reversed(order):
        for col in catalog.tables[uid].columns:
            rel = col.relationship
            if rel is not None and rel.parent is not None:
                child, parent = (uid, col.name), (rel.parent, rel.field)
                # A lookup takes whatever codes its parent has.
                takes_all = catalog.leader(uid) == col.name
                if child in demanded or (not takes_all and _is_picky(catalog, child, col, parent)):
                    demanded.add(parent)
    return frozenset(demanded)


def _obstacle(catalog: Catalog, reference: Reference, demanded: Collection[Ref]) -> str | None:
    """Return why an id keeps its usual values instead of those of its home, if it does."""
    uid, name = reference.column
    spec, table = catalog.spec_of(reference.column), catalog.tables[uid]
    ours, theirs = catalog.type_of(reference.column), catalog.type_of(reference.home)
    found = (
        (spec.relationship is not None or spec.accepted_values is not None, "its tests choose"),
        (
            spec.unique or spec.primary_key or any(name in g for g in table.unique_sets),
            "its tests make it a key",
        ),
        (spec.meta.is_tuned, "its meta chooses its values"),
        (any(mentions(c, name) for c in all_checks(table)), "a check constraint limits it"),
        (reference.column in demanded, "another table needs its values"),
        (
            ours.family != Family.STRING and not holds(ours, theirs),
            f"{ours.sql} may not hold every id of {catalog.label(reference.home)}",
        ),
        (
            reference.is_self and spec.not_null,
            "it is never NULL, so the first row would point to itself or start a cycle",
        ),
    )
    return next((why for failed, why in found if failed), None)


def _why_owned(catalog: Catalog, ref: Ref, namesakes: Sequence[Ref]) -> str | None:
    """Return why an id identifies the rows of its table, or None if it points to another one."""
    uid, name = ref
    roles, kind = catalog.roles, catalog.roles.kinds[uid]
    if kind.role == TableRole.COPY and kind.base is not None:
        original = next((r for r in namesakes if r[0] == kind.base), None)
        if original is not None:
            is_owned = _why_owned(catalog, original, namesakes) is not None
            return f"the table copies {catalog.tables[kind.base].key}" if is_owned else None
    if normalize(name) == "id" and roles.numbers_rows(*ref):
        return "a bare id belongs to its table"
    better = [r for r in namesakes if r[0] != uid and not roles.kinds[r[0]].is_derived]
    is_lent = any(roles.names_id(*r) and normalize(r[1]) != "id" for r in better)
    repeats = roles.repeats_things(uid) or (kind.is_derived and len(better) > 0)
    if (roles.numbers_rows(*ref) and not is_lent) or (roles.names_id(*ref) and not repeats):
        return "the table is named after it"
    if repeats or ref != namesakes[0] or own_id(catalog, ref) is not None:
        return None
    alone = len(namesakes) == 1
    return "no other table has it" if alone else "no other table is a better home for it"


def _shared_lengths(catalog: Catalog, homes: Mapping[str, Sequence[Ref]]) -> dict[str, int]:
    """Return the shortest length among the columns of each name and those that reference them."""
    names = catalog.meanings
    lengths = {name: min(_length(catalog.type_of(r)) for r in refs) for name, refs in homes.items()}
    links = {
        (names[col.relationship.parent, col.relationship.field], names[ref])
        for ref, col in catalog.columns()
        if col.relationship is not None and col.relationship.parent is not None
    }
    # A shorter length can pass through several links, so repeat until nothing changes.
    while any(lengths[child] < lengths[parent] for parent, child in links):
        for parent, child in links:
            lengths[parent] = min(lengths[parent], lengths[child])
    return lengths


def _length(sql_type: SqlType) -> int:
    return UNBOUNDED if sql_type.length is None else sql_type.length


def _rank(catalog: Catalog, ref: Ref) -> _Rank:
    """Return the sort key that puts the best source of values first; ties keep their order."""
    uid, name = ref
    col = catalog.spec_of(ref)
    return (
        catalog.counts[uid] == 0,
        not catalog.lists(ref),
        catalog.roles.kinds[uid].is_derived,
        not (col.unique or col.primary_key or (name,) in catalog.tables[uid].unique_sets),
        not (is_id(name) and catalog.roles.names_id(uid, name)),
        is_id(name) and own_id(catalog, ref) is not None,
        -catalog.counts[uid],
    )


def own_id(catalog: Catalog, ref: Ref) -> str | None:
    """Return the id of the table itself, if it has one and the id in `ref` is not it."""
    uid, name = ref
    if catalog.roles.names_id(uid, name):
        return None
    return next(
        (
            c.name
            for c in catalog.tables[uid].columns
            if c.name != name
            and is_id(c.name)
            and (c.unique or c.primary_key or catalog.roles.names_id(uid, c.name))
        ),
        None,
    )


def _is_picky(catalog: Catalog, child: Ref, col: ColumnSpec, parent: Ref) -> bool:
    """Return whether a child needs many distinct, or particular, parent values."""
    keyed = any(col.name in group for group in catalog.tables[child[0]].unique_sets)
    ours, theirs = catalog.type_of(child), catalog.type_of(parent)
    return (
        col.unique
        or col.primary_key
        or keyed
        or col.accepted_values is not None
        or ours.family != theirs.family
        or (ours.family == Family.STRING and _length(ours) < _length(theirs))
    )


def add_soft_parents(catalog: Catalog, matches: Matches) -> dict[str, set[str]]:
    """Put the base of each table before it, and the home of each name before its other tables.

    Ids go first, then codes, then the homes of ids like `parent_acct_id`. Skips an edge that
    would form a cycle.

    Returns:
        The tables that must come before each table, with the declared parents.
    """
    parents = declared_parents(catalog.tables.values())
    above = {uid: _ancestors(uid, parents) for uid in parents}
    for uid, kind in catalog.roles.kinds.items():
        if kind.base is not None:
            _add_parent(parents, above, uid, kind.base)
    free = {r for r, c in catalog.columns() if c.relationship is None and c.accepted_values is None}
    for refs in sorted(matches.homes.values(), key=_priority):
        for ref in refs:
            # Accepted values need no home, but the words that describe them come from a lookup.
            if ref in free or catalog.lists(refs[0]):
                _add_parent(parents, above, ref[0], refs[0][0])
    for ref in sorted(matches.references):
        if matches.pointer(ref) is not None:
            _add_parent(parents, above, ref[0], matches.references[ref].home[0])
    return parents


def _add_parent(
    parents: Mapping[str, set[str]], above: Mapping[str, set[str]], uid: str, parent: str
) -> None:
    """Put `parent` before `uid`, unless that would form a cycle."""
    if uid == parent or uid in above[parent] or parent in above[uid]:
        return
    parents[uid].add(parent)
    for other, uids in above.items():
        if other == uid or uid in uids:
            uids.update(above[parent], {parent})


def _priority(refs: Sequence[Ref]) -> tuple[bool, bool]:
    """Return the sort key that puts ids first, then codes."""
    return not any(is_id(r[1]) for r in refs), not any(is_code(r[1]) for r in refs)


def _ancestors(uid: str, parents: Mapping[str, set[str]]) -> set[str]:
    found: set[str] = set()
    stack = [uid]
    while len(stack) > 0:
        new = parents[stack.pop()] - found
        found |= new
        stack.extend(new)
    return found
