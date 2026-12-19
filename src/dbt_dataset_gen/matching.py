from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from dbt_dataset_gen.lifecycle import is_scd
from dbt_dataset_gen.manifest import ColumnSpec, SourceTable
from dbt_dataset_gen.semantics import is_code, is_id, normalize
from dbt_dataset_gen.types import Family, SqlType

type Ref = tuple[str, str]
"""A table id and a column name."""

UNBOUNDED = 2**31


@dataclass(frozen=True)
class Catalog:
    """The selected tables by id, with the type of each column and the rows to write."""

    tables: Mapping[str, SourceTable]
    types: Mapping[str, Mapping[str, SqlType]]
    counts: Mapping[str, int]

    def columns(self) -> Iterable[tuple[Ref, ColumnSpec]]:
        """Yield every column with its reference, in manifest order."""
        for uid, table in self.tables.items():
            for col in table.columns:
                yield (uid, col.name), col

    def type_of(self, ref: Ref) -> SqlType:
        """Return the type of a column."""
        return self.types[ref[0]][ref[1]]


@dataclass(frozen=True)
class Matches:
    """How columns relate across tables by name and by declared relationship.

    `homes` ranks the columns that share a normalized name, best source of values first.
    The `owned` ids identify the rows of their table; other ids point elsewhere. Children need
    specific values from the `demanded` columns. `lengths` holds, for each name,
    the longest text that fits its columns and their children.
    """

    homes: Mapping[str, Sequence[Ref]]
    owned: frozenset[Ref]
    demanded: frozenset[Ref]
    lengths: Mapping[str, int]
    scds: frozenset[str]

    def peer(self, ref: Ref, earlier: Sequence[str]) -> Ref | None:
        """Return the best column with the same name in a table that comes `earlier`."""
        return next((r for r in self.homes[normalize(ref[1])] if r[0] in earlier), None)

    def length(self, name: str) -> int:
        """Return the longest text to share between columns called `name`."""
        return self.lengths[normalize(name)]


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
    scds = frozenset(uid for uid, t in catalog.tables.items() if is_scd(t, catalog.types[uid]))
    homes: dict[str, list[Ref]] = {}
    for ref, _ in catalog.columns():
        homes.setdefault(normalize(ref[1]), []).append(ref)
    for refs in homes.values():
        refs.sort(key=lambda ref: _rank(catalog, ref, scds))
    owned = frozenset(
        ref
        for name, refs in homes.items()
        if is_id(name)
        for ref in refs
        if _is_named_after(catalog.tables[ref[0]], ref[1])
        or (ref == refs[0] and not _is_foreign(catalog.tables[ref[0]], ref[1]))
    )
    demanded: set[Ref] = set()
    for uid in reversed(order):
        for col in catalog.tables[uid].columns:
            rel = col.relationship
            if rel is not None and rel.parent is not None:
                child, parent = (uid, col.name), (rel.parent, rel.field)
                if child in demanded or _is_picky(catalog, child, col, parent):
                    demanded.add(parent)
    return Matches(homes, owned, frozenset(demanded), _shared_lengths(catalog, homes), scds)


def _shared_lengths(catalog: Catalog, homes: Mapping[str, Sequence[Ref]]) -> dict[str, int]:
    """Return the shortest length among the columns of each name and those that reference them."""
    lengths = {name: min(_length(catalog.type_of(r)) for r in refs) for name, refs in homes.items()}
    links = {
        (normalize(col.relationship.field), normalize(ref[1]))
        for ref, col in catalog.columns()
        if col.relationship is not None
    }
    # A shorter length can pass through several links, so repeat until nothing changes.
    while any(lengths[child] < lengths[parent] for parent, child in links):
        for parent, child in links:
            lengths[parent] = min(lengths[parent], lengths[child])
    return lengths


def _length(sql_type: SqlType) -> int:
    return UNBOUNDED if sql_type.length is None else sql_type.length


def _rank(
    catalog: Catalog, ref: Ref, scds: frozenset[str]
) -> tuple[bool, bool, bool, bool, bool, int]:
    """Return the sort key that puts the best source of values first; ties keep their order."""
    uid, name = ref
    table = catalog.tables[uid]
    col = next(c for c in table.columns if c.name == name)
    return (
        catalog.counts[uid] == 0,
        uid in scds,
        not (col.unique or col.primary_key or (name,) in table.unique_sets),
        not _is_named_after(table, name),
        _is_foreign(table, name),
        -catalog.counts[uid],
    )


def _is_named_after(table: SourceTable, column: str) -> bool:
    """Return whether the table is the one an id names, like `dim_accounts` for `account_id`.

    A bare `id` names the table it is in.
    """
    stem = normalize(column).split("_")[:-1]
    if len(stem) == 0:
        return is_id(column)
    *head, last = stem
    plurals = [last, f"{last}s", f"{last}es", f"{last.removesuffix('y')}ies"]
    tokens = normalize(table.name).split("_")[-len(stem) :]
    return any(tokens == [*head, p] for p in plurals)


def _is_foreign(table: SourceTable, name: str) -> bool:
    """Return whether an id points to another table, because this one has an id of its own."""
    return (
        is_id(name)
        and not _is_named_after(table, name)
        and any(
            c.name != name
            and is_id(c.name)
            and (c.unique or c.primary_key or _is_named_after(table, c.name))
            for c in table.columns
        )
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


def add_soft_parents(catalog: Catalog, homes: Mapping[str, Sequence[Ref]]) -> dict[str, set[str]]:
    """Put the home of each name before the other tables that use it.

    Ids go first, then codes. Skips an edge that would form a cycle.

    Returns:
        The tables that must come before each table, with the declared parents.
    """
    parents = declared_parents(catalog.tables.values())
    above = {uid: _ancestors(uid, parents) for uid in parents}
    free = {r for r, c in catalog.columns() if c.relationship is None and c.accepted_values is None}
    for name in sorted(homes, key=lambda n: (not is_id(n), not is_code(n))):
        home = homes[name][0][0]
        for uid in [r[0] for r in homes[name] if r in free]:
            if uid == home or uid in above[home] or home in above[uid]:
                continue
            parents[uid].add(home)
            for other, uids in above.items():
                if other == uid or uid in uids:
                    uids.update(above[home], {home})
    return parents


def _ancestors(uid: str, parents: Mapping[str, set[str]]) -> set[str]:
    found: set[str] = set()
    stack = [uid]
    while len(stack) > 0:
        new = parents[stack.pop()] - found
        found |= new
        stack.extend(new)
    return found
