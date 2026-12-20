from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass

from dbt_dataset_gen.decisions import Decision
from dbt_dataset_gen.inference.history import infer_history
from dbt_dataset_gen.inference.words import is_code, is_id, normalize
from dbt_dataset_gen.manifest import ColumnSpec, SourceTable
from dbt_dataset_gen.types import Family, SqlType

type Ref = tuple[str, str]
"""A table id and a column name."""

type _Rank = tuple[bool, bool, bool, bool, bool, int]

UNBOUNDED = 2**31
# Why a column takes the values of another, by the first item of their ranks that differs.
_ADVANTAGES = (
    "this table is empty",
    "this table is a history",
    "that column has a declared key",
    "that table is named after it",
    "this table has an id of its own",
    "that table has more rows",
)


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

    def spec_of(self, ref: Ref) -> ColumnSpec:
        """Return the requirements on a column."""
        return next(c for c in self.tables[ref[0]].columns if c.name == ref[1])

    def label(self, ref: Ref) -> str:
        """Return the `source_name.table_name.column` that users see."""
        return f"{self.tables[ref[0]].key}.{ref[1]}"


@dataclass(frozen=True)
class Matches:
    """How columns relate across tables by name and by declared relationship.

    `homes` ranks the columns that share a normalized name, best source of values first.
    The `owned` ids identify the rows of their table, for the reason given; other ids point
    elsewhere. Children need specific values from the `demanded` columns. `lengths` holds, for each
    name, the longest text that fits its columns and their children. `histories` holds the verdict
    on each table that may be a slowly changing dimension.
    """

    homes: Mapping[str, Sequence[Ref]]
    ranks: Mapping[Ref, _Rank]
    owned: Mapping[Ref, str]
    demanded: frozenset[Ref]
    lengths: Mapping[str, int]
    histories: Mapping[str, Decision]

    def is_history(self, uid: str) -> bool:
        """Return whether a table is a slowly changing dimension."""
        return _is_history(uid, self.histories)

    def namesakes(self, name: str) -> Sequence[Ref]:
        """Return the columns called `name`, the home first."""
        return self.homes[normalize(name)]

    def peer(self, ref: Ref, earlier: Sequence[str]) -> Ref | None:
        """Return the best column with the same name in a table that comes `earlier`."""
        return next((r for r in self.namesakes(ref[1]) if r[0] in earlier), None)

    def advantage(self, peer: Ref, ref: Ref) -> str:
        """Return why `ref` takes the values of `peer` and not the other way round."""
        ours, theirs = self.ranks[ref], self.ranks[peer]
        if ours < theirs:
            return "other columns put that table first"
        reasons = zip(_ADVANTAGES, ours, theirs, strict=True)
        return next((why for why, a, b in reasons if a != b), "it comes first in the manifest")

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
    verdicts = {uid: infer_history(t, catalog.types[uid]) for uid, t in catalog.tables.items()}
    histories = {uid: verdict for uid, verdict in verdicts.items() if verdict is not None}
    homes: dict[str, list[Ref]] = {}
    for ref, _ in catalog.columns():
        homes.setdefault(normalize(ref[1]), []).append(ref)
    ranks = {ref: _rank(catalog, ref, histories) for ref, _ in catalog.columns()}
    for refs in homes.values():
        refs.sort(key=ranks.__getitem__)
    owned = {
        ref: reason
        for refs in homes.values()
        for ref in refs
        if is_id(ref[1]) and (reason := _why_owned(catalog, ref, refs)) is not None
    }
    demanded: set[Ref] = set()
    for uid in reversed(order):
        for col in catalog.tables[uid].columns:
            rel = col.relationship
            if rel is not None and rel.parent is not None:
                child, parent = (uid, col.name), (rel.parent, rel.field)
                if child in demanded or _is_picky(catalog, child, col, parent):
                    demanded.add(parent)
    lengths = _shared_lengths(catalog, homes)
    return Matches(homes, ranks, owned, frozenset(demanded), lengths, histories)


def _is_history(uid: str, histories: Mapping[str, Decision]) -> bool:
    return uid in histories and not histories[uid].rejected


def _why_owned(catalog: Catalog, ref: Ref, namesakes: Sequence[Ref]) -> str | None:
    """Return why an id identifies the rows of its table, or None if it points to another one."""
    table = catalog.tables[ref[0]]
    if _is_named_after(table, ref[1]):
        is_bare = normalize(ref[1]) == "id"
        return "a bare id belongs to its table" if is_bare else "the table is named after it"
    if ref != namesakes[0] or own_id(table, ref[1]) is not None:
        return None
    if len(namesakes) == 1:
        return "no other table has it"
    return "no other table is a better home for it"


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


def _rank(catalog: Catalog, ref: Ref, histories: Mapping[str, Decision]) -> _Rank:
    """Return the sort key that puts the best source of values first; ties keep their order."""
    uid, name = ref
    table = catalog.tables[uid]
    col = catalog.spec_of(ref)
    return (
        catalog.counts[uid] == 0,
        _is_history(uid, histories),
        not (col.unique or col.primary_key or (name,) in table.unique_sets),
        not _is_named_after(table, name),
        is_id(name) and own_id(table, name) is not None,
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


def own_id(table: SourceTable, name: str) -> str | None:
    """Return the id of the table itself, if it has one and the id `name` is not it."""
    if _is_named_after(table, name):
        return None
    return next(
        (
            c.name
            for c in table.columns
            if c.name != name
            and is_id(c.name)
            and (c.unique or c.primary_key or _is_named_after(table, c.name))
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


def add_soft_parents(catalog: Catalog, homes: Mapping[str, Sequence[Ref]]) -> dict[str, set[str]]:
    """Put the home of each name before the other tables that use it.

    Ids go first, then codes. Skips an edge that would form a cycle.

    Returns:
        The tables that must come before each table, with the declared parents.
    """
    parents = declared_parents(catalog.tables.values())
    above = {uid: _ancestors(uid, parents) for uid in parents}
    free = {r for r, c in catalog.columns() if c.relationship is None and c.accepted_values is None}
    for refs in sorted(homes.values(), key=_priority):
        home = refs[0][0]
        for uid in [r[0] for r in refs if r in free]:
            if uid == home or uid in above[home] or home in above[uid]:
                continue
            parents[uid].add(home)
            for other, uids in above.items():
                if other == uid or uid in uids:
                    uids.update(above[home], {home})
    return parents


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
