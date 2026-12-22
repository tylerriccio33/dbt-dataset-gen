"""Decides how many rows each table gets from its role."""

from collections.abc import Iterator
from dataclasses import replace

from dbt_dataset_gen.catalog import Catalog, Ref
from dbt_dataset_gen.decisions import Decision
from dbt_dataset_gen.inference.markers import TableRole, noun
from dbt_dataset_gen.inference.words import is_id
from dbt_dataset_gen.scope import Scope
from dbt_dataset_gen.shapes.registry import SHAPES, Shape
from dbt_dataset_gen.shapes.spine import NoShape

# An event table, like transactions, has this many rows for each row of an entity table.
EVENT_FACTOR = 5


def size_tables(scope: Scope) -> tuple[dict[str, int], dict[str, Decision]]:
    """Return the rows of each table, and the decisions about those with a size of their own.

    Shapes see the sizes of the tables before them, and the base of a table comes before it.
    An entity gets the rows asked for, and an event `EVENT_FACTOR` times as many.

    `rows_per_table` always wins, and a table without rows stays empty. No table gets smaller than
    the tables that reference it need.
    """
    catalog = scope.catalog
    counts = dict(catalog.counts)
    decisions: dict[str, Decision] = {}
    for uid in _bases_first(catalog):
        kind = catalog.roles.kinds[uid]
        shape = SHAPES.get(kind.role)
        is_event = shape is None and kind.role == TableRole.EVENT
        if (shape is None and not is_event) or uid in catalog.fixed or counts[uid] == 0:
            continue
        scope = replace(scope, uid=uid)
        if shape is None:
            wanted, wished = EVENT_FACTOR * counts[uid], 0
            what = f"an event: {EVENT_FACTOR} times --rows"
        else:
            wanted = shape.rows(scope)
            wished, what = _wished(scope, shape, wanted), noun(kind.role)
        needed = max(_needed(catalog, uid), wished)
        counts[uid] = max(wanted, needed)
        catalog = replace(catalog, counts=dict(counts))
        scope = replace(scope, catalog=catalog)
        why = "another table needs that many" if needed > wanted else f"the table is {what}"
        decisions[uid] = Decision(catalog.tables[uid].key, None, f"{counts[uid]} rows", (why,))
    return counts, decisions


def _bases_first(catalog: Catalog) -> list[str]:
    """Return the tables, each after the one that it derives from."""
    depths: dict[str, int] = {}
    for uid in catalog.roles.kinds:
        depth, base = 0, catalog.roles.kinds[uid].base
        while base is not None:
            depth, base = depth + 1, catalog.roles.kinds[base].base
        depths[uid] = depth
    return sorted(depths, key=depths.__getitem__)


def _needed(catalog: Catalog, uid: str) -> int:
    """Return the rows that the children of a table need at least."""
    names = [c.name for c in catalog.tables[uid].columns]
    return max((n for name in names for n in _demands(catalog, (uid, name), {uid})), default=0)


def _wished(scope: Scope, shape: Shape, rows: int) -> int:
    """Return the rows that let unique codes of other tables join to a lookup, if it can grow."""
    catalog, uid = scope.catalog, scope.uid
    refs = {
        ref
        for col in scope.table.columns
        if catalog.lists(scope.ref(col.name))
        for ref in scope.matches.namesakes(scope.ref(col.name))
        if ref[0] != uid
        and catalog.spec_of(ref).unique
        and catalog.spec_of(ref).relationship is None
    }
    wish = max((catalog.counts[ref[0]] for ref in refs), default=0)
    if wish <= rows:
        return 0
    grown = replace(scope, catalog=replace(catalog, counts={**catalog.counts, uid: wish}))
    return 0 if isinstance(shape.spine(grown), NoShape) else wish


def _demands(catalog: Catalog, parent: Ref, seen: set[str]) -> Iterator[int]:
    """Yield how many different values each child of a column takes."""
    for (uid, name), spec in catalog.columns():
        rel = spec.relationship
        if rel is None or (rel.parent, rel.field) != parent or uid in seen:
            continue
        in_key = any(name in group for group in catalog.tables[uid].unique_sets)
        ours = catalog.spec_of(parent)
        is_sure = is_id(parent[1]) or ours.not_null or ours.primary_key or catalog.lists(parent)
        # A child needs at least one value, and few rows may all hold NULL.
        if spec.unique or spec.primary_key or in_key or not is_sure:
            yield catalog.counts[uid]
        yield from _demands(catalog, (uid, name), {*seen, uid})
