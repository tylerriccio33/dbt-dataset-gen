from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from statistics import median_low

from dbt_dataset_gen.catalog import Catalog
from dbt_dataset_gen.checks import all_checks
from dbt_dataset_gen.columns import ColumnPlan, Draft, plan_column
from dbt_dataset_gen.crossdates import CrossDates, plan_cross_dates
from dbt_dataset_gen.decisions import Decision, DecisionLog
from dbt_dataset_gen.drafting import draft, spined
from dbt_dataset_gen.errors import (
    CyclicRelationshipError,
    DatasetGenError,
    DatasetGenWarning,
    UnknownTypeWarning,
    UnresolvableRelationshipWarning,
    UntypedColumnWarning,
)
from dbt_dataset_gen.formulas import plan_formulas
from dbt_dataset_gen.inference.arithmetic import Formula
from dbt_dataset_gen.inference.roles import infer_roles
from dbt_dataset_gen.inference.words import normalize
from dbt_dataset_gen.labels import find_pairs
from dbt_dataset_gen.lifecycle import Ordering, order_dates
from dbt_dataset_gen.manifest import ColumnSpec, SourceTable
from dbt_dataset_gen.matching import add_soft_parents, declared_parents, match_columns
from dbt_dataset_gen.scope import Scope, Written
from dbt_dataset_gen.semantics import infer_type
from dbt_dataset_gen.shapes.acceptance import Shaped, shape_table
from dbt_dataset_gen.shapes.spine import Spine
from dbt_dataset_gen.sizing import size_tables
from dbt_dataset_gen.sql import qualified
from dbt_dataset_gen.types import VARCHAR, SqlType, parse_type


@dataclass(frozen=True)
class TablePlan:
    """Everything needed to create, fill and validate one table.

    The `spine` may turn out to have fewer rows than planned. The table then has fewer as well.
    """

    table: SourceTable
    rows: int
    columns: tuple[ColumnPlan, ...]
    checks: tuple[str, ...]
    primary_key: str | None
    unique_sets: tuple[tuple[str, ...], ...]
    orderings: tuple[tuple[str, tuple[str, ...]], ...] = ()
    spine: Spine | None = None
    formulas: tuple[Formula, ...] = ()
    dates: CrossDates | None = None

    @property
    def target(self) -> str:
        """The quoted name of the table to write."""
        return qualified(self.table.schema, self.table.identifier)


def plan(
    tables: Sequence[SourceTable],
    rows: int,
    rows_per_table: Mapping[str, int] | None,
    null_rate: float,
    log: DecisionLog | None = None,
) -> tuple[list[TablePlan], list[DatasetGenWarning]]:
    """Turn source specs into feasible plans, and record in `log` what the names decided.

    Returns:
        The plans, parents first, and a warning for each guess or dropped relationship.

    Raises:
        DatasetGenError: If an argument is invalid.
    """
    if not 0 <= null_rate <= 1:
        msg = "null_rate must be between 0 and 1"
        raise DatasetGenError(msg)
    log = DecisionLog() if log is None else log
    counts, fixed = _row_counts(tables, rows, rows_per_table, log)
    warnings: list[DatasetGenWarning] = []
    by_id = {t.unique_id: _resolve_relationships(t, tables, warnings) for t in tables}
    types = {
        uid: {c.name: resolve_type(t, c, warnings) for c in t.columns} for uid, t in by_id.items()
    }
    roles = infer_roles(by_id, types, {uid: counts[uid] for uid in fixed})
    catalog = Catalog(by_id, types, roles, counts, fixed)
    declared = topological_order(declared_parents(by_id.values()))
    scope = Scope(catalog, match_columns(catalog, declared), "", {}, warnings, null_rate)
    sizes, sized = size_tables(scope)
    catalog = replace(catalog, counts=sizes)
    scope = replace(scope, catalog=catalog, matches=match_columns(catalog, declared))
    plans: list[TablePlan] = []
    earlier: dict[str, Written] = {}
    for uid in topological_order(add_soft_parents(catalog, scope.matches)):
        scope = replace(scope, uid=uid, earlier=earlier)
        log.add(*scope.kind.decisions, sized.get(uid), *_guessed_types(scope))
        plans.append(_plan_table(scope, log))
        earlier[uid] = _written(plans[-1])
        log.close(scope.table.key)
    return plans, warnings


def _written(table_plan: TablePlan) -> Written:
    """Return what is certain about the columns of a table that the planner wrote."""
    columns = table_plan.columns
    spined = () if table_plan.spine is None else table_plan.spine.keys
    keys = {frozenset({c.name}) for c in columns if c.unique}
    keys |= {frozenset(group) for group in table_plan.unique_sets}
    ordered = sorted({*keys, *spined}, key=lambda key: (len(key), sorted(key)))
    return Written(frozenset(c.name for c in columns if c.not_null), tuple(ordered))


def _row_counts(
    tables: Sequence[SourceTable],
    rows: int,
    rows_per_table: Mapping[str, int] | None,
    log: DecisionLog,
) -> tuple[dict[str, int], frozenset[str]]:
    """Return the rows that the user asked for, and the tables with a number of their own.

    The sizes in the catalog scale `rows` for the others, if half of the tables have one.

    Raises:
        DatasetGenError: If a table is unknown or a number is negative.
    """
    overrides = dict(rows_per_table) if rows_per_table is not None else {}
    keys = {t.key for t in tables}
    unknown = sorted(set(overrides) - keys)
    if len(unknown) > 0:
        msg = f"rows_per_table has unknown tables {unknown}; known: {sorted(keys)}"
        raise DatasetGenError(msg)
    hinted = _hinted(tables, rows, log)
    counts = {t.unique_id: overrides.get(t.key, hinted.get(t.unique_id, rows)) for t in tables}
    if any(n < 0 for n in counts.values()):
        msg = "row counts must be >= 0"
        raise DatasetGenError(msg)
    return counts, frozenset(t.unique_id for t in tables if t.key in overrides)


def _hinted(tables: Sequence[SourceTable], rows: int, log: DecisionLog) -> dict[str, int]:
    """Return rows that keep the ratios of the sizes in the catalog, the median one at `rows`."""
    sizes = {t.unique_id: t.size_hint for t in tables if t.size_hint is not None}
    middle = median_low(sizes.values()) if len(sizes) > 0 else 0
    if 2 * len(sizes) < len(tables) or middle <= 0:
        return {}
    scaled = {
        uid: max(1, round(rows * size / middle)) if rows > 0 else 0 for uid, size in sizes.items()
    }
    keys = {t.unique_id: t.key for t in tables}
    log.add(*(Decision(keys[u], None, f"{n} rows (catalog size hint)") for u, n in scaled.items()))
    return scaled


def topological_order(parents: Mapping[str, set[str]]) -> list[str]:
    """Sort the keys of `parents` so that each comes after the tables it maps to.

    Returns:
        The table ids.

    Raises:
        CyclicRelationshipError: If tables depend on each other in a cycle.
    """
    order: list[str] = []
    while len(order) < len(parents):
        ready = [uid for uid, deps in parents.items() if uid not in order and deps <= set(order)]
        if len(ready) == 0:
            cycle = sorted(set(parents) - set(order))
            msg = f"relationships between sources form a cycle: {cycle}"
            raise CyclicRelationshipError(msg)
        order.extend(ready)
    return order


def _resolve_relationships(
    table: SourceTable, tables: Sequence[SourceTable], warnings: list[DatasetGenWarning]
) -> SourceTable:
    by_id = {t.unique_id: t for t in tables}
    columns: list[ColumnSpec] = []
    for col in table.columns:
        rel = col.relationship
        if rel is not None:
            parent = by_id.get(rel.parent) if rel.parent is not None else None
            field = _find(parent.columns, rel.field) if parent is not None else None
            if parent is None or field is None:
                msg = (
                    f"{table.key}.{col.name}: {rel.to}.{rel.field} is not a selected source column"
                )
                warnings.append(UnresolvableRelationshipWarning(msg))
                columns.append(replace(col, relationship=None))
            else:
                columns.append(replace(col, relationship=replace(rel, field=field.name)))
        else:
            columns.append(col)
    return replace(table, columns=tuple(columns))


def _find(columns: Sequence[ColumnSpec], name: str) -> ColumnSpec | None:
    return next((c for c in columns if c.name.lower() == name.lower()), None)


def resolve_type(table: SourceTable, col: ColumnSpec, warnings: list[DatasetGenWarning]) -> SqlType:
    """Return the declared type, or warn and return a guess."""
    where = f"{table.key}.{col.name}"
    if col.data_type is None:
        inferred = infer_type(col.name)
        msg = f"{where} has no data_type; using {inferred.sql}. Document data_type in the YAML."
        warnings.append(UntypedColumnWarning(msg))
        return inferred
    parsed = parse_type(col.data_type)
    if parsed is None:
        warnings.append(
            UnknownTypeWarning(f"{where}: unknown type {col.data_type!r}; using VARCHAR")
        )
        return VARCHAR
    return parsed


def _guessed_types(scope: Scope) -> list[Decision]:
    """Return the types that no metadata gives."""
    table = scope.table
    return [
        Decision(
            table.key,
            col.name,
            f"typed {scope.types[col.name].sql}",
            ("it has no data_type", f"reads as {normalize(col.name)}")
            if col.data_type is None
            else (f"unknown type {col.data_type!r}",),
        )
        for col in table.columns
        if col.data_type is None or parse_type(col.data_type) is None
    ]


def _plan_table(scope: Scope, log: DecisionLog) -> TablePlan:
    table = scope.table
    shaped = shape_table(scope)
    log.add(*shaped.decisions)
    columns = _plan_columns(scope, shaped, log)
    ordered = order_dates(columns, {c.name for c in table.columns if c.meta.fakeit is not None})
    log.add(*(_ordering_decision(table, o) for o in ordered))
    after = {o.column: o.after for o in ordered if o.obstacle is None}
    labelled = tuple(
        replace(c, generator=f"{c.generator} after ({', '.join(after[c.name])})")
        if c.name in after
        else c
        for c in columns
    )
    formulas, calculated = plan_formulas(scope, labelled)
    dates, moved = plan_cross_dates(scope, labelled, ordered)
    log.add(*calculated, *moved)
    pks = [c.name for c in table.columns if c.primary_key]
    return TablePlan(
        table=table,
        rows=scope.rows,
        columns=labelled,
        checks=all_checks(table),
        primary_key=pks[0] if len(pks) == 1 else None,
        unique_sets=table.unique_sets,
        orderings=tuple(after.items()),
        spine=shaped.spine,
        formulas=formulas,
        dates=dates,
    )


def _plan_columns(scope: Scope, shaped: Shaped, log: DecisionLog) -> list[ColumnPlan]:
    """Return the plan of each column: from the spine if it has one, else from the metadata."""
    spine, pairs = shaped.spine, find_pairs(scope)
    drafts: dict[str, Draft] = {}
    plans: dict[str, ColumnPlan] = {}
    for index, spec in enumerate(scope.table.columns):
        if spine is not None and spec.name in spine.names:
            plans[spec.name] = spined(scope, spec, spine)
        else:
            drafts[spec.name] = draft(scope, index, spec, shaped.keys, pairs)
    for index, spec in enumerate(scope.table.columns):
        pointer = drafts[spec.name].pointer if spec.name in drafts else None
        why = None if pointer is None else _unpointable(drafts, pointer.target)
        if why is not None:
            matches = scope.matches.without(scope.ref(spec.name), why)
            drafts[spec.name] = draft(
                replace(scope, matches=matches), index, spec, shaped.keys, pairs
            )
    columns: list[ColumnPlan] = []
    for spec in scope.table.columns:
        if spec.name in plans:
            columns.append(plans[spec.name])
        else:
            log.add(*drafts[spec.name].decisions)
            columns.append(plan_column(drafts[spec.name]))
    return columns


def _unpointable(drafts: Mapping[str, Draft], target: str) -> str | None:
    """Return why rows cannot point to earlier rows by `target`, if they cannot.

    The target must be distinct and never NULL, so that no row points to itself or to a cycle.
    A target from a spine counts as neither.
    """
    found = drafts.get(target)
    is_key = found is not None and found.is_unique and found.not_null and len(found.partition) == 0
    return None if is_key else f"{target} may repeat or be NULL"


def _ordering_decision(table: SourceTable, ordering: Ordering) -> Decision:
    earlier = ", ".join(ordering.after)
    if ordering.obstacle is None:
        why = f"{ordering.column} names a later stage"
        return Decision(table.key, ordering.column, f"never before {earlier}", (why,))
    return Decision(
        table.key, ordering.column, f"may precede {earlier}", (ordering.obstacle,), rejected=True
    )
