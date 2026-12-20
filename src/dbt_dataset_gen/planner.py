from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

from dbt_dataset_gen.columns import ColumnPlan, plan_column
from dbt_dataset_gen.decisions import Decision, DecisionLog
from dbt_dataset_gen.drafting import draft
from dbt_dataset_gen.errors import (
    CyclicRelationshipError,
    DatasetGenError,
    DatasetGenWarning,
    UnknownTypeWarning,
    UnresolvableRelationshipWarning,
    UntypedColumnWarning,
)
from dbt_dataset_gen.inference.words import normalize
from dbt_dataset_gen.keys import key_unique_sets
from dbt_dataset_gen.lifecycle import Ordering, order_dates
from dbt_dataset_gen.manifest import ColumnSpec, SourceTable
from dbt_dataset_gen.matching import Catalog, add_soft_parents, declared_parents, match_columns
from dbt_dataset_gen.scope import Scope, all_checks
from dbt_dataset_gen.semantics import infer_type
from dbt_dataset_gen.sql import qualified
from dbt_dataset_gen.types import VARCHAR, SqlType, parse_type


@dataclass(frozen=True)
class TablePlan:
    """Everything needed to create, fill and validate one table."""

    table: SourceTable
    rows: int
    columns: tuple[ColumnPlan, ...]
    checks: tuple[str, ...]
    primary_key: str | None
    unique_sets: tuple[tuple[str, ...], ...]
    orderings: tuple[tuple[str, tuple[str, ...]], ...] = ()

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
    overrides = dict(rows_per_table) if rows_per_table is not None else {}
    keys = {t.key for t in tables}
    unknown = sorted(set(overrides) - keys)
    if len(unknown) > 0:
        msg = f"rows_per_table has unknown tables {unknown}; known: {sorted(keys)}"
        raise DatasetGenError(msg)
    counts = {t.unique_id: overrides.get(t.key, rows) for t in tables}
    if any(n < 0 for n in counts.values()):
        msg = "row counts must be >= 0"
        raise DatasetGenError(msg)
    if not 0 <= null_rate <= 1:
        msg = "null_rate must be between 0 and 1"
        raise DatasetGenError(msg)
    warnings: list[DatasetGenWarning] = []
    by_id = {t.unique_id: _resolve_relationships(t, tables, warnings) for t in tables}
    types = {
        uid: {c.name: resolve_type(t, c, warnings) for c in t.columns} for uid, t in by_id.items()
    }
    catalog = Catalog(by_id, types, counts)
    matches = match_columns(catalog, topological_order(declared_parents(by_id.values())))
    order = topological_order(add_soft_parents(catalog, matches.homes))
    log = DecisionLog() if log is None else log
    plans: list[TablePlan] = []
    for i, uid in enumerate(order):
        scope = Scope(by_id[uid], catalog, matches, tuple(order[:i]), warnings, null_rate)
        log.add(matches.histories.get(uid), *_guessed_types(scope))
        plans.append(_plan_table(scope, log))
        log.close(scope.table.key)
    return plans, warnings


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
    keys = key_unique_sets(scope)
    drafts = [draft(scope, index, spec, keys) for index, spec in enumerate(table.columns)]
    log.add(*(decision for d in drafts for decision in d.decisions))
    columns = [plan_column(d) for d in drafts]
    pks = [c.name for c in table.columns if c.primary_key]
    ordered = order_dates(columns, {c.name for c in table.columns if c.meta.fakeit is not None})
    log.add(*(_ordering_decision(table, o) for o in ordered))
    after = {o.column: o.after for o in ordered if o.obstacle is None}
    labelled = tuple(
        replace(c, generator=f"{c.generator} after ({', '.join(after[c.name])})")
        if c.name in after
        else c
        for c in columns
    )
    return TablePlan(
        table=table,
        rows=scope.rows,
        columns=labelled,
        checks=all_checks(table),
        primary_key=pks[0] if len(pks) == 1 else None,
        unique_sets=table.unique_sets,
        orderings=tuple(after.items()),
    )


def _ordering_decision(table: SourceTable, ordering: Ordering) -> Decision:
    earlier = ", ".join(ordering.after)
    if ordering.obstacle is None:
        why = f"{ordering.column} names a later stage"
        return Decision(table.key, ordering.column, f"never before {earlier}", (why,))
    return Decision(
        table.key, ordering.column, f"may precede {earlier}", (ordering.obstacle,), rejected=True
    )
