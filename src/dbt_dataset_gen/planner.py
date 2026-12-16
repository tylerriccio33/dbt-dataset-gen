from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

from dbt_dataset_gen.errors import (
    CyclicRelationshipError,
    DatasetGenError,
    DatasetGenWarning,
    ImpossibleConstraintError,
    UnknownTypeWarning,
    UnresolvableRelationshipWarning,
    UntypedColumnWarning,
)
from dbt_dataset_gen.manifest import ColumnSpec, SourceTable
from dbt_dataset_gen.semantics import choose, infer_type, normalize
from dbt_dataset_gen.sql import base36, ident, literal, qualified
from dbt_dataset_gen.types import VARCHAR, Family, SqlType, parse_type, power

F = Family
_UNLIMITED = 2**200
_TIME_CAPACITY = 86_400
_DATE_CAPACITY = 1_000_000


@dataclass(frozen=True)
class ForeignKey:
    parent: str
    field: str
    alias: str
    unique: bool
    keys_sql: str


@dataclass(frozen=True)
class ColumnPlan:
    name: str
    sql_type: SqlType
    generator: str
    expr: str
    not_null: bool
    unique: bool
    fk: ForeignKey | None = None
    accepted: tuple[str, ...] | None = None
    unique_sql: str | None = None
    force_sql: str | None = None


@dataclass(frozen=True)
class TablePlan:
    table: SourceTable
    rows: int
    columns: tuple[ColumnPlan, ...]
    checks: tuple[str, ...]
    primary_key: str | None
    unique_sets: tuple[tuple[str, ...], ...]
    orderings: tuple[tuple[str, tuple[str, ...]], ...] = ()

    @property
    def target(self) -> str:
        return qualified(self.table.schema, self.table.identifier)


def plan(
    tables: Sequence[SourceTable],
    rows: int,
    rows_per_table: Mapping[str, int] | None,
    null_rate: float,
) -> tuple[list[TablePlan], list[DatasetGenWarning]]:
    """Turn source specs into ordered, feasibility-checked generation plans."""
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
    plans = [
        _plan_table(by_id[uid], by_id, counts, null_rate, warnings)
        for uid in topological_order(list(by_id.values()))
    ]
    return plans, warnings


def topological_order(tables: Sequence[SourceTable]) -> list[str]:
    parents = {
        t.unique_id: {
            c.relationship.parent
            for c in t.columns
            if c.relationship is not None and c.relationship.parent is not None
        }
        for t in tables
    }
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


def _plan_table(
    table: SourceTable,
    by_id: Mapping[str, SourceTable],
    counts: Mapping[str, int],
    null_rate: float,
    warnings: list[DatasetGenWarning],
) -> TablePlan:
    rows = counts[table.unique_id]
    types = {c.name: resolve_type(table, c, warnings) for c in table.columns}
    unique_names, partitions, keyed = _unique_sets(table, by_id, counts, types, rows)
    columns: list[ColumnPlan] = []
    for index, spec in enumerate(table.columns):
        col = replace(spec, not_null=True) if spec.name in keyed else spec
        sql_type = types[col.name]
        unique = col.name in unique_names
        accepted = _accepted(table, col, sql_type)
        capacity = _capacity(sql_type, accepted)
        if unique and capacity < rows:
            msg = (
                f"{table.key}.{col.name} must be unique but only {capacity} distinct values fit "
                f"{sql_type.sql}{' with its accepted_values' if accepted is not None else ''}; "
                f"rows={rows}"
            )
            raise ImpossibleConstraintError(msg)
        fk = None
        if col.relationship is not None and col.relationship.parent is not None:
            parent = by_id[col.relationship.parent]
            if counts[parent.unique_id] == 0 and rows > 0:
                msg = f"{table.key}.{col.name} references {parent.key}, which has 0 rows"
                raise ImpossibleConstraintError(msg)
            fk = ForeignKey(
                parent.key,
                col.relationship.field,
                f"__fk_{index}",
                unique,
                _keys_sql(parent, col.relationship.field, sql_type, accepted, unique=unique),
            )
        columns.append(
            _plan_column(
                col,
                sql_type,
                rows=rows,
                null_rate=null_rate,
                unique=unique,
                fk=fk,
                accepted=accepted,
                partition=partitions.get(col.name),
            )
        )
    checks = tuple(c for col in table.columns for c in col.checks) + table.checks
    pks = [c.name for c in table.columns if c.primary_key]
    overridden = {c.name for c in table.columns if c.meta.fakeit is not None}
    orderings = _orderings(columns, overridden)
    after = dict(orderings)
    labelled = tuple(
        replace(c, generator=f"{c.generator} after ({', '.join(after[c.name])})")
        if c.name in after
        else c
        for c in columns
    )
    return TablePlan(
        table,
        rows,
        labelled,
        checks,
        pks[0] if len(pks) == 1 else None,
        table.unique_sets,
        orderings,
    )


# Lifecycle words, by stage; columns sharing the rest of their name are kept in stage order.
_STAGES: tuple[dict[str, int], ...] = (
    {
        **dict.fromkeys(("start", "begin", "from", "opened"), 0),
        **dict.fromkeys(("effective", "eff"), 1),
        **dict.fromkeys(
            ("end", "until", "to", "expiry", "expiration", "expires", "stop", "finish", "closed"),
            2,
        ),
    },
    {
        **dict.fromkeys(("created", "create", "inserted"), 0),
        **dict.fromkeys(("updated", "modified", "changed"), 1),
        **dict.fromkeys(("deleted", "removed"), 2),
    },
)


def _orderings(
    columns: Sequence[ColumnPlan], overridden: set[str]
) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """Pair date columns like start_dt/effective_dt/end_dt so later stages never precede earlier.

    Only plainly generated columns are moved; unique, keyed, related and enumerated values are
    final as generated, so they may only anchor others.
    """
    groups: dict[tuple[int, tuple[str, ...], str], list[tuple[int, ColumnPlan]]] = {}
    for col in columns:
        if col.sql_type.family not in {F.DATE, F.TIMESTAMP}:
            continue
        tokens = normalize(col.name).split("_")
        for family, stages in enumerate(_STAGES):
            ranks = [stages[t] for t in tokens if t in stages]
            if len(ranks) > 0:
                stem = tuple(t for t in tokens if t not in stages)
                key = (family, stem, col.sql_type.sql)
                groups.setdefault(key, []).append((ranks[-1], col))
                break
    orderings: list[tuple[int, str, tuple[str, ...]]] = []
    for members in groups.values():
        for rank, col in members:
            movable = (
                col.unique_sql is None
                and col.fk is None
                and col.accepted is None
                and col.name not in overridden
            )
            preds = tuple(c.name for r, c in members if r < rank and c.unique_sql is None)
            if movable and len(preds) > 0:
                orderings.append((rank, col.name, preds))
    return tuple((name, preds) for _, name, preds in sorted(orderings, key=lambda o: o[0]))


def _unique_sets(
    table: SourceTable,
    by_id: Mapping[str, SourceTable],
    counts: Mapping[str, int],
    types: Mapping[str, SqlType],
    rows: int,
) -> tuple[set[str], dict[str, tuple[str, ...]], set[str]]:
    """Make each unique set hold by keying it on one column.

    The key column is numbered within each combination of the set's other columns where its
    type allows, so the others keep a realistic spread; otherwise it is made unique outright.
    Key columns are NOT NULL because unique_combination_of_columns groups NULLs together.
    """
    unique_names = {c.name for c in table.columns if c.unique}
    partitions: dict[str, tuple[str, ...]] = {}
    keyed: set[str] = set()
    for group in table.unique_sets:
        whole = [n for n in group if n in unique_names and n not in partitions]
        nested = [n for n in group if n in partitions and set(partitions[n]) <= set(group)]
        if len(whole) > 0 or len(nested) > 0:
            keyed.add([*whole, *nested][0])
            continue
        name = _pick_unique(table, group, by_id=by_id, counts=counts, types=types, rows=rows)
        keyed.add(name)
        if name in partitions:
            del partitions[name]  # keys two sets: make it unique outright
            continue
        unique_names.add(name)
        others = tuple(n for n in group if n != name)
        # Numbering reads the other columns' generated values, so none may be renumbered too.
        linked = {name, *others} & {n for k, v in partitions.items() for n in (k, *v)}
        if types[name].family not in {F.STRING, F.UUID} and len(others) > 0 and len(linked) == 0:
            partitions[name] = others
    return unique_names - set(partitions), partitions, keyed


def _pick_unique(  # noqa: PLR0913
    table: SourceTable,
    group: tuple[str, ...],
    *,
    by_id: Mapping[str, SourceTable],
    counts: Mapping[str, int],
    types: Mapping[str, SqlType],
    rows: int,
) -> str:
    columns = {c.name: c for c in table.columns}
    for name in group:
        col = columns[name]
        if col.relationship is None:
            accepted = _accepted(table, col, types[col.name])
            if _capacity(types[col.name], accepted) >= rows:
                return col.name
    for name in group:
        rel = columns[name].relationship
        if (
            rel is not None
            and rel.parent is not None
            and counts[by_id[rel.parent].unique_id] >= rows
        ):
            return name
    msg = f"{table.key}: no column of unique set {list(group)} can hold {rows} distinct values"
    raise ImpossibleConstraintError(msg)


def _accepted(table: SourceTable, col: ColumnSpec, sql_type: SqlType) -> tuple[str, ...] | None:
    if col.accepted_values is None:
        return None
    values = col.accepted_values
    if sql_type.family == F.STRING and sql_type.length is not None:
        values = tuple(v for v in values if len(str(v)) <= sql_type.length)
    if len(values) == 0:
        msg = f"{table.key}.{col.name}: no accepted_values fit {sql_type.sql}"
        raise ImpossibleConstraintError(msg)
    return tuple(f"CAST({literal(v)} AS {sql_type.sql})" for v in dict.fromkeys(values))


_FIXED_CAPACITY = {F.BOOL: 2, F.TIME: _TIME_CAPACITY - 1, F.DATE: _DATE_CAPACITY}


def _capacity(sql_type: SqlType, accepted: tuple[str, ...] | None) -> int:
    if accepted is not None:
        return len(accepted)
    if sql_type.family == F.INT:
        return power(2, sql_type.bits)
    if sql_type.family == F.DECIMAL:
        return power(10, sql_type.precision) - 1
    if sql_type.family == F.STRING and sql_type.length is not None:
        return power(36, min(sql_type.length, 64))
    return _FIXED_CAPACITY.get(sql_type.family, _UNLIMITED)


def _keys_sql(
    parent: SourceTable,
    field: str,
    sql_type: SqlType,
    accepted: tuple[str, ...] | None,
    *,
    unique: bool,
) -> str:
    filters = ["k IS NOT NULL"]
    if sql_type.family == F.STRING and sql_type.length is not None:
        filters.append(f"length(k) <= {sql_type.length}")
    if accepted is not None:
        filters.append(f"k IN ({', '.join(accepted)})")
    order = " ORDER BY random()" if unique else ""
    return (
        f"SELECT list(k{order}) AS keys FROM (SELECT DISTINCT TRY_CAST({ident(field)} AS "
        f"{sql_type.sql}) AS k FROM {qualified(parent.schema, parent.identifier)}) "
        f"WHERE {' AND '.join(filters)}"
    )


def _plan_column(  # noqa: PLR0913
    col: ColumnSpec,
    sql_type: SqlType,
    *,
    rows: int,
    null_rate: float,
    unique: bool,
    fk: ForeignKey | None,
    accepted: tuple[str, ...] | None,
    partition: tuple[str, ...] | None = None,
) -> ColumnPlan:
    not_null = col.not_null or col.primary_key
    if fk is not None:
        label = f"relationship({fk.parent}.{fk.field})"
        expr = f"{fk.alias}.keys[1 + CAST(floor(random() * len({fk.alias}.keys)) AS BIGINT)]"
    elif accepted is not None:
        label = "accepted_values"
        expr = f"[{', '.join(accepted)}][1 + CAST(floor(random() * {len(accepted)}) AS BIGINT)]"
    else:
        generator = choose(col.name, sql_type, col.meta)
        label = generator.name
        expr = _fit_length(f"CAST({generator.sql} AS {sql_type.sql})", sql_type)
    rate = null_rate if col.meta.null_rate is None else col.meta.null_rate
    if not not_null and rate > 0:
        expr = f"CASE WHEN random() < {rate!r} THEN NULL ELSE {expr} END"
    unique_sql, force_sql = None, None
    if partition is not None:
        over = ", ".join(ident(n) for n in partition)
        pos = f"row_number() OVER (PARTITION BY {over} ORDER BY __rn)"
        unique_sql = f"CAST({_sequence(sql_type, rows, pos)} AS {sql_type.sql})"
        label = f"sequence per ({', '.join(partition)})"
    elif unique:
        unique_sql, force_sql = _unique_sql(col.name, sql_type, rows, fk, accepted)
        if force_sql is None and fk is None and accepted is None:
            label = "sequence"
    return ColumnPlan(
        col.name, sql_type, label, expr, not_null, unique, fk, accepted, unique_sql, force_sql
    )


def _fit_length(expr: str, sql_type: SqlType) -> str:
    if sql_type.length is None:
        return expr
    expr = f"left({expr}, {sql_type.length})"
    return f"rpad({expr}, {sql_type.length}, ' ')" if sql_type.fixed else expr


def _unique_sql(
    name: str,
    sql_type: SqlType,
    rows: int,
    fk: ForeignKey | None,
    accepted: tuple[str, ...] | None,
) -> tuple[str, str | None]:
    col = ident(name)
    pos = "__pos"
    force = None
    if fk is not None:
        value = f"__u{fk.alias}.keys[{pos}]"
    elif accepted is not None:
        value = f"[{', '.join(accepted)}][{pos}]"
    elif sql_type.family in {F.STRING, F.UUID}:
        replacement = _suffixed(col, sql_type, rows)
        first = f"row_number() OVER (PARTITION BY {col} ORDER BY __rn) = 1"
        value = f"CASE WHEN {first} THEN {col} ELSE {replacement} END"
        force = f"CASE WHEN {col} IS NULL THEN NULL ELSE {replacement} END"
    else:
        value = f"CAST({_sequence(sql_type, rows, pos)} AS {sql_type.sql})"
    return f"CASE WHEN {col} IS NULL THEN NULL ELSE {value} END", force


def _suffixed(col: str, sql_type: SqlType, rows: int) -> str:
    if sql_type.family == F.UUID:
        return "CAST(printf('00000000-0000-4000-8000-%012x', __pos) AS UUID)"
    width = 1
    while power(36, width) < rows:
        width += 1
    suffix = base36("__pos - 1", width)
    if sql_type.length is None:
        return f"{col} || '-' || {suffix}"
    keep = sql_type.length - width
    prefix = f"left({col}, {keep})"
    if sql_type.fixed:
        prefix = f"rpad({prefix}, {keep}, ' ')"
    return f"{prefix} || {suffix}"


_SEQUENCES = {
    F.BOOL: "[TRUE, FALSE][{pos}]",
    F.DATE: "current_date - CAST({pos} AS INTEGER)",
    F.TIMESTAMP: "CAST(date_trunc('second', now()) AS TIMESTAMP)"
    " - to_seconds(CAST({pos} AS BIGINT))",
    F.TIME: "TIME '00:00:00' + to_seconds(CAST({pos} AS BIGINT))",
    F.JSON: "to_json({pos})",
    F.BLOB: "CAST(CAST({pos} AS VARCHAR) AS BLOB)",
    F.INTERVAL: "to_seconds(CAST({pos} AS BIGINT))",
}


def _sequence(sql_type: SqlType, rows: int, pos: str) -> str:
    """SQL for the `pos`-th (1-based) distinct value of `sql_type`."""
    if sql_type.family == F.INT:
        low, high = sql_type.int_range
        return pos if rows <= high else f"{low} + ({pos}) - 1"
    if sql_type.family == F.DECIMAL:
        scale = sql_type.scale
        digits = sql_type.precision - scale
        return pos if rows < power(10, digits) else f"({pos}) / {power(10, scale)}"
    return _SEQUENCES.get(sql_type.family, "{pos}").format(pos=pos)
