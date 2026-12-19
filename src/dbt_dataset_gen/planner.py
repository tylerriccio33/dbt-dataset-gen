from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from operator import itemgetter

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
    """The parent column to sample from; `keys_sql` lists its usable values as `keys`."""

    parent: str
    field: str
    alias: str
    unique: bool
    keys_sql: str


@dataclass(frozen=True)
class ColumnPlan:
    """The SQL that generates a column.

    `expr` makes a candidate value. `unique_sql` replaces duplicates of it, and `force_sql`
    replaces every value when `unique_sql` is not enough.
    """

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
) -> tuple[list[TablePlan], list[DatasetGenWarning]]:
    """Turn source specs into feasible plans.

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
    plans: list[TablePlan] = []
    for uid in topological_order(list(by_id.values())):
        table = by_id[uid]
        types = {c.name: resolve_type(table, c, warnings) for c in table.columns}
        plans.append(_plan_table(_Scope(table, types, by_id, counts), null_rate))
    return plans, warnings


def topological_order(tables: Sequence[SourceTable]) -> list[str]:
    """Sort tables so that parents come before their children.

    Returns:
        The table ids.

    Raises:
        CyclicRelationshipError: If tables reference each other in a cycle.
    """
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


@dataclass(frozen=True)
class _Scope:
    """A table to plan, with the sources and row counts it can refer to."""

    table: SourceTable
    types: Mapping[str, SqlType]
    by_id: Mapping[str, SourceTable]
    counts: Mapping[str, int]

    @property
    def rows(self) -> int:
        return self.counts[self.table.unique_id]


@dataclass(frozen=True)
class _Keys:
    """How the unique sets hold: distinct columns, numbered columns and NOT NULL columns.

    `partitions` maps a numbered column to the columns it restarts for.
    """

    unique: set[str]
    partitions: dict[str, tuple[str, ...]]
    not_null: set[str]


@dataclass(frozen=True)
class _Draft:
    """The resolved requirements on a column, before the choice of SQL."""

    spec: ColumnSpec
    sql_type: SqlType
    rows: int
    unique: bool
    accepted: tuple[str, ...] | None
    fk: ForeignKey | None
    partition: tuple[str, ...] | None


def _plan_table(scope: _Scope, null_rate: float) -> TablePlan:
    table = scope.table
    keys = _unique_sets(scope)
    columns = [_plan_column(_draft(scope, spec, keys), null_rate) for spec in table.columns]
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
        table=table,
        rows=scope.rows,
        columns=labelled,
        checks=tuple(c for col in table.columns for c in col.checks) + table.checks,
        primary_key=pks[0] if len(pks) == 1 else None,
        unique_sets=table.unique_sets,
        orderings=orderings,
    )


def _draft(scope: _Scope, spec: ColumnSpec, keys: _Keys) -> _Draft:
    sql_type = scope.types[spec.name]
    accepted = _accepted(scope.table, spec, sql_type)
    draft = _Draft(
        spec=replace(spec, not_null=True) if spec.name in keys.not_null else spec,
        sql_type=sql_type,
        rows=scope.rows,
        unique=spec.name in keys.unique,
        accepted=accepted,
        fk=None,
        partition=keys.partitions.get(spec.name),
    )
    capacity = _capacity(sql_type, accepted)
    if draft.unique and capacity < scope.rows:
        msg = (
            f"{scope.table.key}.{spec.name} must be unique but only {capacity} distinct values fit "
            f"{sql_type.sql}{' with its accepted_values' if accepted is not None else ''}; "
            f"rows={scope.rows}"
        )
        raise ImpossibleConstraintError(msg)
    return replace(draft, fk=_foreign_key(scope, draft))


def _foreign_key(scope: _Scope, draft: _Draft) -> ForeignKey | None:
    rel = draft.spec.relationship
    if rel is None or rel.parent is None:
        return None
    parent = scope.by_id[rel.parent]
    if scope.counts[parent.unique_id] == 0 and scope.rows > 0:
        msg = f"{scope.table.key}.{draft.spec.name} references {parent.key}, which has 0 rows"
        raise ImpossibleConstraintError(msg)
    index = [c.name for c in scope.table.columns].index(draft.spec.name)
    return ForeignKey(
        parent.key, rel.field, f"__fk_{index}", draft.unique, _keys_sql(parent, rel.field, draft)
    )


# Lifecycle words, by stage. Columns that share the rest of their name keep the stage order.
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

    Unique, keyed, related and enumerated values are final, so they can only anchor others.

    Returns:
        Each column to move, with the columns it must follow.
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
    return tuple((name, preds) for _, name, preds in sorted(orderings, key=itemgetter(0)))


def _unique_sets(scope: _Scope) -> _Keys:
    """Make each unique set hold by keying it on one column.

    The key column counts up within each combination of the set's other columns, if its type
    allows. The others then keep a realistic spread. Otherwise the key column itself is unique.
    Key columns are NOT NULL because unique_combination_of_columns groups NULLs together.

    Returns:
        The columns that carry the unique sets.
    """
    table = scope.table
    unique_names = {c.name for c in table.columns if c.unique}
    partitions: dict[str, tuple[str, ...]] = {}
    keyed: set[str] = set()
    for group in table.unique_sets:
        whole = [n for n in group if n in unique_names and n not in partitions]
        nested = [n for n in group if n in partitions and set(partitions[n]) <= set(group)]
        if len(whole) > 0 or len(nested) > 0:
            keyed.add([*whole, *nested][0])
            continue
        name = _pick_unique(scope, group)
        keyed.add(name)
        if name in partitions:
            del partitions[name]  # keys two sets: make it unique outright
            continue
        unique_names.add(name)
        others = tuple(n for n in group if n != name)
        # Numbering reads the other columns' generated values, so it must not renumber them too.
        linked = {name, *others} & {n for k, v in partitions.items() for n in (k, *v)}
        numberable = scope.types[name].family not in {F.STRING, F.UUID}
        if numberable and len(others) > 0 and len(linked) == 0:
            partitions[name] = others
    return _Keys(unique_names - set(partitions), partitions, keyed)


def _pick_unique(scope: _Scope, group: tuple[str, ...]) -> str:
    columns = {c.name: c for c in scope.table.columns}
    for name in group:
        col = columns[name]
        if col.relationship is None:
            accepted = _accepted(scope.table, col, scope.types[name])
            if _capacity(scope.types[name], accepted) >= scope.rows:
                return name
    for name in group:
        rel = columns[name].relationship
        if rel is not None and rel.parent is not None and scope.counts[rel.parent] >= scope.rows:
            return name
    msg = (
        f"{scope.table.key}: no column of unique set {list(group)} can hold "
        f"{scope.rows} distinct values"
    )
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


def _keys_sql(parent: SourceTable, field: str, child: _Draft) -> str:
    sql_type = child.sql_type
    filters = ["k IS NOT NULL"]
    if sql_type.family == F.STRING and sql_type.length is not None:
        filters.append(f"length(k) <= {sql_type.length}")
    if child.accepted is not None:
        filters.append(f"k IN ({', '.join(child.accepted)})")
    order = " ORDER BY random()" if child.unique else ""
    return (
        f"SELECT list(k{order}) AS keys FROM (SELECT DISTINCT TRY_CAST({ident(field)} AS "  # ruff: ignore[suspicious-sql-string-construction]
        f"{sql_type.sql}) AS k FROM {qualified(parent.schema, parent.identifier)}) "
        f"WHERE {' AND '.join(filters)}"
    )


def _plan_column(draft: _Draft, null_rate: float) -> ColumnPlan:
    spec, sql_type = draft.spec, draft.sql_type
    label, expr = _candidate(draft)
    not_null = spec.not_null or spec.primary_key
    rate = null_rate if spec.meta.null_rate is None else spec.meta.null_rate
    if not not_null and rate > 0:
        expr = f"CASE WHEN random() < {rate!r} THEN NULL ELSE {expr} END"
    unique_sql, force_sql = None, None
    if draft.partition is not None:
        over = ", ".join(ident(n) for n in draft.partition)
        pos = f"row_number() OVER (PARTITION BY {over} ORDER BY __rn)"
        unique_sql = f"CAST({_sequence(sql_type, draft.rows, pos)} AS {sql_type.sql})"
        label = f"sequence per ({', '.join(draft.partition)})"
    elif draft.unique:
        unique_sql, force_sql = _unique_sql(draft)
        if force_sql is None and draft.fk is None and draft.accepted is None:
            label = "sequence"
    return ColumnPlan(
        name=spec.name,
        sql_type=sql_type,
        generator=label,
        expr=expr,
        not_null=not_null,
        unique=draft.unique,
        fk=draft.fk,
        accepted=draft.accepted,
        unique_sql=unique_sql,
        force_sql=force_sql,
    )


def _candidate(draft: _Draft) -> tuple[str, str]:
    """Return the generator label and the SQL for a random value."""
    sql_type = draft.sql_type
    if draft.fk is not None:
        keys = f"{draft.fk.alias}.keys"
        label = f"relationship({draft.fk.parent}.{draft.fk.field})"
        return label, f"{keys}[1 + CAST(floor(random() * len({keys})) AS BIGINT)]"
    if draft.accepted is not None:
        size = len(draft.accepted)
        values = ", ".join(draft.accepted)
        return "accepted_values", f"[{values}][1 + CAST(floor(random() * {size}) AS BIGINT)]"
    generator = choose(draft.spec.name, sql_type, draft.spec.meta)
    return generator.name, _fit_length(f"CAST({generator.sql} AS {sql_type.sql})", sql_type)


def _fit_length(expr: str, sql_type: SqlType) -> str:
    if sql_type.length is None:
        return expr
    expr = f"left({expr}, {sql_type.length})"
    return f"rpad({expr}, {sql_type.length}, ' ')" if sql_type.fixed else expr


def _unique_sql(draft: _Draft) -> tuple[str, str | None]:
    """Return `unique_sql` and `force_sql` for a column that is unique on its own."""
    sql_type = draft.sql_type
    col = ident(draft.spec.name)
    pos = "__pos"
    force = None
    if draft.fk is not None:
        value = f"__u{draft.fk.alias}.keys[{pos}]"
    elif draft.accepted is not None:
        value = f"[{', '.join(draft.accepted)}][{pos}]"
    elif sql_type.family in {F.STRING, F.UUID}:
        replacement = _suffixed(col, sql_type, draft.rows)
        first = f"row_number() OVER (PARTITION BY {col} ORDER BY __rn) = 1"
        value = f"CASE WHEN {first} THEN {col} ELSE {replacement} END"
        force = f"CASE WHEN {col} IS NULL THEN NULL ELSE {replacement} END"
    else:
        value = f"CAST({_sequence(sql_type, draft.rows, pos)} AS {sql_type.sql})"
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
    """Return SQL for the `pos`-th (1-based) distinct value of `sql_type`."""
    if sql_type.family == F.INT:
        low, high = sql_type.int_range
        return pos if rows <= high else f"{low} + ({pos}) - 1"
    if sql_type.family == F.DECIMAL:
        scale = sql_type.scale
        digits = sql_type.precision - scale
        return pos if rows < power(10, digits) else f"({pos}) / {power(10, scale)}"
    return _SEQUENCES.get(sql_type.family, "{pos}").format(pos=pos)
