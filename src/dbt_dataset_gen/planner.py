import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace

from dbt_dataset_gen.columns import ColumnPlan, Draft, ForeignKey, Peer, Role, plan_column
from dbt_dataset_gen.errors import (
    CyclicRelationshipError,
    DatasetGenError,
    DatasetGenWarning,
    ImpossibleConstraintError,
    RepeatingIdWarning,
    UnknownTypeWarning,
    UnresolvableRelationshipWarning,
    UntypedColumnWarning,
)
from dbt_dataset_gen.lifecycle import order_dates
from dbt_dataset_gen.manifest import ColumnSpec, SourceTable
from dbt_dataset_gen.matching import (
    Catalog,
    Matches,
    add_soft_parents,
    declared_parents,
    match_columns,
)
from dbt_dataset_gen.semantics import CODE_FAMILIES, infer_type, is_code, is_id
from dbt_dataset_gen.sequences import TEXTUAL, capacity, peer_values
from dbt_dataset_gen.sql import literal, qualified
from dbt_dataset_gen.types import VARCHAR, Family, SqlType, parse_type

F = Family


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
    types = {
        uid: {c.name: resolve_type(t, c, warnings) for c in t.columns} for uid, t in by_id.items()
    }
    catalog = Catalog(by_id, types, counts)
    matches = match_columns(catalog, topological_order(declared_parents(by_id.values())))
    order = topological_order(add_soft_parents(catalog, matches.homes))
    plans = [
        _plan_table(_Scope(by_id[uid], catalog, matches, tuple(order[:i]), warnings), null_rate)
        for i, uid in enumerate(order)
    ]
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


@dataclass(frozen=True)
class _Scope:
    """A table to plan, with the sources it can refer to and the tables written before it."""

    table: SourceTable
    catalog: Catalog
    matches: Matches
    earlier: tuple[str, ...]
    warnings: list[DatasetGenWarning]

    @property
    def types(self) -> Mapping[str, SqlType]:
        return self.catalog.types[self.table.unique_id]

    @property
    def rows(self) -> int:
        return self.catalog.counts[self.table.unique_id]

    @property
    def is_scd(self) -> bool:
        return self.table.unique_id in self.matches.scds

    def is_demanded(self, name: str) -> bool:
        return (self.table.unique_id, name) in self.matches.demanded


@dataclass(frozen=True)
class _Keys:
    """How the unique sets hold: distinct columns, numbered columns and NOT NULL columns.

    `partitions` maps a numbered column to the columns it restarts for.
    """

    unique: set[str]
    partitions: dict[str, tuple[str, ...]]
    not_null: set[str]


def _plan_table(scope: _Scope, null_rate: float) -> TablePlan:
    table = scope.table
    keys = _unique_sets(scope)
    columns = [
        plan_column(_draft(scope, index, spec, keys), null_rate)
        for index, spec in enumerate(table.columns)
    ]
    pks = [c.name for c in table.columns if c.primary_key]
    overridden = {c.name for c in table.columns if c.meta.fakeit is not None}
    orderings = order_dates(columns, overridden)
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
        checks=_checks(table),
        primary_key=pks[0] if len(pks) == 1 else None,
        unique_sets=table.unique_sets,
        orderings=orderings,
    )


def _checks(table: SourceTable) -> tuple[str, ...]:
    return tuple(c for col in table.columns for c in col.checks) + table.checks


def _draft(scope: _Scope, index: int, spec: ColumnSpec, keys: _Keys) -> Draft:
    table, sql_type = scope.table, scope.types[spec.name]
    accepted = _accepted(table, spec, sql_type)
    room = capacity(sql_type, accepted)
    if spec.name in keys.unique and room < scope.rows:
        msg = (
            f"{table.key}.{spec.name} must be unique but only {room} distinct values fit "
            f"{sql_type.sql}{' with its accepted_values' if accepted is not None else ''}; "
            f"rows={scope.rows}"
        )
        raise ImpossibleConstraintError(msg)
    role = _role(scope, spec, keys)
    fk, fk_pool = _foreign_key(scope, spec, accepted, unique=role == Role.UNIQUE)
    partition = keys.partitions.get(spec.name, ())
    settled = fk is not None or accepted is not None or len(partition) > 0
    return Draft(
        spec=replace(spec, not_null=spec.not_null or spec.name in keys.not_null),
        sql_type=sql_type,
        rows=scope.rows,
        index=index,
        length=scope.matches.length(spec.name),
        role=role,
        accepted=accepted,
        fk=fk,
        fk_pool=fk_pool,
        partition=partition,
        peer=None if settled else _peer(scope, spec, role),
        is_checked=_is_checked(table, spec.name),
    )


def _role(scope: _Scope, spec: ColumnSpec, keys: _Keys) -> Role:
    """Return what the name makes of a column that has no stronger metadata."""
    name, sql_type = spec.name, scope.types[spec.name]
    if name in keys.unique:
        return Role.UNIQUE
    if spec.relationship is not None or spec.accepted_values is not None or name in keys.partitions:
        return Role.PLAIN
    if is_id(name):
        return _id_role(scope, spec)
    free = not (spec.meta.is_tuned or scope.is_demanded(name) or _is_checked(scope.table, name))
    if is_code(name) and free and sql_type.family in CODE_FAMILIES:
        return Role.CODE
    return Role.PLAIN


def _id_role(scope: _Scope, spec: ColumnSpec) -> Role:
    """Return `UNIQUE` for the id of the table itself, unless metadata or its type prevents it."""
    table, sql_type = scope.table, scope.types[spec.name]
    if spec.meta.is_tuned and sql_type.family not in TEXTUAL:
        return Role.PLAIN
    repeats = scope.is_scd or any(spec.name in group for group in table.unique_sets)
    checked = _is_checked(table, spec.name)
    demanded = scope.is_demanded(spec.name)
    owned = (table.unique_id, spec.name) in scope.matches.owned
    if not (repeats or owned or demanded or checked):
        return Role.FOREIGN
    room = capacity(sql_type)
    if not repeats and (owned or demanded):
        if not checked and room >= scope.rows:
            return Role.UNIQUE
        reason = (
            "a check constraint limits it"
            if checked
            else f"{sql_type.sql} holds only {room} distinct values; rows={scope.rows}"
        )
        scope.warnings.append(
            RepeatingIdWarning(f"{table.key}.{spec.name} is not unique: {reason}")
        )
    return Role.PLAIN if checked or demanded else Role.REPEATING


def _is_checked(table: SourceTable, name: str) -> bool:
    """Return whether a check limits the column by more than `> 0` or `is not null`."""
    word = rf"(?<!\w){re.escape(name)}(?!\w)"
    harmless = rf"\W*{word}\W*(?:>\s*0|>=\s*[01]|is\s+not\s+null)\W*"
    return any(
        re.search(word, check, re.IGNORECASE) is not None
        and re.fullmatch(harmless, check, re.IGNORECASE) is None
        for check in _checks(table)
    )


def _peer(scope: _Scope, spec: ColumnSpec, role: Role) -> Peer | None:
    """Return the column to share values with, if the metadata lets the two agree."""
    sql_type = scope.types[spec.name]
    ref = scope.matches.peer((scope.table.unique_id, spec.name), scope.earlier)
    if ref is None or sql_type.family == F.BOOL:
        return None
    if role != Role.UNIQUE and scope.is_demanded(spec.name):
        return None
    uid, name = ref
    table = scope.catalog.tables[uid]
    meta = next(c.meta for c in table.columns if c.name == name)
    if spec.meta.is_tuned and spec.meta.generator != meta.generator:
        return None
    target = qualified(table.schema, table.identifier)
    return Peer(f"shared({table.key}.{name})", peer_values(target, name, sql_type))


def _foreign_key(
    scope: _Scope, spec: ColumnSpec, accepted: tuple[str, ...] | None, *, unique: bool
) -> tuple[ForeignKey | None, str]:
    """Find the parent of a column.

    Returns:
        The foreign key and the query for the parent values it can use.

    Raises:
        ImpossibleConstraintError: If the parent has no rows.
    """
    rel = spec.relationship
    if rel is None or rel.parent is None:
        return None, ""
    parent = scope.catalog.tables[rel.parent]
    if scope.catalog.counts[parent.unique_id] == 0 and scope.rows > 0:
        msg = f"{scope.table.key}.{spec.name} references {parent.key}, which has 0 rows"
        raise ImpossibleConstraintError(msg)
    target = qualified(parent.schema, parent.identifier)
    values = peer_values(target, rel.field, scope.types[spec.name])
    where = "" if accepted is None else f" WHERE k IN ({', '.join(accepted)})"
    order = " ORDER BY random()" if unique else ""
    pool = f"SELECT list(k{order}) FROM ({values}){where}"  # ruff: ignore[suspicious-sql-string-construction]
    return ForeignKey(parent.key, rel.field), pool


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
    free = {c.name for c in table.columns if c.relationship is None and c.accepted_values is None}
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
        numberable = scope.types[name].family not in TEXTUAL and name in free
        if numberable and len(others) > 0 and len(linked) == 0:
            partitions[name] = others
    return _Keys(unique_names - set(partitions), partitions, keyed)


def _pick_unique(scope: _Scope, group: tuple[str, ...]) -> str:
    columns = {c.name: c for c in scope.table.columns}
    for name in sorted(group, key=lambda n: _key_rank(scope, n)):
        col = columns[name]
        if col.relationship is None:
            accepted = _accepted(scope.table, col, scope.types[name])
            if capacity(scope.types[name], accepted) >= scope.rows:
                return name
    for name in group:
        rel = columns[name].relationship
        counts = scope.catalog.counts
        if rel is not None and rel.parent is not None and counts[rel.parent] >= scope.rows:
            return name
    msg = (
        f"{scope.table.key}: no column of unique set {list(group)} can hold "
        f"{scope.rows} distinct values"
    )
    raise ImpossibleConstraintError(msg)


def _key_rank(scope: _Scope, name: str) -> int:
    """Return the sort key of a column that can key a unique set, so that ids still repeat."""
    numberable = scope.types[name].family not in TEXTUAL
    if scope.is_demanded(name):
        # Numbering within the other columns would leave too few values for its children.
        return 5 if numberable else 0
    if is_code(name):
        return 4
    if is_id(name):
        return 3 if scope.is_scd else 1
    return 0 if numberable else 2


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
