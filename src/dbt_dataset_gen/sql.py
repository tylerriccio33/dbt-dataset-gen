from __future__ import annotations

import math
from typing import TYPE_CHECKING

from dbt_dataset_gen.inference.words import is_past_event

if TYPE_CHECKING:
    from collections.abc import Sequence

    import duckdb

    from dbt_dataset_gen.crossdates import CrossDates
    from dbt_dataset_gen.inference.arithmetic import Formula, Part
    from dbt_dataset_gen.planner import TablePlan

# The library exists to build SQL, so modules here suppress Ruff's SQL injection rule per line.
# Names pass through `ident` and values through `literal`. Checks are the user's own SQL.


def ident(name: str) -> str:
    """Return `name` as a quoted SQL identifier."""
    return '"' + name.replace('"', '""') + '"'


def qualified(schema: str, name: str) -> str:
    """Return the quoted `schema.name`."""
    return f"{ident(schema)}.{ident(name)}"


def literal(value: object) -> str:
    """Return `value` as an escaped SQL literal."""
    if value is None:
        return "NULL"
    if isinstance(value, bool):
        return "TRUE" if value else "FALSE"
    if isinstance(value, int):
        return str(value)
    if isinstance(value, float):
        return repr(value) if math.isfinite(value) else f"CAST('{value}' AS DOUBLE)"
    return "'" + str(value).replace("'", "''") + "'"


def base36(position: str, width: int) -> str:
    """Return SQL that renders `position`, a BIGINT expression, as fixed-width base36."""
    digits = "'0123456789abcdefghijklmnopqrstuvwxyz'"
    return (
        f"array_to_string(list_transform(range({width} - 1, -1, -1), lambda k: "
        f"substr({digits}, CAST(floor(({position}) / pow(36, k)) AS BIGINT) % 36 + 1, 1)), '')"
    )


POOLS = "__dsg_pools"
STAGE = "__dsg_stage"
FINAL = "__dsg_final"
SPINE = "__dsg_spine"


def create_table(plan: TablePlan) -> str:
    """Return the DDL for the target table, with its NOT NULL and key constraints."""
    parts = [
        f"{ident(c.name)} {c.sql_type.sql}{' NOT NULL' if c.not_null else ''}" for c in plan.columns
    ]
    # DuckDB cannot index INTERVAL; uniqueness is still generated and validated.
    unindexable = {c.name for c in plan.columns if c.sql_type.sql == "INTERVAL"}
    keys = [(c.name,) for c in plan.columns if c.unique and c.name != plan.primary_key]
    parts.extend(
        f"UNIQUE ({', '.join(ident(n) for n in group)})"
        for group in [*keys, *plan.unique_sets]
        if unindexable.isdisjoint(group)
    )
    if plan.primary_key is not None and plan.primary_key not in unindexable:
        parts.append(f"PRIMARY KEY ({ident(plan.primary_key)})")
    return f"CREATE OR REPLACE TABLE {plan.target} ({', '.join(parts)})"


def create_pools(plan: TablePlan) -> str | None:
    """Return DDL for the one-row table of values that columns draw from, if any do."""
    pools = [
        f"({c.pool}) AS {pool_name(i)}" for i, c in enumerate(plan.columns) if c.pool is not None
    ]
    if len(pools) == 0:
        return None
    return f"CREATE OR REPLACE TEMP TABLE {POOLS} AS SELECT {', '.join(pools)}"


def pool_name(index: int) -> str:
    """Return the name of the pool of the column at `index`."""
    return f"__k{index}"


def stage_select(plan: TablePlan, start: int, stop: int) -> str:
    """Return a query that generates the candidate rows `start` to `stop`.

    Each `__row` is a row to fill. With a spine, several candidates compete for each of its rows.
    """
    exprs = ", ".join(f"{c.expr} AS {ident(c.name)}" for c in plan.columns)
    source, row = f"range({start}, {stop}) AS r(i)", "r.i + 1"
    if plan.spine is not None:
        source += f" JOIN {SPINE} AS s ON s.__pos = r.i % {max(plan.rows, 1)} + 1"
        row = "s.__pos"
    return f"SELECT r.i + 1 AS __rn, {row} AS __row, {exprs} FROM {source}"  # ruff: ignore[suspicious-sql-string-construction]


def final_select(plan: TablePlan, rows: int) -> str:
    """Return a query that makes unique columns distinct in the first `rows` staged rows.

    `__pos` numbers the rows that it returns.
    """
    exprs = ", ".join(
        f"{ident(c.name) if c.unique_sql is None else c.unique_sql} AS {ident(c.name)}"
        for c in plan.columns
    )
    # The first candidate for a row fills it.
    first = "QUALIFY row_number() OVER (PARTITION BY __row ORDER BY __rn) = 1"
    ranked = (
        f"SELECT *, row_number() OVER (ORDER BY __row) AS __pos FROM (SELECT * FROM {STAGE} "  # ruff: ignore[suspicious-sql-string-construction]
        f"{first if plan.spine is not None else ''} ORDER BY __row LIMIT {rows})"
    )
    return f"SELECT __pos, {exprs} FROM ({ranked})"  # ruff: ignore[suspicious-sql-string-construction]


def pointer_updates(plan: TablePlan) -> list[str]:
    """Return statements that point each pointer at an earlier final row, or leave it NULL.

    The first row has no earlier one. A value that the column cannot hold stays NULL.
    """
    found: list[str] = []
    for col in plan.columns:
        if col.pointer is None:
            continue
        name, target = ident(col.name), ident(col.pointer.target)
        value = f"TRY_CAST(p.v AS {col.sql_type.sql})"
        if col.sql_type.length is not None:
            value = (
                f"CASE WHEN length(CAST(p.v AS VARCHAR)) <= {col.sql_type.length} THEN {value} END"
            )
        pick = (
            f"CASE WHEN __pos > 1 AND random() >= {col.pointer.null_rate!r} "
            "THEN 1 + CAST(floor(random() * (__pos - 1)) AS BIGINT) END"
        )
        found.append(
            f"CREATE OR REPLACE TEMP TABLE {FINAL} AS SELECT c.* EXCLUDE (__pick) "  # ruff: ignore[suspicious-sql-string-construction]
            f"REPLACE ({value} AS {name}) FROM (SELECT *, {pick} AS __pick FROM {FINAL}) AS c "
            f"LEFT JOIN (SELECT __pos AS __at, {target} AS v FROM {FINAL}) AS p "
            "ON p.__at = c.__pick"
        )
    return found


def partner_updates(plan: TablePlan) -> list[str]:
    """Return UPDATEs that give a column another value of its pool where it equals its partner."""
    found: list[str] = []
    for index, col in enumerate(plan.columns):
        if col.differs is None or col.pool is None:
            continue
        name, pool = ident(col.name), f"p.{pool_name(index)}"
        step = f"CAST(floor(random() * (len({pool}) - 1)) AS BIGINT)"
        found.append(
            f"UPDATE {FINAL} SET {name} = {pool}[1 + (list_position({pool}, {FINAL}.{name}) "  # ruff: ignore[suspicious-sql-string-construction]
            f"+ {step}) % len({pool})] FROM {POOLS} AS p "
            f"WHERE {FINAL}.{name} = {FINAL}.{ident(col.differs)} AND len({pool}) > 1"
        )
    return found


def calculated(plan: TablePlan, formula: Formula) -> str:
    """Return SQL for the result of a formula in a row, or NULL if it does not fit the column.

    The parts are doubles, so that no integer or decimal product overflows.
    """
    sql_type = next(c.sql_type for c in plan.columns if c.name == formula.result)
    first, *rest = formula.parts
    expr = "".join(f" {p.sign} {_number(p)}" for p in rest)
    return f"TRY_CAST({_number(first)}{expr} AS {sql_type.sql})"


def _number(part: Part) -> str:
    value = f"CAST({ident(part.name)} AS DOUBLE)"
    return f"coalesce({value}, 0)" if part.is_optional else value


def has_parts(formula: Formula) -> str:
    """Return a predicate that holds when every part that the result needs has a value."""
    names = [p.name for p in formula.parts if not p.is_optional]
    return " AND ".join(f"{ident(n)} IS NOT NULL" for n in names)


def arithmetic_updates(plan: TablePlan) -> list[str]:
    """Return UPDATEs that make each result the calculation on the parts in its row."""
    return [
        f"UPDATE {FINAL} SET {ident(f.result)} = "  # ruff: ignore[suspicious-sql-string-construction]
        f"coalesce({calculated(plan, f)}, {ident(f.result)}) WHERE {has_parts(f)}"
        for f in plan.formulas
    ]


def date_updates(plan: TablePlan) -> list[str]:
    """Return UPDATEs that move dates into the life of the parent, and then restore their order.

    A date moves only if it lies before the birth of the parent or at its close. It goes to a
    random point after the birth. The dates that follow others in a row move after them again.
    """
    found = plan.dates
    if found is None:
        return []
    moved = [_move_into_life(plan, found, name) for name in found.columns]
    restored = [
        _move_after(plan, FINAL, name, preds, f"{ident(name)} < {latest(preds)}")
        for name, preds in plan.orderings
    ]
    return [*moved, *restored]


def outside_life(plan: TablePlan, found: CrossDates, name: str) -> str:
    """Return a query for the rows whose date is before the birth of the parent or at its close."""
    sql_type = next(c.sql_type.sql for c in plan.columns if c.name == name)
    return (
        f"SELECT count(*) FROM {plan.target} AS c JOIN ({_parents(found, sql_type)}) AS p "  # ruff: ignore[suspicious-sql-string-construction]
        f"ON {_key(found, found.child_id, 'c')} = p.__k WHERE {_outside(f'c.{ident(name)}')}"
    )


def _parents(found: CrossDates, sql_type: str) -> str:
    """Return a query for each parent with its id `__k`, its birth `__b` and its close `__e`.

    A parent that has a close but no birth starts a year before it.
    """
    birth = f"CAST({ident(found.birth)} AS {sql_type})"
    close = f"CAST({'NULL' if found.close is None else ident(found.close)} AS {sql_type})"
    year = "365" if sql_type == "DATE" else "to_seconds(31536000)"
    born = f"coalesce({birth}, {close} - {year})"
    return (
        f"SELECT {_key(found, found.parent_id)} AS __k, {born} AS __b, {close} AS __e "  # ruff: ignore[suspicious-sql-string-construction]
        f"FROM {found.target} WHERE {born} IS NOT NULL"
    )


def _key(found: CrossDates, name: str, table: str | None = None) -> str:
    column = ident(name) if table is None else f"{table}.{ident(name)}"
    return f"CAST({column} AS VARCHAR)" if found.is_cast else column


def _outside(column: str) -> str:
    return f"{column} IS NOT NULL AND ({column} < p.__b OR (p.__e >= p.__b AND {column} > p.__e))"


def _move_into_life(plan: TablePlan, found: CrossDates, name: str) -> str:
    sql_type = next(c.sql_type.sql for c in plan.columns if c.name == name)
    now = f"CAST(now() AS {sql_type})"
    if sql_type == "DATE":
        room = f"least(365, {now} - p.__b, p.__e - p.__b)"
        offset = f"CAST(floor(random() * (greatest(0, {room}) + 1)) AS INTEGER)"
    else:
        room = f"least(31536000, epoch({now}) - epoch(p.__b), epoch(p.__e) - epoch(p.__b))"
        offset = f"to_seconds(CAST(floor(random() * (greatest(0, {room}) + 1)) AS BIGINT))"
    return (
        f"UPDATE {FINAL} SET {ident(name)} = CAST(p.__b + {offset} AS {sql_type}) "  # ruff: ignore[suspicious-sql-string-construction]
        f"FROM ({_parents(found, sql_type)}) AS p "
        f"WHERE {_key(found, found.child_id, FINAL)} = p.__k "
        f"AND {_outside(f'{FINAL}.{ident(name)}')}"
    )


def latest(names: Sequence[str]) -> str:
    """Return SQL for the greatest value among the columns `names`."""
    return f"greatest({', '.join(ident(n) for n in names)})"


def order_updates(plan: TablePlan, after: int) -> list[str]:
    """Return UPDATEs that move each ordered column to a random point after its predecessors.

    It stays in the past unless its name is that of an end or a maturity.
    """
    return [
        _move_after(plan, STAGE, name, preds, f"__rn > {after} AND {ident(name)} IS NOT NULL")
        for name, preds in plan.orderings
    ]


def reorder_updates(plan: TablePlan) -> list[str]:
    """Return UPDATEs that restore the order of final dates that follow a numbered column."""
    numbered = {c.name for c in plan.columns if c.is_numbered}
    return [
        _move_after(plan, FINAL, name, preds, f"{ident(name)} < {latest(preds)}")
        for name, preds in plan.orderings
        if not numbered.isdisjoint(preds)
    ]


def label_updates(plan: TablePlan) -> list[str]:
    """Return UPDATEs that fill each description from the final value of its code."""
    return [
        f"UPDATE {FINAL} SET {ident(c.name)} = {c.label_sql}"  # ruff: ignore[suspicious-sql-string-construction]
        for c in plan.columns
        if c.label_sql is not None
    ]


def _move_after(plan: TablePlan, table: str, name: str, preds: Sequence[str], where: str) -> str:
    sql_type = next(c.sql_type for c in plan.columns if c.name == name)
    col, prev = ident(name), latest(preds)
    now = f"CAST(now() AS {sql_type.sql})"
    if sql_type.sql == "DATE":
        days = f"least(365, greatest(0, {now} - {prev}))" if is_past_event(name) else "365"
        offset = f"CAST(floor(random() * ({days} + 1)) AS INTEGER)"
    else:
        ago = f"epoch({now}) - epoch({prev})"
        seconds = f"least(31536000, greatest(0, {ago}))" if is_past_event(name) else "31536000"
        offset = f"to_seconds(CAST(floor(random() * {seconds}) AS BIGINT))"
    return (
        f"UPDATE {table} SET {col} = CAST({prev} + {offset} AS {sql_type.sql}) "  # ruff: ignore[suspicious-sql-string-construction]
        f"WHERE {where} AND {prev} IS NOT NULL"
    )


def failing_checks(checks: Sequence[str]) -> str:
    """Return a predicate that holds when a row breaks any check."""
    return " OR ".join(f"({c}) IS FALSE" for c in checks)


def execute(conn: duckdb.DuckDBPyConnection, sql: str) -> None:
    """Run `sql` and discard its result."""
    _ = conn.execute(sql)


def scalar(conn: duckdb.DuckDBPyConnection, sql: str) -> int:
    """Return the single integer that `sql` selects."""
    value: object = conn.execute(sql).fetchall()[0][0]
    return int(str(value))
