from __future__ import annotations

import math
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence

    import duckdb

    from dbt_dataset_gen.planner import TablePlan


def ident(name: str) -> str:
    return '"' + name.replace('"', '""') + '"'


def qualified(schema: str, name: str) -> str:
    return f"{ident(schema)}.{ident(name)}"


def literal(value: object) -> str:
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
    """SQL rendering `position` (a BIGINT expression) as fixed-width base36."""
    digits = "'0123456789abcdefghijklmnopqrstuvwxyz'"
    return (
        f"array_to_string(list_transform(range({width} - 1, -1, -1), lambda k: "
        f"substr({digits}, CAST(floor(({position}) / pow(36, k)) AS BIGINT) % 36 + 1, 1)), '')"
    )


STAGE = "__dsg_stage"
FINAL = "__dsg_final"


def create_table(plan: TablePlan) -> str:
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


def stage_select(plan: TablePlan, start: int, stop: int) -> str:
    exprs = ", ".join(f"{c.expr} AS {ident(c.name)}" for c in plan.columns)
    joins = "".join(
        f" CROSS JOIN ({c.fk.keys_sql}) AS {c.fk.alias}" for c in plan.columns if c.fk is not None
    )
    return f"SELECT i + 1 AS __rn, {exprs} FROM range({start}, {stop}) AS r(i){joins}"


def final_select(plan: TablePlan, rows: int, force: set[str]) -> str:
    exprs = ", ".join(
        f"{_final_expr(c.name, c.unique_sql, c.force_sql, force)} AS {ident(c.name)}"
        for c in plan.columns
    )
    joins = "".join(
        f" CROSS JOIN ({c.fk.keys_sql}) AS __u{c.fk.alias}"
        for c in plan.columns
        if c.fk is not None and c.fk.unique
    )
    ranked = (
        f"SELECT *, row_number() OVER (ORDER BY __rn) AS __pos "
        f"FROM (SELECT * FROM {STAGE} ORDER BY __rn LIMIT {rows})"
    )
    return f"SELECT {exprs} FROM ({ranked}){joins}"


def _final_expr(name: str, unique_sql: str | None, force_sql: str | None, force: set[str]) -> str:
    if force_sql is not None and name in force:
        return force_sql
    return unique_sql if unique_sql is not None else ident(name)


def latest(names: Sequence[str]) -> str:
    return f"greatest({', '.join(ident(n) for n in names)})"


def order_updates(plan: TablePlan, after: int) -> list[str]:
    """UPDATEs moving each ordered column to a random point after its predecessors."""
    types = {c.name: c.sql_type for c in plan.columns}
    updates: list[str] = []
    for name, preds in plan.orderings:
        sql_type = types[name]
        offset = (
            "CAST(floor(random() * 366) AS INTEGER)"
            if sql_type.sql == "DATE"
            else "to_seconds(CAST(floor(random() * 31536000) AS BIGINT))"
        )
        col, prev = ident(name), latest(preds)
        updates.append(
            f"UPDATE {STAGE} SET {col} = CAST({prev} + {offset} AS {sql_type.sql}) "
            f"WHERE __rn > {after} AND {col} IS NOT NULL AND {prev} IS NOT NULL"
        )
    return updates


def failing_checks(checks: Sequence[str]) -> str:
    return " OR ".join(f"({c}) IS FALSE" for c in checks)


def execute(conn: duckdb.DuckDBPyConnection, sql: str) -> None:
    _ = conn.execute(sql)


def scalar(conn: duckdb.DuckDBPyConnection, sql: str) -> int:
    value: object = conn.execute(sql).fetchall()[0][0]
    return int(str(value))
