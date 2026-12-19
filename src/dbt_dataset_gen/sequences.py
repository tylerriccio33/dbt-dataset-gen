from collections.abc import Sequence

from dbt_dataset_gen.sql import base36, ident
from dbt_dataset_gen.types import Family, SqlType, power

F = Family
TEXTUAL = frozenset({F.STRING, F.UUID})
_UNLIMITED = 2**200
_DIGITS = 10
ID_WIDTH = 8
_FIXED_CAPACITY = {F.BOOL: 2, F.TIME: 86_399, F.DATE: 1_000_000}


def capacity(sql_type: SqlType, accepted: Sequence[str] | None = None) -> int:
    """Return how many distinct values a column can hold."""
    if accepted is not None:
        return len(accepted)
    if sql_type.family == F.INT:
        return power(2, sql_type.bits)
    if sql_type.family == F.DECIMAL:
        return power(10, sql_type.precision) - 1
    if sql_type.family == F.STRING and sql_type.length is not None:
        return power(36, min(sql_type.length, 64))
    return _FIXED_CAPACITY.get(sql_type.family, _UNLIMITED)


def fit_length(expr: str, sql_type: SqlType) -> str:
    """Return SQL that cuts text to the column length, and pads it to a fixed length."""
    if sql_type.length is None:
        return expr
    expr = f"left({expr}, {sql_type.length})"
    return f"rpad({expr}, {sql_type.length}, ' ')" if sql_type.fixed else expr


# Each entry reads `pos` once, so `pos` may be any expression.
_SEQUENCES = {
    F.BOOL: "[TRUE, FALSE][{pos}]",
    F.DATE: "current_date - CAST({pos} AS INTEGER)",
    F.TIMESTAMP: "CAST(date_trunc('second', now()) AS TIMESTAMP)"
    " - to_seconds(CAST({pos} AS BIGINT))",
    F.TIME: "TIME '00:00:00' + to_seconds(CAST({pos} AS BIGINT))",
    # A hash of the position in the shape of a version 4 UUID.
    F.UUID: "regexp_replace(md5(CAST({pos} AS VARCHAR)),"
    r" '^(.{{12}}).(.{{3}}).(.*)$', '\14\28\3')",
    F.JSON: "to_json({pos})",
    F.BLOB: "CAST(CAST({pos} AS VARCHAR) AS BLOB)",
    F.INTERVAL: "to_seconds(CAST({pos} AS BIGINT))",
}


def sequence(sql_type: SqlType, rows: int, pos: str, length: int) -> str:
    """Return SQL for the `pos`-th (1-based) of `rows` distinct values of `sql_type`.

    Text values are ids of at most `length` characters, if `rows` of them fit.
    """
    if sql_type.family == F.STRING:
        value = _text_id(sql_type, rows, pos, length)
    elif sql_type.family == F.INT:
        low, high = sql_type.int_range
        value = pos if rows <= high else f"{low} + ({pos}) - 1"
    elif sql_type.family == F.DECIMAL:
        scale = sql_type.scale
        digits = sql_type.precision - scale
        value = pos if rows < power(10, digits) else f"({pos}) / {power(10, scale)}"
    else:
        value = _SEQUENCES.get(sql_type.family, "{pos}").format(pos=pos)
    return fit_length(f"CAST({value} AS {sql_type.sql})", sql_type)


def _text_id(sql_type: SqlType, rows: int, pos: str, length: int) -> str:
    """Return SQL for ids like 10000001, which also cast to integers and back for joins."""
    digits = _width(rows, _DIGITS) + 1
    if digits <= length:
        full = sql_type.fixed and length == sql_type.length
        width = length if full else min(max(digits, ID_WIDTH), length)
        return f"'1' || lpad(CAST({pos} - 1 AS VARCHAR), {width - 1}, '0')"
    if sql_type.length is None or len(str(rows)) <= sql_type.length:
        return f"CAST({pos} AS VARCHAR)"
    return base36(f"{pos} - 1", sql_type.length)


def _width(rows: int, base: int) -> int:
    width = 1
    while power(base, width) < rows:
        width += 1
    return width


def peer_values(table: str, column: str, sql_type: SqlType) -> str:
    """Return a query for the distinct values `k` of another column that fit `sql_type`.

    `rank` orders them at random, but the same way for every table that draws from them.
    """
    fits = "" if sql_type.length is None else f" AND length(k) <= {sql_type.length}"
    return (
        f"SELECT k, hash(CAST(k AS VARCHAR)) AS rank FROM (SELECT DISTINCT "  # ruff: ignore[suspicious-sql-string-construction]
        f"TRY_CAST({ident(column)} AS {sql_type.sql}) AS k FROM {table}) WHERE k IS NOT NULL{fits}"
    )


def first_values(peers: str, count: int) -> str:
    """Return a query for a list of the first `count` peer values, NULL if there are none."""
    return f"SELECT list(k ORDER BY rank) FROM ({peers} ORDER BY rank LIMIT {count})"  # ruff: ignore[suspicious-sql-string-construction]


def fresh_values(value: str, count: int) -> str:
    """Return a query for a list of `value` at the positions `i` from 1 to `count`."""
    return f"SELECT list({value} ORDER BY i) FROM range(1, {count + 1}) AS p(i)"  # ruff: ignore[suspicious-sql-string-construction]


def topped_up_values(peers: str | None, value: str, count: int) -> str:
    """Return a query for `count` distinct values: peer values first, then fresh ones.

    `value` is distinct at the positions `i` from 1 to `count`, so it always fills the list.

    Returns:
        SQL for a struct of the list `keys` and the number of peer values in it, `shared`.
    """
    values = (
        f"SELECT {value} AS k, 1 AS fresh, CAST(i AS UBIGINT) AS rank "  # ruff: ignore[suspicious-sql-string-construction]
        f"FROM range(1, {count + 1}) AS p(i)"
    )
    if peers is not None:
        values = (
            "SELECT k, min(fresh) AS fresh, arg_min(rank, fresh) AS rank "  # ruff: ignore[suspicious-sql-string-construction]
            f"FROM (SELECT k, 0 AS fresh, rank FROM ({peers}) UNION ALL {values}) "
            f"GROUP BY k ORDER BY fresh, rank LIMIT {count}"
        )
    return (
        "SELECT {'keys': list(k ORDER BY fresh, rank), 'shared': count(*) FILTER (fresh = 0)} "  # ruff: ignore[suspicious-sql-string-construction]
        f"FROM ({values})"
    )
