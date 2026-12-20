"""SQL that finds rows breaking what a history promises, and counts for what it lets vary."""

from dataclasses import dataclass

import duckdb


@dataclass(frozen=True)
class History:
    """The names in a generated history.

    `current` and `version` are the flag and the counter. `ends_on_day` tells that an end is the day
    before the next start, else it is the next start. `base` is the table that it derives from.
    """

    table: str = "acct_hist"
    base: str | None = "acct"
    key: str = "acct_id"
    start: str | None = "eff_dt"
    end: str | None = "end_dt"
    current: str | None = "curr_ind"
    version: str | None = "ver_no"
    yes: str = "'Y'"
    ends_on_day: bool = True
    open_date: str | None = "open_dt"
    loads: tuple[str, ...] = ()
    shared: tuple[str, ...] | None = None

    @property
    def order(self) -> str:
        """What puts the versions of an id in order."""
        if self.start is not None:
            return self.start
        return "__rowid" if self.version is None else self.version


def _scalar(conn: duckdb.DuckDBPyConnection, sql: str) -> int:
    row: object = conn.execute(sql).fetchall()[0][0]
    return int(str(row))


def _numbered(h: History) -> str:
    """Return a table of the rows with the position `n` in their id and the rows of their id."""
    over = f"PARTITION BY {h.key} ORDER BY {h.order}"
    return (
        f"(SELECT *, row_number() OVER ({over}) AS __n, count(*) OVER (PARTITION BY {h.key}) AS __c"  # ruff: ignore[suspicious-sql-string-construction]
        f", lead({'NULL' if h.start is None else h.start}) OVER ({over}) AS __next "
        "FROM (SELECT rowid AS __rowid, * "
        f"FROM raw.{h.table}))"
    )


def broken(conn: duckdb.DuckDBPyConnection, h: History) -> dict[str, int]:
    """Return how many rows (or ids) break each promise of a history, by promise."""
    rows = _numbered(h)
    now = "CAST(now() AS TIMESTAMP)"
    counts = {"empty": _scalar(conn, f"SELECT CAST(count(*) = 0 AS INTEGER) FROM {rows}")}  # ruff: ignore[suspicious-sql-string-construction]
    if h.start is not None:
        counts["not increasing"] = _scalar(
            conn,
            f"SELECT count(*) FROM {rows} WHERE __next <= {h.start}",  # ruff: ignore[suspicious-sql-string-construction]
        )
        counts["in the future"] = _scalar(
            conn,
            f"SELECT count(*) FROM {rows} WHERE CAST({h.start} AS TIMESTAMP) > {now}",  # ruff: ignore[suspicious-sql-string-construction]
        )
    if h.end is not None and h.start is not None:
        gap = f"CAST(__next AS DATE) - 1 <> {h.end}" if h.ends_on_day else f"__next <> {h.end}"
        counts["gap or overlap"] = _scalar(
            conn,
            f"SELECT count(*) FROM {rows} WHERE __n < __c AND ({gap} OR {h.end} IS NULL)",  # ruff: ignore[suspicious-sql-string-construction]
        )
        counts["last is open"] = _scalar(
            conn,
            f"SELECT count(*) FROM {rows} WHERE __n = __c AND "  # ruff: ignore[suspicious-sql-string-construction]
            f"({h.end} IS NOT NULL AND CAST({h.end} AS VARCHAR) NOT LIKE '9999-12-31%' "
            f"AND CAST({h.end} AS VARCHAR) NOT LIKE '2262-04-11%')",
        )
    if h.current is not None:
        counts["current is last"] = _scalar(
            conn,
            f"SELECT count(*) FROM {rows} WHERE (__n = __c) <> ({h.current} = {h.yes} )",  # ruff: ignore[suspicious-sql-string-construction]
        )
    if h.version is not None:
        counts["version counts"] = _scalar(
            conn,
            f"SELECT count(*) FROM {rows} WHERE {h.version} <> __n",  # ruff: ignore[suspicious-sql-string-construction]
        )
    counts["loads before start"] = sum(
        _scalar(
            conn,
            f"SELECT count(*) FROM {rows} WHERE {load} < CAST({h.start} AS {_kind(conn, h, load)})",  # ruff: ignore[suspicious-sql-string-construction]
        )
        for load in h.loads
        if h.start is not None
    )
    counts["loads ahead"] = sum(
        _scalar(conn, f"SELECT count(*) FROM {rows} WHERE CAST({load} AS TIMESTAMP) > {now}")  # ruff: ignore[suspicious-sql-string-construction]
        for load in h.loads
    )
    return {**counts, **_against_base(conn, h, rows)}


def _kind(conn: duckdb.DuckDBPyConnection, h: History, column: str) -> str:
    found: list[tuple[object, ...]] = conn.execute(
        "SELECT data_type FROM duckdb_columns() WHERE table_name = ? AND column_name = ?",
        [h.table, column],
    ).fetchall()
    return str(found[0][0])


def _common(conn: duckdb.DuckDBPyConnection, h: History) -> list[str]:
    found: list[tuple[object, ...]] = conn.execute(
        "SELECT column_name FROM duckdb_columns() WHERE table_name = ? AND column_name IN "
        "(SELECT column_name FROM duckdb_columns() WHERE table_name = ?)",
        [h.table, h.base],
    ).fetchall()
    return [str(c[0]) for c in found]


def _against_base(conn: duckdb.DuckDBPyConnection, h: History, rows: str) -> dict[str, int]:
    if h.base is None:
        return {}
    shared = list(h.shared) if h.shared is not None else _common(conn, h)
    if len(shared) == 0:
        return {}
    names = ", ".join(shared)
    last = f"(SELECT {names} FROM {rows} WHERE __n = __c)"  # ruff: ignore[suspicious-sql-string-construction]
    base = f"(SELECT {names} FROM raw.{h.base})"  # ruff: ignore[suspicious-sql-string-construction]
    counts = {
        "last not in base": _scalar(conn, f"SELECT count(*) FROM (FROM {last} EXCEPT FROM {base})"),  # ruff: ignore[suspicious-sql-string-construction]
        "base not in last": _scalar(conn, f"SELECT count(*) FROM (FROM {base} EXCEPT FROM {last})"),  # ruff: ignore[suspicious-sql-string-construction]
        "thing without version": _scalar(
            conn,
            f"SELECT count(*) FROM raw.{h.base} WHERE {h.key} NOT IN "  # ruff: ignore[suspicious-sql-string-construction]
            f"(SELECT {h.key} FROM raw.{h.table})",
        ),
    }
    if h.start is not None and h.open_date is not None:
        counts["before birth"] = _scalar(
            conn,
            f"SELECT count(*) FROM {rows} AS h JOIN raw.{h.base} AS b USING ({h.key}) "  # ruff: ignore[suspicious-sql-string-construction]
            f"WHERE __n = 1 AND CAST(h.{h.start} AS TIMESTAMP) < "
            f"CAST(b.{h.open_date} AS TIMESTAMP)",
        )
    return counts
