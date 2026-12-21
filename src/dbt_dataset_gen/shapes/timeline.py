"""SQL for the versions of things: how many each has and when each begins.

The query has these CTEs, one per step.

- `base`: a row for each thing, numbered `__k`, with the values that all its versions share.
- `sized`: adds `__cap`, the dates that the thing has room for, from its earliest one to today.
  A thing never has more versions than that, nor than `__max`, which the counters hold.
- `slots`: gives each row of the table to a thing. Each thing gets one row first and the rest go to
  things by hash, so that the counts differ. Rows beyond the room of a thing go to things with
  room to spare.
- `stepped`: numbers the versions of a thing, `__v` of `__n`. It sets `__step`, the room that each
  has for its date.
- `chained`: adds the start `__s` of each version and the start `__next` of the one after it.
- `numbered`: the rows in order, with `__pos`.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum

from dbt_dataset_gen.sql import ident
from dbt_dataset_gen.types import Family


class Unit(StrEnum):
    """The unit in which dates of versions count."""

    DAY = "day"
    SECOND = "second"


# Things without a date of birth begin between this many days ago and twice that.
DEFAULT_DAYS = 1825
# Versions of one thing that dates counted in days hold: more would not fit between the dates.
MAX_PER_THING = DEFAULT_DAYS
NOW = "CAST(now() AS TIMESTAMP)"
_LAG = {Unit.DAY: 259_200, Unit.SECOND: 3_600}
_RICH = 64


@dataclass(frozen=True)
class Birth:
    """A date of the base table, before which no version of a thing begins."""

    column: str
    family: Family


@dataclass(frozen=True)
class Query:
    """What the query of a history needs.

    `base` selects `__k` and the shared values. No thing has more than `limit` versions.
    `columns` maps each output column to SQL over a version. It can use `__k`, `__v`, `__n`, `__s`,
    `__next` and the columns of `base` and `pools`. `numbered` does the same over `__pos`,
    for columns that count the rows. Without a `unit` the versions have no dates.
    """

    base: str
    rows: int
    unit: Unit | None
    births: Sequence[Birth]
    pools: str | None
    limit: int
    columns: Mapping[str, str]
    numbered: Mapping[str, str]


def unit_of(families: Sequence[Family]) -> Unit | None:
    """Return the unit for dates of these types: days if any is a date, else seconds."""
    if len(families) == 0:
        return None
    return Unit.DAY if Family.DATE in families else Unit.SECOND


def start(unit: Unit) -> str:
    """Return SQL for when a version begins.

    The first begins at the earliest date. Each next one begins within the step after the
    previous one, so dates strictly increase and none lies ahead.
    """
    offset = (
        "CASE WHEN __v = 1 THEN 0 ELSE (__v - 1) * __step + "
        "CAST(hash(__k, __v) % __step AS BIGINT) END"
    )
    if unit == Unit.DAY:
        return f"__anchor + CAST({offset} AS INTEGER)"
    return f"__anchor + to_seconds({offset})"


def load(unit: Unit, position: int, after: str | None, *, zoned: bool = False) -> str:
    """Return SQL for a timestamp that is no earlier than the version begins and not ahead.

    It is no earlier than `after`, the SQL of the load before it, if there is one. With a `zoned`
    start, a time that the zone skips moves on. The load then follows the start that the column
    holds.
    """
    lag = f"to_seconds(CAST(hash(__k, __v, {position}) % {_LAG[unit]} AS BIGINT))"
    begins = "CAST(CAST(__s AS TIMESTAMPTZ) AS TIMESTAMP)" if zoned else "CAST(__s AS TIMESTAMP)"
    since = begins if after is None else after
    return f"least({since} + {lag}, {NOW})"


def end_of(family: Family) -> str:
    """Return SQL for the end of a version: the day before the next begins, or when it does."""
    return "CAST(__next AS DATE) - 1" if family == Family.DATE else "CAST(__next AS TIMESTAMP)"


def build(query: Query) -> str:
    """Return the SQL that gives each row of the table to a version of a thing."""
    rows, unit = query.rows, query.unit
    things, cap = "SELECT * FROM base", str(rows)
    if unit is not None:
        things = f"SELECT *, {_anchor(unit, query.births)} AS __anchor FROM base"  # ruff: ignore[suspicious-sql-string-construction]
        cap = _room(unit)
    joined = "" if query.pools is None else " CROSS JOIN pools AS p"
    kept = "t.*, k.__v, k.__n, t.__cap // k.__n AS __step" + (
        "" if query.pools is None else ", p.*"
    )
    steps = [
        f"base AS ({query.base})",
        *([] if query.pools is None else [f"pools AS ({query.pools})"]),
        f"things AS ({things})",
        f"sized AS (SELECT *, {cap} AS __cap, least({cap}, {query.limit}) AS __max FROM things)",  # ruff: ignore[suspicious-sql-string-construction]
        f"pick AS (SELECT least({rows}, count(*)) AS __u FROM sized)",  # ruff: ignore[suspicious-sql-string-construction]
        *_slots(rows),
        f"stepped AS (SELECT {kept} FROM kept AS k JOIN sized AS t ON t.__k = k.__k{joined})",  # ruff: ignore[suspicious-sql-string-construction]
        f"chained AS ({_chained(unit)})",
        f"numbered AS ({_numbered(query)})",
    ]
    return f"WITH {', '.join(steps)} SELECT *{_extra(query)} FROM numbered"  # ruff: ignore[suspicious-sql-string-construction]


def _extra(query: Query) -> str:
    return "".join(f", {sql} AS {ident(name)}" for name, sql in query.numbered.items())


def _numbered(query: Query) -> str:
    columns = "".join(f", {sql} AS {ident(name)}" for name, sql in query.columns.items())
    return f"SELECT row_number() OVER (ORDER BY __k, __v) AS __pos{columns} FROM chained"  # ruff: ignore[suspicious-sql-string-construction]


def _chained(unit: Unit | None) -> str:
    if unit is None:
        return "SELECT * FROM stepped"
    ahead = "lead(__s) OVER (PARTITION BY __k ORDER BY __v) AS __next"
    return f"SELECT *, {ahead} FROM (SELECT *, {start(unit)} AS __s FROM stepped)"  # ruff: ignore[suspicious-sql-string-construction]


def _anchor(unit: Unit, births: Sequence[Birth]) -> str:
    """Return SQL for the earliest date of a thing: the last of its births, else a default."""
    days = f"CAST({DEFAULT_DAYS} + hash(__k) % {DEFAULT_DAYS} AS INTEGER)"
    if unit == Unit.DAY:
        fallback, today = f"current_date - {days}", "current_date"
        known = [first_day(b) for b in births]
    else:
        fallback, today = f"CAST(current_date - {days} AS TIMESTAMP)", NOW
        known = [f"CAST({ident(b.column)} AS TIMESTAMP)" for b in births]
    born = f"coalesce(greatest({', '.join(known)}), {fallback})" if len(known) > 0 else fallback
    return f"least({born}, {today})"


def birth() -> str:
    """Return SQL for the birth of a thing that has no base: days before its first version."""
    return "CAST(__anchor AS TIMESTAMP) - to_days(CAST(1 + hash(__k, 3) % 365 AS INTEGER))"


def first_day(birth: Birth) -> str:
    """Return SQL for the first day on or after a birth."""
    column = ident(birth.column)
    if birth.family == Family.DATE:
        return column
    day = f"date_trunc('day', {column})"
    return f"CAST({day} AS DATE) + CAST({column} > {day} AS INTEGER)"


def _room(unit: Unit) -> str:
    """Return SQL for how many dates a thing has, from its earliest one to today."""
    if unit == Unit.DAY:
        return "date_diff('day', __anchor, current_date) + 1"
    return f"date_diff('second', __anchor, {NOW}) + 1"


def _slots(rows: int) -> list[str]:
    """Return the CTEs that give each of `rows` rows to a thing, and number its versions."""
    wide = f"greatest({_RICH}, 4 * ceil({rows} / greatest(pick.__u, 1)))"
    each = "CASE WHEN p.i <= pick.__u THEN p.i ELSE 1 + hash(p.i) % greatest(pick.__u, 1) END"
    return [
        (
            f"slots AS (SELECT p.i AS __i, CAST({each} AS BIGINT) AS __k0 "  # ruff: ignore[suspicious-sql-string-construction]
            f"FROM range(1, {rows + 1}) AS p(i), pick)"
        ),
        (
            "placed AS (SELECT s.__i, s.__k0, t.__max, row_number() OVER (PARTITION BY s.__k0 "
            "ORDER BY s.__i) AS __o FROM slots AS s JOIN sized AS t ON t.__k = s.__k0)"
        ),
        (
            "rich AS (SELECT t.__k, row_number() OVER (ORDER BY t.__k) AS __r, "  # ruff: ignore[suspicious-sql-string-construction]
            f"count(*) OVER () AS __e FROM sized AS t, pick WHERE t.__k <= pick.__u "
            f"AND t.__max >= {wide})"
        ),
        (
            "spill AS (SELECT __i, row_number() OVER (ORDER BY __i) AS __j FROM placed "
            "WHERE __o > __max)"
        ),
        (
            "moved AS (SELECT p.__i, CASE WHEN p.__o > p.__max THEN r.__k ELSE p.__k0 END AS __k "
            "FROM placed AS p LEFT JOIN spill AS s ON s.__i = p.__i LEFT JOIN rich AS r "
            "ON r.__r = 1 + CAST(hash(s.__j) % r.__e AS BIGINT))"
        ),
        (
            "ranked AS (SELECT __i, __k, row_number() OVER (PARTITION BY __k ORDER BY __i) AS __v "
            "FROM moved WHERE __k IS NOT NULL)"
        ),
        (
            "kept AS (SELECT r.__k, r.__v, count(*) OVER (PARTITION BY r.__k) AS __n FROM ranked "
            "AS r JOIN sized AS t ON t.__k = r.__k WHERE r.__v <= t.__max)"
        ),
    ]
