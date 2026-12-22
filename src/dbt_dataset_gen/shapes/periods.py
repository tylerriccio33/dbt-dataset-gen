"""The period column of a periodic table: which column it is, its step and how it writes a date.

A period is a day, a week, a month, a quarter or a year. Each is the date on which it ends.
If the name of the column says so, it is the date on which it starts.
The latest period is the last one that is over.
"""

from dataclasses import dataclass
from datetime import date
from enum import IntEnum
from operator import itemgetter

from dbt_dataset_gen.inference.history import LOADS
from dbt_dataset_gen.inference.vocabulary import LIFECYCLES, PERIOD_WORDS
from dbt_dataset_gen.inference.words import normalize
from dbt_dataset_gen.scope import Scope
from dbt_dataset_gen.sequences import fit_length
from dbt_dataset_gen.shapes.spine import NoShape
from dbt_dataset_gen.types import Family, SqlType


class Step(IntEnum):
    """How far apart periods are. A table has the coarsest step that its names and types allow."""

    DAY = 1
    WEEK = 2
    MONTH = 3
    QUARTER = 4
    YEAR = 5

    @property
    def label(self) -> str:
        """The step as a word, like `month`."""
        return self.name.lower()


_NAMED = {
    "day": Step.DAY, "week": Step.WEEK, "month": Step.MONTH, "quarter": Step.QUARTER,
    "year": Step.YEAR,
}  # fmt: skip
# Words in the name of a column that say how coarse its values are.
_COARSE = {
    "week": Step.WEEK, "weekly": Step.WEEK, "month": Step.MONTH, "monthly": Step.MONTH,
    "yyyymm": Step.MONTH, "quarter": Step.QUARTER, "quarterly": Step.QUARTER,
    "year": Step.YEAR, "yearly": Step.YEAR, "annual": Step.YEAR,
}  # fmt: skip
_ENDS = frozenset({"start", "begin", "beginning", "first", "opening"})
_BUSINESS = frozenset({"business", "bus", "weekday", "wkday", "busday"})
_DATE_TAIL = frozenset({"date", "day", "month", "year", "period", "datetime", "timestamp", "time"})
_LIFECYCLE = frozenset(LIFECYCLES[0]) | LOADS | {"birth", "due", "last", "next", "dob"}
_DATES = frozenset({Family.DATE, Family.TIMESTAMP})
_WHOLE = frozenset({Family.INT, Family.DECIMAL, Family.STRING})
# strftime patterns, from the finest to the coarsest, with the step that each tells apart.
_TEXTS = (
    ("%Y-%m-%d", Step.DAY), ("%Y%m%d", Step.DAY),
    ("%Y-%m", Step.MONTH), ("%Y%m", Step.MONTH),
    ("%Y", Step.YEAR),
)  # fmt: skip
_NUMBERS = (("%Y%m%d", Step.DAY), ("%Y%m", Step.MONTH), ("%Y", Step.YEAR))
_QUARTER_MONTHS = 3
_YEAR_MONTHS = 12
_WEEK = 7
_DAYS = frozenset({"date", "day", "yyyymmdd", "datetime"})


@dataclass(frozen=True)
class Period:
    """The column that tells the period of a row.

    `step` is the finest step that its values tell apart. A `pattern` of strftime writes a date
    in a column of text or numbers. It keeps dates as they are.
    """

    name: str
    step: Step
    pattern: str | None
    is_end: bool
    is_business: bool


def named_step(scope: Scope) -> Step | None:
    """Return the step that the name of the table says, the coarsest if it says several."""
    steps = [_NAMED[p] for p in scope.kind.periods if p in _NAMED]
    return max(steps) if len(steps) > 0 else None


def find_period(scope: Scope) -> Period | NoShape:
    """Return the column of the periods, or why the table has none."""
    found = [
        (c.name, rank) for c in scope.table.columns if (rank := _rank(scope, c.name)) is not None
    ]
    for name, _ in sorted(found, key=itemgetter(1)):
        period = _period(scope, name)
        if period is not None:
            return period
    return NoShape("no column holds a date or a period that its type can write")


def strong_periods(scope: Scope, skip: frozenset[str] = frozenset()) -> list[Period]:
    """Return the columns whose names say that they hold the period of a row."""
    names = [
        c.name for c in scope.table.columns if c.name not in skip and _rank(scope, c.name) == 0
    ]
    return [p for name in names if (p := _period(scope, name)) is not None]


def _words(name: str) -> frozenset[str]:
    return frozenset(normalize(name).split("_"))


def _rank(scope: Scope, name: str) -> int | None:
    """Return how likely a column holds the period: 0 for names that say so, None for no chance."""
    words, sql_type = _words(name), scope.types[name]
    joined = normalize(name)
    is_strong = not PERIOD_WORDS.isdisjoint(words) or "as_of" in joined
    if sql_type.family in _DATES:
        return 0 if is_strong else (None if not _LIFECYCLE.isdisjoint(words) else 1)
    is_dated = not _DATE_TAIL.isdisjoint(words) or ("period" in words and "code" in words)
    return 0 if sql_type.family in _WHOLE and is_strong and is_dated else None


def _period(scope: Scope, name: str) -> Period | None:
    words, sql_type = _words(name), scope.types[name]
    hint = max((s for w, s in _COARSE.items() if w in words), default=Step.DAY)
    hint = Step.MONTH if {"year", "month"} <= words else hint
    is_end = _ENDS.isdisjoint(words)
    is_business = not _BUSINESS.isdisjoint(words | set(scope.kind.name.words))
    if sql_type.family in _DATES:
        return Period(name, hint, None, is_end=is_end, is_business=is_business)
    if words == {"month"}:
        return None
    named = named_step(scope)
    written = _written(words, hint, Step.DAY if named is None else named)
    for pattern, tells in _TEXTS if sql_type.family == Family.STRING else _NUMBERS:
        if tells >= written and _fits(sql_type, pattern):
            return Period(name, max(tells, hint), pattern, is_end=is_end, is_business=is_business)
    return None


def _written(words: frozenset[str], hint: Step, named: Step) -> Step:
    """Return the finest step of the dates that a column of text or numbers writes."""
    if hint == Step.YEAR:
        return Step.YEAR
    if hint in {Step.MONTH, Step.QUARTER}:
        return Step.MONTH
    if hint == Step.WEEK or not _DAYS.isdisjoint(words):
        return Step.DAY
    return {
        Step.DAY: Step.DAY, Step.WEEK: Step.DAY, Step.MONTH: Step.MONTH,
        Step.QUARTER: Step.MONTH, Step.YEAR: Step.YEAR,
    }[named]  # fmt: skip


def _fits(sql_type: SqlType, pattern: str) -> bool:
    """Return whether a column of that type can hold dates written with a pattern."""
    digits = len(date(2000, 1, 1).strftime(pattern))
    if sql_type.family == Family.STRING:
        return sql_type.length is None or digits <= sql_type.length
    if sql_type.family == Family.INT:
        return int("9" * digits) <= sql_type.int_range[1]
    return sql_type.precision - sql_type.scale >= digits


def render(date: str, period: Period, sql_type: SqlType) -> str:
    """Return SQL that writes the DATE `date` as the column holds its periods."""
    if period.pattern is None:
        return f"CAST({date} AS {sql_type.sql})"
    text = f"strftime({date}, '{period.pattern}')"
    if sql_type.family == Family.STRING:
        return fit_length(text, sql_type)
    return f"CAST({text} AS BIGINT)"


def dates(step: Step, count: int, *, is_end: bool, is_business: bool) -> str:
    """Return a query for the `count` latest periods, as `__j` (0 is the latest) and date `__d`."""
    if step == Step.DAY and is_business:
        span = count * _WEEK // 5 + _WEEK + 3
        weekdays = (
            f"SELECT CAST(current_date - CAST(i AS INTEGER) AS DATE) AS __d "  # ruff: ignore[suspicious-sql-string-construction]
            f"FROM range(1, {span}) AS p(i)"
        )
        return (
            f"SELECT CAST(row_number() OVER (ORDER BY __d DESC) - 1 AS BIGINT) AS __j, __d "  # ruff: ignore[suspicious-sql-string-construction]
            f"FROM ({weekdays}) WHERE isodow(__d) < 6"
        )
    return f"SELECT __j, {_date(step, is_end=is_end)} AS __d FROM range(0, {count}) AS p(__j)"  # ruff: ignore[suspicious-sql-string-construction]


def _date(step: Step, *, is_end: bool) -> str:
    """Return SQL for the date of the period `j`, counting back from the latest one that is over."""
    back = "CAST(__j AS INTEGER)"
    if step == Step.DAY:
        return f"CAST(current_date - 1 - {back} AS DATE)"
    if step == Step.WEEK:
        monday = "CAST(date_trunc('week', current_date) AS DATE)"
        return (
            f"{monday} - 1 - {_WEEK} * {back}" if is_end else f"{monday} - {_WEEK} * ({back} + 1)"
        )
    months = {Step.MONTH: 1, Step.QUARTER: _QUARTER_MONTHS, Step.YEAR: _YEAR_MONTHS}[step]
    unit = {Step.MONTH: "month", Step.QUARTER: "quarter", Step.YEAR: "year"}[step]
    shift = f"to_months({months} * {back} + {0 if is_end else months})"
    first = f"CAST(date_trunc('{unit}', current_date) - {shift} AS DATE)"
    return f"{first} - 1" if is_end else first


def floor(step: Step, date: str, *, is_end: bool) -> str:
    """Return SQL for the first day, or the last, of the period of a step that holds the DATE."""
    first = {
        Step.DAY: date,
        Step.WEEK: f"CAST(date_trunc('week', {date}) AS DATE)",
        Step.MONTH: f"CAST(date_trunc('month', {date}) AS DATE)",
        Step.QUARTER: f"CAST(date_trunc('quarter', {date}) AS DATE)",
        Step.YEAR: f"CAST(date_trunc('year', {date}) AS DATE)",
    }[step]
    days = {Step.DAY: 0, Step.WEEK: _WEEK - 1}.get(step)
    months = {Step.MONTH: 1, Step.QUARTER: _QUARTER_MONTHS, Step.YEAR: _YEAR_MONTHS}.get(step)
    if not is_end:
        return first
    if days is not None:
        return f"{first} + {days}"
    return f"CAST({first} + to_months({months}) AS DATE) - 1"


def latest_text(step: Step, *, is_end: bool, is_business: bool) -> str:
    """Return words for the latest period, as the report says them."""
    if step == Step.DAY:
        return "the last business day" if is_business else "yesterday"
    which = "end" if is_end else "start"
    return f"the {which} of the last {step.label} that is over"
