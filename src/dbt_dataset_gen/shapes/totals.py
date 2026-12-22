"""An aggregate has one row for each group of rows of its base, with the totals of the group.

The groups are the ids, codes and periods that the aggregate shares with its base. Examples are
`acct_id`, and `txn_month` from the date of each row. A group with no rows does not appear,
nor does a row whose group column is NULL. Counts, sums, averages, minimums and maximums are
those of the group. Columns that no total fits keep their usual values.

Only the base can tell how many groups there are. The table has one row for each group, and no
more than its base has rows.
"""

from dataclasses import dataclass, replace
from enum import StrEnum

from dbt_dataset_gen.inference.history import LOADS
from dbt_dataset_gen.inference.vocabulary import DATE_WORDS, PERIOD_WORDS
from dbt_dataset_gen.inference.words import (
    is_code,
    is_flag,
    is_id,
    is_past_event,
    is_rare_event,
    normalize,
)
from dbt_dataset_gen.rules import NUMBERS
from dbt_dataset_gen.scope import Scope
from dbt_dataset_gen.shapes import periods
from dbt_dataset_gen.shapes.measures import Kind, kind_of
from dbt_dataset_gen.shapes.periods import Period
from dbt_dataset_gen.shapes.sharing import Base, copied, find_base
from dbt_dataset_gen.shapes.spine import NoShape, Spine, SpineColumn
from dbt_dataset_gen.sql import ident
from dbt_dataset_gen.types import Family, SqlType

_LABEL = "total"
_DATES = frozenset({Family.DATE, Family.TIMESTAMP})
_ENDS = frozenset({"end", "eom", "eoq", "eoy", "eow"})


class Function(StrEnum):
    """How a column adds up the rows of a group, by its SQL."""

    SUM = "sum"
    AVG = "avg"
    MIN = "min"
    MAX = "max"


_NAMES = {
    Function.SUM: "sum",
    Function.AVG: "average",
    Function.MIN: "minimum",
    Function.MAX: "maximum",
}
# The words that say how a column adds up, for numbers and for dates.
_NUMBER_WORDS = {
    Function.SUM: frozenset({"total", "sum"}),
    Function.AVG: frozenset({"average", "mean"}),
    Function.MIN: frozenset({"min", "minimum"}),
    Function.MAX: frozenset({"max", "maximum"}),
}
_DATE_WORDS = {
    Function.MIN: frozenset({"first", "earliest", "min", "minimum"}),
    Function.MAX: frozenset({"last", "latest", "max", "maximum"}),
}


@dataclass(frozen=True)
class Layout:
    """The columns of an aggregate by what they do.

    Each group and total is a spine column. Its SQL reads the rows `d` of the base.
    A group also says which source column of `d` is never NULL.
    """

    base: Base
    groups: tuple[tuple[SpineColumn, str, str], ...]
    totals: tuple[tuple[SpineColumn, str], ...]


def rows(scope: Scope) -> int:
    """Return the rows of the base, the most groups that it can have, else the usual rows."""
    base = find_base(scope)
    return scope.rows if base is None else base.rows


def spine(scope: Scope) -> Spine | NoShape:
    """Return the query for the groups of the base."""
    if scope.uid in scope.catalog.fixed:
        return NoShape("rows_per_table decides its rows, and groups cannot be counted before then")
    layout = find_layout(scope)
    if isinstance(layout, NoShape):
        return layout
    names = [c.name for c, _, _ in layout.groups]
    selects = [f"{sql} AS {ident(c.name)}" for c, sql, _ in layout.groups]
    selects += [f"{sql} AS {ident(c.name)}" for c, sql in layout.totals]
    where = " AND ".join(f"d.{ident(source)} IS NOT NULL" for _, _, source in layout.groups)
    by = ", ".join(str(i + 1) for i in range(len(names)))
    order = ", ".join(ident(n) for n in names)
    query = (
        f"SELECT row_number() OVER (ORDER BY {order}) AS __pos, * FROM "  # ruff: ignore[suspicious-sql-string-construction]
        f"(SELECT {', '.join(selects)} FROM {layout.base.source} AS d WHERE {where} GROUP BY {by})"
    )
    table = scope.catalog.tables[layout.base.uid].key
    return Spine(
        label=_LABEL,
        query=query,
        columns=tuple(c for c, _, _ in layout.groups) + tuple(c for c, _ in layout.totals),
        grain=frozenset(names),
        keys=(frozenset(names),),
        reads=frozenset({layout.base.uid}),
        notes=(
            f"one row for each {' and '.join(names)} of {table}",
            f"{scope.rows} rows at most: a group without rows of {table} does not appear",
        ),
    )


def find_layout(scope: Scope) -> Layout | NoShape:
    """Return what each column does, or why the table has no groups of a base."""
    base = find_base(scope)
    if base is None:
        return NoShape("its base is not selected")
    table = scope.catalog.tables[base.uid].key
    groups: list[tuple[SpineColumn, str, str]] = []
    for col in scope.table.columns:
        theirs = base.shared.get(col.name)
        if theirs is not None and _is_group(scope, col.name):
            column = replace(
                copied(scope, base, col.name, f"identifies the group, as {table}.{theirs}"),
                nullable=False,
            )
            groups.append((column, f"d.{ident(theirs)}", theirs))
    taken = {c.name for c, _, _ in groups}
    for period in periods.strong_periods(scope, frozenset(taken)):
        source = _source_date(scope, base, period.name)
        if source is None:
            return NoShape(f"{table} has no date to group by {period.name}")
        groups.append(_period_group(scope, table, period, source))
    if len(groups) == 0:
        return NoShape(f"it shares no id, code or period with {table}")
    taken = {c.name for c, _, _ in groups}
    found = (_total(scope, base, c.name) for c in scope.table.columns if c.name not in taken)
    return Layout(base, tuple(groups), tuple(t for t in found if t is not None))


def _is_group(scope: Scope, name: str) -> bool:
    return is_id(name) or is_code(name) or scope.types[name].family in _DATES


def _words(name: str) -> frozenset[str]:
    return frozenset(normalize(name).split("_"))


def _source_date(scope: Scope, base: Base, name: str) -> str | None:
    """Return the date of the base that a period column groups: the one that shares most words."""
    types = scope.catalog.types[base.uid]
    options = [
        c.name
        for c in scope.catalog.tables[base.uid].columns
        if types[c.name].family in _DATES
        and is_past_event(c.name)
        and not is_rare_event(c.name)
        and LOADS.isdisjoint(_words(c.name))
    ]
    if len(options) == 0:
        return None
    mine = _words(name) - PERIOD_WORDS - DATE_WORDS - _ENDS
    return max(options, key=lambda n: len(mine & _words(n)))


def _period_group(
    scope: Scope, table: str, period: Period, source: str
) -> tuple[SpineColumn, str, str]:
    """Return the group of a period column: the first or the last day of its step."""
    step = period.step
    is_end = not _ENDS.isdisjoint(_words(period.name))
    day = f"CAST(d.{ident(source)} AS DATE)"
    sql_type = scope.types[period.name]
    sql = periods.render(periods.floor(step, day, is_end=is_end), period, sql_type)
    which = "last" if is_end else "first"
    what = f"is the {which} day of the {step.label} of {table}.{source}"
    return SpineColumn(period.name, sql_type, what), sql, source


def _total(scope: Scope, base: Base, name: str) -> tuple[SpineColumn, str] | None:
    """Return a column that adds up the rows of a group, by what its name says."""
    sql_type = scope.types[name]
    if is_id(name) or is_code(name) or is_flag(name):
        return None
    words = normalize(name).split("_")
    is_number = sql_type.family in NUMBERS
    if is_number and ("count" in words or {"number", "of"} <= set(words)):
        return _count(scope, base, name, sql_type)
    found = _function(scope, name, words)
    source = None if found is None else _source(scope, base, found[1], is_date=not is_number)
    if found is None or source is None:
        return None
    table = scope.catalog.tables[base.uid].key
    sql = f"TRY_CAST({found[0].value}(d.{ident(source)}) AS {sql_type.sql})"
    what = f"is the {_NAMES[found[0]]} of {table}.{source} in the group"
    return SpineColumn(name, sql_type, what, nullable=True), sql


def _count(scope: Scope, base: Base, name: str, sql_type: SqlType) -> tuple[SpineColumn, str]:
    table = scope.catalog.tables[base.uid].key
    what = f"counts the rows of {table} in the group"
    column = SpineColumn(name, sql_type, what, nullable=not _holds(sql_type, base.rows))
    return column, f"TRY_CAST(count(*) AS {sql_type.sql})"


def _holds(sql_type: SqlType, count: int) -> bool:
    """Return whether a number column holds every count up to `count`."""
    if sql_type.family == Family.INT:
        return sql_type.int_range[1] >= count
    if sql_type.family == Family.DECIMAL:
        return len(str(count)) <= sql_type.precision - sql_type.scale
    return True


def _function(scope: Scope, name: str, words: list[str]) -> tuple[Function, frozenset[str]] | None:
    """Return how a column adds up, and the words that name what it adds up.

    A number without a word for it is a sum, if it is a quantity of money or things.
    """
    is_date = scope.types[name].family in _DATES
    ends, rest = {words[0], words[-1]}, frozenset(words)
    for function, said in (_DATE_WORDS if is_date else _NUMBER_WORDS).items():
        if not said.isdisjoint(ends):
            return function, rest - said
    kind = kind_of(name, scope.types[name])
    return None if is_date or kind not in {Kind.MONEY, Kind.QUANTITY} else (Function.SUM, rest)


def _source(scope: Scope, base: Base, rest: frozenset[str], *, is_date: bool) -> str | None:
    """Return the column of the base that has the words of a total, the one with fewest."""
    types = scope.catalog.types[base.uid]
    families = _DATES if is_date else NUMBERS
    options = [
        c.name
        for c in scope.catalog.tables[base.uid].columns
        if types[c.name].family in families
        and not (is_id(c.name) or is_code(c.name) or is_flag(c.name))
        and len(rest) > 0
        and rest <= _words(c.name)
    ]
    return min(options, key=lambda n: len(_words(n))) if len(options) > 0 else None
