"""A periodic table has one row for each thing and period, like a daily balance or a monthly rate.

The things are those of the base table, or ids that the shape makes. Periods follow each other
without gaps, up to the latest one that is over. A thing that opened later starts at its
opening. Measures drift from period to period. See `periods` for the dates and `measures` for
the values.

The rows come in the order of the periods, the latest first. A table with fewer rows than
planned then has the latest periods of all things, and older ones of some.
"""

from dataclasses import dataclass, replace

from dbt_dataset_gen.codelists import code_literals, codes_for
from dbt_dataset_gen.inference.words import is_code, is_id
from dbt_dataset_gen.scope import Scope
from dbt_dataset_gen.shapes import periods
from dbt_dataset_gen.shapes.layout import births, is_key, is_surrogate
from dbt_dataset_gen.shapes.measures import Measure, anchored, find_measures, stepped, value
from dbt_dataset_gen.shapes.periods import Period, Step, find_period, named_step
from dbt_dataset_gen.shapes.sharing import Base, copied, find_base
from dbt_dataset_gen.shapes.spine import NoShape, Spine, SpineColumn
from dbt_dataset_gen.shapes.things import made_ids, numbered, with_ids
from dbt_dataset_gen.shapes.timeline import first_day
from dbt_dataset_gen.sql import ident
from dbt_dataset_gen.types import Family

_LABEL = "periodic"
# The periods that a table has by default, and the most that it can have, for each step.
_USUAL = {Step.DAY: 30, Step.WEEK: 26, Step.MONTH: 12, Step.QUARTER: 8, Step.YEAR: 5}
_MOST = {Step.DAY: 3660, Step.WEEK: 520, Step.MONTH: 120, Step.QUARTER: 40, Step.YEAR: 30}
# The default is this many rows for each thing of the base, unless the step allows fewer periods.
_ROLE = {True: "identifies the thing, as", False: "is"}
AVERAGE = 10
_HELD = frozenset({Family.STRING, Family.INT, Family.DECIMAL})


@dataclass(frozen=True)
class Layout:
    """The columns of a periodic table by what they do.

    - `key` identifies the thing: shared with the base, made for each thing, or a code.
    - `copied` columns repeat the value of the thing in the base.
    - `step` is the time between periods, and `why` says where it comes from.
    """

    base: Base | None
    key: tuple[str, ...]
    period: Period
    step: Step
    why: str
    copied: tuple[str, ...]
    measures: tuple[Measure, ...]


def periods_by_default(step: Step) -> int:
    """Return how many periods a thing has if the user asks for no number of rows."""
    return min(AVERAGE, _USUAL[step])


def rows(scope: Scope) -> int:
    """Return rows for every thing of the base over the usual periods, else the usual rows."""
    layout = find_layout(scope, sizing=True)
    if isinstance(layout, Layout) and layout.base is not None:
        return layout.base.rows * periods_by_default(layout.step)
    return scope.rows


def spine(scope: Scope) -> Spine | NoShape:
    """Return the query for the periods of each thing."""
    layout = find_layout(scope)
    if isinstance(layout, NoShape):
        return layout
    things = _things(scope, layout)
    count = scope.rows
    if things.count == 0:
        return NoShape("its base has no rows to be the things of periods")
    used = min(things.count, count)
    steps = -(-count // things.count)
    if steps > _MOST[layout.step]:
        why = f"{count} rows are {steps} {layout.step.label}s of {things.count} things"
        return NoShape(f"{why}, and a table has at most {_MOST[layout.step]}")
    born = births(scope, layout.base)
    # A thing that opened late has fewer periods, so a count that the caller asks for goes
    # further back.
    is_fixed = scope.uid in scope.catalog.fixed
    reach = min(_MOST[layout.step], steps * 2 if is_fixed and len(born) > 0 else steps)
    period, sql_type = layout.period, scope.types[layout.period.name]
    measures = list(enumerate(layout.measures))
    kept = [*layout.key, *layout.copied]
    query = (
        f"WITH things AS (SELECT t.*{_anchors(measures, scope)} FROM ({things.sql}) AS t), "  # ruff: ignore[suspicious-sql-string-construction]
        f"periods AS ({_dates(layout, reach)}), "
        f"pool AS (SELECT t.*, p.__j, p.__d FROM things AS t JOIN periods AS p ON p.__j < {reach} "
        "AND (t.__birth IS NULL OR p.__d >= t.__birth)), "
        f"walked AS (SELECT *{''.join(f', {stepped(i)}' for i, _ in measures)} FROM pool) "
        "SELECT row_number() OVER (ORDER BY __j, __k) AS __pos"
        f"{''.join(f', {ident(n)}' for n in kept)}, "
        f"{periods.render('__d', period, sql_type)} AS {ident(period.name)}"
        f"{''.join(f', {_measure(scope, m, i)}' for i, m in measures)}"
        " FROM walked"
    )
    columns = (*things.columns, *_period_column(scope, layout), *_measure_columns(scope, layout))
    return Spine(
        label=_LABEL,
        query=query,
        columns=columns,
        grain=frozenset({*layout.key, period.name}),
        keys=(frozenset({*layout.key, period.name}),),
        reads=things.reads,
        notes=_notes(scope, layout, things.count, used, steps),
    )


@dataclass(frozen=True)
class _Things:
    """The things as a query that selects `__k`, `__birth` and the columns to keep."""

    sql: str
    count: int
    columns: tuple[SpineColumn, ...]
    reads: frozenset[str]


def find_layout(scope: Scope, *, sizing: bool = False) -> Layout | NoShape:
    """Return what each column does, or why the table has no things and periods.

    While `sizing`, the keys of the base do not exist yet, so the shape wants none.
    """
    period = find_period(scope)
    if isinstance(period, NoShape):
        return period
    base = find_base(scope)
    taken = {period.name}
    key = _key(scope, base, taken, sizing=sizing)
    if isinstance(key, NoShape):
        return key
    if period.name in key:
        return NoShape(f"{period.name} would be both the thing and its period")
    measures = find_measures(scope, base, {*taken, *key})
    shared = {} if base is None else dict(base.shared)
    others = tuple(
        n
        for n in shared
        if (is_id(n) or is_code(n)) and n not in {*taken, *key, *(m.name for m in measures)}
    )
    named = named_step(scope)
    step = period.step if named is None else max(named, period.step)
    if named is None:
        why = f"{period.name} holds {period.step.label}s"
    elif step > named:
        why = f"{period.name} holds only {period.step.label}s, but the name says {named.label}"
    else:
        why = "the name says so"
    return Layout(base, key, period, step, why, others, tuple(measures))


def _key(
    scope: Scope, base: Base | None, taken: set[str], *, sizing: bool
) -> tuple[str, ...] | NoShape:
    """Return the columns that identify a thing."""
    if base is not None:
        keys = base.keys(scope)
        if len(keys) > 0:
            return tuple(c.name for c in scope.table.columns if c.name in keys[0])
        ids = tuple(n for n in base.shared if is_id(n) and n not in taken)
        if sizing and len(ids) > 0:
            return ids
        table = scope.catalog.tables[base.uid].key
        return NoShape(f"no column of {table} that it has identifies a row there")
    ids = [
        c.name
        for c in scope.table.columns
        if c.name not in taken and is_key(scope, c.name) and not is_surrogate(scope, c)
    ]
    named = [n for n in ids if scope.catalog.roles.names_id(scope.uid, n)]
    if len(ids) > 0:
        return ((named if len(named) > 0 else ids)[0],)
    codes = [
        c.name
        for c in scope.table.columns
        if c.name not in taken and is_code(c.name) and scope.types[c.name].family in _HELD
    ]
    return (codes[0],) if len(codes) > 0 else NoShape("no column identifies the thing")


def _things(scope: Scope, layout: Layout) -> _Things:
    """Return the query for the things of the table."""
    base = layout.base
    if base is not None:
        return _base_things(scope, layout, base)
    name = layout.key[0]
    if not is_id(name):
        return _code_things(scope, layout)
    count = max(-(-scope.rows // periods_by_default(layout.step)), 1)
    made = made_ids(scope, layout.key, count)
    ids = with_ids(numbered(count), made)
    sql = f"SELECT *, NULL AS __birth{_nulls(layout)} FROM ({ids})"  # ruff: ignore[suspicious-sql-string-construction]
    return _Things(sql, count, tuple(made.columns), frozenset(made.reads))


def _nulls(layout: Layout) -> str:
    return "".join(f", NULL AS __b{i}" for i, _ in enumerate(layout.measures))


def _base_things(scope: Scope, layout: Layout, base: Base) -> _Things:
    table = scope.catalog.tables[base.uid].key
    names = [*layout.key, *layout.copied]
    selects = [f"{ident(base.shared[n])} AS {ident(n)}" for n in names]
    born = births(scope, base)
    day = f"greatest({', '.join(first_day(b) for b in born)})" if len(born) > 0 else "NULL"
    selects.append(f"CAST({day} AS DATE) AS __birth")
    selects += [
        f"{ident(m.latest)} AS __b{i}" if m.latest is not None else f"NULL AS __b{i}"
        for i, m in enumerate(layout.measures)
    ]
    sql = (
        f"SELECT row_number() OVER (ORDER BY rowid) AS __k, {', '.join(selects)} "  # ruff: ignore[suspicious-sql-string-construction]
        f"FROM {base.source}"
    )
    columns = [
        replace(
            copied(
                scope,
                base,
                n,
                f"{_ROLE[n in layout.key]} {table}.{base.shared[n]}",
            ),
            has_enough=False,
        )
        for n in names
    ]
    return _Things(sql, base.rows, tuple(columns), frozenset({base.uid}))


def _code_things(scope: Scope, layout: Layout) -> _Things:
    """Return the query for things that are the codes of a column."""
    name = layout.key[0]
    ref = scope.ref(name)
    codes = codes_for(scope.catalog, scope.matches, ref)
    accepted = scope.spec(name).accepted_values is not None
    literals = code_literals([c.code for c in codes], scope.types[name], accepted=accepted)
    sql = (
        f"SELECT k AS __k, NULL AS __birth, [{', '.join(literals)}][k] AS {ident(name)}"  # ruff: ignore[suspicious-sql-string-construction]
        f"{_nulls(layout)} FROM range(1, {len(codes) + 1}) AS p(k)"
    )
    column = SpineColumn(
        name, scope.types[name], "is one of the codes", values=tuple(c.code for c in codes)
    )
    return _Things(sql, len(codes), (column,), frozenset())


def _anchors(measures: list[tuple[int, Measure]], scope: Scope) -> str:
    return "".join(f", {anchored(m, scope.types[m.name], i)}" for i, m in measures)


def _dates(layout: Layout, reach: int) -> str:
    period = layout.period
    return periods.dates(layout.step, reach, is_end=period.is_end, is_business=period.is_business)


def _measure(scope: Scope, measure: Measure, index: int) -> str:
    return f"{value(measure, scope.types[measure.name], index)} AS {ident(measure.name)}"


def _period_column(scope: Scope, layout: Layout) -> tuple[SpineColumn, ...]:
    period = layout.period
    latest = periods.latest_text(layout.step, is_end=period.is_end, is_business=period.is_business)
    business = period.is_business and layout.step == Step.DAY
    words = f"{'business ' if business else ''}{layout.step.label}"
    what = f"is a {words} period, the latest being {latest}"
    return (SpineColumn(period.name, scope.types[period.name], what),)


def _measure_columns(scope: Scope, layout: Layout) -> tuple[SpineColumn, ...]:
    found: list[SpineColumn] = []
    for m in layout.measures:
        what = f"drifts by a few percent from {layout.step.label} to {layout.step.label}"
        if m.latest is not None and layout.base is not None:
            table = scope.catalog.tables[layout.base.uid].key
            what += f", and is {table}.{m.latest} in the latest one"
        found.append(SpineColumn(m.name, scope.types[m.name], what, nullable=m.has_gaps))
    return tuple(found)


def _notes(scope: Scope, layout: Layout, things: int, used: int, steps: int) -> tuple[str, ...]:
    """Return what the report says about the grain and the size of the table."""
    names, unit = " and ".join(layout.key), layout.step.label
    grain = f"one row for each {names} and {layout.period.name}"
    if scope.rows < things:
        size = f"{scope.rows} rows for the first {used} of {things} things, in their latest {unit}"
    else:
        size = f"{scope.rows} rows for {things} things over up to {steps} {unit}s"
    asked = "rows_per_table asks for " if scope.uid in scope.catalog.fixed else ""
    return grain, f"periods are {unit}s: {layout.why}", f"{asked}{size}"
