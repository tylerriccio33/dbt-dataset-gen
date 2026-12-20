"""A history holds versions of things, and the latest version of each thing is its base row.

Each thing of the base table has one or more versions, about three on average. Within a thing:

- Validity follows without overlap. Dates strictly increase and none lies ahead. A DATE ends the
  day before the next version starts, and a TIMESTAMP ends when the next one starts.
- Only the last version is current. Its end is NULL if the column may be NULL, else the last date
  of the type. Its flag says yes and the flags of all others no. Counters run from 1.
- The last version equals the base row in every shared column. Earlier versions differ from it in
  one or more changing columns, but ids, keys and dates never change.
- The first version begins on or after the birth of the thing in the base.
  Each load date is no earlier than the start of its version.

Without a base, the shape makes the things itself, one for about each three rows.
"""

from dataclasses import dataclass, field, replace

from dbt_dataset_gen.checks import all_checks, excludes_null
from dbt_dataset_gen.scope import Scope
from dbt_dataset_gen.sequences import capacity, peer_values, sequence
from dbt_dataset_gen.shapes import timeline
from dbt_dataset_gen.shapes.layout import Layout, find_layout, is_birth
from dbt_dataset_gen.shapes.sharing import copied
from dbt_dataset_gen.shapes.spine import NoShape, Spine, SpineColumn
from dbt_dataset_gen.shapes.timeline import Birth, Query, Unit
from dbt_dataset_gen.sql import ident, literal, qualified
from dbt_dataset_gen.types import Family, SqlType

_LABEL = "history"
AVERAGE = 3
# The last date of each type that holds less than 9999-12-31.
_FOREVER = {"TIMESTAMP_NS": "2262-04-11"}
_FLAGS = (("Y", "N"), ("y", "n"), ("T", "F"), ("true", "false"), ("yes", "no"), ("1", "0"))
_WIDER = {
    Family.STRING: SqlType(Family.STRING, "VARCHAR"),
    Family.INT: SqlType(Family.INT, "HUGEINT", bits=128),
    Family.DECIMAL: SqlType(Family.DECIMAL, "DECIMAL(38,0)", precision=38, scale=0),
}


@dataclass(frozen=True)
class _Filled:
    """A column of the spine and the SQL for its value in each version.

    A column that `counts` the rows gets its value once the rows have numbers.
    """

    column: SpineColumn
    sql: str
    counts: bool = False


@dataclass(frozen=True)
class _Made:
    """The ids that the shape makes for each thing, as parts of the SQL of `base`."""

    filled: list[_Filled] = field(default_factory=list[_Filled])
    selects: list[str] = field(default_factory=list[str])
    joins: list[str] = field(default_factory=list[str])
    wheres: list[str] = field(default_factory=list[str])
    reads: set[str] = field(default_factory=set[str])


def rows(scope: Scope) -> int:
    """Return about three versions for each thing of the base, or the usual rows without one."""
    layout = find_layout(scope, sizing=True)
    if isinstance(layout, Layout) and layout.base is not None:
        return AVERAGE * layout.base.rows
    return scope.rows


def spine(scope: Scope) -> Spine | NoShape:
    """Return the query for the versions of each thing."""
    layout = find_layout(scope)
    if isinstance(layout, NoShape):
        return layout
    count = scope.rows
    things = -(-count // AVERAGE) if layout.base is None else layout.base.rows
    unit = timeline.unit_of([scope.types[c].family for c in layout.dates])
    if unit == Unit.DAY and -(-count // min(count, max(things, 1))) > timeline.MAX_PER_THING:
        return NoShape(f"{count} rows are more versions of {things} things than they have days")
    made = _made_ids(scope, layout, things)
    filled = [
        *made.filled,
        *_shared(scope, layout),
        *_dates(scope, layout, unit),
        *_marks(scope, layout, count),
    ]
    query = Query(
        base=_base(scope, layout, made, things),
        rows=count,
        unit=unit,
        births=[Birth(f"__b{i}", f) for i, (_, f) in enumerate(_births(scope, layout))],
        pools=_pools(layout),
        limit=min((scope.types[c].int_range[1] for c in layout.counters), default=count),
        columns={f.column.name: f.sql for f in filled if not f.counts},
        numbered={f.column.name: f.sql for f in filled if f.counts},
    )
    ordered = [
        layout.begin,
        *layout.counters[:1],
        None if layout.end is None or _may_be_null(scope, layout.end) else layout.end,
    ]
    keys = [c for c in ordered if c is not None]
    return Spine(
        label=_LABEL,
        query=timeline.build(query),
        columns=tuple(f.column for f in filled),
        grain=frozenset({*layout.key, *keys[:1]}),
        keys=(
            *(frozenset({*layout.key, c}) for c in keys),
            *(frozenset({s}) for s in layout.surrogates),
        ),
        reads=frozenset({*made.reads, *([] if layout.base is None else [layout.base.uid])}),
    )


def _made_ids(scope: Scope, layout: Layout, things: int) -> _Made:
    """Return the ids that each thing gets: numbers, or values of the parent that they refer to."""
    made = _Made()
    for index, name in enumerate(layout.own):
        sql_type, rel = scope.types[name], scope.spec(name).relationship
        wide = _fit(sql_type, things)
        column = SpineColumn(name, wide, "one for each thing")
        sql = sequence(wide, things, "n.__k", scope.matches.length(scope.ref(name)))
        if rel is not None and rel.parent is not None:
            parent = scope.catalog.tables[rel.parent]
            peers = peer_values(qualified(parent.schema, parent.identifier), rel.field, sql_type)
            made.joins.append(
                f"CROSS JOIN (SELECT list(k ORDER BY rank) AS ids FROM ({peers})) AS r{index}"  # ruff: ignore[suspicious-sql-string-construction]
            )
            made.wheres.append(f"r{index}.ids[n.__k] IS NOT NULL")
            made.reads.add(rel.parent)
            column = replace(column, sql_type=sql_type, source=(rel.parent, rel.field))
            sql = f"r{index}.ids[n.__k]"
        made.selects.append(f"{sql} AS {ident(name)}")
        made.filled.append(_Filled(column, ident(name)))
    return made


def _fit(sql_type: SqlType, count: int) -> SqlType:
    """Return the type, or a wider one that the column does not take if it cannot hold `count`."""
    return sql_type if capacity(sql_type) >= count else _WIDER.get(sql_type.family, sql_type)


def _shared(scope: Scope, layout: Layout) -> list[_Filled]:
    """Return the columns that the history has of its base."""
    base = layout.base
    if base is None:
        return _born(scope, layout)
    table = scope.catalog.tables[base.uid].key
    found: list[_Filled] = []
    for name in (*layout.key, *layout.stable, *layout.changing):
        what = "identifies the thing, as" if name in layout.key else "is"
        theirs = f"{table}.{base.shared[name]}"
        column = replace(copied(scope, base, name, f"{what} {theirs}"), has_enough=False)
        if name in layout.changing:
            column = replace(column, conclusion=f"is {theirs} in the last version, then differs")
            found.append(_Filled(column, _differs(layout, name, nullable=column.nullable)))
        else:
            found.append(_Filled(column, ident(name)))
    return found


def _born(scope: Scope, layout: Layout) -> list[_Filled]:
    """Return the dates of birth of the things that the shape made, before their first version."""
    return [
        _Filled(
            SpineColumn(name, scope.types[name], "is the same in every version of a thing"),
            timeline.birth(),
        )
        for name in layout.stable
    ]


def _differs(layout: Layout, name: str, *, nullable: bool) -> str:
    """Return SQL for a changing column: the base value in the last version, else maybe another."""
    index = layout.changing.index(name)
    pool, col = f"__p{index}", ident(name)
    pick = f"CAST(hash(__k, __v, {index}) % len({pool}) AS BIGINT)"
    other = f"{pool}[1 + ({pick} + 1) % len({pool})]"
    last = "NULL" if nullable else col
    other_value = (
        f"CASE WHEN coalesce(len({pool}), 0) = 0 THEN {col} "
        f"WHEN {pool}[1 + {pick}] IS DISTINCT FROM {col} THEN {pool}[1 + {pick}] "
        f"WHEN len({pool}) > 1 THEN {other} ELSE {last} END"
    )
    chosen = (
        f"hash(__k, __v) % {len(layout.changing)} = {index} OR hash(__k, __v, {index}, 7) % 3 = 0"
    )
    return f"CASE WHEN __v < __n AND ({chosen}) THEN {other_value} ELSE {col} END"


def _pools(layout: Layout) -> str | None:
    """Return SQL for the different values of each changing column, in one row."""
    base = layout.base
    if base is None or len(layout.changing) == 0:
        return None
    pools = ", ".join(
        f"list(DISTINCT {ident(base.shared[n])}) FILTER (WHERE {ident(base.shared[n])} IS NOT NULL)"
        f" AS __p{i}"
        for i, n in enumerate(layout.changing)
    )
    return f"SELECT {pools} FROM {base.source}"  # ruff: ignore[suspicious-sql-string-construction]


def _births(scope: Scope, layout: Layout) -> list[tuple[str, Family]]:
    """Return the dates of the base before which a thing has no version, with their types."""
    if layout.base is None:
        return []
    uid, types = layout.base.uid, scope.catalog.types[layout.base.uid]
    return [
        (c.name, types[c.name].family)
        for c in scope.catalog.tables[uid].columns
        if types[c.name].family in {Family.DATE, Family.TIMESTAMP} and is_birth(c.name)
    ]


def _base(scope: Scope, layout: Layout, made: _Made, things: int) -> str:
    """Return the SQL for `base`: a row for each thing, with the values that its versions share."""
    base = layout.base
    if base is None:
        numbered = f"SELECT k AS __k FROM range(1, {things + 1}) AS p(k)"  # ruff: ignore[suspicious-sql-string-construction]
    else:
        used = {*layout.key, *layout.stable, *layout.changing}
        columns = [f"{ident(t)} AS {ident(n)}" for n, t in base.shared.items() if n in used]
        columns += [f"{ident(c)} AS __b{i}" for i, (c, _) in enumerate(_births(scope, layout))]
        numbered = ", ".join(["SELECT row_number() OVER (ORDER BY rowid) AS __k", *columns])
        numbered += f" FROM {base.source}"
    selects = "".join(f", {s}" for s in made.selects)
    where = "" if len(made.wheres) == 0 else f" WHERE {' AND '.join(made.wheres)}"
    return f"SELECT n.*{selects} FROM ({numbered}) AS n {' '.join(made.joins)}{where}"  # ruff: ignore[suspicious-sql-string-construction]


def _dates(scope: Scope, layout: Layout, unit: Unit | None) -> list[_Filled]:
    """Return the dates of the versions."""
    if unit is None:
        return []
    found: list[_Filled] = []
    if layout.begin is not None:
        column = SpineColumn(
            layout.begin, scope.types[layout.begin], "starts each version after the last"
        )
        found.append(_Filled(column, "__s"))
    if layout.end is not None:
        found.append(_ending(scope, layout.end))
    loads: str | None = None
    zoned = layout.begin is not None and scope.types[layout.begin].sql == "TIMESTAMPTZ"
    for position, name in enumerate(layout.loads):
        loads = timeline.load(unit, position, loads, zoned=zoned)
        column = SpineColumn(name, scope.types[name], "is not before its version starts")
        found.append(_Filled(column, loads))
    return found


def _ending(scope: Scope, name: str) -> _Filled:
    """Return the end of each version, which is open in the last one."""
    sql_type = scope.types[name]
    is_date = sql_type.family == Family.DATE
    nullable = _may_be_null(scope, name)
    when = "the day before the next version starts" if is_date else "when the next one starts"
    last = _FOREVER.get(sql_type.sql, "9999-12-31")
    forever = f"CAST({literal(last)} AS {'DATE' if is_date else 'TIMESTAMP'})"
    last = "NULL" if nullable else forever
    column = SpineColumn(name, sql_type, f"ends a version {when}", nullable=nullable)
    return _Filled(
        column,
        f"CASE WHEN __v < __n THEN {timeline.end_of(sql_type.family)} ELSE {last} END",
    )


def _may_be_null(scope: Scope, name: str) -> bool:
    """Return whether nothing forbids NULL in a column."""
    table = scope.table
    in_set = any(name in group for group in table.unique_sets)
    barred = any(excludes_null(check, name) for check in all_checks(table))
    return not (scope.needs_value(name) or in_set or barred)


def _marks(scope: Scope, layout: Layout, count: int) -> list[_Filled]:
    """Return the flags, the counters and the keys of rows."""
    found: list[_Filled] = []
    for name in layout.flags:
        pair = _flag_pair(scope, name)
        if pair is not None:
            (yes, no), texts = pair
            column = SpineColumn(
                name, scope.types[name], "says yes in the last version only", values=texts
            )
            found.append(_Filled(column, f"CASE WHEN __v = __n THEN {yes} ELSE {no} END"))
    for name in layout.counters:
        column = SpineColumn(name, scope.types[name], "counts the versions of a thing from 1")
        found.append(_Filled(column, "__v"))
    for name in layout.surrogates:
        wide = _fit(scope.types[name], count)
        sql = sequence(wide, count, "__pos", scope.matches.length(scope.ref(name)))
        found.append(
            _Filled(SpineColumn(name, wide, "is different in every row"), sql, counts=True)
        )
    return found


def _flag_pair(scope: Scope, name: str) -> tuple[tuple[str, str], tuple[str, str]] | None:
    """Return the SQL and the text of the values that say yes and no, if the column allows two."""
    sql_type, accepted = scope.types[name], scope.spec(name).accepted_values
    if sql_type.family == Family.BOOL:
        return ("TRUE", "FALSE"), ("true", "false")
    if sql_type.family == Family.STRING:
        fits = [p for p in _FLAGS if sql_type.length is None or max(map(len, p)) <= sql_type.length]
    else:
        has_room = sql_type.family != Family.DECIMAL or sql_type.precision > sql_type.scale
        fits = (
            [("1", "0")]
            if sql_type.family in {Family.INT, Family.DECIMAL, Family.FLOAT} and has_room
            else []
        )
    allowed = None if accepted is None else {str(v) for v in accepted}
    pair = next((p for p in fits if allowed is None or set(p) <= allowed), None)
    if pair is None:
        return None
    sql = pair if sql_type.family != Family.STRING else (literal(pair[0]), literal(pair[1]))
    return sql, pair
