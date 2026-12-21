"""A detail table holds the lines of a parent, like the lines of an order or of a transaction.

The parents are the rows of the header table, or ids that the shape makes. Every parent has one
line or more: most have few and a few have many. The line number counts from 1 within a parent
without gaps, so a parent and a line number identify a line.
"""

from dataclasses import dataclass

from dbt_dataset_gen.inference.lines import counts_lines
from dbt_dataset_gen.inference.words import is_id
from dbt_dataset_gen.scope import Scope
from dbt_dataset_gen.sequences import sequence
from dbt_dataset_gen.shapes.layout import is_key, is_surrogate
from dbt_dataset_gen.shapes.sharing import Base, copied, find_base
from dbt_dataset_gen.shapes.spine import NoShape, Spine, SpineColumn
from dbt_dataset_gen.shapes.things import fit, made_ids, numbered, with_ids
from dbt_dataset_gen.sql import ident
from dbt_dataset_gen.types import Family, SqlType, power

_ROLE = {True: "identifies the parent, as", False: "is"}
_LABEL = "detail"
AVERAGE = 3
# One in this many extra lines goes to the parents at the top of a skew. The others are spread.
_SKEWED = 4
_PRECISION = 1_000_000


@dataclass(frozen=True)
class Layout:
    """The columns of a detail table by what they do.

    - `key` identifies the parent: shared with the base, or made for each parent.
    - `counter` numbers the lines of a parent, and `surrogates` differ in every row.
    - `copied` columns repeat the value of the parent in the base.
    """

    base: Base | None
    key: tuple[str, ...]
    counter: str | None
    surrogates: tuple[str, ...]
    copied: tuple[str, ...]


def rows(scope: Scope) -> int:
    """Return about three lines for each parent of the base, or the usual rows without one."""
    base = find_base(scope)
    return scope.rows if base is None else AVERAGE * base.rows


def spine(scope: Scope) -> Spine | NoShape:
    """Return the query for the lines of each parent."""
    layout = find_layout(scope)
    if isinstance(layout, NoShape):
        return layout
    count = scope.rows
    parents = max(-(-count // AVERAGE), 1) if layout.base is None else layout.base.rows
    if parents == 0:
        return NoShape("its base has no rows to be the parents of lines")
    room = None if layout.counter is None else _room(scope.types[layout.counter])
    if room is not None and -(-count // parents) > room:
        return NoShape(
            f"{count} rows are more lines of {parents} parents than {layout.counter} holds"
        )
    skewed = room is None or count <= room
    things, columns, reads = _parents(scope, layout, parents)
    lines = (
        f"WITH parents AS ({things}), "  # ruff: ignore[suspicious-sql-string-construction]
        f"slots AS (SELECT e, {_parent(parents, skewed=skewed)} AS __k "
        f"FROM range(1, {count + 1}) AS p(e)), "
        "lines AS (SELECT __k, row_number() OVER (PARTITION BY __k ORDER BY e) AS __n FROM slots)"
    )
    shown = [f"p.{ident(n)}" for n in (*layout.key, *layout.copied)]
    if layout.counter is not None:
        shown.append(f"l.__n AS {ident(layout.counter)}")
        columns.append(_counter(scope, layout.counter))
    query = (
        f"{lines} SELECT row_number() OVER (ORDER BY l.__k, l.__n) AS __pos"  # ruff: ignore[suspicious-sql-string-construction]
        f"{''.join(f', {s}' for s in shown)} FROM lines AS l JOIN parents AS p ON p.__k = l.__k"
    )
    made = [_surrogate(scope, name, count) for name in layout.surrogates]
    if len(made) > 0:
        extra = ", ".join(f"{sql} AS {ident(c.name)}" for c, sql in made)
        query = f"SELECT *, {extra} FROM ({query})"  # ruff: ignore[suspicious-sql-string-construction]
    grain = frozenset({*layout.key, *([] if layout.counter is None else [layout.counter])})
    return Spine(
        label=_LABEL,
        query=query,
        columns=(*columns, *(c for c, _ in made)),
        grain=grain,
        keys=(
            *([grain] if layout.counter is not None else []),
            *(frozenset({c.name}) for c, _ in made),
        ),
        reads=reads,
        notes=_notes(layout, count, parents),
    )


def find_layout(scope: Scope) -> Layout | NoShape:
    """Return what each column does, or why the table has no lines of parents."""
    base = find_base(scope)
    counter = _counter_name(scope)
    keyed = [c for c in scope.table.columns if c.name != counter and is_key(scope, c.name)]
    own = tuple(c.name for c in keyed if is_surrogate(scope, c))
    if base is None:
        parents = [c.name for c in keyed if c.name not in own]
        named = [n for n in parents if scope.catalog.roles.names_id(scope.uid, n)]
        if len(parents) == 0:
            return NoShape("no column identifies the parent")
        return Layout(None, ((named if len(named) > 0 else parents)[0],), counter, own, ())
    keys = base.keys(scope)
    if len(keys) == 0:
        table = scope.catalog.tables[base.uid].key
        return NoShape(f"no column of {table} that it has identifies a row there")
    key = tuple(c.name for c in scope.table.columns if c.name in keys[0])
    surrogates = tuple(n for n in own if n not in key)
    taken = {*key, *surrogates, *([] if counter is None else [counter])}
    copies = tuple(n for n in base.shared if is_id(n) and n not in taken)
    return Layout(base, key, counter, surrogates, copies)


def _counter_name(scope: Scope) -> str | None:
    """Return the column that numbers the lines, like `line_nbr`, `ln_no` or `line_id`.

    A `line_id` counts only if another id says which parent the line is of.
    """
    found = [
        c.name
        for c in scope.table.columns
        if counts_lines(c.name, scope.types[c.name]) and not (c.unique or c.primary_key)
    ]
    others = [c.name for c in scope.table.columns if is_key(scope, c.name)]
    ids = [n for n in found if is_id(n) and any(o != n for o in others)]
    return next(iter([n for n in found if not is_id(n)] + ids), None)


def _room(sql_type: SqlType) -> int:
    """Return the highest number that a column counts to."""
    if sql_type.family == Family.INT:
        return sql_type.int_range[1]
    return power(10, sql_type.precision - sql_type.scale) - 1


def _parents(
    scope: Scope, layout: Layout, parents: int
) -> tuple[str, list[SpineColumn], frozenset[str]]:
    """Return the query for the parents, with `__k`, the columns to keep, and what it reads."""
    base = layout.base
    if base is None:
        made = made_ids(scope, layout.key, parents, "parent")
        return with_ids(numbered(parents), made), list(made.columns), frozenset(made.reads)
    names = (*layout.key, *layout.copied)
    selects = ", ".join(f"{ident(base.shared[n])} AS {ident(n)}" for n in names)
    sql = f"SELECT row_number() OVER (ORDER BY rowid) AS __k, {selects} FROM {base.source}"  # ruff: ignore[suspicious-sql-string-construction]
    table = scope.catalog.tables[base.uid].key
    columns = [
        _unneeded(
            copied(
                scope,
                base,
                n,
                f"{_ROLE[n in layout.key]} {table}.{base.shared[n]}",
            )
        )
        for n in names
    ]
    return sql, columns, frozenset({base.uid})


def _unneeded(column: SpineColumn) -> SpineColumn:
    """Return the column as it is, but no other table can need its values from here."""
    return SpineColumn(
        column.name,
        column.sql_type,
        column.conclusion,
        source=column.source,
        nullable=column.nullable,
    )


def _parent(parents: int, *, skewed: bool) -> str:
    """Return SQL for the parent of the line `e`: each parent has one, then the rest go on."""
    spread = f"1 + CAST((e - {parents} - 1) % {parents} AS BIGINT)"
    if skewed:
        heavy = f"power(CAST(hash(e, 5) % {_PRECISION} AS DOUBLE) / {_PRECISION}, 2)"
        spread = (
            f"CASE WHEN hash(e, 6) % {_SKEWED} = 0 "
            f"THEN 1 + CAST(floor({parents} * {heavy}) AS BIGINT) "
            f"ELSE 1 + CAST(hash(e) % {parents} AS BIGINT) END"
        )
    return f"CASE WHEN e <= {parents} THEN CAST(e AS BIGINT) ELSE {spread} END"


def _counter(scope: Scope, name: str) -> SpineColumn:
    return SpineColumn(name, scope.types[name], "counts the lines of a parent from 1")


def _surrogate(scope: Scope, name: str, count: int) -> tuple[SpineColumn, str]:
    wide = fit(scope.types[name], count)
    sql = sequence(wide, count, "__pos", scope.matches.length(scope.ref(name)))
    return SpineColumn(name, wide, "is different in every row"), sql


def _notes(layout: Layout, count: int, parents: int) -> tuple[str, ...]:
    names = " and ".join(layout.key)
    grain = f"lines of each {names}" + (
        "" if layout.counter is None else f", numbered by {layout.counter}"
    )
    if count < parents:
        size = f"{count} rows for the first {count} of {parents} parents, one line each"
    else:
        size = f"{count} rows for {parents} parents: each has a line, most few, a few many"
    return grain, size
