"""The things that a shape repeats, when no base table has them: ids that the shape makes."""

from dataclasses import dataclass, field, replace

from dbt_dataset_gen.scope import Scope
from dbt_dataset_gen.sequences import capacity, peer_values, sequence
from dbt_dataset_gen.shapes.spine import SpineColumn
from dbt_dataset_gen.sql import ident, qualified
from dbt_dataset_gen.types import Family, SqlType

_WIDER = {
    Family.STRING: SqlType(Family.STRING, "VARCHAR"),
    Family.INT: SqlType(Family.INT, "HUGEINT", bits=128),
    Family.DECIMAL: SqlType(Family.DECIMAL, "DECIMAL(38,0)", precision=38, scale=0),
}


@dataclass(frozen=True)
class Made:
    """The ids that the shape makes for each thing, as parts of the SQL of `base`.

    The shape numbers a thing `n.__k`, from 1. `selects` give its ids, after the `joins` of `n`.
    """

    columns: list[SpineColumn] = field(default_factory=list[SpineColumn])
    selects: list[str] = field(default_factory=list[str])
    joins: list[str] = field(default_factory=list[str])
    wheres: list[str] = field(default_factory=list[str])
    reads: set[str] = field(default_factory=set[str])


def fit(sql_type: SqlType, count: int) -> SqlType:
    """Return the type, or a wider one that the column does not take if it cannot hold `count`."""
    return sql_type if capacity(sql_type) >= count else _WIDER.get(sql_type.family, sql_type)


def made_ids(scope: Scope, names: tuple[str, ...], count: int, what: str = "thing") -> Made:
    """Return the ids of `count` things: numbers, or values of the parent that they refer to."""
    made = Made()
    for index, name in enumerate(names):
        sql_type, rel = scope.types[name], scope.spec(name).relationship
        wide = fit(sql_type, count)
        column = SpineColumn(name, wide, f"one for each {what}")
        sql = sequence(wide, count, "n.__k", scope.matches.length(scope.ref(name)))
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
        made.columns.append(column)
    return made


def numbered(count: int) -> str:
    """Return a query for `count` things, numbered `__k` from 1."""
    return f"SELECT k AS __k FROM range(1, {count + 1}) AS p(k)"  # ruff: ignore[suspicious-sql-string-construction]


def with_ids(things: str, made: Made) -> str:
    """Return a query for the `things`, a query that selects `__k`, with the ids the shape made."""
    selects = "".join(f", {s}" for s in made.selects)
    where = "" if len(made.wheres) == 0 else f" WHERE {' AND '.join(made.wheres)}"
    return f"SELECT n.*{selects} FROM ({things}) AS n {' '.join(made.joins)}{where}"  # ruff: ignore[suspicious-sql-string-construction]
