"""The rows that a shape decides, and how they become a table."""

from collections.abc import Mapping
from dataclasses import dataclass

from dbt_dataset_gen.catalog import Ref
from dbt_dataset_gen.sql import SPINE, ident
from dbt_dataset_gen.types import SqlType


@dataclass(frozen=True)
class SpineColumn:
    """A column that the query of a spine fills, with what is certain about the values.

    The planner keeps a column only if its values are certain to meet the declared metadata.
    Claim no more than is true.

    - `sql_type`: the type that the values fit without a cut or a cast that can fail.
    - `conclusion`: what the report says about the column, like "one row per code".
    - `source`: the column that every value is a copy of, if there is one. Its tests then hold here.
    - `values`: all the values as text, if the shape knows them.
    - `nullable`: whether some values may be NULL.
    - `has_enough`: whether a unique or picky child still finds the values that it needs.
    """

    name: str
    sql_type: SqlType
    conclusion: str
    source: Ref | None = None
    values: tuple[str, ...] | None = None
    nullable: bool = False
    has_enough: bool = False


@dataclass(frozen=True)
class Spine:
    """A query with one row per output row, for some of the columns.

    It selects `__pos`, which counts from 1 without gaps, and each of the `columns` by its name.
    A table with fewer rows than the query gets the first ones. A table never gets more.

    - `label`: what the report calls the generator of these columns.
    - `grain`: the columns that the shape is pointless without.
    - `keys`: sets of columns whose values are distinct in every prefix of the rows, never NULL.
    - `reads`: the ids of the tables that the query reads.
    - `notes`: what the report says about the table as a whole, like how it sized its rows.
    """

    label: str
    query: str
    columns: tuple[SpineColumn, ...]
    grain: frozenset[str]
    keys: tuple[frozenset[str], ...] = ()
    reads: frozenset[str] = frozenset()
    notes: tuple[str, ...] = ()

    @property
    def names(self) -> frozenset[str]:
        """The names of the columns that it fills."""
        return frozenset(c.name for c in self.columns)

    def implies(self, group: frozenset[str]) -> bool:
        """Return whether the rows differ in the columns of `group`."""
        return any(key <= group for key in self.keys)


@dataclass(frozen=True)
class NoShape:
    """Why a table cannot have the shape of its role."""

    reason: str


def create_spine(spine: Spine, types: Mapping[str, SqlType], rows: int) -> str:
    """Return DDL for the first `rows` rows of a spine, in the types of the table."""
    columns = "".join(
        f", CAST({ident(c.name)} AS {types[c.name].sql}) AS {ident(c.name)}" for c in spine.columns
    )
    return (
        f"CREATE OR REPLACE TEMP TABLE {SPINE} AS "  # ruff: ignore[suspicious-sql-string-construction]
        f"SELECT __pos{columns} FROM ({spine.query}) WHERE __pos <= {rows}"
    )
