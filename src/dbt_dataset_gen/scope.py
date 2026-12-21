from collections.abc import Mapping
from dataclasses import dataclass

from dbt_dataset_gen.catalog import Catalog, Ref
from dbt_dataset_gen.errors import DatasetGenWarning, ImpossibleConstraintError
from dbt_dataset_gen.inference.roles import TableKind
from dbt_dataset_gen.inference.words import is_id
from dbt_dataset_gen.manifest import ColumnSpec, SourceTable
from dbt_dataset_gen.matching import Matches
from dbt_dataset_gen.sql import literal
from dbt_dataset_gen.types import Family, SqlType


@dataclass(frozen=True)
class Written:
    """What is certain about a table written before.

    Its `required` columns never hold NULL, and each of its `keys` is a set of columns whose rows
    differ.
    """

    required: frozenset[str] = frozenset()
    keys: tuple[frozenset[str], ...] = ()


@dataclass(frozen=True)
class Scope:
    """A table to plan, with the sources it can refer to.

    `earlier` holds the tables written before it, and what is certain about their columns.
    """

    catalog: Catalog
    matches: Matches
    uid: str
    earlier: Mapping[str, Written]
    warnings: list[DatasetGenWarning]
    null_rate: float

    @property
    def table(self) -> SourceTable:
        """The table to plan."""
        return self.catalog.tables[self.uid]

    @property
    def types(self) -> Mapping[str, SqlType]:
        """The type of each column."""
        return self.catalog.types[self.uid]

    @property
    def rows(self) -> int:
        """The number of rows to write."""
        return self.catalog.counts[self.uid]

    @property
    def kind(self) -> TableKind:
        """What one row of the table is."""
        return self.catalog.roles.kinds[self.uid]

    @property
    def repeats_things(self) -> bool:
        """Whether the table has several rows for the same thing, like a history."""
        return self.catalog.roles.repeats_things(self.uid)

    def ref(self, name: str) -> Ref:
        """Return the reference to a column of the table."""
        return self.uid, name

    def spec(self, name: str) -> ColumnSpec:
        """Return the requirements on a column of the table."""
        return self.catalog.spec_of(self.ref(name))

    def needs_value(self, name: str) -> bool:
        """Return whether a column may not be NULL: an id, the key of a lookup or by its tests.

        An id like `parent_acct_id`, which refers to another by its name, may be NULL.
        """
        lookup = self.kind.lookup
        if lookup is not None and name in lookup.keys:
            return True
        spec = self.spec(name)
        is_own = is_id(name) and self.matches.pointer(self.ref(name)) is None
        return spec.not_null or spec.primary_key or is_own

    def is_referenced(self, name: str) -> bool:
        """Return whether the relationship of a column in some table refers to this column."""
        return any(
            c.relationship is not None
            and (c.relationship.parent, c.relationship.field) == (self.uid, name)
            for _, c in self.catalog.columns()
        )

    def is_distinct(self, ref: Ref) -> bool:
        """Return whether a column of an earlier table has distinct values and no NULL."""
        return self.is_required(ref) and frozenset({ref[1]}) in self.keys_of(ref[0])

    def is_required(self, ref: Ref) -> bool:
        """Return whether a column of an earlier table never holds NULL."""
        return ref[0] in self.earlier and ref[1] in self.earlier[ref[0]].required

    def keys_of(self, uid: str) -> tuple[frozenset[str], ...]:
        """Return the sets of columns of an earlier table whose rows differ."""
        return self.earlier[uid].keys if uid in self.earlier else ()

    def is_demanded(self, name: str) -> bool:
        """Return whether other tables need specific values of a column."""
        return self.ref(name) in self.matches.demanded


def accepted_literals(
    table: SourceTable, col: ColumnSpec, sql_type: SqlType
) -> tuple[str, ...] | None:
    """Return the accepted values that fit the column as SQL, or None if it accepts any.

    Raises:
        ImpossibleConstraintError: If none of them fit.
    """
    if col.accepted_values is None:
        return None
    values = col.accepted_values
    if sql_type.family == Family.STRING and sql_type.length is not None:
        values = tuple(v for v in values if len(str(v)) <= sql_type.length)
    if len(values) == 0:
        msg = f"{table.key}.{col.name}: no accepted_values fit {sql_type.sql}"
        raise ImpossibleConstraintError(msg)
    return tuple(f"CAST({literal(v)} AS {sql_type.sql})" for v in dict.fromkeys(values))
