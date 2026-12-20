import re
from collections.abc import Mapping
from dataclasses import dataclass

from dbt_dataset_gen.errors import DatasetGenWarning, ImpossibleConstraintError
from dbt_dataset_gen.manifest import ColumnSpec, SourceTable
from dbt_dataset_gen.matching import Catalog, Matches
from dbt_dataset_gen.sql import literal
from dbt_dataset_gen.types import Family, SqlType


@dataclass(frozen=True)
class Scope:
    """A table to plan, with the sources it can refer to and the tables written before it."""

    table: SourceTable
    catalog: Catalog
    matches: Matches
    earlier: tuple[str, ...]
    warnings: list[DatasetGenWarning]
    null_rate: float

    @property
    def types(self) -> Mapping[str, SqlType]:
        """The type of each column."""
        return self.catalog.types[self.table.unique_id]

    @property
    def rows(self) -> int:
        """The number of rows to write."""
        return self.catalog.counts[self.table.unique_id]

    @property
    def is_history(self) -> bool:
        """Whether the table is a slowly changing dimension."""
        return self.matches.is_history(self.table.unique_id)

    def is_demanded(self, name: str) -> bool:
        """Return whether other tables need specific values of a column."""
        return (self.table.unique_id, name) in self.matches.demanded


def all_checks(table: SourceTable) -> tuple[str, ...]:
    """Return the check constraints of a table and its columns."""
    return tuple(c for col in table.columns for c in col.checks) + table.checks


def is_checked(table: SourceTable, name: str) -> bool:
    """Return whether a check limits the column by more than `> 0` or `is not null`."""
    word = rf"(?<!\w){re.escape(name)}(?!\w)"
    harmless = rf"\W*{word}\W*(?:>\s*0|>=\s*[01]|is\s+not\s+null)\W*"
    return any(
        re.search(word, check, re.IGNORECASE) is not None
        and re.fullmatch(harmless, check, re.IGNORECASE) is None
        for check in all_checks(table)
    )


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
