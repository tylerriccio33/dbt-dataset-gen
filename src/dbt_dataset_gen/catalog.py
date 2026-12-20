"""The selected tables with everything known about them before the planning starts."""

from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from functools import cached_property

from dbt_dataset_gen.checks import is_checked
from dbt_dataset_gen.inference.codes import key_stem, label_stem
from dbt_dataset_gen.inference.lookups import LookupColumns
from dbt_dataset_gen.inference.roles import Roles
from dbt_dataset_gen.inference.words import normalize
from dbt_dataset_gen.manifest import ColumnSpec, SourceTable
from dbt_dataset_gen.rules import NUMERIC
from dbt_dataset_gen.types import SqlType

type Ref = tuple[str, str]
"""A table id and a column name."""


@dataclass(frozen=True)
class Catalog:
    """The selected tables by id, with the type of each column, the roles and the rows to write.

    The user asked for the row counts of the `fixed` tables.
    """

    tables: Mapping[str, SourceTable]
    types: Mapping[str, Mapping[str, SqlType]]
    roles: Roles
    counts: Mapping[str, int]
    fixed: frozenset[str] = frozenset()

    def columns(self) -> Iterable[tuple[Ref, ColumnSpec]]:
        """Yield every column with its reference, in manifest order."""
        for uid, table in self.tables.items():
            for col in table.columns:
                yield (uid, col.name), col

    def type_of(self, ref: Ref) -> SqlType:
        """Return the type of a column."""
        return self.types[ref[0]][ref[1]]

    def spec_of(self, ref: Ref) -> ColumnSpec:
        """Return the requirements on a column."""
        return next(c for c in self.tables[ref[0]].columns if c.name == ref[1])

    def label(self, ref: Ref) -> str:
        """Return the `source_name.table_name.column` that users see."""
        return f"{self.tables[ref[0]].key}.{ref[1]}"

    def lists(self, ref: Ref) -> bool:
        """Return whether the column holds the codes of a lookup, or describes them."""
        lookup = self.roles.kinds[ref[0]].lookup
        return (
            lookup is not None and lookup.kind is None and ref[1] in {*lookup.keys, *lookup.labels}
        )

    def leader(self, uid: str) -> str | None:
        """Return the key of a lookup whose relationship decides which codes there are.

        Such a lookup has one row for each value of the parent column. A row count, accepted
        values or a check make the key an ordinary column instead.
        """
        table, lookup = self.tables[uid], self.roles.kinds[uid].lookup
        if lookup is None or lookup.kind is not None or uid in self.fixed:
            return None
        for name in lookup.keys:
            spec = self.spec_of((uid, name))
            if spec.relationship is not None:
                is_free = spec.accepted_values is None and not spec.meta.is_tuned
                return name if is_free and not is_checked(table, name) else None
        return None

    @cached_property
    def meanings(self) -> dict[Ref, str]:
        """What each column holds: its normalized name, unless a lookup tells more.

        In `acct_typ_lkp`, the columns `cd` and `desc` mean `account_type_code` and
        `account_type_description`. Elsewhere, `acct_typ` means `account_type_code` as well.
        """
        names = {ref: normalize(ref[1]) for ref, _ in self.columns()}
        used = set(names.values())
        lookups = {u: k.lookup for u, k in self.roles.kinds.items() if k.lookup is not None}
        for uid, lookup in lookups.items():
            for name in (*lookup.keys, *lookup.labels):
                if lookup.kind is not None:
                    # A code of any list means nothing without the name of its list.
                    names[uid, name] = f"{uid}.{name}"
                elif lookup.meaning(name) in used or "" in {key_stem(name), label_stem(name)}:
                    names[uid, name] = lookup.meaning(name)
        for uid, lookup in lookups.items():
            self._name_bare_codes(names, uid, lookup)
        return names

    def _name_bare_codes(self, names: dict[Ref, str], uid: str, lookup: LookupColumns) -> None:
        """Give `acct_typ` the name of the code that a lookup has for it."""
        code = names.get((uid, lookup.keys[0]))
        if lookup.kind is not None or code is None or not code.endswith("code"):
            return
        for ref, _ in self.columns():
            taken = {names[ref[0], c.name] for c in self.tables[ref[0]].columns}
            is_bare = names[ref] == lookup.stem and self.type_of(ref).family in NUMERIC
            if is_bare and ref[0] != uid and code not in taken:
                names[ref] = code
