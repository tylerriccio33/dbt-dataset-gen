"""What a shape reads from the base table of its table."""

from collections.abc import Mapping
from dataclasses import dataclass

from dbt_dataset_gen.scope import Scope
from dbt_dataset_gen.shapes.spine import SpineColumn
from dbt_dataset_gen.sql import qualified


@dataclass(frozen=True)
class Base:
    """The table that a table derives from, and which of its columns the table shares.

    `shared` maps each column of the table to the column of the base that means the same.
    """

    uid: str
    source: str
    rows: int
    shared: Mapping[str, str]

    def keys(self, scope: Scope) -> tuple[frozenset[str], ...]:
        """Return the sets of columns that differ between rows, as named in the table.

        Only sets that the table has entirely count, the smallest first.
        """
        pairs = list(reversed(list(self.shared.items())))
        names: dict[str, str] = {theirs: mine for mine, theirs in pairs}
        found = (
            frozenset(names[n] for n in key)
            for key in scope.keys_of(self.uid)
            if all(n in names for n in key)
        )
        return tuple(sorted(found, key=lambda key: (len(key), sorted(key))))


def find_base(scope: Scope) -> Base | None:
    """Return the base of the table, if the run selects it."""
    uid = scope.kind.base
    if uid is None:
        return None
    table = scope.catalog.tables[uid]
    source = qualified(table.schema, table.identifier)
    return Base(uid, source, scope.catalog.counts[uid], _shared(scope, uid))


def _shared(scope: Scope, uid: str) -> dict[str, str]:
    """Return the columns that mean the same as one of the base, preferably spelled the same."""
    meanings = scope.matches.names
    theirs: dict[str, list[str]] = {}
    for col in scope.catalog.tables[uid].columns:
        theirs.setdefault(meanings[uid, col.name], []).append(col.name)
    found: dict[str, str] = {}
    for col in scope.table.columns:
        options = theirs.get(meanings[scope.ref(col.name)], [])
        same = [n for n in options if n.lower() == col.name.lower()]
        if len(options) > 0:
            found[col.name] = (same if len(same) > 0 else options)[0]
    return found


def copied(scope: Scope, base: Base, name: str, conclusion: str) -> SpineColumn:
    """Return a column whose values all are values of the same column of the base."""
    ref = base.uid, base.shared[name]
    return SpineColumn(
        name,
        scope.catalog.type_of(ref),
        conclusion,
        source=ref,
        nullable=not scope.is_required(ref),
        has_enough=scope.is_distinct(ref),
    )
