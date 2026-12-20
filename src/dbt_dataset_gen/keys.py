from dataclasses import dataclass

from dbt_dataset_gen.errors import ImpossibleConstraintError
from dbt_dataset_gen.inference.words import is_code, is_flag, is_id
from dbt_dataset_gen.scope import Scope, accepted_literals
from dbt_dataset_gen.sequences import TEXTUAL, capacity


@dataclass(frozen=True)
class Keys:
    """How the unique sets hold: distinct columns, numbered columns and NOT NULL columns.

    `partitions` maps a numbered column to the columns it restarts for.
    """

    unique: set[str]
    partitions: dict[str, tuple[str, ...]]
    not_null: set[str]


def key_unique_sets(scope: Scope) -> Keys:
    """Make each unique set hold by keying it on one column.

    The key column counts up within each combination of the set's other columns, if its type
    allows. The others then keep a realistic spread. Otherwise the key column itself is unique.
    Key columns are NOT NULL because unique_combination_of_columns groups NULLs together.

    Returns:
        The columns that carry the unique sets.
    """
    table = scope.table
    unique_names = {c.name for c in table.columns if c.unique}
    free = {c.name for c in table.columns if c.relationship is None and c.accepted_values is None}
    partitions: dict[str, tuple[str, ...]] = {}
    keyed: set[str] = set()
    for group in table.unique_sets:
        whole = [n for n in group if n in unique_names and n not in partitions]
        nested = [n for n in group if n in partitions and set(partitions[n]) <= set(group)]
        if len(whole) > 0 or len(nested) > 0:
            keyed.add([*whole, *nested][0])
            continue
        name = _pick_unique(scope, group)
        keyed.add(name)
        if name in partitions:
            del partitions[name]  # keys two sets: make it unique outright
            continue
        unique_names.add(name)
        others = tuple(n for n in group if n != name)
        # Numbering reads the other columns' generated values, so it must not renumber them too.
        linked = {name, *others} & {n for k, v in partitions.items() for n in (k, *v)}
        numberable = scope.types[name].family not in TEXTUAL and name in free
        if numberable and len(others) > 0 and len(linked) == 0:
            partitions[name] = others
    return Keys(unique_names - set(partitions), partitions, keyed)


def _pick_unique(scope: Scope, group: tuple[str, ...]) -> str:
    columns = {c.name: c for c in scope.table.columns}
    for name in sorted(group, key=lambda n: _key_rank(scope, n)):
        col = columns[name]
        if col.relationship is None:
            accepted = accepted_literals(scope.table, col, scope.types[name])
            if capacity(scope.types[name], accepted) >= scope.rows:
                return name
    for name in group:
        rel = columns[name].relationship
        counts = scope.catalog.counts
        if rel is not None and rel.parent is not None and counts[rel.parent] >= scope.rows:
            return name
    msg = (
        f"{scope.table.key}: no column of unique set {list(group)} can hold "
        f"{scope.rows} distinct values"
    )
    raise ImpossibleConstraintError(msg)


def _key_rank(scope: Scope, name: str) -> int:
    """Return the sort key of a column that can key a unique set, so that ids still repeat."""
    numberable = scope.types[name].family not in TEXTUAL
    if scope.is_demanded(name):
        # Numbering within the other columns would leave too few values for its children.
        return 5 if numberable else 0
    if is_code(name) or is_flag(name):
        return 4
    if is_id(name):
        return 3 if scope.is_history else 1
    return 0 if numberable else 2
