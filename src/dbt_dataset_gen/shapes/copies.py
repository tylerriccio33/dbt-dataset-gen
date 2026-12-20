"""A copy has the rows of its base: a view, a staging table or a backup.

Each column that means the same as one of the base is copied row by row, and the others keep their
usual generators. A copy with fewer rows than its base has the first ones. Where the base is a
history, the copy has the rows of the history, so its key is the key of the history.
"""

from dbt_dataset_gen.inference.words import is_id
from dbt_dataset_gen.scope import Scope
from dbt_dataset_gen.shapes.sharing import copied, find_base
from dbt_dataset_gen.shapes.spine import NoShape, Spine
from dbt_dataset_gen.sql import ident

_LABEL = "copy"


def rows(scope: Scope) -> int:
    """Return as many rows as the base has, or the usual number without a base."""
    base = find_base(scope)
    return scope.rows if base is None else base.rows


def spine(scope: Scope) -> Spine | NoShape:
    """Return the query for the rows of the base."""
    base = find_base(scope)
    if base is None:
        return NoShape("its base is not selected")
    if scope.rows > base.rows:
        return NoShape(f"its base has only {base.rows} rows")
    if len(base.shared) == 0:
        return NoShape("it has no column that its base has")
    table = scope.catalog.tables[base.uid].key
    columns = tuple(copied(scope, base, n, f"copies {table}.{t}") for n, t in base.shared.items())
    names = ", ".join(f"{ident(t)} AS {ident(n)}" for n, t in base.shared.items())
    keys = base.keys(scope)
    ids = [n for n in base.shared if is_id(n)]
    return Spine(
        label=_LABEL,
        query=f"SELECT row_number() OVER (ORDER BY rowid) AS __pos, {names} FROM {base.source}",  # ruff: ignore[suspicious-sql-string-construction]
        columns=columns,
        grain=keys[0]
        if len(keys) > 0
        else frozenset(ids)
        if len(ids) > 0
        else frozenset(base.shared),
        keys=keys,
        reads=frozenset({base.uid}),
    )
