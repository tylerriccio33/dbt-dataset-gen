"""What each column of a history does: who the thing is, when a version holds, what changes."""

from collections.abc import Mapping
from dataclasses import dataclass

from dbt_dataset_gen.inference.history import Versions, find_versions
from dbt_dataset_gen.inference.words import is_id, normalize
from dbt_dataset_gen.manifest import ColumnSpec
from dbt_dataset_gen.scope import Scope
from dbt_dataset_gen.shapes.sharing import Base, find_base
from dbt_dataset_gen.shapes.spine import NoShape
from dbt_dataset_gen.types import Family

_DATES = frozenset({Family.DATE, Family.TIMESTAMP})
# Types whose values a later version may change. Dates identify or order, so they stay.
_CHANGING = frozenset({Family.STRING, Family.INT, Family.DECIMAL, Family.FLOAT, Family.BOOL})
_KEYS = frozenset({"id", "key", "sk", "uuid", "guid"})
_KEY_TYPES = frozenset({Family.INT, Family.DECIMAL, Family.STRING, Family.UUID})
_NUMBERS_ROWS = frozenset({"sk", "key", "uuid", "guid"})
_OF_ROWS = frozenset(
    {"version", "ver", "row", "scd", "hist", "history", "record", "audit", "revision", "rev"}
)


@dataclass(frozen=True)
class Layout:
    """The columns of a history by what they do.

    - `key` identifies the thing: shared with the base, or made for each thing without one.
    - `own` are ids made for each thing, besides the ones of the base.
    - `stable` are shared columns that no version changes, and `changing` those that some do.
    - `surrogates` are different in every row.
    - `begin`, `end`, `loads`, `flags` and `counters` tell the versions apart.
    """

    base: Base | None
    key: tuple[str, ...]
    own: tuple[str, ...]
    stable: tuple[str, ...]
    changing: tuple[str, ...]
    surrogates: tuple[str, ...]
    begin: str | None
    end: str | None
    loads: tuple[str, ...]
    flags: tuple[str, ...]
    counters: tuple[str, ...]

    @property
    def dates(self) -> tuple[str, ...]:
        """The columns that give the versions their dates."""
        return tuple(c for c in (self.begin, self.end, *self.loads) if c is not None)


def find_layout(scope: Scope, *, sizing: bool = False) -> Layout | NoShape:
    """Return what each column does, or why the table has no versions of things.

    While `sizing`, nothing is known yet about the keys of the base, so it is not asked for one.
    """
    base = find_base(scope)
    shared: Mapping[str, str] = {} if base is None else base.shared
    found = find_versions(scope.table, scope.types, skip=shared)
    if base is not None and len(found.starts) == 0:
        lost = find_versions(scope.table, scope.types).starts
        if len(lost) > 0:
            return NoShape(f"{lost[0]} is also a column of its base")
    begin, loads = _begin(scope, found, shared)
    used = {*found.ends[:1], *loads, *found.flags, *found.counters, *shared}
    used |= set() if begin is None else {begin}
    keyed = [c.name for c in scope.table.columns if c.name not in used and _is_key(scope, c.name)]
    surrogates = tuple(n for n in keyed if _is_surrogate(scope, scope.spec(n)))
    own = tuple(n for n in keyed if n not in surrogates)
    key = _key(base, own, scope, sizing=sizing)
    if isinstance(key, NoShape):
        return key
    stable, changing = _changes(scope, base, key)
    layout = Layout(
        base, key, own, stable, changing, surrogates, begin,
        found.ends[0] if len(found.ends) > 0 else None, loads, found.flags, found.counters,
    )  # fmt: skip
    ordered = [layout.begin, layout.end, *layout.flags, *layout.counters]
    if all(c is None for c in ordered):
        return NoShape("nothing tells which version comes last")
    return layout


def _begin(
    scope: Scope, found: Versions, shared: Mapping[str, str]
) -> tuple[str | None, tuple[str, ...]]:
    """Return the column that orders the versions, and the loads after it.

    Without a start of validity, the first load orders them, or else the first other date, which
    may be the time of an event in a log.
    """
    if len(found.starts) > 0:
        return found.starts[0], found.loads
    if len(found.loads) > 0:
        return found.loads[0], found.loads[1:]
    taken = {*found.ends, *shared}
    dated = [c.name for c in scope.table.columns if c.name not in taken]
    others = [n for n in dated if scope.types[n].family in _DATES]
    return (others[0] if len(others) > 0 else None), ()


def _is_key(scope: Scope, name: str) -> bool:
    """Return whether a column may identify things or rows: an id of a type that counts."""
    return normalize(name).split("_")[-1] in _KEYS and scope.types[name].family in _KEY_TYPES


def _is_surrogate(scope: Scope, spec: ColumnSpec) -> bool:
    """Return whether an id is of the row and not of the thing: `acct_hist_id`, `acct_sk`."""
    *stem, last = normalize(spec.name).split("_")
    if spec.unique or spec.primary_key or last in _NUMBERS_ROWS:
        return True
    return last == "id" and (
        not _OF_ROWS.isdisjoint(stem) or scope.catalog.roles.numbers_rows(scope.uid, spec.name)
    )


def _key(
    base: Base | None, own: tuple[str, ...], scope: Scope, *, sizing: bool
) -> tuple[str, ...] | NoShape:
    """Return the columns that identify a thing."""
    if base is None:
        return own if len(own) > 0 else NoShape("no column identifies the thing")
    keys = base.keys(scope)
    if len(keys) == 0 and sizing:
        ids = tuple(n for n in base.shared if is_id(n))
        return ids if len(ids) > 0 else NoShape("it shares no id")
    if len(keys) == 0:
        table = scope.catalog.tables[base.uid].key
        return NoShape(f"no column of {table} that it has identifies a row there")
    return tuple(c.name for c in scope.table.columns if c.name in keys[0])


def _changes(
    scope: Scope, base: Base | None, key: tuple[str, ...]
) -> tuple[tuple[str, ...], tuple[str, ...]]:
    """Return the shared columns that stay the same, and those that versions may change."""
    if base is None:
        return (), ()
    stable: list[str] = []
    changing: list[str] = []
    for name, theirs in base.shared.items():
        is_fixed = is_id(name) or scope.is_distinct((base.uid, theirs))
        if name not in key:
            (stable if is_fixed or scope.types[name].family not in _CHANGING else changing).append(
                name
            )
    return tuple(stable), tuple(changing)
