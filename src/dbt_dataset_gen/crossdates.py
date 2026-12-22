"""Keeps the dates of a row in line with the thing that it refers to.

An event happens after the thing that it is about has opened, and not after it has closed. A row
gets no earlier date than its parent. The planner finds the parent through an id that the row
shares with it. Only dates that nothing else decides move.
"""

from collections.abc import Sequence
from dataclasses import dataclass

from dbt_dataset_gen.catalog import Ref
from dbt_dataset_gen.checks import all_checks, mentions
from dbt_dataset_gen.columns import ColumnPlan
from dbt_dataset_gen.decisions import Decision
from dbt_dataset_gen.inference.history import LOADS
from dbt_dataset_gen.inference.markers import TableRole
from dbt_dataset_gen.inference.vocabulary import LIFECYCLES, RARE_STAGES
from dbt_dataset_gen.inference.words import is_id, is_past_event, is_rare_event, normalize
from dbt_dataset_gen.lifecycle import Ordering, blocker
from dbt_dataset_gen.scope import Scope
from dbt_dataset_gen.shapes.layout import is_birth
from dbt_dataset_gen.sql import qualified
from dbt_dataset_gen.types import Family

_DATES = frozenset({Family.DATE, Family.TIMESTAMP})
_CLOSES = frozenset(w for w in RARE_STAGES if w in LIFECYCLES[0])


@dataclass(frozen=True)
class CrossDates:
    """Dates of a table that lie after the birth of the row that its id refers to, in `parent`.

    The `child_id` holds values of the `parent_id` of the parent, `target`.
    No `columns` date is before the `birth` of its parent.
    Each is not after its `close`, if it has one.
    """

    parent: str
    target: str
    child_id: str
    parent_id: str
    birth: str
    close: str | None
    columns: tuple[str, ...]
    is_cast: bool


def plan_cross_dates(
    scope: Scope, columns: Sequence[ColumnPlan], ordered: Sequence[Ordering]
) -> tuple[CrossDates | None, tuple[Decision, ...]]:
    """Return the dates to keep in line with the parent of the rows, and the decision."""
    later = {o.column for o in ordered}
    free = [c for c in columns if c.name not in later and _is_free(scope, c, columns)]
    link = _link(scope, columns) if len(free) > 0 else None
    if link is None:
        return None, ()
    child_id, home = link
    names = _dates(scope, home[0])
    birth = max(names.births, key=_age, default=None)
    if birth is None:
        return None, ()
    close = next(iter(names.closes), None)
    parent = scope.catalog.tables[home[0]]
    found = CrossDates(
        parent=parent.key,
        target=qualified(parent.schema, parent.identifier),
        child_id=child_id,
        parent_id=home[1],
        birth=birth,
        close=close,
        columns=tuple(c.name for c in free),
        is_cast=scope.types[child_id].sql != scope.catalog.type_of(home).sql,
    )
    return found, tuple(_decision(scope, found, name) for name in found.columns)


def _decision(scope: Scope, found: CrossDates, name: str) -> Decision:
    conclusion = f"never before {found.parent}.{found.birth}"
    if found.close is not None:
        conclusion += f", and not after {found.parent}.{found.close}"
    why = f"{found.child_id} refers to {found.parent}.{found.parent_id}"
    return Decision(scope.table.key, name, conclusion, (why, f"{name} is free to move"))


def _is_free(scope: Scope, col: ColumnPlan, columns: Sequence[ColumnPlan]) -> bool:
    """Return whether a date can move: it is no later stage, and nothing decides its values."""
    table, name = scope.table, col.name
    tuned = {c.name for c in table.columns if c.meta.is_tuned}
    numbered_by = {n for c in columns for n in c.partition}
    is_date = col.sql_type.family in _DATES
    says_so = scope.kind.role == TableRole.EVENT and LOADS.isdisjoint(normalize(name).split("_"))
    return (
        is_date
        and (says_so or is_birth(name))
        and is_past_event(name)
        and not is_rare_event(name)
        and blocker(col, tuned) is None
        and name not in numbered_by
        and not any(mentions(check, name) for check in all_checks(table))
        and not any(name in group for group in table.unique_sets)
        and not scope.is_demanded(name)
        and not scope.is_referenced(name)
    )


def _link(scope: Scope, columns: Sequence[ColumnPlan]) -> tuple[str, Ref] | None:
    """Return the first id of the table that refers to a distinct id of an earlier table."""
    for col in columns:
        home = _home(scope, col)
        if home is not None and home[0] != scope.uid and scope.is_distinct(home):
            return col.name, home
    return None


def _home(scope: Scope, col: ColumnPlan) -> Ref | None:
    """Return the column that an id takes its values from, if it takes them."""
    if not is_id(col.name) or col.is_spined:
        return None
    if col.fk is not None:
        rel = scope.spec(col.name).relationship
        return None if rel is None or rel.parent is None else (rel.parent, rel.field)
    if col.generator.startswith("shared("):
        ref = scope.ref(col.name)
        found = scope.matches.pointer(ref)
        peer = scope.matches.peer(ref, scope.earlier)
        return peer if peer is not None or found is None else found.home
    return None


@dataclass(frozen=True)
class _Dates:
    births: tuple[str, ...]
    closes: tuple[str, ...]


def _dates(scope: Scope, uid: str) -> _Dates:
    """Return the columns of a table that tell when a thing began, and when it ended."""
    types = scope.catalog.types[uid]
    names = [c.name for c in scope.catalog.tables[uid].columns if types[c.name].family in _DATES]
    births = tuple(n for n in names if is_birth(n) and is_past_event(n) and not is_rare_event(n))
    closes = tuple(n for n in names if not _CLOSES.isdisjoint(normalize(n).split("_")))
    return _Dates(births, closes)


def _age(name: str) -> tuple[bool, int]:
    """Return how far along the lifecycle a birth is, so that the latest one is the greatest."""
    words = normalize(name).split("_")
    opened = [LIFECYCLES[0][w] for w in words if w in LIFECYCLES[0]]
    return (len(opened) > 0, max(opened, default=0))
