from collections.abc import Sequence
from dataclasses import dataclass

from dbt_dataset_gen.columns import ColumnPlan
from dbt_dataset_gen.inference.vocabulary import DATE_WORDS, LIFECYCLES
from dbt_dataset_gen.inference.words import normalize
from dbt_dataset_gen.types import Family

_DATES = frozenset({Family.DATE, Family.TIMESTAMP})
# `valid_to` ends something, but `from_acct_open_dt` opens it.
_ONLY_LAST = frozenset({"from", "to"})


@dataclass(frozen=True)
class Ordering:
    """A date column that belongs after others, and why it cannot move there, if it cannot."""

    column: str
    after: tuple[str, ...]
    obstacle: str | None


@dataclass(frozen=True)
class _Stage:
    """Where a date stands: in which lifecycle, of what, stored how, and how far along."""

    lifecycle: int
    of: tuple[str, ...]
    sql: str
    rank: int

    def precedes(self, other: "_Stage") -> bool:
        same = (self.lifecycle, self.of, self.sql) == (other.lifecycle, other.of, other.sql)
        return same and self.rank < other.rank


def _stage(col: ColumnPlan) -> _Stage | None:
    words = [w for w in normalize(col.name).split("_") if w not in DATE_WORDS]
    for lifecycle, stages in enumerate(LIFECYCLES):
        staged = [w for w in words[:-1] if w in stages and w not in _ONLY_LAST]
        staged += [w for w in words[-1:] if w in stages]
        if len(staged) > 0:
            of = tuple(w for w in words if w not in staged)
            return _Stage(lifecycle, of, col.sql_type.sql, stages[staged[-1]])
    return None


def order_dates(columns: Sequence[ColumnPlan], overridden: set[str]) -> tuple[Ordering, ...]:
    """Pair dates like start_dt/effective_dt/end_dt so later stages never precede earlier ones.

    Unique, keyed, related and enumerated values are final, so they can only anchor others.

    Returns:
        Each column of a later stage, earlier stages first, with the columns it must follow.
    """
    dated = [(c, _stage(c)) for c in columns if c.sql_type.family in _DATES]
    staged = [(c, s) for c, s in dated if s is not None]
    staged.sort(key=lambda item: (item[1].lifecycle, item[1].rank))
    # A numbered column restarts for these, so moving them after the numbering breaks its key.
    numbered_by = {n for c in columns for n in c.partition}
    orderings: list[Ordering] = []
    for col, stage in staged:
        earlier = [c for c, s in staged if s.precedes(stage)]
        anchors = [
            c.name
            for c in earlier
            if c.unique_sql is None or (c.is_numbered and col.name not in numbered_by)
        ]
        if len(earlier) == 0:
            continue
        obstacle = _obstacle(col, overridden)
        if obstacle is None and len(anchors) == 0:
            obstacle = "a key decides the earlier dates"
        names = [c.name for c in earlier] if obstacle is not None else anchors
        orderings.append(Ordering(col.name, tuple(names), obstacle))
    return tuple(orderings)


def _obstacle(col: ColumnPlan, overridden: set[str]) -> str | None:
    """Return what decides the values of a date, so that they cannot move."""
    if col.is_spined:
        return f"the {col.generator} decides its values"
    if col.unique_sql is not None:
        return "a key decides its values"
    if col.fk is not None:
        return "a relationship decides its values"
    if col.accepted is not None:
        return "accepted_values decide its values"
    return "its meta decides its values" if col.name in overridden else None
