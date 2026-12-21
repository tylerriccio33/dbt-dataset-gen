"""A bridge holds each combination of two ids once, like the customers of an account.

Each id comes from its home, the table that has the ids. When there is none, the shape makes the
ids. Most ids of the left side have one partner and a few have two or three. Not every id of the
left side appears. A bridge that joins a table to itself, like `PARTY_ID` and `RELATED_PARTY_ID`,
never pairs an id with itself.
"""

import math
from dataclasses import dataclass, replace
from math import ceil

from dbt_dataset_gen.catalog import Ref
from dbt_dataset_gen.scope import Scope
from dbt_dataset_gen.sequences import peer_values, sequence
from dbt_dataset_gen.shapes.layout import is_key, is_surrogate
from dbt_dataset_gen.shapes.spine import NoShape, Spine, SpineColumn
from dbt_dataset_gen.shapes.things import fit
from dbt_dataset_gen.sql import ident, qualified
from dbt_dataset_gen.types import holds

_LABEL = "bridge"
# How many partners an id of the left side has on average, how many of those ids appear, and how
# many rows there are for each id of the left side by default.
_PARTNERS = 1.4
_SEEN = 0.85
_USUAL = 1.2
_SKEW = 1.5
# A skew gives the first id at most this many partners more than its share.
_SPARE = 2
_MADE_MIN = 3
_PAIR = 2
_RIGHT_MORE = 1.1
# Words that say which part an id plays, in front of the name of the thing: `related_party_id`.
_PARTS = frozenset({
    "related", "parent", "child", "primary", "secondary", "from", "to", "source", "src",
    "target", "tgt", "linked", "joint", "other", "owner", "master", "sub", "left", "right",
    "first", "second", "new", "old", "prior", "previous", "next", "associated",
})  # fmt: skip


@dataclass(frozen=True)
class Pool:
    """Where the ids of a column come from: a column of a `home` table, else made numbers.

    `kind` says what the ids are of, and `size` how many different ones there are, if the home
    says so.
    """

    name: str
    kind: str
    home: Ref | None = None
    size: int | None = None

    @property
    def known(self) -> int:
        """How many ids there are, or 0 if that is not known yet."""
        return 0 if self.size is None else self.size


@dataclass(frozen=True)
class Layout:
    """The two sides of a bridge. They are the same table if `is_self`."""

    left: Pool
    right: Pool

    @property
    def is_self(self) -> bool:
        """Whether both sides have the ids of the same thing."""
        return self.left.kind == self.right.kind

    @property
    def partners(self) -> int:
        """How many partners an id of the left side can have at the most."""
        return self.right.known - (1 if self.is_self else 0)


@dataclass(frozen=True)
class _Plan:
    """How the rows divide: `used` ids of the left side appear, with `count` rows."""

    layout: Layout
    count: int
    used: int
    is_skewed: bool

    @property
    def extras(self) -> int:
        """The rows beyond the first one of each id that appears."""
        return self.count - self.used


def rows(scope: Scope) -> int:
    """Return a few more rows than the ids of the left side, or the usual rows without a home."""
    layout = find_layout(scope, sizing=True)
    if not isinstance(layout, Layout) or layout.left.size is None:
        return scope.rows
    usual = ceil(_USUAL * layout.left.size)
    return usual if layout.right.size is None else min(usual, layout.left.size * layout.partners)


def spine(scope: Scope) -> Spine | NoShape:
    """Return the query for the pairs of ids."""
    layout = find_layout(scope)
    if isinstance(layout, NoShape):
        return layout
    plan = _plan(layout, scope.rows)
    if isinstance(plan, NoShape):
        return plan
    left, right = plan.layout.left, plan.layout.right
    names = (left.name, right.name)
    query = (
        f"WITH lp AS ({_ids(scope, left)}), rp AS ({_ids(scope, right)}), "  # ruff: ignore[suspicious-sql-string-construction]
        f"slots AS (SELECT e, CASE WHEN e <= {plan.used} THEN e ELSE {_extra(plan)} END AS q "
        f"FROM range(1, {plan.count + 1}) AS p(e)), "
        "placed AS (SELECT q, row_number() OVER (PARTITION BY q ORDER BY e) - 1 AS m FROM slots) "
        "SELECT row_number() OVER (ORDER BY q, m) AS __pos, "
        f"lp.ids[q] AS {ident(left.name)}, rp.ids[{_partner(plan.layout)}] AS {ident(right.name)} "
        "FROM placed, lp, rp"
    )
    return Spine(
        label=_LABEL,
        query=query,
        columns=tuple(_column(scope, p) for p in (left, right)),
        grain=frozenset(names),
        keys=(frozenset(names),),
        reads=frozenset(p.home[0] for p in (left, right) if p.home is not None),
        notes=_notes(plan),
    )


def find_layout(scope: Scope, *, sizing: bool = False) -> Layout | NoShape:
    """Return the two sides of the bridge, or why it has none.

    While `sizing`, the shape has not written a table yet.
    So it knows nothing about the ids of the homes.
    """
    ids = [
        c.name for c in scope.table.columns if is_key(scope, c.name) and not is_surrogate(scope, c)
    ]
    if len(ids) < _PAIR:
        return NoShape("it has fewer than two ids that are not its own")
    first, second = (_pool(scope, name, sizing=sizing) for name in ids[:_PAIR])
    if isinstance(first, NoShape):
        return first
    if isinstance(second, NoShape):
        return second
    # The side with more ids is the left one, where most ids have one partner.
    swap = first.size is not None and second.size is not None and second.size > first.size
    return Layout(second, first) if swap else Layout(first, second)


def _pool(scope: Scope, name: str, *, sizing: bool) -> Pool | NoShape:
    """Return where the ids of a column come from."""
    kind, home = _home(scope, name)
    if home is None:
        return Pool(name, kind)
    label = scope.catalog.label(home)
    if not holds(scope.types[name], scope.catalog.type_of(home)):
        return NoShape(f"{name} may not hold the ids of {label}")
    if not sizing and home[0] in scope.earlier and not scope.is_distinct(home):
        return NoShape(f"{label} may hold an id twice, so it is unknown how many ids it has")
    return Pool(name, kind, home, scope.catalog.counts[home[0]])


def _home(scope: Scope, name: str) -> tuple[str, Ref | None]:
    """Return what the ids of a column are of, and the column that has them if there is one."""
    rel = scope.spec(name).relationship
    if rel is not None and rel.parent is not None:
        return scope.catalog.label((rel.parent, rel.field)), (rel.parent, rel.field)
    meaning = scope.matches.names[scope.ref(name)]
    words = meaning.split("_")
    while len(words) > _PAIR and words[0] in _PARTS:
        words = words[1:]
    stem = "_".join(words)
    for candidate in dict.fromkeys((meaning, stem)):
        homes = scope.matches.homes.get(candidate, ())
        if len(homes) > 0 and homes[0][0] != scope.uid:
            return scope.catalog.label(homes[0]), homes[0]
    return stem, None


def _plan(layout: Layout, count: int) -> _Plan | NoShape:
    """Return how `count` rows divide, and make the sides that have no home large enough."""
    left, right = layout.left, layout.right
    start = ceil(count / _PARTNERS)
    if left.size is None:
        left = replace(left, size=max(ceil(start / _SEEN), _MADE_MIN))
    if right.size is None:
        size = left.known if layout.is_self else ceil(start * _RIGHT_MORE)
        right = replace(right, size=max(size, _MADE_MIN))
    layout = Layout(left, right)
    possible = left.known * layout.partners
    if count > possible:
        return NoShape(f"{count} rows are more than the {possible} different pairs of ids")
    used = min(left.known, max(start, ceil(count / layout.partners)))
    # The first id gets the most extra rows with a skew. It still must not have too many partners.
    first = ceil((count - used) / math.pow(used, 1 / _SKEW))
    return _Plan(layout, count, used, is_skewed=1 + first + _SPARE <= layout.partners)


def _ids(scope: Scope, pool: Pool) -> str:
    """Return a query for the list `ids` of the ids of a side, in an order that does not change."""
    sql_type = scope.types[pool.name]
    if pool.home is not None:
        table = scope.catalog.tables[pool.home[0]]
        peers = peer_values(qualified(table.schema, table.identifier), pool.home[1], sql_type)
        return f"SELECT list(k ORDER BY rank) AS ids FROM ({peers})"  # ruff: ignore[suspicious-sql-string-construction]
    size = pool.known
    value = sequence(fit(sql_type, size), size, "i", scope.matches.length(scope.ref(pool.name)))
    return f"SELECT list({value} ORDER BY i) AS ids FROM range(1, {size + 1}) AS p(i)"  # ruff: ignore[suspicious-sql-string-construction]


def _extra(plan: _Plan) -> str:
    """Return SQL for the id of the left side in an extra row `e`: the first ones have most."""
    after = f"CAST(e - {plan.used} - 1 AS DOUBLE)"
    if plan.is_skewed:
        return f"1 + CAST(floor({plan.used} * power({after} / {plan.extras}, {_SKEW})) AS BIGINT)"
    return f"1 + CAST({after} AS BIGINT) % {plan.used}"


def _partner(layout: Layout) -> str:
    """Return SQL for the position of the partner, given the id `q` and its row `m` from 0.

    The partners of an id follow each other in the list, from a start that the id decides. Of the
    ids of the same thing, it leaves out the one in the same place.
    """
    size = layout.right.known
    if layout.is_self:
        step = f"1 + (CAST(hash(q, 11) % {size - 1} AS BIGINT) + m) % {size - 1}"
        return f"1 + CAST((q - 1 + {step}) % {size} AS BIGINT)"
    return f"1 + (CAST(hash(q, 11) % {size} AS BIGINT) + m) % {size}"


def _column(scope: Scope, pool: Pool) -> SpineColumn:
    sql_type = scope.types[pool.name]
    if pool.home is not None:
        return SpineColumn(
            pool.name, sql_type, f"is an id of {scope.catalog.label(pool.home)}", source=pool.home
        )
    return SpineColumn(
        pool.name, fit(sql_type, pool.known), f"is one of the ids of {pool.kind} made for it"
    )


def _notes(plan: _Plan) -> tuple[str, ...]:
    left, right = plan.layout.left, plan.layout.right
    pairs = f"each pair of {left.name} and {right.name} once"
    if plan.layout.is_self:
        pairs += ", never an id with itself"
    size = (
        f"{plan.count} rows for {plan.used} of {left.size} {left.name} values: "
        "most have one partner, some have two or three"
    )
    return pairs, size
