from collections.abc import Mapping, Sequence
from operator import itemgetter

from dbt_dataset_gen.columns import ColumnPlan
from dbt_dataset_gen.manifest import SourceTable
from dbt_dataset_gen.semantics import is_id, normalize
from dbt_dataset_gen.types import Family, SqlType

_DATES = frozenset({Family.DATE, Family.TIMESTAMP})

# Lifecycle words, by stage. Columns that share the rest of their name keep the stage order.
_VALIDITY = {
    **dict.fromkeys(("start", "begin", "from", "opened"), 0),
    **dict.fromkeys(("effective", "eff"), 1),
    **dict.fromkeys(
        ("end", "until", "to", "expiry", "expiration", "expires", "stop", "finish", "closed"),
        2,
    ),
}
_AUDIT = {
    **dict.fromkeys(("created", "create", "inserted"), 0),
    **dict.fromkeys(("updated", "modified", "changed"), 1),
    **dict.fromkeys(("deleted", "removed"), 2),
}

_ENDS = frozenset(word for word, stage in _VALIDITY.items() if stage == max(_VALIDITY.values()))
# Deletion dates alone do not version a row.
_VERSIONS = _ENDS | (_AUDIT.keys() - {"deleted", "removed"}) | {"loaded", "load", "insert"}
_FLAGS = frozenset({"is", "flag", "flg", "ind", "indicator", "row", "record", "version", "yn"})


def _starts_validity(tokens: set[str]) -> bool:
    effective = len(tokens & {"effective", "eff"}) > 0
    valid_from = len(tokens & {"valid", "row"}) > 0 and len(tokens & {"from", "start"}) > 0
    return tokens.isdisjoint(_ENDS) and (effective or valid_from)


def is_scd(table: SourceTable, types: Mapping[str, SqlType]) -> bool:
    """Return whether the columns look like a slowly changing dimension, which repeats its ids.

    It has an id and a date when a row takes effect. It also has a load date, an end date or a
    current flag.
    """
    tokens = {c.name: set(normalize(c.name).split("_")) for c in table.columns}
    dates = [n for n in tokens if types[n].family in _DATES]
    starts = {n for n in dates if _starts_validity(tokens[n])}
    versioned = any(n not in starts and not tokens[n].isdisjoint(_VERSIONS) for n in dates)
    flagged = any(t == {"current"} or ("current" in t and t & _FLAGS) for t in tokens.values())
    return any(is_id(n) for n in tokens) and len(starts) > 0 and (versioned or flagged)


def order_dates(
    columns: Sequence[ColumnPlan], overridden: set[str]
) -> tuple[tuple[str, tuple[str, ...]], ...]:
    """Pair date columns like start_dt/effective_dt/end_dt so later stages never precede earlier.

    Unique, keyed, related and enumerated values are final, so they can only anchor others.

    Returns:
        Each column to move, with the columns it must follow.
    """
    groups: dict[tuple[int, tuple[str, ...], str], list[tuple[int, ColumnPlan]]] = {}
    for col in columns:
        if col.sql_type.family not in _DATES:
            continue
        tokens = normalize(col.name).split("_")
        for family, stages in enumerate((_VALIDITY, _AUDIT)):
            ranks = [stages[t] for t in tokens if t in stages]
            if len(ranks) > 0:
                stem = tuple(t for t in tokens if t not in stages)
                key = (family, stem, col.sql_type.sql)
                groups.setdefault(key, []).append((ranks[-1], col))
                break
    # A numbered column restarts for these, so moving them after the numbering breaks its key.
    numbered_by = {n for c in columns for n in c.partition}
    orderings: list[tuple[int, str, tuple[str, ...]]] = []
    for members in groups.values():
        for rank, col in members:
            movable = (
                col.unique_sql is None
                and col.fk is None
                and col.accepted is None
                and col.name not in overridden
            )
            preds = tuple(
                c.name
                for r, c in members
                if r < rank
                and (c.unique_sql is None or (c.is_numbered and col.name not in numbered_by))
            )
            if movable and len(preds) > 0:
                orderings.append((rank, col.name, preds))
    return tuple((name, preds) for _, name, preds in sorted(orderings, key=itemgetter(0)))
