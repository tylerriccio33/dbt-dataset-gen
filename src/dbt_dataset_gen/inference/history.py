from collections.abc import Collection, Mapping
from dataclasses import dataclass

from dbt_dataset_gen.decisions import Decision
from dbt_dataset_gen.inference.vocabulary import LIFECYCLES, ROW_ENDS
from dbt_dataset_gen.inference.words import is_flag, is_id, normalize
from dbt_dataset_gen.manifest import SourceTable
from dbt_dataset_gen.types import Family, SqlType

_CREATED, _UPDATED = 0, 1
# Dates that tell when a load wrote a row. Deletion dates alone do not version a row.
LOADS = frozenset(w for w, stage in LIFECYCLES[1].items() if stage in {_CREATED, _UPDATED}) | {
    "loaded",
    "load",
}
_FLAGS = frozenset({"is", "flag", "row", "record", "version"})
_DATES = frozenset({Family.DATE, Family.TIMESTAMP})
_LATEST = frozenset({"current", "latest"})
_COUNTERS = frozenset({"version", "ver", "revision", "rev", "sequence", "seq"})
_SURE, _LOOSE = 1, 2


@dataclass(frozen=True)
class Versions:
    """The columns that tell the versions of a thing apart, found by their names.

    `starts` begin the validity of a row, the likeliest first, and `ends` finish it. `loads` tell
    when a load wrote the row. `flags` tell which row is current, and `counters` number the
    versions. Only the first `sure` starts are certain: the rest is a guess from words like
    `start`.
    """

    starts: tuple[str, ...] = ()
    sure: int = 0
    ends: tuple[str, ...] = ()
    loads: tuple[str, ...] = ()
    flags: tuple[str, ...] = ()
    counters: tuple[str, ...] = ()


def find_versions(
    table: SourceTable, types: Mapping[str, SqlType], skip: Collection[str] = ()
) -> Versions:
    """Return the columns of a table that version its rows, without those in `skip`."""
    words = {c.name: frozenset(normalize(c.name).split("_")) for c in table.columns}
    words = {n: w for n, w in words.items() if n not in skip}
    dates = [n for n in words if types[n].family in _DATES]
    ranks = {n: r for n in dates if (r := _rank(words[n])) is not None}
    starts = sorted(ranks, key=ranks.__getitem__)
    ends = [n for n in dates if n not in starts and not words[n].isdisjoint(ROW_ENDS)]
    loads = [n for n in dates if n not in {*starts, *ends} and not words[n].isdisjoint(LOADS)]
    loads.sort(key=lambda n: _stage(words[n]))
    return Versions(
        tuple(starts),
        sum(1 for r in ranks.values() if r <= _SURE),
        tuple(ends),
        tuple(loads),
        tuple(n for n, w in words.items() if not _LATEST.isdisjoint(w) and _marks_row(w)),
        tuple(n for n, w in words.items() if _counts(n, w, types[n])),
    )


def infer_history(table: SourceTable, types: Mapping[str, SqlType]) -> Decision | None:
    """Return whether the columns look like a slowly changing dimension, which repeats its ids.

    It has an id and a date when a row takes effect. It also has a load date, an end date or a
    current flag. Nothing looks like one without the date, so then there is no decision.
    """
    found = find_versions(table, types)
    starts = found.starts[: found.sure]
    if len(starts) == 0:
        return None
    evidence = (
        *(f"{n} starts validity" for n in starts),
        *(f"{n} ends it" for n in found.ends),
        *(f"{n} dates the version" for n in found.loads),
        *(f"{n} flags the current row" for n in found.flags),
    )
    missing = [
        *(["no id"] if not any(is_id(c.name) for c in table.columns) else []),
        *(["no end, load date or current flag"] if len(evidence) == len(starts) else []),
    ]
    if len(missing) > 0:
        return Decision(table.key, None, "not a history", (*evidence, *missing), rejected=True)
    return Decision(table.key, None, "history", evidence)


def _stage(words: frozenset[str]) -> int:
    """Return how early in a lifecycle the load words are: created before updated."""
    return min(LIFECYCLES[1].get(w, _UPDATED) for w in words & LOADS)


def _rank(words: frozenset[str]) -> int | None:
    """Return how surely the words start validity: 0 and 1 are sure, 2 is a guess, else None."""
    if not words.isdisjoint(ROW_ENDS):
        return None
    if "effective" in words:
        return 0
    if not words.isdisjoint({"valid", "row"}) and not words.isdisjoint({"from", "start"}):
        return _SURE
    return _LOOSE if not words.isdisjoint({"start", "begin", "from"}) else None


def _marks_row(words: frozenset[str]) -> bool:
    """Return whether the words flag the current row, like `current_flag` or `is_current`."""
    return len(words) == 1 or len(words & _FLAGS) > 0


def _counts(name: str, words: frozenset[str], sql_type: SqlType) -> bool:
    """Return whether a column numbers versions, like `version_nbr` or `seq`."""
    numbers = sql_type.family == Family.INT and not words.isdisjoint(_COUNTERS)
    return numbers and not is_id(name) and not is_flag(name)
