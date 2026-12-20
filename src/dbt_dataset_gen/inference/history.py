from collections.abc import Mapping

from dbt_dataset_gen.decisions import Decision
from dbt_dataset_gen.inference.vocabulary import LIFECYCLES, ROW_ENDS
from dbt_dataset_gen.inference.words import is_id, normalize
from dbt_dataset_gen.manifest import SourceTable
from dbt_dataset_gen.types import Family, SqlType

_CREATED, _UPDATED = 0, 1
# Dates that tell when a load wrote a row. Deletion dates alone do not version a row.
_LOADS = frozenset(w for w, stage in LIFECYCLES[1].items() if stage in {_CREATED, _UPDATED}) | {
    "loaded",
    "load",
}
_FLAGS = frozenset({"is", "flag", "row", "record", "version"})


def infer_history(table: SourceTable, types: Mapping[str, SqlType]) -> Decision | None:
    """Return whether the columns look like a slowly changing dimension, which repeats its ids.

    It has an id and a date when a row takes effect. It also has a load date, an end date or a
    current flag. Nothing looks like one without the date, so then there is no decision.
    """
    words = {c.name: frozenset(normalize(c.name).split("_")) for c in table.columns}
    dates = [n for n in words if types[n].family in {Family.DATE, Family.TIMESTAMP}]
    starts = [n for n in dates if _starts_validity(words[n])]
    if len(starts) == 0:
        return None
    ends = [n for n in dates if n not in starts and not words[n].isdisjoint(ROW_ENDS)]
    loads = [n for n in dates if n not in {*starts, *ends} and not words[n].isdisjoint(_LOADS)]
    flags = [
        n for n, w in words.items() if w == {"current"} or ("current" in w and len(w & _FLAGS) > 0)
    ]
    evidence = (
        *(f"{n} starts validity" for n in starts),
        *(f"{n} ends it" for n in ends),
        *(f"{n} dates the version" for n in loads),
        *(f"{n} flags the current row" for n in flags),
    )
    missing = [
        *(["no id"] if not any(is_id(n) for n in words) else []),
        *(["no end, load date or current flag"] if len(evidence) == len(starts) else []),
    ]
    if len(missing) > 0:
        return Decision(table.key, None, "not a history", (*evidence, *missing), rejected=True)
    return Decision(table.key, None, "history", evidence)


def _starts_validity(words: frozenset[str]) -> bool:
    valid_from = len(words & {"valid", "row"}) > 0 and len(words & {"from", "start"}) > 0
    return words.isdisjoint(ROW_ENDS) and ("effective" in words or valid_from)
