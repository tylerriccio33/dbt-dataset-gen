"""Which columns of a detail table number its lines."""

from dbt_dataset_gen.inference.words import is_flag, normalize, split
from dbt_dataset_gen.types import Family, SqlType

_LINE_WORDS = frozenset({"line", "ln", "item", "itm", "seq", "sequence"})
_NUMBER_WORDS = frozenset({"number", "no", "nbr", "num", "nr", "id", "index", "idx"})
_COUNTING = frozenset({Family.INT, Family.DECIMAL})


def counts_lines(name: str, sql_type: SqlType) -> bool:
    """Return whether a column may number lines: `line_nbr`, `ln_no`, `seq_nbr` or `item_id`.

    An id of a line counts only if another column says which parent the line is of.
    """
    if sql_type.family not in _COUNTING or is_flag(name):
        return False
    raw = split(name)
    words = {*raw, *normalize(name).split("_")}
    return not _LINE_WORDS.isdisjoint(words) and (
        len(raw) == 1 or not _NUMBER_WORDS.isdisjoint(words)
    )
