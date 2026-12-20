import re
from collections.abc import Sequence

from dbt_dataset_gen.inference.vocabulary import (
    ABBREVIATIONS,
    AMBIGUOUS,
    FUTURE_STAGES,
    RARE_STAGES,
)

_NUMBERED = re.compile(r"([a-z]+)(\d*)")
# An `is_` or `has_` name that ends in one of these holds something else than yes or no.
_NOT_FLAGS = frozenset({"id", "code", "count", "amount", "date", "name", "number", "description"})


def split(name: str) -> list[str]:
    """Return the words of a name in snake, kebab or camel case, in lower case."""
    snake = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name)
    return [t for t in re.split(r"[^a-z0-9]+", snake.lower()) if len(t) > 0]


def expand(words: Sequence[str]) -> list[str]:
    """Return `words` with the abbreviations spelled out, depending on their neighbours."""
    spelled = [_spell_out(w) for w in words]
    for i, word in enumerate(spelled):
        previous = spelled[i - 1] if i > 0 else None
        following = spelled[i + 1] if i + 1 < len(spelled) else None
        meanings = AMBIGUOUS.get(word, ())
        spelled[i] = next((m.word for m in meanings if m.applies(previous, following)), word)
    return spelled


def _spell_out(word: str) -> str:
    """Return the word for an unambiguous abbreviation, also for `accts` and `addr2`."""
    match = _NUMBERED.fullmatch(word)
    if word in ABBREVIATIONS or match is None:
        return ABBREVIATIONS.get(word, word)
    stem, digits = str(match.group(1)), str(match.group(2))
    plural = "s" if len(digits) == 0 and stem.endswith("s") else ""
    full = ABBREVIATIONS.get(stem.removesuffix(plural))
    return word if full is None else f"{full}{plural}{digits}"


def normalize(name: str) -> str:
    """Return `name` in snake case with abbreviations spelled out: `ACCT_NBR` is account_number."""
    return "_".join(expand(split(name)))


def is_id(name: str) -> bool:
    """Return whether the last word of the name is `id`."""
    return split(name)[-1:] == ["id"]


def is_code(name: str) -> bool:
    """Return whether the last word of the name is `cd`."""
    return split(name)[-1:] == ["cd"]


def is_flag(name: str) -> bool:
    """Return whether the name says yes or no, like `curr_ind`, `email_flg` or `is_open`."""
    first, *rest = normalize(name).split("_")
    if len(rest) == 0:
        return False
    return rest[-1] == "flag" or (first in {"is", "has"} and rest[-1] not in _NOT_FLAGS)


def is_past_event(name: str) -> bool:
    """Return whether a date of this name cannot lie ahead, unlike `mat_dt` or `end_dt`."""
    return FUTURE_STAGES.isdisjoint(normalize(name).split("_"))


def is_rare_event(name: str) -> bool:
    """Return whether a date of this name is unknown for most rows, like `close_dt`."""
    return not RARE_STAGES.isdisjoint(normalize(name).split("_"))
