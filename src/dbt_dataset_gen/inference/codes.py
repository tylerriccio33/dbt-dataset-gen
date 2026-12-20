"""Codes and the words that describe them, from names alone."""

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import starmap

from dbt_dataset_gen.inference.code_values import KNOWN_CODES
from dbt_dataset_gen.inference.words import normalize

CODE_COUNT = 8
# The last word of a column that identifies a code, and of one that describes it.
KEY_WORDS = ("code", "id", "key")
LABEL_WORDS = frozenset({"description", "name", "text", "label", "meaning"})
_LENGTHS = frozenset({"long", "short", "full"})
_ENOUGH = 2
_PREFIX = 3


@dataclass(frozen=True)
class Code:
    """A code and what it stands for."""

    code: str
    description: str


def key_stem(name: str) -> str | None:
    """Return what the column identifies: `account_type` for `acct_typ_cd`, or None if nothing."""
    *stem, last = normalize(name).split("_")
    return "_".join(stem) if last in KEY_WORDS else None


def label_stem(name: str) -> str | None:
    """Return what the column describes: `account_type` for `acct_typ_long_desc`, if anything."""
    *stem, last = normalize(name).split("_")
    if last not in LABEL_WORDS:
        return None
    return "_".join(stem[:-1] if len(stem) > 0 and stem[-1] in _LENGTHS else stem)


def title(stem: str) -> str:
    """Return `account_type` as `Account Type`, and `Code` for nothing."""
    if len(stem) == 0:
        return "Code"
    return " ".join(word.capitalize() for word in stem.split("_"))


def known_codes(stem: str) -> tuple[Code, ...]:
    """Return the real codes of the longest name that `stem` ends in, if there are any."""
    words = stem.split("_")
    for start in range(len(words)):
        found = KNOWN_CODES.get("_".join(words[start:]))
        if found is not None:
            return tuple(starmap(Code, found))
    return ()


def generic_code(stem: str, length: int, digits: int) -> str | None:
    """Return the start of codes like TYP1 for `account_type`, or None if no letter fits."""
    room = min(_PREFIX, length - digits)
    word = "cd" if len(stem) == 0 else stem.rsplit("_", maxsplit=1)[-1]
    return word[:room].upper() if room > 0 else None


def list_codes(stem: str, length: int) -> tuple[Code, ...]:
    """Return the codes for `stem` of at most `length` characters, real ones if enough fit."""
    fitting = tuple(c for c in known_codes(stem) if len(c.code) <= length)
    if len(fitting) >= _ENOUGH:
        return fitting
    prefix = generic_code(stem, length, 1)
    if prefix is None:
        return tuple(Code(c, f"{title(stem)} {c}") for c in "ABCDEFGH"[:CODE_COUNT])
    return tuple(Code(f"{prefix}{i}", f"{title(stem)} {i}") for i in range(1, CODE_COUNT + 1))


def number_codes(stem: str) -> tuple[Code, ...]:
    """Return the codes 1, 2, 3 and so on, with the descriptions of the real ones."""
    names = [c.description for c in known_codes(stem)]
    if len(names) == 0:
        names = [f"{title(stem)} {i}" for i in range(1, CODE_COUNT + 1)]
    return tuple(Code(str(i), name) for i, name in enumerate(names, 1))


def describe(stem: str, codes: Sequence[str]) -> tuple[Code, ...]:
    """Return the given codes with the best descriptions for them, each its own."""
    known = {c.code: c.description for c in number_codes(stem)}
    known |= {c.code.lower(): c.description for c in known_codes(stem)}
    found: list[Code] = []
    for code in codes:
        words = code.replace("_", " ").replace("-", " ").strip()
        is_word = words.replace(" ", "").isalpha() and len(words) > _PREFIX
        spoken = words.title() if words.islower() or words.isupper() else words
        plain = spoken if is_word else f"{title(stem)} {code}".strip()
        text = known.get(code.lower(), plain)
        taken = {c.description for c in found}
        found.append(Code(code, f"{text} ({code})" if text in taken else text))
    return tuple(found)
