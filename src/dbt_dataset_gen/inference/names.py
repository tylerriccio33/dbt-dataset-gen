"""Reads a table name: the thing that the table is about, and the words around it."""

import re
from dataclasses import dataclass, field

from dbt_dataset_gen.inference.markers import (
    JOINED,
    MARKERS,
    PHRASES,
    VERSION,
    Marker,
    TableRole,
)
from dbt_dataset_gen.inference.words import expand, split

_GLUED_DATE = re.compile(r"([a-z])((?:19|20)\d{4,6})$")
_VERSION = Marker(TableRole.COPY, "version", prefix=False)
# Words that end in s, or in es after a consonant, without being a plural.
_SINGULAR = re.compile(r"(?:ss|us|is)$")
_ES_PLURAL = re.compile(r"(?:(?:ss|x|sh|zz|(?<!ca)ch|(?<![ao])us)es)$")
_SHORT = 3


def singular(word: str) -> str:
    """Return `categories` as `category`, `statuses` as `status` and `status` as it is."""
    if len(word) <= _SHORT or not word.endswith("s") or _SINGULAR.search(word) is not None:
        return word
    if word.endswith("ies"):
        return f"{word[:-3]}y"
    return word[:-2] if _ES_PLURAL.search(word) is not None else word[:-1]


@dataclass(frozen=True)
class Part:
    """A marker word in a table name: as written, and where it stands."""

    word: str
    index: int
    marker: Marker

    @property
    def kind(self) -> str:
        """What the word says. Two versions of a table are different things."""
        return self.word if self.is_version else self.marker.kind

    @property
    def is_version(self) -> bool:
        """Whether the word is a number or a date, as in `acct_v2`."""
        return self.marker is _VERSION


@dataclass(frozen=True)
class TableName:
    """The words of a table name, spelled out and singular.

    The thing it names is at `words[start:stop]`, between the markers in `parts`.
    """

    words: tuple[str, ...]
    start: int
    stop: int
    parts: tuple[Part, ...] = field(default=())

    @property
    def core(self) -> tuple[str, ...]:
        """The words that name the thing, if every marker is right."""
        return self.words[self.start : self.stop]

    @property
    def kinds(self) -> frozenset[str]:
        """What the markers say, without the layers, so that tables can be told apart."""
        return frozenset(
            p.kind for p in self.parts if not p.marker.decor and p.marker.layer is None
        )

    @property
    def layer(self) -> int:
        """The last layer in the name, or -1 without any."""
        return max((p.marker.layer for p in self.parts if p.marker.layer is not None), default=-1)

    def entity(self, rejected: frozenset[Part] = frozenset()) -> tuple[str, ...]:
        """Return the words that name the thing, with the `rejected` markers as part of it."""
        indexes = [p.index for p in rejected]
        return self.words[min([self.start, *indexes]) : max([self.stop, *(i + 1 for i in indexes)])]


def parse_name(name: str) -> TableName:
    """Return a table name with the marker words off both ends, but at least one word left."""
    raw = _join([w for word in split(name) for w in _GLUED_DATE.sub(r"\1_\2", word).split("_")])
    words = tuple(singular(w) for w in expand(raw)) if len(raw) > 0 else (name,)
    start, stop = 0, len(words)
    parts: list[Part] = []
    while stop - start > 1:
        last, first = _marker(raw, words, stop - 1), _marker(raw, words, start)
        if last is not None and last.suffix and _ends_freely(words[start:stop]):
            stop -= 1
            parts.append(Part(raw[stop], stop, last))
        elif first is not None and first.prefix and words[start : start + 2] not in PHRASES:
            parts.append(Part(raw[start], start, first))
            start += 1
        else:
            break
    return TableName(words, start, stop, tuple(parts))


def _ends_freely(words: tuple[str, ...]) -> bool:
    """Return whether the last word is no part of a phrase, or of a name like `ref_code`."""
    rest = [w for w in words[:-1] if w not in MARKERS]
    return words[-2:] not in PHRASES and (words[-1] != "code" or len(rest) > 0)


def _marker(raw: list[str], words: tuple[str, ...], index: int) -> Marker | None:
    if VERSION.fullmatch(raw[index]) is not None:
        return _VERSION
    return MARKERS.get(raw[index], MARKERS.get(words[index]))


def _join(words: list[str]) -> list[str]:
    """Return the words with pairs like `x_ref` made one."""
    found: list[str] = []
    for word in words:
        pair = JOINED.get((found[-1], word)) if len(found) > 0 else None
        if pair is not None:
            found[-1] = pair
        else:
            found.append(word)
    return found
