"""Words in table names that say what one row is, as data."""

import re
from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum


class TableRole(StrEnum):
    """What one row of a table is."""

    ENTITY = "entity"
    EVENT = "event"
    LOOKUP = "lookup"
    COPY = "copy"
    HISTORY = "history"
    PERIODIC = "periodic"
    BRIDGE = "bridge"
    DETAIL = "detail"
    AGGREGATE = "aggregate"


R = TableRole
_NOUNS = {
    R.PERIODIC: "periodic",
    R.AGGREGATE: "an aggregate",
    R.ENTITY: "an entity",
    R.EVENT: "an event",
}


def noun(role: TableRole) -> str:
    """Return the role as it reads in a sentence: `a history`."""
    return _NOUNS.get(role, f"a {role}")


# Tables that say something about a thing whose own rows live in another table.
DERIVED = frozenset({R.COPY, R.HISTORY, R.PERIODIC, R.BRIDGE, R.DETAIL, R.AGGREGATE})
# Tables with several rows for the same thing.
REPEATING = frozenset({R.HISTORY, R.PERIODIC, R.BRIDGE, R.DETAIL})


@dataclass(frozen=True)
class Marker:
    """What a word at the edge of a table name says.

    Words of one `kind`, like `dly` and `daily`, mean the same. A word that is not `clear` needs
    evidence from the columns or from other tables. A `layer` counts up from the raw one.
    `decor`, like `tbl`, never sets a table apart from another.
    """

    role: TableRole
    kind: str
    clear: bool = False
    prefix: bool = True
    suffix: bool = True
    layer: int | None = None
    decor: bool = False


def _words(marker: Marker, words: str) -> Iterable[tuple[str, Marker]]:
    return ((word, marker) for word in words.split())


MARKERS: dict[str, Marker] = dict([
    # the thing itself
    *_words(Marker(R.ENTITY, "table", suffix=False, decor=True), "t d"),
    *_words(Marker(R.ENTITY, "table", decor=True), "tbl tb dim mstr mst master"),
    *_words(Marker(R.EVENT, "fact", suffix=False, decor=True), "f"),
    *_words(Marker(R.EVENT, "fact", decor=True), "fact fct"),
    # copies
    *_words(Marker(R.COPY, "view", clear=True), "vw vws mv"),
    *_words(Marker(R.COPY, "view"), "v view"),
    *_words(Marker(R.COPY, "backup", clear=True), "bkp bak bkup bckp backup"),
    *_words(Marker(R.COPY, "temporary", clear=True), "tmp"),
    *_words(Marker(R.COPY, "temporary"), "temp"),
    *_words(Marker(R.COPY, "copy", clear=True), "cpy"),
    *_words(Marker(R.COPY, "copy"), "copy clone replica"),
    *_words(Marker(R.COPY, "archive", clear=True), "arch arc archive archived"),
    *_words(Marker(R.COPY, "old"), "old new"),
    *_words(Marker(R.COPY, "layer", layer=0), "raw src source landing lnd bronze"),
    *_words(Marker(R.COPY, "layer", layer=1), "stg staging stage ods silver"),
    *_words(Marker(R.COPY, "layer", layer=2), "edw dw gold"),
    # versions of a thing
    *_words(Marker(R.HISTORY, "history", clear=True), "hist hst history scd scd2"),
    *_words(Marker(R.HISTORY, "log", prefix=False), "log aud audit"),
    *_words(Marker(R.HISTORY, "change", prefix=False), "chg chng change ver version"),
    # a thing per period
    *_words(Marker(R.PERIODIC, "day", clear=True), "dly daily eod"),
    *_words(Marker(R.PERIODIC, "week", clear=True), "wkly weekly eow"),
    *_words(Marker(R.PERIODIC, "month", clear=True), "mthly mnthly mntly monthly eom"),
    *_words(Marker(R.PERIODIC, "quarter", clear=True), "qtrly qrtly quarterly eoq"),
    *_words(Marker(R.PERIODIC, "year", clear=True), "yrly yearly annual eoy"),
    *_words(Marker(R.PERIODIC, "snapshot", clear=True), "snap snp snapshot"),
    # codes
    *_words(Marker(R.LOOKUP, "lookup", clear=True), "lkp lkup lookup lov"),
    *_words(Marker(R.LOOKUP, "lookup"), "ref reference"),
    *_words(Marker(R.LOOKUP, "code", prefix=False), "code"),
    # pairs of things
    *_words(Marker(R.BRIDGE, "bridge", clear=True), "xref brdg bridge"),
    *_words(Marker(R.BRIDGE, "bridge"), "map mapping rel assoc association lnk link"),
    *_words(Marker(R.BRIDGE, "bridge", prefix=False), "relationship"),
    # parts and totals
    *_words(Marker(R.DETAIL, "detail", prefix=False), "dtl detail line ln item itm"),
    *_words(Marker(R.AGGREGATE, "summary", clear=True),
        "agg aggr aggregate smry sumry summary rollup"),
    *_words(Marker(R.AGGREGATE, "summary", prefix=False), "sum total"),
    *_words(Marker(R.AGGREGATE, "to date", prefix=False), "mtd ytd qtd"),
])  # fmt: skip

# `acct_v2`, `acct_20240101` and `acct_2024_01_01`, but not `form_1099`.
VERSION = re.compile(r"v\d+|\d{1,2}|(?:19|20)\d{2}(?:\d{2}){0,2}")
# Marker words that people write as two.
JOINED = {
    ("x", "ref"): "xref",
    ("cross", "ref"): "xref",
    ("cross", "reference"): "xref",
    ("look", "up"): "lookup",
    ("back", "up"): "backup",
    ("roll", "up"): "rollup",
    ("snap", "shot"): "snapshot",
}
# Pairs that mean one thing, so neither word says what a row is.
PHRASES = frozenset({
    ("credit", "line"),
    ("product", "line"),
    ("business", "line"),
    ("raw", "material"),
    ("source", "system"),
    ("master", "agreement"),
    ("annual", "report"),
})  # fmt: skip
# A thing with such a name happens once, so `txn_dly` is a daily file, not a thing per day.
EVENT_WORDS = frozenset({
    "transaction", "event", "payment", "transfer", "posting", "trade", "order", "withdrawal",
    "deposit", "disbursement",
})  # fmt: skip
# The last word of things that are short lists, given a code and a description.
LIST_WORDS = frozenset({
    "type", "status", "category", "reason", "class", "group", "level", "rating", "method", "mode",
    "frequency",
})  # fmt: skip
