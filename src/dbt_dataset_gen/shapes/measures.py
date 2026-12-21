"""Measures of a periodic table drift from period to period instead of jumping.

A measure follows a random walk for each thing. Its latest value is the value of the thing in
its base table, if the base has a column for it. Older values step away from it by a few percent,
and sometimes by nothing. The walk is reflected at the bounds that the type and the name give, so
a balance never turns negative unless its name says that it may.
"""

from dataclasses import dataclass
from enum import StrEnum

from dbt_dataset_gen.inference.words import is_code, is_flag, is_id, normalize, split
from dbt_dataset_gen.scope import Scope
from dbt_dataset_gen.shapes.sharing import Base
from dbt_dataset_gen.types import Family, SqlType, holds, power

_NUMBERS = frozenset({Family.INT, Family.DECIMAL, Family.FLOAT})
_MONEY = frozenset({
    "balance", "amount", "position", "price", "value", "principal", "interest", "limit",
    "exposure", "total", "cost", "fee", "income", "expense", "profit", "loss", "pnl", "net",
    "change", "delta", "variance", "notional", "equity", "assets", "liabilities", "commitment",
    "outstanding", "revenue", "mv",
})  # fmt: skip
_QUANTITY = frozenset({"quantity", "units", "shares", "lots"})
_RATE = frozenset({"rate", "apr", "apy", "percent", "yield", "ratio", "spread"})
_FX = frozenset({"fx", "exchange", "conversion"})
_SIGNED = frozenset({"net", "pnl", "change", "chg", "delta", "variance"})
# The latest value of a thing is also called by these words, which say nothing else.
_CURRENT = frozenset({"current", "latest"})
# The step of a walk, as a share of the latest value, and in units of the type at the least.
_STEP = 0.02
_MIN_UNITS = 2
# The walk stands still in one of this many steps.
_STILL = 5
_LIMIT = 1e15


class Kind(StrEnum):
    """What a measure measures, which decides the values that it starts from."""

    MONEY = "money"
    QUANTITY = "quantity"
    RATE = "rate"
    FX = "exchange rate"


_START = {
    Kind.MONEY: (100.0, 50_000.0),
    Kind.QUANTITY: (1.0, 5_000.0),
    Kind.RATE: (0.5, 9.0),
    Kind.FX: (0.5, 2.0),
}


@dataclass(frozen=True)
class Measure:
    """A column that drifts. Its latest value is `latest` of the base, if there is one.

    It `has_gaps` if it may be NULL where the latest value of the base is.
    """

    name: str
    kind: Kind
    is_signed: bool
    latest: str | None = None
    has_gaps: bool = False


def kind_of(name: str, sql_type: SqlType) -> Kind | None:
    """Return what a column measures, or None if it is no measure."""
    if sql_type.family not in _NUMBERS or is_id(name) or is_code(name) or is_flag(name):
        return None
    words = set(normalize(name).split("_"))
    if not _RATE.isdisjoint(words):
        return Kind.FX if not _FX.isdisjoint(words) else Kind.RATE
    if not _QUANTITY.isdisjoint(words):
        return Kind.QUANTITY
    return Kind.MONEY if not _MONEY.isdisjoint(words) else None


def is_signed(name: str) -> bool:
    """Return whether the name allows negative values: a net, a profit or loss, a change."""
    return not _SIGNED.isdisjoint({*split(name), *normalize(name).split("_")})


def find_measures(scope: Scope, base: Base | None, taken: set[str]) -> list[Measure]:
    """Return the columns that drift, with the column of the base that holds their latest value."""
    found: list[Measure] = []
    for col in scope.table.columns:
        kind = None if col.name in taken else kind_of(col.name, scope.types[col.name])
        if kind is not None:
            latest = None if base is None else _latest(scope, base, col.name)
            gaps = latest is not None and _has_gaps(scope, base, latest, col.name)
            found.append(Measure(col.name, kind, is_signed(col.name), latest, gaps))
    return found


def _has_gaps(scope: Scope, base: Base | None, latest: str, name: str) -> bool:
    """Return whether a measure may be NULL: where the base is, and nothing forbids it."""
    in_set = any(name in group for group in scope.table.unique_sets)
    barred = scope.needs_value(name) or in_set
    return base is not None and not scope.is_required((base.uid, latest)) and not barred


def _latest(scope: Scope, base: Base, name: str) -> str | None:
    """Return the column of the base that holds the value of the thing now, if it fits."""
    ours = scope.types[name]
    words = frozenset(normalize(name).split("_")) - _CURRENT
    shared = base.shared.get(name)
    options = [shared] if shared is not None else []
    theirs = scope.catalog.tables[base.uid].columns
    options += [
        c.name for c in theirs if frozenset(normalize(c.name).split("_")) - _CURRENT == words
    ]
    types = scope.catalog.types[base.uid]
    fitting = [n for n in options if types[n].family in _NUMBERS and holds(ours, types[n])]
    return fitting[0] if len(fitting) > 0 else None


def _bounds(sql_type: SqlType) -> tuple[float, float, float]:
    """Return the lowest and highest value that the type holds, and its smallest step."""
    if sql_type.family == Family.INT:
        low, high = sql_type.int_range
        return float(low), float(high), 1.0
    if sql_type.family == Family.DECIMAL:
        high = (power(10, sql_type.precision) - 1) / power(10, sql_type.scale)
        return -high, high, 1 / power(10, sql_type.scale)
    return -_LIMIT, _LIMIT, 0.01


def anchored(measure: Measure, sql_type: SqlType, index: int) -> str:
    """Return SQL for the columns of a thing that fix its walk: start, bounds and step.

    They read the thing's number `__k`, and the value `__b{index}` from the base, if it has one.
    """
    low, high, unit = _bounds(sql_type)
    high = min(high, _LIMIT)
    first, last = _START[measure.kind]
    last = min(last, high / 20)
    first = min(first, last / 2)
    start = f"{first!r} + CAST(hash(__k, {index}) % 100000 AS DOUBLE) / 100000 * {last - first!r}"
    signed = measure.is_signed and low < 0
    if signed:
        start = f"CASE WHEN hash(__k, {index}, 7) % 2 = 0 THEN -1 ELSE 1 END * ({start})"
    known = f"CAST(__b{index} AS DOUBLE)"
    value = known if measure.has_gaps else f"coalesce({known}, {start})"
    floor = f"{max(low, -_LIMIT)!r}"
    a, h, lo = f"__a{index}", f"__h{index}", f"__l{index}"
    sign = f"CASE WHEN {str(signed).upper()} OR {a} < 0 THEN greatest(-{h}, {floor}) "
    return ", ".join([
        f"{value} AS {a}",
        f"greatest(least({high!r}, 10 * greatest(abs({a}), {_MIN_UNITS * unit!r})), {a}) AS {h}",
        f"{sign}ELSE {max(low, 0)!r} END AS {lo}",
        f"greatest(abs({a}) * {_STEP}, {_MIN_UNITS * unit!r}) AS __s{index}",
    ])  # fmt: skip


def stepped(index: int) -> str:
    """Return SQL for the sum of the steps of a walk from the latest period to this one."""
    delta = (
        f"CASE WHEN __j = 0 OR hash(__k, __j, {index}) % {_STILL} = 0 THEN 0 ELSE "
        f"(CAST(hash(__k, __j, {index}, 1) % 2001 AS DOUBLE) - 1000) / 1000 * __s{index} END"
    )
    return (
        f"__a{index} + sum({delta}) OVER (PARTITION BY __k ORDER BY __j) - __l{index} AS __t{index}"
    )


def value(measure: Measure, sql_type: SqlType, index: int) -> str:
    """Return SQL for a measure in a row: the walk, folded back inside its bounds."""
    t, w = f"__t{index}", f"(__h{index} - __l{index})"
    folded = f"__l{index} + {w} - abs({t} - 2 * {w} * floor({t} / (2 * {w})) - {w})"
    if sql_type.family == Family.DECIMAL:
        walked = f"CAST(round({folded}, {sql_type.scale}) AS {sql_type.sql})"
    elif sql_type.family == Family.INT:
        walked = f"CAST(round({folded}) AS {sql_type.sql})"
    else:
        walked = f"CAST({folded} AS {sql_type.sql})"
    if measure.latest is None:
        return walked
    latest = f"CAST(__b{index} AS {sql_type.sql})"
    return f"CASE WHEN __j = 0 AND __b{index} IS NOT NULL THEN {latest} ELSE {walked} END"
