from dataclasses import dataclass

from dbt_dataset_gen.fakeit import lookup
from dbt_dataset_gen.types import Family, SqlType, power

F = Family

# fakeit_bool always returns false and fakeit_generator_generate takes no pattern (returns " "),
# so neither is useful as a default; both stay reachable through `meta.dataset_gen.fakeit`.
META_ONLY = frozenset({"fakeit_bool", "fakeit_generator_generate"})


@dataclass(frozen=True)
class Generator:
    """A SQL expression that makes one value, with the longest and largest value it yields."""

    name: str
    sql: str
    max_len: int | None = None
    max_abs: float | None = None
    fakeit: tuple[str, ...] = ()

    def fits(self, sql_type: SqlType) -> bool:
        """Return whether every generated value fits `sql_type`."""
        match sql_type.family:
            case F.STRING:
                return (
                    self.max_len is None
                    or sql_type.length is None
                    or self.max_len <= sql_type.length
                )
            case F.INT:
                return self.max_abs is not None and self.max_abs <= sql_type.int_range[1]
            case F.DECIMAL:
                digits = sql_type.precision - sql_type.scale
                return self.max_abs is not None and self.max_abs < power(10, digits)
            case _:
                return True


def fake(name: str, max_abs: float | None = None) -> Generator:
    """Return a generator that calls one fakeit function."""
    fn = lookup(name)
    return Generator(fn.name, fn.call(), fn.max_len, max_abs, (fn.name,))


def pick(*names: str) -> Generator:
    """Return a generator that calls a random one of several fakeit functions."""
    fns = [lookup(n) for n in names]
    calls = ", ".join(fn.call() for fn in fns)
    return Generator(
        f"pick({', '.join(fn.name for fn in fns)})",
        f"[{calls}][1 + CAST(floor(random() * {len(fns)}) AS BIGINT)]",
        max(0 if fn.max_len is None else fn.max_len for fn in fns),
        fakeit=tuple(fn.name for fn in fns),
    )


def native(
    name: str, sql: str, max_len: int | None = None, max_abs: float | None = None
) -> Generator:
    """Return a generator that uses plain SQL instead of fakeit."""
    return Generator(name, sql, max_len, max_abs)


def digits(count: int) -> Generator:
    """Return a generator of numbers with exactly `count` digits, like an account number."""
    low = power(10, count - 1)
    sql = f"CAST({low} + floor(random() * {9 * low}) AS BIGINT)"
    return native(f"random_digits({count})", sql, count, power(10, count) - 1)


_SECS = r"CAST(regexp_extract(fakeit_datetime_date(), 'secs: (\d+)', 1) AS BIGINT)"
FAKE_DATE = Generator(
    "fakeit_datetime_date",
    f"CAST(make_timestamp({_SECS} * 1000000) AS DATE)",
    10,
    fakeit=("fakeit_datetime_date",),
)
URL = Generator(
    "url(fakeit_internet_domain_name)",
    "'https://' || fakeit_internet_domain_name()",
    41,
    fakeit=("fakeit_internet_domain_name",),
)
PRICE = Generator(
    "fakeit_currency_price",
    "CAST(fakeit_currency_price() AS DECIMAL(10,2))",
    7,
    1000,
    ("fakeit_currency_price",),
)
BALANCE = native("random_balance", "round(pow(10, 2 + random() * 4), 2)", 10, 1_000_000)
# As a percentage, or as a fraction for types with no room for one.
PERCENT = native("random_percent", "round(random() * 100, 2)", max_abs=100)
FRACTION = native("random_fraction", "round(random(), 4)", max_abs=1)
RATE = native("random_rate", "round(0.5 + random() * 14.5, 4)", max_abs=15)
SMALL_RATE = native("random_fraction_rate", "round(0.005 + random() * 0.145, 5)", max_abs=0.15)
FX_RATE = native("random_fx_rate", "round(0.5 + random() * 1.5, 4)", max_abs=2)
COUNT = native("random_count", "1 + floor(random() * 20)", max_abs=20)
RECENT_TIMESTAMP = native(
    "random_timestamp",
    "CAST(date_trunc('second', now()) AS TIMESTAMP)"
    " - to_seconds(CAST(floor(random() * 315360000) AS BIGINT))",
    19,
)
