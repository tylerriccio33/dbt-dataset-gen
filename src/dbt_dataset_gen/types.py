import math
import re
from dataclasses import dataclass
from enum import StrEnum


class Family(StrEnum):
    INT = "int"
    DECIMAL = "decimal"
    FLOAT = "float"
    BOOL = "bool"
    STRING = "string"
    DATE = "date"
    TIMESTAMP = "timestamp"
    TIME = "time"
    UUID = "uuid"
    JSON = "json"
    BLOB = "blob"
    INTERVAL = "interval"


@dataclass(frozen=True)
class SqlType:
    family: Family
    sql: str
    length: int | None = None
    fixed: bool = False
    precision: int = 18
    scale: int = 0
    bits: int = 64
    unsigned: bool = False

    @property
    def int_range(self) -> tuple[int, int]:
        if self.unsigned:
            return 0, power(2, self.bits) - 1
        half = power(2, self.bits - 1)
        return -half, half - 1


def power(base: int, exp: int) -> int:
    return math.prod([base] * exp)


VARCHAR = SqlType(Family.STRING, "VARCHAR")

_INTS: dict[str, tuple[str, int, bool]] = {
    "TINYINT": ("TINYINT", 8, False),
    "INT1": ("TINYINT", 8, False),
    "SMALLINT": ("SMALLINT", 16, False),
    "INT2": ("SMALLINT", 16, False),
    "SHORT": ("SMALLINT", 16, False),
    "INTEGER": ("INTEGER", 32, False),
    "INT": ("INTEGER", 32, False),
    "INT4": ("INTEGER", 32, False),
    "SIGNED": ("INTEGER", 32, False),
    "BIGINT": ("BIGINT", 64, False),
    "INT8": ("BIGINT", 64, False),
    "LONG": ("BIGINT", 64, False),
    "INT64": ("BIGINT", 64, False),
    "HUGEINT": ("HUGEINT", 128, False),
    "INT128": ("HUGEINT", 128, False),
    "UTINYINT": ("UTINYINT", 8, True),
    "USMALLINT": ("USMALLINT", 16, True),
    "UINTEGER": ("UINTEGER", 32, True),
    "UBIGINT": ("UBIGINT", 64, True),
    "UHUGEINT": ("UHUGEINT", 128, True),
}
_FLOATS = {
    "REAL": "FLOAT",
    "FLOAT4": "FLOAT",
    "FLOAT": "DOUBLE",
    "FLOAT8": "DOUBLE",
    "FLOAT64": "DOUBLE",
    "DOUBLE": "DOUBLE",
    "DOUBLE PRECISION": "DOUBLE",
    "DECFLOAT": "DOUBLE",
}
_STRINGS = {
    "VARCHAR",
    "CHARACTER VARYING",
    "CHAR VARYING",
    "NVARCHAR",
    "NVARCHAR2",
    "NCHAR VARYING",
    "VARCHAR2",
    "TEXT",
    "STRING",
    "BPCHAR",
}
_FIXED_STRINGS = {"CHAR", "CHARACTER", "NCHAR"}
_DECIMALS = {"DECIMAL", "NUMERIC", "DEC"}
_SIMPLE: dict[str, SqlType] = {
    "BOOLEAN": SqlType(Family.BOOL, "BOOLEAN"),
    "BOOL": SqlType(Family.BOOL, "BOOLEAN"),
    "LOGICAL": SqlType(Family.BOOL, "BOOLEAN"),
    "DATE": SqlType(Family.DATE, "DATE"),
    "TIME": SqlType(Family.TIME, "TIME"),
    "TIMETZ": SqlType(Family.TIME, "TIMETZ"),
    "TIMESTAMP": SqlType(Family.TIMESTAMP, "TIMESTAMP"),
    "DATETIME": SqlType(Family.TIMESTAMP, "TIMESTAMP"),
    "TIMESTAMP_NTZ": SqlType(Family.TIMESTAMP, "TIMESTAMP"),
    "TIMESTAMPNTZ": SqlType(Family.TIMESTAMP, "TIMESTAMP"),
    "TIMESTAMP_S": SqlType(Family.TIMESTAMP, "TIMESTAMP_S"),
    "TIMESTAMP_MS": SqlType(Family.TIMESTAMP, "TIMESTAMP_MS"),
    "TIMESTAMP_NS": SqlType(Family.TIMESTAMP, "TIMESTAMP_NS"),
    "TIMESTAMPTZ": SqlType(Family.TIMESTAMP, "TIMESTAMPTZ"),
    "TIMESTAMP_TZ": SqlType(Family.TIMESTAMP, "TIMESTAMPTZ"),
    "TIMESTAMP_LTZ": SqlType(Family.TIMESTAMP, "TIMESTAMPTZ"),
    "TIMESTAMPLTZ": SqlType(Family.TIMESTAMP, "TIMESTAMPTZ"),
    "UUID": SqlType(Family.UUID, "UUID"),
    "GUID": SqlType(Family.UUID, "UUID"),
    "JSON": SqlType(Family.JSON, "JSON"),
    "VARIANT": SqlType(Family.JSON, "JSON"),
    "OBJECT": SqlType(Family.JSON, "JSON"),
    "ARRAY": SqlType(Family.JSON, "JSON"),
    "MAP": SqlType(Family.JSON, "JSON"),
    "BLOB": SqlType(Family.BLOB, "BLOB"),
    "BYTEA": SqlType(Family.BLOB, "BLOB"),
    "BINARY": SqlType(Family.BLOB, "BLOB"),
    "VARBINARY": SqlType(Family.BLOB, "BLOB"),
    "BYTES": SqlType(Family.BLOB, "BLOB"),
    "INTERVAL": SqlType(Family.INTERVAL, "INTERVAL"),
}
# Types that take a fractional-seconds precision, e.g. Snowflake TIMESTAMP_NTZ(6).
_PRECISION_TYPES = {
    "TIME",
    "TIMETZ",
    "DATETIME",
    "TIMESTAMP",
    "TIMESTAMPTZ",
    "TIMESTAMP_NTZ",
    "TIMESTAMPNTZ",
    "TIMESTAMP_TZ",
    "TIMESTAMP_LTZ",
    "TIMESTAMPLTZ",
}
_MAX_FRACTION_DIGITS = 9
_SEMI_STRUCTURED = re.compile(r"(?:ARRAY|OBJECT|MAP)\(.*\)")
_MAX_PRECISION = 38
_PATTERN = re.compile(
    r"(?P<base>[A-Z][A-Z0-9_]*(?: [A-Z][A-Z0-9_]*)*?)"
    r" ?(?:\((?P<args>[^()]*)\))?"
    r"(?P<tz> WITH TIME ZONE| WITH LOCAL TIME ZONE| WITHOUT TIME ZONE)?"
)


def parse_type(raw: str) -> SqlType | None:
    """Parse a warehouse type string; None if it is not understood."""
    text = " ".join(raw.upper().replace("(", " (").split()).replace(" (", "(")
    if _SEMI_STRUCTURED.fullmatch(text) is not None:
        return _SIMPLE["JSON"]
    match = _PATTERN.fullmatch(text)
    if match is None:
        return None
    base: str = match.group("base")
    tz: str | None = match.group("tz")
    raw_args: str | None = match.group("args")
    args = [a.strip() for a in raw_args.split(",")] if raw_args is not None else []
    if not all(a.isdigit() for a in args):
        return VARCHAR if base in _STRINGS and args == ["MAX"] else None
    nums = [int(a) for a in args]
    return _parse_base(base, nums) if tz is None else _with_tz(base, nums, tz)


def _with_tz(base: str, nums: list[int], tz: str) -> SqlType | None:
    if base not in {"TIMESTAMP", "TIME"} or len(nums) > 1:
        return None
    if tz == " WITHOUT TIME ZONE":
        return _SIMPLE[base]
    return _SIMPLE[base + "TZ"]


def _parse_base(base: str, nums: list[int]) -> SqlType | None:  # noqa: PLR0911
    if base in _STRINGS or base in _FIXED_STRINGS:
        if len(nums) == 0:
            return VARCHAR
        if len(nums) > 1:
            return None
        return SqlType(Family.STRING, f"VARCHAR({nums[0]})", nums[0], fixed=base in _FIXED_STRINGS)
    if base in _DECIMALS or base in {"NUMBER", "BIGNUMERIC", "BIGDECIMAL"}:
        return _decimal(base, nums)
    if len(nums) == 1 and (
        base in {"BINARY", "VARBINARY"}
        or (base in _PRECISION_TYPES and nums[0] <= _MAX_FRACTION_DIGITS)
    ):
        return _SIMPLE[base]
    if len(nums) > 0:
        return None
    if base in _INTS:
        sql, bits, unsigned = _INTS[base]
        return SqlType(Family.INT, sql, bits=bits, unsigned=unsigned)
    if base == "BYTEINT":
        return SqlType(Family.DECIMAL, "DECIMAL(38,0)", precision=38, scale=0)
    if base in _FLOATS:
        return SqlType(Family.FLOAT, _FLOATS[base])
    return _SIMPLE.get(base)


def _decimal(base: str, nums: list[int]) -> SqlType | None:
    defaults = {"NUMBER": (38, 0), "BIGNUMERIC": (38, 9), "BIGDECIMAL": (38, 9)}
    if len(nums) > 2:  # noqa: PLR2004
        return None
    precision, scale = defaults.get(base, (18, 3))
    if len(nums) > 0:
        precision, scale = nums[0], nums[1] if len(nums) == 2 else 0  # noqa: PLR2004
    if not 1 <= precision <= _MAX_PRECISION or scale > precision:
        return None
    return SqlType(
        Family.DECIMAL, f"DECIMAL({precision},{scale})", precision=precision, scale=scale
    )
