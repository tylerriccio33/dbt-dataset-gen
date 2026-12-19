import pytest
from hypothesis import given
from hypothesis import strategies as st

from dbt_dataset_gen.types import Family, SqlType, parse_type, power


@pytest.mark.parametrize(
    ("raw", "family", "sql"),
    [
        ("integer", Family.INT, "INTEGER"),
        ("INT64", Family.INT, "BIGINT"),
        ("ubigint", Family.INT, "UBIGINT"),
        ("number", Family.DECIMAL, "DECIMAL(38,0)"),
        ("NUMBER(10, 2)", Family.DECIMAL, "DECIMAL(10,2)"),
        ("numeric", Family.DECIMAL, "DECIMAL(18,3)"),
        ("decimal(5)", Family.DECIMAL, "DECIMAL(5,0)"),
        ("bignumeric", Family.DECIMAL, "DECIMAL(38,9)"),
        ("byteint", Family.DECIMAL, "DECIMAL(38,0)"),
        ("float64", Family.FLOAT, "DOUBLE"),
        ("real", Family.FLOAT, "FLOAT"),
        ("double precision", Family.FLOAT, "DOUBLE"),
        ("bool", Family.BOOL, "BOOLEAN"),
        ("text", Family.STRING, "VARCHAR"),
        ("STRING", Family.STRING, "VARCHAR"),
        ("varchar(max)", Family.STRING, "VARCHAR"),
        ("character varying(30)", Family.STRING, "VARCHAR(30)"),
        ("date", Family.DATE, "DATE"),
        ("timestamp_ntz", Family.TIMESTAMP, "TIMESTAMP"),
        ("timestamp_tz", Family.TIMESTAMP, "TIMESTAMPTZ"),
        ("timestamp(6)", Family.TIMESTAMP, "TIMESTAMP"),
        ("timestamp with time zone", Family.TIMESTAMP, "TIMESTAMPTZ"),
        ("timestamp(3) without time zone", Family.TIMESTAMP, "TIMESTAMP"),
        ("time with time zone", Family.TIME, "TIMETZ"),
        ("uuid", Family.UUID, "UUID"),
        ("variant", Family.JSON, "JSON"),
        ("bytes", Family.BLOB, "BLOB"),
        ("interval", Family.INTERVAL, "INTERVAL"),
        # Snowflake
        ("TIMESTAMP_NTZ(6)", Family.TIMESTAMP, "TIMESTAMP"),
        ("timestamp_ntz(9)", Family.TIMESTAMP, "TIMESTAMP"),
        ("TIMESTAMP_LTZ(9)", Family.TIMESTAMP, "TIMESTAMPTZ"),
        ("TIMESTAMP_TZ(3)", Family.TIMESTAMP, "TIMESTAMPTZ"),
        ("TIMESTAMPNTZ", Family.TIMESTAMP, "TIMESTAMP"),
        ("timestampltz(0)", Family.TIMESTAMP, "TIMESTAMPTZ"),
        ("timestamp with local time zone", Family.TIMESTAMP, "TIMESTAMPTZ"),
        ("DATETIME(6)", Family.TIMESTAMP, "TIMESTAMP"),
        ("TIME(9)", Family.TIME, "TIME"),
        ("NUMBER(38,0)", Family.DECIMAL, "DECIMAL(38,0)"),
        ("DECFLOAT", Family.FLOAT, "DOUBLE"),
        ("VARCHAR(16777216)", Family.STRING, "VARCHAR(16777216)"),
        ("NVARCHAR2(10)", Family.STRING, "VARCHAR(10)"),
        ("nchar varying(5)", Family.STRING, "VARCHAR(5)"),
        ("BINARY(8388608)", Family.BLOB, "BLOB"),
        ("VARBINARY(16)", Family.BLOB, "BLOB"),
        ("ARRAY", Family.JSON, "JSON"),
        ("ARRAY(NUMBER(38,0))", Family.JSON, "JSON"),
        ("OBJECT(city VARCHAR, zip NUMBER(5,0))", Family.JSON, "JSON"),
        ("MAP(VARCHAR, NUMBER)", Family.JSON, "JSON"),
    ],
)
def test_aliases(raw: str, family: Family, sql: str) -> None:
    """Warehouse type names map to DuckDB types."""
    parsed = parse_type(raw)
    assert parsed is not None
    assert (parsed.family, parsed.sql) == (family, sql)


def test_lengths() -> None:
    """String types keep their length and padding."""
    assert parse_type("varchar(12)") == SqlType(Family.STRING, "VARCHAR(12)", 12)
    assert parse_type("char(2)") == SqlType(Family.STRING, "VARCHAR(2)", 2, fixed=True)


def test_int_range() -> None:
    """Integer ranges follow width and sign."""
    tiny = parse_type("tinyint")
    utiny = parse_type("utinyint")
    assert tiny is not None
    assert utiny is not None
    assert tiny.int_range == (-128, 127)
    assert utiny.int_range == (0, 255)
    assert power(36, 2) == 1296


@pytest.mark.parametrize(
    "raw",
    [
        "integer[]",
        "struct(a int)",
        "varchar(1, 2)",
        "decimal(1, 2, 3)",
        "decimal(40)",
        "decimal(2, 5)",
        "int(4)",
        "date with time zone",
        "timestamp(1, 2) with time zone",
        "enum('a')",
        "geometry",
        "timestamp_ntz(10)",
        "timestamp_ntz(6, 2)",
        "binary(1, 2)",
        "",
    ],
)
def test_unknown(raw: str) -> None:
    """Unsupported types return None."""
    assert parse_type(raw) is None


@given(st.text())
def test_never_crashes(raw: str) -> None:
    """Any text either parses or returns None."""
    parsed = parse_type(raw)
    assert parsed is None or isinstance(parsed.family, Family)


@given(
    st.sampled_from(["varchar", "char", "decimal", "number", "timestamp"]),
    st.lists(st.integers(0, 99), max_size=3),
)
def test_parametrized_never_crash(base: str, args: list[int]) -> None:
    """Any type arguments either parse or return None."""
    raw = f"{base}({', '.join(map(str, args))})" if len(args) > 0 else base
    parsed = parse_type(raw)
    assert parsed is None or len(parsed.sql) > 0
