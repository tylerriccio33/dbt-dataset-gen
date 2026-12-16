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
    ],
)
def test_aliases(raw: str, family: Family, sql: str) -> None:
    parsed = parse_type(raw)
    assert parsed is not None
    assert (parsed.family, parsed.sql) == (family, sql)


def test_lengths() -> None:
    assert parse_type("varchar(12)") == SqlType(Family.STRING, "VARCHAR(12)", 12)
    assert parse_type("char(2)") == SqlType(Family.STRING, "VARCHAR(2)", 2, fixed=True)


def test_int_range() -> None:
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
        "",
    ],
)
def test_unknown(raw: str) -> None:
    assert parse_type(raw) is None


@given(st.text())
def test_never_crashes(raw: str) -> None:
    parsed = parse_type(raw)
    assert parsed is None or isinstance(parsed.family, Family)


@given(
    st.sampled_from(["varchar", "char", "decimal", "number", "timestamp"]),
    st.lists(st.integers(0, 99), max_size=3),
)
def test_parametrized_never_crash(base: str, args: list[int]) -> None:
    raw = f"{base}({', '.join(map(str, args))})" if len(args) > 0 else base
    parsed = parse_type(raw)
    assert parsed is None or parsed.sql != ""
