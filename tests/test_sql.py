import math

import duckdb
import pytest
from hypothesis import given
from hypothesis import strategies as st

from dbt_dataset_gen.sql import base36, ident, literal, qualified, scalar

_TEXT = st.text(st.characters(blacklist_categories=("Cs",), blacklist_characters="\x00"))


def test_ident() -> None:
    assert ident('we"ird') == '"we""ird"'
    assert qualified("raw", "t") == '"raw"."t"'


@pytest.mark.parametrize(
    ("value", "sql"),
    [(None, "NULL"), (True, "TRUE"), (False, "FALSE"), (3, "3"), (1.5, "1.5"), ("it's", "'it''s'")],
)
def test_literal(value: object, sql: str) -> None:
    assert literal(value) == sql


def test_non_finite_floats() -> None:
    with duckdb.connect() as conn:
        value: object = conn.execute(f"SELECT {literal(math.inf)}").fetchall()[0][0]
        assert value == math.inf


@given(_TEXT)
def test_literal_round_trip(text: str) -> None:
    with duckdb.connect() as conn:
        value: object = conn.execute(f"SELECT {literal(text)}").fetchall()[0][0]
        assert value == text


@given(_TEXT.filter(lambda s: s != ""))
def test_ident_round_trip(name: str) -> None:
    with duckdb.connect() as conn:
        description = conn.execute(f"SELECT 1 AS {ident(name)}").description
        assert description is not None
        assert description[0][0] == name


@given(st.integers(0, 36**3 - 1))
def test_base36(position: int) -> None:
    with duckdb.connect() as conn:
        value: object = conn.execute(f"SELECT {base36(str(position), 3)}").fetchall()[0][0]
        assert int(str(value), 36) == position
        assert scalar(conn, f"SELECT length({base36(str(position), 3)})") == 3
