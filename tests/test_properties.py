import tempfile
import warnings
from dataclasses import dataclass
from pathlib import Path

import duckdb
from hypothesis import given
from hypothesis import strategies as st

from dbt_dataset_gen import generate
from dbt_dataset_gen.errors import ImpossibleConstraintError
from dbt_dataset_gen.sql import literal
from tests.helpers import Spec, Test, column, write_manifest

# declared type -> (information_schema data_type, unique capacity, accepted-value strategy)
TYPES: dict[str, tuple[str, int | None]] = {
    "integer": ("INTEGER", None),
    "tinyint": ("TINYINT", 256),
    "utinyint": ("UTINYINT", 256),
    "bigint": ("BIGINT", None),
    "decimal(3,1)": ("DECIMAL(3,1)", 999),
    "decimal(12,4)": ("DECIMAL(12,4)", None),
    "double": ("DOUBLE", None),
    "real": ("FLOAT", None),
    "boolean": ("BOOLEAN", 2),
    "date": ("DATE", None),
    "timestamp": ("TIMESTAMP", None),
    "timestamptz": ("TIMESTAMP WITH TIME ZONE", None),
    "time": ("TIME", None),
    "uuid": ("UUID", None),
    "varchar": ("VARCHAR", None),
    "varchar(1)": ("VARCHAR", 36),
    "varchar(3)": ("VARCHAR", 36**3),
    "char(2)": ("VARCHAR", 36**2),
    "text": ("VARCHAR", None),
    "json": ("JSON", None),
    "blob": ("BLOB", None),
    "interval": ("INTERVAL", None),
}
LENGTHS = {"varchar(1)": 1, "varchar(3)": 3, "char(2)": 2}
IDS = ("id", "account_id")
CODES = ("product_cd", "country_cd")
NAMES = st.sampled_from(
    ["value", "email", "state", "code", "amount", "created_at", "notes", *IDS, *CODES]
)
PARENT_NAMES = st.sampled_from(["key", "key_id", "key_cd"])
WORDS = st.text("abcxyz' ", min_size=1, max_size=6)


@dataclass(frozen=True)
class Case:
    """One child table, with an optional parent, and its constraints."""

    name: str
    data_type: str
    not_null: bool
    unique: bool
    accepted: tuple[object, ...] | None
    fk: bool
    parent_unique: bool
    parent_not_null: bool
    rows: int
    parent_rows: int
    parent_name: str


@st.composite
def cases(draw: st.DrawFn) -> Case:
    """Return a mix of type, tests and row counts, feasible or not."""
    data_type = draw(st.sampled_from(sorted(TYPES)))
    accepted: tuple[object, ...] | None = None
    if data_type in {"varchar", "varchar(3)", "char(2)", "text"} and draw(st.booleans()):
        accepted = tuple(draw(st.lists(WORDS, min_size=1, max_size=4, unique=True)))
    elif data_type in {"integer", "bigint"} and draw(st.booleans()):
        accepted = tuple(draw(st.lists(st.integers(-5, 50), min_size=1, max_size=4, unique=True)))
    fk = data_type not in {"json", "blob", "interval"} and draw(st.booleans())
    return Case(
        draw(NAMES),
        data_type,
        draw(st.booleans()),
        draw(st.booleans()),
        accepted,
        fk,
        draw(st.booleans()),
        draw(st.booleans()),
        draw(st.integers(0, 60)),
        draw(st.integers(0, 60)),
        draw(PARENT_NAMES),
    )


def _tests(not_null: bool, unique: bool) -> tuple[Test, ...]:
    return (*(("not_null",) if not_null else ()), *(("unique",) if unique else ()))


def _run(conn: duckdb.DuckDBPyConnection, case: Case) -> None:
    tables: dict[str, list[Spec]] = {}
    child_tests: list[Test] = list(_tests(case.not_null, case.unique))
    if case.accepted is not None:
        child_tests.append(("accepted_values", {"values": list(case.accepted)}))
    if case.fk:
        tables["parent"] = [
            column(
                case.parent_name,
                case.data_type,
                tests=_tests(case.parent_not_null, case.parent_unique),
            )
        ]
        child_tests.append(
            ("relationships", {"to": "source('s', 'parent')", "field": case.parent_name})
        )
    tables["child"] = [column(case.name, case.data_type, tests=tuple(child_tests))]
    with tempfile.TemporaryDirectory() as tmp, warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _ = generate(
            target=conn,
            manifest_path=write_manifest(Path(tmp), tables),
            rows=case.rows,
            rows_per_table={"s.parent": case.parent_rows} if case.fk else None,
            null_rate=0.3,
        )


def _select(
    conn: duckdb.DuckDBPyConnection, expr: str, table: str = "child", where: str = "TRUE"
) -> int:
    sql = f"SELECT {expr} FROM raw.{table} WHERE {where}"  # ruff: ignore[suspicious-sql-string-construction]
    value: object = conn.execute(sql).fetchall()[0][0]
    return int(str(value))


def _infeasible_alone(case: Case) -> tuple[bool, tuple[object, ...] | None]:
    length = LENGTHS.get(case.data_type)
    accepted = case.accepted
    if accepted is not None and length is not None:
        accepted = tuple(v for v in accepted if len(str(v)) <= length)
    if accepted is not None and len(accepted) == 0:
        return True, accepted
    capacity = len(accepted) if accepted is not None else TYPES[case.data_type][1]
    parent_capacity = TYPES[case.data_type][1]
    too_many = case.unique and capacity is not None and capacity < case.rows
    parent_too_many = (
        case.fk
        and case.parent_unique
        and parent_capacity is not None
        and parent_capacity < case.parent_rows
    )
    return too_many or parent_too_many, accepted


def _expected_infeasible(conn: duckdb.DuckDBPyConnection, case: Case) -> bool:
    infeasible, accepted = _infeasible_alone(case)
    if infeasible or not case.fk or case.rows == 0:
        return infeasible
    if case.parent_rows == 0:
        return True
    key = case.parent_name
    filters = [f"{key} IS NOT NULL"]
    length = LENGTHS.get(case.data_type)
    if length is not None:
        filters.append(f"length({key}) <= {length}")
    if accepted is not None:
        filters.append(f"{key} IN ({', '.join(literal(v) for v in accepted)})")
    usable = _select(conn, f"count(DISTINCT {key})", "parent", " AND ".join(filters))
    return usable < (case.rows if case.unique else 1)


def _assert_name_rules(conn: duckdb.DuckDBPyConnection, case: Case) -> None:
    """Assert that ids are unique and codes are few, unless other metadata decides."""
    col = f'"{case.name}"'
    distinct = _select(conn, f"count(DISTINCT {col})")
    if case.name in IDS:
        assert _select(conn, "count(*)", where=f"{col} IS NULL") == 0
        capacity = TYPES[case.data_type][1]
        if not case.fk and case.accepted is None and (capacity is None or capacity >= case.rows):
            assert distinct == case.rows
    numeric = case.data_type.startswith(("integer", "tiny", "big", "dec", "var", "char", "text"))
    if case.name in CODES and numeric and not (case.unique or case.fk):
        assert distinct <= 8


@given(cases())
def test_generated_data_respects_metadata(fakeit_installed: None, case: Case) -> None:
    """Feasible cases meet every constraint, and only infeasible ones fail."""
    del fakeit_installed
    with duckdb.connect() as conn:
        try:
            _run(conn, case)
        except ImpossibleConstraintError:
            assert _expected_infeasible(conn, case)
            return
        assert not _expected_infeasible(conn, case)
        col = f'"{case.name}"'
        assert _select(conn, "count(*)") == case.rows
        data_type: object = conn.execute(
            "SELECT data_type FROM information_schema.columns WHERE table_name = 'child'"
        ).fetchall()[0][0]
        assert data_type == TYPES[case.data_type][0]
        if case.not_null:
            assert _select(conn, "count(*)", where=f"{col} IS NULL") == 0
        _assert_name_rules(conn, case)
        if case.unique:
            assert _select(conn, f"count({col}) - count(DISTINCT {col})") == 0
        length = LENGTHS.get(case.data_type)
        if length is not None:
            assert _select(conn, f"coalesce(max(length({col})), 0)") <= length
        if case.accepted is not None:
            values = ", ".join(literal(v) for v in case.accepted)
            assert _select(conn, "count(*)", where=f"{col} NOT IN ({values})") == 0
        if case.fk:
            key = case.parent_name
            keys = f"SELECT {key} FROM raw.parent WHERE {key} IS NOT NULL"  # ruff: ignore[suspicious-sql-string-construction]
            orphan = f"{col} IS NOT NULL AND {col} NOT IN ({keys})"
            assert _select(conn, "count(*)", where=orphan) == 0
