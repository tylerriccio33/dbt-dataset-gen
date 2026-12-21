from pathlib import Path

import duckdb
import pytest

from dbt_dataset_gen import (
    CheckConstraintWarning,
    DatasetGenError,
    ImpossibleConstraintError,
    UntypedColumnWarning,
    generate,
)
from dbt_dataset_gen.manifest import ColumnSpec, Relationship, SourceTable
from dbt_dataset_gen.planner import plan
from dbt_dataset_gen.validate import validate
from tests.helpers import column, write_manifest


def _count(conn: duckdb.DuckDBPyConnection, sql: str) -> int:
    value: object = conn.execute(sql).fetchall()[0][0]
    return int(str(value))


def test_file_target_and_report(tmp_path: Path) -> None:
    """A file target holds the rows that the report describes."""
    project = tmp_path / "project"
    (project / "target").mkdir(parents=True)
    _ = write_manifest(
        project / "target",
        {"people": [column("id", "integer", tests=("unique", "not_null")), column("email", None)]},
    )
    target = tmp_path / "out.duckdb"
    with pytest.warns(UntypedColumnWarning):
        report = generate(project, target, rows=7)
    assert report.tables == {"s.people": 7}
    assert report.generators == {
        "s.people.id": "sequence",
        "s.people.email": "fakeit_contact_email",
    }
    assert len(report.warnings) == 1
    with duckdb.connect(str(target)) as conn:
        assert _count(conn, "SELECT count(DISTINCT id) FROM raw.people") == 7


def test_checks(tmp_path: Path, conn: duckdb.DuckDBPyConnection) -> None:
    """More rows replace those that fail a check, with a warning if too few remain."""
    manifest = write_manifest(
        tmp_path,
        {
            "t": [
                column(
                    "amount",
                    "decimal(6,2)",
                    constraints=({"type": "check", "expression": "amount < 500"},),
                ),
                column(
                    "never", "integer", constraints=({"type": "check", "expression": "never < 0"},)
                ),
            ]
        },
    )
    with pytest.warns(CheckConstraintWarning, match="only 0 of 20"):
        report = generate(target=conn, manifest_path=manifest, rows=20, null_rate=0.0)
    assert report.tables == {"s.t": 0}
    manifest = write_manifest(
        tmp_path,
        {
            "t": [
                column(
                    "amount",
                    "decimal(6,2)",
                    constraints=({"type": "check", "expression": "amount < 500"},),
                )
            ]
        },
    )
    report = generate(target=conn, manifest_path=manifest, rows=50, null_rate=0.0)
    assert report.tables == {"s.t": 50}
    assert _count(conn, "SELECT count(*) FROM raw.t WHERE amount >= 500") == 0


def test_check_broken_by_uniqueness(tmp_path: Path, conn: duckdb.DuckDBPyConnection) -> None:
    """A sequence that replaces checked values triggers a warning."""
    check = {"type": "check", "expression": "id > 1000"}
    manifest = write_manifest(
        tmp_path,
        {
            "t": [
                column(
                    "id",
                    "integer",
                    tests=("unique",),
                    constraints=(check,),
                    meta={"min": 2000, "max": 9000},
                )
            ]
        },
    )
    with pytest.warns(CheckConstraintWarning, match="violate check"):
        _ = generate(target=conn, manifest_path=manifest, rows=10)


def test_unique_short_strings_fall_back_to_suffixes(
    tmp_path: Path, conn: duckdb.DuckDBPyConnection
) -> None:
    """Short unique strings use every available suffix."""
    manifest = write_manifest(
        tmp_path,
        {
            "t": [
                column("code", "varchar(2)", tests=("unique", "not_null")),
                column("tag", "char(3)", tests=("unique",)),
                column("word", "text", tests=("unique",)),
            ]
        },
    )
    _ = generate(target=conn, manifest_path=manifest, rows=1296)
    assert _count(conn, "SELECT count(DISTINCT code) FROM raw.t") == 1296
    assert _count(conn, "SELECT max(length(tag)) FROM raw.t") == 3


def test_unique_foreign_key(tmp_path: Path, conn: duckdb.DuckDBPyConnection) -> None:
    """A unique foreign key never repeats a parent, and needs enough parents."""
    manifest = write_manifest(
        tmp_path,
        {
            "parent": [column("id", "uuid", tests=("unique", "not_null"))],
            "child": [
                column(
                    "parent_id",
                    "uuid",
                    tests=(
                        "unique",
                        ("relationships", {"to": "source('s', 'parent')", "field": "id"}),
                    ),
                )
            ],
        },
    )
    _ = generate(target=conn, manifest_path=manifest, rows=30)
    assert _count(conn, "SELECT count(parent_id) - count(DISTINCT parent_id) FROM raw.child") == 0
    with pytest.raises(ImpossibleConstraintError, match="usable"):
        _ = generate(target=conn, manifest_path=manifest, rows_per_table={"s.parent": 5})


def test_duckdb_errors_are_wrapped(tmp_path: Path, conn: duckdb.DuckDBPyConnection) -> None:
    """DuckDB errors surface as DatasetGenError."""
    bad = {"type": "check", "expression": "no_such_column > 0"}
    manifest = write_manifest(tmp_path, {"t": [column("a", "integer", constraints=(bad,))]})
    with pytest.raises(DatasetGenError, match="DuckDB failed"):
        _ = generate(target=conn, manifest_path=manifest)


def test_validate_catches_bugs(conn: duckdb.DuckDBPyConnection) -> None:
    """Validation rejects nulls and long strings."""
    table = SourceTable(
        "source.p.s.t", "s", "t", "raw", "t", (ColumnSpec("a", "varchar(1)", not_null=True),)
    )
    plans, _ = plan([table], 2, None, 0.0)
    _ = conn.execute(
        "CREATE SCHEMA raw; CREATE TABLE raw.t (a VARCHAR);"
        "INSERT INTO raw.t VALUES (NULL), ('toolong')"
    )
    with pytest.raises(DatasetGenError, match="please report"):
        _ = validate(conn, plans[0], 2, {})


def test_accepted_values_and_filtered_keys(tmp_path: Path, conn: duckdb.DuckDBPyConnection) -> None:
    """Foreign keys keep only parent values that the child accepts."""
    relationship = ("relationships", {"to": "source('s', 'parent')", "field": "code"})
    manifest = write_manifest(
        tmp_path,
        {
            "parent": [
                column(
                    "code", "varchar", tests=(("accepted_values", {"values": ["a", "bb", "ccc"]}),)
                )
            ],
            "child": [
                column(
                    "code",
                    "varchar(2)",
                    tests=(relationship, ("accepted_values", {"values": ["a", "ccc"]})),
                ),
                column(
                    "rank", "integer", tests=("unique", ("accepted_values", {"values": [1, 2, 3]}))
                ),
            ],
        },
    )
    _ = generate(
        target=conn, manifest_path=manifest, rows=3, rows_per_table={"s.parent": 60}, null_rate=0.0
    )
    assert conn.execute("SELECT DISTINCT code FROM raw.child").fetchall() == [("a",)]
    assert conn.execute("SELECT list_sort(list(rank)) FROM raw.child").fetchall() == [([1, 2, 3],)]


def test_validate_reports_orphans_and_bad_values(conn: duckdb.DuckDBPyConnection) -> None:
    """Validation names each broken column rule."""
    parent = SourceTable("source.p.s.p", "s", "p", "raw", "p", (ColumnSpec("id", "int"),))
    child = SourceTable(
        "source.p.s.c",
        "s",
        "c",
        "raw",
        "c",
        (
            ColumnSpec("v", "int", accepted_values=(1,)),
            ColumnSpec(
                "p_id", "int", relationship=Relationship("source('s', 'p')", "id", "source.p.s.p")
            ),
        ),
        unique_sets=(("v", "p_id"),),
    )
    plans, _ = plan([parent, child], 1, None, 0.0)
    _ = conn.execute(
        "CREATE SCHEMA raw; CREATE TABLE raw.p (id INT); CREATE TABLE raw.c (v INT, p_id INT);"
        "INSERT INTO raw.c VALUES (2, 9)"
    )
    with pytest.raises(DatasetGenError, match=r"v accepted_values.*p_id relationships"):
        _ = validate(conn, plans[1], 1, {"s.p": "raw.p"})


UNIQUE_TYPES = [
    "tinyint",
    "integer",
    "decimal(3,1)",
    "decimal(12,4)",
    "double",
    "date",
    "timestamp",
    "time",
    "uuid",
    "json",
    "blob",
    "interval",
    "varchar(2)",
]


def test_unique_sequences_for_every_family(tmp_path: Path, conn: duckdb.DuckDBPyConnection) -> None:
    """Every type family has a sequence of distinct values."""
    columns = [column(f"c{i}", t, tests=("unique", "not_null")) for i, t in enumerate(UNIQUE_TYPES)]
    manifest = write_manifest(tmp_path, {"t": columns})
    _ = generate(target=conn, manifest_path=manifest, rows=150)
    for i in range(len(UNIQUE_TYPES)):
        assert _count(conn, f"SELECT count(DISTINCT c{i}) FROM raw.t") == 150  # ruff: ignore[suspicious-sql-string-construction]


def test_lifecycle_dates_are_ordered(tmp_path: Path, conn: duckdb.DuckDBPyConnection) -> None:
    """Start, effective and end dates come out in order."""
    manifest = write_manifest(
        tmp_path,
        {
            "t": [
                column("end_dt", "date"),
                column("start_dt", "date"),
                column("effective_dt", "date"),
                column("created_at", "timestamp"),
                column(
                    "updated_at",
                    "timestamp",
                    constraints=({"type": "check", "expression": "updated_at IS NOT NULL"},),
                ),
            ]
        },
    )
    report = generate(target=conn, manifest_path=manifest, rows=300, null_rate=0.6)
    assert report.generators["s.t.end_dt"] == (
        "fakeit_datetime_date after (start_dt, effective_dt)"
    )
    violations = (
        "SELECT count(*) FROM raw.t WHERE effective_dt < start_dt OR end_dt < start_dt "
        "OR end_dt < effective_dt OR updated_at < created_at"
    )
    assert _count(conn, violations) == 0
    assert _count(conn, "SELECT count(*) FROM raw.t WHERE end_dt > start_dt") > 0


def test_validate_catches_misordered_dates(conn: duckdb.DuckDBPyConnection) -> None:
    """Validation rejects an end date before its start date."""
    table = SourceTable(
        "source.p.s.t",
        "s",
        "t",
        "raw",
        "t",
        (ColumnSpec("start_date", "date"), ColumnSpec("end_date", "date")),
    )
    plans, _ = plan([table], 1, None, 0.0)
    _ = conn.execute(
        "CREATE SCHEMA raw; CREATE TABLE raw.t (start_date DATE, end_date DATE);"
        "INSERT INTO raw.t VALUES ('2024-02-01', '2024-01-01')"
    )
    with pytest.raises(DatasetGenError, match=r"end_date after \['start_date'\]"):
        _ = validate(conn, plans[0], 1, {})


def test_validate_catches_bad_pointers(conn: duckdb.DuckDBPyConnection) -> None:
    """Validation rejects a row that points to itself or to no row."""
    columns = (ColumnSpec("acct_id", "int"), ColumnSpec("parent_acct_id", "int"))
    table = SourceTable("source.p.s.acct", "s", "acct", "raw", "acct", columns)
    plans, _ = plan([table], 2, None, 0.0)
    _ = conn.execute(
        "CREATE SCHEMA raw; CREATE TABLE raw.acct (acct_id INT, parent_acct_id INT);"
        "INSERT INTO raw.acct VALUES (1, 1), (2, 7)"
    )
    with pytest.raises(DatasetGenError, match=r"points to its own row.*points to no row"):
        _ = validate(conn, plans[0], 2, {})
