import pytest

from dbt_dataset_gen.columns import ColumnPlan
from dbt_dataset_gen.errors import (
    CyclicRelationshipError,
    DatasetGenError,
    ImpossibleConstraintError,
    UnknownTypeWarning,
    UnresolvableRelationshipWarning,
    UntypedColumnWarning,
)
from dbt_dataset_gen.manifest import ColumnSpec, Relationship, SourceTable
from dbt_dataset_gen.matching import declared_parents
from dbt_dataset_gen.meta import ColumnMeta
from dbt_dataset_gen.planner import plan, topological_order
from dbt_dataset_gen.sql import create_table


def table(
    name: str, *columns: ColumnSpec, unique_sets: tuple[tuple[str, ...], ...] = ()
) -> SourceTable:
    """Return a source table in the schema `raw`."""
    return SourceTable(f"source.p.s.{name}", "s", name, "raw", name, columns, unique_sets)


def fk(parent: str, field: str = "id") -> Relationship:
    """Return a relationship to the source called `parent`."""
    return Relationship(f"source('s', '{parent}')", field, f"source.p.s.{parent}")


def test_topological_order() -> None:
    """Parents come before children."""
    a = table("a", ColumnSpec("id", "int"))
    b = table("b", ColumnSpec("a_id", "int", relationship=fk("a")))
    c = table("c", ColumnSpec("b_id", "int", relationship=fk("b", "a_id")))
    order = topological_order(declared_parents([c, b, a]))
    assert order == [
        "source.p.s.a",
        "source.p.s.b",
        "source.p.s.c",
    ]


def test_cycle() -> None:
    """A relationship cycle raises an error."""
    a = table("a", ColumnSpec("id", "int", relationship=fk("b")))
    b = table("b", ColumnSpec("id", "int", relationship=fk("a")))
    with pytest.raises(CyclicRelationshipError, match="cycle"):
        _ = plan([a, b], 10, None, 0.1)


def test_warnings() -> None:
    """Guessed types and dropped relationships each warn."""
    a = table(
        "a",
        ColumnSpec("id"),
        ColumnSpec("weird", "geometry"),
        ColumnSpec("m_id", "int", relationship=Relationship("ref('m')", "id", None)),
        ColumnSpec("b_id", "int", relationship=fk("b", "missing")),
    )
    b = table("b", ColumnSpec("id", "int"))
    plans, warnings = plan([a, b], 5, None, 0.1)
    kinds = sorted(type(w).__name__ for w in warnings)
    assert kinds == sorted(
        [
            UntypedColumnWarning.__name__,
            UnknownTypeWarning.__name__,
            UnresolvableRelationshipWarning.__name__,
            UnresolvableRelationshipWarning.__name__,
        ]
    )
    assert all(c.fk is None for p in plans for c in p.columns)


@pytest.mark.parametrize(
    ("columns", "rows", "match"),
    [
        ((ColumnSpec("v", "varchar", unique=True, accepted_values=("a", "b")),), 3, "only 2"),
        ((ColumnSpec("v", "varchar(1)", unique=True),), 37, "only 36"),
        ((ColumnSpec("v", "tinyint", unique=True),), 257, "only 256"),
        ((ColumnSpec("v", "boolean", unique=True),), 3, "only 2"),
        ((ColumnSpec("v", "varchar(2)", accepted_values=("long",)),), 3, "no accepted_values"),
    ],
)
def test_feasibility(columns: tuple[ColumnSpec, ...], rows: int, match: str) -> None:
    """Constraints that no data can meet raise an error."""
    with pytest.raises(ImpossibleConstraintError, match=match):
        _ = plan([table("t", *columns)], rows, None, 0.1)


def test_parent_with_zero_rows() -> None:
    """A child with rows needs a parent with rows."""
    a = table("a", ColumnSpec("id", "int"))
    b = table("b", ColumnSpec("a_id", "int", relationship=fk("a")))
    with pytest.raises(ImpossibleConstraintError, match="0 rows"):
        _ = plan([a, b], 10, {"s.a": 0}, 0.1)
    plans, _ = plan([a, b], 0, None, 0.1)
    assert [p.rows for p in plans] == [0, 0]


def test_composite_unique() -> None:
    """A unique set needs a column with enough distinct values."""
    t = table(
        "t",
        ColumnSpec("flag", "boolean", not_null=True),
        ColumnSpec("parent", "int", relationship=Relationship("ref('x')", "id", None)),
        ColumnSpec("code", "varchar(4)", not_null=True),
        unique_sets=(("flag", "code"),),
    )
    plans, _ = plan([t], 100, None, 0.1)
    cols = {c.name: c for c in plans[0].columns}
    assert not cols["flag"].unique
    assert cols["code"].unique
    assert 'UNIQUE ("flag", "code")' in create_table(plans[0])
    bad = table("t", ColumnSpec("flag", "boolean"), unique_sets=(("flag",),))
    with pytest.raises(ImpossibleConstraintError, match="unique set"):
        _ = plan([bad], 3, None, 0.1)
    parent = table("x", ColumnSpec("a", "int"))
    fk_only = table("u", ColumnSpec("a", "int", relationship=fk("x", "a")), unique_sets=(("a",),))
    with pytest.raises(ImpossibleConstraintError, match="unique set"):
        _ = plan([parent, fk_only], 3, {"s.x": 2}, 0.1)
    plans, _ = plan([parent, fk_only], 3, None, 0.1)
    assert plans[1].columns[0].unique


def _columns(*tables: SourceTable) -> dict[str, ColumnPlan]:
    plans, _ = plan(tables, 100, None, 0.1)
    return {c.name: c for c in plans[-1].columns}


def test_unique_set_numbers_key_within_other_columns() -> None:
    """The key column counts up per combination of the other columns."""
    cols = _columns(
        table("x", ColumnSpec("id", "int")),
        table(
            "t",
            ColumnSpec("order_id", "int", relationship=fk("x")),
            ColumnSpec("line", "smallint"),
            ColumnSpec("sku", "varchar(8)"),
            unique_sets=(("order_id", "line"), ("order_id", "sku", "line")),
        ),
    )
    line = cols["line"]
    assert (line.unique, line.not_null) == (False, True)
    assert line.generator == "sequence per (order_id)"
    assert line.unique_sql is not None
    assert 'PARTITION BY "order_id"' in line.unique_sql
    assert not cols["sku"].unique


def test_unique_set_key_shared_by_two_sets_is_made_unique() -> None:
    """A column that keys two sets is unique on its own."""
    cols = _columns(
        table(
            "t",
            ColumnSpec("a", "int"),
            ColumnSpec("b", "int"),
            ColumnSpec("c", "int"),
            unique_sets=(("a", "b"), ("a", "c")),
        )
    )
    assert (cols["a"].unique, cols["a"].generator) == (True, "sequence")
    assert not cols["b"].unique


def test_unique_set_never_numbers_on_a_numbered_column() -> None:
    """A numbered column never partitions another one."""
    cols = _columns(
        table(
            "t",
            ColumnSpec("a", "int"),
            ColumnSpec("b", "int"),
            ColumnSpec("c", "int"),
            unique_sets=(("a", "b"), ("c", "b")),
        )
    )
    assert cols["a"].generator == "sequence per (b)"
    assert (cols["c"].unique, cols["c"].generator) == (True, "sequence")


def test_unique_set_with_text_key_or_unique_member() -> None:
    """Text keys are unique, and unique members need no extra key."""
    cols = _columns(
        table(
            "t",
            ColumnSpec("code", "varchar(6)"),
            ColumnSpec("email", "varchar(60)", unique=True),
            ColumnSpec("flag", "boolean"),
            unique_sets=(("code", "flag"), ("flag", "email")),
        )
    )
    assert (cols["code"].unique, cols["code"].not_null) == (True, True)
    assert (cols["email"].unique, cols["email"].not_null) == (True, True)
    assert not cols["flag"].not_null


def test_primary_key_ddl() -> None:
    """The DDL declares the primary key and the other unique columns."""
    t = table(
        "t",
        ColumnSpec("id", "int", unique=True, not_null=True, primary_key=True),
        ColumnSpec("email", "varchar", unique=True),
    )
    plans, _ = plan([t], 3, None, 0.1)
    ddl = create_table(plans[0])
    assert '"id" INTEGER NOT NULL' in ddl
    assert 'PRIMARY KEY ("id")' in ddl
    assert 'UNIQUE ("email")' in ddl
    assert plans[0].columns[0].generator == "sequence"


@pytest.mark.parametrize(
    ("rows", "rows_per_table", "null_rate", "match"),
    [
        (10, {"s.nope": 1}, 0.1, "unknown tables"),
        (-1, None, 0.1, ">= 0"),
        (10, None, 1.5, "null_rate"),
    ],
)
def test_bad_arguments(
    rows: int, rows_per_table: dict[str, int] | None, null_rate: float, match: str
) -> None:
    """Invalid row counts and null rates raise an error."""
    with pytest.raises(DatasetGenError, match=match):
        _ = plan([table("t", ColumnSpec("id", "int"))], rows, rows_per_table, null_rate)


def test_ddl_skips_unindexable_and_redundant_keys() -> None:
    """The DDL leaves out keys on INTERVAL columns."""
    t = table(
        "t",
        ColumnSpec("id", "int", unique=True),
        ColumnSpec("span", "interval", unique=True, primary_key=True),
        ColumnSpec("other", "int"),
        unique_sets=(("id", "other"), ("span", "other")),
    )
    plans, _ = plan([t], 3, None, 0.1)
    cols = {c.name: c for c in plans[0].columns}
    assert not cols["other"].unique
    ddl = create_table(plans[0])
    assert 'UNIQUE ("id")' in ddl
    assert 'UNIQUE ("id", "other")' in ddl
    assert "PRIMARY KEY" not in ddl
    assert 'UNIQUE ("span"' not in ddl


def test_lifecycle_orderings() -> None:
    """Only free date columns that share a stem follow each other."""
    t = table(
        "t",
        ColumnSpec("contract_end_date", "date"),
        ColumnSpec("contract_start_dt", "date"),
        ColumnSpec("valid_to", "timestamp"),
        ColumnSpec("valid_from", "timestamp"),
        ColumnSpec("end_ts", "timestamp"),
        ColumnSpec("start_dt", "date", unique=True),
        ColumnSpec("effective_dt", "date", unique=True),
        ColumnSpec("end_dt", "date"),
        ColumnSpec("created_on", "date"),
        ColumnSpec("modified_on", "date", accepted_values=("2024-01-01",)),
        ColumnSpec("deleted_on", "date"),
        ColumnSpec("updated_at", "varchar"),
        ColumnSpec("expires_at", "timestamp", meta=ColumnMeta(fakeit="datetime_date")),
        ColumnSpec("starts_at", "timestamp"),
    )
    plans, _ = plan([t], 10, None, 0.1)
    assert plans[0].orderings == (
        ("contract_end_date", ("contract_start_dt",)),
        ("valid_to", ("valid_from",)),
        ("deleted_on", ("created_on", "modified_on")),
    )
