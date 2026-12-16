import pytest

from dbt_dataset_gen.errors import (
    CyclicRelationshipError,
    DatasetGenError,
    ImpossibleConstraintError,
    UnknownTypeWarning,
    UnresolvableRelationshipWarning,
    UntypedColumnWarning,
)
from dbt_dataset_gen.manifest import ColumnSpec, Relationship, SourceTable
from dbt_dataset_gen.planner import plan, topological_order
from dbt_dataset_gen.sql import create_table


def table(
    name: str, *columns: ColumnSpec, unique_sets: tuple[tuple[str, ...], ...] = ()
) -> SourceTable:
    return SourceTable(f"source.p.s.{name}", "s", name, "raw", name, columns, unique_sets)


def fk(parent: str, field: str = "id") -> Relationship:
    return Relationship(f"source('s', '{parent}')", field, f"source.p.s.{parent}")


def test_topological_order() -> None:
    a = table("a", ColumnSpec("id", "int"))
    b = table("b", ColumnSpec("a_id", "int", relationship=fk("a")))
    c = table("c", ColumnSpec("b_id", "int", relationship=fk("b", "a_id")))
    assert topological_order([c, b, a]) == ["source.p.s.a", "source.p.s.b", "source.p.s.c"]


def test_cycle() -> None:
    a = table("a", ColumnSpec("id", "int", relationship=fk("b")))
    b = table("b", ColumnSpec("id", "int", relationship=fk("a")))
    with pytest.raises(CyclicRelationshipError, match="cycle"):
        _ = plan([a, b], 10, None, 0.1)


def test_warnings() -> None:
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
    with pytest.raises(ImpossibleConstraintError, match=match):
        _ = plan([table("t", *columns)], rows, None, 0.1)


def test_parent_with_zero_rows() -> None:
    a = table("a", ColumnSpec("id", "int"))
    b = table("b", ColumnSpec("a_id", "int", relationship=fk("a")))
    with pytest.raises(ImpossibleConstraintError, match="0 rows"):
        _ = plan([a, b], 10, {"s.a": 0}, 0.1)
    plans, _ = plan([a, b], 0, None, 0.1)
    assert [p.rows for p in plans] == [0, 0]


def test_composite_unique() -> None:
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
    fk_only = table("u", ColumnSpec("a", "int", relationship=fk("x", "a")), unique_sets=(("a",),))
    with pytest.raises(ImpossibleConstraintError, match="unique set"):
        _ = plan([table("x", ColumnSpec("a", "int")), fk_only], 3, None, 0.1)


def test_primary_key_ddl() -> None:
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
    with pytest.raises(DatasetGenError, match=match):
        _ = plan([table("t", ColumnSpec("id", "int"))], rows, rows_per_table, null_rate)


def test_ddl_skips_unindexable_and_redundant_keys() -> None:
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
