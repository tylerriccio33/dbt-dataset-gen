"""Views, staging tables and backups hold the rows of their base."""

import pytest

from dbt_dataset_gen import CheckConstraintWarning, GenerationReport
from tests.helpers import Data, Spec, Table, check, column, relationship, unique_set
from tests.history_checks import History, broken
from tests.test_lookups import accepts

ACCT: list[Spec] = [
    column("acct_id", "integer"),
    column("sts_cd", "varchar(4)"),
    column("bal_amt", "decimal(12,2)"),
    column("open_dt", "date"),
]
ALL = "acct_id, sts_cd, bal_amt, open_dt"


def unlike(data: Data, table: str, base: str = "acct", names: str = ALL) -> float:
    """Return how many distinct rows of a table are not rows of the base."""
    return data.number(
        f"SELECT count(*) FROM (SELECT {names} FROM raw.{table} "  # ruff: ignore[suspicious-sql-string-construction]
        f"EXCEPT SELECT {names} FROM raw.{base})"
    )


def lines(report: GenerationReport, *, rejected: bool = False) -> list[str]:
    """Return the decisions of a report as text."""
    return [str(d) for d in report.decisions if d.rejected == rejected]


@pytest.mark.parametrize("name", ["acct_vw", "stg_acct", "acct_bkp_20240101", "ACCT_VW", "acct_v"])
def test_copy_has_every_row(data: Data, name: str) -> None:
    """Every column that the base has comes row by row, and the others are usual."""
    extra = [column("etl_ts", "timestamp"), column("note", "varchar")]
    report = data.run({"acct": ACCT, name: [*ACCT, *extra]}, rows=50)
    assert report.tables[f"s.{name}"] == 50
    assert unlike(data, name) == 0
    assert data.has_unique_ids(name, "acct_id", 50)
    assert report.generators[f"s.{name}.acct_id"] == "copy"
    assert report.generators[f"s.{name}.note"] != "copy"


def test_copy_in_other_names_and_cases(data: Data) -> None:
    """Names of columns match across case, style and abbreviations."""
    columns = [column("ACCOUNT_ID", "bigint"), column("StsCd", "varchar"), column("bal", "double")]
    report = data.run({"acct": ACCT, "acct_vw": columns}, rows=20)
    assert report.generators["s.acct_vw.ACCOUNT_ID"] == "copy"
    assert report.generators["s.acct_vw.StsCd"] == "copy"
    assert report.generators["s.acct_vw.bal"] != "copy"


@pytest.mark.parametrize(("rows", "expected"), [(0, 0), (1, 1)])
def test_copy_of_few_rows(data: Data, rows: int, expected: int) -> None:
    """A base with no rows or one row has a copy with as many."""
    report = data.run({"acct": ACCT, "acct_vw": ACCT}, rows=rows)
    assert report.tables["s.acct_vw"] == expected
    assert unlike(data, "acct_vw") == 0


def test_copy_with_other_rows_than_the_base(data: Data) -> None:
    """Fewer rows are the first ones of the base, and more are impossible."""
    tables = {"acct": ACCT, "acct_vw": ACCT}
    report = data.run(tables, counts={"acct_vw": 30})
    assert report.tables["s.acct_vw"] == 30
    assert unlike(data, "acct_vw") == 0
    report = data.run(tables, counts={"acct_vw": 130})
    assert report.tables["s.acct_vw"] == 130
    why = "s.acct_vw: rows do not have the shape of a copy (its base has only 100 rows)"
    assert why in lines(report, rejected=True)
    report = data.run(tables, counts={"acct": 12})
    assert report.tables["s.acct_vw"] == 12


def test_copy_without_its_base(data: Data) -> None:
    """A view of a table that the sources do not have keeps its usual rows."""
    report = data.run({"acct_vw": ACCT}, rows=40)
    assert report.tables["s.acct_vw"] == 40
    assert "s.acct_vw: rows do not have the shape of a copy (its base is not selected)" in lines(
        report, rejected=True
    )
    assert report.generators["s.acct_vw.acct_id"] != "copy"


def test_copy_that_shares_no_column(data: Data) -> None:
    """A copy with other columns than its base has nothing to copy."""
    columns = [column("acct_id", "integer"), column("x_nm", "varchar")]
    table = Table(columns, {"base": "s.acct", "role": "copy"})
    report = data.run({"acct": [column("acct_id", "integer")], "acct_vw": table}, rows=10)
    assert report.generators["s.acct_vw.acct_id"] == "copy"
    other = Table([column("x_nm", "varchar")], {"base": "s.acct", "role": "copy"})
    report = data.run({"acct": ACCT, "acct_vw": other}, rows=10)
    why = "s.acct_vw: rows do not have the shape of a copy (it has no column that its base has)"
    assert why in lines(report, rejected=True)


def test_copy_of_a_copy(data: Data) -> None:
    """Chains of copies have the rows of the first table."""
    tables = {"acct": ACCT, "stg_acct": ACCT, "acct_vw": ACCT, "acct_bkp": ACCT}
    report = data.run(tables, rows=30)
    for name in ("stg_acct", "acct_vw", "acct_bkp"):
        assert report.tables[f"s.{name}"] == 30
        assert unlike(data, name) == 0
        assert report.generators[f"s.{name}.acct_id"] == "copy"


def test_copy_of_a_history(data: Data) -> None:
    """A view of a history has its rows, and its key is the key of the history, not the id."""
    versions = [column("eff_dt", "date"), column("end_dt", "date"), column("curr_ind", "char(1)")]
    names = f"{ALL}, eff_dt, end_dt, curr_ind"
    tables = {"acct": ACCT, "acct_hist": [*ACCT, *versions], "acct_hist_vw": [*ACCT, *versions]}
    report = data.run(tables, constraints={"acct_hist_vw": [unique_set("acct_id", "eff_dt")]})
    assert report.tables["s.acct_hist_vw"] == report.tables["s.acct_hist"] == 300
    assert unlike(data, "acct_hist_vw", "acct_hist", names) == 0
    assert report.generators["s.acct_hist_vw.eff_dt"] == "copy"
    assert data.distinct("acct_hist_vw", "acct_id") == 100
    assert broken(data.conn, History("acct_hist_vw", "acct", version=None))["not increasing"] == 0


def test_copy_of_a_base_that_loses_rows(data: Data) -> None:
    """A copy shrinks with its base, without a warning of its own."""
    strict = [*ACCT, column("x", "integer", constraints=(check("x IS NOT NULL AND x % 50 = 7"),))]
    with pytest.warns(CheckConstraintWarning) as caught:
        report = data.run({"acct": strict, "acct_bkp": ACCT})
    assert 0 < report.tables["s.acct"] < 100
    assert report.tables["s.acct_bkp"] == report.tables["s.acct"]
    assert len([w for w in caught if "acct_bkp" in str(w.message)]) == 0


def test_copy_that_keeps_the_tests_of_its_base(data: Data) -> None:
    """Tests that the base passes hold in the copy, and others drop just that column."""
    word = relationship("words", "word")
    base = [
        column("acct_id", "integer", tests=("unique", "not_null")),
        column("sts_cd", "varchar(4)", tests=("not_null", accepts("A", "B"))),
        column("word", "varchar", tests=(word,)),
        column("n", "integer"),
    ]
    again = [
        column("acct_id", "integer", tests=("unique", "not_null")),
        column("sts_cd", "varchar(4)", tests=("not_null", accepts("A", "B", "C"))),
        column("word", "varchar", tests=(word,)),
        column("n", "integer", tests=("not_null",)),
    ]
    tables = {"words": [column("word", "varchar")], "acct": base, "acct_vw": again}
    report = data.run(tables)
    assert report.generators["s.acct_vw.acct_id"] == "copy"
    assert report.generators["s.acct_vw.sts_cd"] == "copy"
    assert report.generators["s.acct_vw.word"] == "copy"
    assert report.generators["s.acct_vw.n"] != "copy"
    assert any(
        "n: keeps its usual values" in d and "NULL" in d for d in lines(report, rejected=True)
    )


def test_copy_keeps_the_unique_sets_of_its_base(data: Data) -> None:
    """A unique set of the base holds in the copy without another column to number."""
    base = [column("a", "integer"), column("b", "varchar(3)")]
    report = data.run(
        {"acct": base, "acct_vw": base},
        constraints={"acct": [unique_set("a", "b")], "acct_vw": [unique_set("a", "b")]},
    )
    assert report.generators["s.acct_vw.a"] == "copy"
    assert report.generators["s.acct_vw.b"] == "copy"
    assert unlike(data, "acct_vw", names="a, b") == 0
