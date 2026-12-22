"""`--rows` sizes an entity. Events get more, and the other roles have a size of their own."""

import pytest

from tests.helpers import Data, column, relationship

SIZES = {
    "acct": [column("acct_id", "integer"), column("open_dt", "date")],
    "txn": [column("txn_id", "integer"), column("acct_id", "integer")],
    "pmt": [column("pmt_id", "integer")],
    "fact_sales": [column("sale_id", "integer")],
    "login_evt": [column("login_id", "integer")],
    "api_log": [column("log_id", "integer"), column("msg", "varchar")],
    "acct_typ_lkp": [column("acct_typ_cd", "varchar"), column("acct_typ_desc", "varchar")],
    "acct_bal_dly": [
        column("acct_id", "integer"),
        column("as_of_dt", "date"),
        column("bal_amt", "decimal(12,2)"),
    ],
    "acct_hist": [column("acct_id", "integer"), column("eff_dt", "date"), column("end_dt", "date")],
    "txn_dtl": [column("txn_id", "integer"), column("line_nbr", "integer")],
    "cust_acct_xref": [column("acct_id", "integer"), column("cust_id", "integer")],
    "cust": [column("cust_id", "integer")],
}


@pytest.mark.parametrize(
    ("table", "rows"),
    [
        ("acct", 100),
        ("cust", 100),
        ("txn", 500),
        ("pmt", 500),
        ("fact_sales", 500),
        ("login_evt", 500),
        ("api_log", 500),
        ("txn_dtl", 1500),
        ("acct_hist", 300),
        ("acct_bal_dly", 1000),
    ],
)
def test_rows_by_role(data: Data, table: str, rows: int) -> None:
    """Entities keep `rows`, events have five times as many, and the rest follow their bases."""
    report = data.run(SIZES)
    assert report.tables[f"s.{table}"] == rows


def test_lookups_and_bridges_keep_their_own_sizes(data: Data) -> None:
    """The size of a lookup is its codes, and a bridge pairs the rows of its two tables."""
    report = data.run(SIZES, rows=200)
    assert report.tables["s.acct_typ_lkp"] == 8
    assert 0 < report.tables["s.cust_acct_xref"] <= 400
    assert report.tables["s.acct"] == 200
    assert report.tables["s.txn"] == 1000


def test_the_report_says_why(data: Data) -> None:
    """Every table with a size of its own has a decision with the reason."""
    report = data.run(SIZES, rows=40)
    found = {str(d) for d in report.decisions}
    assert "s.txn: 200 rows (the table is an event: 5 times --rows)" in found
    assert "s.api_log: 200 rows (the table is an event: 5 times --rows)" in found
    assert "s.txn_dtl: 600 rows (the table is a detail)" in found
    assert not any(d.table == "s.acct" and d.conclusion.endswith(" rows") for d in report.decisions)


@pytest.mark.parametrize("rows", [0, 1, 7])
def test_rows_per_table_wins(data: Data, rows: int) -> None:
    """A count that the user asks for is met, for an event as for any table."""
    report = data.run(SIZES, counts={"txn": rows, "acct": rows})
    assert report.tables["s.txn"] == rows
    assert report.tables["s.acct"] == rows
    assert not any(d.table == "s.txn" and d.conclusion.endswith(" rows") for d in report.decisions)


def test_no_rows(data: Data) -> None:
    """`rows=0` leaves every table empty, events too."""
    report = data.run(SIZES, rows=0)
    assert report.tables["s.txn"] == 0
    assert report.tables["s.acct"] == 0


def test_an_event_grows_for_a_unique_child(data: Data) -> None:
    """An event that a unique child refers to has at least as many rows as the child."""
    child = [column("txn_id", "integer", tests=(relationship("txn", "txn_id"), "unique"))]
    report = data.run({"txn": SIZES["txn"], "txn_ext": child}, counts={"txn_ext": 800})
    assert report.tables["s.txn"] == 800
    assert "s.txn: 800 rows (another table needs that many)" in {str(d) for d in report.decisions}
