"""Ids and codes that repeat favour a few values: a few accounts have most transactions."""

import pytest

from tests.helpers import Data, column, relationship

ACCT = [column("acct_id", "integer")]
TXN = [column("txn_id", "integer"), column("acct_id", "integer")]
BIG = {"acct": 1000, "txn": 10000}


def top_share(data: Data, table: str, name: str, top: int) -> float:
    """Return the share of the rows that the `top` most common values of a column hold."""
    return data.number(
        f"SELECT sum(n) FILTER (rk <= {top}) / sum(n) FROM (SELECT n, row_number() OVER "  # ruff: ignore[suspicious-sql-string-construction]
        f"(ORDER BY n DESC) AS rk FROM (SELECT count(*) AS n FROM raw.{table} GROUP BY {name}))"
    )


def test_a_few_accounts_have_many_transactions(data: Data) -> None:
    """The top tenth of 1000 accounts holds about half of 10000 rows, and most appear."""
    report = data.run({"acct": ACCT, "txn": TXN}, counts=BIG)
    assert 0.40 < top_share(data, "txn", "acct_id", 100) < 0.60
    assert data.distinct("txn", "acct_id") > 900
    assert data.overlap("txn", "acct", "acct_id") == 1
    assert "s.txn.acct_id: favours some values (a few things have many rows, and most few)" in {
        str(d) for d in report.decisions
    }
    assert not any(
        d.subject == "acct_id" and "favours" in d.conclusion and d.table == "s.acct"
        for d in report.decisions
    )


def test_declared_relationships_skew_too(data: Data) -> None:
    """A foreign key with a test is drawn the same way, and every value is still a parent."""
    txn = [
        column("txn_id", "integer"),
        column("acct_id", "integer", tests=(relationship("acct", "acct_id"),)),
    ]
    _ = data.run({"acct": ACCT, "txn": txn}, counts=BIG)
    assert 0.40 < top_share(data, "txn", "acct_id", 100) < 0.60
    assert data.overlap("txn", "acct", "acct_id") == 1


def test_ids_without_a_home_skew_among_their_own(data: Data) -> None:
    """Ids that repeat in a table without a home table favour a few as well."""
    _ = data.run({"txn": TXN}, counts={"txn": 9000})
    assert 0.40 < top_share(data, "txn", "acct_id", 300) < 0.60


def test_few_parents_skew_mildly(data: Data) -> None:
    """With five parents, each one still has rows."""
    _ = data.run({"acct": ACCT, "txn": TXN}, counts={"acct": 5, "txn": 1000})
    assert data.distinct("txn", "acct_id") == 5
    assert top_share(data, "txn", "acct_id", 1) > 0.25


def test_codes_are_dominated_by_a_few(data: Data) -> None:
    """The first codes are the most common ones, and every code appears."""
    txn = [column("txn_id", "integer"), column("txn_sts_cd", "varchar(4)")]
    _ = data.run({"txn": txn}, counts={"txn": 4000})
    assert 0.2 < top_share(data, "txn", "txn_sts_cd", 1) < 0.5
    assert data.distinct("txn", "txn_sts_cd") == 5


@pytest.mark.parametrize(
    "tests",
    [("unique",), (("accepted_values", {"values": [1, 2, 3]}),)],
)
def test_keys_and_listed_values_are_not_skewed(data: Data, tests: tuple[object, ...]) -> None:
    """Unique ids stay distinct, and listed values are drawn evenly."""
    txn = [column("txn_id", "integer"), column("acct_id", "integer", tests=tests)]  # type: ignore[arg-type]
    report = data.run({"acct": ACCT, "txn": txn}, counts={"acct": 50, "txn": 50})
    assert not any(d.subject == "acct_id" and "favours" in d.conclusion for d in report.decisions)


def test_ids_that_children_need_are_not_skewed(data: Data) -> None:
    """A unique child of an id needs every value of it."""
    ext = [column("acct_id", "integer", tests=(relationship("txn", "acct_id"), "unique"))]
    report = data.run({"txn": TXN, "txn_ext": ext}, counts={"txn": 60, "txn_ext": 60})
    assert data.distinct("txn_ext", "acct_id") == 60
    assert not any(
        d.table == "s.txn" and d.subject == "acct_id" and "favours" in d.conclusion
        for d in report.decisions
    )
