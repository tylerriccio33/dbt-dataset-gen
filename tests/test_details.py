"""Lines of a parent: every parent has some, lines count from 1, and a few parents have many."""

import pytest

from tests.helpers import Data, Rule, Spec, check, column, relationship, unique_set, with_rules
from tests.test_lookups import accepts

TXN: list[Spec] = [
    column("txn_id", "integer"),
    column("acct_id", "integer"),
    column("txn_dt", "date"),
]
DTL: list[Spec] = [
    column("txn_dtl_id", "bigint"),
    column("txn_id", "integer"),
    column("line_nbr", "integer"),
    column("ext_amt", "decimal(12,2)"),
]


# Transactions are events, so `--rows` alone would give five times as many.
HUNDRED = {"txn": 100}


def broken(
    data: Data, table: str = "txn_dtl", parent: str = "txn_id", line: str = "line_nbr"
) -> dict[str, float]:
    """Return how many parents break what the lines of a parent promise, by promise."""
    per = (
        f"SELECT {parent}, count(*) AS n, min({line}) AS first, max({line}) AS last, "  # ruff: ignore[suspicious-sql-string-construction]
        f"count(DISTINCT {line}) AS d FROM raw.{table} GROUP BY 1"
    )
    return {
        "does not start at 1": data.number(f"SELECT count(*) FROM ({per}) WHERE first <> 1"),  # ruff: ignore[suspicious-sql-string-construction]
        "has a gap": data.number(f"SELECT count(*) FROM ({per}) WHERE last <> n"),  # ruff: ignore[suspicious-sql-string-construction]
        "repeats a number": data.number(f"SELECT count(*) FROM ({per}) WHERE d <> n"),  # ruff: ignore[suspicious-sql-string-construction]
    }


def sizes(data: Data, table: str = "txn_dtl", parent: str = "txn_id") -> list[int]:
    """Return how many lines each parent has, sorted."""
    sql = f"SELECT count(*) FROM raw.{table} GROUP BY {parent} ORDER BY 1"  # ruff: ignore[suspicious-sql-string-construction]
    found: list[tuple[object, ...]] = data.conn.execute(sql).fetchall()
    return [int(str(r[0])) for r in found]


def test_lines_of_each_transaction(data: Data) -> None:
    """Every transaction has lines that count from 1, most have few, and a few have many."""
    report = data.run({"txn": TXN, "txn_dtl": DTL}, counts=HUNDRED)
    assert report.tables["s.txn_dtl"] == 300
    assert broken(data) == {"does not start at 1": 0, "has a gap": 0, "repeats a number": 0}
    found = sizes(data)
    assert len(found) == 100
    assert min(found) == 1
    assert found[len(found) // 2] <= 3
    assert max(found) >= 6
    assert report.generators["s.txn_dtl.line_nbr"] == "detail"
    assert data.has_unique_ids("txn_dtl", "txn_dtl_id", 300)
    assert (
        data.number(
            "SELECT count(*) FROM raw.txn_dtl WHERE txn_id NOT IN (SELECT txn_id FROM raw.txn)"
        )
        == 0
    )
    assert data.number("SELECT count(DISTINCT (txn_id, line_nbr)) FROM raw.txn_dtl") == 300


@pytest.mark.parametrize(
    "name", ["line_nbr", "ln_no", "seq_nbr", "item_nbr", "line_id", "LINE_NUMBER", "line"]
)
def test_names_of_the_line_number(data: Data, name: str) -> None:
    """Names for the number of a line, also an id when another one says which parent."""
    lines = [column("txn_id", "integer"), column(name, "integer"), column("qty", "integer")]
    _ = data.run({"txn": TXN, "txn_dtl": lines})
    assert broken(data, line=name) == {
        "does not start at 1": 0,
        "has a gap": 0,
        "repeats a number": 0,
    }
    assert data.holds(f"SELECT count(DISTINCT (txn_id, {name})) = count(*) FROM raw.txn_dtl")  # ruff: ignore[suspicious-sql-string-construction]


SIZES = [
    (0, 0, 0),
    (1, 1, 1),
    (50, 50, 50),
    (99, 99, 99),
    (100, 100, 100),
    (101, 100, 101),
    (777, 100, 777),
]


@pytest.mark.parametrize(("rows", "parents", "expected"), SIZES)
def test_rows_that_the_user_asks_for(data: Data, rows: int, parents: int, expected: int) -> None:
    """The count wins exactly: fewer lines than parents give each of the first parents one line."""
    report = data.run({"txn": TXN, "txn_dtl": DTL}, counts={**HUNDRED, "txn_dtl": rows})
    assert report.tables["s.txn_dtl"] == expected
    if rows > 0:
        assert data.distinct("txn_dtl", "txn_id") == parents
        assert broken(data) == {"does not start at 1": 0, "has a gap": 0, "repeats a number": 0}
        assert data.distinct("txn_dtl", "txn_dtl_id") == rows


@pytest.mark.parametrize(("parents", "expected"), [(0, 0), (1, 3), (2, 6)])
def test_tiny_bases(data: Data, parents: int, expected: int) -> None:
    """Few parents have a few lines, and no parent means no line."""
    report = data.run({"txn": TXN, "txn_dtl": DTL}, counts={"txn": parents})
    assert report.tables["s.txn_dtl"] == expected
    if parents > 0:
        assert data.distinct("txn_dtl", "txn_id") == parents


def test_upper_case_names(data: Data) -> None:
    """Names in any case mean the same."""
    parent = [column(str(c["name"]).upper(), str(c["data_type"])) for c, _ in TXN]
    lines = [column(str(c["name"]).upper(), str(c["data_type"])) for c, _ in DTL]
    _ = data.run({"TXN": parent, "TXN_DTL": lines}, counts={"TXN": 100})
    assert data.number("SELECT count(*) FROM raw.TXN_DTL") == 300
    assert broken(data, "TXN_DTL", "TXN_ID", "LINE_NBR") == {
        "does not start at 1": 0,
        "has a gap": 0,
        "repeats a number": 0,
    }


def test_the_header_has_another_name(data: Data) -> None:
    """The shape finds the header of the lines through the id of the parent."""
    header = [column("order_id", "integer"), column("cust_id", "integer")]
    lines = [column("order_id", "integer"), column("item_id", "integer"), column("qty", "integer")]
    report = data.run({"order_header": header, "order_item": lines}, counts={"order_header": 40})
    assert "s.order_item: detail, based on s.order_header" in " ".join(
        str(d) for d in report.decisions
    ).replace("(", " ")[0:0] + " ".join(str(d) for d in report.decisions)
    assert data.distinct("order_item", "order_id") == 40
    assert broken(data, "order_item", "order_id", "item_id") == {
        "does not start at 1": 0,
        "has a gap": 0,
        "repeats a number": 0,
    }


def test_the_parents_ids_are_taken_from_the_header(data: Data) -> None:
    """Other ids of the parent are the same on each of its lines."""
    lines = [
        column("txn_id", "integer"),
        column("acct_id", "integer"),
        column("line_nbr", "integer"),
    ]
    _ = data.run({"txn": TXN, "txn_dtl": lines})
    different = (
        "SELECT count(*) FROM raw.txn_dtl AS d JOIN raw.txn AS t USING (txn_id) "
        "WHERE d.acct_id IS DISTINCT FROM t.acct_id"
    )
    assert data.number(different) == 0


def test_without_a_base(data: Data) -> None:
    """The shape makes the parents: one for about each three lines."""
    lines = [
        column("txn_id", "integer"),
        column("line_nbr", "integer"),
        column("ext_amt", "decimal(12,2)"),
    ]
    report = data.run({"txn_dtl": lines})
    assert report.tables["s.txn_dtl"] == 100
    assert data.distinct("txn_dtl", "txn_id") == 34
    assert broken(data) == {"does not start at 1": 0, "has a gap": 0, "repeats a number": 0}
    assert "s.txn_dtl.txn_id: one for each parent (the table is a detail)" in {
        str(d) for d in report.decisions
    }


def test_parents_made_from_another_table(data: Data) -> None:
    """Parent ids that refer to a table are values of it."""
    lines = [
        column("txn_id", "integer", tests=(relationship("master", "master_id"),)),
        column("line_nbr", "integer"),
    ]
    _ = data.run({"master": [column("master_id", "integer")], "txn_dtl": lines})
    orphans = (
        "SELECT count(*) FROM raw.txn_dtl WHERE txn_id NOT IN (SELECT master_id FROM raw.master)"
    )
    assert data.number(orphans) == 0
    assert broken(data) == {"does not start at 1": 0, "has a gap": 0, "repeats a number": 0}


def test_lines_without_a_number(data: Data) -> None:
    """Without a line number, lines still belong to the parents, and each parent has one."""
    lines = [
        column("txn_id", "integer"),
        column("ext_amt", "decimal(12,2)"),
        column("memo", "varchar(20)"),
    ]
    report = data.run({"txn": TXN, "txn_dtl": lines}, counts=HUNDRED)
    assert report.tables["s.txn_dtl"] == 300
    assert data.distinct("txn_dtl", "txn_id") == 100
    assert any("lines of each txn_id (the table is a detail)" in str(d) for d in report.decisions)


def test_a_small_line_number(data: Data) -> None:
    """A number that holds few lines limits how many lines a parent has."""
    lines = [column("txn_id", "integer"), column("line_nbr", "tinyint")]
    _ = data.run({"txn": TXN, "txn_dtl": lines}, counts={"txn_dtl": 300})
    assert max(sizes(data)) <= 127
    assert broken(data) == {"does not start at 1": 0, "has a gap": 0, "repeats a number": 0}
    report = data.run({"txn": TXN, "txn_dtl": lines}, counts={"txn": 2, "txn_dtl": 300})
    assert report.tables["s.txn_dtl"] == 300
    assert any(
        d.rejected and "more lines of 2 parents than line_nbr holds" in str(d)
        for d in report.decisions
    )


CONFLICTS: list[Rule] = [
    ("txn_id", ("unique",), (), "it must be unique"),
    ("line_nbr", (accepts(1, 2),), (), "the values might not be among the accepted_values"),
    ("line_nbr", (), (check("line_nbr < 10"),), "a check constraint limits its values"),
]


@pytest.mark.parametrize("rule", CONFLICTS)
def test_conflicting_metadata(data: Data, rule: Rule) -> None:
    """A test that the shape cannot keep makes the table ordinary, and the test still holds."""
    name, tests, constraints, reason = rule
    lines = with_rules(DTL, name, tests=tests, constraints=constraints)
    report = data.run({"txn": TXN, "txn_dtl": lines}, counts=HUNDRED)
    assert any(d.rejected and reason in str(d) for d in report.decisions)
    assert any(
        d.rejected and d.conclusion.startswith("rows do not have the shape of a detail")
        for d in report.decisions
    )
    if name == "txn_id" and len(tests) > 0:
        assert data.has_unique_ids("txn_dtl", "txn_id", 300)


def test_a_unique_set_that_the_shape_keeps(data: Data) -> None:
    """The parent and the line number are unique together, as a test may say."""
    report = data.run(
        {"txn": TXN, "txn_dtl": DTL},
        counts=HUNDRED,
        constraints={"txn_dtl": [unique_set("txn_id", "line_nbr")]},
    )
    assert report.generators["s.txn_dtl.line_nbr"] == "detail"
    assert data.number("SELECT count(DISTINCT (txn_id, line_nbr)) FROM raw.txn_dtl") == 300


def test_no_column_names_the_parent(data: Data) -> None:
    """Without a base and without an id, nothing says which parent a line is of."""
    lines = [column("line_nbr", "integer"), column("memo", "varchar(20)")]
    report = data.run({"txn_dtl": lines})
    assert any(d.rejected and "no column identifies the parent" in str(d) for d in report.decisions)


def test_a_base_without_ids(data: Data) -> None:
    """A line cannot point at a parent without any id."""
    report = data.run({"txn": [column("memo", "varchar(20)")], "txn_dtl": DTL[1:]})
    assert report.tables["s.txn_dtl"] > 0


def test_a_decimal_counter(data: Data) -> None:
    """A counter of digits holds as many lines as it has digits for."""
    lines = [column("txn_id", "integer"), column("line_nbr", "decimal(2,0)")]
    report = data.run({"txn": TXN, "txn_dtl": lines}, counts={"txn": 3, "txn_dtl": 1000})
    assert report.tables["s.txn_dtl"] == 1000
    assert any(d.rejected and "line_nbr holds" in str(d) for d in report.decisions)


def test_a_count_of_rows_for_an_empty_base(data: Data) -> None:
    """Without any parent, there is no line to give them."""
    report = data.run({"txn": TXN, "txn_dtl": DTL}, rows=0, counts={"txn_dtl": 50})
    assert report.tables["s.txn_dtl"] == 50
    assert any(d.rejected and "no rows to be the parents" in str(d) for d in report.decisions)
