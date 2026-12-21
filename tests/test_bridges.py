"""Links between things: unique pairs, few partners for most, and every id from its home."""

import pytest

from tests.helpers import Data, Rule, Spec, check, column, relationship, unique_set, with_rules
from tests.test_lookups import accepts

ACCT: list[Spec] = [column("acct_id", "integer"), column("sts_cd", "varchar(4)")]
CUST: list[Spec] = [column("cust_id", "integer"), column("cust_nm", "varchar(20)")]
LINK: list[Spec] = [
    column("cust_id", "integer"),
    column("acct_id", "integer"),
    column("rel_typ_cd", "varchar(4)"),
    column("eff_dt", "date"),
    column("end_dt", "date"),
]


def orphans(data: Data, table: str, name: str, home: str, home_name: str) -> float:
    """Return how many rows of a table hold an id that its home does not have."""
    return data.number(
        f"SELECT count(*) FROM raw.{table} "  # ruff: ignore[suspicious-sql-string-construction]
        f"WHERE {name} NOT IN (SELECT {home_name} FROM raw.{home})"
    )


def partners(data: Data, table: str, left: str, right: str) -> dict[int, int]:
    """Return how many left ids have each count of partners."""
    sql = (
        f"SELECT n, count(*) FROM (SELECT count(*) AS n FROM raw.{table} GROUP BY {left}) "  # ruff: ignore[suspicious-sql-string-construction]
        "GROUP BY n ORDER BY n"
    )
    found: list[tuple[object, ...]] = data.conn.execute(sql).fetchall()
    return {int(str(r[0])): int(str(r[1])) for r in found}


def test_pairs_of_customers_and_accounts(data: Data) -> None:
    """Pairs are unique, from their homes, and most customers have one account."""
    report = data.run({"cust": CUST, "acct": ACCT, "cust_acct_xref": LINK})
    rows = report.tables["s.cust_acct_xref"]
    assert rows == 120
    assert report.generators["s.cust_acct_xref.cust_id"] == "bridge"
    assert data.number("SELECT count(DISTINCT (cust_id, acct_id)) FROM raw.cust_acct_xref") == rows
    assert orphans(data, "cust_acct_xref", "cust_id", "cust", "cust_id") == 0
    assert orphans(data, "cust_acct_xref", "acct_id", "acct", "acct_id") == 0
    found = partners(data, "cust_acct_xref", "cust_id", "acct_id")
    assert set(found) <= {1, 2, 3}
    assert found[1] > found.get(2, 0) > 0
    assert sum(found.values()) < 100
    assert data.number("SELECT count(*) FROM raw.cust_acct_xref WHERE end_dt < eff_dt") == 0
    assert data.distinct("cust_acct_xref", "rel_typ_cd") > 1


@pytest.mark.parametrize("suffix", ["xref", "map", "brdg", "rel", "assoc"])
def test_names_of_bridges(data: Data, suffix: str) -> None:
    """Each marker of a bridge makes one."""
    table = f"cust_acct_{suffix}"
    report = data.run({"cust": CUST, "acct": ACCT, table: LINK[:2]})
    assert report.generators[f"s.{table}.cust_id"] == "bridge"
    assert data.holds(f"SELECT count(DISTINCT (cust_id, acct_id)) = count(*) FROM raw.{table}")  # ruff: ignore[suspicious-sql-string-construction]


def test_self_bridge(data: Data) -> None:
    """An id is never paired with itself, and pairs are still unique."""
    link = [
        column("cust_id", "integer"),
        column("related_cust_id", "integer"),
        column("rel_typ_cd", "varchar(4)"),
    ]
    report = data.run({"cust": CUST, "cust_rel": link})
    rows = report.tables["s.cust_rel"]
    assert rows == 120
    assert data.number("SELECT count(*) FROM raw.cust_rel WHERE cust_id = related_cust_id") == 0
    assert (
        data.number("SELECT count(DISTINCT (cust_id, related_cust_id)) FROM raw.cust_rel") == rows
    )
    assert orphans(data, "cust_rel", "related_cust_id", "cust", "cust_id") == 0


def test_self_bridge_with_few_ids(data: Data) -> None:
    """Two ids can pair only with each other."""
    link = [column("cust_id", "integer"), column("related_cust_id", "integer")]
    report = data.run({"cust": CUST, "cust_rel": link}, counts={"cust": 2})
    assert report.tables["s.cust_rel"] == 2
    assert data.number("SELECT count(*) FROM raw.cust_rel WHERE cust_id = related_cust_id") == 0


def test_rows_that_the_user_asks_for(data: Data) -> None:
    """The count wins exactly, and not every id appears."""
    report = data.run(
        {"cust": CUST, "acct": ACCT, "cust_acct_xref": LINK}, counts={"cust_acct_xref": 50}
    )
    assert report.tables["s.cust_acct_xref"] == 50
    assert data.number("SELECT count(DISTINCT (cust_id, acct_id)) FROM raw.cust_acct_xref") == 50
    assert data.distinct("cust_acct_xref", "cust_id") < 50


def test_more_rows_than_pairs(data: Data) -> None:
    """Rows beyond the possible pairs make an ordinary table, and the report says why."""
    report = data.run(
        {"cust": CUST, "acct": ACCT, "cust_acct_xref": LINK},
        counts={"cust": 3, "acct": 2, "cust_acct_xref": 10},
    )
    assert report.tables["s.cust_acct_xref"] == 10
    assert any(d.rejected and "more than the 6 different pairs" in str(d) for d in report.decisions)


def test_all_pairs(data: Data) -> None:
    """Asking for every pair gives every pair."""
    _ = data.run(
        {"cust": CUST, "acct": ACCT, "cust_acct_xref": LINK},
        counts={"cust": 3, "acct": 2, "cust_acct_xref": 6},
    )
    assert data.number("SELECT count(DISTINCT (cust_id, acct_id)) FROM raw.cust_acct_xref") == 6


@pytest.mark.parametrize(("customers", "accounts"), [(0, 5), (5, 0), (1, 1), (1, 5)])
def test_tiny_homes(data: Data, customers: int, accounts: int) -> None:
    """Ids come from homes of any size, as far as the pairs go."""
    report = data.run(
        {"cust": CUST, "acct": ACCT, "cust_acct_xref": LINK},
        counts={"cust": customers, "acct": accounts},
    )
    assert report.tables["s.cust_acct_xref"] <= customers * accounts or customers * accounts == 0
    assert data.holds(
        "SELECT count(DISTINCT (cust_id, acct_id)) = count(*) FROM raw.cust_acct_xref"
    )


def test_three_ids(data: Data) -> None:
    """The first two ids pair up, and another id has its usual values."""
    link = [*LINK[:2], column("src_id", "integer")]
    report = data.run({"cust": CUST, "acct": ACCT, "cust_acct_xref": link})
    assert (
        data.number("SELECT count(DISTINCT (cust_id, acct_id)) FROM raw.cust_acct_xref")
        == report.tables["s.cust_acct_xref"]
    )


def test_ids_without_homes(data: Data) -> None:
    """The shape makes ids that have no table, about as many as the rows ask for."""
    report = data.run({"cust_acct_xref": LINK})
    rows = report.tables["s.cust_acct_xref"]
    assert rows == 100
    assert data.number("SELECT count(DISTINCT (cust_id, acct_id)) FROM raw.cust_acct_xref") == rows
    assert any("made for it" in str(d) for d in report.decisions)


def test_one_home(data: Data) -> None:
    """One id from its home, and the other one made."""
    _ = data.run({"cust": CUST, "cust_acct_xref": LINK[:2]})
    assert orphans(data, "cust_acct_xref", "cust_id", "cust", "cust_id") == 0
    assert data.holds(
        "SELECT count(DISTINCT (cust_id, acct_id)) = count(*) FROM raw.cust_acct_xref"
    )


def test_homes_found_through_relationships(data: Data) -> None:
    """A relationship test names the home of an id."""
    link = [
        column("left_id", "integer", tests=(relationship("cust", "cust_id"),)),
        column("right_id", "integer", tests=(relationship("acct", "acct_id"),)),
    ]
    _ = data.run({"cust": CUST, "acct": ACCT, "left_right_xref": link})
    assert orphans(data, "left_right_xref", "left_id", "cust", "cust_id") == 0
    assert orphans(data, "left_right_xref", "right_id", "acct", "acct_id") == 0


def test_upper_case_names(data: Data) -> None:
    """Names in any case mean the same."""
    cust = [column(str(c["name"]).upper(), str(c["data_type"])) for c, _ in CUST]
    acct = [column(str(c["name"]).upper(), str(c["data_type"])) for c, _ in ACCT]
    link = [column(str(c["name"]).upper(), str(c["data_type"])) for c, _ in LINK]
    _ = data.run({"CUST": cust, "ACCT": acct, "CUST_ACCT_XREF": link})
    assert data.holds(
        "SELECT count(DISTINCT (CUST_ID, ACCT_ID)) = count(*) FROM raw.CUST_ACCT_XREF"
    )
    assert orphans(data, "CUST_ACCT_XREF", "CUST_ID", "CUST", "CUST_ID") == 0


CONFLICTS: list[Rule] = [
    ("cust_id", ("unique",), (), "fewer than two ids that are not its own"),
    ("acct_id", (), (check("acct_id > 5"),), "a check constraint limits its values"),
]


@pytest.mark.parametrize("rule", CONFLICTS)
def test_conflicting_metadata(data: Data, rule: Rule) -> None:
    """A test that the shape cannot keep makes the table ordinary, and the test still holds."""
    name, tests, constraints, reason = rule
    link = with_rules(LINK, name, tests=tests, constraints=constraints)
    report = data.run({"cust": CUST, "acct": ACCT, "cust_acct_xref": link})
    assert any(d.rejected and reason in str(d) for d in report.decisions)
    if len(tests) > 0:
        assert data.has_unique_ids("cust_acct_xref", name, 100)


def test_codes_that_a_test_accepts(data: Data) -> None:
    """Codes of the relation are those that a test accepts."""
    link = [*LINK[:2], column("rel_typ_cd", "varchar(4)", tests=(accepts("OWN", "JNT"),))]
    _ = data.run({"cust": CUST, "acct": ACCT, "cust_acct_xref": link})
    assert data.distinct("cust_acct_xref", "rel_typ_cd") == 2


def test_a_unique_set_that_the_shape_keeps(data: Data) -> None:
    """The pair is unique, as a test may say."""
    report = data.run(
        {"cust": CUST, "acct": ACCT, "cust_acct_xref": LINK},
        constraints={"cust_acct_xref": [unique_set("cust_id", "acct_id")]},
    )
    assert report.generators["s.cust_acct_xref.cust_id"] == "bridge"


def test_a_pair_with_a_third_id_in_the_set(data: Data) -> None:
    """A set of three ids holds when the first two are unique."""
    link = [*LINK[:2], column("src_id", "integer")]
    report = data.run(
        {"cust": CUST, "acct": ACCT, "cust_acct_xref": link},
        constraints={"cust_acct_xref": [unique_set("cust_id", "acct_id", "src_id")]},
    )
    assert report.tables["s.cust_acct_xref"] > 0


@pytest.mark.parametrize("small", ["cust_id", "acct_id"])
def test_a_column_too_small_for_its_home(data: Data, small: str) -> None:
    """A column that cannot hold the ids of its home makes the table ordinary."""
    link = [column(n, "tinyint" if n == small else "integer") for n in ("cust_id", "acct_id")]
    report = data.run({"cust": CUST, "acct": ACCT, "cust_acct_xref": link})
    assert any(
        d.rejected and f"{small} may not hold the ids of" in str(d) for d in report.decisions
    )


@pytest.mark.parametrize("repeated", ["cust", "acct"])
def test_a_home_that_repeats_its_ids(data: Data, repeated: str) -> None:
    """Ids of a table that may hold an id twice make the bridge give way."""
    other = column("other_id", "integer")
    homes = {
        "cust": [column("cust_id", "integer", tests=(relationship("other", "other_id"),))],
        "acct": [column("acct_id", "integer", tests=(relationship("other", "other_id"),))],
    }
    tables = {"other": [other], "cust": CUST, "acct": ACCT, repeated: homes[repeated]}
    report = data.run({**tables, "cust_acct_xref": LINK})
    assert any(d.rejected and "may hold an id twice" in str(d) for d in report.decisions)
