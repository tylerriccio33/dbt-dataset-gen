"""An aggregate has one row for each group of its detail, with the totals of the group."""

import pytest

from tests.helpers import Data, Rule, Spec, column, with_rules

TXN: list[Spec] = [
    column("txn_id", "integer"),
    column("acct_id", "integer"),
    column("txn_dt", "date"),
    column("txn_amt", "decimal(12,2)"),
]
SMRY: list[Spec] = [
    column("acct_id", "integer"),
    column("txn_month", "date"),
    column("nbr_of_txn", "integer"),
    column("tot_amt", "decimal(14,2)"),
    column("avg_amt", "decimal(12,2)"),
    column("min_amt", "decimal(12,2)"),
    column("max_amt", "decimal(12,2)"),
    column("last_txn_dt", "date"),
    column("first_txn_dt", "date"),
]
# Three accounts share 500 transactions, so some month of an account surely holds several.
FEW_ACCOUNTS: list[Spec] = [
    column("acct_id", "integer", meta={"min": 1, "max": 3}) if c[0]["name"] == "acct_id" else c
    for c in TXN
]
# What each column of the aggregate holds, from the rows of one group.
GROUP = """
    SELECT acct_id, CAST(date_trunc('month', txn_dt) AS DATE) AS m,
           count(*) AS c, sum(txn_amt) AS s, avg(txn_amt) AS a,
           min(txn_amt) AS lo, max(txn_amt) AS hi, max(txn_dt) AS last, min(txn_dt) AS first
    FROM raw.txn WHERE acct_id IS NOT NULL AND txn_dt IS NOT NULL GROUP BY 1, 2
"""


def groups(data: Data, table: str = "txn_smry") -> float:
    """Return how many groups of the detail and rows of the aggregate disagree, in any column."""
    return data.number(
        f"SELECT count(*) FROM ({GROUP}) AS g FULL JOIN raw.{table} AS s "  # ruff: ignore[suspicious-sql-string-construction]
        "ON g.acct_id = s.acct_id AND g.m = s.txn_month WHERE g.c IS DISTINCT FROM s.nbr_of_txn "
        "OR g.s IS DISTINCT FROM s.tot_amt "
        "OR CAST(g.a AS DECIMAL(12,2)) IS DISTINCT FROM s.avg_amt "
        "OR g.lo IS DISTINCT FROM s.min_amt OR g.hi IS DISTINCT FROM s.max_amt "
        "OR g.last IS DISTINCT FROM s.last_txn_dt OR g.first IS DISTINCT FROM s.first_txn_dt"
    )


def test_totals_are_those_of_the_detail(data: Data) -> None:
    """Counts, sums, averages, extremes and dates are exactly those of a GROUP BY."""
    report = data.run({"txn": FEW_ACCOUNTS, "txn_smry": SMRY})
    assert report.tables["s.txn"] == 500
    assert data.number(f"SELECT count(*) FROM ({GROUP})") == report.tables["s.txn_smry"] > 100  # ruff: ignore[suspicious-sql-string-construction]
    assert groups(data) == 0
    assert data.number("SELECT max(nbr_of_txn) FROM raw.txn_smry") > 1
    assert report.generators["s.txn_smry.tot_amt"] == "total"
    assert any(
        str(d) == "s.txn_smry.tot_amt: is the sum of s.txn.txn_amt in the group "
        "(the table is an aggregate)"
        for d in report.decisions
    )
    assert data.distinct("txn_smry", "acct_id") <= data.distinct("txn", "acct_id")


def test_a_total_that_shares_the_name_of_the_detail(data: Data) -> None:
    """`txn_amt` in both tables is a sum, and so is `sum_amt` or `total_amt`."""
    smry = [
        column("acct_id", "integer"),
        column("txn_amt", "decimal(14,2)"),
        column("sum_amt", "decimal(14,2)"),
        column("total_amt", "decimal(14,2)"),
    ]
    _ = data.run({"txn": TXN, "txn_smry": smry})
    same = (
        "SELECT count(*) FROM (SELECT acct_id, sum(txn_amt) AS s FROM raw.txn GROUP BY 1) AS g "
        "JOIN raw.txn_smry AS s USING (acct_id) WHERE g.s IS DISTINCT FROM s.txn_amt "
        "OR g.s IS DISTINCT FROM s.sum_amt OR g.s IS DISTINCT FROM s.total_amt"
    )
    assert data.number(same) == 0
    assert data.number("SELECT count(*) FROM raw.txn_smry") == data.distinct("txn", "acct_id")


PERIODS = [
    ("txn_month", "date", "CAST(date_trunc('month', txn_dt) AS DATE)"),
    ("month_end_dt", "date", "last_day(txn_dt)"),
    ("txn_week", "date", "CAST(date_trunc('week', txn_dt) AS DATE)"),
    ("week_end_dt", "date", "CAST(date_trunc('week', txn_dt) AS DATE) + 6"),
    ("txn_year", "date", "CAST(date_trunc('year', txn_dt) AS DATE)"),
    ("qtr_end_dt", "date", "CAST(date_trunc('quarter', txn_dt) + to_months(3) AS DATE) - 1"),
    ("as_of_dt", "date", "txn_dt"),
    ("yr_mth", "integer", "CAST(strftime(txn_dt, '%Y%m') AS INTEGER)"),
    ("txn_month", "varchar", "strftime(txn_dt, '%Y-%m')"),
    ("txn_month", "timestamp", "CAST(date_trunc('month', txn_dt) AS TIMESTAMP)"),
]


@pytest.mark.parametrize(("name", "data_type", "expected"), PERIODS)
def test_periods_group_by_their_grain(data: Data, name: str, data_type: str, expected: str) -> None:
    """A month, a week, a quarter or a year of the date of the detail, as its column writes it."""
    smry = [column("acct_id", "integer"), column(name, data_type), column("txn_cnt", "integer")]
    _ = data.run({"txn": TXN, "txn_smry": smry})
    wanted = (
        f"SELECT acct_id, {expected} AS p, count(*) AS c FROM raw.txn "  # ruff: ignore[suspicious-sql-string-construction]
        "WHERE acct_id IS NOT NULL AND txn_dt IS NOT NULL GROUP BY 1, 2"
    )
    both = (
        f"({wanted}) AS g FULL JOIN raw.txn_smry AS s ON g.acct_id = s.acct_id AND g.p = s.{name}"
    )
    assert data.number(f"SELECT count(*) FROM {both} WHERE g.c IS DISTINCT FROM s.txn_cnt") == 0  # ruff: ignore[suspicious-sql-string-construction]
    assert data.number("SELECT count(*) FROM raw.txn_smry") > 0


def test_codes_and_dates_that_both_tables_have_are_groups(data: Data) -> None:
    """A code and a day that the aggregate shares with its detail are the groups, not totals."""
    txn = [*TXN, column("txn_cd", "varchar(4)")]
    smry = [
        column("txn_cd", "varchar(4)"),
        column("txn_dt", "date"),
        column("txn_cnt", "integer"),
        column("pct_chg", "double"),
    ]
    report = data.run({"txn": txn, "txn_smry": smry})
    wanted = (
        "SELECT count(*) FROM (SELECT txn_cd, txn_dt, count(*) AS c FROM raw.txn "
        "WHERE txn_cd IS NOT NULL AND txn_dt IS NOT NULL GROUP BY 1, 2) AS g FULL JOIN "
        "raw.txn_smry AS s USING (txn_cd, txn_dt) WHERE g.c IS DISTINCT FROM s.txn_cnt"
    )
    assert data.number(wanted) == 0
    assert report.generators["s.txn_smry.txn_cd"] == "total"
    assert report.generators["s.txn_smry.pct_chg"] != "total"


def test_groups_without_rows_do_not_appear(data: Data) -> None:
    """Accounts that no row of the detail has get no row, and a count of rows still matches."""
    report = data.run(
        {"acct": [column("acct_id", "integer")], "txn": TXN, "txn_smry": SMRY}, counts={"txn": 3}
    )
    assert report.tables["s.txn_smry"] <= 3
    assert report.tables["s.txn_smry"] == data.number(f"SELECT count(*) FROM ({GROUP})")  # ruff: ignore[suspicious-sql-string-construction]
    assert groups(data) == 0


def test_no_rows_in_the_detail(data: Data) -> None:
    """Without rows to add up, the aggregate is empty."""
    report = data.run({"txn": TXN, "txn_smry": SMRY}, counts={"txn": 0})
    assert report.tables["s.txn_smry"] == 0


def upper(specs: list[Spec]) -> list[Spec]:
    """Return the same columns with upper case names."""
    return [column(str(c["name"]).upper(), str(c["data_type"])) for c, _ in specs]


def test_upper_case_names(data: Data) -> None:
    """Names in any case mean the same."""
    _ = data.run({"TXN": upper(TXN), "TXN_SMRY": upper(SMRY)})
    assert groups(data, "TXN_SMRY") == 0
    assert data.number("SELECT count(*) FROM raw.TXN_SMRY") > 0


def test_a_base_that_no_name_tells(data: Data) -> None:
    """The table with the most rows that has the ids is the detail of the aggregate."""
    sale = [column("store_id", "integer"), column("sale_amt", "decimal(12,2)")]
    visit = [column("store_id", "integer"), column("visit_dt", "date")]
    rollup = [
        column("store_id", "integer"),
        column("sale_cnt", "integer"),
        column("sale_amt", "decimal(14,2)"),
    ]
    report = data.run(
        {"pos_sale": sale, "visit": visit, "store_rollup": rollup},
        counts={"pos_sale": 300, "visit": 50},
    )
    assert any(
        str(d).startswith("s.store_rollup: aggregate, based on s.pos_sale")
        for d in report.decisions
    )
    same = (
        "SELECT count(*) FROM (SELECT store_id, count(*) AS c, sum(sale_amt) AS s "
        "FROM raw.pos_sale GROUP BY 1) AS g FULL JOIN raw.store_rollup AS r USING (store_id) "
        "WHERE g.c IS DISTINCT FROM r.sale_cnt OR g.s IS DISTINCT FROM r.sale_amt"
    )
    assert data.number(same) == 0


def test_no_base_at_all(data: Data) -> None:
    """Nothing to add up: the table keeps its usual values, and the report says why."""
    report = data.run(
        {"agg_sales": [column("region_cd", "varchar"), column("total_amt", "double")]}
    )
    assert report.tables["s.agg_sales"] == 100
    assert any(d.rejected and "its base is not selected" in str(d) for d in report.decisions)


def test_a_period_needs_a_date(data: Data) -> None:
    """A month cannot come from a detail without dates, so the table is ordinary, but as large."""
    txn = [column("txn_id", "integer"), column("acct_id", "integer")]
    report = data.run({"txn": txn, "txn_smry": SMRY[:3]})
    assert any(
        d.rejected and "s.txn has no date to group by txn_month" in str(d) for d in report.decisions
    )
    assert report.tables["s.txn_smry"] == data.number("SELECT count(*) FROM raw.txn_smry") == 500


def test_nothing_to_group_by(data: Data) -> None:
    """Totals with no id, code or period in common with the detail have no groups."""
    report = data.run({"txn": TXN, "txn_smry": [column("txn_cnt", "integer")]})
    assert any(
        d.rejected and "shares no id, code or period with s.txn" in str(d) for d in report.decisions
    )


def test_rows_per_table_wins(data: Data) -> None:
    """A number of rows that the user asks for cannot be met by counting groups."""
    report = data.run({"txn": TXN, "txn_smry": SMRY}, counts={"txn_smry": 7})
    assert report.tables["s.txn_smry"] == 7
    assert any(d.rejected and "rows_per_table decides its rows" in str(d) for d in report.decisions)


@pytest.mark.parametrize("data_type", ["integer", "decimal(10,0)", "double", "bigint"])
def test_a_count_that_always_fits_is_kept(data: Data, data_type: str) -> None:
    """A count in a type that holds every count may be NOT NULL, and still is the count."""
    smry = with_rules(
        [column("acct_id", "integer"), column("txn_cnt", data_type)], "txn_cnt", tests=("not_null",)
    )
    report = data.run({"txn": TXN, "txn_smry": smry})
    assert report.generators["s.txn_smry.txn_cnt"] == "total"
    same = (
        "SELECT count(*) FROM (SELECT acct_id, count(*) AS c FROM raw.txn GROUP BY 1) AS g "
        "JOIN raw.txn_smry AS s USING (acct_id) WHERE g.c <> s.txn_cnt"
    )
    assert data.number(same) == 0


CONFLICTS: list[Rule] = [
    ("txn_cnt", ("not_null",), (), "it may not be NULL"),
    ("tot_amt", ("not_null",), (), "it may not be NULL"),
]


@pytest.mark.parametrize("rule", CONFLICTS)
def test_totals_that_may_be_null_give_way_to_not_null(data: Data, rule: Rule) -> None:
    """A count that may overflow, or a sum of nothing, cannot honour NOT NULL."""
    name, tests, constraints, reason = rule
    smry = with_rules(
        [
            column("acct_id", "integer"),
            column("txn_cnt", "tinyint"),
            column("tot_amt", "decimal(14,2)"),
        ],
        name,
        tests=tests,
        constraints=constraints,
    )
    report = data.run({"txn": TXN, "txn_smry": smry}, rows=300)
    assert any(d.rejected and d.subject == name and reason in str(d) for d in report.decisions)
    assert data.number(f"SELECT count({name}) - count(*) FROM raw.txn_smry") == 0  # ruff: ignore[suspicious-sql-string-construction]


def test_unmatched_totals_keep_their_usual_values(data: Data) -> None:
    """A total of something that the detail lacks is an ordinary column."""
    smry = [
        column("acct_id", "integer"),
        column("avg_fee", "decimal(10,2)"),
        column("last_login_dt", "date"),
        column("active_flag", "varchar(1)"),
    ]
    report = data.run({"txn": TXN, "txn_smry": smry})
    assert report.generators["s.txn_smry.avg_fee"] != "total"
    assert report.generators["s.txn_smry.last_login_dt"] != "total"
    assert report.generators["s.txn_smry.active_flag"] != "total"
    assert report.generators["s.txn_smry.acct_id"] == "total"


def test_the_events_that_the_totals_name_are_the_base(data: Data) -> None:
    """`acct_txn_smry` groups by account and counts transactions, so `txn` is its base."""
    acct = [column("acct_id", "bigint"), column("open_dt", "date")]
    smry = [
        column("acct_id", "bigint"),
        column("txn_month", "date"),
        column("txn_cnt", "integer"),
        column("tot_txn_amt", "decimal(18,2)"),
        column("last_txn_dt", "date"),
    ]
    report = data.run({"acct": acct, "txn": TXN, "acct_txn_smry": smry})
    based = [str(d) for d in report.decisions if "aggregate, based on" in str(d)]
    assert len(based) == 1
    assert based[0].startswith("s.acct_txn_smry: aggregate, based on s.txn")
    same = (
        "SELECT count(*) FROM (SELECT acct_id, CAST(date_trunc('month', txn_dt) AS DATE) AS m, "
        "count(*) AS c, sum(txn_amt) AS s, max(txn_dt) AS d FROM raw.txn "
        "WHERE acct_id IS NOT NULL AND txn_dt IS NOT NULL GROUP BY 1, 2) AS g FULL JOIN "
        "raw.acct_txn_smry AS a ON g.acct_id = a.acct_id AND g.m = a.txn_month "
        "WHERE g.c IS DISTINCT FROM a.txn_cnt OR g.s IS DISTINCT FROM a.tot_txn_amt "
        "OR g.d IS DISTINCT FROM a.last_txn_dt"
    )
    assert data.number(same) == 0
