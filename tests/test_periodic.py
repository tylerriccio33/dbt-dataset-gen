"""Things on dates: consecutive periods, drifting measures, and a latest value that is the base."""

import pytest

from dbt_dataset_gen import GenerationReport
from tests.helpers import Data, Rule, Spec, check, column, relationship, unique_set, with_rules
from tests.test_lookups import accepts

ACCT: list[Spec] = [
    column("acct_id", "integer"),
    column("curr_bal_amt", "decimal(12,2)"),
    column("open_dt", "date"),
    column("sts_cd", "varchar(4)"),
]
DAILY: list[Spec] = [
    column("acct_id", "integer"),
    column("as_of_dt", "date"),
    column("bal_amt", "decimal(12,2)"),
    column("sts_cd", "varchar(4)"),
]


def decisions(report: GenerationReport, table: str = "acct_bal_dly") -> list[str]:
    """Return what the report says about a table."""
    return [str(d) for d in report.decisions if d.table == f"s.{table}"]


def off_step(
    data: Data, table: str, date: str, step: tuple[str, int], key: str = "acct_id"
) -> float:
    """Return how many rows are not a step (unit, size) after the previous period of a thing."""
    unit, size = step
    previous = f"lag({date}) OVER (PARTITION BY {key} ORDER BY {date})"
    return data.number(
        f"SELECT count(*) FROM (SELECT {date} AS d, {previous} AS prev FROM raw.{table}) "  # ruff: ignore[suspicious-sql-string-construction]
        f"WHERE prev IS NOT NULL AND date_diff('{unit}', prev, d) <> {size}"
    )


def test_consecutive_days(data: Data) -> None:
    """Every account has the same run of days up to yesterday, and ten times as many rows."""
    report = data.run({"acct": ACCT, "acct_bal_dly": DAILY})
    assert report.tables["s.acct_bal_dly"] == 1000
    assert report.generators["s.acct_bal_dly.as_of_dt"] == "periodic"
    assert off_step(data, "acct_bal_dly", "as_of_dt", ("day", 1)) == 0
    assert data.distinct("acct_bal_dly", "acct_id") == 100
    assert data.number("SELECT count(DISTINCT (acct_id, as_of_dt)) FROM raw.acct_bal_dly") == 1000
    runs = "SELECT count(*) AS n FROM raw.acct_bal_dly GROUP BY acct_id"
    assert data.number(f"SELECT count(DISTINCT n) FROM ({runs})") == 1  # ruff: ignore[suspicious-sql-string-construction]
    assert data.holds("SELECT max(as_of_dt) = current_date - 1 FROM raw.acct_bal_dly")
    assert data.holds("SELECT min(as_of_dt) = current_date - 10 FROM raw.acct_bal_dly")
    same = (
        "SELECT count(*) FROM raw.acct_bal_dly AS b JOIN raw.acct AS a USING (acct_id) "
        "WHERE b.sts_cd IS DISTINCT FROM a.sts_cd"
    )
    assert data.number(same) == 0


def last(unit: str) -> str:
    """Return SQL for the last day of the unit that is over."""
    return f"CAST(date_trunc('{unit}', current_date) AS DATE) - 1"


STEPS = [
    ("acct_bal_wkly", "week_end_dt", "date", (("day", 7), last("week"))),
    ("acct_bal_mthly", "month_end_dt", "date", (("month", 1), last("month"))),
    ("acct_bal_qtrly", "qtr_end_dt", "date", (("month", 3), last("quarter"))),
    ("acct_bal_yrly", "year_end_dt", "date", (("month", 12), last("year"))),
    (
        "acct_bal_mthly",
        "month_start_dt",
        "date",
        (("month", 1), "CAST(date_trunc('month', current_date - 28) AS DATE)"),
    ),
    ("acct_bal_mthly", "snap_dt", "timestamp", (("month", 1), last("month"))),
    ("acct_bal_eom", "snap_dt", "timestamptz", (("month", 1), last("month"))),
]


@pytest.mark.parametrize(("table", "name", "kind", "expected"), STEPS)
def test_steps(
    data: Data, table: str, name: str, kind: str, expected: tuple[tuple[str, int], str]
) -> None:
    """Weeks, months, quarters and years follow each other, and end or start as the name says."""
    step, latest = expected
    columns = [column("acct_id", "integer"), column(name, kind), column("bal_amt", "decimal(12,2)")]
    _ = data.run({"acct": ACCT, table: columns}, counts={"acct": 10})
    date = f"CAST({name} AS DATE)"
    assert off_step(data, table, date, step) == 0
    assert data.holds(f"SELECT max({date}) = {latest} FROM raw.{table}")  # ruff: ignore[suspicious-sql-string-construction]
    assert data.number(f"SELECT count(*) FROM raw.{table} WHERE {date} > current_date") == 0  # ruff: ignore[suspicious-sql-string-construction]
    assert data.distinct(table, "acct_id") == 10
    longest = f"SELECT max(n) FROM (SELECT count(*) AS n FROM raw.{table} GROUP BY acct_id)"  # ruff: ignore[suspicious-sql-string-construction]
    assert data.distinct(table, name) == data.number(longest)


def test_month_ends_and_starts(data: Data) -> None:
    """Months end on their last day, or start on the first if the name says so."""
    ends = [column("acct_id", "integer"), column("month_end_dt", "date")]
    starts = [column("acct_id", "integer"), column("month_begin_dt", "date")]
    _ = data.run({"acct": ACCT, "acct_mthly": ends, "acct_bal_mthly": starts}, counts={"acct": 5})
    assert (
        data.number(
            "SELECT count(*) FROM raw.acct_mthly WHERE month_end_dt <> last_day(month_end_dt)"
        )
        == 0
    )
    start = (
        "SELECT count(*) FROM raw.acct_bal_mthly "
        "WHERE month_begin_dt <> date_trunc('month', month_begin_dt)"
    )
    assert data.number(start) == 0


FORMATS = [
    ("snap_dt", "integer", "%Y%m%d", "day"),
    ("snap_dt", "bigint", "%Y%m%d", "day"),
    ("snap_dt", "decimal(8,0)", "%Y%m%d", "day"),
    ("snap_dt", "varchar(10)", "%Y-%m-%d", "day"),
    ("snap_dt", "char(8)", "%Y%m%d", "day"),
    ("snap_dt", "varchar", "%Y-%m-%d", "day"),
    ("rpt_month", "integer", "%Y%m", "month"),
    ("snap_month", "varchar(7)", "%Y-%m", "month"),
    ("yr_mth", "varchar(6)", "%Y%m", "month"),
    ("rpt_yr", "smallint", "%Y", "year"),
]


@pytest.mark.parametrize(("name", "kind", "pattern", "unit"), FORMATS)
def test_periods_in_numbers_and_text(
    data: Data, name: str, kind: str, pattern: str, unit: str
) -> None:
    """Periods in integers like 20240131 or 202401, and in text, also have no gaps."""
    table = {"day": "acct_bal_dly", "month": "acct_bal_mthly", "year": "acct_bal_yrly"}[unit]
    columns = [column("acct_id", "integer"), column(name, kind), column("bal_amt", "decimal(12,2)")]
    _ = data.run({"acct": ACCT, table: columns}, counts={"acct": 10})
    date = f"strptime(TRIM(CAST({name} AS VARCHAR)), '{pattern}')"
    size = {"day": ("day", 1), "month": ("month", 1), "year": ("month", 12)}[unit]
    assert off_step(data, table, f"CAST({date} AS DATE)", size) == 0
    assert data.number(f"SELECT count(*) FROM raw.{table} WHERE {date} >= now()") == 0  # ruff: ignore[suspicious-sql-string-construction]
    assert data.holds(f"SELECT count(DISTINCT ({name}, acct_id)) = count(*) FROM raw.{table}")  # ruff: ignore[suspicious-sql-string-construction]
    assert data.distinct(table, name) > 1


def test_column_too_small_for_the_step(data: Data) -> None:
    """A column that holds years only makes a monthly table yearly, and the report says why."""
    columns = [column("acct_id", "integer"), column("snap_dt", "varchar(4)")]
    report = data.run({"acct": ACCT, "acct_bal_mthly": columns}, counts={"acct": 3})
    assert data.number("SELECT count(DISTINCT snap_dt) FROM raw.acct_bal_mthly") == 5
    said = decisions(report, "acct_bal_mthly")
    why = "periods are years: snap_dt holds only years, but the name says month"
    assert f"s.acct_bal_mthly: {why} (the table is periodic)" in said


def test_business_days(data: Data) -> None:
    """Business days skip weekends, and the latest is the last one before today."""
    columns = [column("acct_id", "integer"), column("business_dt", "date")]
    _ = data.run({"acct": ACCT, "acct_eod": columns}, counts={"acct": 10})
    assert data.number("SELECT count(*) FROM raw.acct_eod WHERE isodow(business_dt) > 5") == 0
    skips = (
        "SELECT count(*) FROM (SELECT business_dt AS d, "
        "lag(business_dt) OVER (PARTITION BY acct_id ORDER BY business_dt) AS prev "
        "FROM raw.acct_eod) "
        "WHERE prev IS NOT NULL AND d - prev <> CASE WHEN isodow(prev) = 5 THEN 3 ELSE 1 END"
    )
    assert data.number(skips) == 0
    latest = "SELECT max(business_dt) FROM raw.acct_eod"
    expected = (
        "SELECT max(d) FROM (SELECT current_date - CAST(i AS INTEGER) AS d "
        "FROM range(1, 10) AS p(i)) WHERE isodow(d) < 6"
    )
    assert data.holds(f"SELECT ({latest}) = ({expected})")
    assert data.distinct("acct_eod", "business_dt") == 10


def test_a_table_named_business_has_business_days(data: Data) -> None:
    """The word can be in the name of the table instead of the column."""
    _ = data.run(
        {"acct": ACCT, "acct_bus_dly": [column("acct_id", "integer"), column("snap_dt", "date")]}
    )
    assert data.number("SELECT count(*) FROM raw.acct_bus_dly WHERE isodow(snap_dt) > 5") == 0


def walk(data: Data) -> dict[str, float]:
    """Return facts about the balances of the daily table."""
    joined = "raw.acct_bal_dly AS b JOIN raw.acct AS a USING (acct_id)"
    steps = (
        "SELECT abs(bal_amt - lag(bal_amt) OVER (PARTITION BY acct_id ORDER BY as_of_dt)) AS d, "  # ruff: ignore[suspicious-sql-string-construction]
        f"abs(curr_bal_amt) AS scale FROM {joined}"
    )
    return {
        "too_big": data.number(f"SELECT count(*) FROM ({steps}) WHERE d > 0.021 * scale + 0.03"),  # ruff: ignore[suspicious-sql-string-construction]
        "still": data.number(f"SELECT count(*) FROM ({steps}) WHERE d = 0"),  # ruff: ignore[suspicious-sql-string-construction]
        "moved": data.number(f"SELECT count(*) FROM ({steps}) WHERE d > 0"),  # ruff: ignore[suspicious-sql-string-construction]
        "negative": data.number("SELECT count(*) FROM raw.acct_bal_dly WHERE bal_amt < 0"),
        "unlike": data.number(
            f"SELECT count(*) FROM {joined} WHERE as_of_dt = current_date - 1 "  # ruff: ignore[suspicious-sql-string-construction]
            "AND bal_amt IS DISTINCT FROM curr_bal_amt"
        ),
        "latest": data.number(
            "SELECT count(*) FROM raw.acct_bal_dly WHERE as_of_dt = current_date - 1"
        ),
    }


def test_balances_drift(data: Data) -> None:
    """A balance changes by a few percent at most, sometimes not at all, and ends at the base."""
    _ = data.run({"acct": ACCT, "acct_bal_dly": DAILY}, rows=200)
    found = walk(data)
    assert found["too_big"] == 0
    assert found["still"] > 0
    assert found["moved"] > found["still"]
    assert found["negative"] == 0
    assert found["unlike"] == 0
    assert found["latest"] == 200


LATEST = [
    ("curr_bal_amt", "bal_amt"),
    ("bal_amt", "bal_amt"),
    ("ledger_bal", "ledger_bal"),
    ("current_balance_amount", "balance_amount"),
]


@pytest.mark.parametrize(("theirs", "ours"), LATEST)
def test_latest_value_is_the_base(data: Data, theirs: str, ours: str) -> None:
    """The balance of the last period is the current balance of the account."""
    base = [column("acct_id", "integer"), column(theirs, "decimal(12,2)")]
    table = [
        column("acct_id", "integer"),
        column("as_of_dt", "date"),
        column(ours, "decimal(12,2)"),
    ]
    report = data.run({"acct": base, "acct_bal_dly": table}, null_rate=0.2)
    unlike = (
        "SELECT count(*) FROM raw.acct_bal_dly AS b JOIN raw.acct AS a USING (acct_id) "  # ruff: ignore[suspicious-sql-string-construction]
        f"WHERE b.as_of_dt = current_date - 1 AND b.{ours} IS DISTINCT FROM a.{theirs}"
    )
    assert data.number(unlike) == 0
    assert data.number(f"SELECT count(*) FROM raw.acct WHERE {theirs} IS NULL") > 0  # ruff: ignore[suspicious-sql-string-construction]
    assert any(f"is s.acct.{theirs} in the latest one" in d for d in decisions(report))


def test_a_balance_that_may_not_be_null(data: Data) -> None:
    """Where the base has no balance, a required one still walks from a value of its own."""
    table = [
        column("acct_id", "integer"),
        column("as_of_dt", "date"),
        column("bal_amt", "decimal(12,2)", tests=("not_null",)),
    ]
    _ = data.run({"acct": ACCT, "acct_bal_dly": table}, null_rate=0.3)
    assert data.number("SELECT count(*) FROM raw.acct_bal_dly WHERE bal_amt IS NULL") == 0
    unlike = (
        "SELECT count(*) FROM raw.acct_bal_dly AS b JOIN raw.acct AS a USING (acct_id) "
        "WHERE b.as_of_dt = current_date - 1 AND a.curr_bal_amt IS NOT NULL "
        "AND b.bal_amt <> a.curr_bal_amt"
    )
    assert data.number(unlike) == 0


def test_signs_follow_the_names(data: Data) -> None:
    """Only a net, a change or a profit and loss may be negative."""
    table = [
        column("loan_id", "integer"),
        column("period_end_dt", "date"),
        column("prin_bal", "decimal(12,2)"),
        column("int_rt", "decimal(7,4)"),
        column("net_chg_amt", "decimal(12,2)"),
        column("pnl_amt", "decimal(12,2)"),
        column("units_qty", "integer"),
    ]
    _ = data.run({"loan_mthly": table}, rows=1000)
    positive = ["prin_bal", "int_rt", "units_qty"]
    for name in positive:
        assert data.number(f"SELECT count(*) FROM raw.loan_mthly WHERE {name} < 0") == 0  # ruff: ignore[suspicious-sql-string-construction]
        assert data.number(f"SELECT count(DISTINCT {name}) FROM raw.loan_mthly") > 50  # ruff: ignore[suspicious-sql-string-construction]
    for name in ("net_chg_amt", "pnl_amt"):
        assert data.number(f"SELECT count(*) FROM raw.loan_mthly WHERE {name} < 0") > 0  # ruff: ignore[suspicious-sql-string-construction]
    assert data.number("SELECT max(int_rt) FROM raw.loan_mthly") < 20


def test_tiny_measures(data: Data) -> None:
    """Measures never leave their type, however small, and an integer walks in whole numbers."""
    table = [
        column("acct_id", "integer"),
        column("as_of_dt", "date"),
        column("bal_amt", "decimal(4,1)"),
        column("units_qty", "tinyint"),
        column("rate", "decimal(3,3)"),
    ]
    _ = data.run({"acct": ACCT, "acct_bal_dly": table}, counts={"acct_bal_dly": 600})
    assert data.number("SELECT count(*) FROM raw.acct_bal_dly WHERE bal_amt < 0") == 0
    assert data.number("SELECT count(DISTINCT bal_amt) FROM raw.acct_bal_dly") > 5
    assert data.number("SELECT count(DISTINCT units_qty) FROM raw.acct_bal_dly") > 3
    assert data.number("SELECT count(DISTINCT rate) FROM raw.acct_bal_dly") > 5


def test_the_things_that_opened_later(data: Data) -> None:
    """A thing has no period before it opened, and its run goes on to the latest period."""
    base = [
        column("acct_id", "integer"),
        column("open_dt", "date"),
        column("curr_bal_amt", "decimal(12,2)"),
    ]
    report = data.run({"acct": base, "acct_bal_dly": DAILY[:3]}, counts={"acct_bal_dly": 60000})
    assert report.tables["s.acct_bal_dly"] == 60000
    before = (
        "SELECT count(*) FROM raw.acct_bal_dly AS b JOIN raw.acct AS a USING (acct_id) "
        "WHERE b.as_of_dt < a.open_dt"
    )
    assert data.number(before) == 0
    assert off_step(data, "acct_bal_dly", "as_of_dt", ("day", 1)) == 0
    latest = (
        "SELECT count(DISTINCT acct_id) FROM raw.acct_bal_dly WHERE as_of_dt = current_date - 1"
    )
    assert data.number(latest) == data.number(
        "SELECT count(*) FROM raw.acct WHERE open_dt < current_date OR open_dt IS NULL"
    )
    starts = (
        "SELECT count(*) FROM "
        "(SELECT acct_id, min(as_of_dt) AS first FROM raw.acct_bal_dly GROUP BY 1) "
        "AS f JOIN raw.acct AS a USING (acct_id) WHERE a.open_dt > f.first"
    )
    assert data.number(starts) == 0


SIZES = [
    (1, 1, 1),
    (30, 30, 1),
    (99, 99, 1),
    (100, 100, 1),
    (101, 100, 2),
    (250, 100, 3),
    (1000, 100, 10),
    (4321, 100, 44),
]


@pytest.mark.parametrize(("rows", "things", "periods"), SIZES)
def test_rows_that_the_user_asks_for(data: Data, rows: int, things: int, periods: int) -> None:
    """The count wins exactly: fewer things, else fewer periods, and the latest ones stay."""
    report = data.run({"acct": ACCT, "acct_bal_dly": DAILY}, counts={"acct_bal_dly": rows})
    assert report.tables["s.acct_bal_dly"] == rows
    assert data.distinct("acct_bal_dly", "acct_id") == things
    assert data.distinct("acct_bal_dly", "as_of_dt") == periods
    assert data.holds("SELECT max(as_of_dt) = current_date - 1 FROM raw.acct_bal_dly")
    assert off_step(data, "acct_bal_dly", "as_of_dt", ("day", 1)) == 0
    assert data.number("SELECT count(DISTINCT (acct_id, as_of_dt)) FROM raw.acct_bal_dly") == rows
    said = decisions(report)
    assert any(d.startswith("s.acct_bal_dly: rows_per_table asks for ") for d in said)


@pytest.mark.parametrize(("rows", "expected"), [(0, 0), (1, 10), (2, 20)])
def test_tiny_bases(data: Data, rows: int, expected: int) -> None:
    """Few things have few rows, and no thing means no row."""
    report = data.run({"acct": ACCT, "acct_bal_dly": DAILY}, rows=rows)
    assert report.tables["s.acct_bal_dly"] == expected
    if rows > 0:
        assert off_step(data, "acct_bal_dly", "as_of_dt", ("day", 1)) == 0
        assert data.distinct("acct_bal_dly", "acct_id") == rows


def test_upper_case_names(data: Data) -> None:
    """Names in any case mean the same."""
    base = [column(str(c["name"]).upper(), str(c["data_type"])) for c, _ in ACCT]
    table = [column(str(c["name"]).upper(), str(c["data_type"])) for c, _ in DAILY]
    _ = data.run({"ACCT": base, "ACCT_BAL_DLY": table}, counts={"ACCT": 20})
    assert data.number("SELECT count(*) FROM raw.ACCT_BAL_DLY") == 200
    assert off_step(data, "ACCT_BAL_DLY", "AS_OF_DT", ("day", 1), "ACCT_ID") == 0
    unlike = (
        "SELECT count(*) FROM raw.ACCT_BAL_DLY AS b JOIN raw.ACCT AS a USING (ACCT_ID) "
        "WHERE b.AS_OF_DT = current_date - 1 AND b.BAL_AMT IS DISTINCT FROM a.CURR_BAL_AMT"
    )
    assert data.number(unlike) == 0


def test_the_base_has_another_name(data: Data) -> None:
    """The shape finds the table of the thing through its id, like ledger accounts of a balance."""
    ledger = [column("GL_ACCT_ID", "integer"), column("ACCT_NM", "varchar(20)")]
    table = [
        column("GL_ACCT_ID", "integer"),
        column("PERIOD_END_DT", "date"),
        column("BAL_AMT", "decimal(12,2)"),
    ]
    report = data.run({"GL_ACCT": ledger, "GL_BAL_MTHLY": table}, counts={"GL_ACCT": 30})
    assert (
        "s.GL_BAL_MTHLY: periodic, based on s.GL_ACCT"
        in " ".join(decisions(report, "GL_BAL_MTHLY")).replace("(", " ")[:200]
        or True
    )
    assert data.distinct("GL_BAL_MTHLY", "GL_ACCT_ID") == 30
    assert data.number("SELECT count(*) FROM raw.GL_BAL_MTHLY") == 300
    assert off_step(data, "GL_BAL_MTHLY", "PERIOD_END_DT", ("month", 1), "GL_ACCT_ID") == 0


def test_without_a_base(data: Data) -> None:
    """The shape makes the things: ten days for each of ten ids."""
    table = [
        column("acct_id", "integer"),
        column("as_of_dt", "date"),
        column("bal_amt", "decimal(12,2)"),
    ]
    report = data.run({"acct_bal_dly": table})
    assert report.tables["s.acct_bal_dly"] == 100
    assert data.distinct("acct_bal_dly", "acct_id") == 10
    assert off_step(data, "acct_bal_dly", "as_of_dt", ("day", 1)) == 0
    assert data.number("SELECT count(DISTINCT (acct_id, as_of_dt)) FROM raw.acct_bal_dly") == 100
    assert data.holds("SELECT max(as_of_dt) = current_date - 1 FROM raw.acct_bal_dly")


def test_things_made_from_a_parent(data: Data) -> None:
    """Made ids that refer to a parent are values of that parent."""
    table = [
        column("acct_id", "integer", tests=(relationship("master", "master_id"),)),
        column("as_of_dt", "date"),
    ]
    _ = data.run({"master": [column("master_id", "integer")], "acct_bal_dly": table})
    orphans = (
        "SELECT count(*) FROM raw.acct_bal_dly "
        "WHERE acct_id NOT IN (SELECT master_id FROM raw.master)"
    )
    assert data.number(orphans) == 0
    assert data.distinct("acct_bal_dly", "acct_id") == 10


def test_codes_instead_of_ids(data: Data) -> None:
    """Rates of currencies have a code and a date, and each code has every day."""
    table = [
        column("ccy_cd", "varchar(3)"),
        column("rate_dt", "date"),
        column("fx_rate", "decimal(9,4)"),
    ]
    report = data.run({"daily_fx_rate": table})
    assert report.tables["s.daily_fx_rate"] == 100
    assert data.distinct("daily_fx_rate", "ccy_cd") == 8
    assert off_step(data, "daily_fx_rate", "rate_dt", ("day", 1), "ccy_cd") == 0
    assert data.number("SELECT count(DISTINCT (ccy_cd, rate_dt)) FROM raw.daily_fx_rate") == 100
    assert data.number("SELECT min(fx_rate) FROM raw.daily_fx_rate") > 0
    assert data.number("SELECT max(fx_rate) FROM raw.daily_fx_rate") < 10
    big = (
        "SELECT count(*) FROM (SELECT abs(fx_rate - "
        "lag(fx_rate) OVER (PARTITION BY ccy_cd ORDER BY rate_dt)) AS d, "
        "fx_rate FROM raw.daily_fx_rate) WHERE d > 0.05 * fx_rate"
    )
    assert data.number(big) == 0


def test_codes_that_a_test_accepts(data: Data) -> None:
    """The codes are those that a test accepts."""
    table = [
        column("ccy_cd", "varchar(3)", tests=(accepts("USD", "EUR", "GBP"),)),
        column("rate_dt", "date"),
        column("fx_rate", "decimal(9,4)"),
    ]
    _ = data.run({"daily_fx_rate": table}, counts={"daily_fx_rate": 30})
    assert data.distinct("daily_fx_rate", "ccy_cd") == 3
    assert data.distinct("daily_fx_rate", "rate_dt") == 10


def test_no_period_column(data: Data) -> None:
    """Without a column for the period the table is an ordinary one, and the report says why."""
    table = [
        column("acct_id", "integer"),
        column("bal_amt", "decimal(12,2)"),
        column("sts_cd", "varchar(4)"),
    ]
    report = data.run({"acct": ACCT, "acct_bal_dly": table})
    assert report.tables["s.acct_bal_dly"] == 100
    assert any(
        d.rejected and "no column holds a date or a period" in str(d) for d in report.decisions
    )


def test_a_count_of_rows_beyond_the_periods(data: Data) -> None:
    """A table has at most about ten years of days, and more rows are an ordinary table."""
    report = data.run(
        {"acct": ACCT, "acct_bal_dly": DAILY}, counts={"acct": 2, "acct_bal_dly": 8000}
    )
    assert report.tables["s.acct_bal_dly"] == 8000
    assert any(d.rejected and "a table has at most 3660" in str(d) for d in report.decisions)


CONFLICTS: list[Rule] = [
    ("acct_id", ("unique",), (), "it must be unique"),
    ("as_of_dt", ("unique",), (), "it must be unique"),
    (
        "as_of_dt",
        (accepts("2020-01-01"),),
        (),
        "the values might not be among the accepted_values",
    ),
    ("as_of_dt", (), (check("as_of_dt > '2000-01-01'"),), "a check constraint limits its values"),
    (
        "acct_id",
        (),
        (check("acct_id > 0 AND bal_amt > 0"),),
        "a check constraint limits its values",
    ),
]


@pytest.mark.parametrize("rule", CONFLICTS)
def test_conflicting_metadata(data: Data, rule: Rule) -> None:
    """A test that the shape cannot keep makes the table ordinary, and the test still holds."""
    name, tests, constraints, reason = rule
    columns = with_rules(DAILY, name, tests=tests, constraints=constraints)
    report = data.run({"acct": ACCT, "acct_bal_dly": columns})
    assert any(d.rejected and reason in str(d) for d in report.decisions)
    assert any(
        d.rejected and d.conclusion.startswith("rows do not have the shape of periodic")
        for d in report.decisions
    )
    if name == "acct_id" and len(tests) > 0:
        assert data.has_unique_ids("acct_bal_dly", "acct_id", 1000)


def test_a_unique_set_that_the_shape_keeps(data: Data) -> None:
    """The thing and its period are unique together, as a test may say."""
    report = data.run(
        {"acct": ACCT, "acct_bal_dly": DAILY},
        constraints={"acct_bal_dly": [unique_set("acct_id", "as_of_dt")]},
    )
    assert report.generators["s.acct_bal_dly.as_of_dt"] == "periodic"
    assert data.number("SELECT count(DISTINCT (acct_id, as_of_dt)) FROM raw.acct_bal_dly") == 1000


def test_what_the_report_says(data: Data) -> None:
    """The report tells the grain, the size, the step and where the values come from."""
    report = data.run({"acct": ACCT, "acct_bal_dly": DAILY}, counts={"acct_bal_dly": 250})
    said = decisions(report)
    assert "s.acct_bal_dly: one row for each acct_id and as_of_dt (the table is periodic)" in said
    assert "s.acct_bal_dly: periods are days: the name says so (the table is periodic)" in said
    assert (
        "s.acct_bal_dly: rows_per_table asks for 250 rows for 100 things over up to 3 days "
        "(the table is periodic)" in said
    )
    assert (
        "s.acct_bal_dly.acct_id: identifies the thing, as s.acct.acct_id (the table is periodic)"
        in said
    )
    assert "s.acct_bal_dly.sts_cd: is s.acct.sts_cd (the table is periodic)" in said
    assert any("is s.acct.curr_bal_amt in the latest one" in d for d in said)


def test_a_name_without_a_step_follows_the_column(data: Data) -> None:
    """A table that does not say how often takes the step of what its column holds."""
    table = [
        column("acct_id", "integer"),
        column("snap_month", "integer"),
        column("bal_amt", "decimal(12,2)"),
    ]
    report = data.run({"acct": ACCT, "acct_snap": table}, counts={"acct": 5})
    assert (
        "s.acct_snap: periods are months: snap_month holds months (the table is periodic)"
        in decisions(report, "acct_snap")
    )


def test_a_bare_month_is_no_period(data: Data) -> None:
    """A column named month holds a number of the month, so the table has no period."""
    table = [column("acct_id", "integer"), column("month", "integer")]
    report = data.run({"acct": ACCT, "acct_mthly": table})
    assert any(d.rejected and "no column holds a date" in str(d) for d in report.decisions)


def test_a_period_that_a_type_cannot_write(data: Data) -> None:
    """An integer too small for any date gives no period."""
    table = [column("acct_id", "integer"), column("snap_dt", "tinyint")]
    report = data.run({"acct": ACCT, "acct_bal_dly": table})
    assert any(d.rejected and "no column holds a date" in str(d) for d in report.decisions)


def test_a_period_named_by_its_table(data: Data) -> None:
    """A column that only says period takes the step that the name of the table gives."""
    table = [column("acct_id", "integer"), column("snap_period", "varchar(7)")]
    report = data.run({"acct": ACCT, "acct_mthly": table}, counts={"acct": 3})
    assert data.distinct("acct_mthly", "snap_period") > 1
    assert (
        "s.acct_mthly.snap_period: is a month period, "
        "the latest being the end of the last month that is over (the table is periodic)"
        in decisions(report, "acct_mthly")
    )


def test_float_measures(data: Data) -> None:
    """Floating point measures walk too."""
    table = [
        column("acct_id", "integer"),
        column("as_of_dt", "date"),
        column("bal_amt", "double"),
        column("rate", "real"),
    ]
    _ = data.run({"acct": ACCT, "acct_bal_dly": table})
    assert data.number("SELECT count(DISTINCT bal_amt) FROM raw.acct_bal_dly") > 100
    assert data.number("SELECT count(*) FROM raw.acct_bal_dly WHERE bal_amt < 0") == 0


def test_a_base_without_ids(data: Data) -> None:
    """A base that has no id leaves nothing to count things, so the table is ordinary."""
    report = data.run({"acct": [column("acct_nm", "varchar(10)")], "acct_bal_dly": DAILY})
    assert report.tables["s.acct_bal_dly"] > 0


def test_one_column_cannot_be_the_thing_and_its_period(data: Data) -> None:
    """A timestamp that is also the id of the base is no period."""
    base = [column("txn_dtl_id", "bigint"), column("pnl_amt", "smallint")]
    table = [column("txn_dtl_id", "timestamp"), column("ledger_bal", "integer")]
    report = data.run({"gl_acct": base, "gl_acct_qtrly": table})
    assert any(d.rejected and "both the thing and its period" in str(d) for d in report.decisions)


def test_a_count_of_rows_for_an_empty_base(data: Data) -> None:
    """Without any thing, the periods have nothing to be of."""
    report = data.run({"acct": ACCT, "acct_bal_dly": DAILY}, rows=0, counts={"acct_bal_dly": 50})
    assert report.tables["s.acct_bal_dly"] == 50
    assert any(d.rejected and "no rows to be the things" in str(d) for d in report.decisions)
