"""Versions of things: each id has some, they follow each other, and the latest is the base."""

from datetime import date, timedelta
from itertools import starmap
from typing import TYPE_CHECKING

import pytest

from dbt_dataset_gen import GenerationReport
from dbt_dataset_gen.shapes import timeline
from tests.helpers import Data, Spec, check, column, relationship, unique_set
from tests.history_checks import History, broken
from tests.test_lookups import accepts, orphans

if TYPE_CHECKING:
    from collections.abc import Mapping

ACCT: list[Spec] = [
    column("acct_id", "integer"),
    column("sts_cd", "varchar(4)"),
    column("bal_amt", "decimal(12,2)"),
    column("open_dt", "date"),
    column("branch_nm", "varchar(30)"),
]
SET = {"acct_hist": [unique_set("acct_id", "eff_dt")]}


def hist(kind: str = "date", *extra: Spec) -> list[Spec]:
    """Return an account history with every kind of column that a version has."""
    return [
        *ACCT,
        column("eff_dt", kind),
        column("end_dt", kind),
        column("curr_ind", "char(1)"),
        column("ver_no", "integer"),
        column("acct_hist_id", "integer"),
        column("load_ts", "timestamp"),
        *extra,
    ]


def problems(data: Data, found: History) -> dict[str, int]:
    """Return the promises that a history breaks, with how often."""
    return {name: n for name, n in broken(data.conn, found).items() if n > 0}


def per_id(data: Data, table: str = "acct_hist", key: str = "acct_id") -> list[int]:
    """Return how many versions each id has, sorted."""
    sql = f"SELECT count(*) FROM raw.{table} GROUP BY {key} ORDER BY 1"  # ruff: ignore[suspicious-sql-string-construction]
    found: list[tuple[object, ...]] = data.conn.execute(sql).fetchall()
    return [int(str(r[0])) for r in found]


def rejected(report: GenerationReport) -> list[str]:
    """Return the guesses that the report turned down."""
    return [str(d) for d in report.decisions if d.rejected]


@pytest.mark.parametrize("kind", ["date", "timestamp"])
def test_versions_of_each_account(data: Data, kind: str) -> None:
    """Ranges follow each other, one row is current, and the last version is the account."""
    report = data.run({"acct": ACCT, "acct_hist": hist(kind)}, constraints=SET)
    assert problems(data, History(loads=("load_ts",), ends_on_day=kind == "date")) == {}
    assert report.tables["s.acct_hist"] == 300
    sizes = per_id(data)
    assert len(sizes) == 100
    assert min(sizes) == 1
    assert 3 <= max(sizes) <= 12
    assert len(set(sizes)) > 3
    assert report.generators["s.acct_hist.eff_dt"] == "history"
    assert data.has_unique_ids("acct_hist", "acct_hist_id", 300)


def test_earlier_versions_differ_in_what_may_change(data: Data) -> None:
    """Ids and dates of birth stay, and every earlier version differs from the account."""
    _ = data.run({"acct": ACCT, "acct_hist": hist()})
    moving = "SELECT acct_id FROM raw.acct_hist GROUP BY 1 HAVING count(DISTINCT open_dt) > 1"
    assert data.number(f"SELECT count(*) FROM ({moving})") == 0  # ruff: ignore[suspicious-sql-string-construction]
    same = (
        "SELECT count(*) FROM raw.acct_hist AS h JOIN raw.acct AS a USING (acct_id) "
        "WHERE h.ver_no < (SELECT max(ver_no) FROM raw.acct_hist AS m WHERE m.acct_id = h.acct_id) "
        "AND h.sts_cd IS NOT DISTINCT FROM a.sts_cd AND h.bal_amt IS NOT DISTINCT FROM a.bal_amt "
        "AND h.branch_nm IS NOT DISTINCT FROM a.branch_nm"
    )
    assert data.number(same) == 0
    assert data.number("SELECT count(*) FROM raw.acct_hist WHERE ver_no > 1") > 100


def test_upper_case_names(data: Data) -> None:
    """Names in any case mean the same."""
    base = [column(str(c["name"]).upper(), str(c["data_type"])) for c, _ in ACCT]
    versions = list(starmap(column, (("EFF_DT", "date"), ("END_DT", "date"))))
    versions += [column("CURR_IND", "varchar(1)"), column("VER_NO", "integer")]
    _ = data.run({"ACCT": base, "ACCT_HIST": [*base, *versions]})
    found = History(
        "ACCT_HIST",
        "ACCT",
        "ACCT_ID",
        "EFF_DT",
        "END_DT",
        "CURR_IND",
        "VER_NO",
        open_date="OPEN_DT",
    )
    assert problems(data, found) == {}


def test_without_a_base(data: Data) -> None:
    """The history makes its own things: about three versions each, the last one current."""
    report = data.run({"acct_hist": hist()}, constraints=SET)
    found = History(base=None, loads=("load_ts",))
    assert problems(data, found) == {}
    sizes = per_id(data)
    assert len(sizes) == 34
    assert len(set(sizes)) > 1
    assert report.tables["s.acct_hist"] == 100
    assert "s.acct_hist.acct_id: one for each thing (the table is a history)" in {
        str(d) for d in report.decisions
    }


@pytest.mark.parametrize(("rows", "ids"), [(40, 40), (100, 100), (101, 100), (777, 100), (1, 1)])
def test_rows_that_the_user_asks_for(data: Data, rows: int, ids: int) -> None:
    """The count wins exactly, spread over as many ids as fit."""
    report = data.run({"acct": ACCT, "acct_hist": hist()}, counts={"acct_hist": rows})
    assert report.tables["s.acct_hist"] == rows
    assert len(per_id(data)) == ids
    found = History(loads=("load_ts",))
    lost = 100 - rows
    wanted = {} if rows >= 100 else {"thing without version": lost, "base not in last": lost}
    assert problems(data, found) == wanted


@pytest.mark.parametrize(("rows", "expected"), [(0, 0), (1, 3), (2, 6)])
def test_tiny_bases(data: Data, rows: int, expected: int) -> None:
    """Few things have few versions, and no thing means no version."""
    report = data.run({"acct": ACCT, "acct_hist": hist()}, rows=rows)
    assert report.tables["s.acct_hist"] == expected
    if rows > 0:
        assert problems(data, History(loads=("load_ts",))) == {}


def test_history_alone_with_few_rows(data: Data) -> None:
    """Without a base, one row is one version of one thing."""
    for rows in (0, 1, 2, 4):
        report = data.run({"acct_hist": hist()}, rows=rows)
        assert report.tables["s.acct_hist"] == rows
        if rows > 0:
            assert problems(data, History(base=None, loads=("load_ts",))) == {}


def test_declared_tests_hold(data: Data) -> None:
    """A required end is forever, flags come from the accepted values, and ids refer to the base."""
    columns = [
        column("acct_id", "integer", tests=(relationship("acct", "acct_id"),)),
        column("eff_dt", "date", tests=("not_null",)),
        column("end_dt", "date", tests=("not_null",)),
        column("curr_ind", "varchar(5)", tests=(accepts("true", "false"),)),
        column("ver_no", "tinyint"),
        column("acct_hist_id", "bigint", tests=("unique", "not_null")),
    ]
    report = data.run({"acct": ACCT, "acct_hist": columns}, constraints=SET)
    assert problems(data, History(yes="'true'")) == {}
    assert data.number("SELECT count(*) FROM raw.acct_hist WHERE end_dt = DATE '9999-12-31'") == 100
    assert report.generators["s.acct_hist.curr_ind"] == "history"
    assert report.generators["s.acct_hist.ver_no"] == "history"


def test_end_that_may_not_be_null_in_timestamps(data: Data) -> None:
    """The last end of a timestamp is the last timestamp, and in range for narrow types."""
    columns = [
        column("acct_id", "integer"),
        column("eff_dt", "timestamp_ns"),
        column("end_dt", "timestamp_ns", constraints=(check("end_dt IS NOT NULL"),)),
    ]
    _ = data.run({"acct": ACCT, "acct_hist": columns}, rows=20)
    found = History(version=None, current=None, ends_on_day=False, open_date=None)
    assert {
        k: v for k, v in broken(data.conn, found).items() if v > 0 and k != "last is open"
    } == {}
    assert (
        data.number("SELECT count(*) FROM raw.acct_hist WHERE end_dt = TIMESTAMP '2262-04-11'")
        == 20
    )


def test_other_flags_and_counters(data: Data) -> None:
    """A flag of 1 and 0, a boolean one and a counter of another name."""
    columns = [
        column("acct_id", "integer"),
        column("eff_dt", "date"),
        column("is_current", "boolean"),
        column("current_flag", "integer"),
        column("seq", "integer"),
    ]
    _ = data.run({"acct": ACCT, "acct_hist": columns})
    found = History(current="is_current", yes="TRUE", version="seq", end=None, open_date="open_dt")
    assert problems(data, found) == {}
    assert problems(data, History(current="current_flag", yes="1", version=None, end=None)) == {}


def test_one_date(data: Data) -> None:
    """A start and a load are enough to tell versions apart."""
    columns = [column("acct_id", "integer"), column("eff_dt", "date"), column("load_dt", "date")]
    _ = data.run({"acct": ACCT, "acct_hist": columns})
    found = History(end=None, current=None, version=None, loads=("load_dt",))
    assert problems(data, found) == {}


def test_only_flag_or_counter_or_event_time(data: Data) -> None:
    """A history with no dates, or only the time of an event, is still ordered."""
    flag = [column("acct_id", "integer"), column("curr_ind", "boolean")]
    _ = data.run({"acct": ACCT, "acct_hist": flag})
    ones = (
        "SELECT count(*) FROM (SELECT acct_id FROM raw.acct_hist GROUP BY 1 "
        "HAVING count(*) FILTER (curr_ind) <> 1)"
    )
    assert data.number(ones) == 0
    log = [
        column("acct_id", "integer"),
        column("audit_ts", "timestamp"),
        column("old_val", "varchar"),
    ]
    _ = data.run({"acct": ACCT, "acct_audit": log})
    found = History("acct_audit", start="audit_ts", end=None, current=None, version=None)
    assert problems(data, found) == {}
    changes = [
        column("acct_id", "integer"),
        column("chg_ts", "timestamp"),
        column("chg_dt", "date"),
    ]
    _ = data.run({"acct": ACCT, "acct_chg_log": changes})
    found = History("acct_chg_log", start="chg_ts", end=None, current=None, version=None)
    assert problems(data, found) == {}


def test_snapshots_of_dbt(data: Data) -> None:
    """The columns that dbt adds to a snapshot work like a start, an end and a load."""
    columns = [
        column("acct_id", "integer"),
        column("sts_cd", "varchar(4)"),
        column("dbt_scd_id", "varchar"),
        column("dbt_updated_at", "timestamp"),
        column("dbt_valid_from", "timestamp"),
        column("dbt_valid_to", "timestamp"),
    ]
    _ = data.run({"acct": ACCT, "acct_scd": columns})
    found = History(
        "acct_scd", start="dbt_valid_from", end="dbt_valid_to", current=None, version=None,
        ends_on_day=False, loads=("dbt_updated_at",),
    )  # fmt: skip
    assert problems(data, found) == {}
    assert data.has_unique_ids("acct_scd", "dbt_scd_id", 300)


@pytest.mark.parametrize("name", ["acct_sk", "acct_key", "acct_hist_id", "version_id", "row_id"])
def test_keys_of_rows_are_unique(data: Data, name: str) -> None:
    """A surrogate key differs in every row, in any type that holds that many values."""
    for kind in ("integer", "varchar", "varchar(4)", "uuid", "decimal(9,0)"):
        columns = [
            *hist()[:-4],
            column(name, kind),
            column("eff_dt", "date"),
            column("end_dt", "date"),
        ]
        report = data.run({"acct": ACCT, "acct_hist": columns})
        assert data.has_unique_ids("acct_hist", name, 300)
        assert report.generators[f"s.acct_hist.{name}"] == "history"


def test_keys_that_do_not_hold_enough_values(data: Data) -> None:
    """A type that holds too few values keeps its usual values, and the others still apply."""
    columns = [*hist()[:-4], column("acct_sk", "tinyint"), column("ver_no", "tinyint")]
    columns += [column("eff_dt", "date"), column("end_dt", "date")]
    report = data.run({"acct": ACCT, "acct_hist": columns}, counts={"acct_hist": 300})
    assert report.generators["s.acct_hist.acct_sk"] != "history"
    assert report.generators["s.acct_hist.eff_dt"] == "history"
    lost = [d for d in rejected(report) if "acct_hist.acct_sk" in d]
    assert any("values may not fit TINYINT" in d for d in lost)
    big = data.run({"acct": ACCT, "acct_hist": columns}, counts={"acct_hist": 500})
    assert big.generators["s.acct_hist.ver_no"] == "history"


def test_history_of_a_table_with_a_lookup(data: Data) -> None:
    """Codes of a history are codes of the lookup, and a join keeps every row."""
    typ = [column("acct_typ_cd", "varchar(3)"), column("acct_typ_desc", "varchar(40)")]
    acct = [*ACCT, column("acct_typ_cd", "varchar(3)"), column("cust_id", "integer")]
    versions = [column("eff_dt", "date"), column("end_dt", "date")]
    tables = {"acct_typ_lkp": typ, "acct": acct, "acct_hist": [*acct, *versions]}
    _ = data.run(tables)
    assert problems(data, History(current=None, version=None)) == {}
    assert orphans(data, ("acct_hist", "acct_typ_cd"), ("acct_typ_lkp", "acct_typ_cd")) == 0
    assert data.number("SELECT count(DISTINCT acct_typ_cd) FROM raw.acct_hist") > 3


def test_ids_that_stay_and_ids_that_belong_to_other_tables(data: Data) -> None:
    """Other ids of the thing stay the same, and the table can refer to others."""
    acct = [*ACCT, column("cust_id", "integer", tests=(relationship("cust", "cust_id"),))]
    cust = [column("cust_id", "integer"), column("nm", "varchar")]
    versions = [column("eff_dt", "date"), column("end_dt", "date"), column("tax_id", "integer")]
    _ = data.run({"cust": cust, "acct": acct, "acct_hist": [*acct, *versions]}, rows=50)
    assert problems(data, History(current=None, version=None)) == {}
    moving = "SELECT acct_id FROM raw.acct_hist GROUP BY 1 HAVING count(DISTINCT cust_id) > 1"
    assert data.number(f"SELECT count(*) FROM ({moving})") == 0  # ruff: ignore[suspicious-sql-string-construction]
    assert data.overlap("acct_hist", "cust", "cust_id") == 1
    assert data.distinct("acct_hist", "tax_id") == 50


def test_ids_of_a_parent_without_a_base(data: Data) -> None:
    """Without a base, ids come from the table that they refer to, one for each thing."""
    columns = [
        column("acct_id", "integer", tests=(relationship("accounts", "acct_id"),)),
        column("eff_dt", "date"),
        column("end_dt", "date"),
    ]
    _ = data.run({"accounts": ACCT, "loan_hist": columns}, counts={"loan_hist": 60})
    assert problems(data, History("loan_hist", None, current=None, version=None)) == {}
    assert data.overlap("loan_hist", "accounts", "acct_id") == 1
    assert len(per_id(data, "loan_hist")) == 20


def test_ids_that_the_parent_lacks(data: Data) -> None:
    """Things for which the parent has no id drop out, and the rest keep their versions."""
    columns = [
        column("acct_id", "integer", tests=(relationship("accounts", "acct_id"),)),
        column("eff_dt", "date"),
        column("end_dt", "date"),
    ]
    _ = data.run({"accounts": ACCT, "loan_hist": columns}, counts={"loan_hist": 90, "accounts": 5})
    assert len(per_id(data, "loan_hist")) == 5
    assert data.number("SELECT count(*) FROM raw.loan_hist") == 90


def test_births_that_leave_little_room(data: Data) -> None:
    """Accounts opened lately have few days for versions, so other accounts get theirs."""
    today = date.today()  # ruff: ignore[call-date-today]
    recent = [(today - timedelta(days=d)).isoformat() for d in range(4)]
    acct = [*ACCT[:3], column("open_dt", "date", tests=(accepts(*recent),))]
    report = data.run({"acct": acct, "acct_hist": hist()}, constraints=SET)
    assert report.tables["s.acct_hist"] == 300
    assert problems(data, History(loads=("load_ts",))) == {}
    first = (
        "SELECT max(n) FROM (SELECT count(*) AS n FROM raw.acct_hist AS h "
        "JOIN raw.acct AS a USING (acct_id) WHERE a.open_dt >= current_date - 1 GROUP BY a.acct_id)"
    )
    assert data.number(first) <= 2


def test_everything_is_recent(data: Data) -> None:
    """If no thing has room for more than one version, the table is smaller."""
    today = date.today().isoformat()  # ruff: ignore[call-date-today]
    acct = [*ACCT[:3], column("open_dt", "date", tests=(accepts(today),))]
    report = data.run({"acct": acct, "acct_hist": hist()}, rows=20, null_rate=0)
    assert report.tables["s.acct_hist"] == 20
    assert problems(data, History(loads=("load_ts",))) == {}


def test_more_versions_than_days(data: Data) -> None:
    """Dates cannot hold thousands of versions of an id, so the table gets usual rows."""
    report = data.run({"acct": ACCT, "acct_hist": hist()}, counts={"acct": 2, "acct_hist": 20000})
    assert report.tables["s.acct_hist"] == 20000
    assert any("more versions of 2 things than they have days" in d for d in rejected(report))
    report = data.run(
        {"acct": ACCT, "acct_hist": hist("timestamp")}, counts={"acct": 2, "acct_hist": 2000}
    )
    assert report.generators["s.acct_hist.eff_dt"] == "history"


def shape_lost(report: GenerationReport, why: str) -> bool:
    """Return whether the history lost its shape for this reason."""
    return f"s.acct_hist: rows do not have the shape of a history ({why})" in rejected(report)


@pytest.mark.parametrize(
    ("columns", "why"),
    [
        (
            [column("acct_id", "integer"), column("name", "varchar")],
            "nothing tells which version comes last",
        ),
        (
            [column("eff_dt", "date"), column("end_dt", "date")],
            "no column of s.acct that it has identifies a row there",
        ),
        (
            [column("acct_id", "integer", tests=("unique",)), column("eff_dt", "date")],
            "acct_id: it must be unique",
        ),
    ],
)
def test_history_that_has_no_shape(data: Data, columns: list[Spec], why: str) -> None:
    """A table that cannot hold the shape keeps its usual rows, and says why."""
    report = data.run({"acct_hist": columns, "acct": ACCT})
    assert shape_lost(report, why)


def test_history_alone_that_has_no_shape(data: Data) -> None:
    """Without a base, a table with no id has no things."""
    columns = [column("eff_dt", "date"), column("end_dt", "date")]
    report = data.run({"acct_hist": columns})
    assert shape_lost(report, "no column identifies the thing")


def test_start_that_the_base_has(data: Data) -> None:
    """A start that both tables have cannot start versions."""
    base = [*ACCT, column("eff_dt", "date")]
    columns = [column("acct_id", "integer"), column("eff_dt", "date"), column("end_dt", "date")]
    report = data.run({"acct": base, "acct_hist": columns})
    assert any("eff_dt is also a column of its base" in d for d in rejected(report))


def test_base_without_a_key(data: Data) -> None:
    """If no id of the base is unique, versions would repeat rows of the base."""
    base = [column("acct_id", "integer", meta={"min": 1, "max": 3}), column("nm", "varchar")]
    versions = [column("acct_id", "integer"), column("eff_dt", "date"), column("end_dt", "date")]
    report = data.run({"acct": base, "acct_hist": versions})
    assert any("identifies a row there" in d for d in rejected(report))


def test_end_with_other_checks(data: Data) -> None:
    """A check across columns takes the end out of the shape, and the start stays."""
    columns = [
        column("acct_id", "integer"),
        column("eff_dt", "date"),
        column("end_dt", "date"),
    ]
    report = data.run(
        {"acct": ACCT, "acct_hist": columns}, constraints={"acct_hist": [check("end_dt >= eff_dt")]}
    )
    assert report.generators["s.acct_hist.eff_dt"] != "history"


def test_unique_set_with_the_flag(data: Data) -> None:
    """A unique set with the id and a start holds without a number of its own."""
    report: Mapping[str, int] = data.run(
        {"acct": ACCT, "acct_hist": hist()},
        constraints={"acct_hist": [unique_set("acct_id", "eff_dt", "curr_ind")]},
    ).tables
    assert report["s.acct_hist"] == 300


def test_end_without_a_start(data: Data) -> None:
    """Only an end still orders the versions: each ends the day before the next would."""
    columns = [column("acct_id", "integer"), column("valid_to", "date")]
    _ = data.run({"acct": ACCT, "acct_hist": columns})
    assert data.number("SELECT count(*) FROM raw.acct_hist WHERE valid_to IS NULL") == 100
    assert data.number("SELECT count(DISTINCT (acct_id, valid_to)) FROM raw.acct_hist") == 300


def test_flag_without_two_values(data: Data) -> None:
    """A flag that accepts no pair of yes and no keeps its usual values."""
    columns = [
        column("acct_id", "integer"),
        column("eff_dt", "date"),
        column("curr_ind", "varchar(8)", tests=(accepts("open", "closed"),)),
    ]
    report = data.run({"acct": ACCT, "acct_hist": columns})
    assert report.generators["s.acct_hist.curr_ind"] != "history"
    assert report.generators["s.acct_hist.eff_dt"] == "history"


def test_births_with_a_time(data: Data) -> None:
    """A date start follows the day after a birth that has a time of day."""
    acct = [*ACCT[:3], column("created_ts", "timestamp", tests=(accepts("2020-03-04 10:00:00"),))]
    _ = data.run({"acct": acct, "acct_hist": hist()}, rows=30, null_rate=0)
    found = History(loads=("load_ts",), open_date="created_ts")
    assert problems(data, found) == {}
    assert data.number("SELECT count(*) FROM raw.acct_hist WHERE eff_dt < DATE '2020-03-05'") == 0


@pytest.mark.parametrize("kind", ["date", "timestamp"])
@pytest.mark.parametrize("upper", [False, True])
def test_birth_is_the_same_without_a_base(data: Data, kind: str, upper: bool) -> None:
    """Without a base, the date of birth of a thing stays and the attributes still vary."""
    fix = str.upper if upper else str.lower
    columns = [
        column(fix("acct_id"), "bigint"),
        column(fix("acct_nm"), "varchar"),
        column(fix("acct_stat_cd"), "varchar(3)"),
        column(fix("open_dt"), "date"),
        column(fix("cust_id"), "bigint"),
        column(fix("bal_amt"), "decimal(18,2)"),
        column(fix("eff_dt"), kind),
        column(fix("end_dt"), kind),
        column(fix("curr_ind"), "varchar(1)"),
    ]
    other = {"cust": [column("cust_id", "bigint")], "txn": [column("txn_id", "bigint")]}
    _ = data.run({"acct_hist": columns, **other}, rows=300)
    moved = (
        "SELECT count(*) FROM (SELECT {k} FROM raw.acct_hist GROUP BY 1 "
        "HAVING count(DISTINCT {c}) > 1)"
    )
    assert data.number(moved.format(k=fix("acct_id"), c=fix("open_dt"))) == 0
    assert data.number(moved.format(k=fix("acct_id"), c=fix("cust_id"))) == 0
    assert data.number(moved.format(k=fix("acct_id"), c=fix("bal_amt"))) > 0
    first = f"SELECT count(*) FROM raw.acct_hist WHERE {fix('eff_dt')} < {fix('open_dt')}"  # ruff: ignore[suspicious-sql-string-construction]
    assert data.number(first) == 0


def test_load_follows_a_start_that_the_zone_skips(data: Data) -> None:
    """At 02:30 on 2021-03-14 a zone of the US skips ahead, and the load is not before the start."""
    _ = data.conn.execute("SET TimeZone = 'America/New_York'")
    sql = timeline.load(timeline.Unit.SECOND, 0, None, zoned=True).replace(
        "__s", "TIMESTAMP '2021-03-14 02:30:00'"
    )
    sql = sql.replace("__k", "1").replace("__v", "1")
    stored = "CAST(CAST(TIMESTAMP '2021-03-14 02:30:00' AS TIMESTAMPTZ) AS TIMESTAMP)"
    assert data.number(f"SELECT CAST({sql} >= {stored} AS INTEGER)") == 1
