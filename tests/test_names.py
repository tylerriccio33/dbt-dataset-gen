"""What column names alone decide, checked on the generated data."""

import re
import tempfile
import warnings
from collections.abc import Mapping
from pathlib import Path

import duckdb
import pytest
from hypothesis import given
from hypothesis import strategies as st

from tests.helpers import Data, Spec, check, column, relationship, unique_set


def values(data: Data, name: str, table: str = "t") -> set[str]:
    """Return the distinct values of a column as text, without NULL."""
    rows = data.conn.execute(
        f"SELECT DISTINCT CAST({name} AS VARCHAR) FROM raw.{table} WHERE {name} IS NOT NULL"  # ruff: ignore[suspicious-sql-string-construction]
    ).fetchall()
    found: list[object] = [row[0] for row in rows]
    return {str(v) for v in found}


@pytest.mark.parametrize(
    ("data_type", "expected"),
    [
        ("varchar", {"Y", "N"}),
        ("varchar(1)", {"Y", "N"}),
        ("char(1)", {"Y", "N"}),
        ("integer", {"1", "0"}),
        ("tinyint", {"1", "0"}),
        ("utinyint", {"1", "0"}),
        ("number(1,0)", {"1", "0"}),
        ("decimal(3,2)", {"1.00", "0.00"}),
        ("double", {"1.0", "0.0"}),
        ("boolean", {"true", "false"}),
    ],
)
def test_flag_values_fit_the_type(data: Data, data_type: str, expected: set[str]) -> None:
    """A flag holds two values in any type, and no NULL with a not_null test."""
    names = ["curr_ind", "EMAIL_IND", "phn_flg", "opt_in_yn", "fraud_sw", "isOpen", "has_city"]
    tables = {"t": [column(n, data_type) for n in names]}
    tables["t"].append(column("sure_flag", data_type, tests=("not_null",)))
    report = data.run(tables, rows=200)
    for name in names:
        assert values(data, name) == expected
        assert report.generators[f"s.t.{name}"].startswith(("flag(", "random_bool"))
    assert data.number("SELECT count(sure_flag) FROM raw.t") == 200
    assert 100 < data.number("SELECT count(curr_ind) FROM raw.t") < 200


def test_types_that_hold_no_flag(data: Data) -> None:
    """A flag name on another type never causes an error."""
    kinds = ["date", "timestamp", "uuid", "json", "time", "decimal(2,2)", "interval", "blob"]
    report = data.run({"t": [column(f"c{i}_ind", kind) for i, kind in enumerate(kinds)]})
    assert not any(g.startswith("flag") for g in report.generators.values())


def test_debit_credit_indicator(data: Data) -> None:
    """The sides of a posting are D and C, and 1 and 0 in a number."""
    _ = data.run({"t": [column("dr_cr_ind", "char(1)"), column("credit_debit_flg", "integer")]})
    assert values(data, "dr_cr_ind") == {"D", "C"}
    assert values(data, "credit_debit_flg") == {"1", "0"}


def test_metadata_beats_the_flag_name(data: Data) -> None:
    """Accepted values, checks, meta and keys decide the values of a flag."""
    accepted = ("accepted_values", {"values": ["T", "F"]})
    report = data.run(
        {
            "t": [
                column("a_ind", "varchar", tests=(accepted,)),
                column("b_ind", "varchar", meta={"fakeit": "contact_email"}),
                column("c_ind", "integer", meta={"min": 5, "max": 9}),
                column("d_ind", "integer", constraints=(check("d_ind > 100"),)),
                column("email_ind", "varchar", tests=("unique", "not_null")),
                column("f_ind", "varchar(1)", constraints=(check("f_ind IN ('Y')"),)),
                column("g_ind", "integer", meta={"null_rate": 0.0}),
            ]
        },
    )
    assert report.warnings == ()
    assert values(data, "a_ind") == {"T", "F"}
    assert data.number("SELECT count(*) FROM raw.t WHERE b_ind LIKE '%@%'") > 50
    assert values(data, "c_ind") <= {"5", "6", "7", "8", "9"}
    assert data.number("SELECT min(d_ind) FROM raw.t") > 100
    assert data.has_unique_ids("t", "email_ind", 100)
    assert data.number("SELECT count(*) FROM raw.t WHERE email_ind LIKE '%@%'") == 0
    assert values(data, "f_ind") == {"Y"}
    assert data.number("SELECT count(g_ind) FROM raw.t") == 100


def test_flags_shared_between_tables(data: Data) -> None:
    """Each table keeps the representation of its type, and the values that a namesake accepts."""
    accepted = ("accepted_values", {"values": ["T", "F"]})
    large = ("accepted_values", {"values": [300, 400]})
    report = data.run(
        {
            "a": [column("curr_ind", "integer"), column("vip_ind", "varchar(5)")],
            "b": [column("curr_flg", "char(1)"), column("vip_flg", "char(1)", tests=(accepted,))],
            "c": [column("current_flag", "boolean"), column("low_ind", "tinyint")],
            "d": [column("curr_ind", "varchar")],
            "e": [column("low_ind", "smallint")],
            "f": [column("low_flg", "integer", tests=(large,))],
            "g": [column("vip_ind", "varchar")],
        }
    )
    assert values(data, "curr_ind", "a") == {"1", "0"}
    assert values(data, "curr_flg", "b") == values(data, "curr_ind", "d") == {"Y", "N"}
    assert values(data, "current_flag", "c") == {"true", "false"}
    assert values(data, "vip_ind", "a") == values(data, "vip_ind", "g") == {"T", "F"}
    # 300 does not fit a TINYINT, so it keeps the usual values.
    assert values(data, "low_ind", "c") == {"1", "0"}
    assert values(data, "low_ind", "e") == {"300", "400"}
    assert report.generators["s.a.vip_ind"] == "flag of s.b.vip_flg"


def test_flag_that_a_child_needs(data: Data) -> None:
    """A flag gives way if a unique child needs more than two values of it."""
    tables = {
        "t": [column("kind_ind", "integer", tests=("not_null",))],
        "child": [column("kind", "integer", tests=("unique", relationship("t", "kind_ind")))],
    }
    _ = data.run(tables, counts={"t": 100, "child": 40}, null_rate=0.0)
    assert data.has_unique_ids("child", "kind", 40)


@pytest.mark.parametrize("data_type", ["integer", "char(1)"])
def test_flag_in_a_composite_key(data: Data, data_type: str) -> None:
    """The date of a composite key counts up, so the flag stays a flag."""
    _ = data.run(
        {
            "t": [
                column("curr_ind", data_type),
                column("acct_id", "integer"),
                column("eff_dt", "date"),
            ]
        },
        constraints={"t": [unique_set("curr_ind", "acct_id", "eff_dt")]},
    )
    assert len(values(data, "curr_ind")) == 2
    assert data.distinct("t", "acct_id") < 100


DATE_PAIRS = [
    ("open_dt", "close_dt"),
    ("opened_on", "closed_on"),
    ("acct_open_dt", "acct_cls_dt"),
    ("OPEN_DATE", "ClosedDate"),
    ("orig_dt", "mat_dt"),
    ("origination_date", "maturity_date"),
    ("issue_dt", "expiry_dt"),
    ("iss_dt", "exp_dt"),
    ("strt_dt", "stop_dt"),
    ("appl_dt", "aprv_dt"),
    ("application_date", "approval_date"),
    ("applied_at", "approved_at"),
    ("aprv_dt", "orig_dt"),
    ("appl_dt", "open_dt"),
    ("beg_dt", "end_dt"),
    ("from_dt", "to_dt"),
    ("txn_dt", "post_dt"),
    ("trade_dt", "settle_dt"),
    ("crt_ts", "lst_upd_ts"),
    ("created_at", "deleted_at"),
]


@pytest.mark.parametrize("pair", DATE_PAIRS)
@pytest.mark.parametrize("data_type", ["date", "timestamp"])
def test_dates_follow_the_lifecycle(data: Data, pair: tuple[str, str], data_type: str) -> None:
    """The later stage never comes first, whatever the order of the columns."""
    early, late = pair
    _ = data.run({"t": [column(late, data_type), column(early, data_type)]}, rows=300)
    assert data.number(f"SELECT count(*) FROM raw.t WHERE {late} < {early}") == 0  # ruff: ignore[suspicious-sql-string-construction]
    assert data.number(f"SELECT count(*) FROM raw.t WHERE {late} > {early}") > 30  # ruff: ignore[suspicious-sql-string-construction]


@pytest.mark.parametrize(
    "names",
    [
        ("from_acct_close_dt", "to_acct_open_dt"),
        ("open_bal_dt", "close_dt"),
        ("loan_open_dt", "card_close_dt"),
        ("mat_dt", "close_dt"),
        ("up_to_dt", "valid_from"),
        ("open_dt", "order_dt"),
    ],
)
def test_dates_that_are_unrelated(data: Data, names: tuple[str, str]) -> None:
    """Stages of different things, or words that are no stages, impose no order."""
    report = data.run({"t": [column(n, "date") for n in names]})
    assert not any(" after " in g for g in report.generators.values())


def test_stage_words_on_other_types(data: Data) -> None:
    """`open_bal_amt` is a balance, not a date."""
    report = data.run(
        {"t": [column("open_bal_amt", "decimal(18,2)"), column("close_bal_amt", "decimal(18,2)")]}
    )
    assert set(report.generators.values()) == {"random_balance"}
    assert data.number("SELECT count(close_bal_amt) FROM raw.t") > 60


def test_whole_loan_lifecycle(data: Data) -> None:
    """All the stages of a loan come out in order, and early payoff needs no maturity."""
    names = ["close_dt", "mat_dt", "orig_dt", "aprv_dt", "appl_dt"]
    _ = data.run({"t": [column(n, "date") for n in names]}, rows=400)
    wrong = (
        "SELECT count(*) FROM raw.t WHERE aprv_dt < appl_dt OR orig_dt < aprv_dt "
        "OR orig_dt < appl_dt OR mat_dt < greatest(orig_dt, aprv_dt, appl_dt) "
        "OR close_dt < greatest(orig_dt, aprv_dt, appl_dt)"
    )
    assert data.number(wrong) == 0


@pytest.mark.parametrize("name", ["close_dt", "CLOSED_ON", "acct_cls_dt", "deleted_at", "term_end"])
def test_most_accounts_are_still_open(data: Data, name: str) -> None:
    """The date of something that rarely happens is mostly NULL; other ends are not."""
    _ = data.run({"t": [column("open_dt", "date"), column(name, "date")]}, rows=400)
    missing = data.number(f"SELECT count(*) - count({name}) FROM raw.t") / 400  # ruff: ignore[suspicious-sql-string-construction]
    assert missing < 0.2 if name == "term_end" else 0.55 < missing < 0.85


def test_metadata_beats_the_open_account(data: Data) -> None:
    """Tests, meta, `null_rate=0` and children decide how many closing dates exist."""
    dates = {"values": ["2020-01-01", "2021-01-01"]}
    tables = {
        "a": [
            column("close_dt", "date", tests=("not_null",)),
            column("closed_on", "date", meta={"null_rate": 0.0}),
            column("deleted_at", "date", tests=(("accepted_values", dates),)),
            column("purged_on", "date"),
        ],
        "b": [column("gone", "date", tests=("unique", relationship("a", "purged_on")))],
    }
    _ = data.run(tables, counts={"a": 100, "b": 50})
    assert data.number("SELECT count(close_dt) + count(closed_on) FROM raw.a") == 200
    assert data.number("SELECT count(deleted_at) FROM raw.a") > 70
    _ = data.run({"t": [column("close_dt", "date")]}, null_rate=0.0)
    assert data.number("SELECT count(close_dt) FROM raw.t") == 100


def test_abbreviations_join_tables(data: Data) -> None:
    """Names in different styles are the same name, for ids, codes and other columns."""
    report = data.run(
        {
            "FCT_TXN": [
                column("TXN_ID", "varchar(12)"),
                column("ACCT_ID", "varchar(12)"),
                column("PRD_CD", "varchar(4)"),
                column("EMAIL_ADDR", "varchar"),
            ],
            "dim_accounts": [column("AccountId", "bigint"), column("custId", "bigint")],
            "CUST": [column("customer_id", "bigint"), column("emailAddress", "varchar")],
            "products": [column("product_code", "varchar", tests=("unique", "not_null"))],
        }
    )
    assert report.generators["s.FCT_TXN.TXN_ID"] == "sequence"
    assert report.generators["s.FCT_TXN.ACCT_ID"] == "shared(s.dim_accounts.AccountId)"
    assert report.generators["s.dim_accounts.custId"] == "shared(s.CUST.customer_id)"
    assert report.generators["s.FCT_TXN.PRD_CD"] == "shared(s.products.product_code)"
    orphans = (
        "SELECT count(*) FROM raw.FCT_TXN AS t LEFT JOIN raw.dim_accounts AS a "
        "ON CAST(t.ACCT_ID AS BIGINT) = a.AccountId WHERE a.AccountId IS NULL"
    )
    assert data.number(orphans) == 0
    assert data.has_unique_ids("dim_accounts", "AccountId", 100)
    assert data.distinct("dim_accounts", "custId") < 100


@pytest.mark.parametrize(
    ("name", "data_type", "pattern"),
    [
        ("email_addr", "varchar", ".+@.+"),
        ("acct_nbr", "varchar(20)", "[1-9][0-9]{9}"),
        ("ACCT_NO", "bigint", "[1-9][0-9]{9}"),
        ("acct_num", "integer", "[1-9][0-9]{7}"),
        ("acct_nbr", "varchar(6)", "[1-9][0-9]{5}"),
        ("aba_nbr", "char(9)", "[1-9][0-9]{8}"),
        ("phn_nbr", "varchar(20)", ".*[0-9]{4}"),
        ("phn_nbr", "decimal(10,0)", "[1-9][0-9]{9}"),
        ("st_cd", "char(2)", "[A-Z]{2}"),
        ("cust_st", "varchar(2)", "[A-Z]{2}"),
        ("curr_cd", "char(3)", "[A-Z]{3}"),
        ("zip_cd", "varchar(10)", "[0-9]{5}"),
        ("mail_addr_ln_1", "varchar", "[0-9]+ .+"),
        ("br_nm", "varchar", ".+ Branch"),
        ("acct_typ_cd", "varchar(4)", "CHK|SAV|MMA|CD|IRA|LOC|LN|CC"),
        ("evt_typ_cd", "varchar(4)", "TYP[1-8]"),
    ],
)
def test_abbreviated_names_look_real(data: Data, name: str, data_type: str, pattern: str) -> None:
    """Abbreviated text columns get the values that their full names would get."""
    _ = data.run({"t": [column(name, data_type)]})
    found = values(data, name)
    assert len(found) > 1
    assert [v for v in found if re.fullmatch(pattern, v) is None] == []


@pytest.mark.parametrize(
    ("name", "data_type", "low", "high"),
    [
        ("int_rt", "decimal(9,6)", 0.5, 15),
        ("int_rt", "double", 0.5, 15),
        ("int_rt", "decimal(5,4)", 0.005, 0.15),
        ("cr_lmt_amt", "number(18,2)", 100, 1_000_000),
        ("bal_amt", "decimal(18,2)", 100, 1_000_000),
        ("curr_bal", "bigint", 100, 1_000_000),
        ("yr_end_bal_amt", "decimal(18,2)", 100, 1_000_000),
        ("bal_amt", "decimal(5,2)", 0, 1000),
        ("txn_amt", "decimal(10,2)", 0, 1000),
        ("util_pct", "decimal(5,2)", 0, 100),
        ("util_pct", "decimal(5,4)", 0, 1),
        ("fx_rt", "double", 0.5, 2),
        ("no_of_accts", "integer", 1, 20),
        ("tot_qty", "integer", 1, 20),
    ],
)
def test_measures_are_plausible(
    data: Data, name: str, data_type: str, low: float, high: float
) -> None:
    """Rates are small, balances are large and both fit their type."""
    _ = data.run({"t": [column(name, data_type)]}, rows=300)
    assert data.number(f"SELECT min({name}) FROM raw.t") >= low  # ruff: ignore[suspicious-sql-string-construction]
    assert data.number(f"SELECT max({name}) FROM raw.t") <= high  # ruff: ignore[suspicious-sql-string-construction]
    assert data.distinct("t", name) > 10


@pytest.mark.parametrize(
    ("meta", "low", "high"),
    [
        ({"min": 3, "max": 5}, 3, 5),
        ({"min": 20_000}, 20_000, 40_000),
        ({"max": -5}, -20_000, -5),
        ({"max": 2}, 0, 2),
    ],
)
@pytest.mark.parametrize("data_type", ["decimal(12,2)", "integer", "double"])
def test_meta_bounds_beat_a_rule(
    data: Data, data_type: str, meta: Mapping[str, object], low: float, high: float
) -> None:
    """A minimum or a maximum holds even if the name has a generator of its own."""
    _ = data.run({"t": [column("int_rt", data_type, meta=meta)]})
    assert data.number("SELECT min(int_rt) FROM raw.t") >= low
    assert data.number("SELECT max(int_rt) FROM raw.t") <= high


def test_classifiers_are_not_the_thing(data: Data) -> None:
    """`phn_typ` is no phone number and `org_desc` is a sentence."""
    report = data.run(
        {
            "t": [
                column("phn_typ", "varchar"),
                column("org_desc", "varchar"),
                column("card_typ", "varchar"),
                column("credit_card_type", "varchar"),
            ]
        }
    )
    assert report.generators == {
        "s.t.phn_typ": "fakeit_words_word",
        "s.t.org_desc": "fakeit_words_sentence",
        "s.t.card_typ": "fakeit_payment_credit_card_type",
        "s.t.credit_card_type": "fakeit_payment_credit_card_type",
    }


BANK_NAMES = [
    "ACCT_ID",
    "acct_nbr",
    "curr_ind",
    "email_ind",
    "is_open",
    "open_dt",
    "close_dt",
    "mat_dt",
    "eff_dt",
    "upd_ts",
    "crt_ts",
    "int_rt",
    "util_pct",
    "curr_bal_amt",
    "txn_amt",
    "curr_cd",
    "phn_nbr",
    "br_nm",
]
BANK_TYPES = ["integer", "tinyint", "decimal(3,1)", "decimal(2,2)", "number(18,2)", "double"]
BANK_TYPES += ["date", "timestamp", "boolean", "varchar", "char(1)", "varchar(3)", "uuid", "json"]
BANK_TYPES += ["time", "blob", "interval"]


@st.composite
def bank_tables(draw: st.DrawFn) -> tuple[dict[str, list[Spec]], dict[str, int]]:
    """Return tables that mix names, types, keys and row counts at random."""
    tables = {
        table: [
            column(
                name,
                draw(st.sampled_from(BANK_TYPES)),
                tests=("not_null",) if draw(st.booleans()) else (),
            )
            for name in draw(
                st.lists(st.sampled_from(BANK_NAMES), min_size=1, max_size=8, unique=True)
            )
        ]
        for table in ("acct", "acct_hist", "TXN")
    }
    return tables, {table: draw(st.integers(0, 40)) for table in tables}


@given(bank_tables())
def test_names_never_cause_an_error(
    fakeit_installed: None, case: tuple[dict[str, list[Spec]], dict[str, int]]
) -> None:
    """Any mix of names and types generates, and the validation finds nothing wrong."""
    del fakeit_installed
    tables, counts = case
    with (
        duckdb.connect() as conn,
        tempfile.TemporaryDirectory() as tmp,
        warnings.catch_warnings(),
    ):
        warnings.simplefilter("ignore")
        report = Data(conn, Path(tmp)).run(tables, counts=counts)
    assert report.tables == {f"s.{table}": count for table, count in counts.items()}
    assert {d.table for d in report.decisions} == set(report.tables)


@pytest.mark.parametrize("data_type", ["date", "timestamp", "timestamptz", "timestamp_ns"])
def test_only_ends_and_maturities_lie_ahead(data: Data, data_type: str) -> None:
    """Nothing closes or changes in the future, but a loan can mature there."""
    names = ["opened_at", "close_dt", "mat_dt", "crt_ts", "upd_ts"]
    tables = {"t": [column(n, data_type) for n in names]}
    _ = data.run(tables, rows=1000)
    late = data.number(
        "SELECT count(*) FROM raw.t WHERE CAST(greatest(close_dt, upd_ts) AS TIMESTAMPTZ) > now()"
    )
    assert late == 0
    if data_type != "date":
        assert (
            data.number("SELECT count(*) FROM raw.t WHERE CAST(mat_dt AS TIMESTAMPTZ) > now()") > 0
        )
