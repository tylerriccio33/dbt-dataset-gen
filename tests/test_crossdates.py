"""An event is not before the thing that it is about opened, and not after it closed."""

import pytest

from tests.helpers import Data, Spec, check, column, relationship, unique_set, with_rules

ACCT: list[Spec] = [
    column("acct_id", "integer"),
    column("open_dt", "date"),
    column("close_dt", "date"),
]
TXN: list[Spec] = [
    column("txn_id", "integer"),
    column("acct_id", "integer"),
    column("txn_dt", "date"),
    column("post_dt", "date"),
]
BAD = (
    "SELECT count(*) FROM raw.{c} AS c JOIN raw.{p} AS p ON c.{k} = p.{k} WHERE c.{d} < p.{o} "
    "OR (p.{e} >= p.{o} AND c.{d} > p.{e})"
)


def test_no_event_before_its_account_opened(data: Data) -> None:
    """Each transaction lies in the life of its account, and its posting is not before it."""
    report = data.run({"acct": ACCT, "txn": TXN}, counts={"acct": 200, "txn": 2000})
    bad = BAD.format(c="txn", p="acct", k="acct_id", d="txn_dt", o="open_dt", e="close_dt")
    assert data.number(bad) == 0
    assert data.number("SELECT count(*) FROM raw.txn WHERE post_dt < txn_dt") == 0
    assert data.number("SELECT count(txn_dt) FROM raw.txn") > 1000
    assert (
        "s.txn.txn_dt: never before s.acct.open_dt, and not after s.acct.close_dt "
        "(acct_id refers to s.acct.acct_id; txn_dt is free to move)"
    ) in {str(d) for d in report.decisions}


def test_an_event_that_only_has_prefixed_ids(data: Data) -> None:
    """A payment between accounts lies in the life of the account that it comes from."""
    pmt = [
        column("pmt_id", "integer"),
        column("from_acct_id", "integer"),
        column("to_acct_id", "integer"),
        column("pmt_dt", "date"),
    ]
    _ = data.run({"acct": ACCT, "pmt": pmt}, counts={"acct": 200, "pmt": 1000})
    bad = BAD.format(c="pmt", p="acct", k="acct_id", d="pmt_dt", o="open_dt", e="close_dt")
    assert data.number(bad.replace("c.acct_id", "c.from_acct_id")) == 0
    assert data.number("SELECT count(pmt_dt) FROM raw.pmt") > 500


@pytest.mark.parametrize(
    ("child", "parent"),
    [("date", "date"), ("timestamp", "timestamp"), ("date", "timestamp"), ("timestamp", "date")],
)
def test_dates_and_timestamps(data: Data, child: str, parent: str) -> None:
    """Dates and times compare in the type of the event."""
    acct = [column("acct_id", "integer"), column("open_dt", parent), column("close_dt", parent)]
    txn = [column("txn_id", "integer"), column("acct_id", "integer"), column("txn_dt", child)]
    _ = data.run({"acct": acct, "txn": txn})
    cast = child.upper()
    bad = (
        "SELECT count(*) FROM raw.txn AS c JOIN raw.acct AS p USING (acct_id) "  # ruff: ignore[suspicious-sql-string-construction]
        f"WHERE c.txn_dt < CAST(p.open_dt AS {cast}) "
        f"OR (CAST(p.close_dt AS {cast}) >= CAST(p.open_dt AS {cast}) "
        f"AND c.txn_dt > CAST(p.close_dt AS {cast}))"
    )
    assert data.number(bad) == 0


def test_a_child_is_not_created_before_its_parent(data: Data) -> None:
    """The created date of an account is on or after that of its customer."""
    cust = [column("cust_id", "integer"), column("created_at", "timestamp")]
    acct = [
        column("acct_id", "integer"),
        column("cust_id", "integer"),
        column("created_at", "timestamp"),
        column("closed_at", "timestamp"),
    ]
    _ = data.run({"cust": cust, "acct": acct}, rows=300)
    bad = (
        "SELECT count(*) FROM raw.acct AS a JOIN raw.cust AS c USING (cust_id) "
        "WHERE a.created_at < c.created_at"
    )
    assert data.number(bad) == 0


def test_a_relationship_and_another_type_of_id(data: Data) -> None:
    """A declared id and an id of another type are both compared with the parent."""
    acct = [column("acct_id", "bigint"), column("open_dt", "date")]
    txn = [
        column("acct_id", "integer", tests=(relationship("acct", "acct_id"),)),
        column("txn_dt", "date"),
    ]
    _ = data.run({"acct": acct, "txn": txn})
    for table in ("txn",):
        bad = (
            f"SELECT count(*) FROM raw.{table} AS c JOIN raw.acct AS p "  # ruff: ignore[suspicious-sql-string-construction]
            "ON CAST(c.acct_id AS VARCHAR) = CAST(p.acct_id AS VARCHAR) WHERE c.txn_dt < p.open_dt"
        )
        assert data.number(bad) == 0


def test_upper_case_names(data: Data) -> None:
    """Names in any case mean the same."""
    upper = [
        [column(str(c["name"]).upper(), str(c["data_type"])) for c, _ in t] for t in (ACCT, TXN)
    ]
    _ = data.run({"ACCT": upper[0], "TXN": upper[1]})
    bad = BAD.format(c="TXN", p="ACCT", k="ACCT_ID", d="TXN_DT", o="OPEN_DT", e="CLOSE_DT")
    assert data.number(bad) == 0


@pytest.mark.parametrize(
    "tables",
    [
        {"acct": [column("acct_id", "integer"), column("close_dt", "date")], "txn": TXN},
        {"txn": TXN},
        {"acct": ACCT, "txn": TXN[:2]},
        {"acct_hist": [column("acct_id", "integer"), column("eff_dt", "date")], "txn": TXN},
    ],
)
def test_nothing_to_move(data: Data, tables: dict[str, list[Spec]]) -> None:
    """Without a birth, a parent table, a date or a distinct id, the table has no decision."""
    report = data.run(tables)
    assert not any("never before s." in str(d) for d in report.decisions)


@pytest.mark.parametrize(
    ("tests", "constraints", "meta"),
    [
        (("unique",), (), None),
        ((("accepted_values", {"values": ["2020-01-01"]}),), (), None),
        ((), (check("txn_dt < DATE '2030-01-01'"),), None),
    ],
)
def test_declared_dates_stay(
    data: Data,
    tests: tuple[object, ...],
    constraints: tuple[dict[str, object], ...],
    meta: dict[str, object] | None,
) -> None:
    """Tests, constraints and meta on a date keep it where it is."""
    txn = with_rules(TXN, "txn_dt", tests=tests, constraints=constraints)  # type: ignore[arg-type]
    if meta is not None:
        txn = [
            column("txn_id", "integer"),
            column("acct_id", "integer"),
            column("txn_dt", "date", meta=meta),
            column("post_dt", "date"),
        ]
    report = data.run({"acct": ACCT, "txn": txn}, rows=40)
    assert not any(
        d.subject == "txn_dt" and "never before s.acct" in str(d) for d in report.decisions
    )


def test_a_unique_set_of_dates_stays(data: Data) -> None:
    """A date in a unique set does not move."""
    report = data.run(
        {"acct": ACCT, "txn": TXN}, constraints={"txn": [unique_set("txn_id", "txn_dt")]}
    )
    assert not any(
        d.subject == "txn_dt" and "never before s.acct" in str(d) for d in report.decisions
    )


def test_a_parent_without_an_open_date_still_has_a_close(data: Data) -> None:
    """Without a birth, an event still does not follow the close."""
    acct = [
        column("acct_id", "bigint"),
        column("open_dt", "date"),
        column("close_dt", "date"),
    ]
    _ = data.run({"acct": acct, "txn": TXN}, counts={"acct": 1000, "txn": 1000})
    assert (
        data.number("SELECT count(*) FROM raw.acct WHERE open_dt IS NULL AND close_dt IS NOT NULL")
        > 0
    )
    bad = (
        "SELECT count(*) FROM raw.txn AS t JOIN raw.acct AS a USING (acct_id) "
        "WHERE t.txn_dt > a.close_dt"
    )
    assert data.number(bad) == 0
