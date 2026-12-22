import logging

import pytest

from dbt_dataset_gen import Decision, GenerationReport
from dbt_dataset_gen.decisions import DecisionLog
from dbt_dataset_gen.manifest import ColumnSpec, SourceTable
from dbt_dataset_gen.meta import ColumnMeta
from dbt_dataset_gen.planner import plan
from tests.helpers import Data, check, column, relationship, unique_set


def lines(report: GenerationReport, *, rejected: bool = False) -> list[str]:
    """Return the decisions of a report as text."""
    return [str(d) for d in report.decisions if d.rejected == rejected]


def test_decision_reads_as_a_line() -> None:
    """A decision names its table or column, the conclusion and the evidence."""
    table = Decision("raw.acct", None, "history", ("eff_dt starts validity", "end_dt ends it"))
    assert str(table) == "raw.acct: history (eff_dt starts validity; end_dt ends it)"
    assert str(Decision("raw.acct", "id", "unique")) == "raw.acct.id: unique"


def test_log_levels(caplog: pytest.LogCaptureFixture) -> None:
    """Conclusions are INFO and rejected candidates are DEBUG, each logged once and lazily."""
    log = DecisionLog()
    with caplog.at_level(logging.DEBUG, logger="dbt_dataset_gen"):
        log.add(
            Decision("a", None, "100% sure"), None, Decision("b", None, "not a lookup", (), True)
        )
        log.close("a")
        log.close("b")
    assert [(r.levelname, r.getMessage()) for r in caplog.records] == [
        ("INFO", "a: 100% sure"),
        ("DEBUG", "b: not a lookup"),
        ("INFO", "b: nothing inferred from its names"),
    ]
    assert [str(d) for d in log.decisions] == [r.getMessage() for r in caplog.records]
    assert {r.name for r in caplog.records} == {"dbt_dataset_gen.decisions"}


def test_history_evidence(data: Data) -> None:
    """The report tells which columns make a table a history, or why it is none."""
    report = data.run(
        {
            "acct_hist": [
                column("acct_id", "integer"),
                column("eff_dt", "date"),
                column("end_dt", "date"),
                column("load_ts", "timestamp"),
                column("curr_ind", "char(1)"),
            ],
            "rates": [column("rate_id", "integer"), column("eff_dt", "date")],
            "no_key": [column("eff_dt", "date"), column("end_dt", "date")],
            "loans": [
                column("loan_id", "integer"),
                column("eff_dt", "date"),
                column("mat_dt", "date"),
                column("close_dt", "date"),
            ],
        }
    )
    assert (
        "s.acct_hist: history (eff_dt starts validity; end_dt ends it; load_ts dates the version; "
        "curr_ind flags the current row)"
    ) in lines(report)
    assert "s.acct_hist.acct_id: one for each thing (the table is a history)" in lines(report)
    rejected = lines(report, rejected=True)
    assert (
        "s.rates: not a history (eff_dt starts validity; no end, load date or current flag)"
    ) in rejected
    assert "s.no_key: not a history (eff_dt starts validity; end_dt ends it; no id)" in rejected
    # The dates of a loan do not version its row.
    assert data.has_unique_ids("loans", "loan_id", 100)


def test_owners_homes_and_dates(data: Data) -> None:
    """The report tells who owns an id, where shared values come from and what dates follow."""
    report = data.run(
        {
            "txn": [
                column("txn_id", "integer"),
                column("acct_id", "integer"),
                column("post_dt", "date"),
                column("txn_dt", "date"),
                column("sku", "varchar"),
                column("status_cd", "varchar"),
            ],
            "accounts": [column("account_id", "integer"), column("close_dt", "date")],
            "big": [column("sku", "varchar"), column("batch_id", "integer")],
            "words": [column("plain", "varchar")],
            "t": [column("id", "integer"), column("sku", "varchar"), column("qty", None)],
        },
        counts={"big": 600},
    )
    found = lines(report)
    for line in (
        "s.txn.txn_id: unique (the table is named after it)",
        "s.t.id: unique (a bare id belongs to its table)",
        "s.big.batch_id: unique (no other table has it)",
        (
            "s.txn.acct_id: points to another table, so it repeats "
            "(the table has its own id, txn_id)"
        ),
        "s.txn.acct_id: takes values from s.accounts.account_id (that table is named after it)",
        "s.txn.sku: takes values from s.big.sku (that table has more rows)",
        "s.txn.post_dt: never before txn_dt (post_dt names a later stage)",
        "s.txn.status_cd: a short list of codes (its name ends in cd)",
        "s.accounts.close_dt: mostly NULL (it has not happened to most rows yet)",
        "s.t.qty: typed INTEGER (it has no data_type; reads as quantity)",
        "s.words: nothing inferred from its names",
    ):
        assert line in found
    assert len(found) == len(set(found))


def test_decisions_follow_the_tables(data: Data) -> None:
    """The decisions about a table stay together, parents first."""
    columns = [column("acct_id", "integer"), column("open_ind", "char(1)")]
    report = data.run({"txn": columns, "acct": columns})
    tables = [d.table for d in report.decisions]
    assert tables == sorted(tables)


def test_home_without_a_clear_winner(data: Data) -> None:
    """Ties go to the first table, and other columns can put the runner-up first."""
    report = data.run(
        {
            "x": [column("foo_id", "integer"), column("bar", "varchar")],
            "y": [column("foo_id", "integer"), column("bar", "varchar")],
            "a": [column("a_id", "integer"), column("b_id", "integer"), column("c_id", "integer")],
            "b": [column("b_id", "integer"), column("a_id", "integer"), column("c_id", "integer")],
            "c": [column("c_id", "integer", tests=(relationship("b", "a_id"),))],
        }
    )
    found = lines(report)
    assert "s.x.foo_id: unique (no other table is a better home for it)" in found
    assert ("s.y.foo_id: points to another table, so it repeats (its home is s.x.foo_id)") in found
    assert "s.y.bar: takes values from s.x.bar (it comes first in the manifest)" in found
    late = [line for line in found if "written later" in line or "put that table first" in line]
    assert len(late) == 2
    assert any("its home s.c.c_id is written later" in line for line in late)


def test_rejected_guesses(data: Data) -> None:
    """Guesses that give way to metadata stay in the report, with the reason."""
    with pytest.warns(match="not unique"):
        report = data.run(
            {
                "t": [
                    column("a_ind", "integer", meta={"min": 1, "max": 5}),
                    column("b_cd", "integer", constraints=(check("b_cd > 2"),)),
                    column("shard_id", "integer", meta={"min": 1, "max": 5}),
                    column("tiny_id", "tinyint"),
                    column("kind_cd", "integer"),
                    column("gone_dt", "geometry"),
                    column("removed_dt", "date"),
                ],
                "u": [
                    column("a_ind", "integer", meta={"min": 1, "max": 9}),
                    column("kind", "integer", tests=("unique", relationship("t", "kind_cd"))),
                    column("gone", "date", tests=("unique", relationship("t", "removed_dt"))),
                    column("t_key", "integer"),
                    column("other_id", "integer", constraints=(check("other_id < 900"),)),
                    column("u_id", "integer"),
                ],
            },
            counts={"t": 300, "u": 20},
        )
    rejected = lines(report, rejected=True)
    for line in (
        "s.t.a_ind: not a flag (its name asks yes or no; its meta chooses its values)",
        (
            "s.t.b_cd: not a short list of codes "
            "(its name ends in cd; a check constraint limits its values)"
        ),
        "s.t.shard_id: not numbered (its meta chooses its values)",
        "s.t.tiny_id: not unique (TINYINT holds only 256 distinct values; rows=300)",
        (
            "s.t.kind_cd: not a short list of codes "
            "(its name ends in cd; another table needs its values)"
        ),
        "s.t.removed_dt: not mostly NULL (another table needs its values)",
        "s.u.a_ind: does not share s.t.a_ind (their meta differs)",
    ):
        assert line in rejected
    assert "s.t.gone_dt: typed VARCHAR (unknown type 'geometry')" in lines(report)
    assert "s.u.other_id: points to another table (a check constraint limits its values)" in lines(
        report
    )


def test_dates_that_metadata_decides(data: Data) -> None:
    """Keys, relationships and accepted values beat the order of dates."""
    dates = ("accepted_values", {"values": ["2020-01-01"]})
    report = data.run(
        {
            "p": [column("day", "date", tests=("unique",))],
            "t": [
                column("open_dt", "date"),
                column("close_dt", "date", tests=(dates,)),
                column("mat_dt", "date", tests=(relationship("p", "day"),)),
                column("expiry_dt", "date", tests=("unique",)),
            ],
            "k": [column("eff_dt", "date"), column("stop_dt", "date")],
        },
        constraints={"k": [unique_set("eff_dt", "stop_dt")]},
    )
    rejected = lines(report, rejected=True)
    for line in (
        "s.t.close_dt: may precede open_dt (accepted_values decide its values)",
        "s.t.mat_dt: may precede open_dt (a relationship decides its values)",
        "s.t.expiry_dt: may precede open_dt (a key decides its values)",
        "s.k.stop_dt: may precede eff_dt (a key decides the earlier dates)",
    ):
        assert line in rejected


def test_dates_with_their_own_generator() -> None:
    """A date with a function of its own does not move."""
    meta = ColumnMeta(fakeit="datetime_date")
    columns = (ColumnSpec("open_dt", "date"), ColumnSpec("close_dt", "date", meta=meta))
    log = DecisionLog()
    _ = plan([SourceTable("t", "s", "t", "raw", "t", columns)], 5, None, 0.1, log)
    line = "s.t.close_dt: may precede open_dt (its meta decides its values)"
    assert line in [str(d) for d in log.decisions if d.rejected]


def test_demanded_column_does_not_share(data: Data) -> None:
    """A column keeps its own values if a unique child needs them."""
    score = column("score", "integer")
    child = column("pick", "integer", tests=("unique", relationship("b", "score")))
    report = data.run({"a": [score], "b": [score], "c": [child]}, counts={"c": 20})
    assert "s.b.score: does not share s.a.score (another table needs its values)" in lines(
        report, rejected=True
    )
