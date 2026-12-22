"""A bank warehouse, filled from its names, keeps the promises of each table role."""

import re
from collections.abc import Iterator
from pathlib import Path

import duckdb
import pytest

from dbt_dataset_gen import GenerationReport
from tests.banking_fixture import warehouse
from tests.helpers import Data

ROLES_SAID = "copy|history|periodic|bridge|detail|aggregate|lookup|event|entity"
ROLE = re.compile(rf"^({ROLES_SAID})\b(?:, based on s\.(\w+))?")
# Table -> (role, base). Entities say nothing, and the meta turns the roles off for the last one.
ROLES = {
    "d_cust": ("entity", None),
    "d_prod": ("entity", None),
    "d_branch": ("entity", None),
    "GL_ACCT": ("entity", None),
    "acct": ("entity", None),
    "card": ("entity", None),
    "loan": ("entity", None),
    "collateral": ("entity", None),
    "raw_branch_load": ("entity", None),
    "f_txn": ("event", None),
    "pmt": ("event", None),
    "txn_typ_lkp": ("lookup", None),
    "acct_typ_lkp": ("lookup", None),
    "acct_ods": ("copy", "acct"),
    "acct_vw": ("copy", "acct"),
    "stg_d_cust": ("copy", "d_cust"),
    "acct_hist": ("history", "acct"),
    "CUST_HIST": ("history", "d_cust"),
    "acct_bal_dly": ("periodic", "acct"),
    "GL_BAL_MTHLY": ("periodic", "GL_ACCT"),
    "loan_bal_snap": ("periodic", "loan"),
    "cust_acct_xref": ("bridge", None),
    "txn_dtl": ("detail", "f_txn"),
    "txn_smry": ("aggregate", "f_txn"),
}


def sql(template: str, **names: str) -> str:
    """Return a query with the names put in."""
    return template.format(**names)


@pytest.fixture(scope="module")
def bank(tmp_path_factory: pytest.TempPathFactory) -> Iterator[tuple[Data, GenerationReport]]:
    """Yield the helper and the report of the warehouse, generated once with 200 rows."""
    with duckdb.connect() as conn:
        _ = conn.execute("INSTALL fakeit FROM community")
        _ = conn.execute("LOAD fakeit")
        data = Data(conn, tmp_path_factory.mktemp("bank"))
        yield data, data.run(warehouse(), rows=200)


@pytest.fixture
def data(bank: tuple[Data, GenerationReport]) -> Data:
    """Return the helper on the generated warehouse."""
    return bank[0]


def _decided(report: GenerationReport, table: str) -> tuple[str, str | None]:
    for d in report.decisions:
        found = ROLE.match(d.conclusion)
        if d.table == f"s.{table}" and d.subject is None and not d.rejected and found is not None:
            return found[1], found[2]
    return "entity", None


@pytest.mark.parametrize("table", ROLES)
def test_every_role_and_base_is_inferred(bank: tuple[Data, GenerationReport], table: str) -> None:
    """The names, columns and neighbours decide what each table is."""
    assert _decided(bank[1], table) == ROLES[table]


def test_every_table_is_filled(bank: tuple[Data, GenerationReport]) -> None:
    """All tables exist, and nothing went wrong."""
    assert set(bank[1].tables) == {f"s.{t}" for t in ROLES}
    assert all(n > 0 for n in bank[1].tables.values())
    assert bank[1].warnings == ()


@pytest.mark.parametrize(
    ("child", "column", "home"),
    [
        ("f_txn", "acct_id", "acct"),
        ("card", "acct_id", "acct"),
        ("loan", "acct_id", "acct"),
        ("acct", "cust_id", "d_cust"),
        ("acct", "prod_id", "d_prod"),
        ("acct", "branch_id", "d_branch"),
        ("collateral", "loan_id", "loan"),
        ("f_txn", "txn_typ_cd", "txn_typ_lkp"),
        ("acct", "acct_typ_cd", "acct_typ_lkp"),
        ("acct_hist", "acct_typ_cd", "acct_typ_lkp"),
    ],
)
def test_joins_neither_orphan_nor_fan_out(data: Data, child: str, column: str, home: str) -> None:
    """Each value has a row at home, and a join gives the child rows once."""
    assert data.overlap(child, home, column) == 1
    kept = data.number(sql("SELECT count(*) FROM raw.{c} WHERE {k} IS NOT NULL", c=child, k=column))
    joined = data.number(
        sql(
            "SELECT count(*) FROM raw.{c} AS c JOIN raw.{h} AS h USING ({k})",
            c=child,
            h=home,
            k=column,
        )
    )
    assert joined == kept > 0


@pytest.mark.parametrize(("table", "code"), [("f_txn", "txn_typ"), ("acct", "acct_typ")])
def test_a_code_has_one_description(data: Data, table: str, code: str) -> None:
    """The description beside a code is that of its lookup."""
    assert data.holds(
        sql(
            "SELECT count(*) = 0 FROM raw.{t} AS t JOIN raw.{c}_lkp AS l USING ({c}_cd) "
            "WHERE t.{c}_desc IS DISTINCT FROM l.{c}_desc",
            t=table,
            c=code,
        )
    )


@pytest.mark.parametrize(
    ("view", "base", "key", "columns"),
    [
        ("acct_vw", "acct", "acct_id", "cust_id, acct_nbr, open_dt"),
        ("acct_ods", "acct", "acct_id", "cust_id, acct_nbr, open_dt, close_dt, curr_bal_amt"),
        ("stg_d_cust", "d_cust", "cust_id", "cust_nm, email"),
    ],
)
def test_views_equal_their_base(data: Data, view: str, base: str, key: str, columns: str) -> None:
    """A view or copy has the rows of its base, column by column."""
    assert data.holds(
        sql(
            "SELECT (SELECT count(*) FROM raw.{v}) = (SELECT count(*) FROM raw.{b}) "
            "AND (SELECT count(*) FROM (SELECT {k}, {c} FROM raw.{v} "
            "EXCEPT SELECT {k}, {c} FROM raw.{b})) = 0",
            v=view,
            b=base,
            k=key,
            c=columns,
        )
    )


@pytest.mark.parametrize(
    ("table", "key", "start", "end", "flag", "base"),
    [
        ("acct_hist", "acct_id", "eff_dt", "end_dt", "curr_ind", "acct"),
        ("CUST_HIST", "CUST_ID", "VALID_FROM", "VALID_TO", "CURR_FLG", "d_cust"),
    ],
)
def test_a_history_has_one_current_row_and_no_overlap(  # ruff: ignore[too-many-parameters,too-many-positional-parameters]
    data: Data, table: str, key: str, start: str, end: str, flag: str, base: str
) -> None:
    """Each id of the base has a current row, and its versions follow each other."""
    names = {"t": table, "k": key, "s": start, "e": end, "f": flag, "b": base}
    assert data.holds(
        sql(
            "SELECT count(*) = 0 FROM raw.{b} WHERE {k} NOT IN "
            "(SELECT {k} FROM raw.{t} WHERE {f} = 'Y')",
            **names,
        )
    )
    assert data.holds(
        sql(
            "SELECT max(n) = 1 FROM (SELECT count(*) AS n FROM raw.{t} "
            "WHERE {f} = 'Y' GROUP BY {k})",
            **names,
        )
    )
    assert data.holds(
        sql("SELECT count(*) = 0 FROM raw.{t} WHERE ({f} = 'Y') != ({e} IS NULL)", **names)
    )
    assert data.holds(
        sql(
            "SELECT count(*) = 0 FROM (SELECT {e}, lead({s}) OVER w AS next FROM raw.{t} "
            "WINDOW w AS (PARTITION BY {k} ORDER BY {s})) WHERE next IS NOT NULL AND {e} >= next",
            **names,
        )
    )
    assert data.holds(
        sql("SELECT (SELECT count(*) FROM raw.{t}) > (SELECT count(*) FROM raw.{b})", **names)
    )


def test_the_current_version_is_the_base_row(data: Data) -> None:
    """The latest version of an account has its type and balance."""
    assert data.holds(
        "SELECT count(*) = 0 FROM raw.acct_hist AS h JOIN raw.acct AS a USING (acct_id) "
        "WHERE h.curr_ind = 'Y' AND (h.acct_typ_cd IS DISTINCT FROM a.acct_typ_cd "
        "OR h.curr_bal_amt IS DISTINCT FROM a.curr_bal_amt)"
    )


@pytest.mark.parametrize(
    ("table", "key", "period", "unit"),
    [
        ("acct_bal_dly", "acct_id", "as_of_dt", "day"),
        ("loan_bal_snap", "loan_id", "snap_dt", "day"),
        ("GL_BAL_MTHLY", "GL_ACCT_ID", "MONTH_END_DT", "month"),
    ],
)
def test_a_periodic_table_has_no_gaps(
    data: Data, table: str, key: str, period: str, unit: str
) -> None:
    """Each thing has every period between its first and last, once."""
    names = {"t": table, "k": key, "p": period, "u": unit}
    assert data.holds(
        sql(
            "SELECT count(*) = 0 FROM (SELECT count(*) AS n, count(DISTINCT {p}) AS d, "
            "date_diff('{u}', min({p}), max({p})) + 1 AS span FROM raw.{t} "
            "GROUP BY {k}) WHERE n != d OR d != span",
            **names,
        )
    )
    assert data.holds(
        sql("SELECT max(d) > 1 FROM (SELECT count(*) AS d FROM raw.{t} GROUP BY {k})", **names)
    )


def test_totals_equal_the_group_by(data: Data) -> None:
    """The summary says what the transactions of its account and month add up to."""
    assert data.holds(
        "SELECT count(*) = 0 FROM (SELECT acct_id, CAST(date_trunc('month', txn_dt) AS DATE) AS m, "
        "count(*) AS c, sum(txn_amt) AS s FROM raw.f_txn "
        "WHERE acct_id IS NOT NULL AND txn_dt IS NOT NULL GROUP BY 1, 2) AS g "
        "FULL JOIN raw.txn_smry AS s ON g.acct_id = s.acct_id AND g.m = s.txn_month "
        "WHERE g.c IS DISTINCT FROM s.txn_cnt OR g.s IS DISTINCT FROM s.tot_amt"
    )
    assert data.number("SELECT count(*) FROM raw.txn_smry") > 100


def test_the_arithmetic_holds(data: Data) -> None:
    """A line extends its price, and a loan has the rest to pay."""
    assert data.holds(
        "SELECT count(*) = 0 FROM raw.txn_dtl WHERE qty IS NOT NULL AND unit_price IS NOT NULL "
        "AND ext_amt IS DISTINCT FROM qty * unit_price"
    )
    assert data.holds(
        "SELECT count(*) = 0 FROM raw.loan WHERE orig_amt IS NOT NULL AND paid_amt IS NOT NULL "
        "AND remaining_amt IS DISTINCT FROM orig_amt - paid_amt"
    )


def test_no_event_comes_before_its_account_opened(data: Data) -> None:
    """Transactions and payments fall in the life of their account."""
    for table, date, key in (("f_txn", "txn_dt", "acct_id"), ("pmt", "pmt_dt", "from_acct_id")):
        assert data.number(sql("SELECT count(*) FROM raw.{t}", t=table)) > 0
        assert data.holds(
            sql(
                "SELECT count(*) = 0 FROM raw.{t} AS e JOIN raw.acct AS a ON e.{k} = a.acct_id "
                "WHERE e.{d} < a.open_dt OR e.{d} > a.close_dt",
                t=table,
                k=key,
                d=date,
            )
        )


@pytest.mark.parametrize(
    ("table", "column", "key"),
    [
        ("acct", "parent_acct_id", "acct_id"),
        ("f_txn", "orig_txn_id", "txn_id"),
        ("pmt", "from_acct_id", None),
        ("pmt", "to_acct_id", None),
    ],
)
def test_prefixed_ids_exist_at_home(data: Data, table: str, column: str, key: str | None) -> None:
    """A prefixed id holds ids of its home, and a self reference never points at its own row."""
    home = "acct" if "acct" in column else table
    assert data.overlap(table, home, column) == 1
    assert data.distinct(table, column) > 1
    if key is not None:
        assert data.holds(
            sql("SELECT count(*) = 0 FROM raw.{t} WHERE {c} = {k}", t=table, c=column, k=key)
        )


def test_a_payment_goes_between_two_accounts(data: Data) -> None:
    """Money does not move from an account to itself."""
    assert data.holds("SELECT count(*) = 0 FROM raw.pmt WHERE from_acct_id = to_acct_id")


def test_declared_tests_pass(data: Data) -> None:
    """Declared tests win over every guess."""
    assert data.holds(
        "SELECT count(*) = count(DISTINCT acct_id) AND count(acct_id) = count(*) FROM raw.acct"
    )
    assert data.overlap("f_txn", "acct", "acct_id") == 1
    assert data.holds(
        "SELECT count(*) = 0 FROM raw.card WHERE card_typ_cd NOT IN ('DEBIT', 'CREDIT')"
    )
    assert data.distinct("card", "card_typ_cd") == 2


def test_the_report_has_nothing_to_hide(
    bank: tuple[Data, GenerationReport], tmp_path: Path
) -> None:
    """The decisions name each table that they are about."""
    assert {d.table for d in bank[1].decisions} >= {
        f"s.{t}" for t in ROLES if ROLES[t][0] != "entity"
    }
    assert tmp_path.exists()
