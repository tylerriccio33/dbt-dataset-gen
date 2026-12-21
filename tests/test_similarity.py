"""Tables that derive from another by the columns they share, when the name does not say so."""

import pytest

from dbt_dataset_gen.inference.evidence import Subject
from dbt_dataset_gen.inference.markers import TableRole
from dbt_dataset_gen.inference.names import parse_name
from dbt_dataset_gen.inference.roles import infer_roles
from dbt_dataset_gen.inference.similarity import compare
from dbt_dataset_gen.manifest import ColumnSpec, SourceTable
from dbt_dataset_gen.meta import TableMeta
from dbt_dataset_gen.semantics import infer_type
from dbt_dataset_gen.types import SqlType, parse_type
from tests.helpers import Data, column
from tests.test_roles import build

ACCT = "acct: acct_id cust_id acct_nm open_dt sts_cd bal_amt acct_typ_cd"
SAME = "acct_id cust_id acct_nm open_dt sts_cd bal_amt acct_typ_cd"
VERSIONS = f"{SAME} eff_dt end_dt curr_ind"

type Pair = tuple[str, str, str | None, str | None]

PAIRS: list[Pair] = [
    # spec of a table, the other table, and the role and base that the first one gets
    (f"acct_curr: {SAME} load_dt", ACCT, "copy", "s.acct"),
    (f"acct_t2: {SAME}", ACCT, "copy", "s.acct"),
    ("acct_extract: acct_id acct_nm open_dt bal_amt", ACCT, "copy", "s.acct"),
    (f"account_ods: {SAME}", ACCT, "copy", "s.acct"),
    (f"crm_acct: {SAME} etl_batch_id src_sys_cd", ACCT, "copy", "s.acct"),
    (f"acct_pii_masked: {SAME}", ACCT, "copy", "s.acct"),
    (f"acct_new: {SAME}", ACCT, "copy", "s.acct"),
    (f"wrk_acct: {SAME} created_ts upd_ts", ACCT, "copy", "s.acct"),
    (f"ACCT_FINAL: {SAME.upper()}", ACCT, "copy", "s.acct"),
    ("AcctFinal: AcctId CustId AcctNm OpenDt StsCd BalAmt AcctTypCd", ACCT, "copy", "s.acct"),
    (f"acct_t2: {SAME} as_of_dt", ACCT, "periodic", "s.acct"),
    (f"wrk_t2: {VERSIONS}", ACCT, "history", "s.acct"),
    (f"acct_hist: {VERSIONS}", ACCT, "history", "s.acct"),
    # traps
    ("cust: cust_id created_ts status_cd name", "acct: acct_id cust_id created_ts status_cd name",
     "entity", None),
    ("acct: acct_id cust_id created_ts status_cd name", "cust: cust_id created_ts status_cd name",
     "entity", None),
    ("loan: loan_id acct_id open_dt bal_amt int_rt sts_cd prod_cd",
     "deposit: deposit_id acct_id open_dt bal_amt int_rt sts_cd prod_cd", "entity", None),
    ("txn: txn_id acct_id amt post_dt", "pmt: pmt_id acct_id amt post_dt", "event", None),
    ("pmt: pmt_id acct_id amt post_dt", "txn: txn_id acct_id amt post_dt", "event", None),
    ("txn: txn_id acct_id txn_amt txn_dt", "txn_dtl: txn_id ln_no txn_amt", "event", None),
    ("txn_dtl: txn_id ln_no txn_amt", "txn: txn_id acct_id txn_amt txn_dt", "detail", "s.txn"),
    ("fact_txn: txn_id acct_id txn_amt", "dim_acct: acct_id acct_nm open_dt", "event", None),
    ("txn: txn_id acct_id txn_amt", "acct: acct_id acct_nm open_dt", "event", None),
    ("acct: acct_id acct_nm open_dt", "txn: txn_id acct_id txn_amt", "entity", None),
    ("acct_x: acct_id acct_nm", ACCT, "entity", None),
    ("foo: id name created_ts status_cd", "bar: id name created_ts status_cd", "entity", None),
    ("acct_typ: acct_typ_cd acct_typ_desc", ACCT, "lookup", None),
    (ACCT, "acct_typ: acct_typ_cd acct_typ_desc", "entity", None),
    ("link: a_id b_id c_id", "other: b_id a_id c_id", "entity", None),
    (f"acct_t2: {SAME} memo_txt", ACCT, "entity", None),
    (f"acct_t2: {SAME} as_of_dt memo_txt", ACCT, "entity", None),
    ("txn_t2: txn_id acct_id txn_amt memo_txt as_of_dt",
     "txn: txn_id acct_id txn_amt memo_txt", "entity", None),
    ("acct_bal: acct_id bal_amt upd_ts", ACCT, "entity", None),
]  # fmt: skip


@pytest.mark.parametrize(("spec", "other", "role", "base"), PAIRS)
def test_pairs(spec: str, other: str, role: str | None, base: str | None) -> None:
    """The columns that two tables share give a base only where they leave little doubt."""
    uid = f"s.{spec.partition(':')[0]}"
    for order in ([spec, other], [other, spec]):
        kind = build(*order).kinds[uid]
        assert (str(kind.role), kind.base) == (role, base)


def test_the_base_never_derives() -> None:
    """Of a pair alike, the plain one is the base, whatever the order."""
    for order in ([ACCT, f"crm_acct: {SAME}"], [f"crm_acct: {SAME}", ACCT]):
        kinds = build(*order).kinds
        assert (kinds["s.acct"].base, kinds["s.crm_acct"].base) == (None, "s.acct")
        lost = [str(d) for d in kinds["s.acct"].decisions if d.rejected]
        expected = (
            "s.acct: not derived from s.crm_acct (shares 7 of 7 columns with s.crm_acct; "
            "score 1.00; acct_id is the id of s.crm_acct; rare columns acct_typ_cd, bal_amt, "
            "open_dt; s.acct is the better base: its name is shorter)"
        )
        assert lost == [expected]


def test_ties_go_to_the_first_name() -> None:
    """Two tables alike in every way: the one that comes first by name is the base."""
    for order in ([f"a.acct: {SAME}", f"b.acct: {SAME}"], [f"b.acct: {SAME}", f"a.acct: {SAME}"]):
        kinds = build(*order).kinds
        assert (kinds["a.acct"].base, kinds["b.acct"].base) == (None, "a.acct")
        assert "comes first by name" in str(kinds["a.acct"].decisions[-1])


def test_no_chains() -> None:
    """Tables alike all derive from the same base, never from each other."""
    kinds = build(ACCT, f"crm_acct: {SAME}", f"wrk_acct: {SAME}", f"acct_vw: {SAME}").kinds
    assert {u: k.base for u, k in kinds.items()} == {
        "s.acct": None,
        "s.crm_acct": "s.acct",
        "s.wrk_acct": "s.acct",
        "s.acct_vw": "s.acct",
    }
    lost = [str(d) for d in kinds["s.wrk_acct"].decisions if d.rejected]
    assert any("s.acct fits better" in line for line in lost)
    lost = [str(d) for d in kinds["s.acct"].decisions if d.rejected]
    assert any("it is the base of s.crm_acct" in line for line in lost)


def test_the_base_of_another() -> None:
    """A table that is the base of another derives from nothing itself."""
    kinds = build(f"xyz: {SAME} memo_txt", f"crm_acct: {SAME}", ACCT).kinds
    assert kinds["s.crm_acct"].base == "s.acct"
    kinds = build(f"crm_acct: {SAME}", f"acct_t2: {SAME}").kinds
    assert (kinds["s.crm_acct"].base, kinds["s.acct_t2"].base) == (None, "s.crm_acct")
    lost = [str(d) for d in kinds["s.crm_acct"].decisions if d.rejected]
    assert lost[0].endswith("s.acct_t2 has no id of its own)")


def test_words_and_meta_win() -> None:
    """Similarity never overrides a word in the name or the meta."""
    meta = {"s.crm_acct": TableMeta("none"), "s.acct_bkp": TableMeta("entity")}
    kinds = build(ACCT, f"crm_acct: {SAME}", f"acct_bkp: {SAME}", meta=meta).kinds
    assert (kinds["s.crm_acct"].role, kinds["s.crm_acct"].base) == ("entity", None)
    assert (kinds["s.acct_bkp"].role, kinds["s.acct_bkp"].base) == ("entity", None)
    kinds = build(ACCT, f"crm_acct: {SAME}", meta={"s.acct": TableMeta("none")}).kinds
    assert kinds["s.crm_acct"].base is None
    kinds = build(f"dim_acct: {SAME}", ACCT).kinds
    assert (kinds["s.dim_acct"].base, kinds["s.acct"].base) == (None, "s.dim_acct")


def test_rows_make_a_better_base() -> None:
    """With rows asked for, the table with more rows is the base."""
    tables = {
        f"s.{n}": SourceTable(f"s.{n}", "s", n, "s", n, tuple(ColumnSpec(c) for c in SAME.split()))
        for n in ("crm_acct", "wrk_acct")
    }
    types = {u: {c.name: infer_type(c.name) for c in t.columns} for u, t in tables.items()}
    kinds = infer_roles(tables, types, {"s.wrk_acct": 500}).kinds
    assert (kinds["s.crm_acct"].base, kinds["s.wrk_acct"].base) == ("s.wrk_acct", None)
    assert "it has more rows" in str(kinds["s.wrk_acct"].decisions[-1])


def test_types_must_agree() -> None:
    """A column of the same name but another kind of value is no shared one."""
    kinds = build(ACCT, f"acct_t2: {SAME}").kinds
    assert kinds["s.acct_t2"].base == "s.acct"

    def subject(name: str, kinds: str) -> Subject:
        names = SAME.split()
        table = SourceTable(name, "s", name, "s", name, tuple(ColumnSpec(n) for n in names))
        typed = dict(zip(names, kinds.split(), strict=True))
        return Subject(table, parse_name(name), {n: _typed(t) for n, t in typed.items()})

    acct = subject("acct", "int int varchar date varchar decimal varchar")
    other = subject("acct_t2", "int int varchar boolean varchar date varchar")
    weights = dict.fromkeys(other.names, 1.0)
    found = compare(other, acct, weights, TableRole.ENTITY)
    assert found is not None
    assert found.extra == ("open_date", "balance_amount")


def _typed(text: str) -> SqlType:
    found = parse_type(text)
    assert found is not None
    return found


def test_copy_alike_end_to_end(data: Data) -> None:
    """A copy found by its columns has the rows of its base."""
    columns = [
        column("acct_id", "integer"),
        column("acct_nm", "varchar"),
        column("open_dt", "date"),
        column("bal_amt", "decimal(12,2)"),
    ]
    tables = {"acct": columns, "ACCT_FINAL": [*columns, column("load_dt", "date")]}
    report = data.run(tables, null_rate=0.0)
    same = (
        'SELECT count(*) FROM raw.acct a JOIN raw."ACCT_FINAL" f '
        "USING (acct_id, acct_nm, open_dt, bal_amt)"
    )
    assert data.number(same) == 100
    assert any(
        str(d).startswith("s.ACCT_FINAL: copy, based on s.acct (shares 4 of 4 columns")
        for d in report.decisions
    )


def test_periodic_alike_end_to_end(data: Data) -> None:
    """A table with the columns of its base and a period has a row per thing and period."""
    columns = [column("acct_id", "integer"), column("acct_nm", "varchar")]
    _ = data.run({"acct": columns, "acct_t2": [*columns, column("as_of_dt", "date")]}, rows=20)
    per = "SELECT count(*) - count(DISTINCT (acct_id, as_of_dt)) FROM raw.acct_t2"
    assert data.number(per) == 0
    assert data.number("SELECT count(*) FROM raw.acct_t2") == 200
    assert data.overlap("acct_t2", "acct", "acct_id") == 1
