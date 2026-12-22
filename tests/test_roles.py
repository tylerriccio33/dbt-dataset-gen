"""What the name and the columns of a table say about its rows."""

from collections.abc import Iterable, Mapping

import pytest

from dbt_dataset_gen.errors import ManifestError
from dbt_dataset_gen.inference.names import parse_name, singular
from dbt_dataset_gen.inference.roles import Roles, TableKind, infer_roles
from dbt_dataset_gen.manifest import ColumnSpec, SourceTable
from dbt_dataset_gen.meta import TableMeta
from dbt_dataset_gen.semantics import infer_type
from tests.helpers import Data, column

ACCT = "acct: acct_id cust_id open_dt sts_cd bal_amt"
HIST = "acct_hist: acct_id cust_id sts_cd eff_dt end_dt curr_ind"
BAL = "acct_bal: acct_id bal_amt upd_ts"
TXN = "txn: txn_id acct_id txn_amt txn_dt"
CUST = "cust: cust_id cust_nm"


def build(*specs: str, meta: dict[str, TableMeta] | None = None) -> Roles:
    """Return the roles of tables written as `source.name: column column`."""
    tables: dict[str, SourceTable] = {}
    for spec in specs:
        where, _, columns = spec.partition(":")
        source, _, name = where.rpartition(".")
        source = source if len(source) > 0 else "s"
        uid = f"{source}.{name}"
        specs_of = tuple(ColumnSpec(c) for c in columns.split())
        table_meta = TableMeta() if meta is None else meta.get(uid, TableMeta())
        tables[uid] = SourceTable(uid, source, name, source, name, specs_of, meta=table_meta)
    types = {u: {c.name: infer_type(c.name) for c in t.columns} for u, t in tables.items()}
    return infer_roles(tables, types)


type Case = tuple[str, list[str], str, str, str | None]

CASES: list[Case] = [
    # spec of the table, the other tables, role, entity, base
    # the thing itself, in any style
    (ACCT, [], "entity", "account", None),
    ("ACCT: ACCT_ID", [], "entity", "account", None),
    ("dim_accounts: account_id", [], "entity", "account", None),
    ("D_ACCT: ACCT_ID", [], "entity", "account", None),
    ("DimAccount: AccountId", [], "entity", "account", None),
    ("tbl_acct: acct_id", [], "entity", "account", None),
    ("T_ACCT: ACCT_ID", [], "entity", "account", None),
    ("acct_mstr: acct_id", [], "entity", "account", None),
    ("acct_master: acct_id", [ACCT], "entity", "account", None),
    ("raw_acct: acct_id", [], "entity", "account", None),
    ("src_acct: acct_id", [], "entity", "account", None),
    ("stg_acct: acct_id", [], "entity", "account", None),
    ("acct_v2: acct_id", [], "entity", "account", None),
    ("acct_20240101: acct_id", [], "entity", "account", None),
    ("branches: branch_id branch_nm", [], "entity", "branch", None),
    ("addresses: address_id", [], "entity", "address", None),
    # events
    ("fact_txn: txn_id", [], "event", "transaction", None),
    ("F_TXN: TXN_ID", [], "event", "transaction", None),
    ("FctTrans: TransId", [], "event", "transaction", None),
    ("txn_mstr: txn_id", [], "event", "transaction", None),
    ("fact_loan_appl: appl_id", [], "event", "loan_application", None),
    ("payments: payment_id", [], "event", "payment", None),
    ("txn_dly: txn_id acct_id txn_dt", [], "event", "transaction", None),
    # copies
    ("acct_vw: acct_id cust_id", [ACCT], "copy", "account", "s.acct"),
    ("vw_acct: acct_id cust_id", [ACCT], "copy", "account", "s.acct"),
    ("V_ACCT: ACCT_ID CUST_ID", [ACCT], "copy", "account", "s.acct"),
    ("acct_bkp: acct_id cust_id", [ACCT], "copy", "account", "s.acct"),
    ("acct_bkp_20240101: acct_id cust_id", [ACCT], "copy", "account", "s.acct"),
    ("AcctBkp20240101: AcctId CustId", [ACCT], "copy", "account", "s.acct"),
    (
        "acct_bkp_20240101: acct_id cust_id",
        [ACCT, "acct_bkp: acct_id cust_id"],
        "copy",
        "account",
        "s.acct_bkp",
    ),
    ("acct_2024_01_01: acct_id cust_id", [ACCT], "copy", "account", "s.acct"),
    ("acct_v2: acct_id cust_id", [ACCT], "copy", "account", "s.acct"),
    ("tmp_acct: acct_id cust_id", [ACCT], "copy", "account", "s.acct"),
    ("stg_acct: acct_id cust_id", [ACCT], "copy", "account", "s.acct"),
    ("stg_acct: acct_id cust_id", ["raw_acct: acct_id cust_id"], "copy", "account", "s.raw_acct"),
    ("raw_acct: acct_id cust_id", ["stg_acct: acct_id cust_id"], "entity", "account", None),
    ("stg_acct_hist: acct_id cust_id", [ACCT, HIST], "copy", "account", "s.acct_hist"),
    ("stg_acct_hist: acct_id cust_id", [ACCT], "history", "account", "s.acct"),
    ("acct_vw: acct_id", [], "copy", "account", None),
    ("acct_arch: acct_id", [], "copy", "account", None),
    ("acct_old: acct_id cust_id", [ACCT], "copy", "account", "s.acct"),
    # histories
    (HIST, [], "history", "account", None),
    (HIST, [ACCT], "history", "account", "s.acct"),
    ("ACCT_HIST: ACCT_ID", [ACCT], "history", "account", "s.acct"),
    ("AcctHist: AcctId", ["dim_accounts: account_id"], "history", "account", "s.dim_accounts"),
    ("hist_acct: acct_id", [ACCT], "history", "account", "s.acct"),
    ("accounts_history: acct_id", ["tbl_acct: acct_id"], "history", "account", "s.tbl_acct"),
    ("acct_scd2: acct_id", [ACCT], "history", "account", "s.acct"),
    ("status_history: acct_id sts_cd", [], "history", "status", None),
    ("acct_sts_hist: acct_id sts_cd", [ACCT], "history", "account_status", "s.acct"),
    ("acct_hist: acct_id", ["raw_acct: acct_id"], "history", "account", "s.raw_acct"),
    ("acct_hist: acct_id", [ACCT, "acct_bkp: acct_id"], "history", "account", "s.acct"),
    ("acct_audit: acct_id audit_dt", [ACCT], "history", "account", "s.acct"),
    ("acct_log: acct_id msg", [ACCT], "history", "account", "s.acct"),
    ("acct_chg: acct_id eff_dt end_dt", [], "history", "account", None),
    ("acct_dim: acct_id eff_dt end_dt", ["acct: acct_id"], "history", "account", "s.acct"),
    # periodic tables
    ("acct_bal_dly: acct_id bal_dt bal_amt", [ACCT], "periodic", "account_balance", "s.acct"),
    (
        "acct_bal_dly: acct_id bal_dt bal_amt",
        [ACCT, BAL],
        "periodic",
        "account_balance",
        "s.acct_bal",
    ),
    ("dly_acct_bal: acct_id bal_dt", [BAL], "periodic", "account_balance", "s.acct_bal"),
    ("AcctBalDaily: AcctId AsOfDate", [BAL], "periodic", "account_balance", "s.acct_bal"),
    ("acct_bal_eom: acct_id period_cd", [], "periodic", "account_balance", None),
    ("monthly_acct_smry: acct_id mth_dt", [ACCT], "periodic", "account", "s.acct"),
    ("position_snapshot: position_id as_of_dt", [], "periodic", "position", None),
    (
        "acct_bal_dly_vw: acct_id bal_dt",
        [ACCT, BAL, "acct_bal_dly: acct_id bal_dt"],
        "copy",
        "account_balance",
        "s.acct_bal_dly",
    ),
    ("acct_bal_dly_vw: acct_id bal_dt", [ACCT, BAL], "periodic", "account_balance", "s.acct_bal"),
    # the id of the grain names the thing
    (
        "GL_BAL_MTHLY: GL_ACCT_ID PERIOD_END_DT BAL_AMT",
        ["GL_ACCT: GL_ACCT_ID ACCT_NM"],
        "periodic",
        "gl_balance",
        "s.GL_ACCT",
    ),
    (
        "loan_mthly: loan_id mth_end_dt",
        ["loan: loan_id curr_bal_amt"],
        "periodic",
        "loan",
        "s.loan",
    ),
    # bridges
    ("cust_acct_xref: cust_id acct_id", [ACCT, CUST], "bridge", "customer_account", None),
    ("cust_acct_x_ref: cust_id acct_id", [], "bridge", "customer_account", None),
    ("cust_acct_map: cust_id acct_id", [], "bridge", "customer_account", None),
    ("brdg_cust_acct: cust_key acct_key", [], "bridge", "customer_account", None),
    ("cust_relationship: cust_id rel_cust_id", [], "bridge", "customer", None),
    # details and totals
    ("order_line: order_id sku", ["orders: order_id"], "detail", "order", "s.orders"),
    ("order_line_item: order_id line_nbr", [], "detail", "order", None),
    ("txn_dtl: txn_id amt", [TXN], "detail", "transaction", "s.txn"),
    (
        "order_item: order_id item_id qty",
        ["order_header: order_id cust_id"],
        "detail",
        "order",
        "s.order_header",
    ),
    (
        "order_item: order_id line_id qty",
        ["order_header: order_id cust_id"],
        "detail",
        "order",
        "s.order_header",
    ),
    ("txn_dtl: txn_dtl_id txn_id ln_no", [TXN], "detail", "transaction", "s.txn"),
    ("txn_smry: acct_id txn_cnt", [TXN], "aggregate", "transaction", "s.txn"),
    (
        "acct_txn_smry: acct_id txn_cnt",
        [TXN, ACCT],
        "aggregate",
        "account_transaction",
        "s.acct",
    ),
    ("agg_sales: region_cd total_amt", [], "aggregate", "sale", None),
    ("acct_bal_mtd: acct_id bal_amt", [BAL], "aggregate", "account_balance", "s.acct_bal"),
    ("txn_ytd: acct_id txn_cnt", [TXN], "aggregate", "transaction", "s.txn"),
    # an aggregate that no name connects to its detail takes the table that has its ids
    (
        "store_rollup: store_id sale_cnt",
        ["pos_sale: store_id sale_amt"],
        "aggregate",
        "store",
        "s.pos_sale",
    ),
    ("store_rollup: store_id sale_cnt", ["pos_sale: sale_amt"], "aggregate", "store", None),
    ("store_rollup: sale_cnt", ["pos_sale: store_id sale_amt"], "aggregate", "store", None),
    (
        "store_rollup: store_id sale_cnt",
        ["store_lkp: store_id store_nm"],
        "aggregate",
        "store",
        None,
    ),
    ("login_evt: user_id", [], "event", "login_event", None),
    ("txn_sum: acct_id txn_cnt", [TXN], "aggregate", "transaction", "s.txn"),
    # lookups
    ("acct_typ_lkp: acct_typ_cd acct_typ_desc", [], "lookup", "account_type", None),
    ("lkp_acct_typ: cd desc", [ACCT], "lookup", "account_type", None),
    ("LKP_ACCT_TYP: ACCT_TYP_CD", [], "lookup", "account_type", None),
    ("ref_acct_typ: acct_typ_cd desc", [], "lookup", "account_type", None),
    ("acct_lkp: acct_id acct_ref_nbr", [ACCT], "entity", "account", None),
    ("acct_lkp: acct_id acct_ref_nbr", [], "lookup", "account", None),
    ("cust_lkp: cust_cd cust_nm", [CUST], "lookup", "customer", None),
    ("ref_country: country_id nm", ["country: country_id country_nm"], "lookup", "country", None),
    ("ref_currency: curr_cd decimals_nbr", [], "lookup", "currency", None),
    ("acct_typ_cd: acct_typ_cd acct_typ_desc", [], "lookup", "account_type", None),
    ("txn_codes: txn_cd txn_desc", [TXN], "lookup", "transaction", None),
    ("ref_code: code_type code code_desc", [], "lookup", "code", None),
    ("country: country_cd country_nm", [], "lookup", "country", None),
    ("acct_status: acct_sts_cd sts_desc", [ACCT], "lookup", "account_status", None),
    # traps: a word that means something else
    ("card_type: card_type_cd card_type_desc", [], "lookup", "card_type", None),
    ("product_type: product_type_id name", [], "lookup", "product_type", None),
    ("card_type: card_id card_type_cd card_type_desc", [], "entity", "card_type", None),
    ("product_type: product_id score", [], "entity", "product_type", None),
    ("credit_line: credit_line_id cust_id", [], "entity", "credit_line", None),
    ("credit_line: cust_id limit_amt", ["credit: cust_id"], "entity", "credit_line", None),
    ("line_of_credit: loc_id", [], "entity", "line_of_credit", None),
    ("credit_line_hist: credit_line_id", [], "history", "credit_line", None),
    ("audit: audit_id user_nm", [], "entity", "audit", None),
    ("audit_firm: firm_id", [], "entity", "audit_firm", None),
    ("gl_detail: gl_detail_id amt", [], "entity", "gl_detail", None),
    ("gl_detail: gl_id line_nbr amt", [], "detail", "gl", None),
    ("payment_order: payment_order_id", [], "event", "payment_order", None),
    ("item: item_id", [], "entity", "item", None),
    ("map: id x", [], "entity", "map", None),
    ("heat_map: heat_map_id value", [], "entity", "heat_map", None),
    ("log: id msg", [], "entity", "log", None),
    ("api_log: id msg", [], "event", "api_log", None),
    ("change_log: id msg", [], "event", "change_log", None),
    ("position: position_id qty", [], "entity", "position", None),
    ("summary: id total_amt", [], "entity", "summary", None),
    ("statement: stmt_id", [], "entity", "statement", None),
    ("ref_rate: ref_rate_cd rate_dt rate_pct", [], "entity", "ref_rate", None),
    ("ref_rate: rate_cd rate_nm eff_dt rate", [], "entity", "ref_rate", None),
    ("view: view_id", [], "entity", "view", None),
    ("page_view: page_view_id page_id", ["page: page_id"], "entity", "page_view", None),
    ("page_view: page_view_id page_id", [], "entity", "page_view", None),
    ("raw_material: raw_material_id", ["material: id"], "entity", "raw_material", None),
    ("source_system: source_system_id", [], "entity", "source_system", None),
    ("form_1099: form_id", [], "entity", "form_1099", None),
    ("loan_stage: loan_stage_id", [], "entity", "loan_stage", None),
    ("acct_sum: acct_id", [ACCT], "entity", "account_sum", None),
    ("dly_rate_file: rate_pct", [], "entity", "rate_file", None),
    ("acct_status: acct_id acct_sts_cd sts_desc", [], "entity", "account_status", None),
    ("products: product_cd product_nm", [], "entity", "product", None),
    ("hist: x", [], "entity", "hist", None),
    ("___: x", [], "entity", "___", None),
]


@pytest.mark.parametrize(("spec", "others", "role", "entity", "base"), CASES)
def test_role_entity_and_base(
    spec: str, others: list[str], role: str, entity: str, base: str | None
) -> None:
    """The name of a table, its columns and the other tables decide what it is."""
    uid = f"s.{spec.partition(':')[0]}"
    for order in ([spec, *others], [*others, spec]):
        kind = build(*order).kinds[uid]
        assert (str(kind.role), "_".join(kind.entity), kind.base) == (role, entity, base)


def test_an_aggregate_takes_the_largest_table_with_its_ids() -> None:
    """Without a name to follow, the table with the most rows asked for wins, then an event."""
    small, large = "visit: store_id", "pos_txn: store_id"
    tables = {s.partition(":")[0]: s for s in (small, large, "store_rollup: store_id sale_cnt")}
    for counts in ({"s.visit": 5}, {"s.pos_txn": 5, "s.visit": 1}):
        kinds = _with_counts(tables.values(), counts)
        assert kinds["s.store_rollup"].base == max(counts, key=lambda k: counts[k])
    assert _with_counts(tables.values(), {})["s.store_rollup"].base == "s.pos_txn"
    named = _with_counts(["store: store_id", *tables.values()], {})
    assert named["s.store_rollup"].base == "s.store"


def _with_counts(specs: Iterable[str], counts: dict[str, int]) -> Mapping[str, TableKind]:
    tables: dict[str, SourceTable] = {}
    for spec in specs:
        name, _, columns = spec.partition(":")
        uid = f"s.{name}"
        tables[uid] = SourceTable(
            uid, "s", name, "s", name, tuple(ColumnSpec(c) for c in columns.split())
        )
    types = {u: {c.name: infer_type(c.name) for c in t.columns} for u, t in tables.items()}
    return infer_roles(tables, types, counts).kinds


def test_names_in_several_sources() -> None:
    """Tables with the same name belong to the base of their own source."""
    roles = build("a.acct: acct_id", "b.acct: acct_id", "b.acct_hist: acct_id eff_dt end_dt")
    assert roles.kinds["b.acct_hist"].base == "b.acct"
    assert roles.kinds["a.acct"].role == roles.kinds["b.acct"].role == "entity"


def test_copy_owns_what_its_base_owns(data: Data) -> None:
    """A copy has its own id and that of its base, and the other ids repeat."""
    ids = [column(n, "integer") for n in ("acct_id", "cust_id")]
    _ = data.run({"acct": ids, "acct_bkp": [*ids, column("acct_bkp_id", "integer")]})
    for name in ("acct_id", "acct_bkp_id"):
        assert data.has_unique_ids("acct_bkp", name, 100)
    assert data.distinct("acct_bkp", "cust_id") < 100
    assert data.overlap("acct_bkp", "acct", "acct_id") == 1


def test_only_derived_tables(data: Data) -> None:
    """Without the table of the thing, derived tables still join to each other."""
    _ = data.run(
        {
            "acct_hist": [column("acct_id", "integer"), column("eff_dt", "date")],
            "acct_bal_dly": [column("acct_id", "integer"), column("bal_dt", "date")],
            "cust_acct_xref": [column("acct_id", "integer"), column("cust_id", "integer")],
        }
    )
    sizes = {
        t: data.distinct(t, "acct_id") for t in ("acct_hist", "acct_bal_dly", "cust_acct_xref")
    }
    assert all(1 < n < 100 for n in sizes.values())
    shared = (
        "SELECT count(*) FROM raw.acct_hist AS h JOIN raw.acct_bal_dly AS b USING (acct_id) "
        "JOIN raw.cust_acct_xref AS x USING (acct_id)"
    )
    assert data.number(shared) > 0


def test_fact_and_master_own_their_ids(data: Data) -> None:
    """A prefix or a suffix does not hide what a table is about."""
    tables = {
        "fact_txn": [column("txn_id", "integer"), column("acct_id", "integer")],
        "acct_mstr": [column("acct_id", "integer")],
        "txn_smry": [column("txn_id", "integer"), column("tot_amt", "decimal(9,2)")],
    }
    report = data.run(tables)
    assert data.has_unique_ids("fact_txn", "txn_id", 500)
    assert data.has_unique_ids("acct_mstr", "acct_id", 100)
    assert data.overlap("fact_txn", "acct_mstr", "acct_id") == 1
    assert "s.fact_txn.txn_id: unique (the table is named after it)" in map(str, report.decisions)


def test_chain_of_bases() -> None:
    """A copy of a history repeats things as the history does."""
    roles = build(ACCT, HIST, "stg_acct_hist: acct_id eff_dt end_dt", "cust_bkp: cust_id")
    assert roles.kinds["s.stg_acct_hist"].base == "s.acct_hist"
    assert roles.kinds["s.acct_hist"].base == "s.acct"
    assert roles.repeats_things("s.stg_acct_hist")
    assert not roles.repeats_things("s.cust_bkp")


@pytest.mark.parametrize(
    ("meta", "role", "base", "lines"),
    [
        (TableMeta("history"), "history", "s.acct",
         ["history, based on s.acct (its meta says so)"]),
        (TableMeta("copy", "s.cust"), "copy", "s.cust",
         ["copy, based on s.cust (its meta says so)"]),
        (TableMeta(None, "s.cust"), "copy", "s.cust",
         ["copy, based on s.cust (its meta says so)"]),
        (TableMeta("copy", "x.y"), "copy", None,
         ["copy (its meta says so; x.y is not selected)"]),
        (TableMeta("none"), "entity", None, ["entity (its meta turns the roles off)"]),
        (TableMeta("event"), "event", None, ["event (its meta says so)"]),
    ],
)  # fmt: skip
def test_role_from_the_meta(meta: TableMeta, role: str, base: str | None, lines: list[str]) -> None:
    """The meta of a table decides its role and its base, whatever the name says."""
    kind = build(ACCT, CUST, "acct_extra: acct_id", meta={"s.acct_extra": meta}).kinds[
        "s.acct_extra"
    ]
    assert (str(kind.role), kind.base) == (role, base)
    assert [str(d) for d in kind.decisions] == [f"s.acct_extra: {line}" for line in lines]


def test_base_from_the_meta_keeps_the_named_role() -> None:
    """A table named as a history stays one if the meta only gives its base."""
    kinds = build(ACCT, CUST, HIST, meta={"s.acct_hist": TableMeta(None, "s.cust")}).kinds
    assert (kinds["s.acct_hist"].role, kinds["s.acct_hist"].base) == ("history", "s.cust")


def test_cycles() -> None:
    """An inferred base gives way to one from the meta, and two from the meta are an error."""
    meta = {"s.acct": TableMeta("copy", "s.acct_hist")}
    kinds = build(ACCT, HIST, meta=meta).kinds
    assert (kinds["s.acct"].base, kinds["s.acct_hist"].base) == ("s.acct_hist", None)
    rejected = [str(d) for d in kinds["s.acct_hist"].decisions if d.rejected]
    assert len(rejected) == 1
    assert "would form a cycle" in rejected[0]
    both = meta | {"s.acct_hist": TableMeta("history", "s.acct")}
    with pytest.raises(ManifestError, match="forms a cycle"):
        _ = build(ACCT, HIST, meta=both)


@pytest.mark.parametrize(
    ("spec", "line"),
    [
        ("acct_smry: acct_id memo", "not an aggregate (smry marks one; no column holds a total)"),
        ("claim_total: x_amt", "not an aggregate (total marks one; there is no table"),
        ("country: country_id country_nm", "not a lookup (one row per country_id; country_nm"),
        (
            "txn_dtl: memo",
            "not a detail (dtl marks one; it has no line number and no id of a parent table)",
        ),
    ],
)
def test_rejected_roles(spec: str, line: str) -> None:
    """A word that the columns contradict is a rejected decision."""
    kind = next(iter(build(spec).kinds.values()))
    assert any(line in str(d) and d.rejected for d in kind.decisions)


@pytest.mark.parametrize(
    ("word", "expected"),
    [
        ("accounts", "account"),
        ("statuses", "status"),
        ("status", "status"),
        ("currencies", "currency"),
        ("address", "address"),
        ("basis", "basis"),
        ("branches", "branch"),
        ("gas", "gas"),
        ("", ""),
    ],
)
def test_singular(word: str, expected: str) -> None:
    """Only real plurals lose their ending."""
    assert singular(word) == expected


def test_name_parts() -> None:
    """Marker words come off at both ends, but a name never disappears."""
    name = parse_name("RAW_AcctBal_DLY_vw")
    assert name.core == ("account", "balance")
    assert {p.kind for p in name.parts} >= {"day"}
    assert parse_name("hist").core == ("hist",)
    assert parse_name("stg_raw_bkp").core != ()
