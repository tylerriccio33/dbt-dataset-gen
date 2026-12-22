"""A bank warehouse of 24 source tables, in the naming styles of real warehouses."""

from itertools import starmap

from tests.helpers import Spec, Table, Tables, column, relationship

UNIQUE_NOT_NULL = ("unique", "not_null")


def _cols(*names: str) -> list[Spec]:
    """Return columns from `name:type` words."""
    return list(starmap(column, (word.split(":") for word in names)))


def warehouse() -> Tables:
    """Return the source tables of the bank."""
    acct = [
        column("acct_id", "integer", tests=UNIQUE_NOT_NULL),
        *_cols(
            "cust_id:integer",
            "prod_id:integer",
            "branch_id:integer",
            "parent_acct_id:integer",
            "acct_nbr:varchar",
            "acct_typ_cd:varchar",
            "acct_typ_desc:varchar",
            "ccy_cd:varchar",
            "open_dt:date",
            "close_dt:date",
            "curr_bal_amt:decimal(14,2)",
            "active_ind:varchar",
        ),
    ]
    txn = [
        column("txn_id", "integer"),
        column("acct_id", "integer", tests=(relationship("acct", "acct_id"),)),
        *_cols(
            "orig_txn_id:integer",
            "txn_dt:date",
            "txn_amt:decimal(12,2)",
            "txn_typ_cd:varchar",
            "txn_typ_desc:varchar",
            "dr_cr_ind:varchar",
        ),
    ]
    return {
        "d_cust": _cols(
            "cust_id:integer",
            "cust_nm:varchar",
            "cust_typ_cd:varchar",
            "birth_dt:date",
            "open_dt:date",
            "close_dt:date",
            "email:varchar",
        ),
        "d_prod": _cols("prod_id:integer", "prod_nm:varchar", "prod_typ_cd:varchar"),
        "d_branch": _cols("branch_id:integer", "branch_nm:varchar", "region_cd:varchar"),
        "GL_ACCT": _cols("GL_ACCT_ID:integer", "GL_ACCT_NM:varchar", "GL_TYP_CD:varchar"),
        "acct": acct,
        "acct_ods": [*acct, *_cols("load_dt:date", "src_sys_cd:varchar")],
        "acct_vw": _cols("acct_id:integer", "cust_id:integer", "acct_nbr:varchar", "open_dt:date"),
        "stg_d_cust": _cols("cust_id:integer", "cust_nm:varchar", "email:varchar"),
        "card": [
            column("card_id", "integer"),
            column(
                "card_typ_cd",
                "varchar",
                tests=(("accepted_values", {"values": ["DEBIT", "CREDIT"]}),),
            ),
            *_cols(
                "acct_id:integer",
                "card_nbr:varchar",
                "issue_dt:date",
                "expiry_dt:date",
                "active_ind:varchar",
            ),
        ],
        "loan": _cols(
            "loan_id:integer",
            "acct_id:integer",
            "orig_amt:decimal(14,2)",
            "paid_amt:decimal(14,2)",
            "remaining_amt:decimal(14,2)",
            "open_dt:date",
            "mat_dt:date",
        ),
        "collateral": _cols(
            "collateral_id:integer",
            "loan_id:integer",
            "coll_typ_cd:varchar",
            "coll_val_amt:decimal(14,2)",
        ),
        "f_txn": txn,
        "pmt": _cols(
            "pmt_id:integer",
            "from_acct_id:integer",
            "to_acct_id:integer",
            "pmt_dt:date",
            "pmt_amt:decimal(12,2)",
        ),
        "txn_typ_lkp": _cols("txn_typ_cd:varchar", "txn_typ_desc:varchar"),
        "acct_typ_lkp": _cols("acct_typ_cd:varchar", "acct_typ_desc:varchar"),
        "acct_hist": _cols(
            "acct_id:integer",
            "eff_dt:date",
            "end_dt:date",
            "curr_ind:varchar",
            "acct_typ_cd:varchar",
            "curr_bal_amt:decimal(14,2)",
        ),
        "CUST_HIST": _cols(
            "CUST_ID:integer",
            "VALID_FROM:date",
            "VALID_TO:date",
            "CURR_FLG:varchar",
            "CUST_NM:varchar",
        ),
        "acct_bal_dly": _cols("acct_id:integer", "as_of_dt:date", "bal_amt:decimal(14,2)"),
        "GL_BAL_MTHLY": _cols("GL_ACCT_ID:integer", "MONTH_END_DT:date", "BAL_AMT:decimal(16,2)"),
        "loan_bal_snap": _cols("loan_id:integer", "snap_dt:date", "bal_amt:decimal(14,2)"),
        "cust_acct_xref": _cols("cust_id:integer", "acct_id:integer", "rel_typ_cd:varchar"),
        "txn_dtl": _cols(
            "txn_id:integer",
            "line_nbr:integer",
            "qty:integer",
            "unit_price:decimal(10,2)",
            "ext_amt:decimal(14,2)",
        ),
        "txn_smry": _cols(
            "acct_id:integer",
            "txn_month:date",
            "txn_cnt:integer",
            "tot_amt:decimal(14,2)",
        ),
        "raw_branch_load": Table(_cols("branch_id:integer", "load_dt:date"), {"role": "none"}),
    }
