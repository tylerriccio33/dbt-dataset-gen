import pytest

from dbt_dataset_gen.inference.vocabulary import ABBREVIATIONS, AMBIGUOUS
from dbt_dataset_gen.inference.words import is_code, is_flag, is_id, is_rare_event, normalize


@pytest.mark.parametrize(
    ("name", "words"),
    [
        ("ACCT_NBR", "account_number"),
        ("AcctNbr", "account_number"),
        ("dim_accts", "dim_accounts"),
        ("addr2", "address2"),
        ("addr_ln_1", "address_line_1"),
        ("ln_amt", "loan_amount"),
        ("ln_seq", "ln_sequence"),
        ("txn_dt", "transaction_date"),
        ("trxn_tms", "transaction_timestamp"),
        ("br_cd", "branch_code"),
        # curr is currency or current
        ("curr_cd", "currency_code"),
        ("txn_curr", "transaction_currency"),
        ("curr", "currency"),
        ("curr_bal_amt", "current_balance_amount"),
        ("curr_st_cd", "current_state_code"),
        ("curr_ind", "current_flag"),
        ("row_curr_flg", "row_current_flag"),
        # st is a state, a street or a start
        ("st", "state"),
        ("cust_st", "customer_state"),
        ("st_cd", "state_code"),
        ("st_nm", "street_name"),
        ("st_dt", "start_date"),
        ("st_amt", "st_amount"),
        # no and num are numbers at the end only
        ("acct_no", "account_number"),
        ("no_show", "no_show"),
        ("no_of_accts", "number_of_accounts"),
        ("num_items", "num_items"),
        # ind is a flag at the end only
        ("ind_cd", "ind_code"),
        ("ind_desc", "ind_description"),
        ("active_indicator", "active_flag"),
        ("int_rt", "interest_rate"),
        ("accr_int", "accr_interest"),
        ("int_ref_nbr", "int_ref_number"),
        ("per_end_dt", "period_end_date"),
        ("amt_per_unit", "amount_per_unit"),
        ("prd_cd", "product_code"),
        ("prd_end_dt", "period_end_date"),
        ("product_cat", "product_category"),
        ("cat_breed", "cat_breed"),
        ("cr_dr_ind", "credit_debit_flag"),
        ("dr_cr_cd", "debit_credit_code"),
        ("cr_dt", "created_date"),
        ("cr_lmt", "credit_limit"),
        ("exp_dt", "expiry_date"),
        ("exp_amt", "expense_amount"),
        ("card_exp", "card_exp"),
        ("orig_dt", "origination_date"),
        ("orig_bal", "original_balance"),
        ("mat_dt", "maturity_date"),
        ("cls_dt", "close_date"),
        ("cls_nm", "cls_name"),
        ("dbt_valid_from", "dbt_valid_from"),
        ("", ""),
        ("价格", ""),
    ],
)
def test_normalize(name: str, words: str) -> None:
    """Abbreviations expand, and their neighbours settle the ambiguous ones."""
    assert normalize(name) == words


@pytest.mark.parametrize("name", [*ABBREVIATIONS, *AMBIGUOUS, "curr_st_cd", "cr_dr_ind"])
def test_normalize_is_stable(name: str) -> None:
    """A spelled-out name stays as it is, so it matches its abbreviation."""
    assert normalize(normalize(f"{name}_id")) == normalize(f"{name}_id")
    assert normalize(normalize(name)) == normalize(name)


def test_no_abbreviation_is_listed_twice() -> None:
    """An abbreviation has one meaning or depends on its neighbours, not both."""
    assert ABBREVIATIONS.keys().isdisjoint(AMBIGUOUS)


@pytest.mark.parametrize(
    "name",
    ["curr_ind", "EMAIL_FLG", "closed_flag", "optInYn", "fraud_sw", "is_open", "has_loan", "a_ind"],
)
def test_flags(name: str) -> None:
    """These names ask yes or no."""
    assert is_flag(name)


NOT_FLAGS = (
    "ind flag sw ind_cd ind_nm kind wind island is_id has flag_dt is_cd has_items_cnt this_is hash "
    "switch_port find 价格"
)


@pytest.mark.parametrize("name", ["", *NOT_FLAGS.split()])
def test_names_that_are_not_flags(name: str) -> None:
    """A flag word alone, inside a word or in front of another one is no flag."""
    assert not is_flag(name)


def test_ids_codes_and_rare_events() -> None:
    """The last word makes an id or a code, and any word can tell that something is rare."""
    assert is_id("AcctId")
    assert not is_id("id_nbr")
    assert is_code("acct_typ_cd")
    assert not is_code("acct_typ_code")
    assert is_rare_event("acct_cls_dt")
    assert not is_rare_event("open_dt")
