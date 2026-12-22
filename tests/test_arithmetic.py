"""Columns that the names of others call a result hold that result in every row."""

import pytest

from dbt_dataset_gen.inference.arithmetic import find_formulas
from dbt_dataset_gen.types import parse_type
from tests.helpers import Data, Rule, Spec, check, column, relationship, unique_set, with_rules

MONEY = "decimal(12,2)"
# The columns of a table, and what must hold in each row where all of them have a value.
FORMULAS: list[tuple[list[Spec], str]] = [
    (
        [column("qty", "integer"), column("unit_price", "decimal(10,2)"), column("ext_amt", MONEY)],
        "ext_amt = qty * unit_price",
    ),
    (
        [
            column("qty", "smallint"),
            column("price", "decimal(10,3)"),
            column("line_amt", "decimal(14,3)"),
        ],
        "line_amt = qty * price",
    ),
    (
        [
            column("principal_amt", MONEY),
            column("interest_amt", MONEY),
            column("total_pmt_amt", MONEY),
        ],
        "total_pmt_amt = principal_amt + interest_amt",
    ),
    (
        [
            column("prin_amt", MONEY),
            column("int_amt", MONEY),
            column("fee_amt", MONEY),
            column("pmt_amt", MONEY),
        ],
        "pmt_amt = prin_amt + int_amt + coalesce(fee_amt, 0)",
    ),
    (
        [column("orig_amt", MONEY), column("paid_amt", MONEY), column("remaining_amt", MONEY)],
        "remaining_amt = orig_amt - paid_amt",
    ),
    (
        [column("orig_amt", MONEY), column("paid_amt", MONEY), column("outstanding_amt", MONEY)],
        "outstanding_amt = orig_amt - paid_amt",
    ),
    (
        [column("ledger_bal", MONEY), column("hold_amt", MONEY), column("avail_bal", MONEY)],
        "avail_bal = ledger_bal - hold_amt",
    ),
    (
        [column("curr_bal", MONEY), column("hold_amt", MONEY), column("avail_bal", MONEY)],
        "avail_bal = curr_bal - hold_amt",
    ),
    (
        [
            column("gross_amt", MONEY),
            column("tax_amt", MONEY),
            column("fee_amt", MONEY),
            column("disc_amt", MONEY),
            column("net_amt", MONEY),
        ],
        "net_amt = gross_amt - coalesce(tax_amt, 0) - coalesce(fee_amt, 0) - coalesce(disc_amt, 0)",
    ),
    (
        [column("gross_amt", MONEY), column("tax_amt", MONEY), column("net_amt", MONEY)],
        "net_amt = gross_amt - coalesce(tax_amt, 0)",
    ),
    (
        [column("credit_limit", MONEY), column("curr_bal", MONEY), column("avail_credit", MONEY)],
        "avail_credit = credit_limit - curr_bal",
    ),
    (
        [column("qty", "integer"), column("unit_price", "double"), column("ext_amt", "integer")],
        "ext_amt = CAST(qty * unit_price AS INTEGER)",
    ),
]


def holds(data: Data, specs: list[Spec], expected: str, table: str = "line") -> None:
    """Check that rows with values in the columns of a formula satisfy it, and that many do."""
    names = [str(c["name"]).lower() for c, _ in specs]
    result = expected.partition("=")[0].strip()
    parts = [n for n in names if n != result and n in expected]
    full = " AND ".join(f"{n} IS NOT NULL" for n in (result, *(p for p in parts if p != "fee_amt")))
    where = f"FROM raw.{table} WHERE {full}"
    assert data.number(f"SELECT count(*) {where}") > 20
    assert (
        data.number(f"SELECT count(*) {where} AND {result} <> ({expected.partition('=')[2]})") == 0
    )


@pytest.mark.parametrize(("specs", "expected"), FORMULAS)
def test_the_result_holds_in_every_row(data: Data, specs: list[Spec], expected: str) -> None:
    """The calculated column is exactly what its parts make of it, within its type."""
    report = data.run({"line": [column("line_id", "integer"), *specs]}, rows=300)
    holds(data, specs, expected)
    result = expected.partition("=")[0].strip()
    assert any(d.subject == result and d.conclusion.startswith("is ") for d in report.decisions)


def test_decisions_say_the_calculation(data: Data) -> None:
    """Each calculation is a decision, with the names of its parts."""
    report = data.run({"line": FORMULAS[0][0]})
    assert "s.line.ext_amt: is qty * unit_price (its name says so)" in map(str, report.decisions)


def test_upper_case_names(data: Data) -> None:
    """Names in any case mean the same."""
    specs = [column(str(c["name"]).upper(), str(c["data_type"])) for c, _ in FORMULAS[0][0]]
    _ = data.run({"LINE": specs}, rows=300)
    assert data.number("SELECT count(*) FROM raw.LINE WHERE EXT_AMT <> QTY * UNIT_PRICE") == 0


def test_a_result_too_small_for_its_parts_is_left_alone(data: Data) -> None:
    """A product that does not fit the type is not an error: only the rows that fit are exact."""
    specs = [
        column("qty", "integer"),
        column("unit_price", "decimal(10,2)"),
        column("ext_amt", "decimal(5,2)"),
    ]
    _ = data.run({"line": specs}, rows=300)
    fits = (
        "qty IS NOT NULL AND unit_price IS NOT NULL AND ext_amt IS NOT NULL "
        "AND abs(qty * unit_price) < 1000"
    )
    assert data.number(f"SELECT count(*) FROM raw.line WHERE {fits}") > 0  # ruff: ignore[suspicious-sql-string-construction]
    assert (
        data.number(f"SELECT count(*) FROM raw.line WHERE {fits} AND ext_amt <> qty * unit_price")  # ruff: ignore[suspicious-sql-string-construction]
        == 0
    )


def test_rates_stay_as_they_are(data: Data) -> None:
    """A rate or a percentage next to a net amount is no part of any calculation."""
    specs = [
        column("gross_amt", MONEY),
        column("tax_rate", "decimal(5,2)"),
        column("disc_pct", "decimal(5,2)"),
        column("net_amt", MONEY),
    ]
    report = data.run({"line": specs})
    assert not any(
        d.subject in {"tax_rate", "disc_pct", "net_amt"} and d.conclusion.startswith("is ")
        for d in report.decisions
    )
    assert data.number("SELECT max(tax_rate) FROM raw.line") > 0


def test_names_without_all_the_parts_are_ordinary(data: Data) -> None:
    """A total payment without interest next to it is no sum."""
    specs = [
        column("principal_amt", MONEY),
        column("total_pmt_amt", MONEY),
        column("qty", "integer"),
    ]
    report = data.run({"line": specs})
    assert not any(
        d.conclusion.startswith("is ") and d.subject == "total_pmt_amt" for d in report.decisions
    )


CONFLICTS: list[Rule] = [
    ("ext_amt", ("unique",), (), "a key decides its values"),
    ("ext_amt", (), (check("ext_amt > 1"),), "a check constraint limits its values"),
    ("ext_amt", (("accepted_values", {"values": [1, 2, 3]}),), (), "accepted_values decide"),
]


@pytest.mark.parametrize("rule", CONFLICTS)
def test_declared_constraints_keep_the_values(data: Data, rule: Rule) -> None:
    """A result with a test or a constraint is not calculated, and what it declares holds."""
    name, tests, constraints, reason = rule
    specs = with_rules(FORMULAS[0][0], name, tests=tests, constraints=constraints)
    report = data.run({"line": specs})
    assert any(
        d.rejected and reason in str(d) and "qty * unit_price" in str(d) for d in report.decisions
    )
    assert (
        data.number("SELECT count(*) FROM raw.line WHERE ext_amt <= 1") == 0
        or len(constraints) == 0
    )
    if len(tests) > 0 and tests[0] == "unique":
        assert data.number("SELECT count(ext_amt) - count(DISTINCT ext_amt) FROM raw.line") == 0


def test_meta_keeps_the_values(data: Data) -> None:
    """A result that its meta chooses is not calculated."""
    specs = [
        column("qty", "integer"),
        column("unit_price", MONEY),
        column("ext_amt", MONEY, meta={"min": 1, "max": 5}),
    ]
    report = data.run({"line": specs})
    assert any(d.rejected and "its meta chooses its values" in str(d) for d in report.decisions)
    assert data.number("SELECT max(ext_amt) FROM raw.line") <= 5


def test_a_unique_set_keeps_the_values(data: Data) -> None:
    """A result in a unique set is not calculated."""
    report = data.run(
        {"line": FORMULAS[0][0]}, constraints={"line": [unique_set("qty", "ext_amt")]}
    )
    assert any(d.rejected and "it is part of a unique set" in str(d) for d in report.decisions)


def test_a_referenced_result_keeps_the_values(data: Data) -> None:
    """Another table needs the values of a result that it refers to."""
    child = [column("ext_ref", MONEY, tests=(relationship("line", "ext_amt"),))]
    report = data.run({"line": FORMULAS[0][0], "line_ref": child})
    assert any(d.rejected and "another table needs its values" in str(d) for d in report.decisions)
    assert (
        data.number(
            "SELECT count(*) FROM raw.line_ref WHERE ext_ref NOT IN (SELECT ext_amt FROM raw.line)"
        )
        == 0
    )


def test_not_null_results_are_calculated(data: Data) -> None:
    """A result that may not be NULL still is the calculation, where its parts have values."""
    specs = with_rules(FORMULAS[0][0], "ext_amt", tests=("not_null",))
    _ = data.run({"line": specs})
    assert data.number("SELECT count(ext_amt) - count(*) FROM raw.line") == 0
    holds(data, specs, FORMULAS[0][1])


@pytest.mark.parametrize(
    ("names", "result", "parts"),
    [
        (["qty", "unit_price", "ext_amt"], "ext_amt", "qty * unit_price"),
        (["QTY", "UNIT_PRICE", "TOTAL_AMT"], "TOTAL_AMT", "QTY * UNIT_PRICE"),
        (["qty", "price", "line_total"], "line_total", "qty * price"),
        (["qty", "unit_cost", "line_amt"], "line_amt", "qty * unit_cost"),
        (
            ["principal", "interest", "late_fee", "payment_total"],
            "payment_total",
            "principal + interest",
        ),
        (
            ["principal", "interest", "fee", "payment_total"],
            "payment_total",
            "principal + interest + fee",
        ),
        (["orig_amt", "repaid_amt", "outstanding_bal"], "outstanding_bal", "orig_amt - repaid_amt"),
        (["ledger_bal", "held_amt", "available_bal"], "available_bal", "ledger_bal - held_amt"),
        (["gross_amt", "net_amt"], None, None),
        (["qty", "ext_amt"], None, None),
    ],
)
def test_names_that_make_a_formula(names: list[str], result: str | None, parts: str | None) -> None:
    """The names that count are data, in any case and spelling."""
    money = parse_type(MONEY)
    assert money is not None
    found = find_formulas(dict.fromkeys(names, money))
    assert [(f.result, f.text) for f in found] == ([] if result is None else [(result, parts)])


def test_balances_and_limits_in_their_short_spellings(data: Data) -> None:
    """`avail_bal_amt` and `avail_credit_amt` are calculated from `ledger_bal_amt` and the rest."""
    specs = [
        column(n, MONEY)
        for n in (
            "ledger_bal_amt",
            "hold_amt",
            "avail_bal_amt",
            "credit_lmt_amt",
            "avail_credit_amt",
        )
    ]
    report = data.run({"acct": specs}, rows=300)
    said = {str(d) for d in report.decisions}
    assert "s.acct.avail_bal_amt: is ledger_bal_amt - hold_amt (its name says so)" in said
    assert "s.acct.avail_credit_amt: is credit_lmt_amt - ledger_bal_amt (its name says so)" in said
    for result, text, needs in (
        ("avail_bal_amt", "ledger_bal_amt - hold_amt", "ledger_bal_amt, hold_amt"),
        ("avail_credit_amt", "credit_lmt_amt - ledger_bal_amt", "credit_lmt_amt, ledger_bal_amt"),
    ):
        both = " AND ".join(f"{n.strip()} IS NOT NULL" for n in needs.split(","))
        where = f"FROM raw.acct WHERE {both}"
        assert data.number(f"SELECT count(*) {where}") > 100  # ruff: ignore[suspicious-sql-string-construction]
        assert data.number(f"SELECT count(*) {where} AND {result} IS DISTINCT FROM {text}") == 0  # ruff: ignore[suspicious-sql-string-construction]


def test_a_result_is_null_only_if_a_part_is(data: Data) -> None:
    """The nulls of the result column do not apply where all the parts have values."""
    _ = data.run({"line": FORMULAS[0][0]}, rows=1000)
    where = "FROM raw.line WHERE qty IS NOT NULL AND unit_price IS NOT NULL"
    assert data.number(f"SELECT count(*) {where} AND ext_amt IS NULL") == 0  # ruff: ignore[suspicious-sql-string-construction]
    assert data.number(f"SELECT count(*) {where}") > 500  # ruff: ignore[suspicious-sql-string-construction]
