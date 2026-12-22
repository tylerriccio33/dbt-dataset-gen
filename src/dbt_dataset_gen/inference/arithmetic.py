"""Columns that are the result of a calculation on other columns of the same row, found by name.

The calculations are data. Each rule lists the names of the result, and the parts with their
signs. A part is the first of its names that the table has. A rule applies if the
table has the result and every part that is not optional.
"""

from collections.abc import Mapping
from dataclasses import dataclass

from dbt_dataset_gen.inference.words import normalize
from dbt_dataset_gen.rules import NUMBERS
from dbt_dataset_gen.types import SqlType

PLUS, MINUS, TIMES = "+", "-", "*"
_MIN_PARTS = 2


@dataclass(frozen=True)
class Term:
    """The names of a part, the likeliest first, and how it enters the result."""

    names: tuple[str, ...]
    sign: str = PLUS
    is_optional: bool = False


@dataclass(frozen=True)
class Rule:
    """The names of a result, and the terms that make it up. Names are in their normal form."""

    results: tuple[str, ...]
    terms: tuple[Term, ...]


@dataclass(frozen=True)
class Part:
    """A column of a formula, and how it enters the result. An optional one counts as 0 if NULL."""

    name: str
    sign: str
    is_optional: bool


@dataclass(frozen=True)
class Formula:
    """A column that is its parts added, subtracted or multiplied, in each row."""

    result: str
    parts: tuple[Part, ...]

    @property
    def text(self) -> str:
        """The calculation as words, like `principal + interest`."""
        first, *rest = self.parts
        return first.name + "".join(f" {p.sign} {p.name}" for p in rest)


RULES = (
    Rule(
        ("extended_amount", "ext_amount", "line_amount", "line_total", "total_amount"),
        (
            Term(("quantity",), TIMES),
            Term(("unit_price", "unit_cost", "price"), TIMES),
        ),
    ),
    Rule(
        ("total_payment_amount", "payment_amount", "total_payment", "payment_total"),
        (
            Term(("principal_amount", "principal")),
            Term(("interest_amount", "interest")),
            Term(("fee_amount", "fee", "late_fee_amount"), is_optional=True),
        ),
    ),
    Rule(
        ("remaining_amount", "outstanding_amount", "remaining_balance", "outstanding_balance"),
        (
            Term(("original_amount", "original_balance", "original_principal")),
            Term(("paid_amount", "repaid_amount", "paid_principal"), MINUS),
        ),
    ),
    Rule(
        ("available_balance",),
        (
            Term(("ledger_balance", "current_balance")),
            Term(("hold_amount", "held_amount", "hold"), MINUS),
        ),
    ),
    Rule(
        ("net_amount", "net_total", "net_price"),
        (
            Term(("gross_amount", "gross_total", "gross_price")),
            Term(("tax_amount", "tax"), MINUS, is_optional=True),
            Term(("fee_amount", "fee"), MINUS, is_optional=True),
            Term(("discount_amount", "disc_amount", "discount"), MINUS, is_optional=True),
        ),
    ),
    Rule(
        ("available_credit",),
        (
            Term(("credit_limit",)),
            Term(("ledger_balance", "current_balance", "balance"), MINUS),
        ),
    ),
)


def find_formulas(types: Mapping[str, SqlType]) -> list[Formula]:
    """Return the calculations that the number columns of a table say they are the result of.

    No name is the result of one rule and the part of another, so each formula stands alone.
    """
    names: dict[str, str] = {}
    for name, sql_type in types.items():
        if sql_type.family in NUMBERS:
            key = normalize(name)
            _ = names.setdefault(key, name)
            _ = names.setdefault(key.removesuffix("_amount"), name)
    found: list[Formula] = []
    for rule in RULES:
        result = next((names[n] for n in rule.results if n in names), None)
        parts = _parts(rule, names)
        if result is not None and len(parts) >= _MIN_PARTS:
            found.append(Formula(result, tuple(parts)))
    return found


def _parts(rule: Rule, names: Mapping[str, str]) -> list[Part]:
    """Return the parts that the table has, or none if a part that is not optional is missing."""
    parts: list[Part] = []
    for term in rule.terms:
        part = next((names[n] for n in term.names if n in names), None)
        if part is None and not term.is_optional:
            return []
        if part is not None:
            parts.append(Part(part, term.sign, term.is_optional))
    return parts
