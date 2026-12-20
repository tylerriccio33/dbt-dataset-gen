"""Decides which codes a column holds, so that all the tables that use them agree."""

from collections.abc import Iterable, Sequence
from decimal import Decimal, InvalidOperation

from dbt_dataset_gen.catalog import Catalog, Ref
from dbt_dataset_gen.inference.codes import (
    Code,
    describe,
    key_stem,
    known_codes,
    list_codes,
    number_codes,
)
from dbt_dataset_gen.matching import Matches
from dbt_dataset_gen.rules import NUMBERS
from dbt_dataset_gen.sequences import fit_length
from dbt_dataset_gen.sql import literal
from dbt_dataset_gen.types import Family, SqlType, power


def codes_for(catalog: Catalog, matches: Matches, ref: Ref) -> tuple[Code, ...]:
    """Return the codes of a column with their descriptions, or none if its type cannot hold any.

    Accepted values come first: those of the column, or else those of its namesakes and its
    children. Without any, they are the real codes for the name.
    """
    sql_type, stem = catalog.type_of(ref), code_stem(matches, ref)
    own = catalog.spec_of(ref).accepted_values
    wanted = own if own is not None else _accepted_elsewhere(catalog, matches, ref)
    fitting = fitting_values(wanted, sql_type)
    if own is not None or len(fitting) > 0:
        return describe(stem, fitting)
    if sql_type.family in NUMBERS:
        return tuple(c for c in number_codes(stem) if fit_value(c.code, sql_type) is not None)
    if sql_type.family != Family.STRING:
        return ()
    if any(catalog.type_of(r).family in NUMBERS for r in _related(catalog, matches, ref)):
        # Letters would never join to a number.
        return number_codes(stem)
    return list_codes(stem, matches.length(ref))


def code_stem(matches: Matches, ref: Ref) -> str:
    """Return what the codes of a column classify, like `account_type`."""
    name = matches.names[ref]
    stem = key_stem(name)
    if stem is not None:
        return stem
    return name if len(known_codes(name)) > 0 or "_" in name else ""


def _related(catalog: Catalog, matches: Matches, ref: Ref) -> list[Ref]:
    """Return the columns that mean the same as a column, and those that reference it."""
    namesakes = matches.namesakes(ref)
    children = [
        other
        for other, spec in catalog.columns()
        if spec.relationship is not None
        and (spec.relationship.parent, spec.relationship.field) == ref
        and other not in namesakes
    ]
    return [*namesakes, *children]


def _accepted_elsewhere(catalog: Catalog, matches: Matches, ref: Ref) -> list[object]:
    """Return the values that the related columns of a column accept."""
    specs = [catalog.spec_of(r) for r in _related(catalog, matches, ref)]
    return [v for s in specs if s.accepted_values is not None for v in s.accepted_values]


def has_accepted(catalog: Catalog, matches: Matches, ref: Ref) -> bool:
    """Return whether tests list the codes of a column, or those of a related one."""
    wanted = _accepted_elsewhere(catalog, matches, ref)
    return len(fitting_values(wanted, catalog.type_of(ref))) > 0


def fitting_values(values: Iterable[object], sql_type: SqlType) -> tuple[str, ...]:
    """Return the distinct texts of the `values` that the type holds unchanged."""
    texts = (fit_value(v, sql_type) for v in values)
    return tuple(dict.fromkeys(t for t in texts if t is not None))


def fit_value(value: object, sql_type: SqlType) -> str | None:
    """Return a value as the text that the column shows, or None if it does not fit."""
    if isinstance(value, float) or value is None:
        return None
    text = str(value).lower() if isinstance(value, bool) else str(value)
    if sql_type.family == Family.STRING:
        return text if sql_type.length is None or len(text) <= sql_type.length else None
    if sql_type.family not in {Family.INT, Family.DECIMAL}:
        return None
    try:
        number = Decimal(text)
    except InvalidOperation:
        return None
    if not number.is_finite() or number != int(number):
        return None
    if sql_type.family == Family.INT:
        low, high = sql_type.int_range
    else:
        high = power(10, sql_type.precision - sql_type.scale) - 1
        low = -high
    return str(int(number)) if low <= number <= high else None


def code_literals(codes: Sequence[str], sql_type: SqlType, *, accepted: bool) -> list[str]:
    """Return the codes as SQL of the type, padded like its other values unless `accepted`.

    Tests compare the accepted values as they are.
    """
    if sql_type.family == Family.STRING and not accepted:
        return [fit_length(literal(c), sql_type) for c in codes]
    return [f"CAST({literal(c)} AS {sql_type.sql})" for c in codes]
