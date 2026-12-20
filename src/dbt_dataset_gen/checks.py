"""Reads check constraints as far as their text allows."""

import re

from dbt_dataset_gen.manifest import SourceTable


def all_checks(table: SourceTable) -> tuple[str, ...]:
    """Return the check constraints of a table and its columns."""
    return tuple(c for col in table.columns for c in col.checks) + table.checks


def mentions(check: str, name: str) -> bool:
    """Return whether a check is about a column, perhaps among others."""
    return re.search(_word(name), check, re.IGNORECASE) is not None


def excludes_null(check: str, name: str) -> bool:
    """Return whether a check only says that the column is not NULL."""
    return _is_only(check, name, r"is\s+not\s+null")


def excludes_negatives(check: str, name: str) -> bool:
    """Return whether a check only says that the column is above zero, or not below it."""
    return _is_only(check, name, r">\s*0|>=\s*[01]")


def is_checked(table: SourceTable, name: str) -> bool:
    """Return whether a check limits the column by more than `> 0` or `is not null`."""
    return any(
        mentions(check, name)
        and not excludes_null(check, name)
        and not excludes_negatives(check, name)
        for check in all_checks(table)
    )


def _word(name: str) -> str:
    return rf"(?<!\w){re.escape(name)}(?!\w)"


def _is_only(check: str, name: str, condition: str) -> bool:
    pattern = rf"\W*{_word(name)}\W*(?:{condition})\W*"
    return re.fullmatch(pattern, check, re.IGNORECASE) is not None
