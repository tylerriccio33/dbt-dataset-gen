"""Fills columns like `acct_typ_desc` with the description of the code in the same row."""

from dataclasses import dataclass

from dbt_dataset_gen.catalog import Ref
from dbt_dataset_gen.checks import all_checks, excludes_null, is_checked
from dbt_dataset_gen.codelists import code_stem, codes_for, has_accepted
from dbt_dataset_gen.inference.codes import known_codes, title
from dbt_dataset_gen.inference.pairs import pair_labels
from dbt_dataset_gen.manifest import ColumnSpec
from dbt_dataset_gen.rules import NUMBERS
from dbt_dataset_gen.scope import Scope
from dbt_dataset_gen.sequences import fit_length
from dbt_dataset_gen.sql import FINAL, ident, literal, qualified
from dbt_dataset_gen.types import Family, SqlType


@dataclass(frozen=True)
class Label:
    """A column that describes a `code` column: the SQL to update it, or why it cannot."""

    code: str
    sql: str
    home: Ref | None = None
    obstacle: str | None = None


def find_pairs(scope: Scope) -> dict[str, str]:
    """Return the code column for each text column of the table that describes one."""
    refs = {c.name: scope.ref(c.name) for c in scope.table.columns}
    meanings = {name: scope.matches.names[ref] for name, ref in refs.items()}
    listed = [n for n, r in refs.items() if scope.catalog.lists(scope.matches.namesakes(r)[0])]
    return {
        label: code
        for label, code in pair_labels(meanings, listed).items()
        if scope.types[label].family == Family.STRING
    }


def plan_label(scope: Scope, name: str, code: str, *, unique_code: bool) -> Label | None:
    """Return how the column `name` describes `code`, or None if any text would do."""
    ref = scope.ref(code)
    home = _home(scope, name, ref)
    is_known = len(known_codes(code_stem(scope.matches, ref))) > 0 or has_accepted(
        scope.catalog, scope.matches, ref
    )
    if unique_code and home is None and not is_known:
        return None
    obstacle = _obstacle(scope, scope.spec(name))
    if obstacle is not None:
        return Label(code, "", obstacle=obstacle)
    sql_type = scope.types[name]
    value = f"{FINAL}.{ident(code)}"
    text = described(scope, code, value)
    if home is not None:
        table, key = scope.catalog.tables[home[0][0]], home[0]
        theirs = _code_text(f"h.{ident(key[1])}", scope.catalog.type_of(key))
        found = (
            f"SELECT min(CAST(h.{ident(home[1])} AS VARCHAR)) "  # ruff: ignore[suspicious-sql-string-construction]
            f"FROM {qualified(table.schema, table.identifier)} AS h "
            f"WHERE {theirs} = {_code_text(value, scope.types[code])}"
        )
        text = f"coalesce(({found}), {text})"
    if scope.needs_value(name) or any(excludes_null(c, name) for c in all_checks(scope.table)):
        text = f"coalesce({text}, 'Unknown')"
    sql = fit_length(f"CAST({text} AS {sql_type.sql})", sql_type)
    return Label(code, sql, None if home is None else (home[0][0], home[1]))


def described(scope: Scope, code: str, sql: str) -> str:
    """Return SQL for the description of `sql`, a value of the column `code`.

    The same code always has the same description, also in other tables. A code that is not in the
    list gets one like `Account Type 12`.
    """
    ref = scope.ref(code)
    known = codes_for(scope.catalog, scope.matches, ref)
    text = _code_text(sql, scope.types[code])
    other = f"{literal(title(code_stem(scope.matches, ref)) + ' ')} || {text}"
    if len(known) == 0:
        return other
    codes = ", ".join(literal(c.code.rstrip()) for c in known)
    descriptions = ", ".join(literal(c.description) for c in known)
    return f"coalesce([{descriptions}][list_position([{codes}], {text})], {other})"


def _code_text(sql: str, sql_type: SqlType) -> str:
    """Return SQL for a code as text that is the same in every type: 1.00 is 1."""
    text = f"rtrim(CAST({sql} AS VARCHAR))"
    return rf"regexp_replace({text}, '\.0+$', '')" if sql_type.family in NUMBERS else text


def _home(scope: Scope, label: str, code: Ref) -> tuple[Ref, str] | None:
    """Return the first table before this one that describes the same codes."""
    meaning = scope.matches.names[scope.ref(label)]
    for ref in scope.matches.namesakes(code):
        if ref[0] not in scope.earlier:
            continue
        lookup = scope.catalog.roles.kinds[ref[0]].lookup
        listed = lookup.labels if lookup is not None and scope.catalog.lists(ref) else ()
        names = [c.name for c in scope.catalog.tables[ref[0]].columns]
        same = [n for n in names if scope.matches.names[ref[0], n] == meaning]
        found = next(iter([*same, *listed]), None)
        if found is not None:
            return ref, found
    return None


def _obstacle(scope: Scope, spec: ColumnSpec) -> str | None:
    """Return the metadata that decides the values of a description, if any."""
    table = scope.table
    is_tuned = spec.meta.is_tuned or spec.meta.null_rate is not None
    in_key = any(spec.name in group for group in table.unique_sets)
    reasons = {
        "a key decides its values": spec.unique or spec.primary_key or in_key,
        "accepted_values decide its values": spec.accepted_values is not None,
        "a relationship decides its values": spec.relationship is not None,
        "a check constraint limits its values": is_checked(table, spec.name),
        "its meta chooses its values": is_tuned,
        "another table needs its values": scope.is_demanded(spec.name),
    }
    return next((reason for reason, holds in reasons.items() if holds), None)
