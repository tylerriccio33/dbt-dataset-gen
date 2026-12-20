"""A lookup has one row per code, with the description next to it.

This is the simplest shape, so read it before you write another one. `rows` says how many rows the
table gets, and `spine` returns the query for the columns that the shape decides. Everything else
in the table keeps its usual generator.
"""

import re
from dataclasses import dataclass, replace

from dbt_dataset_gen.catalog import Ref
from dbt_dataset_gen.codelists import (
    code_literals,
    code_stem,
    codes_for,
    fit_value,
    has_accepted,
)
from dbt_dataset_gen.inference.codes import CODE_COUNT, Code, generic_code, number_codes, title
from dbt_dataset_gen.inference.words import is_id
from dbt_dataset_gen.labels import described
from dbt_dataset_gen.rules import NUMBERS
from dbt_dataset_gen.scope import Scope
from dbt_dataset_gen.sequences import TEXTUAL, capacity, fit_length, peer_values, sequence
from dbt_dataset_gen.shapes import many_lists
from dbt_dataset_gen.shapes.spine import NoShape, Spine, SpineColumn
from dbt_dataset_gen.sql import ident, literal, qualified

_LABEL = "lookup"
_NUMBER = re.compile(r"-?\d+")
_NUMBERED = re.compile(r"(.*?)(\d+)")


@dataclass(frozen=True)
class _Filled:
    """A column of the spine, and the SQL for its value at the position `i`."""

    column: SpineColumn
    sql: str
    is_distinct: bool


def rows(scope: Scope) -> int:
    """Return one row for each code that the other tables can use."""
    lookup = scope.kind.lookup
    if lookup is None:
        return scope.rows
    if lookup.kind is not None:
        return many_lists.count(scope, lookup)
    leader = _leader(scope)
    if leader is not None:
        return scope.catalog.counts[leader[1]]
    codes = {name: _codes(scope, name) for name in lookup.keys}
    wanted = max((len(c) for c in codes.values() if len(c) > 0), default=CODE_COUNT)
    room = [
        len(codes[name])
        if scope.spec(name).accepted_values is not None
        else capacity(scope.types[name])
        for name in lookup.keys
    ]
    return max(min([wanted, *room]), 1)


def spine(scope: Scope) -> Spine | NoShape:
    """Return the query for the codes and their descriptions."""
    lookup = scope.kind.lookup
    if lookup is None:
        return NoShape("no column identifies a code")
    if lookup.kind is not None:
        return many_lists.spine(scope, lookup)
    leader = _leader(scope)
    positions, grain, reads = (
        f"range(1, {scope.rows + 1}) AS p(i)",
        lookup.keys[0],
        frozenset[str](),
    )
    if leader is not None:
        grain, parent, field = leader
        table = scope.catalog.tables[parent]
        source = qualified(table.schema, table.identifier)
        values = peer_values(source, field, scope.types[grain])
        positions = f"(SELECT k, row_number() OVER (ORDER BY rank) AS i FROM ({values}))"  # ruff: ignore[suspicious-sql-string-construction]
        reads = frozenset({parent})
    sources = {} if leader is None else {grain: leader[1:]}
    filled = [_key(scope, name, sources.get(name)) for name in lookup.keys]
    found = [f for f in filled if f is not None]
    if grain not in {f.column.name for f in found}:
        return NoShape(f"{grain} does not hold {scope.rows} different codes")
    code = lookup.keys[0]
    found += [_label(scope, code, name, leads=code in sources) for name in lookup.labels]
    selected = "".join(f", {f.sql} AS {ident(f.column.name)}" for f in found)
    return Spine(
        label=_LABEL,
        query=f"SELECT i AS __pos{selected} FROM {positions}",  # ruff: ignore[suspicious-sql-string-construction]
        columns=tuple(f.column for f in found),
        grain=frozenset({grain}),
        keys=tuple(frozenset({f.column.name}) for f in found if f.is_distinct),
        reads=reads,
    )


def _leader(scope: Scope) -> tuple[str, str, str] | None:
    """Return the key that takes every value of a parent, with the parent and its column."""
    name = scope.catalog.leader(scope.table.unique_id)
    rel = None if name is None else scope.spec(name).relationship
    if name is None or rel is None or rel.parent is None:
        return None
    return name, rel.parent, rel.field


def _codes(scope: Scope, name: str) -> tuple[Code, ...]:
    """Return the codes of a key. Text ids number the rows, unless some table accepts others."""
    ref = scope.ref(name)
    is_number = is_id(name) and scope.types[name].family in TEXTUAL
    if is_number and not has_accepted(scope.catalog, scope.matches, ref):
        return ()
    return codes_for(scope.catalog, scope.matches, ref)


def _key(scope: Scope, name: str, source: Ref | None) -> _Filled | None:
    """Return a different code for each row, or None if the type or its tests do not allow it.

    With a `source`, the rows already are its distinct values `k`.
    """
    sql_type = scope.types[name]
    column = SpineColumn(name, sql_type, "unique, one row per code", has_enough=True)
    if source is not None:
        return _Filled(replace(column, source=source), "k", is_distinct=True)
    ref = scope.ref(name)
    is_accepted = has_accepted(scope.catalog, scope.matches, ref)
    codes = [c.code for c in _codes(scope, name)][: scope.rows]
    known = _nth(code_literals(codes, sql_type, accepted=is_accepted))
    if len(codes) == scope.rows:
        return _Filled(replace(column, values=tuple(codes)), known, is_distinct=True)
    if scope.spec(name).accepted_values is not None or scope.rows > capacity(sql_type):
        return None
    more = _more_codes(scope, name, codes) if len(codes) > 0 else None
    if more is not None:
        more = f"coalesce({known}, {more})"
        if sql_type.family in NUMBERS:
            column = replace(column, values=(*codes, *_next_numbers(codes, scope.rows)))
    elif is_accepted:
        return None
    else:
        more = sequence(sql_type, scope.rows, "i", scope.matches.length(ref))
    return _Filled(column, more, is_distinct=True)


def _next_numbers(codes: list[str], rows: int) -> list[str]:
    """Return the numbers after the highest code, until there is one for each row."""
    last = max(int(c) for c in codes)
    return [str(last + i + 1) for i in range(rows - len(codes))]


def _nth(items: list[str]) -> str:
    """Return SQL for the item at the position `i`, or NULL after the last one."""
    return f"[{', '.join(items)}][i]"


def _more_codes(scope: Scope, name: str, codes: list[str]) -> str | None:
    """Return SQL for codes at the positions after the known `codes`, if there is room."""
    sql_type, length = scope.types[name], scope.matches.length(scope.ref(name))
    if all(_NUMBER.fullmatch(c) is not None for c in codes):
        last = _next_numbers(codes, scope.rows)[-1]
        fits = fit_value(last, sql_type) is not None and len(last) <= length
        return f"CAST({int(last) - scope.rows} + i AS {sql_type.sql})" if fits else None
    stem = code_stem(scope.matches, scope.ref(name))
    prefix = generic_code(stem, length, len(str(scope.rows)))
    if prefix is None:
        return None
    # `TYP9` is free unless the known codes have numbers of their own.
    numbered = [_NUMBERED.fullmatch(c) for c in codes]
    taken = {m.group(1) for m in numbered if m is not None and int(m.group(2)) > len(codes)}
    free = next((p for p in (prefix, *"XYZQ") if p not in taken), None)
    return None if free is None else fit_length(f"{literal(free)} || i", sql_type)


def _label(scope: Scope, code: str, name: str, *, leads: bool) -> _Filled:
    """Return the description of each code."""
    sql_type = scope.types[name]
    column = SpineColumn(name, sql_type, f"describes {code}")
    if leads:
        text = fit_length(described(scope, code, "k"), sql_type)
        return _Filled(column, text, is_distinct=False)
    stem = code_stem(scope.matches, scope.ref(code))
    codes = _codes(scope, code)
    texts = [c.description for c in (codes if len(codes) > 0 else number_codes(stem))]
    texts = texts[: max(scope.rows, 1)]
    other = f"{title(stem)} "
    longest = max(*(len(t) for t in texts), len(other) + len(str(scope.rows)))
    text = f"coalesce({_nth([literal(t) for t in texts])}, {literal(other)} || i)"
    return _Filled(
        column,
        fit_length(text, sql_type),
        is_distinct=sql_type.length is None or longest <= sql_type.length,
    )
