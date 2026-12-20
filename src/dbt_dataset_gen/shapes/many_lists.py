"""A lookup like `ref_code` holds many lists, with a row for each pair of a list and a code."""

from dataclasses import dataclass

from dbt_dataset_gen.codelists import code_literals, codes_for, fit_value, fitting_values
from dbt_dataset_gen.inference.codes import Code, key_stem, list_codes
from dbt_dataset_gen.inference.lookups import LookupColumns
from dbt_dataset_gen.inference.words import is_code, normalize, split
from dbt_dataset_gen.matching import UNBOUNDED
from dbt_dataset_gen.scope import Scope
from dbt_dataset_gen.sequences import fit_length
from dbt_dataset_gen.shapes.spine import NoShape, Spine, SpineColumn
from dbt_dataset_gen.sql import ident, literal

_USUAL = ("acct_typ", "acct_sts", "txn_typ", "chnl")


@dataclass(frozen=True)
class _List:
    """The codes that one value of the column `kind` stands for."""

    kind: str
    codes: tuple[Code, ...]


def count(scope: Scope, lookup: LookupColumns) -> int:
    """Return one row for each code of each list."""
    return max(sum(len(x.codes) for x in _lists(scope, lookup)), 1)


def spine(scope: Scope, lookup: LookupColumns) -> Spine | NoShape:
    """Return the query for all the codes, list by list."""
    kind, code = str(lookup.kind), lookup.keys[0]
    found = [(x.kind, c) for x in _lists(scope, lookup) for c in x.codes]
    if scope.rows > len(found) or len(found) == 0:
        return NoShape(f"the lists have {len(found)} codes for {scope.rows} rows")

    def literals(name: str, texts: list[str]) -> list[str]:
        accepted = scope.spec(name).accepted_values is not None
        return code_literals(texts, scope.types[name], accepted=accepted)

    values = {
        kind: literals(kind, [k for k, _ in found]),
        code: literals(code, [c.code for _, c in found]),
        **{
            name: [fit_length(literal(c.description), scope.types[name]) for _, c in found]
            for name in lookup.labels
        },
    }
    rows = enumerate(zip(*values.values(), strict=True), 1)
    tuples = ", ".join(f"({i}, {', '.join(row)})" for i, row in rows)
    names = ", ".join(ident(n) for n in values)
    columns = [
        SpineColumn(kind, scope.types[kind], "tells which list a code is from",
                    values=tuple(x[0] for x in found)),
        SpineColumn(code, scope.types[code], "unique in its list",
                    values=tuple(x[1].code for x in found)),
        *(SpineColumn(n, scope.types[n], f"describes {code}") for n in lookup.labels),
    ]  # fmt: skip
    return Spine(
        label="lookup",
        query=f"SELECT * FROM (VALUES {tuples}) AS v(__pos, {names})",  # ruff: ignore[suspicious-sql-string-construction]
        columns=tuple(columns),
        grain=frozenset({kind, code}),
        keys=(frozenset({kind, code}),),
    )


def _lists(scope: Scope, lookup: LookupColumns) -> list[_List]:
    """Return the lists that the table accepts, or else those that the other tables use."""
    kind, code = str(lookup.kind), lookup.keys[0]
    accepted = scope.spec(kind).accepted_values
    if accepted is not None:
        names = fitting_values(accepted, scope.types[kind])
        used = {n: _codes_of(n) for n in names}
    else:
        used = _used_lists(scope)
        if len(used) == 0:
            used = {name.upper(): _codes_of(name) for name in _USUAL}
    found: list[_List] = []
    for number, (name, codes) in enumerate(used.items(), 1):
        fitting = [c for c in codes if fit_value(c.code, scope.types[code]) is not None]
        text = fit_value(name, scope.types[kind])
        text = fit_value(number, scope.types[kind]) if text is None else text
        if text is not None and len(fitting) > 0:
            found.append(_List(text, tuple(fitting)))
    return found


def _codes_of(name: str) -> tuple[Code, ...]:
    norm = normalize(name)
    stem = key_stem(norm)
    return list_codes(norm if stem is None else stem, UNBOUNDED)


def _used_lists(scope: Scope) -> dict[str, tuple[Code, ...]]:
    """Return the codes in other tables that have no lookup of their own, by name."""
    found: dict[str, tuple[Code, ...]] = {}
    seen: set[str] = set()
    for ref, _ in scope.catalog.columns():
        meaning = scope.matches.names[ref]
        home = scope.matches.namesakes(ref)[0]
        stem = split(ref[1])[:-1]
        if is_code(ref[1]) and len(stem) > 0 and meaning not in seen:
            seen.add(meaning)
            if not scope.catalog.lists(home):
                found["_".join(stem).upper()] = codes_for(scope.catalog, scope.matches, home)
    return found
