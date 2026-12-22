"""Decides what each column holds, from its metadata first and its name second."""

from collections.abc import Mapping

from dbt_dataset_gen.catalog import Ref
from dbt_dataset_gen.checks import is_checked
from dbt_dataset_gen.codelists import code_literals, codes_for, has_accepted
from dbt_dataset_gen.columns import (
    ROWS_PER_ID,
    ColumnPlan,
    Draft,
    Flag,
    ForeignKey,
    Peer,
    Pointer,
    Role,
)
from dbt_dataset_gen.decisions import Decision
from dbt_dataset_gen.errors import ImpossibleConstraintError, RepeatingIdWarning
from dbt_dataset_gen.inference.code_values import KNOWN_CODES
from dbt_dataset_gen.inference.codes import key_stem, label_stem, number_codes
from dbt_dataset_gen.inference.markers import noun
from dbt_dataset_gen.inference.words import is_code, is_flag, is_id, is_rare_event
from dbt_dataset_gen.keys import Keys
from dbt_dataset_gen.labels import Label, plan_label
from dbt_dataset_gen.manifest import ColumnSpec
from dbt_dataset_gen.matching import own_id
from dbt_dataset_gen.rules import NUMERIC
from dbt_dataset_gen.scope import Scope, accepted_literals
from dbt_dataset_gen.semantics import flag_values, has_rule
from dbt_dataset_gen.sequences import TEXTUAL, capacity, peer_values
from dbt_dataset_gen.shapes.spine import Spine
from dbt_dataset_gen.sql import ident, literal, qualified
from dbt_dataset_gen.types import Family

# How often a date like `close_dt` is NULL, at least: most accounts are still open.
_RARE_NULL_RATE = 0.7
# Columns that never take the values of a namesake.
_OWN_VALUES = frozenset({Role.FLAG, Role.LABEL, Role.POINTER})
# How often an id that points to an earlier row is NULL, at least: most rows have no parent.
_POINTER_NULL_RATE = 0.8
# The skew of ids and codes: a tenth of the ids holds about half of the rows. Codes and pools
# of a few values skew less, since a few values would hardly appear at all.
_SKEW = 3.0
_MILD_SKEW = 1.5
_SMALL_POOL = 10
_SKEWED = frozenset({Role.FOREIGN, Role.REPEATING, Role.CODE})


def draft(
    scope: Scope, index: int, spec: ColumnSpec, keys: Keys, pairs: Mapping[str, str]
) -> Draft:
    """Return the requirements on a column, with the decisions behind them.

    `pairs` gives the code for each column that describes one.
    """
    accepted = accepted_literals(scope.table, spec, scope.types[spec.name])
    if spec.name in keys.unique:
        _require_room(scope, spec, accepted)
    role, *traits = _role(scope, spec, keys, pairs)
    label = None
    if spec.name in pairs:
        label, described = _label(scope, spec, pairs[spec.name], keys)
        traits = (*traits, described)
        role = role if label is None else Role.LABEL
    fk, fk_pool = _foreign_key(scope, spec, accepted, unique=role == Role.UNIQUE)
    declared = fk is not None or accepted is not None or spec.name in keys.partitions
    peer, sharing = (None, None) if declared or role in _OWN_VALUES else _peer(scope, spec, role)
    pointer = _pointer(scope, spec) if role == Role.POINTER else None
    skew = _skew(scope, spec, keys, role, related=fk is not None)
    not_null = pointer is None and (scope.needs_value(spec.name) or spec.name in keys.not_null)
    # A description is NULL only where its code is, and a pointer gets its NULLs last.
    null_rate, gaps = (
        _null_rate(scope, spec) if not not_null and label is None and pointer is None else (0, None)
    )
    return Draft(
        spec=spec,
        sql_type=scope.types[spec.name],
        rows=scope.rows,
        index=index,
        length=scope.matches.length(scope.ref(spec.name)),
        role=role,
        not_null=not_null,
        null_rate=null_rate,
        accepted=accepted,
        fk=fk,
        fk_pool=fk_pool,
        partition=keys.partitions.get(spec.name, ()),
        peer=peer,
        flag=_flag(scope, spec) if role == Role.FLAG else None,
        codes=_code_pool(scope, spec) if role == Role.CODE else (),
        label=label,
        is_checked=is_checked(scope.table, spec.name),
        is_demanded=scope.is_demanded(spec.name),
        decisions=tuple(
            d
            for d in (
                _unreferenced(scope, spec),
                *traits,
                sharing,
                gaps,
                None if skew is None else _skewed(scope, spec, role),
            )
            if d is not None
        ),
        pointer=pointer,
        differs=_partner(scope, spec),
        skew=skew,
    )


def _skew(scope: Scope, spec: ColumnSpec, keys: Keys, role: Role, *, related: bool) -> float | None:
    """Return how much a column favours the first values of its pool, if it does.

    Ids that repeat, relationships and codes do. Other values must be distinct, cover their
    pool or be exactly what the tests list.
    """
    is_free = role in _SKEWED or (related and role != Role.UNIQUE)
    limited = spec.accepted_values is not None or spec.name in keys.partitions
    if limited or scope.is_demanded(spec.name) or not is_free:
        return None
    small = role == Role.CODE or _pool_size(scope, spec) <= _SMALL_POOL
    return _MILD_SKEW if small else _SKEW


def _skewed(scope: Scope, spec: ColumnSpec, role: Role) -> Decision:
    why = "a few codes are far more common than the rest"
    if role != Role.CODE:
        why = "a few things have many rows, and most few"
    return _decide(scope, spec, "favours some values", why)


def _pool_size(scope: Scope, spec: ColumnSpec) -> int:
    """Return how many values an id can take: the rows of its parent or home, else of its own."""
    rel = spec.relationship
    if rel is not None and rel.parent is not None:
        return scope.catalog.counts[rel.parent]
    home = scope.matches.namesakes(scope.ref(spec.name))[0][0]
    return scope.catalog.counts[home] if home != scope.uid else scope.rows // ROWS_PER_ID


def _pointer(scope: Scope, spec: ColumnSpec) -> Pointer:
    """Return the column of another row that a column points to, and how often it is NULL."""
    reference = scope.matches.references[scope.ref(spec.name)]
    rate = spec.meta.null_rate
    if rate is None:
        rate = 0.0 if scope.null_rate == 0 else max(scope.null_rate, _POINTER_NULL_RATE)
    return Pointer(reference.home[1], rate)


def _partner(scope: Scope, spec: ColumnSpec) -> str | None:
    """Return the column whose ids a column must differ from: `from_acct_id` for `to_acct_id`."""
    ours = scope.matches.pointer(scope.ref(spec.name))
    if ours is None or ours.partner is None or ours.is_self:
        return None
    theirs = scope.matches.pointer(scope.ref(ours.partner))
    return None if theirs is None else ours.partner


def _unreferenced(scope: Scope, spec: ColumnSpec) -> Decision | None:
    """Return why an id keeps its usual values although its name ends in the id of a home."""
    reference = scope.matches.references.get(scope.ref(spec.name))
    if reference is None or reference.obstacle is None:
        return None
    label = scope.catalog.label(reference.home)
    return _decide(scope, spec, f"does not refer to {label}", reference.obstacle, rejected=True)


def _require_room(scope: Scope, spec: ColumnSpec, accepted: tuple[str, ...] | None) -> None:
    sql_type = scope.types[spec.name]
    room = capacity(sql_type, accepted)
    if room < scope.rows:
        msg = (
            f"{scope.table.key}.{spec.name} must be unique but only {room} distinct values fit "
            f"{sql_type.sql}{' with its accepted_values' if accepted is not None else ''}; "
            f"rows={scope.rows}"
        )
        raise ImpossibleConstraintError(msg)


def _decide(
    scope: Scope, spec: ColumnSpec, conclusion: str, *evidence: str, rejected: bool = False
) -> Decision:
    return Decision(scope.table.key, spec.name, conclusion, evidence, rejected)


def _role(
    scope: Scope, spec: ColumnSpec, keys: Keys, pairs: Mapping[str, str]
) -> tuple[Role, Decision | None]:
    """Return what the name makes of a column that has no stronger metadata."""
    name, sql_type = spec.name, scope.types[spec.name]
    if name in keys.unique:
        return Role.UNIQUE, None
    if spec.relationship is not None or spec.accepted_values is not None or name in keys.partitions:
        return Role.PLAIN, None
    if is_id(name):
        found = _pointer_role(scope, spec)
        return _id_role(scope, spec) if found is None else found
    reason = _why_code(scope, spec, pairs)
    if reason is not None:
        role, conclusion, why = Role.CODE, "a short list of codes", reason
    elif is_flag(name) and len(flag_values(name, sql_type)) > 0:
        role, conclusion, why = Role.FLAG, "a flag", "its name asks yes or no"
    else:
        return Role.PLAIN, None
    obstacle = _obstacle(scope, spec)
    if role == Role.CODE and obstacle is None and is_checked(scope.table, name):
        obstacle = "a check constraint limits its values"
    if obstacle is not None:
        return Role.PLAIN, _decide(scope, spec, f"not {conclusion}", why, obstacle, rejected=True)
    return role, _decide(scope, spec, conclusion, why)


def _why_code(scope: Scope, spec: ColumnSpec, pairs: Mapping[str, str]) -> str | None:
    """Return the evidence that a column holds codes, or their descriptions from a lookup."""
    name, catalog = spec.name, scope.catalog
    home = scope.matches.namesakes(scope.ref(name))[0]
    if catalog.lists(home) and home[0] != scope.table.unique_id and name not in pairs:
        return f"{catalog.tables[home[0]].key} lists them"
    if scope.types[name].family not in NUMERIC:
        return None
    if is_code(name):
        return "its name ends in cd"
    if home == scope.ref(name) and catalog.lists(home) and key_stem(name) is not None:
        return "the table lists them"
    label = next((n for n, code in pairs.items() if code == name), None)
    # `http_status_code` has better values of its own.
    stem = key_stem(scope.matches.names[scope.ref(name)])
    is_generic = stem in KNOWN_CODES or not has_rule(name, scope.types[name])
    return f"{label} describes it" if label is not None and is_generic else None


def _code_pool(scope: Scope, spec: ColumnSpec) -> tuple[str, ...]:
    """Return SQL for the codes of a column, or for the descriptions if it holds those."""
    ref, sql_type = scope.ref(spec.name), scope.types[spec.name]
    stem = label_stem(scope.matches.names[ref])
    accepted = has_accepted(scope.catalog, scope.matches, ref)
    if stem is None:
        texts = [c.code for c in codes_for(scope.catalog, scope.matches, ref)]
    else:
        texts = [c.description for c in number_codes(stem)]
        texts = texts if sql_type.family == Family.STRING else []
    return tuple(code_literals(texts, sql_type, accepted=accepted))


def _label(
    scope: Scope, spec: ColumnSpec, code: str, keys: Keys
) -> tuple[Label | None, Decision | None]:
    """Return how a column describes a code, unless its metadata says otherwise."""
    label = plan_label(scope, spec.name, code, unique_code=code in keys.unique)
    if label is None:
        return None, None
    if label.obstacle is not None:
        return None, _decide(
            scope, spec, f"does not describe {code}", label.obstacle, rejected=True
        )
    evidence = ["its name says so"]
    if label.home is not None:
        evidence.append(f"agrees with {scope.catalog.label(label.home)}")
    return label, _decide(scope, spec, f"describes {code}", *evidence)


def _obstacle(scope: Scope, spec: ColumnSpec) -> str | None:
    """Return the metadata that overrules a guess from the name of a column, if any."""
    if spec.meta.is_tuned:
        return "its meta chooses its values"
    return "another table needs its values" if scope.is_demanded(spec.name) else None


def _pointer_role(scope: Scope, spec: ColumnSpec) -> tuple[Role, Decision] | None:
    """Return `POINTER` for an id like `parent_acct_id` in `acct`, which names another row."""
    pointer = scope.matches.pointer(scope.ref(spec.name))
    if pointer is None or not pointer.is_self:
        return None
    evidence = (f"its name ends in {pointer.home[1]}", pointer.part)
    return Role.POINTER, _decide(scope, spec, "points to an earlier row", *evidence)


def _id_role(scope: Scope, spec: ColumnSpec) -> tuple[Role, Decision]:
    """Return `UNIQUE` for the id of the table itself, unless metadata or its type prevents it."""
    table, sql_type, ref = scope.table, scope.types[spec.name], scope.ref(spec.name)
    if spec.meta.is_tuned and sql_type.family not in TEXTUAL:
        why = "its meta chooses its values"
        return Role.PLAIN, _decide(scope, spec, "not numbered", why, rejected=True)
    in_key = any(spec.name in group for group in table.unique_sets)
    checked, demanded = is_checked(table, spec.name), scope.is_demanded(spec.name)
    role = Role.PLAIN if checked or demanded else Role.REPEATING
    owned = scope.matches.owned.get(ref)
    repeats = scope.repeats_things and owned is None
    if repeats or in_key:
        kind = noun(scope.catalog.roles.grain(table.unique_id))
        why = f"the table is {kind}" if repeats else "it is part of a composite key"
        return role, _decide(scope, spec, "repeats", why)
    if owned is None and not (demanded or checked):
        why = _elsewhere(scope, ref)
        return Role.FOREIGN, _decide(scope, spec, "points to another table, so it repeats", why)
    if owned is None and not demanded:
        why = "a check constraint limits its values"
        return role, _decide(scope, spec, "points to another table", why)
    room = capacity(sql_type)
    if not checked and room >= scope.rows:
        why = "another table needs its values" if owned is None else owned
        return Role.UNIQUE, _decide(scope, spec, "unique", why)
    reason = (
        "a check constraint limits it"
        if checked
        else f"{sql_type.sql} holds only {room} distinct values; rows={scope.rows}"
    )
    scope.warnings.append(RepeatingIdWarning(f"{table.key}.{spec.name} is not unique: {reason}"))
    return role, _decide(scope, spec, "not unique", reason, rejected=True)


def _elsewhere(scope: Scope, ref: Ref) -> str:
    """Return why an id points to another table."""
    pointer = scope.matches.pointer(ref)
    if pointer is not None:
        return f"its name ends in {scope.catalog.label(pointer.home)}; {pointer.part}"
    own = own_id(scope.catalog, ref)
    home = scope.catalog.label(scope.matches.namesakes(ref)[0])
    return f"its home is {home}" if own is None else f"the table has its own id, {own}"


def _null_rate(scope: Scope, spec: ColumnSpec) -> tuple[float, Decision | None]:
    """Return how often a nullable column is NULL.

    A column that a relationship refers to is never NULL by chance. Else a parent with few rows
    could have no value for its children.
    """
    rate, gaps = _usual_null_rate(scope, spec)
    if spec.meta.null_rate is None and scope.is_referenced(spec.name):
        return 0.0, gaps
    return rate, gaps


def _usual_null_rate(scope: Scope, spec: ColumnSpec) -> tuple[float, Decision | None]:
    if spec.meta.null_rate is not None:
        return spec.meta.null_rate, None
    rate = scope.null_rate
    dated = scope.types[spec.name].family in {Family.DATE, Family.TIMESTAMP}
    declared = spec.relationship is not None or spec.accepted_values is not None
    if rate == 0 or declared or not dated or not is_rare_event(spec.name):
        return rate, None
    why = "it has not happened to most rows yet"
    if scope.is_demanded(spec.name):
        why = "another table needs its values"
        return rate, _decide(scope, spec, "not mostly NULL", why, rejected=True)
    return max(rate, _RARE_NULL_RATE), _decide(scope, spec, "mostly NULL", why)


def _flag(scope: Scope, spec: ColumnSpec) -> Flag:
    """Return the values of a flag: those a namesake accepts, if any fit, or the usual two."""
    sql_type = scope.types[spec.name]
    usual = flag_values(spec.name, sql_type)
    for ref in scope.matches.namesakes(scope.ref(spec.name)):
        values = scope.catalog.spec_of(ref).accepted_values
        if values is not None and scope.catalog.type_of(ref).family == sql_type.family:
            texts = [v for v in values if sql_type.length is None or len(str(v)) <= sql_type.length]
            casts = tuple(f"TRY_CAST({literal(v)} AS {sql_type.sql})" for v in texts)
            return Flag(f"flag of {scope.catalog.label(ref)}", casts, usual)
    return Flag(f"flag({', '.join(usual)})", usual, usual)


def _peer(scope: Scope, spec: ColumnSpec, role: Role) -> tuple[Peer | None, Decision | None]:
    """Return the column to share values with, if the metadata lets the two agree."""
    sql_type, ref = scope.types[spec.name], scope.ref(spec.name)
    peer = scope.matches.peer(ref, scope.earlier)
    pointer = scope.matches.pointer(ref)
    if pointer is not None:
        if pointer.home[0] not in scope.earlier:
            label = scope.catalog.label(pointer.home)
            why = "it comes later, since putting it first would form a cycle"
            return None, _decide(
                scope, spec, f"does not take values from {label}", why, rejected=True
            )
        peer = pointer.home
    if peer is None or sql_type.family == Family.BOOL:
        return None, None
    label = scope.catalog.label(peer)
    tuned = spec.meta.is_tuned
    conflict = tuned and spec.meta.generator != scope.catalog.spec_of(peer).meta.generator
    demanded = role != Role.UNIQUE and scope.is_demanded(spec.name)
    if demanded or conflict:
        why = "another table needs its values" if demanded else "their meta differs"
        return None, _decide(scope, spec, f"does not share {label}", why, rejected=True)
    home = scope.matches.namesakes(ref)[0]
    evidence = [scope.matches.advantage(peer, ref)]
    if pointer is not None:
        evidence = [f"its name ends in {pointer.home[1]}", pointer.part]
    elif home not in {peer, ref}:
        evidence.append(f"its home {scope.catalog.label(home)} is written later")
    table = scope.catalog.tables[peer[0]]
    values = peer_values(qualified(table.schema, table.identifier), peer[1], sql_type)
    shared = _decide(scope, spec, f"takes values from {label}", *evidence)
    return Peer(f"shared({label})", values), shared


def spined(scope: Scope, spec: ColumnSpec, spine: Spine) -> ColumnPlan:
    """Return the plan for a column whose values come from the spine."""
    sql_type = scope.types[spec.name]
    accepted = accepted_literals(scope.table, spec, sql_type)
    fk, _ = _foreign_key(scope, spec, accepted, unique=False)
    nullable = next(c.nullable for c in spine.columns if c.name == spec.name)
    return ColumnPlan(
        name=spec.name,
        sql_type=sql_type,
        generator=spine.label,
        expr=f"s.{ident(spec.name)}",
        not_null=scope.needs_value(spec.name) or not nullable,
        unique=frozenset({spec.name}) in spine.keys,
        fk=fk,
        accepted=accepted,
        is_spined=True,
    )


def _foreign_key(
    scope: Scope, spec: ColumnSpec, accepted: tuple[str, ...] | None, *, unique: bool
) -> tuple[ForeignKey | None, str]:
    """Find the declared parent of a column.

    Returns:
        The foreign key and the query for the parent values it can use.

    Raises:
        ImpossibleConstraintError: If the parent has no rows.
    """
    rel = spec.relationship
    if rel is None or rel.parent is None:
        return None, ""
    parent = scope.catalog.tables[rel.parent]
    if scope.catalog.counts[parent.unique_id] == 0 and scope.rows > 0:
        msg = f"{scope.table.key}.{spec.name} references {parent.key}, which has 0 rows"
        raise ImpossibleConstraintError(msg)
    target = qualified(parent.schema, parent.identifier)
    values = peer_values(target, rel.field, scope.types[spec.name])
    where = "" if accepted is None else f" WHERE k IN ({', '.join(accepted)})"
    order = " ORDER BY random()" if unique else ""
    pool = f"SELECT list(k{order}) FROM ({values}){where}"  # ruff: ignore[suspicious-sql-string-construction]
    return ForeignKey(parent.key, rel.field), pool
