"""Decides what each column holds, from its metadata first and its name second."""

from dbt_dataset_gen.columns import Draft, Flag, ForeignKey, Peer, Role
from dbt_dataset_gen.decisions import Decision
from dbt_dataset_gen.errors import ImpossibleConstraintError, RepeatingIdWarning
from dbt_dataset_gen.inference.words import is_code, is_flag, is_id, is_rare_event
from dbt_dataset_gen.keys import Keys
from dbt_dataset_gen.manifest import ColumnSpec
from dbt_dataset_gen.matching import own_id
from dbt_dataset_gen.rules import NUMERIC
from dbt_dataset_gen.scope import Scope, accepted_literals, is_checked
from dbt_dataset_gen.semantics import flag_values
from dbt_dataset_gen.sequences import TEXTUAL, capacity, peer_values
from dbt_dataset_gen.sql import literal, qualified
from dbt_dataset_gen.types import Family

# How often a date like `close_dt` is NULL, at least: most accounts are still open.
_RARE_NULL_RATE = 0.7


def draft(scope: Scope, index: int, spec: ColumnSpec, keys: Keys) -> Draft:
    """Return the requirements on a column, with the decisions behind them."""
    table, sql_type = scope.table, scope.types[spec.name]
    accepted = accepted_literals(table, spec, sql_type)
    if spec.name in keys.unique:
        _require_room(scope, spec, accepted)
    role, trait = _role(scope, spec, keys)
    fk, fk_pool = _foreign_key(scope, spec, accepted, unique=role == Role.UNIQUE)
    partition = keys.partitions.get(spec.name, ())
    declared = fk is not None or accepted is not None or len(partition) > 0
    peer, sharing = (None, None) if declared or role == Role.FLAG else _peer(scope, spec, role)
    not_null = spec.not_null or spec.primary_key or spec.name in keys.not_null or is_id(spec.name)
    null_rate, gaps = (0.0, None) if not_null else _null_rate(scope, spec)
    return Draft(
        spec=spec,
        sql_type=sql_type,
        rows=scope.rows,
        index=index,
        length=scope.matches.length(spec.name),
        role=role,
        not_null=not_null,
        null_rate=null_rate,
        accepted=accepted,
        fk=fk,
        fk_pool=fk_pool,
        partition=partition,
        peer=peer,
        flag=_flag(scope, spec) if role == Role.FLAG else None,
        is_checked=is_checked(table, spec.name),
        decisions=tuple(d for d in (trait, sharing, gaps) if d is not None),
    )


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


def _role(scope: Scope, spec: ColumnSpec, keys: Keys) -> tuple[Role, Decision | None]:
    """Return what the name makes of a column that has no stronger metadata."""
    name, sql_type = spec.name, scope.types[spec.name]
    if name in keys.unique:
        return Role.UNIQUE, None
    if spec.relationship is not None or spec.accepted_values is not None or name in keys.partitions:
        return Role.PLAIN, None
    if is_id(name):
        return _id_role(scope, spec)
    if is_code(name) and sql_type.family in NUMERIC:
        role, conclusion, why = Role.CODE, "a short list of codes", "its name ends in cd"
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


def _obstacle(scope: Scope, spec: ColumnSpec) -> str | None:
    """Return the metadata that overrules a guess from the name of a column, if any."""
    if spec.meta.is_tuned:
        return "its meta chooses its values"
    return "another table needs its values" if scope.is_demanded(spec.name) else None


def _id_role(scope: Scope, spec: ColumnSpec) -> tuple[Role, Decision]:
    """Return `UNIQUE` for the id of the table itself, unless metadata or its type prevents it."""
    table, sql_type, ref = scope.table, scope.types[spec.name], (scope.table.unique_id, spec.name)
    if spec.meta.is_tuned and sql_type.family not in TEXTUAL:
        why = "its meta chooses its values"
        return Role.PLAIN, _decide(scope, spec, "not numbered", why, rejected=True)
    in_key = any(spec.name in group for group in table.unique_sets)
    checked, demanded = is_checked(table, spec.name), scope.is_demanded(spec.name)
    role = Role.PLAIN if checked or demanded else Role.REPEATING
    if scope.is_history or in_key:
        why = "the table is a history" if scope.is_history else "it is part of a composite key"
        return role, _decide(scope, spec, "repeats", why)
    owned = scope.matches.owned.get(ref)
    if owned is None and not (demanded or checked):
        own = own_id(table, spec.name)
        home = scope.catalog.label(scope.matches.namesakes(spec.name)[0])
        why = f"its home is {home}" if own is None else f"the table has its own id, {own}"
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


def _null_rate(scope: Scope, spec: ColumnSpec) -> tuple[float, Decision | None]:
    """Return how often a nullable column is NULL."""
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
    for ref in scope.matches.namesakes(spec.name):
        values = scope.catalog.spec_of(ref).accepted_values
        if values is not None and scope.catalog.type_of(ref).family == sql_type.family:
            texts = [v for v in values if sql_type.length is None or len(str(v)) <= sql_type.length]
            casts = tuple(f"TRY_CAST({literal(v)} AS {sql_type.sql})" for v in texts)
            return Flag(f"flag of {scope.catalog.label(ref)}", casts, usual)
    return Flag(f"flag({', '.join(usual)})", usual, usual)


def _peer(scope: Scope, spec: ColumnSpec, role: Role) -> tuple[Peer | None, Decision | None]:
    """Return the column to share values with, if the metadata lets the two agree."""
    sql_type, ref = scope.types[spec.name], (scope.table.unique_id, spec.name)
    peer = scope.matches.peer(ref, scope.earlier)
    if peer is None or sql_type.family == Family.BOOL:
        return None, None
    label = scope.catalog.label(peer)
    tuned = spec.meta.is_tuned
    conflict = tuned and spec.meta.generator != scope.catalog.spec_of(peer).meta.generator
    demanded = role != Role.UNIQUE and scope.is_demanded(spec.name)
    if demanded or conflict:
        why = "another table needs its values" if demanded else "their meta differs"
        return None, _decide(scope, spec, f"does not share {label}", why, rejected=True)
    home = scope.matches.namesakes(spec.name)[0]
    evidence = [scope.matches.advantage(peer, ref)]
    if home not in {peer, ref}:
        evidence.append(f"its home {scope.catalog.label(home)} is written later")
    table = scope.catalog.tables[peer[0]]
    values = peer_values(qualified(table.schema, table.identifier), peer[1], sql_type)
    shared = _decide(scope, spec, f"takes values from {label}", *evidence)
    return Peer(f"shared({label})", values), shared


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
