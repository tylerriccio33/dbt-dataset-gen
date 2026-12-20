"""Checks a spine against the declared metadata, and drops what might break it."""

from collections.abc import Iterator
from dataclasses import dataclass, replace

from dbt_dataset_gen.checks import all_checks, excludes_negatives, excludes_null, mentions
from dbt_dataset_gen.codelists import fitting_values
from dbt_dataset_gen.decisions import Decision
from dbt_dataset_gen.errors import ImpossibleConstraintError
from dbt_dataset_gen.inference.roles import noun
from dbt_dataset_gen.keys import Keys, key_unique_sets
from dbt_dataset_gen.manifest import ColumnSpec
from dbt_dataset_gen.scope import Scope
from dbt_dataset_gen.shapes.registry import SHAPES
from dbt_dataset_gen.shapes.spine import NoShape, Spine, SpineColumn
from dbt_dataset_gen.types import Family, SqlType


@dataclass(frozen=True)
class Shaped:
    """The spine of a table, if its role has a shape that fits, and how its unique sets hold."""

    spine: Spine | None
    keys: Keys
    decisions: tuple[Decision, ...] = ()


def shape_table(scope: Scope) -> Shaped:
    """Return the accepted spine of a table. Without one, the usual generators fill it."""
    shape = SHAPES.get(scope.kind.role)
    if shape is None or scope.rows == 0:
        return Shaped(None, key_unique_sets(scope))
    found = shape.spine(scope)
    if isinstance(found, NoShape):
        return _unshaped(scope, found.reason)
    obstacles = {c.name: _obstacle(scope, found, c) for c in found.columns}
    dropped = {name: why for name, why in obstacles.items() if why is not None}
    rejected = tuple(_drop(scope, name, why) for name, why in dropped.items())
    spine = replace(
        found,
        columns=tuple(c for c in found.columns if c.name not in dropped),
        keys=tuple(k for k in found.keys if k.isdisjoint(dropped)),
    )
    late = found.reads - set(scope.earlier)
    lost = [name for name in found.grain if name in dropped]
    if len(late) > 0:
        tables = ", ".join(sorted(scope.catalog.tables[uid].key for uid in late))
        return _unshaped(scope, f"{tables} cannot be written first", rejected)
    if len(lost) > 0:
        return _unshaped(scope, f"{lost[0]}: {dropped[lost[0]]}", rejected)
    try:
        keys = key_unique_sets(scope, spine)
    except ImpossibleConstraintError:
        return _unshaped(scope, "a unique set has no column left to make it hold", rejected)
    kept = (
        Decision(scope.table.key, c.name, c.conclusion, (f"the table is {_role(scope)}",))
        for c in spine.columns
    )
    return Shaped(spine, keys, (*rejected, *kept))


def _role(scope: Scope) -> str:
    return noun(scope.kind.role)


def _unshaped(scope: Scope, why: str, rejected: tuple[Decision, ...] = ()) -> Shaped:
    decision = Decision(
        scope.table.key,
        None,
        f"rows do not have the shape of {_role(scope)}",
        (why,),
        rejected=True,
    )
    return Shaped(None, key_unique_sets(scope), (*rejected, decision))


def _drop(scope: Scope, name: str, why: str) -> Decision:
    conclusion = f"keeps its usual values, although the table is {_role(scope)}"
    return Decision(scope.table.key, name, conclusion, (why,), rejected=True)


def _obstacle(scope: Scope, spine: Spine, column: SpineColumn) -> str | None:
    """Return the first requirement on a column that its values might break."""
    return next(_obstacles(scope, spine, column), None)


def _obstacles(scope: Scope, spine: Spine, column: SpineColumn) -> Iterator[str]:
    spec, sql_type = scope.spec(column.name), scope.types[column.name]
    source = None if column.source is None else scope.catalog.spec_of(column.source)
    if not _holds(sql_type, column.sql_type):
        yield f"{column.sql_type.sql} values may not fit {sql_type.sql}"
    if spec.meta.is_tuned and (source is None or source.meta.generator != spec.meta.generator):
        yield "its meta chooses its values"
    if not all(_passes(scope, column, check) for check in all_checks(scope.table)):
        yield "a check constraint limits its values"
    # Rows that differ as a whole may still hold NULL in some columns of their set.
    in_set = any(
        spec.name in group and not spine.implies(frozenset(group))
        for group in scope.table.unique_sets
    )
    if column.nullable and (in_set or scope.needs_value(spec.name)):
        yield "it may not be NULL"
    if not _complies(scope, column, spec, source):
        yield "the values might not be among the accepted_values"
    if spec.relationship is not None and not _is_related(column, spec, source):
        yield "a relationship decides its values"
    if (spec.unique or spec.primary_key) and frozenset({spec.name}) not in spine.keys:
        yield "it must be unique"
    if scope.is_demanded(spec.name) and not column.has_enough:
        yield "another table needs its values"


def _holds(target: SqlType, source: SqlType) -> bool:
    """Return whether the target type holds every value of the source type unchanged."""
    if target.sql == source.sql:
        return True
    if target.family == Family.STRING and source.family == Family.STRING:
        return target.length is None or (
            source.length is not None and source.length <= target.length
        )
    if target.family != source.family:
        return False
    if target.family == Family.INT:
        (low, high), (least, most) = target.int_range, source.int_range
        return low <= least and most <= high
    if target.family == Family.DECIMAL:
        digits = target.precision - target.scale
        return target.scale >= source.scale and digits >= source.precision - source.scale
    return False


def _passes(scope: Scope, column: SpineColumn, check: str) -> bool:
    """Return whether no value of a column can fail a check."""
    name = column.name
    if not mentions(check, name):
        return True
    if excludes_null(check, name):
        return not column.nullable
    if excludes_negatives(check, name) and column.values is not None:
        return all(value.isdigit() and int(value) > 0 for value in column.values)
    # The values of the source pass its checks. Other columns may come from other rows.
    if any(mentions(check, c.name) for c in scope.table.columns if c.name != name):
        return False
    if column.source is None:
        return False
    uid, field = column.source
    theirs = all_checks(scope.catalog.tables[uid])
    return field.lower() == name.lower() and _folded(check) in map(_folded, theirs)


def _folded(check: str) -> str:
    return "".join(check.lower().split())


def _complies(
    scope: Scope, column: SpineColumn, spec: ColumnSpec, source: ColumnSpec | None
) -> bool:
    """Return whether the accepted values of a column include all of its values."""
    if spec.accepted_values is None:
        return True
    if source is not None and source.accepted_values is not None:
        return set(map(str, source.accepted_values)) <= set(map(str, spec.accepted_values))
    allowed = fitting_values(spec.accepted_values, scope.types[spec.name])
    return column.values is not None and set(column.values) <= set(allowed)


def _is_related(column: SpineColumn, spec: ColumnSpec, source: ColumnSpec | None) -> bool:
    """Return whether the values are copies of the parent column, or of another child of it."""
    rel = spec.relationship
    if rel is None or rel.parent is None or column.source is None:
        return False
    if column.source == (rel.parent, rel.field):
        return True
    theirs = None if source is None else source.relationship
    return theirs is not None and (theirs.parent, theirs.field) == (rel.parent, rel.field)
