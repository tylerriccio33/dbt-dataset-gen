"""Decide which columns the other columns of the same row calculate."""

from collections.abc import Sequence

from dbt_dataset_gen.checks import all_checks, mentions
from dbt_dataset_gen.columns import ColumnPlan
from dbt_dataset_gen.decisions import Decision
from dbt_dataset_gen.inference.arithmetic import Formula, find_formulas
from dbt_dataset_gen.lifecycle import blocker
from dbt_dataset_gen.scope import Scope


def plan_formulas(
    scope: Scope, columns: Sequence[ColumnPlan]
) -> tuple[tuple[Formula, ...], tuple[Decision, ...]]:
    """Return the calculations that hold in each row, and the decisions about every candidate.

    A result with declared constraints or meta keeps its usual values.
    """
    by_name = {c.name: c for c in columns}
    kept: list[Formula] = []
    decisions: list[Decision] = []
    for formula in find_formulas(scope.types):
        why = _obstacle(scope, by_name[formula.result])
        table, name = scope.table.key, formula.result
        if why is None:
            kept.append(formula)
            decisions.append(Decision(table, name, f"is {formula.text}", ("its name says so",)))
            continue
        lost = f"keeps its usual values, although its name says it is {formula.text}"
        decisions.append(Decision(table, name, lost, (why,), rejected=True))
    return tuple(kept), tuple(decisions)


def _obstacle(scope: Scope, col: ColumnPlan) -> str | None:
    """Return what decides the values of a result, so that a formula cannot set it."""
    spec, table = scope.spec(col.name), scope.table
    if spec.meta.is_tuned:
        return "its meta chooses its values"
    if (why := blocker(col, set())) is not None:
        return why
    if any(mentions(check, col.name) for check in all_checks(table)):
        return "a check constraint limits its values"
    if any(col.name in group for group in table.unique_sets):
        return "it is part of a unique set"
    if scope.is_demanded(col.name) or scope.is_referenced(col.name):
        return "another table needs its values"
    return None
