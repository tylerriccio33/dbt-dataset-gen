import duckdb

from dbt_dataset_gen.columns import ColumnPlan
from dbt_dataset_gen.errors import CheckConstraintWarning, DatasetGenError, DatasetGenWarning
from dbt_dataset_gen.planner import TablePlan
from dbt_dataset_gen.sql import (
    calculated,
    failing_checks,
    has_parts,
    ident,
    latest,
    outside_life,
    scalar,
)
from dbt_dataset_gen.types import Family


def validate(
    conn: duckdb.DuckDBPyConnection, plan: TablePlan, rows: int, parents: dict[str, str]
) -> list[DatasetGenWarning]:
    """Check the written table against its plan.

    Returns:
        A warning if rows break a check constraint.

    Raises:
        DatasetGenError: If the data breaks a guarantee, which means the generator has a bug.
    """
    failed = [
        *_failed_probes(conn, plan, rows),
        *_failed_relationships(conn, plan, parents),
        *_failed_dates(conn, plan),
    ]
    if len(failed) > 0:
        msg = f"{plan.table.key}: generated data violates {failed}; please report this bug"
        raise DatasetGenError(msg)
    if len(plan.checks) == 0:
        return []
    failing = failing_checks(plan.checks)
    count_failing = f"SELECT count(*) FROM {plan.target} WHERE {failing}"  # ruff: ignore[suspicious-sql-string-construction]
    violations = scalar(conn, count_failing)
    if violations == 0:
        return []
    return [
        CheckConstraintWarning(f"{plan.table.key}: {violations} rows violate check constraints")
    ]


def _failed_probes(conn: duckdb.DuckDBPyConnection, plan: TablePlan, rows: int) -> list[str]:
    probes = {"row count": f"count(*) <> {rows}"}
    for col in plan.columns:
        probes.update(_column_probes(col))
    for name, preds in plan.orderings:
        probes[f"{name} after {list(preds)}"] = f"bool_or({ident(name)} < {latest(preds)})"
    for formula in plan.formulas:
        want = calculated(plan, formula)
        done = f"{ident(formula.result)} IS DISTINCT FROM {want} AND {want} IS NOT NULL"
        probes[f"{formula.result} is {formula.text}"] = f"bool_or({has_parts(formula)} AND {done})"
    for group in plan.unique_sets:
        # unique_combination_of_columns groups NULLs together, as row() DISTINCT does.
        columns = ", ".join(ident(n) for n in group)
        probes[f"{list(group)} unique combination"] = f"count(*) <> count(DISTINCT row({columns}))"
    for key in () if plan.spine is None else plan.spine.keys:
        columns = ", ".join(ident(n) for n in sorted(key))
        probes[f"{sorted(key)} per row"] = f"count(*) <> count(DISTINCT row({columns}))"
    flags = ", ".join(
        f"CAST(CAST(coalesce({p}, FALSE) AS INTEGER) AS VARCHAR)" for p in probes.values()
    )
    sql = f"SELECT concat({flags}) FROM {plan.target}"  # ruff: ignore[suspicious-sql-string-construction]
    row: object = conn.execute(sql).fetchall()[0][0]
    return [name for name, flag in zip(probes, str(row), strict=True) if flag == "1"]


def _failed_relationships(
    conn: duckdb.DuckDBPyConnection, plan: TablePlan, parents: dict[str, str]
) -> list[str]:
    failed: list[str] = []
    for col in plan.columns:
        if col.pointer is not None:
            child, field = ident(col.name), ident(col.pointer.target)
            lost = (
                f"SELECT count(*) FROM {plan.target} AS c WHERE c.{child} IS NOT NULL "  # ruff: ignore[suspicious-sql-string-construction]
                f"AND NOT EXISTS (SELECT 1 FROM {plan.target} AS p "
                f"WHERE CAST(p.{field} AS VARCHAR) = CAST(c.{child} AS VARCHAR))"
            )
            if scalar(conn, lost) > 0:
                failed.append(f"{col.name} points to no row")
        if col.fk is not None:
            child, field = ident(col.name), ident(col.fk.field)
            orphans = (
                f"SELECT count(*) FROM {plan.target} AS c "  # ruff: ignore[suspicious-sql-string-construction]
                f"LEFT JOIN {parents[col.fk.parent]} AS p ON c.{child} = p.{field} "
                f"WHERE c.{child} IS NOT NULL AND p.{field} IS NULL"
            )
            if scalar(conn, orphans) > 0:
                failed.append(f"{col.name} relationships")
    return failed


def _failed_dates(conn: duckdb.DuckDBPyConnection, plan: TablePlan) -> list[str]:
    found = plan.dates
    if found is None:
        return []
    return [
        f"{name} is within the life of {found.parent}"
        for name in found.columns
        if scalar(conn, outside_life(plan, found, name)) > 0
    ]


def _column_probes(col: ColumnPlan) -> dict[str, str]:
    c = ident(col.name)
    probes: dict[str, str] = {}
    if col.not_null:
        probes[f"{col.name} not_null"] = f"count(*) <> count({c})"
    if col.unique:
        probes[f"{col.name} unique"] = f"count({c}) <> count(DISTINCT {c})"
    if col.accepted is not None:
        probes[f"{col.name} accepted_values"] = f"bool_or({c} NOT IN ({', '.join(col.accepted)}))"
    if col.sql_type.family == Family.STRING and col.sql_type.length is not None:
        probes[f"{col.name} length"] = f"max(length({c})) > {col.sql_type.length}"
    if col.pointer is not None:
        target = ident(col.pointer.target)
        same = f"CAST({c} AS VARCHAR) = CAST({target} AS VARCHAR)"
        probes[f"{col.name} points to its own row"] = f"bool_or({same})"
    return probes
