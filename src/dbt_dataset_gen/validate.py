import duckdb

from dbt_dataset_gen.errors import CheckConstraintWarning, DatasetGenError, DatasetGenWarning
from dbt_dataset_gen.planner import ColumnPlan, TablePlan
from dbt_dataset_gen.sql import failing_checks, ident, latest, scalar
from dbt_dataset_gen.types import Family


def validate(
    conn: duckdb.DuckDBPyConnection, plan: TablePlan, rows: int, parents: dict[str, str]
) -> list[DatasetGenWarning]:
    probes = {"row count": f"count(*) <> {rows}"}
    for col in plan.columns:
        probes.update(_column_probes(col))
    for name, preds in plan.orderings:
        probes[f"{name} after {list(preds)}"] = f"bool_or({ident(name)} < {latest(preds)})"
    for group in plan.unique_sets:
        # unique_combination_of_columns groups NULLs together, as row() DISTINCT does.
        columns = ", ".join(ident(n) for n in group)
        probes[f"{list(group)} unique combination"] = f"count(*) <> count(DISTINCT row({columns}))"
    flags = ", ".join(
        f"CAST(CAST(coalesce({p}, FALSE) AS INTEGER) AS VARCHAR)" for p in probes.values()
    )
    row: object = conn.execute(f"SELECT concat({flags}) FROM {plan.target}").fetchall()[0][0]
    failed = [name for name, flag in zip(probes, str(row), strict=True) if flag == "1"]
    for col in plan.columns:
        if col.fk is not None:
            child, field = ident(col.name), ident(col.fk.field)
            orphans = scalar(
                conn,
                f"SELECT count(*) FROM {plan.target} AS c LEFT JOIN {parents[col.fk.parent]} AS p "
                f"ON c.{child} = p.{field} WHERE c.{child} IS NOT NULL AND p.{field} IS NULL",
            )
            if orphans > 0:
                failed.append(f"{col.name} relationships")
    if len(failed) > 0:
        msg = f"{plan.table.key}: generated data violates {failed}; please report this bug"
        raise DatasetGenError(msg)
    if len(plan.checks) == 0:
        return []
    violations = scalar(
        conn, f"SELECT count(*) FROM {plan.target} WHERE {failing_checks(plan.checks)}"
    )
    if violations == 0:
        return []
    return [
        CheckConstraintWarning(f"{plan.table.key}: {violations} rows violate check constraints")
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
    return probes
