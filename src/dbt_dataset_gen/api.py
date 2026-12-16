import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path

import duckdb

from dbt_dataset_gen.errors import (
    CheckConstraintWarning,
    DatasetGenError,
    DatasetGenWarning,
    ImpossibleConstraintError,
)
from dbt_dataset_gen.fakeit import load_fakeit
from dbt_dataset_gen.manifest import load_manifest
from dbt_dataset_gen.planner import TablePlan, plan
from dbt_dataset_gen.sql import (
    FINAL,
    STAGE,
    create_table,
    execute,
    failing_checks,
    final_select,
    ident,
    order_updates,
    scalar,
    stage_select,
)
from dbt_dataset_gen.validate import validate

CHECK_RETRIES = 5


@dataclass(frozen=True)
class GenerationReport:
    """Row counts per table, the generator chosen per column, and all warnings."""

    tables: dict[str, int] = field(default_factory=dict)
    generators: dict[str, str] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()


def generate(  # noqa: PLR0913
    project_dir: str | Path = ".",
    target: str | Path | duckdb.DuckDBPyConnection = "test.duckdb",
    *,
    manifest_path: str | Path | None = None,
    source_paths: Sequence[str] = ("models/staging",),
    rows: int = 100,
    rows_per_table: Mapping[str, int] | None = None,
    null_rate: float = 0.1,
    extension_path: str | Path | None = None,
    extension_repository: str | None = None,
) -> GenerationReport:
    """Fill the dbt sources under `source_paths` with fake data that passes their tests.

    Args:
        project_dir: dbt project root.
        target: DuckDB file path or an open connection.
        manifest_path: defaults to `<project_dir>/target/manifest.json`.
        source_paths: keep sources whose YAML path starts with one of these.
        rows: rows per table.
        rows_per_table: per-table overrides keyed by `source_name.table_name`.
        null_rate: chance of NULL in columns without a not_null test or constraint.
        extension_path: local fakeit `.duckdb_extension` to LOAD instead of installing.
        extension_repository: repository to INSTALL fakeit from instead of `community`.
            Both skip DuckDB's signature check when `target` is a path; an open
            connection must allow unsigned extensions itself.
    """
    path = (
        Path(project_dir) / "target" / "manifest.json"
        if manifest_path is None
        else Path(manifest_path)
    )
    tables, found = load_manifest(path, source_paths)
    plans, planned = plan(tables, rows, rows_per_table, null_rate)
    collected = [*found, *planned]
    owned = not isinstance(target, duckdb.DuckDBPyConnection)
    # Local or mirrored fakeit builds fail community signature checks; the user opted in.
    unsigned = extension_path is not None or extension_repository is not None
    config: dict[str, bool | float | int | list[str] | str] = (
        {"allow_unsigned_extensions": True} if unsigned else {}
    )
    conn = duckdb.connect(str(target), config=config) if owned else target
    counts: dict[str, int] = {}
    generators: dict[str, str] = {}
    try:
        load_fakeit(conn, extension_path, extension_repository)
        parents = {p.table.key: p.target for p in plans}
        for table_plan in plans:
            count = _generate_table(conn, table_plan, collected)
            collected.extend(validate(conn, table_plan, count, parents))
            counts[table_plan.table.key] = count
            for col in table_plan.columns:
                generators[f"{table_plan.table.key}.{col.name}"] = col.generator
    except duckdb.Error as exc:
        msg = f"DuckDB failed while generating data: {exc}"
        raise DatasetGenError(msg) from exc
    finally:
        if owned:
            conn.close()
    for warning in collected:
        warnings.warn(warning, stacklevel=2)
    return GenerationReport(counts, generators, tuple(str(w) for w in collected))


def _generate_table(
    conn: duckdb.DuckDBPyConnection, table_plan: TablePlan, collected: list[DatasetGenWarning]
) -> int:
    rows = table_plan.rows
    for col in table_plan.columns:
        if col.fk is not None and rows > 0:
            keys = scalar(conn, f"SELECT coalesce(len(keys), 0) FROM ({col.fk.keys_sql})")
            needed = rows if col.fk.unique else 1
            if keys < needed:
                msg = (
                    f"{table_plan.table.key}.{col.name} needs {needed} distinct values from "
                    f"{col.fk.parent}.{col.fk.field} but only {keys} are usable"
                )
                raise ImpossibleConstraintError(msg)
    execute(conn, f"CREATE SCHEMA IF NOT EXISTS {ident(table_plan.table.schema)}")
    execute(conn, create_table(table_plan))
    has_checks = len(table_plan.checks) > 0
    batch = rows * 2 if has_checks else rows
    execute(conn, f"CREATE OR REPLACE TEMP TABLE {STAGE} AS {stage_select(table_plan, 0, batch)}")
    for update in order_updates(table_plan, 0):
        execute(conn, update)
    count = _apply_checks(conn, table_plan, batch) if has_checks else rows
    if count < rows:
        msg = f"{table_plan.table.key}: only {count} of {rows} rows satisfy check constraints"
        collected.append(CheckConstraintWarning(msg))
    _build_final(conn, table_plan, count, set())
    duplicated = {
        c.name
        for c in table_plan.columns
        if c.force_sql is not None
        and scalar(
            conn, f"SELECT count({ident(c.name)}) - count(DISTINCT {ident(c.name)}) FROM {FINAL}"
        )
        > 0
    }
    if len(duplicated) > 0:
        _build_final(conn, table_plan, count, duplicated)
    names = ", ".join(ident(c.name) for c in table_plan.columns)
    execute(conn, f"INSERT INTO {table_plan.target} ({names}) SELECT {names} FROM {FINAL}")
    execute(conn, f"DROP TABLE {STAGE}")
    execute(conn, f"DROP TABLE {FINAL}")
    return count


def _build_final(
    conn: duckdb.DuckDBPyConnection, table_plan: TablePlan, count: int, force: set[str]
) -> None:
    select = final_select(table_plan, count, force)
    execute(conn, f"CREATE OR REPLACE TEMP TABLE {FINAL} AS {select}")


def _apply_checks(conn: duckdb.DuckDBPyConnection, table_plan: TablePlan, batch: int) -> int:
    failing = failing_checks(table_plan.checks)
    start = batch
    execute(conn, f"DELETE FROM {STAGE} WHERE {failing}")
    for _ in range(CHECK_RETRIES):
        if scalar(conn, f"SELECT count(*) FROM {STAGE}") >= table_plan.rows:
            break
        execute(conn, f"INSERT INTO {STAGE} {stage_select(table_plan, start, start + batch)}")
        for update in order_updates(table_plan, start):
            execute(conn, update)
        execute(conn, f"DELETE FROM {STAGE} WHERE {failing}")
        start += batch
    return min(table_plan.rows, scalar(conn, f"SELECT count(*) FROM {STAGE}"))
