import warnings
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path

import duckdb

from dbt_dataset_gen.catalog_file import with_catalog
from dbt_dataset_gen.decisions import Decision, DecisionLog
from dbt_dataset_gen.errors import (
    CheckConstraintWarning,
    DatasetGenError,
    DatasetGenWarning,
    ImpossibleConstraintError,
)
from dbt_dataset_gen.fakeit import load_fakeit
from dbt_dataset_gen.manifest import load_manifest
from dbt_dataset_gen.planner import TablePlan, plan
from dbt_dataset_gen.shapes.spine import create_spine
from dbt_dataset_gen.sql import (
    FINAL,
    POOLS,
    SPINE,
    STAGE,
    arithmetic_updates,
    create_pools,
    create_table,
    date_updates,
    execute,
    failing_checks,
    final_select,
    ident,
    label_updates,
    order_updates,
    partner_updates,
    pointer_updates,
    pool_name,
    reorder_updates,
    scalar,
    stage_select,
)
from dbt_dataset_gen.validate import validate

CHECK_RETRIES = 5


@dataclass(frozen=True)
class GenerationReport:
    """Row counts per table, the generator per column, all warnings, and what the names decided."""

    tables: dict[str, int] = field(default_factory=dict)
    generators: dict[str, str] = field(default_factory=dict)
    warnings: tuple[str, ...] = ()
    decisions: tuple[Decision, ...] = ()


def generate(  # ruff: ignore[too-many-parameters] public keyword-only options
    project_dir: str | Path = ".",
    target: str | Path | duckdb.DuckDBPyConnection = "test.duckdb",
    *,
    manifest_path: str | Path | None = None,
    catalog_path: str | Path | None = None,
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
        catalog_path: a `catalog.json` from `dbt docs generate`, which fills types, columns,
            views and sizes that the manifest lacks. Defaults to `<project_dir>/target/catalog.json`
            if that exists. A missing file given here is an error.
        source_paths: keep sources whose YAML path starts with one of these.
        rows: rows per table.
        rows_per_table: per-table overrides keyed by `source_name.table_name`.
        null_rate: chance of NULL in columns without a not_null test or constraint.
        extension_path: local fakeit `.duckdb_extension` to LOAD instead of installing.
        extension_repository: repository to INSTALL fakeit from instead of `community`.
            Both skip DuckDB's signature check when `target` is a path; an open
            connection must allow unsigned extensions itself.

    Returns:
        Row counts, the generator chosen per column, the warnings and the decisions. Warnings
        also go to `warnings.warn`, and decisions to `logging`.

    Raises:
        DatasetGenError: If the manifest, the constraints or DuckDB prevent generation.
    """
    path = (
        Path(project_dir) / "target" / "manifest.json"
        if manifest_path is None
        else Path(manifest_path)
    )
    tables, found = load_manifest(path, source_paths)
    tables, used = with_catalog(
        tables, Path(project_dir), None if catalog_path is None else Path(catalog_path)
    )
    log = DecisionLog()
    log.add(*used)
    plans, planned = plan(tables, rows, rows_per_table, null_rate, log)
    collected = [*found, *planned]
    owned = not isinstance(target, duckdb.DuckDBPyConnection)
    # Local or mirrored fakeit builds fail community signature checks; the user opted in.
    unsigned = extension_path is not None or extension_repository is not None
    config: dict[str, bool | float | int | list[str] | str] = (
        {"allow_unsigned_extensions": True} if unsigned else {}
    )
    conn = duckdb.connect(str(target), config=config) if owned else target
    try:
        load_fakeit(conn, extension_path, extension_repository)
        counts = _generate_tables(conn, plans, collected)
    except duckdb.Error as exc:
        msg = f"DuckDB failed while generating data: {exc}"
        raise DatasetGenError(msg) from exc
    finally:
        if owned:
            conn.close()
    for warning in collected:
        warnings.warn(warning, stacklevel=2)
    generators = {f"{p.table.key}.{c.name}": c.generator for p in plans for c in p.columns}
    return GenerationReport(counts, generators, tuple(str(w) for w in collected), log.decisions)


def _generate_tables(
    conn: duckdb.DuckDBPyConnection,
    plans: Sequence[TablePlan],
    collected: list[DatasetGenWarning],
) -> dict[str, int]:
    parents = {p.table.key: p.target for p in plans}
    counts: dict[str, int] = {}
    for table_plan in plans:
        count = _generate_table(conn, table_plan, collected)
        collected.extend(validate(conn, table_plan, count, parents))
        counts[table_plan.table.key] = count
    return counts


def _generate_table(
    conn: duckdb.DuckDBPyConnection, table_plan: TablePlan, collected: list[DatasetGenWarning]
) -> int:
    table_plan = _build_spine(conn, table_plan)
    pools = create_pools(table_plan)
    if pools is not None:
        execute(conn, pools)
    _require_parent_keys(conn, table_plan)
    execute(conn, f"CREATE SCHEMA IF NOT EXISTS {ident(table_plan.table.schema)}")
    execute(conn, create_table(table_plan))
    count = _build_stage(conn, table_plan)
    if count < table_plan.rows:
        msg = (
            f"{table_plan.table.key}: only {count} of {table_plan.rows} rows satisfy "
            "check constraints"
        )
        collected.append(CheckConstraintWarning(msg))
    _build_final(conn, table_plan, count)
    names = ", ".join(ident(c.name) for c in table_plan.columns)
    insert = f"INSERT INTO {table_plan.target} ({names}) SELECT {names} FROM {FINAL} ORDER BY __pos"  # ruff: ignore[suspicious-sql-string-construction]
    execute(conn, insert)
    execute(conn, f"DROP TABLE {STAGE}")
    execute(conn, f"DROP TABLE {FINAL}")
    execute(conn, f"DROP TABLE IF EXISTS {POOLS}")
    execute(conn, f"DROP TABLE IF EXISTS {SPINE}")
    return count


def _build_spine(conn: duckdb.DuckDBPyConnection, table_plan: TablePlan) -> TablePlan:
    """Write the rows that the shape decides.

    Returns:
        The plan, with as many rows as the spine has if that is fewer.

    Raises:
        DatasetGenError: If the positions have gaps, which means the shape has a bug.
    """
    if table_plan.spine is None:
        return table_plan
    types = {c.name: c.sql_type for c in table_plan.columns}
    execute(conn, create_spine(table_plan.spine, types, table_plan.rows))
    rows = scalar(conn, f"SELECT count(*) FROM {SPINE}")  # ruff: ignore[suspicious-sql-string-construction]
    good = f"count(DISTINCT __pos) FILTER (__pos BETWEEN 1 AND {rows})"
    if scalar(conn, f"SELECT {good} FROM {SPINE}") < rows:  # ruff: ignore[suspicious-sql-string-construction]
        msg = f"{table_plan.table.key}: the rows of its shape have no order; please report this bug"
        raise DatasetGenError(msg)
    return replace(table_plan, rows=rows)


def _require_parent_keys(conn: duckdb.DuckDBPyConnection, table_plan: TablePlan) -> None:
    for index, col in enumerate(table_plan.columns):
        if col.fk is not None and col.pool is not None and table_plan.rows > 0:
            usable = f"SELECT coalesce(len({pool_name(index)}), 0) FROM {POOLS}"  # ruff: ignore[suspicious-sql-string-construction]
            keys = scalar(conn, usable)
            needed = table_plan.rows if col.unique else 1
            if keys < needed:
                msg = (
                    f"{table_plan.table.key}.{col.name} needs {needed} distinct values from "
                    f"{col.fk.parent}.{col.fk.field} but only {keys} are usable"
                )
                raise ImpossibleConstraintError(msg)


def _build_stage(conn: duckdb.DuckDBPyConnection, table_plan: TablePlan) -> int:
    """Fill the stage table with candidate rows.

    Returns:
        How many of them the table keeps.
    """
    has_checks = len(table_plan.checks) > 0
    batch = table_plan.rows * 2 if has_checks else table_plan.rows
    execute(conn, f"CREATE OR REPLACE TEMP TABLE {STAGE} AS {stage_select(table_plan, 0, batch)}")
    for update in order_updates(table_plan, 0):
        execute(conn, update)
    return _apply_checks(conn, table_plan, batch) if has_checks else table_plan.rows


def _apply_checks(conn: duckdb.DuckDBPyConnection, table_plan: TablePlan, batch: int) -> int:
    failing = failing_checks(table_plan.checks)
    delete_failing = f"DELETE FROM {STAGE} WHERE {failing}"  # ruff: ignore[suspicious-sql-string-construction]
    count_stage = f"SELECT count(DISTINCT __row) FROM {STAGE}"  # ruff: ignore[suspicious-sql-string-construction]
    start = batch
    execute(conn, delete_failing)
    for _ in range(CHECK_RETRIES):
        if scalar(conn, count_stage) >= table_plan.rows:
            break
        select = stage_select(table_plan, start, start + batch)
        execute(conn, f"INSERT INTO {STAGE} {select}")
        for update in order_updates(table_plan, start):
            execute(conn, update)
        execute(conn, delete_failing)
        start += batch
    return min(table_plan.rows, scalar(conn, count_stage))


def _build_final(conn: duckdb.DuckDBPyConnection, table_plan: TablePlan, count: int) -> None:
    """Build the final rows from the staged ones.

    Numbering replaces staged dates, so dates that follow a numbered one may move again. Codes
    get their descriptions, pointers their earlier rows, and results their calculations, last.
    """
    execute(conn, f"CREATE OR REPLACE TEMP TABLE {FINAL} AS {final_select(table_plan, count)}")
    updates = [
        *reorder_updates(table_plan),
        *label_updates(table_plan),
        *pointer_updates(table_plan),
        *partner_updates(table_plan),
        *arithmetic_updates(table_plan),
        *date_updates(table_plan),
    ]
    for update in updates:
        execute(conn, update)
