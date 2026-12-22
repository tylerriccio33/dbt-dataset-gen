"""Reads dbt's `target/catalog.json` for what the manifest leaves out of the sources."""

import json
from collections.abc import Sequence
from dataclasses import dataclass, replace
from operator import itemgetter
from pathlib import Path
from typing import cast

from dbt_dataset_gen.decisions import Decision
from dbt_dataset_gen.errors import ManifestError
from dbt_dataset_gen.manifest import ColumnSpec, SourceTable

_ROW_STATS = ("row_count", "num_rows")


@dataclass(frozen=True)
class CatalogTable:
    """What the catalog knows of a source: column types, whether it is a view, and its rows."""

    columns: tuple[tuple[str, str | None], ...] = ()
    is_view: bool = False
    rows: int | None = None


def read_catalog(path: Path, *, required: bool) -> dict[str, CatalogTable]:
    """Read the sources of the catalog at `path`, by unique id.

    Without `required`, a missing file gives no tables.

    Returns:
        The tables of the catalog, or none if the file is not there.

    Raises:
        ManifestError: If the file is missing and `required`, or does not parse.
    """
    try:
        raw: object = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        if required:
            msg = f"catalog not found at {path}; run `dbt docs generate` first"
            raise ManifestError(msg) from exc
        return {}
    except (OSError, ValueError) as exc:
        msg = f"cannot read catalog {path}: {exc}"
        raise ManifestError(msg) from exc
    sources = _obj(_obj(raw, "catalog").get("sources"), "sources")
    return {uid: _table(_obj(node, uid), uid) for uid, node in sources.items()}


def _obj(value: object, where: str) -> dict[str, object]:
    if not isinstance(value, dict):
        msg = f"catalog: expected an object at {where}"
        raise ManifestError(msg)
    return {str(k): v for k, v in cast("dict[object, object]", value).items()}


def _table(node: dict[str, object], uid: str) -> CatalogTable:
    columns = _obj(node.get("columns", {}), f"{uid}.columns")
    found: list[tuple[float, str, str | None]] = []
    for key, raw in columns.items():
        col = _obj(raw, f"{uid}.columns.{key}")
        name, kind, index = col.get("name", key), col.get("type"), col.get("index")
        found.append(
            (
                index if isinstance(index, int | float) else float("inf"),
                str(name),
                kind if isinstance(kind, str) and len(kind) > 0 else None,
            )
        )
    meta = _obj(node.get("metadata", {}), f"{uid}.metadata")
    stats = _obj(node.get("stats", {}), f"{uid}.stats")
    return CatalogTable(
        tuple((name, kind) for _, name, kind in sorted(found, key=itemgetter(0, 1))),
        str(meta.get("type", "")).upper() == "VIEW",
        _rows(stats, uid),
    )


def _rows(stats: dict[str, object], uid: str) -> int | None:
    for key in _ROW_STATS:
        stat = _obj(stats[key], f"{uid}.stats.{key}") if key in stats else {}
        value = stat.get("value")
        if stat.get("include") is True and isinstance(value, int | float):
            return int(value)
    return None


def with_catalog(
    tables: Sequence[SourceTable], project_dir: Path, catalog_path: Path | None
) -> tuple[list[SourceTable], list[Decision]]:
    """Fill the sources from the catalog that `catalog_path` names, or else the usual one.

    Returns:
        The sources, and a decision for each use of the catalog.
    """
    path = project_dir / "target" / "catalog.json" if catalog_path is None else catalog_path
    return apply_catalog(tables, read_catalog(path, required=catalog_path is not None))


def apply_catalog(
    tables: Sequence[SourceTable], catalog: dict[str, CatalogTable]
) -> tuple[list[SourceTable], list[Decision]]:
    """Fill the sources from the catalog: types, columns, views and size hints.

    Returns:
        The sources, and a decision for each use of the catalog. The manifest always wins.
    """
    result: list[SourceTable] = []
    decisions: list[Decision] = []
    for table in tables:
        known = catalog.get(table.unique_id)
        if known is None:
            result.append(table)
            continue
        columns, said = _columns(table, known)
        decisions.extend(Decision(table.key, name, what) for name, what in said)
        if known.is_view:
            decisions.append(Decision(table.key, None, "a view (catalog)"))
        result.append(replace(table, columns=columns, is_view=known.is_view, size_hint=known.rows))
    return result, decisions


def _columns(
    table: SourceTable, known: CatalogTable
) -> tuple[tuple[ColumnSpec, ...], list[tuple[str, str]]]:
    types = {name.lower(): kind for name, kind in known.columns}
    said: list[tuple[str, str]] = []
    columns: list[ColumnSpec] = []
    for col in table.columns:
        kind = types.get(col.name.lower())
        if col.data_type is None and kind is not None:
            col = replace(col, data_type=kind)  # ruff: ignore[redefined-for-or-with-target]
            said.append((col.name, f"type {kind} (catalog)"))
        columns.append(col)
    have = {c.name.lower() for c in table.columns}
    for name, kind in known.columns:
        if name.lower() not in have:
            columns.append(ColumnSpec(name, data_type=kind))
            said.append((name, f"added, type {kind} (catalog)"))
    return tuple(columns), said
