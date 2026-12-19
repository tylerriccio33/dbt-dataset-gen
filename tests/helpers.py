import json
from collections.abc import Mapping
from pathlib import Path

from dbt_dataset_gen.manifest import SUPPORTED_SCHEMA

type Column = dict[str, object]
type Test = str | tuple[str, Mapping[str, object]]
type Spec = tuple[Column, tuple[Test, ...]]


def column(
    name: str,
    data_type: str | None,
    *,
    tests: tuple[Test, ...] = (),
    constraints: tuple[Mapping[str, object], ...] = (),
    meta: Mapping[str, object] | None = None,
) -> Spec:
    """Return a manifest column and the tests to attach to it."""
    spec: Column = {
        "name": name,
        "data_type": data_type,
        "constraints": list(constraints),
        "meta": {} if meta is None else {"dataset_gen": meta},
    }
    return spec, tests


def _test_node(uid: str, col: str, test: Test) -> dict[str, object]:
    name, kwargs = (test, dict[str, object]()) if isinstance(test, str) else test
    depends = [uid]
    if name == "relationships":
        parent = str(kwargs["to"]).split("'")[3]
        depends = [f"source.p.s.{parent}", uid]
    return {
        "resource_type": "test",
        "column_name": col,
        "attached_node": None,
        "test_metadata": {
            "name": name,
            "kwargs": {**kwargs, "column_name": col},
        },
        "depends_on": {"nodes": depends},
    }


def write_manifest(
    path: Path,
    tables: dict[str, list[Spec]],
    constraints: Mapping[str, list[Mapping[str, object]]] | None = None,
) -> Path:
    """Return the path of a written manifest whose source `s` holds `tables`.

    `constraints` maps a table to its table-level constraints.
    """
    sources: dict[str, object] = {}
    nodes: dict[str, object] = {}
    for table, columns in tables.items():
        uid = f"source.p.s.{table}"
        sources[uid] = {
            "source_name": "s",
            "name": table,
            "schema": "raw",
            "identifier": table,
            "original_file_path": "models/staging/_sources.yml",
            "constraints": [] if constraints is None else constraints.get(table, []),
            "columns": {str(c["name"]): c for c, _ in columns},
        }
        for col, tests in columns:
            for index, test in enumerate(tests):
                name = str(col["name"])
                nodes[f"test.p.{table}.{name}.{index}"] = _test_node(uid, name, test)
    target = path / "manifest.json"
    _ = target.write_text(
        json.dumps(
            {
                "metadata": {"dbt_schema_version": SUPPORTED_SCHEMA},
                "sources": sources,
                "nodes": nodes,
            }
        )
    )
    return target
