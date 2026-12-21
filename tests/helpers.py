import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import duckdb

from dbt_dataset_gen import GenerationReport, generate
from dbt_dataset_gen.manifest import SUPPORTED_SCHEMA

type Column = dict[str, object]
type Test = str | tuple[str, Mapping[str, object]]
type Spec = tuple[Column, tuple[Test, ...]]
# A column, the tests and constraints to add to it, and why the shape gives way.
type Rule = tuple[str, tuple[Test, ...], tuple[Mapping[str, object], ...], str]


@dataclass(frozen=True)
class Table:
    """The columns of a table, with the `meta.dataset_gen` of the table itself."""

    columns: list[Spec]
    meta: Mapping[str, object]


type Tables = Mapping[str, list[Spec] | Table]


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


def with_rules(
    specs: list[Spec],
    name: str,
    *,
    tests: tuple[Test, ...] = (),
    constraints: tuple[Mapping[str, object], ...] = (),
) -> list[Spec]:
    """Return the columns, with tests and constraints added to the one called `name`."""
    return [
        ({**c, "constraints": list(constraints)}, (*t, *tests)) if c["name"] == name else (c, t)
        for c, t in specs
    ]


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
    tables: Tables,
    constraints: Mapping[str, list[Mapping[str, object]]] | None = None,
) -> Path:
    """Return the path of a written manifest whose source `s` holds `tables`.

    `constraints` maps a table to its table-level constraints.
    """
    sources: dict[str, object] = {}
    nodes: dict[str, object] = {}
    for table, spec in tables.items():
        uid = f"source.p.s.{table}"
        columns = spec.columns if isinstance(spec, Table) else spec
        sources[uid] = {
            "source_name": "s",
            "name": table,
            "schema": "raw",
            "identifier": table,
            "original_file_path": "models/staging/_sources.yml",
            "constraints": [] if constraints is None else constraints.get(table, []),
            "columns": {str(c["name"]): c for c, _ in columns},
            "meta": {"dataset_gen": spec.meta} if isinstance(spec, Table) else {},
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


def relationship(table: str, field: str) -> Test:
    """Return a relationships test to a table of the source `s`."""
    return ("relationships", {"to": f"source('s', '{table}')", "field": field})


def unique_set(*names: str) -> Mapping[str, object]:
    """Return a table-level unique constraint over several columns."""
    return {"type": "unique", "columns": list(names)}


def check(expression: str) -> Mapping[str, object]:
    """Return a check constraint."""
    return {"type": "check", "expression": expression}


@dataclass(frozen=True)
class Data:
    """Generated tables in the schema `raw`."""

    conn: duckdb.DuckDBPyConnection
    path: Path

    def run(
        self,
        tables: Tables,
        rows: int = 100,
        counts: Mapping[str, int] | None = None,
        null_rate: float = 0.1,
        constraints: Mapping[str, list[Mapping[str, object]]] | None = None,
    ) -> GenerationReport:
        """Return the report for the generated tables, with the row `counts` by table name."""
        overrides = dict[str, int]() if counts is None else counts
        manifest = write_manifest(self.path, tables, constraints)
        return generate(
            target=self.conn,
            manifest_path=manifest,
            rows=rows,
            rows_per_table={f"s.{k}": v for k, v in overrides.items()},
            null_rate=null_rate,
        )

    def number(self, sql: str) -> float:
        """Return the single number that `sql` selects."""
        value: object = self.conn.execute(sql).fetchall()[0][0]
        return float(str(value))

    def holds(self, sql: str) -> bool:
        """Return whether the single boolean that `sql` selects is true."""
        value: object = self.conn.execute(sql).fetchall()[0][0]
        return bool(value)

    def distinct(self, table: str, name: str) -> int:
        """Return the number of distinct values in a column."""
        return int(self.number(f"SELECT count(DISTINCT {name}) FROM raw.{table}"))  # ruff: ignore[suspicious-sql-string-construction]

    def overlap(self, child: str, home: str, name: str, via: str = "VARCHAR") -> float:
        """Return the share of non-null child rows whose value exists in the home column."""
        return self.number(
            f"SELECT avg(CAST(CAST({name} AS {via}) IN "  # ruff: ignore[suspicious-sql-string-construction]
            f"(SELECT CAST({name} AS {via}) FROM raw.{home} WHERE {name} IS NOT NULL) AS INTEGER)) "
            f"FROM raw.{child} WHERE {name} IS NOT NULL"
        )

    def has_unique_ids(self, table: str, name: str, rows: int) -> bool:
        """Return whether a table has that many rows, each with its own value in a column."""
        count = self.number(f"SELECT count(*) FROM raw.{table}")  # ruff: ignore[suspicious-sql-string-construction]
        return count == rows == self.distinct(table, name)
