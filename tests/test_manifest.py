import json
from pathlib import Path

import pytest

from dbt_dataset_gen.errors import ManifestError, UnsupportedTestWarning
from dbt_dataset_gen.manifest import (
    ColumnMeta,
    Json,
    Relationship,
    SourceTable,
    load_manifest,
    parse_manifest,
)

FIXTURES = Path(__file__).parent / "fixtures" / "manifests"
CUSTOMERS = "source.shop_project.shop.customers"


def _load() -> Json:
    raw: Json = json.loads((FIXTURES / "minimal.json").read_text())
    return raw


def _tables(manifest: Json) -> dict[str, SourceTable]:
    tables, _ = parse_manifest(manifest, ["models/staging"])
    return {t.name: t for t in tables}


def _source(columns: dict[str, object] | None = None, **extra: object) -> Json:
    return {
        "source_name": "s",
        "name": "t",
        "schema": "raw",
        "identifier": "t",
        "original_file_path": "models/staging/s.yml",
        "columns": {} if columns is None else columns,
        **extra,
    }


def test_minimal_fixture() -> None:
    tables, warnings = load_manifest(FIXTURES / "minimal.json", ["models/staging"])
    by_name = {t.name: t for t in tables}
    assert set(by_name) == {"customers", "orders"}
    customers = {c.name: c for c in by_name["customers"].columns}
    assert by_name["customers"].key == "shop.customers"
    assert customers["customer_id"].primary_key
    assert customers["customer_id"].not_null
    assert customers["customer_id"].unique
    assert customers["email"].unique
    assert customers["tier"].accepted_values == ("bronze", "silver", "gold")
    assert customers["is_active"].data_type is None
    assert customers["home_lat"].meta == ColumnMeta(min=40.0, max=41.0)
    assert customers["nickname"].meta == ColumnMeta(fakeit="animal_pet_name", null_rate=0.0)
    orders = {c.name: c for c in by_name["orders"].columns}
    assert orders["order_id"].not_null
    assert orders["order_id"].unique
    assert orders["customer_id"].relationship == Relationship(
        "source('shop', 'customers')", "customer_id", CUSTOMERS
    )
    assert orders["amount"].checks == ("amount >= 0",)
    assert [type(w) for w in warnings] == [UnsupportedTestWarning] * 2


def test_missing_and_malformed(tmp_path: Path) -> None:
    with pytest.raises(ManifestError, match="dbt parse"):
        _ = load_manifest(tmp_path / "manifest.json", ["models"])
    with pytest.raises(ManifestError, match="cannot read"):
        _ = load_manifest(FIXTURES / "malformed.json", ["models"])
    with pytest.raises(ManifestError, match="expected an object"):
        _ = parse_manifest({"sources": []}, ["models"])
    with pytest.raises(ManifestError, match="expected a string"):
        _ = parse_manifest({"sources": {"x": _source(name=3)}}, ["models"])
    with pytest.raises(ManifestError, match="expected a list"):
        _ = parse_manifest({"sources": {"x": _source(constraints={})}}, ["models"])


def test_table_constraints() -> None:
    constraints = [
        {"type": "primary_key", "columns": ["a", "b"]},
        {"type": "unique", "columns": ["c", "d"]},
        {"type": "unique", "columns": ["e"]},
        {"type": "check", "columns": list[str](), "expression": "a <> b"},
        {"type": "check", "columns": ["c"], "expression": "c > 0"},
        {"type": "foreign_key", "columns": ["f"], "to": "source('s', 't')", "to_columns": ["a"]},
        {"type": "custom", "columns": ["a"]},
    ]
    manifest: Json = {"sources": {"source.p.s.t": _source(constraints=constraints)}}
    table = _tables(manifest)["t"]
    cols = {c.name: c for c in table.columns}
    assert table.unique_sets == (("a", "b"), ("c", "d"))
    assert table.checks == ("a <> b",)
    assert cols["a"].not_null
    assert not cols["c"].not_null
    assert cols["c"].checks == ("c > 0",)
    assert cols["e"].unique
    assert cols["f"].relationship == Relationship("source('s', 't')", "a", "source.p.s.t")


def test_foreign_key_needs_one_column() -> None:
    bad = [{"type": "foreign_key", "columns": ["f"], "to": "ref('x')", "to_columns": list[str]()}]
    with pytest.raises(ManifestError, match="exactly one"):
        _ = parse_manifest({"sources": {"x": _source(constraints=bad)}}, ["models"])


@pytest.mark.parametrize(
    ("options", "match"),
    [
        ({"seed": 1}, "unknown dataset_gen"),
        ({"null_rate": 2}, "between 0 and 1"),
        ({"min": "low"}, "must be a number"),
        ({"max": True}, "must be a number"),
        ({"fakeit": 1}, "expected a string"),
    ],
)
def test_bad_meta(options: Json, match: str) -> None:
    columns: dict[str, object] = {"c": {"name": "c", "meta": {"dataset_gen": options}}}
    with pytest.raises(ManifestError, match=match):
        _ = parse_manifest({"sources": {"x": _source(columns)}}, ["models"])


def test_meta_without_config() -> None:
    columns: dict[str, object] = {"c": {"name": "C", "config": {"tags": []}}}
    cols = _tables({"sources": {"x": _source(columns)}})["t"].columns
    assert cols[0].meta == ColumnMeta()


def _test_node(**fields: object) -> Json:
    return {"resource_type": "test", "depends_on": {"nodes": ["source.p.s.t"]}, **fields}


def test_test_discovery_fallbacks() -> None:
    nodes: dict[str, object] = {
        # owner found from depends_on; column from kwargs
        "t1": _test_node(
            test_metadata={"name": "not_null", "kwargs": {"column_name": "a"}}, column_name=None
        ),
        # relationship to a model: unresolved parent, owner from depends_on minus the parent
        "t2": _test_node(
            column_name="b",
            test_metadata={"name": "relationships", "kwargs": {"to": "ref('m')", "field": "id"}},
        ),
        # test on a column without metadata entry is created
        "t3": _test_node(
            column_name="C",
            test_metadata={"name": "unique", "kwargs": {}},
        ),
        # no column
        "t4": _test_node(test_metadata={"name": "unique", "kwargs": {}}),
        # depends on nothing selected
        "t5": {
            "resource_type": "test",
            "depends_on": {"nodes": ["model.p.m"]},
            "attached_node": "model.p.m",
        },
        # ambiguous owner
        "t6": {
            "resource_type": "test",
            "depends_on": {"nodes": ["source.p.s.t", "source.p.s.u"]},
            "test_metadata": {"name": "unique"},
            "column_name": "a",
        },
        # self-referencing relationship: owner is the parent
        "t7": _test_node(
            column_name="d",
            test_metadata={
                "name": "relationships",
                "kwargs": {"to": "source('s', 't')", "field": "c"},
            },
        ),
        "m": {"resource_type": "model"},
    }
    columns: dict[str, object] = {"c": {"name": "c", "data_type": "int"}}
    manifest: Json = {"sources": {"source.p.s.t": _source(columns)}, "nodes": nodes}
    tables, warnings = parse_manifest(manifest, ["models/staging"])
    cols = {c.name: c for c in tables[0].columns}
    assert cols["a"].not_null
    assert cols["b"].relationship == Relationship("ref('m')", "id", None)
    assert cols["c"].unique
    assert cols["d"].relationship == Relationship("source('s', 't')", "c", "source.p.s.t")
    assert [str(w) for w in warnings] == ["t4: test has no column"]


def test_empty_selection_fails() -> None:
    with pytest.raises(ManifestError, match=r"no sources found under \['models/marts'\]"):
        _ = parse_manifest({"sources": {"x": _source()}}, ["models/marts"])


@pytest.mark.parametrize(
    ("file_path", "source_path"),
    [
        ("models\\staging\\shop\\_sources.yml", "models/staging"),
        ("models/staging/_sources.yml", "models\\staging\\"),
        ("models/staging/_sources.yml", "./models/staging/"),
        ("models/staging/_sources.yml", "models/staging/_sources.yml"),
        ("models/staging/_sources.yml", "."),
    ],
)
def test_path_matching(file_path: str, source_path: str) -> None:
    source = _source(original_file_path=file_path)
    tables, _ = parse_manifest({"sources": {"x": source}}, [source_path])
    assert [t.name for t in tables] == ["t"]


def test_path_matching_respects_directory_boundaries() -> None:
    sources = {
        "x": _source(original_file_path="models/staging_old/s.yml"),
        "y": _source(name="u", original_file_path="models/staging/s.yml"),
    }
    tables, _ = parse_manifest({"sources": sources}, ["models/staging"])
    assert [t.name for t in tables] == ["u"]


@pytest.mark.parametrize(
    "metadata",
    [{}, {"dbt_schema_version": "https://schemas.getdbt.com/dbt/manifest/v11.json"}],
)
def test_rejects_unsupported_schema(tmp_path: Path, metadata: Json) -> None:
    path = tmp_path / "manifest.json"
    _ = path.write_text(json.dumps({"metadata": metadata, "sources": {}}))
    with pytest.raises(ManifestError, match="unsupported manifest schema"):
        _ = load_manifest(path, ["models"])


def test_unique_combination_of_columns() -> None:
    def combination(namespace: str | None, columns: list[str]) -> Json:
        return {
            "resource_type": "test",
            "attached_node": None,
            "column_name": None,
            "depends_on": {"nodes": ["source.p.s.t"]},
            "test_metadata": {
                "name": "unique_combination_of_columns",
                "namespace": namespace,
                "kwargs": {"combination_of_columns": columns},
            },
        }

    columns: dict[str, object] = {"A": {"name": "A", "data_type": "int"}}
    nodes = {
        "t1": combination("dbt_utils", ["a", "b"]),
        "t2": combination(None, ["b", "c"]),
        "t3": combination("other_pkg", ["a"]),
    }
    manifest: Json = {"sources": {"source.p.s.t": _source(columns)}, "nodes": nodes}
    tables, warnings = parse_manifest(manifest, ["models/staging"])
    assert tables[0].unique_sets == (("A", "b"), ("b", "c"))
    assert [str(w) for w in warnings] == ["t3: this test is not guaranteed"]
