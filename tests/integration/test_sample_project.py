import json
import os
import shutil
import subprocess  # ruff: ignore[suspicious-subprocess-import] runs the dbt CLI
import sys
import warnings
from pathlib import Path
from typing import cast

import duckdb
import pytest

from dbt_dataset_gen import generate
from dbt_dataset_gen.manifest import SUPPORTED_SCHEMA

pytestmark = [pytest.mark.integration, pytest.mark.network]

SAMPLE = Path(__file__).parents[1] / "fixtures" / "sample_project"
DBT = str(Path(sys.executable).parent / "dbt")


def _dbt(project: Path, *args: str, database: Path) -> subprocess.CompletedProcess[str]:
    env = {**os.environ, "DBT_PROFILES_DIR": str(project), "DBT_DUCKDB_PATH": str(database)}
    return subprocess.run(  # ruff: ignore[subprocess-without-shell-equals-true] fixed arguments
        [DBT, *args, "--project-dir", str(project)],
        capture_output=True,
        text=True,
        env=env,
        check=False,
    )


@pytest.fixture(scope="module")
def project(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Return a copy of the sample project, parsed with dbt."""
    path = tmp_path_factory.mktemp("sample") / "project"
    _ = shutil.copytree(SAMPLE, path, ignore=shutil.ignore_patterns("target", "logs", "*.duckdb"))
    parsed = _dbt(path, "parse", database=path / "unused.duckdb")
    assert parsed.returncode == 0, parsed.stdout
    return path


def _get(value: object, *keys: str) -> object:
    for key in keys:
        assert isinstance(value, dict)
        value = cast("dict[str, object]", value)[key]
    return value


def test_manifest_shape_of_source_tests(project: Path) -> None:
    """Real dbt manifests have the shape that the parser relies on."""
    manifest: object = json.loads((project / "target" / "manifest.json").read_text())
    assert _get(manifest, "metadata", "dbt_schema_version") == SUPPORTED_SCHEMA
    nodes = _get(manifest, "nodes")
    assert isinstance(nodes, dict)
    tests = {
        k: v
        for k, v in cast("dict[str, object]", nodes).items()
        if k.startswith("test.sample_shop.source_")
    }
    assert len(tests) > 0
    for node in tests.values():
        # dbt does not set attached_node for source tests; the source is in depends_on
        assert _get(node, "attached_node") is None
        depends = _get(node, "depends_on", "nodes")
        assert isinstance(depends, list)
        prefix = "source.sample_shop.shop."
        assert any(str(n).startswith(prefix) for n in cast("list[object]", depends))
    relationship = next(v for k, v in tests.items() if "source_relationships_" in k)
    kwargs = _get(relationship, "test_metadata", "kwargs")
    assert isinstance(kwargs, dict)
    assert {"column_name", "to", "field"} <= set(cast("dict[str, object]", kwargs))
    assert _get(relationship, "test_metadata", "kwargs", "to") == "source('shop', 'customers')"


def _build(project: Path, database: Path) -> None:
    built = _dbt(project, "build", database=database)
    assert built.returncode == 0, built.stdout
    assert "ERROR=0" in built.stdout
    assert "WARN=0" in built.stdout


def test_generate_then_dbt_build(project: Path) -> None:
    """Every dbt model and test passes on the generated data."""
    database = project / "test.duckdb"
    with warnings.catch_warnings(record=True):
        report = generate(project, database, rows=300)
    assert set(report.tables) == {
        "shop.customers",
        "shop.customer_history",
        "shop.addresses",
        "shop.orders",
        "shop.payments",
    }
    assert report.generators["shop.customers.email"] == "fakeit_contact_email"
    assert (
        report.generators["shop.payments.card_number"] == "fakeit_payment_credit_card_luhn_number"
    )
    assert report.generators["shop.payments.attempt"] == "sequence per (order_id)"
    assert report.generators["shop.customer_history.customer_id"] == (
        "shared(shop.customers.customer_id)"
    )
    with duckdb.connect(str(database)) as conn:
        repeats: object = conn.execute("SELECT max(attempt) FROM raw.payments").fetchall()[0][0]
        few: object = conn.execute(
            "SELECT count(*) >= 3 * count(DISTINCT customer_id) "
            "AND count(DISTINCT segment_cd) <= 8 FROM raw.customer_history"
        ).fetchall()[0][0]
    assert isinstance(repeats, int)
    assert repeats > 1
    assert few is True
    _build(project, database)


def _extension() -> Path:
    with duckdb.connect() as probe:
        _ = probe.execute("INSTALL fakeit FROM community")
        path: object = probe.execute(
            "SELECT install_path FROM duckdb_extensions() WHERE extension_name = 'fakeit'"
        ).fetchall()[0][0]
    return Path(str(path))


def test_connection_target(project: Path) -> None:
    """An open connection works as the target."""
    database = project / "conn.duckdb"
    with duckdb.connect(str(database)) as conn, warnings.catch_warnings(record=True):
        report = generate(project, conn, rows=50)
        assert report.tables["shop.orders"] == 250
    _build(project, database)


def test_local_extension_file(project: Path) -> None:
    """A local extension file works in place of an install."""
    database = project / "local.duckdb"
    with warnings.catch_warnings(record=True):
        _ = generate(project, database, rows=20, extension_path=_extension())
    _build(project, database)


def test_catalog_adds_a_column(project: Path) -> None:
    """A catalog in the default place gives a source a column that the YAML lacks."""
    catalog = {
        "sources": {
            "source.sample_shop.shop.customers": {
                "metadata": {"type": "BASE TABLE"},
                "columns": {"loyalty_dt": {"name": "loyalty_dt", "index": 99, "type": "DATE"}},
            }
        }
    }
    _ = (project / "target" / "catalog.json").write_text(json.dumps(catalog))
    database = project / "catalog.duckdb"
    with warnings.catch_warnings(record=True):
        report = generate(project, database, rows=20)
    assert "shop.customers.loyalty_dt" in report.generators
    (project / "target" / "catalog.json").unlink()
