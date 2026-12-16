import duckdb
import pytest

from dbt_dataset_gen.errors import DatasetGenError
from dbt_dataset_gen.fakeit import REGISTRY, load_fakeit
from dbt_dataset_gen.semantics import FAKE_DATE, META_ONLY, RULES


def test_registry_matches_extension(conn: duckdb.DuckDBPyConnection) -> None:
    rows = conn.execute(
        "SELECT DISTINCT function_name, return_type FROM duckdb_functions() "
        "WHERE function_name LIKE 'fakeit_%'"
    ).fetchall()
    actual: dict[str, str] = {}
    for row in rows:
        name: object = row[0]
        returns: object = row[1]
        actual[str(name)] = str(returns)
    assert len(actual) == 120
    assert actual == {f.name: f.returns for f in REGISTRY.values()}


@pytest.mark.parametrize("name", sorted(REGISTRY))
def test_every_function_runs(conn: duckdb.DuckDBPyConnection, name: str) -> None:
    fn = REGISTRY[name]
    rows = conn.execute(
        f"SELECT {fn.call(*('1.0', '2.0')[: len(fn.args)])} FROM range(5)"
    ).fetchall()
    assert len(rows) == 5


def test_every_function_is_reachable() -> None:
    used = {f for rule in RULES for v in rule.variants for f in v.fakeit}
    used |= {rule.ranged for rule in RULES if rule.ranged is not None}
    used |= set(FAKE_DATE.fakeit)
    assert used | META_ONLY == set(REGISTRY)
    assert used.isdisjoint(META_ONLY)


def test_load_errors(fakeit_installed: None, tmp_path: object) -> None:
    del fakeit_installed
    with duckdb.connect() as conn:
        with pytest.raises(DatasetGenError, match="allow_unsigned_extensions"):
            load_fakeit(conn, extension_path=f"{tmp_path}/missing.duckdb_extension")
        with pytest.raises(DatasetGenError, match="could not load"):
            load_fakeit(conn, repository=f"{tmp_path}/empty-repo")

        load_fakeit(conn)
        assert conn.execute("SELECT fakeit_bool() IS NOT NULL").fetchall() == [(True,)]
    with duckdb.connect(config={"allow_community_extensions": "false"}) as conn:
        with pytest.raises(DatasetGenError, match="could not load") as error:
            load_fakeit(conn)
        assert "community-signed" not in str(error.value)
