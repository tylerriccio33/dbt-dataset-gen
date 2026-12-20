import duckdb
import pytest

from dbt_dataset_gen.errors import DatasetGenError
from dbt_dataset_gen.fakeit import REGISTRY, load_fakeit
from dbt_dataset_gen.generators import FAKE_DATE, META_ONLY
from dbt_dataset_gen.rules import RULES


def test_registry_matches_extension(conn: duckdb.DuckDBPyConnection) -> None:
    """The registry lists exactly the functions that fakeit provides."""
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
    """Each registered call is valid SQL."""
    fn = REGISTRY[name]
    call = fn.call(*("1.0", "2.0")[: len(fn.args)])
    rows = conn.execute(f"SELECT {call} FROM range(5)").fetchall()  # ruff: ignore[suspicious-sql-string-construction]
    assert len(rows) == 5


def test_every_function_is_reachable() -> None:
    """Some column name leads to every useful function."""
    used = {f for rule in RULES for v in rule.variants for f in v.fakeit}
    used |= {rule.ranged for rule in RULES if rule.ranged is not None}
    used |= set(FAKE_DATE.fakeit)
    assert used | META_ONLY == set(REGISTRY)
    assert used.isdisjoint(META_ONLY)


def test_load_errors(fakeit_installed: None, tmp_path: object) -> None:
    """Load errors mention unsigned extensions only when they apply."""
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
