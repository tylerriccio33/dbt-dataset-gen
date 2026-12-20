import os
from collections.abc import Iterator
from pathlib import Path

import duckdb
import pytest
from hypothesis import HealthCheck, settings

from tests.helpers import Data

settings.register_profile(
    "dev", max_examples=25, deadline=None, suppress_health_check=[HealthCheck.too_slow]
)
settings.register_profile(
    "ci", max_examples=100, deadline=None, suppress_health_check=[HealthCheck.too_slow]
)
settings.load_profile(os.environ.get("HYPOTHESIS_PROFILE", "dev"))


@pytest.fixture(scope="session")
def fakeit_installed() -> None:
    """Install fakeit once per session."""
    with duckdb.connect() as conn:
        _ = conn.execute("INSTALL fakeit FROM community")


@pytest.fixture
def conn(fakeit_installed: None) -> Iterator[duckdb.DuckDBPyConnection]:
    """Yield an in-memory connection with fakeit loaded."""
    del fakeit_installed
    with duckdb.connect() as connection:
        _ = connection.execute("LOAD fakeit")
        yield connection


@pytest.fixture
def data(tmp_path: Path, conn: duckdb.DuckDBPyConnection) -> Data:
    """Return a helper that generates into memory."""
    return Data(conn, tmp_path)
