import dbt_dataset_gen


def test_version() -> None:
    """The package exposes its version."""
    assert dbt_dataset_gen.__version__ == "0.1.0"
