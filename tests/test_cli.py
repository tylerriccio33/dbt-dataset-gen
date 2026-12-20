import logging
from pathlib import Path

import pytest

from dbt_dataset_gen.cli import main
from tests.helpers import column, write_manifest


def test_generate(
    tmp_path: Path, capsys: pytest.CaptureFixture[str], fakeit_installed: None
) -> None:
    """The command passes its options on and prints the report."""
    del fakeit_installed
    manifest = write_manifest(
        tmp_path, {"a": [column("id", "integer")], "b": [column("email", "text")]}
    )
    code = main(
        [
            "generate",
            "--manifest",
            str(manifest),
            "--target",
            str(tmp_path / "x.duckdb"),
            "--rows",
            "3",
            "--rows-for",
            "s.b=2",
            "--source-path",
            "models",
            "--null-rate",
            "0",
        ]
    )
    assert code == 0
    out = capsys.readouterr().out
    assert "s.a: 3 rows" in out
    assert "s.b: 2 rows" in out
    assert "fakeit_contact_email" in out


def test_error_exit(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    """A library error prints to stderr and exits with 1."""
    assert main(["generate", "--project-dir", str(tmp_path)]) == 1
    assert "dbt parse" in capsys.readouterr().err


@pytest.mark.parametrize("value", ["s.b", "=3", "s.b=x"])
def test_bad_rows_for(value: str, capsys: pytest.CaptureFixture[str]) -> None:
    """A malformed `--rows-for` explains the expected format."""
    with pytest.raises(SystemExit):
        _ = main(["generate", "--rows-for", value])
    assert "source.table=N" in capsys.readouterr().err


@pytest.mark.parametrize("level", [0, 1, 2])
def test_verbose(
    level: int,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    fakeit_installed: None,
) -> None:
    """`-v` prints the conclusions to stderr, and `-vv` the rejected guesses too."""
    del fakeit_installed
    columns = [column("acct_id", "integer"), column("eff_dt", "date"), column("vip_ind", "char(1)")]
    manifest = str(write_manifest(tmp_path, {"acct": columns}))
    target = str(tmp_path / "x.duckdb")
    for _ in range(2):
        assert main(["generate", *["-v"] * level, "--manifest", manifest, "--target", target]) == 0
        output = capsys.readouterr()
        # A handler that outlives its run would print every line twice in the second one.
        assert output.err.count("s.acct.vip_ind: a flag (its name asks yes or no)\n") == (level > 0)
        assert output.err.count("s.acct: not a history (") == (level > 1)
        assert "not a history" not in output.out
    assert logging.getLogger("dbt_dataset_gen").level == logging.NOTSET
