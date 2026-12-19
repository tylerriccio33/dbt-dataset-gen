import argparse
import sys
from collections.abc import Sequence

from dbt_dataset_gen.api import generate
from dbt_dataset_gen.errors import DatasetGenError


class _Args(argparse.Namespace):
    project_dir: str = "."
    target: str = "test.duckdb"
    manifest: str | None = None
    source_paths: list[str] | None = None
    rows: int = 100
    rows_for: list[tuple[str, int]] | None = None
    null_rate: float = 0.1
    extension_path: str | None = None
    extension_repository: str | None = None


def _rows_for(value: str) -> tuple[str, int]:
    key, _, count = value.rpartition("=")
    if len(key) == 0 or not count.isdigit():
        msg = f"expected source.table=N, got {value!r}"
        raise argparse.ArgumentTypeError(msg)
    return key, int(count)


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="dbt-dataset-gen")
    commands = parser.add_subparsers(dest="command", required=True)
    gen = commands.add_parser("generate", help="fill dbt sources with fake data")
    _ = gen.add_argument("--project-dir", default=".")
    _ = gen.add_argument("--target", default="test.duckdb")
    _ = gen.add_argument("--manifest")
    _ = gen.add_argument("--source-path", action="append", dest="source_paths")
    _ = gen.add_argument("--rows", type=int, default=100)
    _ = gen.add_argument("--rows-for", type=_rows_for, action="append", metavar="SRC.TBL=N")
    _ = gen.add_argument("--null-rate", type=float, default=0.1)
    _ = gen.add_argument("--extension-path")
    _ = gen.add_argument("--extension-repository")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Return the exit code after running `dbt-dataset-gen generate ...`."""
    args = _parser().parse_args(argv, namespace=_Args())
    try:
        report = generate(
            args.project_dir,
            args.target,
            manifest_path=args.manifest,
            source_paths=("models/staging",) if args.source_paths is None else args.source_paths,
            rows=args.rows,
            rows_per_table=dict(args.rows_for) if args.rows_for is not None else None,
            null_rate=args.null_rate,
            extension_path=args.extension_path,
            extension_repository=args.extension_repository,
        )
    except DatasetGenError as exc:
        _ = sys.stderr.write(f"error: {exc}\n")
        return 1
    for table, count in report.tables.items():
        _ = sys.stdout.write(f"{table}: {count} rows\n")
        for column, generator in report.generators.items():
            if column.startswith(f"{table}."):
                name = column.removeprefix(f"{table}.")
                _ = sys.stdout.write(f"  {name:<24} {generator}\n")
    return 0
