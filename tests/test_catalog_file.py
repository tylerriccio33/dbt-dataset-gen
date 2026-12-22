"""The optional catalog.json fills what the manifest leaves out."""

import json
from collections.abc import Mapping
from pathlib import Path

import pytest

from dbt_dataset_gen import ManifestError, generate
from dbt_dataset_gen.catalog_file import CatalogTable, apply_catalog, read_catalog
from dbt_dataset_gen.inference.roles import infer_roles
from dbt_dataset_gen.manifest import ColumnSpec, SourceTable
from dbt_dataset_gen.semantics import infer_type
from tests.helpers import Data, column, write_manifest


def entry(
    columns: Mapping[str, str | None],
    *,
    kind: str = "BASE TABLE",
    stats: Mapping[str, object] | None = None,
) -> dict[str, object]:
    """Return a catalog entry whose columns have the types, in that order.

    Returns:
        The entry.
    """
    return {
        "metadata": {"type": kind},
        "columns": {
            n: {"name": n, "index": i, **({} if t is None else {"type": t})}
            for i, (n, t) in enumerate(columns.items(), 1)
        },
        "stats": {} if stats is None else stats,
    }


def rows_stat(value: object, key: str = "row_count", *, include: bool = True) -> dict[str, object]:
    """Return the stats with a row count."""
    return {key: {"id": key, "value": value, "include": include}}


def write_catalog(path: Path, sources: Mapping[str, object]) -> Path:
    """Write a catalog with the entries under the names of their tables.

    Returns:
        The path of the file.
    """
    target = path / "catalog.json"
    _ = target.write_text(
        json.dumps({"sources": {f"source.p.s.{k}": v for k, v in sources.items()}})
    )
    return target


def test_types_and_columns(data: Data, tmp_path: Path) -> None:
    """Untyped columns take the catalog type, a declared one wins, extra columns follow in order."""
    manifest = write_manifest(
        tmp_path, {"acct": [column("open_dt", None), column("bal_amt", "double")]}
    )
    catalog = write_catalog(
        tmp_path,
        {
            "acct": entry(
                {"zeta": "BIGINT", "open_dt": "DATE", "bal_amt": "VARCHAR", "alpha": "DATE"}
            )
        },
    )
    report = generate(
        target=data.conn, manifest_path=manifest, catalog_path=catalog, rows=5, null_rate=0
    )
    types: dict[str, str] = dict(
        data.conn.execute(
            "SELECT column_name, data_type FROM information_schema.columns "
            "WHERE table_name = 'acct' ORDER BY ordinal_position"
        ).fetchall()
    )
    assert types == {
        "open_dt": "DATE",
        "bal_amt": "DOUBLE",
        "zeta": "BIGINT",
        "alpha": "DATE",
    }
    lines = [str(d) for d in report.decisions]
    assert "s.acct.open_dt: type DATE (catalog)" in lines
    assert "s.acct.alpha: added, type DATE (catalog)" in lines
    assert not any("bal_amt" in line and "catalog" in line for line in lines)
    assert not any("no data_type" in w and "open_dt" in w for w in report.warnings)


@pytest.mark.filterwarnings("ignore::dbt_dataset_gen.UntypedColumnWarning")
def test_default_catalog_is_read_and_missing_one_is_ignored(data: Data, tmp_path: Path) -> None:
    """The catalog in `target` helps without a flag, and without it all is as before."""
    (tmp_path / "target").mkdir()
    manifest = write_manifest(tmp_path / "target", {"acct": [column("open_dt", None)]})
    plain = generate(project_dir=tmp_path, target=data.conn, manifest_path=manifest, rows=3)
    assert any("open_dt has no data_type" in w for w in plain.warnings)
    _ = write_catalog(tmp_path / "target", {"acct": entry({"open_dt": "DATE"})})
    used = generate(project_dir=tmp_path, target=data.conn, manifest_path=manifest, rows=3)
    assert not any("open_dt has no data_type" in w for w in used.warnings)


def test_explicit_catalog_must_exist(tmp_path: Path) -> None:
    """A catalog that the user names must exist."""
    with pytest.raises(ManifestError, match="catalog not found"):
        _ = read_catalog(tmp_path / "nope.json", required=True)
    assert read_catalog(tmp_path / "nope.json", required=False) == {}


@pytest.mark.parametrize(
    "content",
    [
        "{not json",
        "[]",
        "{}",
        '{"sources": []}',
        '{"sources": {"a": 1}}',
        '{"sources": {"a": {"columns": []}}}',
        '{"sources": {"a": {"columns": {"x": 1}}}}',
        '{"sources": {"a": {"stats": {"row_count": 1}}}}',
    ],
)
def test_malformed_catalog(tmp_path: Path, content: str) -> None:
    """A catalog of the wrong shape raises ManifestError."""
    path = tmp_path / "catalog.json"
    _ = path.write_text(content)
    with pytest.raises(ManifestError, match="catalog"):
        _ = read_catalog(path, required=True)


def test_unreadable_catalog(tmp_path: Path) -> None:
    """A directory in place of the file raises ManifestError."""
    with pytest.raises(ManifestError, match="cannot read catalog"):
        _ = read_catalog(tmp_path, required=True)


def test_partial_catalog(tmp_path: Path) -> None:
    """Sources that the catalog lacks, and columns without type or index, stay as they are."""
    path = write_catalog(
        tmp_path,
        {"a": {}, "b": {"columns": {"x": {"type": ""}, "y": {"name": "y", "type": 3}}}},
    )
    read = read_catalog(path, required=True)
    assert read["source.p.s.a"] == CatalogTable()
    assert read["source.p.s.b"].columns == (("x", None), ("y", None))
    table = SourceTable("source.p.s.c", "s", "c", "raw", "c", (ColumnSpec("k"),))
    assert apply_catalog([table], read) == ([table], [])


def test_row_hints_keep_ratios(data: Data, tmp_path: Path) -> None:
    """The median table gets `rows`, the others keep their ratio; rows_per_table wins."""
    names = ["a", "b", "c", "d"]
    manifest = write_manifest(tmp_path, {n: [column(f"{n}_id", "integer")] for n in names})
    sizes = {"a": 1000, "b": 2000, "c": 4000}
    catalog = write_catalog(
        tmp_path,
        {n: entry({f"{n}_id": "INTEGER"}, stats=rows_stat(v)) for n, v in sizes.items()},
    )
    report = generate(
        target=data.conn,
        manifest_path=manifest,
        catalog_path=catalog,
        rows=10,
        rows_per_table={"s.c": 7},
    )
    assert report.tables == {"s.a": 5, "s.b": 10, "s.c": 7, "s.d": 10}
    assert "s.a: 5 rows (catalog size hint)" in [str(d) for d in report.decisions]


@pytest.mark.parametrize(
    ("stats", "expected"),
    [
        (rows_stat(100, "num_rows"), {"s.a": 10, "s.b": 10}),
        (rows_stat(100, include=False), {"s.a": 10, "s.b": 10}),
        (rows_stat("many"), {"s.a": 10, "s.b": 10}),
        (rows_stat(0), {"s.a": 10, "s.b": 10}),
    ],
)
def test_row_hints_that_do_not_count(
    data: Data, tmp_path: Path, stats: dict[str, object], expected: dict[str, int]
) -> None:
    """Hints that say exclude, hold no number or hold zero change nothing."""
    manifest = write_manifest(tmp_path, {n: [column(f"{n}_id", "integer")] for n in "ab"})
    catalog = write_catalog(tmp_path, {n: entry({f"{n}_id": "INTEGER"}, stats=stats) for n in "ab"})
    report = generate(target=data.conn, manifest_path=manifest, catalog_path=catalog, rows=10)
    assert report.tables == expected


def test_few_hints_are_ignored(data: Data, tmp_path: Path) -> None:
    """With counts for fewer than half the tables, every table gets `rows`."""
    manifest = write_manifest(tmp_path, {n: [column(f"{n}_id", "integer")] for n in "abc"})
    catalog = write_catalog(tmp_path, {"a": entry({"a_id": "INTEGER"}, stats=rows_stat(5))})
    report = generate(target=data.conn, manifest_path=manifest, catalog_path=catalog, rows=10)
    assert set(report.tables.values()) == {10}


def view_roles(*, is_view: bool) -> str:
    """Return the role of `b.acct` when its twin `a.acct` is a table and it may be a view."""
    base = tuple(ColumnSpec(c) for c in ("acct_id", "sts_cd", "open_dt", "bal_amt"))
    columns = tuple(ColumnSpec(c) for c in ("acct_id", "sts_cd", "risk_cd", "region_cd"))
    tables = {
        "a.acct": SourceTable("a.acct", "a", "acct", "a", "acct", base),
        "b.acct": SourceTable("b.acct", "b", "acct", "b", "acct", columns, is_view=is_view),
    }
    types = {u: {c.name: infer_type(c.name) for c in t.columns} for u, t in tables.items()}
    kind = infer_roles(tables, types).kinds["b.acct"]
    return f"{kind.role} {' '.join(str(d) for d in kind.decisions)}"


def test_view_is_evidence_for_a_copy() -> None:
    """A view with the name of a table and its columns copies it; a table does not."""
    assert view_roles(is_view=False).startswith("entity")
    copy = view_roles(is_view=True)
    assert copy.startswith("copy")
    assert "the catalog says it is a view" in copy


def test_name_still_decides_over_view() -> None:
    """A view that a name marks as a history stays a history."""
    columns = tuple(ColumnSpec(c) for c in ("acct_id", "sts_cd", "eff_dt", "end_dt", "curr_ind"))
    table = SourceTable("s.acct_hist", "s", "acct_hist", "s", "acct_hist", columns, is_view=True)
    types = {table.unique_id: {c.name: infer_type(c.name) for c in columns}}
    assert infer_roles({table.unique_id: table}, types).kinds[table.unique_id].role == "history"


def test_view_is_recorded(tmp_path: Path) -> None:
    """A view from the catalog is a decision."""
    path = write_catalog(tmp_path, {"c": entry({}, kind="VIEW")})
    table = SourceTable("source.p.s.c", "s", "c", "raw", "c", ())
    tables, decisions = apply_catalog([table], read_catalog(path, required=True))
    assert tables[0].is_view
    assert [str(d) for d in decisions] == ["s.c: a view (catalog)"]
