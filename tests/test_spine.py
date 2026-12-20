"""The rows that a shape decides, with sketches of the shapes that are still to come."""

from collections.abc import Callable, Mapping
from dataclasses import dataclass, replace

import duckdb
import pytest

from dbt_dataset_gen import CheckConstraintWarning, DatasetGenError
from dbt_dataset_gen.inference.markers import TableRole
from dbt_dataset_gen.scope import Scope
from dbt_dataset_gen.shapes.registry import SHAPES, Shape
from dbt_dataset_gen.shapes.spine import NoShape, Spine, SpineColumn
from dbt_dataset_gen.sql import ident, qualified
from tests.helpers import Data, Spec, Table, Test, check, column, relationship, unique_set
from tests.test_lookups import accepts

type Build = Callable[[Scope], Spine | NoShape]

ACCT: list[Spec] = [
    column("acct_id", "integer"),
    column("sts_cd", "varchar(4)"),
    column("bal_amt", "decimal(12,2)"),
    column("open_dt", "date"),
    column("close_dt", "date"),
]


@dataclass(frozen=True)
class Shapes:
    """Registers shapes for the length of a test."""

    patch: pytest.MonkeyPatch

    def use(self, role: TableRole, rows: Callable[[Scope], int], spine: Build) -> None:
        """Give a role a shape."""
        self.patch.setitem(SHAPES, role, Shape(rows, spine))


@pytest.fixture
def shapes(monkeypatch: pytest.MonkeyPatch) -> Shapes:
    """Return the registry of shapes, restored after the test."""
    return Shapes(monkeypatch)


def base_of(scope: Scope) -> tuple[str, str]:
    """Return the id of the base table and its name in SQL."""
    uid = str(scope.kind.base)
    table = scope.catalog.tables[uid]
    return uid, qualified(table.schema, table.identifier)


def copied(scope: Scope) -> dict[str, SpineColumn]:
    """Return the columns that the table shares with its base."""
    uid, _ = base_of(scope)
    theirs = {c.name: c for c in scope.catalog.tables[uid].columns}
    return {
        c.name: SpineColumn(
            c.name,
            scope.catalog.type_of((uid, c.name)),
            "a copy",
            source=(uid, c.name),
            nullable=not theirs[c.name].not_null and c.name != "acct_id",
        )
        for c in scope.table.columns
        if c.name in theirs
    }


def base_rows(scope: Scope) -> int:
    """Return as many rows as the base has."""
    return scope.catalog.counts[base_of(scope)[0]]


def copy_rows(scope: Scope) -> Spine | NoShape:
    """Return every row of the base, as PR 3 wants."""
    uid, source = base_of(scope)
    if scope.rows > base_rows(scope):
        return NoShape(f"its base has only {base_rows(scope)} rows")
    columns = copied(scope)
    names = "".join(f", {ident(n)}" for n in columns)
    return Spine(
        label="copy",
        query=f"SELECT row_number() OVER (ORDER BY rowid) AS __pos{names} FROM {source}",  # ruff: ignore[suspicious-sql-string-construction]
        columns=tuple(columns.values()),
        grain=frozenset({"acct_id"}),
        keys=tuple(frozenset({n}) for n in columns if scope.is_distinct((uid, n))),
        reads=frozenset({uid}),
    )


def versions(scope: Scope) -> Spine | NoShape:
    """Return up to three versions per id, of which the latest equals the base, as PR 3 wants."""
    uid, source = base_of(scope)
    columns = copied(scope)
    values = "".join(
        f", CASE WHEN v = n THEN b.{ident(c)} ELSE o.{ident(c)} END AS {ident(c)}"
        for c in columns
        if c != "acct_id"
    )
    numbered = f"(SELECT *, row_number() OVER (ORDER BY rowid) AS k FROM {source})"  # ruff: ignore[suspicious-sql-string-construction]
    size = f"(SELECT count(*) FROM {source})"  # ruff: ignore[suspicious-sql-string-construction]
    query = f"""
        SELECT row_number() OVER (ORDER BY v = n DESC, b.k, v) AS __pos, b.acct_id,
            DATE '2020-01-01' + CAST(30 * v AS INTEGER) AS eff_dt,
            CASE WHEN v < n THEN DATE '2020-01-01' + CAST(30 * (v + 1) AS INTEGER) END AS end_dt
            {values}
        FROM (SELECT *, 1 + k % 3 AS n FROM {numbered}) AS b, range(1, 4) AS r(v)
        LEFT JOIN {numbered} AS o ON o.k = 1 + (b.k * 7 + v) % {size}
        WHERE v <= n
    """  # ruff: ignore[suspicious-sql-string-construction]
    dates = [
        SpineColumn("eff_dt", scope.types["eff_dt"], "starts a version"),
        SpineColumn("end_dt", scope.types["end_dt"], "ends a version", nullable=True),
    ]
    return Spine(
        label="versions",
        query=query,
        columns=(*columns.values(), *dates),
        grain=frozenset({"acct_id", "eff_dt"}),
        keys=(frozenset({"acct_id", "eff_dt"}),),
        reads=frozenset({uid}),
    )


def by_day(scope: Scope) -> Spine:
    """Return a row for each thing and day, as PR 4 wants."""
    uid, source = base_of(scope)
    query = (
        "SELECT row_number() OVER (ORDER BY d, b.rowid) AS __pos, b.acct_id, "  # ruff: ignore[suspicious-sql-string-construction]
        f"DATE '2024-01-01' + CAST(d AS INTEGER) AS bal_dt FROM {source} AS b, range(10) AS r(d)"
    )
    return Spine(
        label="day",
        query=query,
        columns=(copied(scope)["acct_id"], SpineColumn("bal_dt", scope.types["bal_dt"], "a day")),
        grain=frozenset({"acct_id", "bal_dt"}),
        keys=(frozenset({"acct_id", "bal_dt"}),),
        reads=frozenset({uid}),
    )


def pairs(scope: Scope) -> Spine:
    """Return distinct pairs of the ids of two tables, as PR 4 wants."""
    sides = [(r, n) for n in ("cust_id", "acct_id") for r in scope.matches.namesakes(scope.ref(n))]
    owners = [ref for ref, _ in sides if ref in scope.matches.owned]
    sources = [
        f"(SELECT {ident(name)} AS v, row_number() OVER () - 1 AS k, count(*) OVER () AS n "  # ruff: ignore[suspicious-sql-string-construction]
        f"FROM raw.{uid.rpartition('.')[2]})"
        for uid, name in owners
    ]
    query = (
        "SELECT row_number() OVER (ORDER BY (b.k - a.k + b.n) % b.n, a.k) AS __pos, "  # ruff: ignore[suspicious-sql-string-construction]
        f"a.v AS cust_id, b.v AS acct_id FROM {sources[0]} AS a, {sources[1]} AS b"
    )
    return Spine(
        label="pair",
        query=query,
        columns=tuple(
            SpineColumn(n, scope.catalog.type_of(r), "one of a pair", source=r)
            for r, n in zip(owners, ("cust_id", "acct_id"), strict=True)
        ),
        grain=frozenset({"cust_id", "acct_id"}),
        keys=(frozenset({"cust_id", "acct_id"}),),
        reads=frozenset(uid for uid, _ in owners),
    )


def unlike_base(data: Data, table: str, names: str) -> float:
    """Return how many distinct rows of a table differ from all rows of the base."""
    return data.number(
        f"SELECT count(*) FROM (SELECT {names} FROM raw.{table} "  # ruff: ignore[suspicious-sql-string-construction]
        f"EXCEPT SELECT {names} FROM raw.acct)"
    )


ALL = "acct_id, sts_cd, bal_amt, open_dt, close_dt"


@pytest.mark.parametrize(("rows", "expected"), [(100, 100), (1, 1), (0, 0)])
def test_copy_of_every_row(data: Data, shapes: Shapes, rows: int, expected: int) -> None:
    """A copy equals its base, and its own columns get usual values."""
    shapes.use(TableRole.COPY, base_rows, copy_rows)
    copy = [*ACCT, column("etl_ts", "timestamp"), column("note", "varchar")]
    report = data.run({"acct_bkp": copy, "acct": ACCT}, rows=rows)
    assert report.tables == {"s.acct": rows, "s.acct_bkp": expected}
    assert unlike_base(data, "acct_bkp", ALL) == 0
    if rows > 0:
        assert data.has_unique_ids("acct_bkp", "acct_id", expected)
        assert report.generators["s.acct_bkp.acct_id"] == "copy"


def test_rows_other_than_those_of_the_base(data: Data, shapes: Shapes) -> None:
    """Fewer rows are the first ones, and more rows than the shape has drop it."""
    shapes.use(TableRole.COPY, base_rows, copy_rows)
    tables = {"acct": ACCT, "acct_bkp": ACCT}
    report = data.run(tables, counts={"acct_bkp": 30})
    assert report.tables["s.acct_bkp"] == 30
    assert unlike_base(data, "acct_bkp", ALL) == 0
    report = data.run(tables, counts={"acct_bkp": 130})
    assert report.tables["s.acct_bkp"] == 130
    lines = [str(d) for d in report.decisions if d.rejected]
    assert "s.acct_bkp: rows do not have the shape of a copy (its base has only 100 rows)" in lines


def test_base_that_loses_rows(data: Data, shapes: Shapes) -> None:
    """A copy shrinks with its base, without a warning of its own."""
    shapes.use(TableRole.COPY, base_rows, copy_rows)
    strict = [*ACCT, column("x", "integer", constraints=(check("x IS NOT NULL AND x % 50 = 7"),))]
    with pytest.warns(CheckConstraintWarning) as caught:
        report = data.run({"acct": strict, "acct_bkp": ACCT})
    assert 0 < report.tables["s.acct"] < 100
    assert report.tables["s.acct_bkp"] == report.tables["s.acct"]
    assert len([w for w in caught if "acct_bkp" in str(w.message)]) == 0


def test_versions_end_in_the_base(data: Data, shapes: Shapes) -> None:
    """The latest version of an id equals the base, and its ranges do not overlap."""
    shapes.use(TableRole.HISTORY, lambda s: 2 * base_rows(s), versions)
    hist = [*ACCT, column("eff_dt", "date"), column("end_dt", "date"), column("note", "varchar")]
    report = data.run(
        {"acct": ACCT, "acct_hist": hist},
        constraints={"acct_hist": [unique_set("acct_id", "eff_dt")]},
    )
    assert report.tables["s.acct_hist"] > 150
    latest = f"(SELECT {ALL} FROM raw.acct_hist WHERE end_dt IS NULL)"  # ruff: ignore[suspicious-sql-string-construction]
    assert data.number(f"SELECT count(*) FROM (FROM {latest} EXCEPT FROM raw.acct)") == 0  # ruff: ignore[suspicious-sql-string-construction]
    assert data.number(f"SELECT count(*) FROM (FROM raw.acct EXCEPT FROM {latest})") == 0  # ruff: ignore[suspicious-sql-string-construction]
    overlapping = (
        "SELECT count(*) FROM raw.acct_hist AS a JOIN raw.acct_hist AS b ON a.acct_id = b.acct_id "
        "AND a.eff_dt < b.eff_dt AND (a.end_dt IS NULL OR a.end_dt > b.eff_dt)"
    )
    assert data.number(overlapping) == 0


def test_thing_by_day(data: Data, shapes: Shapes) -> None:
    """Each thing has at most one row per day, and dates of the spine do not move."""
    shapes.use(TableRole.PERIODIC, lambda s: 5 * base_rows(s), by_day)
    daily = [
        column("acct_id", "bigint", tests=(relationship("acct", "acct_id"),)),
        column("bal_dt", "date"),
        column("open_dt", "date"),
        column("bal_amt", "decimal(12,2)"),
    ]
    report = data.run(
        {"acct": ACCT, "acct_bal_dly": daily},
        constraints={"acct_bal_dly": [unique_set("bal_dt", "acct_id")]},
    )
    assert report.tables["s.acct_bal_dly"] == 500
    assert data.distinct("acct_bal_dly", "bal_dt") == 5
    assert data.distinct("acct_bal_dly", "acct_id") == 100
    assert report.generators["s.acct_bal_dly.bal_dt"] == "day"


def test_unique_pairs(data: Data, shapes: Shapes) -> None:
    """A bridge holds each pair of ids once."""
    shapes.use(TableRole.BRIDGE, lambda s: s.rows, pairs)
    tables = {
        "cust_acct_xref": [column("cust_id", "integer"), column("acct_id", "integer")],
        "acct": ACCT,
        "cust": [column("cust_id", "integer"), column("cust_nm", "varchar")],
    }
    report = data.run(tables, counts={"cust": 20, "acct": 30, "cust_acct_xref": 450})
    assert report.tables["s.cust_acct_xref"] == 450
    pairs_left = "SELECT count(*) FROM (SELECT DISTINCT cust_id, acct_id FROM raw.cust_acct_xref)"
    assert data.number(pairs_left) == 450
    assert data.overlap("cust_acct_xref", "acct", "acct_id") == 1
    assert data.overlap("cust_acct_xref", "cust", "cust_id") == 1


CHANGES: list[tuple[str, Spec, str]] = [
    ("sts_cd", column("sts_cd", "varchar(2)"), "VARCHAR(4) values may not fit VARCHAR(2)"),
    ("sts_cd", column("sts_cd", "integer"), "VARCHAR(4) values may not fit INTEGER"),
    ("bal_amt", column("bal_amt", "decimal(10,2)"), "values may not fit DECIMAL(10,2)"),
    ("bal_amt", column("bal_amt", "decimal(14,1)"), "values may not fit DECIMAL(14,1)"),
    ("bal_amt", column("bal_amt", "double"), "values may not fit DOUBLE"),
    (
        "sts_cd",
        column("sts_cd", "varchar(4)", meta={"fakeit": "animal_pet_name"}),
        "its meta chooses its values",
    ),
    (
        "bal_amt",
        column("bal_amt", "decimal(12,2)", constraints=(check("bal_amt > 100"),)),
        "a check constraint limits its values",
    ),
    ("sts_cd", column("sts_cd", "varchar(4)", tests=("not_null",)), "it may not be NULL"),
    (
        "sts_cd",
        column("sts_cd", "varchar(4)", tests=(accepts("A", "B"),)),
        "the values might not be among the accepted_values",
    ),
    (
        "sts_cd",
        column("sts_cd", "varchar(4)", tests=(relationship("words", "word"),)),
        "a relationship decides its values",
    ),
    ("sts_cd", column("sts_cd", "varchar(4)", tests=("unique",)), "it must be unique"),
]


@pytest.mark.parametrize(("name", "spec", "reason"), CHANGES)
def test_dropped_column(data: Data, shapes: Shapes, name: str, spec: Spec, reason: str) -> None:
    """Metadata that the copied values might break drops that column only."""
    shapes.use(TableRole.COPY, base_rows, copy_rows)
    report = data.run(
        {
            "acct": ACCT,
            "words": [column("word", "varchar(4)", tests=("not_null", accepts("a", "b")))],
            "acct_bkp": [c if c[0]["name"] != name else spec for c in ACCT],
        }
    )
    lost = [d for d in report.decisions if f".{name}: keeps" in str(d)]
    assert any(reason in str(d) and "although the table is a copy" in str(d) for d in lost)
    rest = ", ".join(str(c["name"]) for c, _ in ACCT if c["name"] != name)
    assert unlike_base(data, "acct_bkp", rest) == 0
    assert report.generators[f"s.acct_bkp.{name}"] != "copy"


def test_types_without_a_size(data: Data, shapes: Shapes) -> None:
    """Real and double differ in more than the size, so a copy does not take the values."""
    shapes.use(TableRole.COPY, base_rows, copy_rows)
    tables = {
        "acct": [ACCT[0], column("x", "real"), column("y", "real")],
        "acct_bkp": [ACCT[0], column("x", "double"), column("y", "real")],
    }
    report = data.run(tables)
    assert report.generators["s.acct_bkp.x"] != "copy"
    assert report.generators["s.acct_bkp.y"] == "copy"


def test_column_that_children_need(data: Data, shapes: Shapes) -> None:
    """A unique child needs more values than a copied column may have."""
    shapes.use(TableRole.COPY, base_rows, copy_rows)
    pick = column("pick", "varchar", tests=("unique", relationship("acct_bkp", "word")))
    words = [*ACCT, column("word", "varchar")]
    report = data.run({"acct": words, "acct_bkp": words, "t": [pick]}, counts={"t": 20})
    assert any("another table needs its values" in str(d) for d in report.decisions)


def test_metadata_that_the_base_shares(data: Data, shapes: Shapes) -> None:
    """The same tests on the base and on the copy keep the column in the copy."""
    shapes.use(TableRole.COPY, base_rows, copy_rows)
    word = relationship("words", "word")

    def columns(*accepted: object) -> list[Spec]:
        tests: tuple[Test, ...] = ("not_null", accepts(*accepted))
        pet = {"fakeit": "animal_pet_name"}
        return [
            column("acct_id", "integer", tests=("unique", "not_null")),
            column("sts_cd", "varchar(4)", tests=tests),
            column("word", "varchar", tests=(word,)),
            column("pet", "varchar", meta=pet),
        ]

    report = data.run(
        {
            "words": [column("word", "varchar")],
            "acct": columns("A", "B"),
            "acct_bkp": columns("A", "B", "C"),
        }
    )
    assert unlike_base(data, "acct_bkp", "acct_id, sts_cd, word, pet") == 0
    assert {v for k, v in report.generators.items() if "acct_bkp" in k} == {"copy"}


@pytest.mark.parametrize(
    ("spec", "extra", "reason"),
    [
        (column("acct_id", "tinyint"), [], "acct_id: INTEGER values may not fit TINYINT"),
        (
            column("acct_id", "integer", constraints=(check("acct_id % 2 = 0"),)),
            [],
            "acct_id: a check constraint limits its values",
        ),
        (
            column("acct_id", "integer"),
            [unique_set("no", "line")],
            "a unique set has no column left to make it hold",
        ),
    ],
)
def test_dropped_shape(
    data: Data, shapes: Shapes, spec: Spec, extra: list[dict[str, object]], reason: str
) -> None:
    """Without the columns of its grain, a table gets its usual rows."""
    shapes.use(TableRole.COPY, base_rows, copy_rows)
    numbers = [column(n, "integer", tests=("not_null",)) for n in ("no", "line")]
    tables = {"acct": [*ACCT, *numbers], "acct_bkp": [spec, *numbers]}
    report = data.run(tables, constraints={"acct_bkp": [*extra]})
    line = f"s.acct_bkp: rows do not have the shape of a copy ({reason})"
    assert line in [str(d) for d in report.decisions if d.rejected]
    assert report.tables["s.acct_bkp"] == 100


def test_unique_set_with_a_free_column(data: Data, shapes: Shapes) -> None:
    """A column outside the spine makes a unique set hold."""
    shapes.use(TableRole.COPY, base_rows, copy_rows)
    report = data.run(
        {"acct": ACCT, "acct_bkp": [*ACCT, column("load_no", "integer")]},
        constraints={"acct_bkp": [unique_set("sts_cd", "load_no")]},
    )
    assert report.generators["s.acct_bkp.sts_cd"] != "copy"
    assert report.generators["s.acct_bkp.bal_amt"] == "copy"


def test_checks_that_copies_pass(data: Data, shapes: Shapes) -> None:
    """A column stays in the spine if its check cannot fail."""
    shapes.use(TableRole.COPY, base_rows, copy_rows)
    tables = {"acct": ACCT, "acct_bkp": ACCT, "x_lkp": [column("x_cd", "integer")]}
    many = {"x_lkp": 30}
    checks: dict[str, list[Mapping[str, object]]] = {
        "acct": [check("bal_amt > 500")],
        "acct_bkp": [check("acct_id IS NOT NULL"), check("BAL_AMT  > 500")],
        "x_lkp": [check("x_cd > 0")],
    }
    report = data.run(tables, counts=many, constraints=checks)
    assert report.generators["s.acct_bkp.acct_id"] == "copy"
    assert report.generators["s.acct_bkp.bal_amt"] == "copy"
    assert report.generators["s.x_lkp.x_cd"] == "lookup"
    for strict in ("sts_cd IS NOT NULL", "bal_amt > 0", "open_dt < close_dt"):
        report = data.run(tables, constraints={"acct_bkp": [check(strict)]})
        assert report.generators[f"s.acct_bkp.{strict.split()[0]}"] != "copy"
        assert report.tables["s.acct_bkp"] == 100


def test_table_that_comes_too_late(data: Data, shapes: Shapes) -> None:
    """A base that references its copy comes too late, so the copy gets usual rows."""
    shapes.use(TableRole.COPY, base_rows, copy_rows)
    base = [column("acct_id", "integer", tests=(relationship("acct_bkp", "acct_id"),)), *ACCT[1:]]
    report = data.run({"acct": base, "acct_bkp": ACCT})
    assert any("s.acct cannot be written first" in str(d) for d in report.decisions)


def test_checks_choose_between_candidates(data: Data, shapes: Shapes) -> None:
    """Retries fill each row of the spine, and rows that never pass are lost with a warning."""
    shapes.use(TableRole.COPY, base_rows, copy_rows)
    tables = {"acct": ACCT, "acct_bkp": [*ACCT, column("n", "integer")]}
    half = [check("n % 2 = 0")]
    report = data.run(tables, constraints={"acct_bkp": [*half]})
    assert report.tables["s.acct_bkp"] == 100
    assert data.has_unique_ids("acct_bkp", "acct_id", 100)
    with pytest.warns(CheckConstraintWarning, match="of 100 rows"):
        _ = data.run(tables, constraints={"acct_bkp": [check("n % 5000 = 0")]})
    assert unlike_base(data, "acct_bkp", ALL) == 0


def test_bugs_in_a_shape_are_reported(data: Data, shapes: Shapes) -> None:
    """A false key fails validation, and positions with gaps raise an error."""
    tables = {"acct": ACCT, "acct_bkp": ACCT}

    def false_key(scope: Scope) -> Spine | NoShape:
        found = copy_rows(scope)
        assert isinstance(found, Spine)
        return replace(found, keys=(frozenset({"sts_cd", "open_dt"}),))

    def gaps(scope: Scope) -> Spine | NoShape:
        found = copy_rows(scope)
        assert isinstance(found, Spine)
        return replace(found, query=f"SELECT * REPLACE (2 * __pos AS __pos) FROM ({found.query})")  # ruff: ignore[suspicious-sql-string-construction]

    shapes.use(TableRole.COPY, base_rows, false_key)
    with pytest.raises(DatasetGenError, match="per row"):
        _ = data.run(tables)
    shapes.use(TableRole.COPY, base_rows, gaps)
    with pytest.raises(DatasetGenError, match="have no order"):
        _ = data.run(tables)


def test_nothing_stays_behind(data: Data, conn: duckdb.DuckDBPyConnection) -> None:
    """The temporary tables disappear."""
    _ = data.run({"x_lkp": [column("x_cd", "varchar")]})
    left = conn.execute("SELECT table_name FROM duckdb_tables() WHERE temporary").fetchall()
    assert left == []


def test_explicit_role_without_a_lookup_column(data: Data) -> None:
    """Meta can make any table a lookup, also one with a role from its name."""
    columns = [column("code", "varchar"), column("descr", "varchar")]
    report = data.run({"things_hist": Table(columns, {"role": "lookup"})})
    assert report.tables == {"s.things_hist": 8}
