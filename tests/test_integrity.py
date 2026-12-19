import itertools
import tempfile
import warnings
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

import duckdb
import pytest
from hypothesis import given
from hypothesis import strategies as st

from dbt_dataset_gen import GenerationReport, RepeatingIdWarning, generate
from tests.helpers import Spec, Test, column, write_manifest


def relationship(table: str, field: str) -> Test:
    """Return a relationships test to a table of the source `s`."""
    return ("relationships", {"to": f"source('s', '{table}')", "field": field})


def unique_set(*names: str) -> Mapping[str, object]:
    """Return a table-level unique constraint over several columns."""
    return {"type": "unique", "columns": list(names)}


def check(expression: str) -> Mapping[str, object]:
    """Return a check constraint."""
    return {"type": "check", "expression": expression}


@dataclass(frozen=True)
class Data:
    """Generated tables in the schema `raw`."""

    conn: duckdb.DuckDBPyConnection
    path: Path

    def run(
        self,
        tables: dict[str, list[Spec]],
        rows: int = 100,
        counts: Mapping[str, int] | None = None,
        null_rate: float = 0.1,
        constraints: Mapping[str, list[Mapping[str, object]]] | None = None,
    ) -> GenerationReport:
        """Return the report for the generated tables, with the row `counts` by table name."""
        overrides = dict[str, int]() if counts is None else counts
        manifest = write_manifest(self.path, tables, constraints)
        return generate(
            target=self.conn,
            manifest_path=manifest,
            rows=rows,
            rows_per_table={f"s.{k}": v for k, v in overrides.items()},
            null_rate=null_rate,
        )

    def number(self, sql: str) -> float:
        """Return the single number that `sql` selects."""
        value: object = self.conn.execute(sql).fetchall()[0][0]
        return float(str(value))

    def distinct(self, table: str, name: str) -> int:
        """Return the number of distinct values in a column."""
        return int(self.number(f"SELECT count(DISTINCT {name}) FROM raw.{table}"))  # ruff: ignore[suspicious-sql-string-construction]

    def overlap(self, child: str, home: str, name: str, via: str = "VARCHAR") -> float:
        """Return the share of non-null child rows whose value exists in the home column."""
        return self.number(
            f"SELECT avg(CAST(CAST({name} AS {via}) IN "  # ruff: ignore[suspicious-sql-string-construction]
            f"(SELECT CAST({name} AS {via}) FROM raw.{home} WHERE {name} IS NOT NULL) AS INTEGER)) "
            f"FROM raw.{child} WHERE {name} IS NOT NULL"
        )

    def assert_unique_ids(self, table: str, name: str, rows: int) -> None:
        """Assert that a column holds one distinct value per row."""
        assert self.number(f"SELECT count(*) FROM raw.{table}") == rows  # ruff: ignore[suspicious-sql-string-construction]
        assert self.distinct(table, name) == rows


@pytest.fixture
def data(tmp_path: Path, conn: duckdb.DuckDBPyConnection) -> Data:
    """Return a helper that generates into memory."""
    return Data(conn, tmp_path)


ID_TYPES = ["integer", "decimal(12,0)", "varchar", "varchar(6)", "char(10)", "varchar(36)", "uuid"]


@pytest.mark.parametrize("data_type", ID_TYPES)
@pytest.mark.parametrize(("home_rows", "child_rows"), [(100, 100), (300, 60), (60, 300)])
def test_same_name_ids_overlap(data: Data, data_type: str, home_rows: int, child_rows: int) -> None:
    """Undeclared ids are never null, unique in their own table and repeated in the others."""
    report = data.run(
        {
            "orders": [column("account_id", data_type), column("order_id", data_type)],
            "accounts": [column("account_id", data_type, meta={"null_rate": 1.0})],
        },
        counts={"orders": child_rows, "accounts": home_rows},
        null_rate=0.5,
    )
    data.assert_unique_ids("accounts", "account_id", home_rows)
    data.assert_unique_ids("orders", "order_id", child_rows)
    assert data.number("SELECT count(account_id) FROM raw.orders") == child_rows
    assert data.distinct("orders", "account_id") < child_rows
    assert data.distinct("orders", "account_id") > min(home_rows, child_rows) / 2
    assert data.overlap("orders", "accounts", "account_id") == 1
    assert report.generators["s.accounts.account_id"] == "sequence"
    assert report.generators["s.orders.account_id"] == "shared(s.accounts.account_id)"


@pytest.mark.parametrize(
    ("home", "child"),
    [
        ("integer", "varchar"),
        ("varchar", "integer"),
        ("varchar(20)", "varchar(4)"),
        ("bigint", "varchar(3)"),
        ("char(5)", "bigint"),
        ("uuid", "varchar"),
    ],
)
def test_ids_of_different_types_overlap(data: Data, home: str, child: str) -> None:
    """Ids still join after a cast."""
    _ = data.run(
        {"orders": [column("accountId", child)], "accounts": [column("accountId", home)]}, rows=90
    )
    assert data.distinct("orders", "accountId") > 40
    assert data.overlap("orders", "accounts", "accountId") == 1


def test_foreign_ids_without_an_owner_repeat(data: Data) -> None:
    """An id repeats in a table with another key, even if no table has its name."""
    _ = data.run(
        {
            "orders": [column("order_id", "integer"), column("account_id", "integer")],
            "payments": [column("id", "integer"), column("account_id", "integer")],
            "people": [
                column("person_id", "integer"),
                column("email", "varchar", tests=("unique", "not_null")),
            ],
        }
    )
    for table, name in (("orders", "order_id"), ("payments", "id"), ("people", "person_id")):
        data.assert_unique_ids(table, name, 100)
    assert data.distinct("orders", "account_id") <= 33
    assert data.overlap("payments", "orders", "account_id") == 1


def test_ids_that_cannot_cast_stay_unique(data: Data) -> None:
    """An id without usable shared values falls back to its own sequence."""
    _ = data.run({"accounts": [column("id", "uuid")], "orders": [column("id", "integer")]})
    data.assert_unique_ids("orders", "id", 100)


def test_text_ids_look_like_ids(data: Data) -> None:
    """Text ids have a fixed width, unless a rule or the meta knows that kind of id."""
    report = data.run(
        {
            "t": [
                column("company_id", "varchar"),
                column("tax_id", "varchar"),
                column("pet_id", "varchar", meta={"fakeit": "animal_pet_name"}),
                column("tiny_id", "varchar(2)"),
                column("short_id", "varchar(3)"),
                column("external_uuid", "varchar"),
            ]
        },
        rows=500,
    )
    matched = "SELECT count(*) FROM raw.t WHERE regexp_full_match(company_id, '1[0-9]{7}')"
    assert data.number(matched) == 500
    for name in ("company_id", "tax_id", "pet_id", "tiny_id", "short_id"):
        data.assert_unique_ids("t", name, 500)
    assert report.generators["s.t.tax_id"] == "fakeit_person_ssn"
    assert report.generators["s.t.pet_id"] == "fakeit_animal_pet_name"
    assert report.generators["s.t.external_uuid"] == "fakeit_uuid_v4"


def test_names_that_only_end_in_the_letters_id(data: Data) -> None:
    """`paid` and `valid` are not ids."""
    _ = data.run({"t": [column("paid", "integer"), column("valid", "varchar")]}, null_rate=1.0)
    assert data.distinct("t", "paid") == data.distinct("t", "valid") == 0


def test_declared_relationship_repeats_but_is_not_null(data: Data) -> None:
    """A foreign key id repeats its parents, even with a null rate."""
    _ = data.run(
        {
            "accounts": [column("account_id", "integer")],
            "orders": [
                column(
                    "account_id",
                    "integer",
                    tests=(relationship("accounts", "account_id"),),
                    meta={"null_rate": 0.9},
                )
            ],
        },
        counts={"accounts": 10},
    )
    assert data.number("SELECT count(account_id) FROM raw.orders") == 100
    assert data.distinct("orders", "account_id") <= 10
    assert data.overlap("orders", "accounts", "account_id") == 1


def test_explicit_metadata_beats_the_name_rules(data: Data) -> None:
    """Accepted values, numeric bounds and checks decide the values of an id or a code."""
    with pytest.warns(RepeatingIdWarning, match="a check constraint limits it"):
        report = data.run(
            {
                "t": [
                    column("kind_id", "integer", tests=(("accepted_values", {"values": [7, 8]}),)),
                    column("shard_id", "integer", meta={"min": 50, "max": 59}),
                    column("big_id", "integer", constraints=(check("big_id > 5000"),)),
                    column("row_id", "integer", constraints=(check("row_id >= 1"),)),
                    column("type_cd", "varchar", tests=("unique", "not_null")),
                    column("pet_cd", "varchar", meta={"fakeit": "animal_pet_name"}),
                    column("high_cd", "integer", constraints=(check("high_cd > 100"),)),
                ]
            }
        )
    assert data.distinct("t", "kind_id") == 2
    assert data.number("SELECT count(*) FROM raw.t WHERE shard_id BETWEEN 50 AND 59") == 100
    assert data.number("SELECT count(*) FROM raw.t WHERE big_id > 5000") == 100
    data.assert_unique_ids("t", "row_id", 100)
    data.assert_unique_ids("t", "type_cd", 100)
    assert data.distinct("t", "pet_cd") > 8
    assert data.distinct("t", "high_cd") > 8
    assert len(report.warnings) == 1


def test_small_types_warn_instead_of_failing(data: Data) -> None:
    """An id whose type holds too few values repeats, with a warning."""
    with pytest.warns(RepeatingIdWarning, match="TINYINT holds only 256 distinct values"):
        _ = data.run({"t": [column("id", "tinyint"), column("flag_id", "boolean")]}, rows=1000)
    assert 100 < data.distinct("t", "id") <= 256
    assert data.number("SELECT count(*) - count(id) FROM raw.t") == 0


def test_composite_key_repeats_its_id(data: Data) -> None:
    """The other column of a composite key counts up within each id."""
    report = data.run(
        {
            "orders": [column("order_id", "varchar(20)")],
            "lines": [
                column("order_id", "varchar(20)"),
                column("status_cd", "varchar(4)"),
                column("line", "smallint"),
            ],
        },
        constraints={"lines": [unique_set("order_id", "status_cd", "line")]},
    )
    assert report.generators["s.lines.line"] == "sequence per (order_id, status_cd)"
    assert data.distinct("lines", "order_id") <= 33
    assert data.overlap("lines", "orders", "order_id") == 1


def test_composite_key_of_codes_and_ids(data: Data) -> None:
    """An id keys a set before text or codes do, except in a dimension that repeats it."""
    tables = {
        "plain": [
            column("region_cd", "varchar(4)"),
            column("label", "varchar(20)"),
            column("store_id", "integer"),
        ],
        "scd": [
            column("shop_id", "integer"),
            column("label", "varchar(20)"),
            column(
                "effective_dt", "date", tests=(("accepted_values", {"values": ["2024-01-01"]}),)
            ),
            column("is_current", "boolean"),
        ],
    }
    report = data.run(
        tables,
        constraints={
            "plain": [unique_set("region_cd", "label", "store_id")],
            "scd": [unique_set("shop_id", "label", "effective_dt")],
        },
    )
    assert report.generators["s.plain.store_id"] == "sequence per (region_cd, label)"
    assert data.distinct("plain", "region_cd") <= 8
    data.assert_unique_ids("scd", "label", 100)
    assert data.distinct("scd", "shop_id") <= 33


def test_composite_key_of_foreign_keys_and_accepted_values(data: Data) -> None:
    """Numbering never replaces values that a relationship or an accepted list decides."""
    _ = data.run(
        {
            "orders": [column("order_id", "integer", meta={"null_rate": 0.0})],
            "products": [column("sku", "integer", tests=("unique", "not_null"))],
            "bridge": [
                column("order_id", "integer", tests=(relationship("orders", "order_id"),)),
                column("sku", "integer", tests=(relationship("products", "sku"),)),
            ],
            "grades": [
                column("grade", "integer", tests=(("accepted_values", {"values": [7, 8, 9]}),)),
                column("flag", "boolean"),
            ],
        },
        counts={"products": 500, "grades": 3},
        constraints={
            "bridge": [unique_set("order_id", "sku")],
            "grades": [unique_set("grade", "flag")],
        },
    )
    assert data.overlap("bridge", "orders", "order_id") == 1
    assert data.overlap("bridge", "products", "sku") == 1
    data.assert_unique_ids("grades", "grade", 3)


SCD_COLUMNS = [
    [("effective_date", "date"), ("created_at", "timestamp")],
    [("eff_dt", "date"), ("load_dt", "date")],
    [("effective_from_dt", "date"), ("effective_to_dt", "date")],
    [("valid_from", "timestamp"), ("valid_to", "timestamp")],
    [("dbt_valid_from", "timestamp"), ("dbt_updated_at", "timestamp")],
    [("row_start_ts", "timestamp"), ("is_current", "boolean")],
    [("effective_date", "date"), ("current_flag", "char(1)")],
    [("effective_date", "date"), ("current", "boolean")],
    [("effective_date", None), ("created_at", None)],
]


@pytest.mark.parametrize("dates", SCD_COLUMNS)
@pytest.mark.parametrize("data_type", ["integer", "varchar", "uuid"])
def test_scd_repeats_ids_of_the_dimension(
    data: Data, dates: list[tuple[str, str | None]], data_type: str
) -> None:
    """Each id of a slowly changing dimension recurs, and exists in the main table."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _ = data.run(
            {
                "account_history": [
                    column("account_id", data_type),
                    *itertools.starmap(column, dates),
                ],
                "accounts": [column("account_id", data_type)],
            },
            counts={"account_history": 300, "accounts": 50},
        )
    assert data.number("SELECT count(account_id) FROM raw.account_history") == 300
    assert 20 < data.distinct("account_history", "account_id") <= 50
    assert data.overlap("account_history", "accounts", "account_id") == 1


def test_scd_alone_repeats_its_ids(data: Data) -> None:
    """Without another table, a third as many ids cover the rows."""
    dates = [column("effective_date", "date"), column("end_date", "date")]
    report = data.run(
        {"history": [column("account_id", "integer"), column("tax_id", "varchar"), *dates]}, 300
    )
    assert 70 < data.distinct("history", "account_id") <= 100
    assert 70 < data.distinct("history", "tax_id") <= 100
    assert report.generators["s.history.account_id"] == "repeating sequence"
    assert report.generators["s.history.tax_id"] == "repeating fakeit_person_ssn"


@pytest.mark.parametrize(
    "dates",
    [
        [("start_date", "date"), ("end_date", "date")],
        [("created_at", "timestamp"), ("updated_at", "timestamp")],
        [("effective_date", "date")],
        [("effective_date", "date"), ("order_date", "date"), ("current_balance", "integer")],
        [("effective_end_date", "date"), ("created_at", "timestamp")],
        [("valid_from", "varchar"), ("valid_to", "varchar")],
    ],
)
def test_tables_that_are_not_scds(data: Data, dates: list[tuple[str, str]]) -> None:
    """One lifecycle signal is not enough to repeat ids."""
    _ = data.run({"t": [column("account_id", "integer"), *itertools.starmap(column, dates)]})
    data.assert_unique_ids("t", "account_id", 100)


def test_scd_with_explicit_key(data: Data) -> None:
    """A unique test beats the detection, and the composite key numbers the dates."""
    dates = [
        column("start_date", "date"),
        column("effective_date", "date"),
        column("end_date", "date"),
    ]
    report = data.run(
        {
            "a_history": [column("version_id", "integer", tests=("unique",)), *dates],
            "b_history": [column("account_id", "integer"), *dates],
        },
        300,
        constraints={"b_history": [unique_set("account_id", "effective_date")]},
    )
    data.assert_unique_ids("a_history", "version_id", 300)
    assert report.generators["s.b_history.effective_date"] == "sequence per (account_id)"
    assert data.distinct("b_history", "account_id") <= 100
    ordered = "SELECT count(*) FROM raw.b_history WHERE end_date < effective_date"
    assert data.number(ordered) == 0
    assert data.number("SELECT count(end_date) FROM raw.b_history") > 200


def test_numbered_date_leaves_the_columns_it_counts_within(data: Data) -> None:
    """An end date stays put when the effective date restarts for it."""
    report = data.run(
        {"t": [column("effective_dt", "date"), column("end_dt", "date")]},
        constraints={"t": [unique_set("effective_dt", "end_dt")]},
    )
    assert report.generators["s.t.effective_dt"] == "sequence per (end_dt)"
    assert report.generators["s.t.end_dt"] == "fakeit_datetime_date"


@pytest.mark.parametrize(
    ("name", "data_type", "pattern"),
    [
        ("product_cd", "varchar", "PRO[1-8]"),
        ("productCd", "varchar(3)", "PR[1-8]"),
        ("product_cd", "char(6)", "PRO[1-8]  "),
        ("product_cd", "varchar(1)", "[A-H]"),
        ("country_cd", "varchar(2)", "[A-Z]{2}"),
        ("ship_state_cd", "char(2)", "[A-Z]{2}"),
        ("currency_cd", "varchar(10)", "[A-Z]{3}"),
        ("currency_cd", "varchar(2)", "C[1-8]"),
        ("cd", "varchar", "CD[1-8]"),
        ("product_cd", None, "PRO[1-8]"),
        ("product_cd", "integer", "[1-8]"),
        ("product_cd", "tinyint", "[1-8]"),
        ("product_cd", "decimal(2,0)", "[1-8]"),
    ],
)
def test_codes_are_enumerations(data: Data, name: str, data_type: str | None, pattern: str) -> None:
    """A `_cd` column has about eight codes that fit its type, also after check retries."""
    amount = column("amount", "integer", constraints=(check("amount < 2000"),))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        _ = data.run({"t": [column(name, data_type), amount]}, rows=500)
    assert 2 <= data.distinct("t", name) <= 8
    wrong = f"SELECT count(*) FROM raw.t WHERE NOT regexp_full_match({name}::VARCHAR, '{pattern}')"  # ruff: ignore[suspicious-sql-string-construction]
    assert data.number(wrong) == 0


def test_codes_without_a_numeric_or_text_type(data: Data) -> None:
    """Other types keep their usual generator, and so do `_code` columns."""
    report = data.run({"t": [column("opened_cd", "date"), column("product_code", "varchar")]})
    assert report.generators["s.t.opened_cd"] == "random_date"
    assert report.generators["s.t.product_code"] == "fakeit_words_word"


def test_shared_codes_come_from_the_home_table(data: Data) -> None:
    """Every code of the fact table exists in the dimension."""
    _ = data.run(
        {
            "sales": [column("product_cd", "varchar(8)"), column("status_cd", "char(2)")],
            "products": [column("product_cd", "varchar", tests=("unique", "not_null"))],
            "statuses": [
                column("status_cd", "varchar", tests=(("accepted_values", {"values": ["A", "I"]}),))
            ],
        },
        counts={"products": 30, "sales": 400},
    )
    assert data.overlap("sales", "products", "product_cd") == 1
    assert data.overlap("sales", "statuses", "status_cd") == 1


@pytest.mark.parametrize(
    ("name", "data_type"),
    [
        ("email", "varchar"),
        ("amount", "decimal(10,2)"),
        ("order_date", "date"),
        ("note", "varchar"),
    ],
)
def test_plain_columns_overlap(data: Data, name: str, data_type: str) -> None:
    """About 80% of the values of a plain column come from its home table."""
    tables = {"a": [column(name, data_type)], "b": [column(name, data_type)]}
    report = data.run(tables, rows=500, null_rate=0.2)
    assert data.overlap("b", "a", name) > 0.7
    assert 0 < data.number(f"SELECT count(*) - count({name}) FROM raw.b") < 200  # ruff: ignore[suspicious-sql-string-construction]
    assert report.generators[f"s.b.{name}"].startswith(f"shared(s.a.{name}) or ")


@pytest.mark.parametrize("data_type", ["varchar", "varchar(60)", "varchar(30)", "uuid"])
def test_unique_text_shares_then_generates(data: Data, data_type: str) -> None:
    """Unique text repeats the home values, stays distinct and keeps its NULLs."""
    tables = {
        "a": [column("email", data_type, tests=("unique", "not_null"))],
        "b": [column("email", data_type, tests=("unique",))],
    }
    _ = data.run(tables, counts={"a": 200, "b": 400}, null_rate=0.2)
    assert data.number("SELECT count(email) - count(DISTINCT email) FROM raw.b") == 0
    assert data.number("SELECT count(*) - count(email) FROM raw.b") > 0
    assert data.overlap("b", "a", "email") > 0.45


def test_unique_emails_still_look_like_emails(data: Data) -> None:
    """Duplicates differ before the @, whatever made them distinct."""
    email = column("email", "varchar", tests=("unique", "not_null"))
    _ = data.run({"a": [email], "b": [email]}, rows=40_000, counts={"a": 20_000})
    pattern = r"[^@ ]+@[^@ ]+\.[a-z]+"
    wrong = f"SELECT count(*) FROM raw.b WHERE NOT regexp_full_match(email, '{pattern}')"  # ruff: ignore[suspicious-sql-string-construction]
    assert data.number(wrong) == 0
    assert data.overlap("b", "a", "email") >= 0.5


def test_short_unique_text_fills_its_type(data: Data) -> None:
    """Shared short codes fall back to a sequence when suffixes collide."""
    tables = {t: [column("slot", "varchar(2)", tests=("unique", "not_null"))] for t in "ab"}
    _ = data.run(tables, counts={"a": 600, "b": 1296})
    data.assert_unique_ids("b", "slot", 1296)


def test_checks_survive_sharing(data: Data) -> None:
    """Retries draw fresh values when every shared one fails the check."""
    _ = data.run(
        {
            "a": [column("score", "integer", meta={"min": 1, "max": 9})],
            "b": [column("score", "integer", constraints=(check("score > 7500"),))],
        },
        rows=200,
        null_rate=0.0,
    )
    assert data.number("SELECT count(*) FROM raw.b WHERE score > 7500") == 200


def test_checks_keep_the_overlap(data: Data) -> None:
    """Rows from retries share values too."""
    amount = column("amount", "decimal(10,2)", constraints=(check("amount < 700"),))
    flag = column("flag", "integer", constraints=(check("flag < 2000"),))
    _ = data.run({"a": [amount], "b": [amount, flag]}, rows=300, null_rate=0.0)
    assert data.overlap("b", "a", "amount") > 0.4


def test_own_generator_meta_stops_sharing(data: Data) -> None:
    """A column with its own options only shares with a column that has the same ones."""
    low, high = {"min": 1, "max": 9}, {"min": 100, "max": 109}
    report = data.run(
        {
            "a": [column("score", "integer", meta=low)],
            "b": [column("score", "integer", meta=high)],
            "c": [column("score", "integer", meta=low)],
        }
    )
    assert report.generators["s.b.score"] == "random_number(100..109)"
    assert report.generators["s.c.score"].startswith("shared(s.a.score)")


def test_booleans_do_not_share(data: Data) -> None:
    """Two values overlap anyway."""
    report = data.run({t: [column("is_open", "boolean")] for t in "ab"})
    assert report.generators["s.b.is_open"] == "random_bool"


def test_tables_can_be_home_to_each_other(data: Data) -> None:
    """Two tables that each own an id go in one order, and the second one shares."""
    report = data.run(
        {
            "a": [
                column("a_id", "integer", tests=("unique",)),
                column("b_id", "varchar"),
                column("created_at", "timestamp"),
            ],
            "b": [
                column("b_id", "varchar", tests=("unique",)),
                column("a_id", "integer"),
                column("created_at", "timestamp"),
            ],
        }
    )
    assert data.overlap("a", "b", "b_id") == data.overlap("b", "a", "a_id") == 1
    assert report.generators["s.a.b_id"] == "repeating sequence"
    assert report.generators["s.b.b_id"] == "shared(s.a.b_id)"


def test_soft_order_yields_to_relationships(data: Data) -> None:
    """A declared relationship decides the order, even against the home of a name."""
    _ = data.run(
        {
            "accounts": [
                column("account_id", "integer", tests=("unique",)),
                column("batch", "integer", tests=(relationship("loads", "batch"),)),
            ],
            "loads": [column("batch", "integer"), column("account_id", "integer")],
            "audits": [column("account_id", "integer"), column("batch", "integer")],
        }
    )
    assert data.overlap("accounts", "loads", "batch") == 1
    assert data.overlap("loads", "accounts", "account_id") == 1
    assert data.overlap("audits", "accounts", "account_id") == 1


def test_home_prefers_the_main_table(data: Data) -> None:
    """Declared keys come first, then the table named after the id, then the larger one."""
    report = data.run(
        {
            "empty": [column("category_id", "integer"), column("color", "varchar")],
            "events": [column("category_id", "integer"), column("color", "varchar")],
            "dim_categories": [column("category_id", "integer"), column("color", "varchar")],
            "keys": [column("color", "varchar", tests=("unique",))],
            "big": [column("sku", "varchar")],
            "bigger": [column("sku", "varchar")],
        },
        rows=20,
        counts={"events": 50, "bigger": 60, "empty": 0},
    )
    assert report.generators["s.events.category_id"] == "shared(s.dim_categories.category_id)"
    assert report.generators["s.dim_categories.color"].startswith("shared(s.keys.color)")
    assert report.generators["s.big.sku"].startswith("shared(s.bigger.sku)")


@pytest.mark.parametrize("rows", [0, 1, 2])
def test_tiny_tables(data: Data, rows: int) -> None:
    """Every rule works with few rows or none."""
    columns = [
        column("account_id", "varchar"),
        column("region_cd", "varchar(1)"),
        column("email", "varchar", tests=("unique",)),
        column("amount", "decimal(10,2)"),
    ]
    dates = [column("effective_dt", "date"), column("created_at", "timestamp")]
    _ = data.run({"a": columns, "b": columns, "h": [*columns, *dates]}, rows=rows)
    for table in "abh":
        assert data.number(f"SELECT count(*) FROM raw.{table}") == rows  # ruff: ignore[suspicious-sql-string-construction]


def test_children_keep_enough_parent_values(data: Data) -> None:
    """The name rules do not shrink a parent column that a child needs in full."""
    _ = data.run(
        {
            "other": [column("type_cd", "integer"), column("rank", "integer")],
            "parent": [column("type_cd", "integer"), column("rank", "integer")],
            "middle": [
                column("kind", "integer", tests=(relationship("parent", "type_cd"), "not_null"))
            ],
            "child": [column("kind", "integer", tests=("unique", relationship("middle", "kind")))],
            "ranks": [column("rank", "integer", tests=("unique", relationship("parent", "rank")))],
        },
        rows=100,
        counts={"other": 3000, "parent": 2000, "middle": 500, "child": 40, "ranks": 70},
        null_rate=0.0,
    )
    assert data.distinct("child", "kind") == 40
    assert data.distinct("parent", "type_cd") > 1000


def test_demanded_scd_ids_keep_their_generator(data: Data) -> None:
    """A unique child of a slowly changing dimension still finds enough ids."""
    _ = data.run(
        {
            "history": [
                column("account_id", "integer"),
                column("valid_from", "date"),
                column("valid_to", "date"),
            ],
            "child": [
                column("owner", "integer", tests=("unique", relationship("history", "account_id")))
            ],
            "notes": [
                column("account_id", "integer", tests=(relationship("history", "account_id"),)),
                column("seq", "integer"),
            ],
        },
        counts={"child": 80},
        null_rate=0.0,
        constraints={"history": [unique_set("account_id", "valid_from")]},
    )
    data.assert_unique_ids("child", "owner", 80)


def test_short_children_fit_parent_ids(data: Data) -> None:
    """Text ids and codes are as short as the columns that reference them."""
    _ = data.run(
        {
            "accounts": [column("account_id", "varchar(20)"), column("type_cd", "varchar(9)")],
            "customers": [column("account_id", "varchar(20)", tests=("unique",))],
            "orders": [
                column("acct", "varchar(4)", tests=(relationship("accounts", "account_id"),)),
                column("kind", "varchar(2)", tests=(relationship("accounts", "type_cd"),)),
            ],
            "audits": [column("acct_ref", "varchar(3)", tests=(relationship("orders", "acct"),))],
        }
    )
    assert data.overlap("accounts", "customers", "account_id") == 1
    assert data.distinct("audits", "acct_ref") > 10


NAMES = ["account_id", "id", "status_cd", "country_cd", "email", "amount", "valid", "effective_dt"]
COLUMN_TYPES = [
    "integer",
    "tinyint",
    "bigint",
    "decimal(3,1)",
    "double",
    "date",
    "timestamp",
    "time",
    "uuid",
    "boolean",
    "json",
    "blob",
    "interval",
    "varchar",
    "varchar(1)",
    "varchar(3)",
    "char(2)",
]


@st.composite
def same_name_tables(draw: st.DrawFn) -> tuple[dict[str, list[Spec]], dict[str, int]]:
    """Return two tables with the same column names, no explicit uniqueness, and row counts."""
    names = draw(st.lists(st.sampled_from(NAMES), min_size=1, max_size=5, unique=True))
    tables = {
        table: [column(n, draw(st.sampled_from(COLUMN_TYPES))) for n in names] for table in "ab"
    }
    dates = [column("valid_from", "date"), column("valid_to", "date")]
    if draw(st.booleans()):
        tables["b"] += dates
    return tables, {table: draw(st.integers(0, 80)) for table in "ab"}


@given(same_name_tables())
def test_name_rules_never_fail(
    fakeit_installed: None, case: tuple[dict[str, list[Spec]], dict[str, int]]
) -> None:
    """Names alone never make a project infeasible, ids are never null and codes are few."""
    del fakeit_installed
    tables, counts = case
    with (
        duckdb.connect() as conn,
        tempfile.TemporaryDirectory() as tmp,
        warnings.catch_warnings(),
    ):
        warnings.simplefilter("ignore")
        data = Data(conn, Path(tmp))
        report = data.run(tables, counts=counts, null_rate=0.3)
        for (table, columns), (spec, _) in itertools.chain.from_iterable(
            (((t, cs), c) for c in cs) for t, cs in tables.items()
        ):
            name, data_type = str(spec["name"]), str(spec["data_type"])
            rows = counts[table]
            assert data.number(f"SELECT count(*) FROM raw.{table}") == rows  # ruff: ignore[suspicious-sql-string-construction]
            if name in {"id", "account_id"}:
                assert data.number(f"SELECT count({name}) FROM raw.{table}") == rows  # ruff: ignore[suspicious-sql-string-construction]
                owned = name == "id" or "id" not in {str(c["name"]) for c, _ in columns}
                is_home = name == "id" or (counts["a"] >= counts["b"]) == (table == "a")
                versioned = len(columns) != len(tables["a"])
                if (
                    owned
                    and is_home
                    and not versioned
                    and data_type not in {"boolean", "varchar(1)"}
                ):
                    data.assert_unique_ids(table, name, rows)
            label = report.generators[f"s.{table}.{name}"]
            if name.endswith("_cd") and label.startswith("codes"):
                assert data.distinct(table, name) <= 8
