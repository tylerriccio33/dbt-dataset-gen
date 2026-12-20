import duckdb
import pytest

from dbt_dataset_gen.errors import DatasetGenError, ImpossibleConstraintError
from dbt_dataset_gen.generators import Generator
from dbt_dataset_gen.inference.words import normalize
from dbt_dataset_gen.manifest import ColumnMeta
from dbt_dataset_gen.semantics import choose, fallback, infer_type
from dbt_dataset_gen.types import VARCHAR, Family, SqlType, parse_type


def _type(raw: str) -> SqlType:
    parsed = parse_type(raw)
    assert parsed is not None
    return parsed


@pytest.mark.parametrize(
    ("name", "data_type", "generator"),
    [
        ("phone_number", "varchar", "fakeit_contact_phone_formatted"),
        ("phone_number", "varchar(10)", "fakeit_contact_phone"),
        ("card_number", "varchar", "fakeit_payment_credit_card_luhn_number"),
        ("card_number", "varchar(16)", "fakeit_payment_credit_card_number"),
        ("customerEmail", "varchar", "fakeit_contact_email"),
        ("email_address", "varchar", "fakeit_contact_email"),
        ("ip_address", "varchar", "fakeit_internet_ipv4_address"),
        ("state", "char(2)", "fakeit_address_state_abr"),
        ("state", "varchar(50)", "fakeit_address_state"),
        ("country", "varchar(3)", "fakeit_address_country_abr"),
        ("currency", "char(3)", "fakeit_currency_short"),
        ("first_name", "text", "fakeit_name_first"),
        ("name_suffix", "text", "fakeit_name_suffix"),
        ("customer_name", "text", "fakeit_name_full"),
        ("street_address", "text", "fakeit_address_street"),
        ("website", "text", "url(fakeit_internet_domain_name)"),
        ("order_uuid", "uuid", "fakeit_uuid_v4"),
        ("amount", "decimal(10,2)", "fakeit_currency_price"),
        ("amount", "decimal(4,2)", "random_number(0..9999)"),
        ("birth_year", "smallint", "fakeit_datetime_year"),
        ("birth_year", "tinyint", "random_number(1..127)"),
        ("latitude", "double", "fakeit_address_latitude"),
        ("order_date", "date", "fakeit_datetime_date"),
        ("created_at", "varchar", "random_timestamp"),
        ("description", "varchar(255)", "fakeit_words_sentence"),
        ("description", "varchar(20)", "fakeit_words_word"),
        ("bio", "varchar(5)", "fakeit_words_word"),
        (
            "user_agent",
            "text",
            (
                "pick(fakeit_user_agent_chrome, fakeit_user_agent_firefox, "
                "fakeit_user_agent_safari, fakeit_user_agent_opera)"
            ),
        ),
        ("status_code", "integer", "fakeit_status_code_general"),
        ("quantity", "integer", "random_count"),
        ("mystery", "varchar", "fakeit_words_word"),
        ("login_cnt", "integer", "random_count"),
        ("day_cnt", "integer", "random_count"),
        ("n_orders", "bigint", "random_count"),
        ("num_items", "integer", "random_count"),
        ("product_cat", "varchar", "fakeit_words_word"),
        ("cat", "varchar", "fakeit_words_word"),
        ("cat_breed", "varchar", "fakeit_animal_cat"),
        ("last_updated_by", "varchar", "fakeit_name_full"),
        ("last_updated_by_nm", "varchar", "fakeit_name_full"),
        ("approved_by", "varchar", "fakeit_name_full"),
        ("sort_by", "varchar", "fakeit_words_word"),
        ("first_nm", "varchar", "fakeit_name_first"),
        ("customer_nm", "varchar(80)", "fakeit_name_full"),
        ("comment_txt", "varchar", "fakeit_words_paragraph"),
        ("effective_dt", "date", "fakeit_datetime_date"),
    ],
)
def test_name_to_generator(name: str, data_type: str, generator: str) -> None:
    """Column names pick the expected generator for their type."""
    assert choose(name, _type(data_type), ColumnMeta()).name == generator


def test_ranged_and_override() -> None:
    """Meta options set the range or the function."""
    lat = choose("lat", _type("double"), ColumnMeta(min=10.0, max=20.0))
    assert lat.sql == "fakeit_address_latitude_in_range(10.0, 20.0)"
    pet = choose("anything", VARCHAR, ColumnMeta(fakeit="animal_pet_name"))
    assert pet.name == "fakeit_animal_pet_name"
    ranged = choose("x", VARCHAR, ColumnMeta(fakeit="fakeit_address_longitude_in_range"))
    assert ranged.sql == "fakeit_address_longitude_in_range(-90.0, 90.0)"
    with pytest.raises(ImpossibleConstraintError, match="min < max"):
        _ = choose("lat", _type("double"), ColumnMeta(min=2.0, max=2.0))
    with pytest.raises(DatasetGenError, match="unknown fakeit"):
        _ = choose("x", VARCHAR, ColumnMeta(fakeit="nope"))


def test_normalize() -> None:
    """Names become snake case with abbreviations expanded."""
    assert normalize("CustomerID") == "customer_id"
    assert normalize("  billing--Address__line1 ") == "billing_address_line1"
    assert normalize("LAST_UPDATED_BY_NM") == "last_updated_by_name"
    assert normalize("cat_breed") == "cat_breed"


@pytest.mark.parametrize(
    ("name", "sql"),
    [
        ("id", "BIGINT"),
        ("customer_id", "BIGINT"),
        ("updated_at", "TIMESTAMP"),
        ("order_date", "DATE"),
        ("is_active", "BOOLEAN"),
        ("lng", "DOUBLE"),
        ("total_amount", "DECIMAL(18,2)"),
        ("notes", "VARCHAR"),
        ("login_cnt", "INTEGER"),
        ("n_orders", "INTEGER"),
        ("num_items", "INTEGER"),
        ("last_updated_by", "VARCHAR"),
        ("last_updated_by_nm", "VARCHAR"),
        ("updated_by_id", "BIGINT"),
        ("product_nm", "VARCHAR"),
        ("comment_txt", "VARCHAR"),
        ("product_cat", "VARCHAR"),
        ("effective_dt", "DATE"),
    ],
)
def test_infer_type(name: str, sql: str) -> None:
    """Untyped columns get a type from their name."""
    assert infer_type(name).sql == sql


@pytest.mark.parametrize(
    ("data_type", "meta"),
    [
        ("tinyint", ColumnMeta(min=1, max=500)),
        ("decimal(3,1)", ColumnMeta(min=-1000)),
        ("integer", ColumnMeta(min=5, max=1)),
    ],
)
def test_bounds_must_fit(data_type: str, meta: ColumnMeta) -> None:
    """Meta bounds outside the type raise an error."""
    with pytest.raises(ImpossibleConstraintError):
        _ = fallback(_type(data_type), meta)


@pytest.mark.parametrize(
    "data_type",
    [
        "integer",
        "decimal(6,2)",
        "double",
        "boolean",
        "date",
        "timestamp",
        "time",
        "uuid",
        "json",
        "blob",
        "interval",
        "varchar",
    ],
)
def test_fallbacks_run(conn: duckdb.DuckDBPyConnection, data_type: str) -> None:
    """Every fallback yields values that cast to its type."""
    sql_type = _type(data_type)
    generator = fallback(
        sql_type, ColumnMeta(min=1, max=9) if sql_type.family == Family.FLOAT else ColumnMeta()
    )
    sql = f"SELECT CAST({generator.sql} AS {sql_type.sql}) FROM range(50)"  # ruff: ignore[suspicious-sql-string-construction]
    rows = conn.execute(sql).fetchall()
    assert len(rows) == 50


def test_generator_fits() -> None:
    """A generator without bounds fits strings and dates, but not integers."""
    assert Generator("g", "1").fits(_type("varchar(3)"))
    assert not Generator("g", "1", max_abs=None).fits(_type("integer"))
    assert Generator("g", "1").fits(_type("date"))
