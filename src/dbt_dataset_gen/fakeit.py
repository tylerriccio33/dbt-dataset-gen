from dataclasses import dataclass
from pathlib import Path

import duckdb

from dbt_dataset_gen.errors import DatasetGenError
from dbt_dataset_gen.sql import execute, literal


@dataclass(frozen=True)
class FakeitFunction:
    """A fakeit SQL function: its name, return type, longest output and argument types."""

    name: str
    returns: str
    max_len: int | None
    args: tuple[str, ...] = ()

    def call(self, *args: str) -> str:
        """Return the SQL that calls the function."""
        return f"{self.name}({', '.join(args)})"


def _fn(name: str, max_len: int | None, returns: str = "VARCHAR", args: int = 0) -> FakeitFunction:
    return FakeitFunction(f"fakeit_{name}", returns, max_len, ("DOUBLE",) * args)


# Max lengths come from samples. They only steer variant choice; `left()` still enforces limits.
REGISTRY: dict[str, FakeitFunction] = {
    f.name: f
    for f in (
        _fn("address_city", 18),
        _fn("address_country", 44),
        _fn("address_country_abr", 2),
        _fn("address_latitude", None, "DOUBLE"),
        _fn("address_latitude_in_range", None, "DOUBLE", 2),
        _fn("address_longitude", None, "DOUBLE"),
        _fn("address_longitude_in_range", None, "DOUBLE", 2),
        _fn("address_state", 14),
        _fn("address_state_abr", 2),
        _fn("address_street", 28),
        _fn("address_street_name", 10),
        _fn("address_street_number", 5),
        _fn("address_street_prefix", 5),
        _fn("address_street_suffix", 7),
        _fn("address_zip", 5),
        _fn("animal_animal", 13),
        _fn("animal_cat", 42),
        _fn("animal_dog", 25),
        _fn("animal_farm", 7),
        _fn("animal_pet_name", 20),
        _fn("beer_alcohol", 11),
        _fn("beer_blg", 13),
        _fn("beer_hop", 15),
        _fn("beer_ibu", 6),
        _fn("beer_malt", 14),
        _fn("beer_name", 42),
        _fn("beer_style", 25),
        _fn("beer_yeast", 33),
        _fn("bool", None, "BOOLEAN"),
        _fn("color_full", 20),
        _fn("color_hex", 7),
        _fn("color_rgb", 15),
        _fn("color_safe", 7),
        _fn("company_bs", 17),
        _fn("company_buzzword", 24),
        _fn("company_company", 38),
        _fn("company_company_suffix", 8),
        _fn("contact_email", 36),
        _fn("contact_phone", 10),
        _fn("contact_phone_formatted", 14),
        _fn("currency_long", 56),
        _fn("currency_price", 6),
        _fn("currency_short", 3),
        _fn("datetime_date", 47),
        _fn("datetime_day", 2),
        _fn("datetime_hour", 2),
        _fn("datetime_minute", 2),
        _fn("datetime_month", 2),
        _fn("datetime_nanosecond", 9),
        _fn("datetime_second", 2),
        _fn("datetime_timezone", 31),
        _fn("datetime_timezone_abv", 5),
        _fn("datetime_timezone_full", 61),
        _fn("datetime_timezone_offset", 4),
        _fn("datetime_week_day", 1),
        _fn("datetime_year", 4),
        _fn("file_extension", 13),
        _fn("file_mime_type", 53),
        _fn("generator_generate", 1),
        _fn("hacker_abbreviation", 4),
        _fn("hacker_adjective", 14),
        _fn("hacker_ingverb", 12),
        _fn("hacker_noun", 11),
        _fn("hacker_phrase", 107),
        _fn("hacker_verb", 10),
        _fn("hipster_paragraph", 1139),
        _fn("hipster_sentence", 58),
        _fn("hipster_word", 34),
        _fn("image_url", 29),
        _fn("internet_domain_name", 33),
        _fn("internet_domain_suffix", 4),
        _fn("internet_http_method", 6),
        _fn("internet_ipv4_address", 15),
        _fn("internet_ipv6_address", 39),
        _fn("internet_mac_address", 17),
        _fn("internet_username", 17),
        _fn("job_descriptor", 13),
        _fn("job_level", 14),
        _fn("job_title", 14),
        _fn("language_abbreviation", 2),
        _fn("language_programming", 48),
        _fn("language_random", 15),
        _fn("log_level_apache", 8),
        _fn("log_level_general", 7),
        _fn("log_level_syslog", 7),
        _fn("name_first", 11),
        _fn("name_full", 23),
        _fn("name_last", 13),
        _fn("name_prefix", 4),
        _fn("name_suffix", 3),
        _fn("password_generate", 17),
        _fn("payment_credit_card_cvv", 3),
        _fn("payment_credit_card_exp", 5),
        _fn("payment_credit_card_luhn_number", 17),
        _fn("payment_credit_card_number", 16),
        _fn("payment_credit_card_type", 16),
        _fn("person_gender", 6),
        _fn("person_ssn", 9),
        _fn("status_code_general", 3, "BIGINT"),
        _fn("status_code_simple", 3, "BIGINT"),
        _fn("user_agent_chrome", 118),
        _fn("user_agent_firefox", 79),
        _fn("user_agent_linux_platform_token", 17),
        _fn("user_agent_mac_platform_token", 35),
        _fn("user_agent_opera", 85),
        _fn("user_agent_random_platform", 35),
        _fn("user_agent_safari", 129),
        _fn("user_agent_windows_platform_token", 23),
        _fn("uuid_v1", 36),
        _fn("uuid_v4", 36),
        _fn("vehicle_car_maker", 13),
        _fn("vehicle_car_model", 28),
        _fn("vehicle_fuel", 8),
        _fn("vehicle_transmission_gear", 9),
        _fn("vehicle_vehicle_type", 21),
        _fn("words_paragraph", 1147),
        _fn("words_question", 87),
        _fn("words_quote", 105),
        _fn("words_sentence", 98),
        _fn("words_word", 14),
    )
}


def lookup(name: str) -> FakeitFunction:
    """Return the function called `name`, with or without its `fakeit_` prefix.

    Raises:
        DatasetGenError: If fakeit has no such function.
    """
    key = name if name.startswith("fakeit_") else f"fakeit_{name}"
    if key not in REGISTRY:
        msg = f"unknown fakeit function {name!r}"
        raise DatasetGenError(msg)
    return REGISTRY[key]


def load_fakeit(
    conn: duckdb.DuckDBPyConnection,
    extension_path: str | Path | None = None,
    repository: str | None = None,
) -> None:
    """Load fakeit from a local file, or install it from `repository` or the community one.

    Raises:
        DatasetGenError: If DuckDB cannot install or load the extension.
    """
    if extension_path is not None:
        statements = [f"LOAD {literal(str(extension_path))}"]
    else:
        source = "community" if repository is None else literal(repository)
        statements = [f"INSTALL fakeit FROM {source}", "LOAD fakeit"]
    try:
        for statement in statements:
            execute(conn, statement)
    except duckdb.Error as exc:
        msg = f"could not load the fakeit extension: {exc}"
        if extension_path is not None or repository is not None:
            msg += (
                "; a local or mirrored fakeit is not community-signed, so pass a connection "
                "opened with config={'allow_unsigned_extensions': 'true'}"
            )
        raise DatasetGenError(msg) from exc
