import re
from dataclasses import dataclass

from dbt_dataset_gen.generators import (
    BALANCE,
    COUNT,
    FAKE_DATE,
    FRACTION,
    FX_RATE,
    PERCENT,
    PRICE,
    RATE,
    RECENT_TIMESTAMP,
    SMALL_RATE,
    URL,
    Generator,
    digits,
    fake,
    native,
    pick,
)
from dbt_dataset_gen.types import Family

F = Family
STR = frozenset({F.STRING})
NUMBERS = frozenset({F.INT, F.DECIMAL, F.FLOAT})
NUMERIC = NUMBERS | STR


_CLASSIFIERS = frozenset({"type", "status", "category", "reason", "description"})


@dataclass(frozen=True)
class Rule:
    """Column names and type families that map to generators, best variant first."""

    pattern: re.Pattern[str]
    families: frozenset[Family]
    variants: tuple[Generator, ...]
    ranged: str | None = None

    def matches(self, name: str) -> bool:
        """Return whether the normalized `name` is of this kind.

        `phone_type` classifies phones, so a rule for `phone` does not match it.
        """
        ends = [m.end() for m in self.pattern.finditer(name)]
        return len(ends) > 0 and (
            len(name) in ends or name.rsplit("_", maxsplit=1)[-1] not in _CLASSIFIERS
        )


def _words(*alternatives: str) -> re.Pattern[str]:
    return re.compile(rf"(?:^|_)(?:{'|'.join(alternatives)})(?:_|$)")


def _rule(
    words: tuple[str, ...] | re.Pattern[str],
    *variants: Generator,
    families: frozenset[Family] = STR,
    ranged: str | None = None,
) -> Rule:
    pattern = words if isinstance(words, re.Pattern) else _words(*words)
    return Rule(pattern, families, variants, ranged)


# Words at the end of a name that say what the column holds, whatever comes before.
_COUNT_NAMES = re.compile(r"_(?:count|quantity)$|^(?:n|num|number_of)_")
_BALANCE_NAMES = re.compile(r"(?:^|_)(?:balance|principal|limit)(?:_amount)?$")
_PRICE_NAMES = re.compile(r"(?:^|_)(?:amount|cost|fee|price)$")
_RATE_NAMES = re.compile(r"(?:^|_)(?:rate|apr|apy)$")
_FX_NAMES = re.compile(r"(?:^|_)(?:exchange|fx|conversion)_rate$")

RULES: tuple[Rule, ...] = (
    # measures
    _rule(_COUNT_NAMES, COUNT, families=NUMBERS),
    _rule(_BALANCE_NAMES, BALANCE, PRICE, families=NUMBERS),
    _rule(_PRICE_NAMES, PRICE, families=NUMBERS),
    _rule(_FX_NAMES, FX_RATE, families=NUMBERS),
    _rule(_RATE_NAMES, RATE, SMALL_RATE, families=NUMBERS),
    _rule(re.compile(r"(?:^|_)percent$"), PERCENT, FRACTION, families=NUMBERS),
    # account numbers
    _rule(("routing_number", "aba_number", "aba", "routing"), digits(9), families=NUMERIC),
    _rule(("account_number", "loan_number"), digits(10), digits(8), families=NUMERIC),
    _rule(re.compile(r"(?:^|_)phone(?:_number)?$"), digits(10), families=NUMBERS),
    # internet
    _rule(("ipv6", "ip_v6"), fake("internet_ipv6_address")),
    _rule(("ip", "ipv4", "ipaddress"), fake("internet_ipv4_address")),
    _rule(("mac", "macaddress"), fake("internet_mac_address")),
    _rule(
        ("platform", "os", "operating_system"),
        pick(
            "user_agent_random_platform",
            "user_agent_linux_platform_token",
            "user_agent_mac_platform_token",
            "user_agent_windows_platform_token",
        ),
    ),
    _rule(
        ("user_agent", "useragent", "ua"),
        pick("user_agent_chrome", "user_agent_firefox", "user_agent_safari", "user_agent_opera"),
    ),
    _rule(
        re.compile(r"ed_by(?:_name)?$|(?:^|_)(?:creator|editor|modifier|approver)(?:_|$)"),
        fake("name_full"),
    ),
    # `mail_city` belongs to a postal address.
    _rule(re.compile(r"(?:^|_)(?:email|e_mail)(?:_|$)|(?:^|_)mail$"), fake("contact_email")),
    _rule(
        ("phone", "mobile", "cell", "fax"),
        fake("contact_phone_formatted"),
        fake("contact_phone"),
    ),
    _rule(("image", "avatar", "photo", "picture", "thumbnail", "img"), fake("image_url")),
    _rule(("url", "website", "homepage", "uri", "link", "site"), URL),
    _rule(("tld", "domain_suffix", "top_level_domain"), fake("internet_domain_suffix")),
    _rule(("domain", "hostname", "host"), fake("internet_domain_name")),
    _rule(("username", "user_name", "login", "handle", "screen_name"), fake("internet_username")),
    _rule(("http_method", "request_method", "http_verb"), fake("internet_http_method")),
    _rule(("http_status",), fake("status_code_simple", 599), families=NUMERIC - {F.FLOAT}),
    _rule(
        ("status_code", "response_code", "http_code"),
        fake("status_code_general", 599),
        families=NUMERIC - {F.FLOAT},
    ),
    _rule(("password", "passwd", "pwd", "secret", "passcode"), fake("password_generate")),
    # payment
    _rule(
        ("card_number", "cc_number", "credit_card", "pan"),
        fake("payment_credit_card_luhn_number"),
        fake("payment_credit_card_number"),
    ),
    _rule(("cvv", "cvc", "cvv2", "security_code"), fake("payment_credit_card_cvv")),
    _rule(
        ("card_exp", "expiry", "expiration", "exp_date", "expires"),
        fake("payment_credit_card_exp"),
    ),
    _rule(
        ("card_type", "card_brand", "card_network", "card_scheme"), fake("payment_credit_card_type")
    ),
    # person
    _rule(("ssn", "social_security", "national_id", "tax_id"), fake("person_ssn")),
    _rule(("gender", "sex"), fake("person_gender")),
    _rule(
        ("first_name", "firstname", "given_name", "fname", "forename", "middle_name"),
        fake("name_first"),
    ),
    _rule(("last_name", "lastname", "surname", "family_name", "lname"), fake("name_last")),
    # date parts
    _rule(("year",), fake("datetime_year", 9999), families=NUMERIC),
    _rule(("month",), fake("datetime_month", 12), families=NUMERIC),
    _rule(
        ("weekday", "week_day", "day_of_week", "dow"),
        fake("datetime_week_day", 6),
        families=NUMERIC,
    ),
    _rule(("day", "day_of_month"), fake("datetime_day", 31), families=NUMERIC),
    _rule(("hour", "hr"), fake("datetime_hour", 23), families=NUMERIC),
    _rule(("minute", "minutes"), fake("datetime_minute", 59), families=NUMERIC),
    _rule(("second", "seconds", "sec"), fake("datetime_second", 59), families=NUMERIC),
    _rule(
        ("nanosecond", "nanoseconds", "nanos", "ns"),
        fake("datetime_nanosecond", 999_999_999),
        families=NUMERIC,
    ),
    # address
    _rule(
        ("street_number", "house_number", "building_number"),
        fake("address_street_number"),
    ),
    _rule(("street_name",), fake("address_street_name")),
    _rule(("street_prefix", "street_direction"), fake("address_street_prefix")),
    _rule(("street_suffix", "street_type"), fake("address_street_suffix")),
    _rule(("street", "address", "address1", "address2", "line1"), fake("address_street")),
    _rule(("city", "town", "locality", "municipality"), fake("address_city")),
    _rule(("state_code", "state_abbr", "province_code"), fake("address_state_abr")),
    _rule(("state", "province"), fake("address_state"), fake("address_state_abr")),
    _rule(("zip", "zipcode", "postal", "postcode"), fake("address_zip")),
    _rule(
        ("country_code", "country_iso", "country_abbr", "country_abr"), fake("address_country_abr")
    ),
    _rule(("country", "nation"), fake("address_country"), fake("address_country_abr")),
    _rule(
        ("latitude", "lat"),
        fake("address_latitude", 90),
        families=NUMERIC - {F.INT},
        ranged="fakeit_address_latitude_in_range",
    ),
    _rule(
        ("longitude", "lon", "lng"),
        fake("address_longitude", 180),
        families=NUMERIC - {F.INT},
        ranged="fakeit_address_longitude_in_range",
    ),
    # money
    _rule(("currency_name", "currency_long"), fake("currency_long")),
    _rule(("currency",), fake("currency_short")),
    _rule(
        ("price", "amount", "cost", "total", "subtotal", "fee", "balance", "revenue", "tax"),
        PRICE,
        families=NUMERIC,
    ),
    # ids
    _rule(("uuid_v1", "time_uuid", "timeuuid"), fake("uuid_v1"), families=STR | {F.UUID}),
    _rule(("uuid", "guid"), fake("uuid_v4"), families=STR | {F.UUID}),
    # organization
    _rule(("company_suffix", "legal_form", "entity_type"), fake("company_company_suffix")),
    _rule(
        ("company", "employer", "organization", "bank_name", "vendor", "supplier", "merchant"),
        fake("company_company"),
    ),
    _rule(("buzzword", "buzzwords", "catch_phrase", "catchphrase"), fake("company_buzzword")),
    _rule(("bs", "strategy", "initiative"), fake("company_bs")),
    _rule(
        ("job_title", "jobtitle", "position", "occupation", "designation", "role", "job"),
        fake("job_title"),
    ),
    _rule(("job_level", "seniority", "career_level", "grade"), fake("job_level")),
    _rule(("descriptor", "job_descriptor"), fake("job_descriptor")),
    # vehicle
    _rule(
        ("vehicle_type", "vehicle_class", "body_type", "body_style"), fake("vehicle_vehicle_type")
    ),
    _rule(
        ("make", "car_make", "car_maker", "manufacturer", "automaker"), fake("vehicle_car_maker")
    ),
    _rule(("model", "car_model", "vehicle_model"), fake("vehicle_car_model")),
    _rule(("fuel", "fuel_type"), fake("vehicle_fuel")),
    _rule(("transmission", "gearbox", "gear"), fake("vehicle_transmission_gear")),
    # misc
    _rule(("hex", "hex_color", "color_hex", "hex_code"), fake("color_hex")),
    _rule(("rgb",), fake("color_rgb")),
    _rule(("safe_color", "web_color", "color_safe"), fake("color_safe")),
    _rule(("color", "colour"), fake("color_full"), fake("color_safe")),
    _rule(("file_extension", "extension", "ext", "file_ext", "file_type"), fake("file_extension")),
    _rule(("mime_type", "mimetype", "content_type", "media_type", "mime"), fake("file_mime_type")),
    _rule(("programming_language", "tech_stack"), fake("language_programming")),
    _rule(("language_code", "lang_code", "locale"), fake("language_abbreviation")),
    _rule(("language",), fake("language_random"), fake("language_abbreviation")),
    _rule(("syslog", "syslog_level"), fake("log_level_syslog")),
    _rule(("apache_level", "apache_log_level"), fake("log_level_apache")),
    _rule(("log_level", "loglevel", "severity", "level"), fake("log_level_general")),
    _rule(
        ("timezone_offset", "tz_offset", "utc_offset", "gmt_offset"),
        fake("datetime_timezone_offset", 14),
        families=NUMERIC - {F.INT},
    ),
    _rule(("timezone_abbr", "tz_abbr", "timezone_abv", "tz_abv"), fake("datetime_timezone_abv")),
    _rule(("timezone_name", "tz_name", "timezone_full"), fake("datetime_timezone_full")),
    _rule(
        ("timezone", "tz", "time_zone"), fake("datetime_timezone"), fake("datetime_timezone_abv")
    ),
    _rule(("pet_name", "pet"), fake("animal_pet_name")),
    _rule(("farm_animal", "livestock", "farm"), fake("animal_farm")),
    _rule(("cat_breed", "kitten"), fake("animal_cat")),
    _rule(("dog_breed", "dog", "breed"), fake("animal_dog")),
    _rule(("animal", "species", "creature"), fake("animal_animal")),
    _rule(("beer_style", "style"), fake("beer_style")),
    _rule(("hop", "hops"), fake("beer_hop")),
    _rule(("yeast",), fake("beer_yeast")),
    _rule(("malt",), fake("beer_malt")),
    _rule(("ibu", "bitterness"), fake("beer_ibu")),
    _rule(("alcohol", "abv"), fake("beer_alcohol")),
    _rule(("blg", "gravity", "plato"), fake("beer_blg")),
    _rule(("beer", "brew"), fake("beer_name")),
    # free text
    _rule(("question", "prompt", "faq"), fake("words_question")),
    _rule(("quote", "quotation", "testimonial", "citation"), fake("words_quote")),
    _rule(("error", "alert", "incident", "exception"), fake("hacker_phrase")),
    _rule(("abbreviation", "acronym", "abbr"), fake("hacker_abbreviation")),
    _rule(("adjective",), fake("hacker_adjective")),
    _rule(("noun",), fake("hacker_noun")),
    _rule(("verb", "action"), fake("hacker_verb")),
    _rule(("activity", "ingverb"), fake("hacker_ingverb")),
    _rule(("slogan", "motto", "tagline"), fake("hipster_sentence")),
    _rule(("keyword", "keywords", "tag", "tags", "hashtag"), fake("hipster_word")),
    _rule(("blurb", "intro", "about"), fake("hipster_paragraph")),
    _rule(
        ("body", "bio", "content", "text", "article"),
        fake("words_paragraph"),
        fake("words_sentence"),
        fake("words_word"),
    ),
    _rule(
        (
            "description",
            "comment",
            "comments",
            "notes",
            "note",
            "summary",
            "message",
            "remarks",
            "details",
            "reason",
            "feedback",
            "review",
        ),
        fake("words_sentence"),
        fake("words_word"),
    ),
    _rule(
        ("title", "headline", "subject", "caption", "heading"),
        fake("words_sentence"),
        fake("words_word"),
    ),
    # dates and counts
    _rule(
        re.compile(r"(?:^|_)(?:date|dob|birthday|birthdate)(?:_|$)|_on$"),
        FAKE_DATE,
        families=frozenset({F.DATE, F.TIMESTAMP, F.STRING}),
    ),
    _rule(
        re.compile(r"(?:^|_)(?:timestamp|datetime|created|updated)(?:_|$)|_at$"),
        RECENT_TIMESTAMP,
    ),
    _rule(
        ("quantity", "count", "units", "items", "line_number", "sequence_number"),
        COUNT,
        families=NUMBERS,
    ),
    _rule(
        ("age",),
        native("random_age", "18 + floor(random() * 72)", max_abs=89),
        families=NUMBERS,
    ),
    _rule(("prefix", "salutation", "honorific"), fake("name_prefix")),
    _rule(("suffix",), fake("name_suffix")),
    _rule(
        ("branch_name",), native("city branch", "fakeit_address_city() || ' Branch'", max_len=25)
    ),
    # last: the bare `name` token
    _rule(
        ("name", "full_name", "fullname", "display_name", "author", "owner", "recipient"),
        fake("name_full"),
    ),
)
