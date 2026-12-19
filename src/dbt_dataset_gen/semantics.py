import re
from dataclasses import dataclass

from dbt_dataset_gen.errors import ImpossibleConstraintError
from dbt_dataset_gen.fakeit import REGISTRY, lookup
from dbt_dataset_gen.manifest import ColumnMeta
from dbt_dataset_gen.types import VARCHAR, Family, SqlType, power

F = Family
STR = frozenset({F.STRING})
NUMERIC = frozenset({F.INT, F.DECIMAL, F.FLOAT, F.STRING})

# fakeit_bool always returns false and fakeit_generator_generate takes no pattern (returns " "),
# so neither is useful as a default; both stay reachable through `meta.dataset_gen.fakeit`.
META_ONLY = frozenset({"fakeit_bool", "fakeit_generator_generate"})


@dataclass(frozen=True)
class Generator:
    """A SQL expression that makes one value, with the longest and largest value it yields."""

    name: str
    sql: str
    max_len: int | None = None
    max_abs: float | None = None
    fakeit: tuple[str, ...] = ()

    def fits(self, sql_type: SqlType) -> bool:
        """Return whether every generated value fits `sql_type`."""
        match sql_type.family:
            case F.STRING:
                return (
                    self.max_len is None
                    or sql_type.length is None
                    or self.max_len <= sql_type.length
                )
            case F.INT:
                return self.max_abs is not None and self.max_abs <= sql_type.int_range[1]
            case F.DECIMAL:
                digits = sql_type.precision - sql_type.scale
                return self.max_abs is not None and self.max_abs < power(10, digits)
            case _:
                return True


@dataclass(frozen=True)
class Rule:
    """Column names and type families that map to generators, best variant first."""

    pattern: re.Pattern[str]
    families: frozenset[Family]
    variants: tuple[Generator, ...]
    ranged: str | None = None


def fake(name: str, max_abs: float | None = None) -> Generator:
    """Return a generator that calls one fakeit function."""
    fn = lookup(name)
    return Generator(fn.name, fn.call(), fn.max_len, max_abs, (fn.name,))


def pick(*names: str) -> Generator:
    """Return a generator that calls a random one of several fakeit functions."""
    fns = [lookup(n) for n in names]
    calls = ", ".join(fn.call() for fn in fns)
    return Generator(
        f"pick({', '.join(fn.name for fn in fns)})",
        f"[{calls}][1 + CAST(floor(random() * {len(fns)}) AS BIGINT)]",
        max(0 if fn.max_len is None else fn.max_len for fn in fns),
        fakeit=tuple(fn.name for fn in fns),
    )


def native(
    name: str, sql: str, max_len: int | None = None, max_abs: float | None = None
) -> Generator:
    """Return a generator that uses plain SQL instead of fakeit."""
    return Generator(name, sql, max_len, max_abs)


_SECS = r"CAST(regexp_extract(fakeit_datetime_date(), 'secs: (\d+)', 1) AS BIGINT)"
FAKE_DATE = Generator(
    "fakeit_datetime_date",
    f"CAST(make_timestamp({_SECS} * 1000000) AS DATE)",
    10,
    fakeit=("fakeit_datetime_date",),
)
URL = Generator(
    "url(fakeit_internet_domain_name)",
    "'https://' || fakeit_internet_domain_name()",
    41,
    fakeit=("fakeit_internet_domain_name",),
)
PRICE = Generator(
    "fakeit_currency_price",
    "CAST(fakeit_currency_price() AS DECIMAL(10,2))",
    7,
    1000,
    ("fakeit_currency_price",),
)
COUNT = native("random_count", "1 + floor(random() * 20)", max_abs=20)
RECENT_TIMESTAMP = native(
    "random_timestamp",
    "CAST(date_trunc('second', now()) AS TIMESTAMP)"
    " - to_seconds(CAST(floor(random() * 315360000) AS BIGINT))",
    19,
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


RULES: tuple[Rule, ...] = (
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
    _rule(("email", "e_mail", "mail"), fake("contact_email")),
    _rule(
        ("phone", "mobile", "cell", "fax", "telephone", "tel"),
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
        ("card_number", "cc_number", "credit_card", "pan", "card_no", "card_num"),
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
    _rule(re.compile(r"_count$|^(?:n|num)_"), COUNT, families=NUMERIC - STR),
    # date parts
    _rule(("year", "yr"), fake("datetime_year", 9999), families=NUMERIC),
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
        ("street_number", "house_number", "building_number", "street_no"),
        fake("address_street_number"),
    ),
    _rule(("street_name",), fake("address_street_name")),
    _rule(("street_prefix", "street_direction"), fake("address_street_prefix")),
    _rule(("street_suffix", "street_type"), fake("address_street_suffix")),
    _rule(("street", "address", "addr", "address1", "address2", "line1"), fake("address_street")),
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
    _rule(("currency", "ccy"), fake("currency_short")),
    _rule(
        ("price", "amount", "amt", "cost", "total", "subtotal", "fee", "balance", "revenue", "tax"),
        PRICE,
        families=NUMERIC,
    ),
    # ids
    _rule(("uuid_v1", "time_uuid", "timeuuid"), fake("uuid_v1"), families=STR | {F.UUID}),
    _rule(("uuid", "guid"), fake("uuid_v4"), families=STR | {F.UUID}),
    # organization
    _rule(("company_suffix", "legal_form", "entity_type"), fake("company_company_suffix")),
    _rule(
        ("company", "employer", "organization", "organisation", "vendor", "supplier", "merchant"),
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
    _rule(("language", "lang"), fake("language_random"), fake("language_abbreviation")),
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
            "desc",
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
        re.compile(r"(?:^|_)(?:date|dob|birthday|birthdate|dt)(?:_|$)|_on$"),
        FAKE_DATE,
        families=frozenset({F.DATE, F.TIMESTAMP, F.STRING}),
    ),
    _rule(
        re.compile(r"(?:^|_)(?:timestamp|datetime|ts|created|updated)(?:_|$)|_at$"),
        RECENT_TIMESTAMP,
    ),
    _rule(("quantity", "qty", "count", "units", "num", "items"), COUNT, families=NUMERIC - STR),
    _rule(
        ("age",),
        native("random_age", "18 + floor(random() * 72)", max_abs=89),
        families=NUMERIC - STR,
    ),
    _rule(("prefix", "salutation", "honorific"), fake("name_prefix")),
    _rule(("suffix",), fake("name_suffix")),
    # last: the bare `name` token
    _rule(
        ("name", "full_name", "fullname", "display_name", "author", "owner", "recipient"),
        fake("name_full"),
    ),
)


# Warehouse abbreviations, expanded before matching. `cat` is a category, not the animal.
_ABBREVIATIONS = {"nm": "name", "txt": "text", "cat": "category", "cnt": "count", "dt": "date"}


def normalize(name: str) -> str:
    """Return `name` in snake case, with warehouse abbreviations expanded."""
    snake = re.sub(r"([a-z0-9])([A-Z])", r"\1_\2", name)
    tokens = [t for t in re.split(r"[^a-z0-9]+", snake.lower()) if len(t) > 0]
    return "_".join(
        t if tokens[i + 1 : i + 2] == ["breed"] else _ABBREVIATIONS.get(t, t)
        for i, t in enumerate(tokens)
    )


_GUESSES: tuple[tuple[str, SqlType], ...] = (
    (r"(^|_)id$", SqlType(F.INT, "BIGINT", bits=64)),
    (r"(_name|_text|_category|ed_by)$", VARCHAR),
    (r"(_count|^(n|num)_.+)$", SqlType(F.INT, "INTEGER", bits=32)),
    (r"(_at|_ts|timestamp)$", SqlType(F.TIMESTAMP, "TIMESTAMP")),
    (r"(^|_)date$", SqlType(F.DATE, "DATE")),
    (r"^(is|has)_", SqlType(F.BOOL, "BOOLEAN")),
    (r"^(lat|latitude|lon|lng|longitude)(_|$)", SqlType(F.FLOAT, "DOUBLE")),
    (
        r"(^|_)(amount|price|cost|total)(_|$)",
        SqlType(F.DECIMAL, "DECIMAL(18,2)", precision=18, scale=2),
    ),
)


def infer_type(name: str) -> SqlType:
    """Return the most likely type for a column that declares none."""
    norm = normalize(name)
    for pattern, sql_type in _GUESSES:
        if re.search(pattern, norm) is not None:
            return sql_type
    return VARCHAR


def is_id(name: str) -> bool:
    """Return whether the last word of the name is `id`."""
    return normalize(name).split("_")[-1] == "id"


def is_code(name: str) -> bool:
    """Return whether the last word of the name is `cd`."""
    return normalize(name).split("_")[-1] == "cd"


def id_generator(name: str, sql_type: SqlType, meta: ColumnMeta) -> Generator | None:
    """Return the generator for a text id, or None if it should number its rows.

    Only a meta override or a rule for that kind of id, like `tax_id`, makes the values.
    """
    if meta.fakeit is not None:
        return _override(meta.fakeit, meta)
    norm = normalize(name)
    matches = (r.pattern.search(norm) for r in RULES if sql_type.family in r.families)
    first = next((m for m in matches if m is not None), None)
    if first is not None and is_id(first.group()):
        return choose(name, sql_type, meta)
    return None


CODE_FAMILIES = frozenset({F.INT, F.DECIMAL, F.FLOAT, F.STRING})
CODE_COUNT = 8
_CODE_GENERATORS = {
    **dict.fromkeys(("country", "nation"), fake("address_country_abr")),
    **dict.fromkeys(("state", "province"), fake("address_state_abr")),
    **dict.fromkeys(("currency", "ccy"), fake("currency_short")),
    **dict.fromkeys(("language", "lang"), fake("language_abbreviation")),
}


def code_generator(name: str, length: int) -> Generator | None:
    """Return the generator for a real-world code like `country_cd` that fits `length`."""
    generator = _CODE_GENERATORS.get(" ".join(normalize(name).split("_")[-2:-1]))
    fits = generator is not None and generator.max_len is not None and generator.max_len <= length
    return generator if fits else None


def name_codes(name: str, length: int) -> tuple[str, ...]:
    """Return codes like PRO1 for `product_cd`, of at most `length` characters."""
    if length == 1:
        return tuple("ABCDEFGH"[:CODE_COUNT])
    stem = normalize(name).split("_")[-2:][0]
    prefix = stem[: min(3, length - 1)].upper()
    return tuple(f"{prefix}{i}" for i in range(1, CODE_COUNT + 1))


def choose(name: str, sql_type: SqlType, meta: ColumnMeta) -> Generator:
    """Return the generator for a column: its meta override, a name rule or the fallback."""
    if meta.fakeit is not None:
        return _override(meta.fakeit, meta)
    norm = normalize(name)
    for rule in RULES:
        if sql_type.family in rule.families and rule.pattern.search(norm) is not None:
            if rule.ranged is not None and meta.min is not None and meta.max is not None:
                return _ranged(REGISTRY[rule.ranged].name, meta.min, meta.max)
            fitting = [v for v in rule.variants if v.fits(sql_type)]
            if len(fitting) > 0:
                return fitting[0]
            if sql_type.family == F.STRING:
                return rule.variants[-1]
    return fallback(sql_type, meta)


def _override(name: str, meta: ColumnMeta) -> Generator:
    fn = lookup(name)
    if len(fn.args) > 0:
        low = -90.0 if meta.min is None else meta.min
        high = 90.0 if meta.max is None else meta.max
        return _ranged(fn.name, low, high)
    return Generator(fn.name, fn.call(), fn.max_len, None, (fn.name,))


def _ranged(name: str, low: float, high: float) -> Generator:
    if low >= high:
        msg = f"{name} needs meta min < max, got [{low}, {high}]"
        raise ImpossibleConstraintError(msg)
    fn = REGISTRY[name]
    bound = max(abs(low), abs(high))
    return Generator(fn.name, fn.call(repr(low), repr(high)), None, bound, (fn.name,))


_FALLBACKS = {
    F.BOOL: native("random_bool", "random() < 0.5"),
    F.DATE: native(
        "random_date", "CAST(current_date - CAST(floor(random() * 3650) AS INTEGER) AS DATE)"
    ),
    F.TIMESTAMP: RECENT_TIMESTAMP,
    F.TIME: native(
        "random_time",
        "make_time(CAST(floor(random() * 24) AS BIGINT), "
        "CAST(floor(random() * 60) AS BIGINT), floor(random() * 60))",
    ),
    F.UUID: fake("uuid_v4"),
    F.JSON: Generator(
        "json(fakeit_words_word)",
        "to_json({'word': fakeit_words_word(), 'score': CAST(floor(random() * 100) AS INTEGER)})",
        fakeit=("fakeit_words_word",),
    ),
    F.BLOB: Generator(
        "blob(fakeit_words_word)", "encode(fakeit_words_word())", fakeit=("fakeit_words_word",)
    ),
    F.INTERVAL: native("random_interval", "to_seconds(CAST(floor(random() * 2592000) AS BIGINT))"),
}


def fallback(sql_type: SqlType, meta: ColumnMeta) -> Generator:
    """Return a generator for a column whose name matches no rule."""
    if sql_type.family in {F.INT, F.DECIMAL}:
        return _bounded_number(sql_type, meta)
    if sql_type.family == F.FLOAT:
        low = 0.0 if meta.min is None else meta.min
        high = 1000.0 if meta.max is None else meta.max
        return native("random_float", f"{low!r} + random() * {high - low!r}")
    return _FALLBACKS.get(sql_type.family, fake("words_word"))


_MAX_EXACT = 10**15


def _bounded_number(sql_type: SqlType, meta: ColumnMeta) -> Generator:
    scale = sql_type.scale
    if sql_type.family == F.INT:
        type_low, type_high = sql_type.int_range
        default_low, default_high = max(type_low, 1), min(type_high, 10_000)
    else:
        type_high = min(power(10, sql_type.precision) - 1, _MAX_EXACT)
        type_low = -type_high
        default_low, default_high = 0, min(type_high, 10_000 * power(10, scale))
    unit = power(10, scale)
    low = default_low if meta.min is None else round(meta.min * unit)
    high = default_high if meta.max is None else int(meta.max * unit)
    if not type_low <= low <= high <= type_high:
        msg = f"meta min/max [{meta.min}, {meta.max}] do not fit {sql_type.sql}"
        raise ImpossibleConstraintError(msg)
    units = f"({low} + floor(random() * {high - low + 1}))"
    sql = units if scale == 0 else f"{units} / {unit}"
    return native(f"random_number({low}..{high})", sql)
