import re

from dbt_dataset_gen.errors import ImpossibleConstraintError
from dbt_dataset_gen.fakeit import REGISTRY, lookup
from dbt_dataset_gen.generators import RECENT_TIMESTAMP, Generator, fake, native
from dbt_dataset_gen.inference.codes import known_codes, label_stem, number_codes
from dbt_dataset_gen.inference.markers import LIST_WORDS
from dbt_dataset_gen.inference.words import is_flag, is_id, normalize
from dbt_dataset_gen.meta import ColumnMeta
from dbt_dataset_gen.rules import NUMBERS, RULES, Rule
from dbt_dataset_gen.sql import literal
from dbt_dataset_gen.types import VARCHAR, Family, SqlType, power

F = Family

_GUESSES: tuple[tuple[str, SqlType], ...] = (
    (r"(^|_)id$", SqlType(F.INT, "BIGINT", bits=64)),
    (r"(_name|_text|_category|_code|_type|_status|_description|ed_by)$", VARCHAR),
    (r"(_count|quantity|^(n|num|number_of)_.+)$", SqlType(F.INT, "INTEGER", bits=32)),
    (r"(_at|timestamp|datetime)$", SqlType(F.TIMESTAMP, "TIMESTAMP")),
    (r"(^|_)date$", SqlType(F.DATE, "DATE")),
    (r"^(is|has)_", SqlType(F.BOOL, "BOOLEAN")),
    (r"_flag$", VARCHAR),
    (r"^(lat|latitude|lon|lng|longitude)(_|$)", SqlType(F.FLOAT, "DOUBLE")),
    (
        r"(^|_)((amount|price|cost|total)(_|$)|(balance|fee)$)",
        SqlType(F.DECIMAL, "DECIMAL(18,2)", precision=18, scale=2),
    ),
    (r"(^|_)(rate|percent)$", SqlType(F.DECIMAL, "DECIMAL(9,4)", precision=9, scale=4)),
)


def infer_type(name: str) -> SqlType:
    """Return the most likely type for a column that declares none."""
    norm = normalize(name)
    for pattern, sql_type in _GUESSES:
        if re.search(pattern, norm) is not None:
            return sql_type
    return VARCHAR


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


def has_rule(name: str, sql_type: SqlType) -> bool:
    """Return whether there are generators for columns of this name."""
    return len(_rules_for(name, sql_type)) > 0


# The descriptions of these have generators with more variety.
_WELL_FAKED = frozenset({"country", "nation", "state", "province", "currency", "language"})


def _label_generator(name: str) -> Generator | None:
    """Return the generator for the name or description of a product, a type or a status.

    Such a name is not that of a person.
    """
    stem = label_stem(name)
    if stem is None or stem.rsplit("_", maxsplit=1)[-1] in _WELL_FAKED:
        return None
    texts = [c.description for c in known_codes(stem)]
    if len(texts) == 0:
        if stem.rsplit("_", maxsplit=1)[-1] not in LIST_WORDS or not normalize(name).endswith(
            "name"
        ):
            return None
        texts = [c.description for c in number_codes(stem)]
    items = ", ".join(literal(t) for t in texts)
    pick = f"[{items}][1 + CAST(floor(random() * {len(texts)}) AS BIGINT)]"
    return native(f"names of {stem}", pick, max(map(len, texts)))


def _rules_for(name: str, sql_type: SqlType) -> list[Rule]:
    """Return the rules for a column, best first. `email_ind` is a flag, so it has none."""
    if is_flag(name):
        return []
    norm = normalize(name)
    return [r for r in RULES if sql_type.family in r.families and r.matches(norm)]


def flag_values(name: str, sql_type: SqlType) -> tuple[str, ...]:
    """Return SQL for the two values of a flag, or nothing if the type cannot hold them."""
    if sql_type.family == F.STRING:
        is_side = {"debit", "credit"} <= set(normalize(name).split("_"))
        return ("'D'", "'C'") if is_side else ("'Y'", "'N'")
    has_room = sql_type.family != F.DECIMAL or sql_type.precision > sql_type.scale
    return ("1", "0") if sql_type.family in NUMBERS and has_room else ()


def choose(name: str, sql_type: SqlType, meta: ColumnMeta, *, varied: bool = False) -> Generator:
    """Return the generator for a column: its meta override, a name rule or the fallback.

    A `varied` column needs more different values than a short list has.
    """
    if meta.fakeit is not None:
        return _override(meta.fakeit, meta)
    bounded = meta.min is not None or meta.max is not None
    described = _label_generator(name) if sql_type.family == F.STRING and not varied else None
    if described is not None:
        return described
    for rule in _rules_for(name, sql_type):
        if bounded and rule.ranged is None and sql_type.family in NUMBERS:
            break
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
        low, high = _bounds(0.0, 1000.0, meta.min, meta.max)
        return native("random_float", f"{low!r} + random() * {high - low!r}")
    return _FALLBACKS.get(sql_type.family, fake("words_word"))


_MAX_EXACT = 10**15


def _bounds[N: (int, float)](low: N, high: N, minimum: N | None, maximum: N | None) -> tuple[N, N]:
    """Return the given bounds, with `low` and `high` for missing ones unless they contradict."""
    span = high - low
    if maximum is None:
        maximum = high if minimum is None or minimum < high else minimum + span
    if minimum is None:
        minimum = low if low <= maximum else maximum - span
    return minimum, maximum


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
    low, high = _bounds(
        default_low,
        default_high,
        None if meta.min is None else round(meta.min * unit),
        None if meta.max is None else int(meta.max * unit),
    )
    if meta.max is None:
        high = min(high, type_high)
    if meta.min is None:
        low = max(low, type_low)
    if not type_low <= low <= high <= type_high:
        msg = f"meta min/max [{meta.min}, {meta.max}] do not fit {sql_type.sql}"
        raise ImpossibleConstraintError(msg)
    units = f"({low} + floor(random() * {high - low + 1}))"
    sql = units if scale == 0 else f"{units} / {unit}"
    return native(f"random_number({low}..{high})", sql)
