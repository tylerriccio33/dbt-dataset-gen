from dataclasses import dataclass, replace
from enum import Enum, auto

from dbt_dataset_gen.decisions import Decision
from dbt_dataset_gen.generators import Generator
from dbt_dataset_gen.inference.codes import CODE_COUNT
from dbt_dataset_gen.inference.words import is_id
from dbt_dataset_gen.labels import Label
from dbt_dataset_gen.manifest import ColumnSpec
from dbt_dataset_gen.semantics import choose, fallback, id_generator
from dbt_dataset_gen.sequences import (
    ID_WIDTH,
    TEXTUAL,
    capacity,
    first_values,
    fit_length,
    fresh_values,
    sequence,
    topped_up_values,
)
from dbt_dataset_gen.sql import POOLS, ident, literal, pool_name
from dbt_dataset_gen.types import VARCHAR, Family, SqlType

# How often a column that is neither an id nor a code repeats a value of its namesake.
_SHARED_RATE = 0.8
_RETRY_RATE = 0.4
# How many rows share an id that repeats.
ROWS_PER_ID = 3


@dataclass(frozen=True)
class ForeignKey:
    """The parent column to sample from."""

    parent: str
    field: str


@dataclass(frozen=True)
class Pointer:
    """Another row of the same table, by its `target` column, or NULL at the `null_rate`."""

    target: str
    null_rate: float


@dataclass(frozen=True)
class ColumnPlan:
    """The SQL that generates a column.

    `pool` selects a list of values, and the other expressions may read it. `expr` makes a
    candidate value, and `unique_sql` replaces it where it would repeat. With a `partition`,
    `unique_sql` counts up for each combination of those columns. `label_sql` describes another
    column once its final values are there. The values of a column that `is_spined` come from the
    spine of the table. A `pointer` holds the value of `target` in an earlier row, once the
    rows are final. A column `differs` from another one in each row where it can.
    """

    name: str
    sql_type: SqlType
    generator: str
    expr: str
    not_null: bool
    unique: bool
    fk: ForeignKey | None = None
    accepted: tuple[str, ...] | None = None
    pool: str | None = None
    partition: tuple[str, ...] = ()
    unique_sql: str | None = None
    label_sql: str | None = None
    is_spined: bool = False
    pointer: Pointer | None = None
    differs: str | None = None

    @property
    def is_numbered(self) -> bool:
        """Whether the values count up within other columns."""
        return len(self.partition) > 0


class Role(Enum):
    """What the name and the constraints make of a column."""

    PLAIN = auto()
    UNIQUE = auto()
    REPEATING = auto()
    FOREIGN = auto()
    CODE = auto()
    LABEL = auto()
    FLAG = auto()
    POINTER = auto()


@dataclass(frozen=True)
class Peer:
    """A column with the same name in an earlier table, and the query for its values."""

    label: str
    values: str


@dataclass(frozen=True)
class Flag:
    """SQL for the values of a flag, and for the `usual` two if all the others are NULL."""

    label: str
    values: tuple[str, ...]
    usual: tuple[str, ...]


@dataclass(frozen=True)
class Draft:
    """The resolved requirements on a column, before the choice of SQL.

    `length` is the longest text that the column, its namesakes and its children all fit. `codes`
    holds SQL for the values of a code, if its type can hold any from the list. A `skew` makes
    the first values of a pool come up more often than the last.
    """

    spec: ColumnSpec
    sql_type: SqlType
    rows: int
    index: int
    length: int
    role: Role
    not_null: bool
    null_rate: float
    accepted: tuple[str, ...] | None
    fk: ForeignKey | None
    fk_pool: str
    partition: tuple[str, ...]
    peer: Peer | None
    flag: Flag | None
    codes: tuple[str, ...]
    label: Label | None
    is_checked: bool
    is_demanded: bool
    decisions: tuple[Decision, ...]
    pointer: Pointer | None = None
    differs: str | None = None
    skew: float | None = None

    @property
    def pool(self) -> str:
        """The SQL that reads the pool of the column."""
        return f"(SELECT {pool_name(self.index)} FROM {POOLS})"  # ruff: ignore[suspicious-sql-string-construction]

    @property
    def is_unique(self) -> bool:
        """Whether the values are distinct on their own."""
        return self.role == Role.UNIQUE


@dataclass(frozen=True)
class Values:
    """The label and SQL for a column, as in `ColumnPlan`."""

    label: str
    expr: str
    pool: str | None = None
    unique_sql: str | None = None


def plan_column(draft: Draft) -> ColumnPlan:
    """Return the SQL that meets the requirements in `draft`.

    A pointer stays NULL until the table is final, since only then the earlier rows exist.
    """
    values = _values(draft)
    if draft.pointer is not None:
        values = Values(f"earlier row of {draft.pointer.target}", "NULL")
    expr = values.expr
    if draft.null_rate > 0:
        expr = f"CASE WHEN random() < {draft.null_rate!r} THEN NULL ELSE {expr} END"
    return ColumnPlan(
        name=draft.spec.name,
        sql_type=draft.sql_type,
        generator=values.label,
        expr=expr,
        not_null=draft.not_null,
        unique=draft.is_unique,
        fk=draft.fk,
        accepted=draft.accepted,
        pool=values.pool,
        partition=draft.partition,
        unique_sql=values.unique_sql,
        label_sql=None if draft.label is None else draft.label.sql,
        pointer=draft.pointer,
        differs=draft.differs,
    )


def _values(draft: Draft) -> Values:
    """Return the SQL for a column, from its strongest requirement."""
    col = ident(draft.spec.name)
    if draft.fk is not None:
        label = f"relationship({draft.fk.parent}.{draft.fk.field})"
        chosen = _drawn(draft, label, draft.fk_pool)
    elif draft.accepted is not None:
        chosen = _drawn(draft, "accepted_values", f"SELECT [{', '.join(draft.accepted)}]")
    elif draft.role == Role.UNIQUE:
        chosen = _unique_values(draft)
    elif draft.role in {Role.REPEATING, Role.FOREIGN}:
        chosen = _repeating_ids(draft)
    elif draft.role == Role.CODE:
        chosen = _codes(draft)
    elif draft.label is not None:
        # The description follows once the codes are final. A check may want a value until then.
        chosen = Values(f"describes {draft.label.code}", fit_length("'?'", draft.sql_type))
    elif draft.flag is not None:
        chosen = _flags(draft, draft.flag)
    else:
        chosen = _plain_values(draft)
    if len(draft.partition) > 0:
        over = ", ".join(ident(n) for n in draft.partition)
        pos = f"row_number() OVER (PARTITION BY {over} ORDER BY __pos)"
        label = f"sequence per ({', '.join(draft.partition)})"
        return replace(chosen, label=label, unique_sql=_numbered(draft, draft.rows, pos))
    if chosen.unique_sql is None:
        return chosen
    # A unique column may still hold NULLs.
    return replace(
        chosen, unique_sql=f"CASE WHEN {col} IS NULL THEN NULL ELSE {chosen.unique_sql} END"
    )


def _numbered(draft: Draft, rows: int, pos: str) -> str:
    return sequence(draft.sql_type, rows, pos, draft.length)


def _random_item(values: str, skew: float | None = None) -> str:
    """Return SQL for a random item of a list: the first ones more often with a `skew`."""
    draw = "random()" if skew is None else f"power(random(), {skew!r})"
    return f"{values}[1 + CAST(floor({draw} * len({values})) AS BIGINT)]"


def _generated(draft: Draft, generator: Generator) -> str:
    return fit_length(f"CAST({generator.sql} AS {draft.sql_type.sql})", draft.sql_type)


def _drawn(draft: Draft, label: str, pool: str) -> Values:
    """Return picks from the list that `pool` selects: random ones, or one per row if unique."""
    unique_sql = f"{draft.pool}[__pos]" if draft.is_unique else None
    return Values(label, _random_item(draft.pool, draft.skew), pool, unique_sql)


def _plain_values(draft: Draft) -> Values:
    """Return generated values, with most of them replaced by values of the peer."""
    spec, varied = draft.spec, draft.is_demanded
    generator = choose(spec.name, draft.sql_type, spec.meta, varied=varied)
    fresh = _generated(draft, generator)
    if draft.peer is None:
        return Values(generator.name, fresh)
    likely = _likely(draft, _SHARED_RATE)
    shared = f"CASE WHEN random() < {likely} THEN {_random_item(draft.pool)} END"
    return Values(
        f"{draft.peer.label} or {generator.name}",
        f"coalesce({shared}, {fresh})",
        first_values(draft.peer.values, max(draft.rows, 1)),
    )


def _likely(draft: Draft, rate: float) -> str:
    """Return SQL for the chance to use the preferred values of a column.

    They may all fail a check, so the retries after the first batch use fewer of them.
    """
    if not draft.is_checked:
        return repr(rate)
    return f"CASE WHEN r.i < {2 * draft.rows} THEN {rate!r} ELSE {_RETRY_RATE} END"


def _flags(draft: Draft, flag: Flag) -> Values:
    """Return random picks from the values of a flag, or others if none pass the check."""
    fitting = f"list_filter([{', '.join(flag.values)}], lambda v: v IS NOT NULL)"
    pool = f"SELECT coalesce(nullif({fitting}, []), [{', '.join(flag.usual)}])"
    chosen = _drawn(draft, flag.label, pool)
    if not draft.is_checked:
        return chosen
    other = _generated(draft, fallback(draft.sql_type, draft.spec.meta))
    likely = _likely(draft, 1.0)
    return replace(
        chosen, expr=f"CASE WHEN random() < {likely} THEN {chosen.expr} ELSE {other} END"
    )


def _repeating_ids(draft: Draft) -> Values:
    """Return random picks from few ids, so that each occurs in several rows.

    A foreign id picks from all the ids of its peer instead.
    """
    count = min(max(draft.rows // ROWS_PER_ID, 1), capacity(draft.sql_type))
    label, value = "repeating sequence", _numbered(draft, count, "i")
    generator = id_generator(draft.spec.name, draft.sql_type, draft.spec.meta)
    if draft.sql_type.family in TEXTUAL and generator is not None:
        label, value = f"repeating {generator.name}", _generated(draft, generator)
    limit = max(draft.rows, 1) if draft.role == Role.FOREIGN else count
    return _pooled(draft, label, fresh_values(value, count), limit)


def _codes(draft: Draft) -> Values:
    """Return random picks from a short list of codes, or from all the codes of the peer."""
    pool = f"SELECT [{', '.join(draft.codes)}]"
    if len(draft.codes) == 0:
        count = min(CODE_COUNT, capacity(draft.sql_type))
        pool = fresh_values(_numbered(draft, count, "i"), count)
    return _pooled(draft, "codes", pool, max(draft.rows, 1))


def _pooled(draft: Draft, label: str, fresh: str, count: int) -> Values:
    """Return random picks from up to `count` peer values, or from `fresh` without any."""
    if draft.peer is not None:
        label = draft.peer.label
        fresh = f"SELECT coalesce(({first_values(draft.peer.values, count)}), ({fresh}))"
    return _drawn(draft, label, fresh)


def _unique_values(draft: Draft) -> Values:
    """Return the values of the peer, then fresh ones for the remaining rows."""
    name, sql_type, rows = draft.spec.name, draft.sql_type, draft.rows
    generator = choose(name, sql_type, draft.spec.meta)
    peers = None if draft.peer is None else draft.peer.values
    keys = f"{draft.pool}.keys"
    if sql_type.family in TEXTUAL:
        known = id_generator(name, sql_type, draft.spec.meta) if is_id(name) else generator
        if known is not None:
            return _unique_text(draft, known, peers)
        candidate = _numbered(draft, rows, "(r.i + 1)")
    else:
        candidate = _generated(draft, generator)
    label = "sequence" if draft.peer is None else draft.peer.label
    pool = topped_up_values(peers, _numbered(draft, rows, "i"), rows)
    return Values(label, candidate, pool, f"{keys}[__pos]")


def _unique_text(draft: Draft, generator: Generator, peers: str | None) -> Values:
    """Return the values of the peer, then generated text.

    The pool holds a distinct value for each row. Generated text stays only if no earlier row
    and no value of the pool has it.
    """
    col, sql_type, rows = ident(draft.spec.name), draft.sql_type, draft.rows
    email = generator.name == "fakeit_contact_email"
    prefix, suffix = ("user", "@example.com") if email else (f"{draft.spec.name} ", "")
    value = _numbered(draft, rows, "i")
    room = draft.length - len(prefix) - len(suffix)
    if sql_type.family == Family.STRING and room >= ID_WIDTH and not sql_type.fixed:
        number = sequence(VARCHAR, rows, "i", room)
        value = f"{literal(prefix)} || {number} || {literal(suffix)}"
    keys = f"{draft.pool}.keys"
    taken = f"{col} IN (SELECT unnest({pool_name(draft.index)}.keys) FROM {POOLS})"  # ruff: ignore[suspicious-sql-string-construction]
    distinct = f"row_number() OVER (PARTITION BY {col} ORDER BY __pos) = 1"
    return Values(
        generator.name if draft.peer is None else f"{draft.peer.label} or {generator.name}",
        _generated(draft, generator),
        topped_up_values(peers, value, rows),
        f"CASE WHEN __pos > {draft.pool}.shared AND {distinct} AND NOT {taken} THEN {col} "
        f"ELSE {keys}[__pos] END",
    )
