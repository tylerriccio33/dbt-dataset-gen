"""The options in `meta.dataset_gen` of a table or a column."""

from collections.abc import Collection
from dataclasses import dataclass

from dbt_dataset_gen.errors import ManifestError
from dbt_dataset_gen.inference.markers import DERIVED, TableRole
from dbt_dataset_gen.jsonread import Json, as_number, as_obj, as_str

NO_ROLE = "none"
_ROLES = (*(str(role) for role in TableRole), NO_ROLE)


@dataclass(frozen=True)
class ColumnMeta:
    """Options from a column's `meta.dataset_gen`."""

    fakeit: str | None = None
    null_rate: float | None = None
    min: float | None = None
    max: float | None = None

    @property
    def generator(self) -> tuple[str | None, float | None, float | None]:
        """The options that choose the values."""
        return self.fakeit, self.min, self.max

    @property
    def is_tuned(self) -> bool:
        """Whether any option chooses the values."""
        return any(option is not None for option in self.generator)


@dataclass(frozen=True)
class TableMeta:
    """Options from a table's `meta.dataset_gen`: its role, and its base as `source.table`."""

    role: str | None = None
    base: str | None = None


def column_meta(node: Json, where: str) -> ColumnMeta:
    """Return the options of a column.

    Raises:
        ManifestError: If an option is unknown or has a bad value.
    """
    options = _options(node, where, {"fakeit", "null_rate", "min", "max"})
    fakeit = options.get("fakeit")
    null_rate = as_number(options.get("null_rate"), f"{where}.null_rate")
    if null_rate is not None and not 0 <= null_rate <= 1:
        msg = f"{where}: null_rate must be between 0 and 1"
        raise ManifestError(msg)
    return ColumnMeta(
        fakeit=as_str(fakeit, f"{where}.fakeit") if fakeit is not None else None,
        null_rate=null_rate,
        min=as_number(options.get("min"), f"{where}.min"),
        max=as_number(options.get("max"), f"{where}.max"),
    )


def table_meta(node: Json, where: str, key: str, tables: Collection[str]) -> TableMeta:
    """Return the options of the table `key`, whose base must be another one of `tables`.

    Raises:
        ManifestError: If an option is unknown or has a bad value.
    """
    options = _options(node, where, {"role", "base"})
    role, base = options.get("role"), options.get("base")
    if role is not None and role not in _ROLES:
        msg = f"{where}: unknown role {role!r}; use one of {', '.join(_ROLES)}"
        raise ManifestError(msg)
    if base is not None and role is not None and role not in DERIVED:
        msg = f"{where}: a table with the role {role} has no base"
        raise ManifestError(msg)
    if base is None:
        return TableMeta(role)
    if not isinstance(base, str) or base == key or base not in tables:
        msg = f"{where}: base {base!r} must be another table, as source_name.table_name"
        raise ManifestError(msg)
    return TableMeta(role, base)


def _options(node: Json, where: str, known: set[str]) -> Json:
    """Return `dataset_gen` from `config.meta`, or else from `meta`.

    Raises:
        ManifestError: If it has an option that is not `known`.
    """
    config = node.get("config")
    newer = None if config is None else as_obj(config, f"{where}.config").get("meta")
    merged = {
        **as_obj(node.get("meta", {}), where),
        **({} if newer is None else as_obj(newer, f"{where}.config.meta")),
    }
    raw = merged.get("dataset_gen")
    options: Json = {} if raw is None else as_obj(raw, f"{where}.meta.dataset_gen")
    unknown = set(options) - known
    if len(unknown) > 0:
        msg = f"{where}: unknown dataset_gen options {sorted(unknown)}"
        raise ManifestError(msg)
    return options
