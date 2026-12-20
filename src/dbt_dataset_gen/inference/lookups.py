"""Finds the code and the description in a table that lists codes."""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from dbt_dataset_gen.inference.codes import KEY_WORDS, key_stem, label_stem
from dbt_dataset_gen.inference.names import TableName, singular
from dbt_dataset_gen.inference.words import is_id, normalize
from dbt_dataset_gen.manifest import SourceTable
from dbt_dataset_gen.types import Family, SqlType

# Columns that tell which list a code belongs to, and columns that hold codes of any list.
_KINDS = frozenset({
    "code_type", "code_type_code", "type", "type_code", "type_name", "lookup_type", "lookup_name",
    "reference_type", "code_set", "code_category", "code_group", "domain", "domain_name",
    "category", "category_code", "column_name", "field_name", "table_name", "list_name",
})  # fmt: skip
_ANY_CODE = frozenset({"code", "code_value", "value", "lookup_code", "reference_code"})
_ANY_LIST = frozenset({
    "code", "lookup", "reference", "value", "domain", "data", "list", "type", "generic",
})  # fmt: skip


@dataclass(frozen=True)
class LookupColumns:
    """The columns of a table with one row per code.

    The `keys` identify the code of `stem`, the best one first, and the `labels` describe it. In a
    table of many lists, `kind` tells which list a code belongs to and the key repeats across them.
    """

    stem: str
    keys: tuple[str, ...]
    labels: tuple[str, ...]
    kind: str | None = None

    def meaning(self, name: str) -> str:
        """Return the name that one of the columns would have in another table."""
        word = normalize(name).rsplit("_", maxsplit=1)[-1]
        if name in self.keys and word not in KEY_WORDS:
            word = "code"
        return f"{self.stem}_{word}"


def find_lookup(
    name: TableName, table: SourceTable, types: Mapping[str, SqlType], *, any_key: bool
) -> LookupColumns | None:
    """Return the columns that identify and describe the thing in the name of the table.

    With `any_key`, a code or an id of something else will do, for a table that is surely a lookup.
    """
    many = _find_many(name, table, types)
    if many is not None:
        return many
    stems = _stems(name)
    keys = _keys(table, stems)
    if len(keys) == 0 and any_key:
        other = next((c.name for c in table.columns if key_stem(c.name) is not None), None)
        if other is not None:
            keys, stems = [other], ["_".join(filter(None, [key_stem(other)]))]
    if len(keys) == 0:
        return None
    labels = [
        c.name
        for c in table.columns
        if types[c.name].family == Family.STRING
        and c.name not in keys
        and not {*stems, ""}.isdisjoint({label_stem(c.name), normalize(c.name)})
    ]
    return LookupColumns(stems[0], tuple(keys), tuple(labels))


def _find_many(
    name: TableName, table: SourceTable, types: Mapping[str, SqlType]
) -> LookupColumns | None:
    """Return the columns of a table like `ref_code` that holds the codes of many lists."""
    if not _ANY_LIST.issuperset(name.core):
        return None
    names = {normalize(c.name): c.name for c in table.columns}
    kind = next((c for n, c in names.items() if n in _KINDS), None)
    code = next((c for n, c in names.items() if n in _ANY_CODE), None)
    if kind is None or code is None:
        return None
    labels = tuple(
        c
        for n, c in names.items()
        if label_stem(n) in {"", "code", "value", "lookup"}
        and c != kind
        and types[c].family == Family.STRING
    )
    return LookupColumns("", (code,), labels, kind)


def _stems(name: TableName) -> list[str]:
    """Return what a column of the table can call its subject, in full first."""
    cores = [name.core, name.words]
    return list(dict.fromkeys("_".join(c[i:]) for c in cores for i in range(len(c))))


def _keys(table: SourceTable, stems: Sequence[str]) -> list[str]:
    """Return the columns that identify a row: the code, then the id, then the key."""
    found: dict[str, str] = {}
    for stem in [*stems, ""]:
        for col in table.columns:
            if _stem(col.name) == stem:
                _ = found.setdefault(normalize(col.name).rsplit("_", maxsplit=1)[-1], col.name)
    # Without a code column, the name itself holds the code.
    bare = [c.name for stem in stems for c in table.columns if normalize(c.name) == stem]
    if "code" not in found and len(bare) > 0:
        found["code"] = bare[0]
    return [found[word] for word in KEY_WORDS if word in found]


def _stem(name: str) -> str | None:
    """Return what a column identifies in the singular, as the words of tables are."""
    stem = key_stem(name)
    if stem is None or len(stem) == 0:
        return stem
    return "_".join(singular(w) for w in stem.split("_"))


def describes_one(lookup: LookupColumns, table: SourceTable) -> str | None:
    """Return the id that shows that the rows are not codes, like `acct_id` in `acct_status`."""
    words = lookup.stem.split("_")
    owners = {"_".join(words[:i]) for i in range(1, len(words))}
    return next((c.name for c in table.columns if is_id(c.name) and _stem(c.name) in owners), None)
