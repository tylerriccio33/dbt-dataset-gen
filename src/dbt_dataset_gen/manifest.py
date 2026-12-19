import json
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import cast

from dbt_dataset_gen.errors import DatasetGenWarning, ManifestError, UnsupportedTestWarning

SUPPORTED_SCHEMA = "https://schemas.getdbt.com/dbt/manifest/v12.json"
SUPPORTED_TESTS = frozenset({"not_null", "unique", "accepted_values", "relationships"})
_SOURCE_CALL = re.compile(r"""source\(\s*['"]([^'"]+)['"]\s*,\s*['"]([^'"]+)['"]\s*\)""")

type Json = dict[str, object]
type SourceIndex = Mapping[tuple[str, str], str]


@dataclass(frozen=True)
class Relationship:
    """A foreign key: the `to` text, its field and the parent id if the target is a source."""

    to: str
    field: str
    parent: str | None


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
class ColumnSpec:
    """What the tests, constraints and meta require of a column."""

    name: str
    data_type: str | None = None
    not_null: bool = False
    unique: bool = False
    primary_key: bool = False
    accepted_values: tuple[object, ...] | None = None
    relationship: Relationship | None = None
    checks: tuple[str, ...] = ()
    meta: ColumnMeta = field(default_factory=ColumnMeta)


@dataclass(frozen=True)
class SourceTable:
    """A dbt source table and the requirements on its columns."""

    unique_id: str
    source_name: str
    name: str
    schema: str
    identifier: str
    columns: tuple[ColumnSpec, ...]
    unique_sets: tuple[tuple[str, ...], ...] = ()
    checks: tuple[str, ...] = ()

    @property
    def key(self) -> str:
        """The `source_name.table_name` that users see."""
        return f"{self.source_name}.{self.name}"


def load_manifest(
    path: Path, source_paths: Sequence[str]
) -> tuple[list[SourceTable], list[DatasetGenWarning]]:
    """Read the manifest at `path`.

    Returns:
        The sources under `source_paths`, and a warning per unsupported test.

    Raises:
        ManifestError: If the file is unreadable or has another schema version.
    """
    try:
        raw: object = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError as exc:
        msg = f"manifest not found at {path}; run `dbt parse` first"
        raise ManifestError(msg) from exc
    except (OSError, ValueError) as exc:
        msg = f"cannot read manifest {path}: {exc}"
        raise ManifestError(msg) from exc
    manifest = _obj(raw, "manifest")
    version = _obj(manifest.get("metadata", {}), "metadata").get("dbt_schema_version")
    if version != SUPPORTED_SCHEMA:
        msg = f"unsupported manifest schema {version!r}; expected {SUPPORTED_SCHEMA} (dbt 1.8+)"
        raise ManifestError(msg)
    return parse_manifest(manifest, source_paths)


def parse_manifest(
    manifest: Json, source_paths: Sequence[str]
) -> tuple[list[SourceTable], list[DatasetGenWarning]]:
    """Collect the sources under `source_paths` with their tests and constraints.

    Returns:
        The sources, and a warning per unsupported test.

    Raises:
        ManifestError: If the manifest has the wrong shape or no source matches.
    """
    sources = {k: _obj(v, k) for k, v in _obj(manifest.get("sources"), "sources").items()}
    index = {(_str(s, "source_name"), _str(s, "name")): uid for uid, s in sources.items()}
    prefixes = [_normalize(p) for p in source_paths]
    selected = {
        uid: _Builder(uid, node, index)
        for uid, node in sources.items()
        if _under(_normalize(_str(node, "original_file_path")), prefixes)
    }
    if len(selected) == 0:
        found = sorted({_normalize(_str(s, "original_file_path")) for s in sources.values()})
        msg = f"no sources found under {list(source_paths)}; source files in manifest: {found}"
        raise ManifestError(msg)
    nodes = {uid: _obj(raw, uid) for uid, raw in _obj(manifest.get("nodes", {}), "nodes").items()}
    models = {uid: n for uid, n in nodes.items() if n.get("resource_type") == "model"}
    ctx = _Context(selected, index, sources, _Lineage(models), [])
    for uid, node in nodes.items():
        if node.get("resource_type") == "test":
            test = _read_test(uid, node, ctx)
            if test is not None:
                _apply_test(test, ctx)
    return [b.build() for b in selected.values()], ctx.warnings


def _normalize(path: str) -> str:
    # dbt on Windows writes original_file_path with backslashes.
    parts = [p for p in path.replace("\\", "/").split("/") if p not in {"", "."}]
    return "/".join(parts)


def _under(path: str, prefixes: Sequence[str]) -> bool:
    return any(p in {"", path} or path.startswith(f"{p}/") for p in prefixes)


def resolve_to(to: str, index: SourceIndex) -> str | None:
    """Return the id of the source that a `source(...)` call names, if the manifest has it."""
    match = _SOURCE_CALL.search(to)
    if match is None:
        return None
    return index.get((match.group(1), match.group(2)))


class _Builder:
    def __init__(self, uid: str, node: Json, index: SourceIndex) -> None:
        self.uid = uid
        self.node = node
        self.index = index
        self.columns: dict[str, ColumnSpec] = {}
        self.unique_sets: list[tuple[str, ...]] = []
        self.checks: list[str] = []
        for key, raw in _obj(node.get("columns", {}), f"{uid}.columns").items():
            col = _obj(raw, f"{uid}.columns.{key}")
            name = _str(col, "name")
            data_type = col.get("data_type")
            spec = self.column(name)
            self.columns[spec.name] = replace(
                spec,
                data_type=None
                if data_type in {None, ""}
                else _as_str(data_type, f"{name}.data_type"),
                meta=_meta(col, f"{uid}.{name}"),
            )
            for constraint in _list(col.get("constraints", []), f"{name}.constraints"):
                self.constrain([name], _obj(constraint, f"{name}.constraints"))
        for constraint in _list(node.get("constraints", []), f"{uid}.constraints"):
            table_constraint = _obj(constraint, f"{uid}.constraints")
            columns = _list(table_constraint.get("columns", []), f"{uid}.constraints.columns")
            self.constrain([_as_str(c, "constraint column") for c in columns], table_constraint)

    def column(self, name: str) -> ColumnSpec:
        for existing, spec in self.columns.items():
            if existing.lower() == name.lower():
                return spec
        self.columns[name] = ColumnSpec(name)
        return self.columns[name]

    def merge(self, spec: ColumnSpec) -> None:
        """Add the requirements in `spec` to the column with its name."""
        col = self.column(spec.name)
        self.columns[col.name] = replace(
            col,
            not_null=col.not_null or spec.not_null,
            unique=col.unique or spec.unique,
            primary_key=col.primary_key or spec.primary_key,
            accepted_values=(
                col.accepted_values if spec.accepted_values is None else spec.accepted_values
            ),
            relationship=col.relationship if spec.relationship is None else spec.relationship,
            checks=(*col.checks, *spec.checks),
        )

    def constrain(self, columns: list[str], constraint: Json) -> None:
        kind = constraint.get("type")
        if kind == "check":
            expression = _str(constraint, "expression")
            if len(columns) == 1:
                self.merge(ColumnSpec(columns[0], checks=(expression,)))
            else:
                self.checks.append(expression)
        elif kind in {"primary_key", "unique"} and len(columns) > 1:
            self.unique_set(columns)
            for name in columns:
                self.merge(ColumnSpec(name, not_null=kind == "primary_key"))
        elif kind == "foreign_key" and len(columns) == 1:
            to = _str(constraint, "to")
            to_columns = _list(constraint.get("to_columns", []), "to_columns")
            if len(to_columns) != 1:
                msg = f"{self.uid}: foreign_key needs exactly one to_column"
                raise ManifestError(msg)
            target = _as_str(to_columns[0], "to_columns")
            rel = Relationship(to, target, resolve_to(to, self.index))
            self.merge(ColumnSpec(columns[0], relationship=rel))
        elif kind in {"not_null", "unique", "primary_key"}:
            for name in columns:
                self.merge(
                    ColumnSpec(
                        name,
                        not_null=kind != "unique",
                        unique=kind != "not_null",
                        primary_key=kind == "primary_key",
                    )
                )

    def unique_set(self, columns: Sequence[str]) -> None:
        self.unique_sets.append(tuple(self.column(c).name for c in columns))

    def build(self) -> SourceTable:
        return SourceTable(
            unique_id=self.uid,
            source_name=_str(self.node, "source_name"),
            name=_str(self.node, "name"),
            schema=_str(self.node, "schema"),
            identifier=_str(self.node, "identifier"),
            columns=tuple(self.columns.values()),
            unique_sets=tuple(self.unique_sets),
            checks=tuple(self.checks),
        )


_FLAGS = re.IGNORECASE | re.MULTILINE
# A bare, qualified, CAST or :: column as the whole select expression.
_EXPRESSION = (
    r"(?:cast\(\s*(?:\w+\.)?(\w+)\s+as\s+[\w\s,()]*?\)"
    r"|(?:\w+\.)?(\w+)(?:::[\w\s,()]+?)?)"
)


def upstream_name(code: str, column: str) -> str | None:
    """Return the upstream column a model column passes through, or None for an expression."""
    col = rf'"?{re.escape(column)}"?'
    alias = re.search(
        rf"(?:^|,|\bselect\b)\s*{_EXPRESSION}\s+as\s+{col}\s*(?:,|$|\bfrom\b)", code, _FLAGS
    )
    if alias is not None:
        cast_column: str | None = alias.group(1)
        bare: str = alias.group(2) if cast_column is None else cast_column
        return bare
    if re.search(rf"(?<!\w)as\s+{col}(?!\w)", code, _FLAGS) is not None:
        return None
    return column


class _Lineage:
    """Traces model columns back to source columns through single-parent models."""

    def __init__(self, models: Mapping[str, Json]) -> None:
        self.models = models

    def _parent(self, uid: str) -> str | None:
        depends = _obj(self.models[uid].get("depends_on", {}), f"{uid}.depends_on")
        parents = _list(depends.get("nodes", []), f"{uid}.depends_on.nodes")
        return _as_str(parents[0], f"{uid}.depends_on") if len(parents) == 1 else None

    def root(self, uid: str) -> str | None:
        while uid in self.models:
            parent = self._parent(uid)
            if parent is None:
                return None
            uid = parent
        return uid if uid.startswith("source.") else None

    def trace(self, uid: str, column: str) -> tuple[str, str] | None:
        while uid in self.models:
            code = _as_str(self.models[uid].get("raw_code", ""), f"{uid}.raw_code")
            upstream = upstream_name(code, column)
            parent = self._parent(uid)
            if upstream is None or parent is None:
                return None
            uid, column = parent, upstream
        return (uid, column) if uid.startswith("source.") else None


@dataclass(frozen=True)
class _Context:
    selected: Mapping[str, _Builder]
    index: SourceIndex
    sources: Mapping[str, Json]
    lineage: _Lineage
    warnings: list[DatasetGenWarning]


@dataclass(frozen=True)
class _Test:
    """A dbt test whose `owner`, a source or a model, traces back to a selected `source`."""

    uid: str
    node: Json
    nodes: list[str]
    name: object
    namespace: object
    kwargs: Json
    parent: str | None
    owner: str
    source: str


def _read_test(uid: str, node: Json, ctx: _Context) -> _Test | None:
    """Return the test, or None if it does not cover a selected source."""
    depends = _obj(node.get("depends_on", {}), f"{uid}.depends_on")
    nodes = [_as_str(n, f"{uid}.depends_on") for n in _list(depends.get("nodes", []), uid)]
    metadata = node.get("test_metadata")
    meta: Json = {} if metadata is None else _obj(metadata, f"{uid}.test_metadata")
    kwargs = _obj(meta.get("kwargs", {}), f"{uid}.kwargs")
    to = kwargs.get("to")
    parent = resolve_to(to, ctx.index) if isinstance(to, str) else None
    owner = _owner(node, nodes, parent)
    source = None if owner is None else ctx.lineage.root(owner)
    if owner is None or source is None or source not in ctx.selected:
        return None
    return _Test(
        uid=uid,
        node=node,
        nodes=nodes,
        name=meta.get("name"),
        namespace=meta.get("namespace"),
        kwargs=kwargs,
        parent=parent,
        owner=owner,
        source=source,
    )


def _apply_test(test: _Test, ctx: _Context) -> None:
    if test.name == "unique_combination_of_columns" and test.namespace in {None, "dbt_utils"}:
        _apply_combination(test, ctx)
    elif test.name in SUPPORTED_TESTS and test.namespace in {None, "dbt"}:
        _apply_column_test(test, ctx)
    else:
        ctx.warnings.append(UnsupportedTestWarning(f"{test.uid}: this test is not guaranteed"))


def _apply_combination(test: _Test, ctx: _Context) -> None:
    where = f"{test.uid}.combination_of_columns"
    combination = _list(test.kwargs.get("combination_of_columns"), where)
    traced = [ctx.lineage.trace(test.owner, _as_str(c, where)) for c in combination]
    if any(t is None for t in traced):
        msg = f"{test.uid}: cannot trace columns to {test.source}"
        ctx.warnings.append(UnsupportedTestWarning(msg))
    else:
        ctx.selected[test.source].unique_set([t[1] for t in traced if t is not None])


def _apply_column_test(test: _Test, ctx: _Context) -> None:
    column = test.node.get("column_name")
    if column is None:
        column = test.kwargs.get("column_name")
    if not isinstance(column, str):
        ctx.warnings.append(UnsupportedTestWarning(f"{test.uid}: test has no column"))
        return
    traced = ctx.lineage.trace(test.owner, column)
    if traced is None:
        msg = (
            f"{test.uid}: {test.owner}.{column} is computed, not passed through from {test.source}"
        )
        ctx.warnings.append(UnsupportedTestWarning(msg))
        return
    if test.name == "relationships":
        spec = ColumnSpec(traced[1], relationship=_relationship(test, ctx))
    elif test.name == "accepted_values":
        values = _list(test.kwargs.get("values"), f"{test.uid}.values")
        spec = ColumnSpec(traced[1], accepted_values=tuple(values))
    else:
        spec = ColumnSpec(traced[1], not_null=test.name == "not_null", unique=test.name == "unique")
    ctx.selected[test.source].merge(spec)


def _relationship(test: _Test, ctx: _Context) -> Relationship:
    """Return the test's relationship, with a model's field traced back to a source column."""
    to, field = _str(test.kwargs, "to"), _str(test.kwargs, "field")
    if test.parent is not None:
        return Relationship(to, field, test.parent)
    models = [n for n in test.nodes if n in ctx.lineage.models and n != test.owner]
    if len(models) == 0 and test.owner in ctx.lineage.models:
        models = [test.owner]
    traced = ctx.lineage.trace(models[0], field) if len(models) == 1 else None
    if traced is None:
        return Relationship(to, field, None)
    source = ctx.sources[traced[0]]
    return Relationship(
        f"source('{_str(source, 'source_name')}', '{_str(source, 'name')}')", traced[1], traced[0]
    )


def _owner(node: Json, nodes: list[str], parent: str | None) -> str | None:
    # dbt leaves attached_node null for source tests, so the owner is the depended-on
    # source that is not the relationship's parent.
    attached = node.get("attached_node")
    if isinstance(attached, str):
        return attached
    sources = [n for n in nodes if n.startswith("source.")]
    candidates = [n for n in sources if n != parent]
    if len(candidates) == 1:
        return candidates[0]
    return parent if candidates == [] and parent in sources else None


def _meta(col: Json, where: str) -> ColumnMeta:
    merged = {**_obj(col.get("meta", {}), where), **_config_meta(col, where)}
    raw = merged.get("dataset_gen")
    if raw is None:
        return ColumnMeta()
    options = _obj(raw, f"{where}.meta.dataset_gen")
    unknown = set(options) - {"fakeit", "null_rate", "min", "max"}
    if len(unknown) > 0:
        msg = f"{where}: unknown dataset_gen options {sorted(unknown)}"
        raise ManifestError(msg)
    fakeit = options.get("fakeit")
    null_rate = _number(options.get("null_rate"), f"{where}.null_rate")
    if null_rate is not None and not 0 <= null_rate <= 1:
        msg = f"{where}: null_rate must be between 0 and 1"
        raise ManifestError(msg)
    return ColumnMeta(
        fakeit=_as_str(fakeit, f"{where}.fakeit") if fakeit is not None else None,
        null_rate=null_rate,
        min=_number(options.get("min"), f"{where}.min"),
        max=_number(options.get("max"), f"{where}.max"),
    )


def _config_meta(col: Json, where: str) -> Json:
    config = col.get("config")
    meta = None if config is None else _obj(config, f"{where}.config").get("meta")
    return {} if meta is None else _obj(meta, f"{where}.config.meta")


def _number(value: object, where: str) -> float | None:
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int | float):
        msg = f"{where} must be a number"
        raise ManifestError(msg)
    return float(value)


def _obj(value: object, where: str) -> Json:
    if not isinstance(value, dict):
        msg = f"manifest: expected an object at {where}"
        raise ManifestError(msg)
    return {str(k): v for k, v in cast("dict[object, object]", value).items()}


def _list(value: object, where: str) -> list[object]:
    if not isinstance(value, list):
        msg = f"manifest: expected a list at {where}"
        raise ManifestError(msg)
    return list(cast("list[object]", value))


def _as_str(value: object, where: str) -> str:
    if not isinstance(value, str):
        msg = f"manifest: expected a string at {where}"
        raise ManifestError(msg)
    return value


def _str(node: Json, key: str) -> str:
    return _as_str(node.get(key), key)
