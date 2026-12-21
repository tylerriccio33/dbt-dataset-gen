"""Ids with words in front, like `orig_txn_id` or `parent_acct_id`, hold the ids of another column.

Such an id refers to the home of the longest id that its name ends in. So `ship_to_addr_id`
holds ids of `addr_id`, whatever the words in front. Known words for the part that the other
row plays, like `parent` or `by`, only make the report clearer.
"""

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass, replace

from dbt_dataset_gen.inference.vocabulary import PAIRED_ROLES, ROLE_WORDS

type Ref = tuple[str, str]
"""A table id and a column name."""

# Parts that another row of the same table can play, so `parent_id` refers to the bare `id`.
_SAME_KIND = frozenset({
    "a parent", "the original one", "the one before", "the one after", "a related one",
})  # fmt: skip
_BARE = 2


@dataclass(frozen=True)
class Reference:
    """An id whose values are ids of its `home`, as its last words say.

    The words in front, `prefix`, say which part the other row plays. `role` is the first of them
    that is a known word for a part. The column differs in every row from the column
    `partner`, as `to_acct_id` differs from `from_acct_id`. `obstacle` says why the column keeps
    its usual values instead.
    """

    column: Ref
    home: Ref
    prefix: tuple[str, ...]
    role: str | None
    partner: str | None = None
    obstacle: str | None = None

    @property
    def is_self(self) -> bool:
        """Whether the column refers to another row of its own table."""
        return self.column[0] == self.home[0]

    @property
    def part(self) -> str:
        """What the words in front say about the other row, as the report says it."""
        if self.role is None:
            return f"{' '.join(self.prefix)} is no known word for a part, which is a guess"
        return f"{self.role} marks {ROLE_WORDS[self.role]}"


def find_references(
    names: Mapping[Ref, str],
    homes: Mapping[str, Sequence[Ref]],
    owned: Collection[Ref],
    named: Collection[Ref],
) -> dict[Ref, Reference]:
    """Return the ids that refer to the home of a shorter id, by the meanings in `names`.

    `homes` ranks the columns of each meaning, and the `owned` ids identify the rows of their
    table. An id that names its own table, one of `named`, or whose meaning has a home elsewhere,
    refers to nothing.
    """
    tables: dict[str, dict[str, str]] = {}
    for (uid, column), meaning in names.items():
        tables.setdefault(uid, {})[meaning] = column
    found: dict[Ref, Reference] = {}
    for ref, meaning in names.items():
        words = tuple(meaning.split("_"))
        home = homes[meaning][0]
        if ref in named or len(words) < _BARE or words[-1] != "id":
            continue
        if home in owned and home[0] != ref[0]:
            continue
        reference = _suffixed(ref, words, homes, owned)
        reference = _bare(ref, words, tables, owned) if reference is None else reference
        if reference is not None:
            found[ref] = reference
    return _paired(found)


def _suffixed(
    ref: Ref, words: tuple[str, ...], homes: Mapping[str, Sequence[Ref]], owned: Collection[Ref]
) -> Reference | None:
    """Return the reference to the home of the longest id that the name ends in, if any."""
    for start in range(1, len(words) - 1):
        namesakes = homes.get("_".join(words[start:]), ())
        if len(namesakes) > 0 and namesakes[0] in owned:
            prefix = words[:start]
            return Reference(ref, namesakes[0], prefix, _role(prefix))
    return None


def _bare(
    ref: Ref,
    words: tuple[str, ...],
    tables: Mapping[str, Mapping[str, str]],
    owned: Collection[Ref],
) -> Reference | None:
    """Return the reference of `parent_id` to the bare `id` of its own table, if it owns one."""
    uid = ref[0]
    column = tables[uid].get("id")
    is_kin = len(words) == _BARE and ROLE_WORDS.get(words[0]) in _SAME_KIND
    if column is None or not is_kin or (uid, column) not in owned:
        return None
    return Reference(ref, (uid, column), words[:1], words[0])


def _role(prefix: Sequence[str]) -> str | None:
    return next((w for w in prefix if w in ROLE_WORDS), None)


def _paired(found: Mapping[Ref, Reference]) -> dict[Ref, Reference]:
    """Return the references, each second of a pair like `from` and `to` with its partner."""
    paired = dict(found)
    for first in found.values():
        for second in found.values():
            same = first.column[0] == second.column[0] and first.home == second.home
            if same and (first.role, second.role) in PAIRED_ROLES:
                paired[second.column] = replace(second, partner=first.column[1])
    return paired
