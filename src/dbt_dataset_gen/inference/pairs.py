"""Finds the code that a column like `acct_typ_desc` describes."""

from collections.abc import Iterable, Mapping

from dbt_dataset_gen.inference.code_values import KNOWN_CODES
from dbt_dataset_gen.inference.codes import key_stem, label_stem
from dbt_dataset_gen.inference.markers import LIST_WORDS


def pair_labels(meanings: Mapping[str, str], listed: Iterable[str]) -> dict[str, str]:
    """Return the code column for each column of a table that describes one.

    `meanings` gives what each column holds. An id counts as a code only if it is `listed`:
    the key of a lookup.
    """
    ids = set(listed)
    codes: dict[str, str] = {}
    for name, meaning in meanings.items():
        stem = key_stem(meaning)
        if stem is not None and len(stem) > 0 and (meaning.endswith("_code") or name in ids):
            _ = codes.setdefault(stem, name)
    for name, meaning in meanings.items():
        if meaning in KNOWN_CODES or meaning.rsplit("_", maxsplit=1)[-1] in LIST_WORDS:
            _ = codes.setdefault(meaning, name)
    pairs: dict[str, str] = {}
    for name, meaning in meanings.items():
        stem = label_stem(meaning)
        if stem is None or len(stem) == 0:
            continue
        # `typ_desc` describes `acct_typ_cd` if that is the only type.
        longer = [c for s, c in codes.items() if s.endswith(f"_{stem}")]
        code = codes.get(stem, longer[0] if len(longer) == 1 else None)
        if code is not None:
            pairs[name] = code
    return pairs
