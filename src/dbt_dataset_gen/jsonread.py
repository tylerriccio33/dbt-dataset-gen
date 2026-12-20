"""Reads values from parsed JSON, with an error that tells where one has the wrong type."""

from typing import cast

from dbt_dataset_gen.errors import ManifestError

type Json = dict[str, object]


def as_number(value: object, where: str) -> float | None:
    """Return the number, or None if it is missing.

    Raises:
        ManifestError: If the value is something else.
    """
    if value is None:
        return None
    if isinstance(value, bool) or not isinstance(value, int | float):
        msg = f"{where} must be a number"
        raise ManifestError(msg)
    return float(value)


def as_obj(value: object, where: str) -> Json:
    """Return the JSON object.

    Raises:
        ManifestError: If the value is something else.
    """
    if not isinstance(value, dict):
        msg = f"manifest: expected an object at {where}"
        raise ManifestError(msg)
    return {str(k): v for k, v in cast("dict[object, object]", value).items()}


def as_list(value: object, where: str) -> list[object]:
    """Return the JSON list.

    Raises:
        ManifestError: If the value is something else.
    """
    if not isinstance(value, list):
        msg = f"manifest: expected a list at {where}"
        raise ManifestError(msg)
    return list(cast("list[object]", value))


def as_str(value: object, where: str) -> str:
    """Return the string.

    Raises:
        ManifestError: If the value is something else.
    """
    if not isinstance(value, str):
        msg = f"manifest: expected a string at {where}"
        raise ManifestError(msg)
    return value


def get_str(node: Json, key: str) -> str:
    """Return the string at `key`."""
    return as_str(node.get(key), key)
