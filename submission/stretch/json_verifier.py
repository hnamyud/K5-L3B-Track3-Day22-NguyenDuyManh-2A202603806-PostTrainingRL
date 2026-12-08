"""Bonus S3: Strict JSON verifier for `net_quantity` outputs."""

import json
import re

_CANONICAL_INT_RE = re.compile(r"0|-?[1-9][0-9]*", re.ASCII)


def _no_duplicate_keys(pairs: list[tuple[str, object]]) -> dict[str, object]:
    obj: dict[str, object] = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f"Duplicate JSON key: {key!r}")
        obj[key] = value
    return obj


def _reject_constant(token: str):
    raise ValueError(f"Non-standard JSON constant: {token!r}")


def parse_net_quantity_json(text: str) -> int | None:
    """Parse a JSON object containing only integer field `net_quantity`.

    Rejects duplicate keys, booleans, floats, strings, nulls, extra keys,
    non-object JSON, and non-standard constants (NaN/Infinity).
    """
    if not isinstance(text, str):
        return None
    try:
        data = json.loads(
            text,
            object_pairs_hook=_no_duplicate_keys,
            parse_constant=_reject_constant,
        )
    except (ValueError, TypeError):
        return None

    if not isinstance(data, dict) or set(data.keys()) != {"net_quantity"}:
        return None

    value = data["net_quantity"]
    if type(value) is not int:
        return None
    return value


def verify_json_net_quantity(text: str, answer: str, truncated: bool = False) -> float:
    """Return 1.0 iff `text` is valid JSON with exact `net_quantity == int(answer)` and not truncated."""
    if not isinstance(text, str) or not isinstance(answer, str) or not isinstance(truncated, bool):
        return 0.0
    if truncated:
        return 0.0
    if _CANONICAL_INT_RE.fullmatch(answer) is None:
        return 0.0
    parsed = parse_net_quantity_json(text)
    if parsed is None:
        return 0.0
    return 1.0 if str(parsed) == answer else 0.0
