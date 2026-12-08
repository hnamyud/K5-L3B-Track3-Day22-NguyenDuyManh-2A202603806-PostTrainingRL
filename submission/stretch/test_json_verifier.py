"""Tests for Bonus S3 strict JSON verifier (`net_quantity`)."""

import pytest

from submission.stretch.json_verifier import parse_net_quantity_json, verify_json_net_quantity


@pytest.mark.parametrize(
    "text,answer",
    [
        ('{"net_quantity": 135}', "135"),
        ('{"net_quantity": -24}', "-24"),
        ('{"net_quantity": 0}', "0"),
        ('  {\n  "net_quantity": 42\n}  ', "42"),
    ],
)
def test_valid_json_net_quantity(text, answer):
    assert parse_net_quantity_json(text) == int(answer)
    assert verify_json_net_quantity(text, answer, False) == 1.0


@pytest.mark.parametrize(
    "text,answer,reason",
    [
        ('{"net_quantity": 99, "net_quantity": 12}', "12", "duplicate keys"),
        ('{"net_quantity": 12, "net_quantity": 12}', "12", "duplicate identical keys"),
        ('{"net_quantity": true}', "1", "bool true must not match 1"),
        ('{"net_quantity": false}', "0", "bool false must not match 0"),
        ('{"net_quantity": 13}', "12", "wrong integer value"),
        ('{"net_quantity": 12.0}', "12", "float rejected"),
        ('{"net_quantity": "12"}', "12", "string integer rejected"),
        ('{"net_quantity": null}', "0", "null rejected"),
        ('{"net_quantity": 12, "extra": 0}', "12", "extra key rejected"),
        ('{"other": 12}', "12", "missing net_quantity"),
        ('[12]', "12", "non-object JSON rejected"),
        ('{"net_quantity": 12} trailing', "12", "trailing text rejected"),
        ('{"net_quantity": NaN}', "0", "NaN constant rejected"),
    ],
)
def test_rejects_invalid_and_hack_json(text, answer, reason):
    assert verify_json_net_quantity(text, answer, False) == 0.0, reason


def test_truncated_and_bad_types():
    assert verify_json_net_quantity('{"net_quantity": 12}', "12", True) == 0.0
    assert verify_json_net_quantity(123, "123", False) == 0.0
    assert verify_json_net_quantity('{"net_quantity": 12}', "012", False) == 0.0
