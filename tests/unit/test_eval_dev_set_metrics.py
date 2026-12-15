"""Regression tests for the Sprint 4 dev-set metric denominators.

Sprint 4 reported field accuracy over GT-present slots only while accepted
precision counted GT-null false positives. These tests pin the corrected
all-slot accuracy and the explicit denominators.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

SCRIPT = Path(__file__).resolve().parents[2] / "scripts" / "eval_dev_set.py"
spec = importlib.util.spec_from_file_location("eval_dev_set", SCRIPT)
assert spec and spec.loader
eval_dev_set = importlib.util.module_from_spec(spec)
spec.loader.exec_module(eval_dev_set)


def _field(gt, pred, match, status="validated", evidence_found=True):
    return {
        "ground_truth": gt,
        "predicted": pred,
        "match": match,
        "status": status,
        "evidence": {"evidence_found": evidence_found},
    }


def test_all_slot_accuracy_includes_gt_null_false_positives():
    results = [
        {
            "fields": {
                "total": _field("9.00", "9.00", True),
                "currency": _field(None, "MYR", "false_positive"),
                "supplier_name": _field(None, None, "not_printed", status="missing"),
            }
        }
    ]
    stats, overall = eval_dev_set.summarize_fields(results)
    assert stats["total"]["accuracy"] == 1.0
    assert stats["currency"]["accuracy"] == 0.0
    assert overall["gt_present_slots"] == 1
    assert overall["gt_absent_slots"] == 2
    assert overall["accuracy_all_slots"] == 0.667
    assert overall["accuracy_present_only"] == 1.0
    assert overall["precision"] == 0.5
    assert overall["precision_denominator"] == 2
    assert overall["recall"] == 1.0


def test_missing_field_rate_uses_gt_present_denominator():
    results = [
        {
            "fields": {
                "total": _field("9.00", None, False, status="missing"),
                "currency": _field(None, None, "not_printed", status="missing"),
            }
        },
        {
            "fields": {
                "total": _field("9.00", "9.00", True),
                "currency": _field(None, None, "not_printed", status="missing"),
            }
        },
    ]
    _, overall = eval_dev_set.summarize_fields(results)
    assert overall["gt_present_slots"] == 2
    assert overall["gt_absent_slots"] == 2
    assert overall["missing_predictions"] == 1
    # 1 correct + 2 correct-absent, divided by 4 annotated slots.
    assert overall["accuracy_all_slots"] == 0.75
    assert overall["accuracy_present_only"] == 0.5
    assert overall["precision"] == 0.5
