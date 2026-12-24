"""Unit tests for evidence and selective-automation metrics."""

from __future__ import annotations

from app.evaluation.evidence_metrics import (
    DocEval,
    FieldEval,
    _ordered_produced,
    risk_coverage_curve,
    summarize_evidence,
    summarize_selective,
)


def _f(
    name,
    outcome,
    *,
    status="validated",
    has_value=True,
    evidence=True,
    issues=(),
    gt_present=True,
    accepted=False,
    source_type="ocr_assisted_vlm",
):
    return FieldEval(
        field=name,
        outcome=outcome,
        pred_status=status,
        pred_has_value=has_value,
        evidence_found=evidence,
        source_type=source_type,
        issue_codes=tuple(issues),
        gt_present=gt_present,
        accepted=accepted,
        routing_decision="approve" if accepted else "review",
    )


def _docs():
    return [
        DocEval(
            document_id="d1",
            pipeline_status="completed",
            exact_match=False,
            routing_decision="human_review",
            fields={
                "total": _f("total", "correct", accepted=True),
                "subtotal": _f(
                    "subtotal",
                    "incorrect",
                    evidence=False,
                    accepted=True,
                ),
                "tax": _f(
                    "tax",
                    "incorrect",
                    status="needs_review",
                    evidence=False,
                ),
                "currency": _f(
                    "currency",
                    "gt_unparseable",
                    evidence=True,
                    accepted=True,
                ),
            },
        )
    ]


def test_evidence_rates_use_checked_and_produced_denominators():
    ev = summarize_evidence(_docs())
    assert ev["produced_fields"] == 4
    assert ev["evidence_checked_fields"] == 4
    assert ev["evidence_grounded_fields"] == 2
    assert ev["evidence_unsupported_fields"] == 2
    assert ev["evidence_match_rate"] == 0.5
    assert ev["unsupported_prediction_rate"] == 0.5


def test_selective_precision_excludes_unscoreable_gt():
    sel = summarize_selective(_docs())
    assert sel["accepted_fields"] == 2  # total + subtotal; GT-unparseable excluded
    assert sel["accepted_unscoreable_fields"] == 1
    assert sel["accepted_correct_fields"] == 1
    assert sel["accepted_field_precision"] == 0.5
    assert sel["accepted_field_error_rate"] == 0.5
    assert sel["unsupported_accepted_field_rate"] == 0.5
    assert sel["field_automation_coverage_of_produced"] == 0.5


def test_risk_coverage_is_monotonic_in_coverage():
    curve = risk_coverage_curve(_docs())
    coverages = [p["coverage"] for p in curve["points"]]
    assert coverages == sorted(coverages)
    assert curve["points"][-1]["coverage"] == 1.0
    assert curve["points"][-1]["risk"] == 0.5


def _keys(docs):
    return [(doc_id, f.field) for doc_id, f in _ordered_produced(docs)]


def _serving_signature(doc_id, f):
    return (
        doc_id,
        f.field,
        f.pred_status,
        f.pred_has_value,
        f.evidence_found,
        f.source_type,
        f.issue_codes,
        f.accepted,
        f.routing_decision,
    )


def test_risk_coverage_ordering_ignores_outcomes_and_gt_present():
    def docs_for(outcomes, gt_flags):
        return [
            DocEval(
                "doc-b",
                "completed",
                False,
                fields={
                    "total": _f(
                        "total", outcomes["b_total"], gt_present=gt_flags["b"]
                    ),
                    "subtotal": _f(
                        "subtotal", outcomes["b_subtotal"], gt_present=gt_flags["b"]
                    ),
                },
            ),
            DocEval(
                "doc-a",
                "completed",
                False,
                fields={
                    "total": _f(
                        "total", outcomes["a_total"], gt_present=gt_flags["a"]
                    ),
                    "subtotal": _f(
                        "subtotal", outcomes["a_subtotal"], gt_present=gt_flags["a"]
                    ),
                },
            ),
        ]

    first = docs_for(
        {
            "a_total": "correct",
            "a_subtotal": "correct",
            "b_total": "incorrect",
            "b_subtotal": "incorrect",
        },
        {"a": True, "b": True},
    )
    second = docs_for(
        {
            "a_total": "incorrect",
            "a_subtotal": "false_positive",
            "b_total": "correct",
            "b_subtotal": "correct",
        },
        {"a": False, "b": False},
    )
    expected = [
        ("doc-a", "subtotal"),
        ("doc-b", "subtotal"),
        ("doc-a", "total"),
        ("doc-b", "total"),
    ]
    assert _keys(first) == expected
    assert _keys(second) == expected
    assert _keys(list(reversed(first))) == expected


def test_risk_coverage_ordering_does_not_depend_on_skipped_outcome():
    def docs_for(total_outcome):
        return [
            DocEval(
                "doc-b",
                "completed",
                False,
                fields={
                    "total": _f(
                        "total",
                        total_outcome,
                        gt_present=total_outcome != "skipped",
                    ),
                    "subtotal": _f("subtotal", "correct"),
                },
            ),
            DocEval(
                "doc-a",
                "completed",
                False,
                fields={
                    "total": _f("total", "incorrect"),
                    "subtotal": _f("subtotal", "correct"),
                },
            ),
        ]

    skipped = docs_for("skipped")
    correct = docs_for("correct")
    expected = [
        ("doc-a", "subtotal"),
        ("doc-b", "subtotal"),
        ("doc-a", "total"),
        ("doc-b", "total"),
    ]
    assert _keys(skipped) == expected
    assert _keys(correct) == expected
    assert risk_coverage_curve(skipped)["produced_fields"] == 4


def test_duplicate_document_id_and_field_order_uses_serving_time_key():
    def docs_for(order):
        vlm = DocEval(
            "dup",
            "completed",
            False,
            fields={
                "total": _f("total", "incorrect", source_type="vlm")
            },
        )
        ocr = DocEval(
            "dup",
            "completed",
            False,
            fields={
                "total": _f(
                    "total", "correct", source_type="ocr_assisted_vlm"
                )
            },
        )
        return [vlm, ocr] if order else [ocr, vlm]

    forward = [_serving_signature(d, f) for d, f in _ordered_produced(docs_for(True))]
    reverse = [_serving_signature(d, f) for d, f in _ordered_produced(docs_for(False))]
    assert forward == reverse
    assert [sig[5] for sig in forward] == ["ocr_assisted_vlm", "vlm"]


def test_truly_identical_serving_time_records_are_indistinguishable():
    # These records differ only in ground-truth outcome. Their serving-time
    # signatures are identical, so their relative order cannot affect the
    # serving-time ordering.
    def docs_for(first_outcome, second_outcome):
        first = DocEval(
            "dup",
            "completed",
            False,
            fields={
                "total": _f("total", first_outcome, source_type="vlm")
            },
        )
        second = DocEval(
            "dup",
            "completed",
            False,
            fields={
                "total": _f("total", second_outcome, source_type="vlm")
            },
        )
        return first, second

    first, second = docs_for("correct", "incorrect")
    forward = [
        _serving_signature(d, f) for d, f in _ordered_produced([first, second])
    ]
    reverse = [
        _serving_signature(d, f) for d, f in _ordered_produced([second, first])
    ]
    assert forward == reverse
    assert len(forward) == 2
