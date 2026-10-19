"""Evaluation harness: metrics, comparison policies, experiment runner."""

from app.evaluation.metrics import (
    DocumentComparison,
    FieldComparison,
    FieldOutcome,
    MissReason,
    aggregate,
    compare_document,
    compare_field,
)
from app.evaluation.normalizers import ComparisonPolicy, EvalNormalization
from app.evaluation.runner import EvaluationResult, PredictionInput, evaluate_pairs

__all__ = [
    "ComparisonPolicy",
    "DocumentComparison",
    "EvalNormalization",
    "EvaluationResult",
    "FieldComparison",
    "FieldOutcome",
    "MissReason",
    "PredictionInput",
    "aggregate",
    "compare_document",
    "compare_field",
    "evaluate_pairs",
]
