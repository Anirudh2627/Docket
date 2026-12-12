from __future__ import annotations

import pytest

from app.calibration.crossfit import (
    assign_folds,
    cross_fitted_probabilities,
    fit_temperature,
    temperature_nll,
)
from app.calibration.estimator import ReliabilityModel


def tiny_model(coef=2.0, intercept=0.0) -> ReliabilityModel:
    return ReliabilityModel(feature_names=["x"], coef=[coef], intercept=intercept)


def make_rows(n=20):
    rows, labels, docs = [], [], []
    for i in range(n):
        x = -1.0 + (2.0 * i / (n - 1))
        rows.append({"x": x})
        labels.append(1 if x > 0 else 0)
        docs.append(f"doc{i // 2}")  # 2 rows per document
    return rows, labels, docs


def test_fold_assignment_is_deterministic_and_clustered():
    docs = [f"doc{i // 2}" for i in range(20)]
    a = assign_folds(docs, n_folds=5, seed=7)
    b = assign_folds(docs, n_folds=5, seed=7)
    assert a.doc_to_fold == b.doc_to_fold
    # every document appears once, and belongs to a single fold
    assert set(a.doc_to_fold) == {f"doc{i}" for i in range(10)}
    assert sorted(sum(a.fold_documents.values(), [])) == sorted(a.doc_to_fold)
    assert all(len(v) == 2 for v in a.fold_documents.values())
    assert assign_folds(docs, n_folds=5, seed=8).doc_to_fold != a.doc_to_fold


def test_fold_assignment_rejects_impossible_setups():
    with pytest.raises(ValueError):
        assign_folds(["a", "b"], n_folds=1)
    with pytest.raises(ValueError):
        assign_folds(["a"], n_folds=5)


def test_fit_temperature_softens_overconfident_scores():
    # labels are balanced but logits are strongly positive -> overconfident
    logits = [4.0] * 20
    labels = [1] * 10 + [0] * 10
    t = fit_temperature(logits, labels)
    assert t > 1.0
    assert temperature_nll(logits, labels, t) < temperature_nll(logits, labels, 1.0)


def test_crossfit_does_not_use_held_out_labels():
    rows, labels, docs = make_rows(40)
    model = tiny_model()
    scores, info = cross_fitted_probabilities(
        model, rows, labels, docs, n_folds=5, seed=11
    )
    assert len(scores) == len(rows)
    assert info["n_folds"] == 5

    # Find one fold and permute ONLY its labels. Its own cross-fitted scores
    # depend solely on the other folds, so they must not change.
    fold = next(iter(info["folds"]))
    held_out_docs = set(assign_folds(docs, 5, 11).fold_documents[int(fold)])
    permuted = list(labels)
    idx = [i for i, d in enumerate(docs) if d in held_out_docs]
    for count, i in enumerate(idx):
        permuted[i] = (count + 1) % 2
    scores2, _ = cross_fitted_probabilities(
        model, rows, permuted, docs, n_folds=5, seed=11
    )
    for i in idx:
        assert scores2[i] == pytest.approx(scores[i])
    assert any(scores2[i] != pytest.approx(scores[i]) for i in range(len(rows))
               if i not in idx)


def test_crossfit_is_deterministic():
    rows, labels, docs = make_rows(30)
    a = cross_fitted_probabilities(tiny_model(), rows, labels, docs, seed=3)
    b = cross_fitted_probabilities(tiny_model(), rows, labels, docs, seed=3)
    assert a == b


def test_model_temperature_paths_agree():
    model = tiny_model()
    row = {"x": 0.3}
    model.temperature = 1.7
    assert model.score(row) == pytest.approx(model.score_with_temperature(row, 1.7))
    assert model.raw_logit(row) == pytest.approx(0.6)
