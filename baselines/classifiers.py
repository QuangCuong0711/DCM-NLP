"""Classifiers (Linear SVM, Naive Bayes, Logistic Regression) with dev-set hyperparameter tuning."""

from __future__ import annotations

import time
import warnings
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

import numpy as np
from scipy import sparse
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score
from sklearn.naive_bayes import GaussianNB, MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC


@dataclass
class ClassifierResult:
    """Best tuned model and tuning metadata for a (feature_method, classifier) run."""

    classifier_name: str
    estimator_variant: str
    best_params: Dict[str, Any]
    best_dev_score: float
    tune_metric: str
    model: Any
    tuning_history: List[Dict[str, Any]] = field(default_factory=list)
    train_time_sec: float = 0.0
    best_converged: bool = True


def _score_predictions(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    tune_metric: str,
    pos_label_idx: Optional[int],
) -> float:
    if tune_metric == "accuracy":
        return float(accuracy_score(y_true, y_pred))
    if tune_metric == "binary_f1" and pos_label_idx is not None and len(np.unique(y_true)) == 2:
        return float(f1_score(y_true, y_pred, pos_label=pos_label_idx, average="binary", zero_division=0))
    return float(f1_score(y_true, y_pred, average="macro", zero_division=0))


def _is_non_negative_matrix(X) -> bool:
    if sparse.issparse(X):
        return bool(X.nnz == 0 or X.data.min() >= 0.0)
    arr = np.asarray(X)
    return bool(arr.size == 0 or arr.min() >= 0.0)


def _build_candidates(
    classifier_name: str,
    is_sparse_input: bool,
    is_non_negative: bool,
    class_weight: Optional[str],
    seed: int,
    n_classes: int = 2,
    svm_max_iter: int = 50000,
) -> tuple[str, List[tuple[Dict[str, Any], Any]]]:
    cw = None if class_weight in (None, "none", "") else class_weight
    balanced = cw == "balanced"
    clf_key = classifier_name.strip().lower()

    if clf_key == "svm":
        # Exact C grid from ElSherief et al. (EMNLP 2021) Section 5.1
        c_grid = [0.1, 1.0, 10.0, 100.0, 1000.0]
        candidates = []
        for c in c_grid:
            est = LinearSVC(
                C=c,
                dual="auto",
                max_iter=svm_max_iter,
                class_weight=cw,
                random_state=seed,
            )
            if not is_sparse_input:
                model = Pipeline([("scaler", StandardScaler()), ("clf", est)])
            else:
                model = est
            candidates.append(({"C": c}, model))
        return "LinearSVC", candidates

    if clf_key == "nb":
        if is_non_negative:
            alpha_grid = [0.01, 0.1, 0.5, 1.0, 2.0]
            # "balanced" -> uniform class prior (NB has no class_weight argument)
            candidates = [
                ({"alpha": a}, MultinomialNB(alpha=a, fit_prior=not balanced))
                for a in alpha_grid
            ]
            return "MultinomialNB", candidates
        # Dense word embeddings (GloVe / Word2Vec) contain negative values
        vs_grid = [1e-9, 1e-7, 1e-5, 1e-3, 1e-1]
        priors = [1.0 / n_classes] * n_classes if balanced else None
        candidates = [
            ({"var_smoothing": vs}, GaussianNB(var_smoothing=vs, priors=priors))
            for vs in vs_grid
        ]
        return "GaussianNB", candidates

    if clf_key == "logreg":
        c_grid = [0.1, 1.0, 10.0, 100.0, 1000.0]
        candidates = []
        for c in c_grid:
            est = LogisticRegression(
                C=c,
                max_iter=2000,
                class_weight=cw,
                random_state=seed,
            )
            if not is_sparse_input:
                model = Pipeline([("scaler", StandardScaler()), ("clf", est)])
            else:
                model = est
            candidates.append(({"C": c}, model))
        return "LogisticRegression", candidates

    raise ValueError(
        f"Unknown classifier '{classifier_name}'. Supported: svm, nb, logreg."
    )


def tune_and_train_classifier(
    classifier_name: str,
    feature_method: str,
    X_train,
    y_train: np.ndarray,
    X_dev,
    y_dev: np.ndarray,
    class_weight: Optional[str] = None,
    tune_metric: str = "auto",
    pos_label_idx: Optional[int] = 1,
    seed: int = 42,
    svm_max_iter: int = 50000,
) -> ClassifierResult:
    """Grid-search hyperparameters on dev split and return the best fitted classifier."""
    t0 = time.perf_counter()
    is_sparse_input = sparse.issparse(X_train)
    is_non_neg = _is_non_negative_matrix(X_train)
    n_classes = int(len(np.unique(y_train)))

    # The paper reports P/R/F of the positive (implicit hate) class for the binary task,
    # so for binary problems select hyper-parameters by that F1 instead of macro-F1.
    if tune_metric == "auto":
        tune_metric = (
            "binary_f1" if (n_classes == 2 and pos_label_idx is not None) else "macro_f1"
        )

    variant, candidates = _build_candidates(
        classifier_name=classifier_name,
        is_sparse_input=is_sparse_input,
        is_non_negative=is_non_neg,
        class_weight=class_weight,
        seed=seed,
        n_classes=n_classes,
        svm_max_iter=svm_max_iter,
    )

    best_score = -1.0
    best_model = None
    best_params: Dict[str, Any] = {}
    best_converged = True
    history: List[Dict[str, Any]] = []

    for params, model in candidates:
        # Record (instead of silently losing) ConvergenceWarning for each candidate.
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always", ConvergenceWarning)
            model.fit(X_train, y_train)
        converged = not any(issubclass(w.category, ConvergenceWarning) for w in caught)
        dev_pred = model.predict(X_dev)
        score = _score_predictions(
            y_dev, dev_pred, tune_metric=tune_metric, pos_label_idx=pos_label_idx
        )
        history.append({"params": params, "dev_score": score, "converged": converged})
        if not converged:
            print(
                f"  [WARN] {feature_method}/{variant} {params}: did NOT converge "
                f"(dev {tune_metric}={score:.4f}); this score may be unreliable."
            )
        if score > best_score:
            best_score = score
            best_model = model
            best_params = params
            best_converged = converged

    if not best_converged:
        print(
            f"  [WARN] {feature_method}/{variant}: the SELECTED model {best_params} did not "
            f"converge. Increase svm_max_iter or scale/normalise the features."
        )

    elapsed = time.perf_counter() - t0
    return ClassifierResult(
        classifier_name=classifier_name.strip().lower(),
        estimator_variant=variant,
        best_params=best_params,
        best_dev_score=best_score,
        tune_metric=tune_metric,
        model=best_model,
        tuning_history=history,
        train_time_sec=elapsed,
        best_converged=best_converged,
    )