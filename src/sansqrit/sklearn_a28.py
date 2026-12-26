"""Trained circuits as scikit-learn estimators, for pipelines, cross-validation and parameter searches.

Importing this module requires scikit-learn (``pip install sansqrit[sklearn]``). Kernels need no estimator here: a ``FidelityKernel`` is
accepted by ``sklearn.svm.SVC(kernel=...)`` as it is.
"""
from __future__ import annotations

import math

import numpy as np

from .errors import FeatureNotAvailableError
from .learn_a24 import reuploading
from .study_a28 import circuit_net

try:
    from sklearn.base import BaseEstimator, ClassifierMixin, RegressorMixin
    from sklearn.utils import check_random_state
    from sklearn.utils.multiclass import check_classification_targets, type_of_target
    from sklearn.utils.validation import check_is_fitted, validate_data
except ImportError as exc:  # pragma: no cover - exercised only without scikit-learn
    raise FeatureNotAvailableError("The estimators need scikit-learn 1.6 or later. Install with: pip install sansqrit[sklearn]") from exc


class _Circuit(BaseEstimator):
    def __init__(self, qubits=3, layers=2, steps=150, rate=0.05, decay=0.0, random_state=None):
        self.qubits = qubits
        self.layers = layers
        self.steps = steps
        self.rate = rate
        self.decay = decay
        self.random_state = random_state

    def _train(self, x, y, task):
        # Centre and scale come from the rows given to fit, so a pipeline or cross-validation never leaks test rows.
        self.center_, spread = x.mean(0), x.std(0)
        self.spread_ = np.where(spread > 10 * np.finfo(float).eps * np.abs(self.center_), spread, 1.0)
        self.model_ = reuploading(x.shape[1], qubits=self.qubits, layers=self.layers)
        seed = int(check_random_state(self.random_state).randint(1 << 31, dtype=np.int64))
        f = circuit_net(self.model_, readout=range(self.qubits)).fit(task=task, steps=self.steps, rate=self.rate, decay=self.decay)(self._scaled(x), y, seed)
        self.weights_, self.losses_, self.n_iter_ = f.parameters, f.losses, self.steps
        return self

    def _scaled(self, x):
        return np.clip((x - self.center_) / self.spread_, -1e6, 1e6)

    def _output(self, x):
        check_is_fitted(self)
        x = validate_data(self, x, reset=False, dtype=float)
        return circuit_net(self.model_, readout=range(self.model_.n_qubits)).predictor(self.weights_, "regression")(self._scaled(x))


class QuantumClassifier(ClassifierMixin, _Circuit):
    """Two classes. For more, wrap it in ``sklearn.multiclass.OneVsRestClassifier``."""

    def __sklearn_tags__(self):
        tags = super().__sklearn_tags__()
        tags.classifier_tags.multi_class = False
        return tags

    def fit(self, X, y):
        X, y = validate_data(self, X, y, dtype=float, ensure_min_samples=2)
        check_classification_targets(y)
        if type_of_target(y, input_name="y") != "binary":
            raise ValueError(f"Only binary classification is supported. The type of the target is {type_of_target(y)}.")
        self.classes_, label = np.unique(y, return_inverse=True)
        if len(self.classes_) < 2:
            raise ValueError("Classifier can't train when only one class is present.")
        return self._train(X, label.astype(float), "classification")

    def decision_function(self, X):
        return self._output(X)

    def predict_proba(self, X):
        p = 0.5 * (1 + np.tanh(self._output(X) / 2))
        return np.column_stack([1 - p, p])

    def predict(self, X):
        out = self._output(X)  # first, because it also checks that fit was called
        return self.classes_[(out > 0).astype(int)]


class QuantumRegressor(RegressorMixin, _Circuit):
    """Least squares on one target."""

    def fit(self, X, y):
        X, y = validate_data(self, X, y, dtype=float, y_numeric=True, ensure_min_samples=2)
        self.offset_, self.scale_ = float(y.mean()), float(y.std()) or 1.0
        if not math.isfinite(self.scale_):
            raise ValueError("the spread of y is not finite")
        return self._train(X, (y - self.offset_) / self.scale_, "regression")

    def predict(self, X):
        return self._output(X) * self.scale_ + self.offset_


__all__ = ["QuantumClassifier", "QuantumRegressor"]
