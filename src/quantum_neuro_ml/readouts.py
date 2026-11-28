"""Classical readouts added for the confirmation study's declared comparator set.

They live in their own module so that pickled locked models resolve the same
import path whichever script loads them.
"""

from __future__ import annotations

import numpy as np
from sklearn.base import BaseEstimator, ClassifierMixin
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics.pairwise import laplacian_kernel
from sklearn.svm import SVC


class LaplacianSVC(ClassifierMixin, BaseEstimator):
    """SVM with k(x, x') = exp(-gamma * ||x - x'||_1) on the compressed coordinates."""

    def __init__(self, C: float = 1.0, gamma: float = 1.0):
        self.C = C
        self.gamma = gamma

    def fit(self, X, y):
        self.training_ = np.asarray(X, dtype=np.float64)
        self.n_features_in_ = self.training_.shape[1]
        kernel = laplacian_kernel(self.training_, gamma=self.gamma)
        self.model_ = SVC(kernel="precomputed", C=self.C, class_weight="balanced").fit(kernel, y)
        self.classes_ = self.model_.classes_
        return self

    def _kernel(self, X):
        return laplacian_kernel(np.asarray(X, dtype=np.float64), self.training_, gamma=self.gamma)

    def predict(self, X):
        return self.model_.predict(self._kernel(X))

    def decision_function(self, X):
        return self.model_.decision_function(self._kernel(X))


class ForestScore(RandomForestClassifier):
    """Random forest whose decision score is P(autism) - 0.5, so the locked threshold is 0."""

    def decision_function(self, X):
        return self.predict_proba(X)[:, 1] - 0.5
