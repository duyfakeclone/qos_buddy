"""Baseline multiclass root-cause / anomaly classification models."""

import os
from typing import Any, Dict, List, Optional, Tuple, Union
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import LabelEncoder

from src.utils.logging import get_logger

logger = get_logger(__name__)


class RootCauseClassifier:
    """Supervised Multiclass Classifier for Root-Cause and Fault Category Prediction.

    Supports predicting the primary fault class among the 11 TelecomTS anomaly categories,
    ranking alternative explanations, and outputting calibrated class probabilities
    using a Balanced Random Forest baseline.
    """

    def __init__(
        self,
        n_estimators: int = 100,
        max_depth: Optional[int] = 12,
        random_state: int = 42,
    ):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.random_state = random_state
        self.label_encoder = LabelEncoder()
        self.model: Optional[RandomForestClassifier] = None
        self.feature_names_in_: List[str] = []
        self.classes_: List[str] = []

    def fit(self, X: pd.DataFrame, y: Union[List[str], np.ndarray]) -> "RootCauseClassifier":
        """Fit multiclass Balanced Random Forest classifier."""
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = list(X.columns)
            X_mat = X
        else:
            self.feature_names_in_ = [f"feat_{i}" for i in range(X.shape[1])]
            X_mat = pd.DataFrame(X, columns=self.feature_names_in_)

        y_encoded = self.label_encoder.fit_transform(y)
        self.classes_ = [str(c) for c in self.label_encoder.classes_]

        self.model = RandomForestClassifier(
            n_estimators=self.n_estimators,
            max_depth=self.max_depth,
            class_weight="balanced",
            random_state=self.random_state,
            n_jobs=-1,
        )
        self.model.fit(X_mat, y_encoded)
        return self

    def predict(self, X: pd.DataFrame) -> List[str]:
        """Predict the most probable fault category label."""
        if self.model is None:
            raise RuntimeError("Model is not fitted.")
        if isinstance(X, pd.DataFrame):
            X_mat = X[self.feature_names_in_]
        else:
            X_mat = pd.DataFrame(X, columns=self.feature_names_in_)

        y_pred_idx = self.model.predict(X_mat)
        return list(self.label_encoder.inverse_transform(y_pred_idx))

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Predict probability distributions across all candidate fault categories."""
        if self.model is None:
            raise RuntimeError("Model is not fitted.")
        if isinstance(X, pd.DataFrame):
            X_mat = X[self.feature_names_in_]
        else:
            X_mat = pd.DataFrame(X, columns=self.feature_names_in_)

        return self.model.predict_proba(X_mat)

    def predict_ranked_causes(
        self,
        X: pd.DataFrame,
        top_k: int = 3,
    ) -> List[List[Dict[str, Any]]]:
        """Return top-k ranked candidate root causes with probabilities for each sample.

        Args:
            X: Input features DataFrame.
            top_k: Number of candidate causes to return.

        Returns:
            List of sample rankings: [[{'cause': name, 'probability': p}, ...], ...]
        """
        probas = self.predict_proba(X)
        results = []
        k = min(top_k, len(self.classes_))

        for row in probas:
            top_indices = np.argsort(row)[::-1][:k]
            ranked = [
                {
                    "cause": self.classes_[idx],
                    "probability": float(row[idx]),
                }
                for idx in top_indices
            ]
            results.append(ranked)

        return results

    def save(self, filepath: str) -> None:
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump(self, filepath)

    @classmethod
    def load(cls, filepath: str) -> "RootCauseClassifier":
        return joblib.load(filepath)
