"""Baseline anomaly detection models for TelecomTS KPI time-series."""

import os
from typing import Any, Dict, List, Optional, Union
import joblib
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import RobustScaler
import lightgbm as lgb

from src.utils.logging import get_logger

logger = get_logger(__name__)


class StatisticalThresholdAnomalyDetector:
    """Baseline 1: Transparent Multi-KPI Statistical Outlier Voting Detector.

    Establishes empirical reference bounds (median +/- k * IQR) for each feature
    on normal baseline data. The anomaly score is the fraction of features that
    fall outside the expected normal operating bounds.
    """

    def __init__(self, k_iqr: float = 3.0):
        self.k_iqr = k_iqr
        self.feature_bounds: Dict[str, Dict[str, float]] = {}
        self.feature_names_in_: List[str] = []
        self.decision_threshold_: float = 0.10

    def fit(self, X: pd.DataFrame, y: Optional[np.ndarray] = None) -> "StatisticalThresholdAnomalyDetector":
        """Compute normal bounds for each feature using training data."""
        if isinstance(X, np.ndarray):
            X = pd.DataFrame(X, columns=[f"feat_{i}" for i in range(X.shape[1])])

        # If y is provided, fit only on normal samples (y == 0)
        if y is not None:
            mask_normal = (np.asarray(y) == 0)
            X_fit = X[mask_normal] if mask_normal.any() else X
        else:
            X_fit = X

        self.feature_names_in_ = list(X.columns)
        self.feature_bounds = {}

        for col in self.feature_names_in_:
            series = X_fit[col].astype(float)
            q25 = float(series.quantile(0.25))
            q75 = float(series.quantile(0.75))
            iqr = q75 - q25
            median = float(series.median())
            lower = median - self.k_iqr * (iqr if iqr > 1e-6 else 1.0)
            upper = median + self.k_iqr * (iqr if iqr > 1e-6 else 1.0)
            self.feature_bounds[col] = {"lower": lower, "upper": upper}

        return self

    def predict_score(self, X: pd.DataFrame) -> np.ndarray:
        """Compute the outlier violation fraction (score between 0.0 and 1.0)."""
        if isinstance(X, np.ndarray):
            X = pd.DataFrame(X, columns=self.feature_names_in_)

        n_samples = len(X)
        n_features = len(self.feature_names_in_)
        violations = np.zeros(n_samples, dtype=float)

        for col in self.feature_names_in_:
            bounds = self.feature_bounds.get(col)
            if bounds:
                vals = X[col].values
                is_outlier = (vals < bounds["lower"]) | (vals > bounds["upper"])
                violations += is_outlier.astype(float)

        return violations / max(1, n_features)

    def predict(self, X: pd.DataFrame, threshold: Optional[float] = None) -> np.ndarray:
        scores = self.predict_score(X)
        th = threshold if threshold is not None else self.decision_threshold_
        return (scores >= th).astype(int)

    def save(self, filepath: str) -> None:
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump(self, filepath)

    @classmethod
    def load(cls, filepath: str) -> "StatisticalThresholdAnomalyDetector":
        return joblib.load(filepath)


class IsolationForestAnomalyDetector:
    """Baseline 2: Unsupervised Tree-Based Isolation Forest Detector."""

    def __init__(
        self,
        n_estimators: int = 150,
        contamination: float = 0.04,
        random_state: int = 42,
    ):
        self.n_estimators = n_estimators
        self.contamination = contamination
        self.random_state = random_state
        self.model = IsolationForest(
            n_estimators=n_estimators,
            contamination=contamination,
            random_state=random_state,
            n_jobs=-1,
        )
        self.scaler = RobustScaler()
        self.feature_names_in_: List[str] = []
        self.decision_threshold_: float = 0.50

    def fit(self, X: pd.DataFrame, y: Optional[np.ndarray] = None) -> "IsolationForestAnomalyDetector":
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = list(X.columns)
            X_arr = X.values
        else:
            X_arr = np.asarray(X)
            self.feature_names_in_ = [f"feat_{i}" for i in range(X_arr.shape[1])]

        X_scaled = self.scaler.fit_transform(X_arr)
        self.model.fit(X_scaled)
        return self

    def predict_score(self, X: pd.DataFrame) -> np.ndarray:
        """Invert decision function: higher score = more anomalous (scaled roughly to [0, 1])."""
        X_arr = X.values if isinstance(X, pd.DataFrame) else np.asarray(X)
        X_scaled = self.scaler.transform(X_arr)
        # raw score: lower means more anomalous; invert it:
        raw_scores = -self.model.decision_function(X_scaled)
        # Standardize score into positive range [0, 1] using sigmoid
        scores = 1.0 / (1.0 + np.exp(-5.0 * raw_scores))
        return scores

    def predict(self, X: pd.DataFrame, threshold: Optional[float] = None) -> np.ndarray:
        scores = self.predict_score(X)
        th = threshold if threshold is not None else self.decision_threshold_
        return (scores >= th).astype(int)

    def save(self, filepath: str) -> None:
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump(self, filepath)

    @classmethod
    def load(cls, filepath: str) -> "IsolationForestAnomalyDetector":
        return joblib.load(filepath)


class PCAReconstructionAnomalyDetector:
    """Baseline 3: Unsupervised PCA-Based Reconstruction Error Anomaly Detector."""

    def __init__(self, n_components: Union[int, float] = 0.95, random_state: int = 42):
        self.n_components = n_components
        self.random_state = random_state
        self.pca = PCA(n_components=n_components, random_state=random_state)
        self.scaler = RobustScaler()
        self.feature_names_in_: List[str] = []
        self.decision_threshold_: float = 0.50

    def fit(self, X: pd.DataFrame, y: Optional[np.ndarray] = None) -> "PCAReconstructionAnomalyDetector":
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = list(X.columns)
            X_arr = X.values
        else:
            X_arr = np.asarray(X)
            self.feature_names_in_ = [f"feat_{i}" for i in range(X_arr.shape[1])]

        # Fit PCA primarily on normal samples if available
        if y is not None:
            mask_normal = (np.asarray(y) == 0)
            X_fit = X_arr[mask_normal] if mask_normal.any() else X_arr
        else:
            X_fit = X_arr

        X_scaled = self.scaler.fit_transform(X_fit)
        max_comps = max(1, X_scaled.shape[1] - 1)
        self.pca = PCA(n_components=self.n_components, random_state=self.random_state)
        self.pca.fit(X_scaled)
        if self.pca.n_components_ >= X_scaled.shape[1]:
            self.pca = PCA(n_components=max_comps, random_state=self.random_state)
            self.pca.fit(X_scaled)
        return self

    def predict_score(self, X: pd.DataFrame) -> np.ndarray:
        """Compute Mean Squared Reconstruction Error ||x - x_reconstructed||^2."""
        X_arr = X.values if isinstance(X, pd.DataFrame) else np.asarray(X)
        X_scaled = self.scaler.transform(X_arr)
        X_projected = self.pca.transform(X_scaled)
        X_reconstructed = self.pca.inverse_transform(X_projected)

        mse_errors = np.mean((X_scaled - X_reconstructed) ** 2, axis=1)
        # Normalize into relative score
        scores = 1.0 - np.exp(-mse_errors / 5.0)
        return scores

    def predict(self, X: pd.DataFrame, threshold: Optional[float] = None) -> np.ndarray:
        scores = self.predict_score(X)
        th = threshold if threshold is not None else self.decision_threshold_
        return (scores >= th).astype(int)

    def save(self, filepath: str) -> None:
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump(self, filepath)

    @classmethod
    def load(cls, filepath: str) -> "PCAReconstructionAnomalyDetector":
        return joblib.load(filepath)


class SupervisedAnomalyDetector:
    """Baseline 4: Supervised LightGBM Anomaly Classifier with Imbalance Weighting."""

    def __init__(
        self,
        n_estimators: int = 150,
        learning_rate: float = 0.05,
        max_depth: int = 5,
        random_state: int = 42,
    ):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.random_state = random_state
        self.model: Optional[lgb.LGBMClassifier] = None
        self.feature_names_in_: List[str] = []
        self.decision_threshold_: float = 0.50

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "SupervisedAnomalyDetector":
        if isinstance(X, pd.DataFrame):
            self.feature_names_in_ = list(X.columns)
            X_mat = X
        else:
            self.feature_names_in_ = [f"feat_{i}" for i in range(X.shape[1])]
            X_mat = pd.DataFrame(X, columns=self.feature_names_in_)

        y_arr = np.asarray(y, dtype=int)
        n_neg = int(np.sum(y_arr == 0))
        n_pos = int(np.sum(y_arr == 1))
        scale_pos_weight = float(n_neg / max(1, n_pos))
        min_child_samples = max(2, min(20, n_pos))

        self.model = lgb.LGBMClassifier(
            n_estimators=self.n_estimators,
            learning_rate=self.learning_rate,
            max_depth=self.max_depth,
            min_child_samples=min_child_samples,
            scale_pos_weight=scale_pos_weight,
            random_state=self.random_state,
            verbosity=-1,
            n_jobs=-1,
        )
        self.model.fit(X_mat, y_arr)
        return self

    def predict_score(self, X: pd.DataFrame) -> np.ndarray:
        """Predict calibrated probability P(anomaly | X)."""
        if self.model is None:
            raise RuntimeError("Model is not fitted.")
        if isinstance(X, pd.DataFrame):
            X_mat = X[self.feature_names_in_]
        else:
            X_mat = pd.DataFrame(X, columns=self.feature_names_in_)

        proba = self.model.predict_proba(X_mat)[:, 1]
        return proba

    def predict(self, X: pd.DataFrame, threshold: Optional[float] = None) -> np.ndarray:
        scores = self.predict_score(X)
        th = threshold if threshold is not None else self.decision_threshold_
        return (scores >= th).astype(int)

    def save(self, filepath: str) -> None:
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump(self, filepath)

    @classmethod
    def load(cls, filepath: str) -> "SupervisedAnomalyDetector":
        return joblib.load(filepath)
