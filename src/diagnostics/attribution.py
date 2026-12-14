"""KPI attribution module for identifying which channels drove anomaly predictions.

Implements exact TreeSHAP attribution for tree models and perturbation sensitivity
for model-agnostic explanation.
"""

from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd

from src.data.validation import NUMERICAL_KPIS
from src.features.extractor import extract_features_from_sample
from src.models.anomaly_detector import SupervisedAnomalyDetector
from src.utils.logging import get_logger

logger = get_logger(__name__)

DISCLAIMER: str = (
    "Model attribution measures statistical feature importance and influence on model "
    "scoring. It represents correlation and predictive association, NOT verified physical causality."
)


class KPIAttributor:
    """Computes sample-level KPI attribution using exact TreeSHAP or feature sensitivity."""

    def __init__(self, model: Any):
        """Initialize with a trained anomaly detector model.

        Args:
            model: Trained anomaly detector (e.g. SupervisedAnomalyDetector, IsolationForest, etc.)
        """
        self.model = model
        self.feature_names: List[str] = getattr(model, "feature_names_in_", [])

    def attribute_sample(
        self,
        sample: Union[Dict[str, Any], pd.DataFrame, pd.Series],
        top_k: int = 5,
    ) -> Dict[str, Any]:
        """Compute channel-level and feature-level attribution for a single sample.

        Args:
            sample: Raw sample dict or preprocessed feature Series/DataFrame.
            top_k: Number of top channels to highlight.

        Returns:
            Dictionary containing:
                - top_channels: List of {channel, contribution_pct, raw_importance}
                - channel_contributions: Dict mapping each of the 16 KPIs to % contribution
                - top_features: Top individual feature-level contributions
                - disclaimer: Scientific integrity statement
        """
        if isinstance(sample, dict):
            feat_dict = extract_features_from_sample(sample)
            X = pd.DataFrame([feat_dict])
        elif isinstance(sample, pd.Series):
            X = pd.DataFrame([sample.to_dict()])
        elif isinstance(sample, pd.DataFrame):
            X = sample.iloc[[0]] if len(sample) > 1 else sample
        else:
            raise TypeError(f"Unsupported sample type: {type(sample)}")

        # Ensure correct column ordering
        if self.feature_names:
            missing_cols = set(self.feature_names) - set(X.columns)
            for col in missing_cols:
                X[col] = 0.0
            X = X[self.feature_names]

        # Use native TreeSHAP if available (SupervisedAnomalyDetector / LightGBM)
        if isinstance(self.model, SupervisedAnomalyDetector) and hasattr(self.model, "model") and self.model.model is not None:
            return self._attribute_treeshap(X, top_k)
        else:
            return self._attribute_perturbation(X, top_k)

    def _attribute_treeshap(self, X: pd.DataFrame, top_k: int) -> Dict[str, Any]:
        """Compute exact TreeSHAP attribution via LightGBM booster."""
        booster = self.model.model.booster_
        shap_matrix = booster.predict(X.values, pred_contrib=True)
        # shap_matrix shape is (1, n_features + 1); last element is expected value
        shap_values = shap_matrix[0, :-1]

        # Aggregate feature-level contributions to KPI channels
        channel_weights: Dict[str, float] = {kpi: 0.0 for kpi in NUMERICAL_KPIS}
        feature_contributions = []

        for feat_name, shap_val in zip(self.feature_names, shap_values):
            abs_shap = float(abs(shap_val))
            feature_contributions.append({
                "feature": feat_name,
                "shap_value": float(shap_val),
                "abs_importance": abs_shap,
            })
            for kpi in NUMERICAL_KPIS:
                if feat_name.startswith(kpi):
                    channel_weights[kpi] += abs_shap
                    break

        total_weight = sum(channel_weights.values())
        channel_pcts = {
            kpi: round((w / total_weight) * 100.0, 2) if total_weight > 0 else 0.0
            for kpi, w in channel_weights.items()
        }

        # Sort channels by importance
        sorted_channels = sorted(channel_pcts.items(), key=lambda x: x[1], reverse=True)
        top_channels_list = [
            {"channel": ch, "contribution_pct": pct, "raw_weight": round(channel_weights[ch], 4)}
            for ch, pct in sorted_channels[:top_k]
        ]

        feature_contributions.sort(key=lambda x: x["abs_importance"], reverse=True)

        return {
            "method": "TreeSHAP",
            "top_channels": top_channels_list,
            "channel_contributions": channel_pcts,
            "top_features": feature_contributions[:10],
            "disclaimer": DISCLAIMER,
        }

    def _attribute_perturbation(self, X: pd.DataFrame, top_k: int) -> Dict[str, Any]:
        """Model-agnostic perturbation attribution: measures score delta when zeroing/normalizing channels."""
        base_score = float(self.model.predict_score(X)[0])
        channel_weights: Dict[str, float] = {kpi: 0.0 for kpi in NUMERICAL_KPIS}

        for kpi in NUMERICAL_KPIS:
            kpi_cols = [c for c in X.columns if c.startswith(kpi)]
            if not kpi_cols:
                continue
            X_pert = X.copy()
            # Perturb channel features by setting to zero
            X_pert[kpi_cols] = 0.0
            pert_score = float(self.model.predict_score(X_pert)[0])
            # Higher score delta = higher attribution
            delta = abs(base_score - pert_score)
            channel_weights[kpi] = delta

        total_delta = sum(channel_weights.values())
        channel_pcts = {
            kpi: round((w / total_delta) * 100.0, 2) if total_delta > 0 else 0.0
            for kpi, w in channel_weights.items()
        }

        sorted_channels = sorted(channel_pcts.items(), key=lambda x: x[1], reverse=True)
        top_channels_list = [
            {"channel": ch, "contribution_pct": pct, "raw_delta": round(channel_weights[ch], 4)}
            for ch, pct in sorted_channels[:top_k]
        ]

        return {
            "method": "PerturbationSensitivity",
            "top_channels": top_channels_list,
            "channel_contributions": channel_pcts,
            "top_features": [],
            "disclaimer": DISCLAIMER,
        }
