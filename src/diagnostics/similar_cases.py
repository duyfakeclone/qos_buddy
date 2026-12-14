"""Contextual benchmarking and historical similar-case retrieval for TelecomTS."""

import os
from typing import Any, Dict, List, Optional, Tuple, Union
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import RobustScaler

from src.data.validation import NUMERICAL_KPIS, extract_ground_truth
from src.features.extractor import extract_features_from_dataset, extract_features_from_sample
from src.utils.logging import get_logger

logger = get_logger(__name__)


class ContextualBenchmarker:
    """Computes empirical baseline statistics and deviations across contextual cohorts."""

    def __init__(self):
        self.reference_df: Optional[pd.DataFrame] = None
        self.context_groups: Dict[str, pd.DataFrame] = {}

    def fit(self, reference_samples: List[Dict[str, Any]]) -> "ContextualBenchmarker":
        """Compute contextual baseline empirical distributions from reference samples."""
        records = []
        for s in reference_samples:
            gt = extract_ground_truth(s)
            ctx = gt.get("contextual_labels", {})
            feats = extract_features_from_sample(s)
            rec = {**feats, **ctx, "is_anomaly": gt["is_anomaly"]}
            records.append(rec)

        self.reference_df = pd.DataFrame(records)
        return self

    def benchmark_sample(
        self,
        sample: Dict[str, Any],
        key_kpis: Optional[List[str]] = None,
    ) -> Dict[str, Any]:
        """Benchmark a sample against its matching contextual group (e.g. application & mobility).

        Args:
            sample: Raw sample dictionary.
            key_kpis: Specific KPIs to benchmark (defaults to major channels).

        Returns:
            Dictionary containing group metadata, sample values, group percentiles, and z-scores.
        """
        if self.reference_df is None:
            raise RuntimeError("Benchmarker is not fitted.")

        if key_kpis is None:
            key_kpis = ["RSRP", "DL_BLER", "UL_BLER", "TX_Bytes", "RX_Bytes", "Estimated_UL_Buffer", "UL_SNR"]

        gt = extract_ground_truth(sample)
        ctx = gt.get("contextual_labels", {})
        app = ctx.get("application", "Unknown")
        mob = ctx.get("mobility", "Unknown")

        # Filter reference cohort by application and mobility if sufficient samples exist
        cohort = self.reference_df[
            (self.reference_df["application"] == app) & (self.reference_df["mobility"] == mob)
        ]
        # Fallback to application only if cohort is too small
        if len(cohort) < 5:
            cohort = self.reference_df[self.reference_df["application"] == app]
        if len(cohort) < 5:
            cohort = self.reference_df  # Global fallback

        sample_feats = extract_features_from_sample(sample)
        kpi_benchmarks = {}

        for kpi in key_kpis:
            col = f"{kpi}_mean"
            if col in sample_feats and col in cohort.columns:
                s_val = float(sample_feats[col])
                c_vals = cohort[col].dropna().values
                median_val = float(np.median(c_vals))
                q25_val = float(np.percentile(c_vals, 25))
                q75_val = float(np.percentile(c_vals, 75))
                iqr = q75_val - q25_val if (q75_val - q25_val) > 1e-6 else 1.0

                # Robust z-score
                z_score = float((s_val - median_val) / iqr)
                percentile = float(np.mean(c_vals <= s_val) * 100.0)

                kpi_benchmarks[kpi] = {
                    "sample_mean": round(s_val, 2),
                    "cohort_median": round(median_val, 2),
                    "cohort_p25": round(q25_val, 2),
                    "cohort_p75": round(q75_val, 2),
                    "robust_z_score": round(z_score, 2),
                    "cohort_percentile": round(percentile, 1),
                }

        return {
            "cohort_context": {"application": app, "mobility": mob, "cohort_size": len(cohort)},
            "kpi_benchmarks": kpi_benchmarks,
            "methodology": "Empirical cohort distribution with robust median and IQR deviation.",
        }


class SimilarCaseRetriever:
    """Retrieves similar historical samples based on normalized feature embeddings.

    Excludes query sample itself and temporally adjacent session windows to prevent leakage.
    """

    def __init__(self):
        self.scaler = RobustScaler()
        self.reference_samples: List[Dict[str, Any]] = []
        self.reference_features: Optional[np.ndarray] = None
        self.feature_names: List[str] = []

    def fit(self, reference_samples: List[Dict[str, Any]]) -> "SimilarCaseRetriever":
        """Index a reference pool of historical cases."""
        self.reference_samples = reference_samples
        df_feats = extract_features_from_dataset(reference_samples)
        self.feature_names = list(df_feats.columns)
        self.reference_features = self.scaler.fit_transform(df_feats.values)
        return self

    def retrieve(
        self,
        query_sample: Dict[str, Any],
        top_k: int = 4,
        exclude_same_file: bool = True,
    ) -> List[Dict[str, Any]]:
        """Retrieve top-k most similar historical cases.

        Args:
            query_sample: Query sample dictionary.
            top_k: Number of neighbors to return.
            exclude_same_file: Whether to exclude samples from the same file/session.

        Returns:
            List of neighbor dictionaries containing metadata, similarity score, and ground truth.
        """
        if self.reference_features is None:
            raise RuntimeError("Retriever is not fitted.")

        query_feat_dict = extract_features_from_sample(query_sample)
        query_vec = pd.DataFrame([query_feat_dict])[self.feature_names].values
        query_scaled = self.scaler.transform(query_vec)

        # Compute cosine similarities
        sims = cosine_similarity(query_scaled, self.reference_features)[0]

        # Rank candidates
        ranked_indices = np.argsort(sims)[::-1]
        results = []

        query_file = query_sample.get("file", "")
        query_start = query_sample.get("start_time", "")

        for idx in ranked_indices:
            cand = self.reference_samples[idx]
            cand_file = cand.get("file", "")
            cand_start = cand.get("start_time", "")

            # Prevent retrieval of exact duplicate or same temporal session
            if cand_start == query_start:
                continue
            if exclude_same_file and query_file and cand_file == query_file:
                continue

            sim_score = float(sims[idx])
            cand_gt = extract_ground_truth(cand)

            results.append({
                "similarity_score": float(round(sim_score, 3)),
                "is_anomaly": bool(cand_gt["is_anomaly"]),
                "anomaly_type": str(cand_gt["anomaly_type"] or "Normal"),
                "affected_kpis": [str(k) for k in cand_gt.get("affected_kpis", [])],
                "context": cand_gt.get("contextual_labels", {}),
                "start_time": str(cand.get("start_time", "")),
                "sample_index": int(idx),
            })

            if len(results) >= top_k:
                break

        return results
