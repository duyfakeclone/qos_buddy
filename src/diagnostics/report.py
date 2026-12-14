"""Structured diagnostic report generator for QoS Buddy."""

from typing import Any, Dict, List, Optional, Union
import numpy as np
import pandas as pd

from src.diagnostics.attribution import KPIAttributor
from src.diagnostics.similar_cases import ContextualBenchmarker, SimilarCaseRetriever
from src.features.extractor import extract_features_from_sample
from src.models.anomaly_detector import SupervisedAnomalyDetector
from src.models.classifier import RootCauseClassifier
from src.models.severity import HeuristicSeverityEstimator
from src.scoring.health_score import NetworkHealthScorer
from src.utils.logging import get_logger

logger = get_logger(__name__)


class DiagnosticReportGenerator:
    """Orchestrates multi-model diagnostic synthesis into a structured, readable report."""

    def __init__(
        self,
        anomaly_detector: Any,
        root_cause_classifier: Optional[RootCauseClassifier] = None,
        benchmarker: Optional[ContextualBenchmarker] = None,
        retriever: Optional[SimilarCaseRetriever] = None,
        severity_estimator: Optional[HeuristicSeverityEstimator] = None,
        health_scorer: Optional[NetworkHealthScorer] = None,
    ):
        self.anomaly_detector = anomaly_detector
        self.root_cause_classifier = root_cause_classifier
        self.attributor = KPIAttributor(anomaly_detector)
        self.benchmarker = benchmarker
        self.retriever = retriever
        self.severity_estimator = severity_estimator or HeuristicSeverityEstimator()
        self.health_scorer = health_scorer or NetworkHealthScorer()

    def generate_report(
        self,
        sample: Dict[str, Any],
        top_k_causes: int = 3,
        top_k_channels: int = 5,
        top_k_similar: int = 3,
    ) -> Dict[str, Any]:
        """Generate a complete, structured analytical diagnostic report for a sample.

        Args:
            sample: Raw TelecomTS sample dictionary.
            top_k_causes: Number of ranked root cause explanations.
            top_k_channels: Number of top attributed KPI channels.
            top_k_similar: Number of similar historical cases.

        Returns:
            Structured diagnostic dictionary.
        """
        # 1. Feature Extraction
        feat_dict = extract_features_from_sample(sample)
        df_feats = pd.DataFrame([feat_dict])
        if hasattr(self.anomaly_detector, "feature_names_in_") and self.anomaly_detector.feature_names_in_:
            # Align features
            for col in self.anomaly_detector.feature_names_in_:
                if col not in df_feats.columns:
                    df_feats[col] = 0.0
            df_feats = df_feats[self.anomaly_detector.feature_names_in_]

        # 2. Anomaly Detection
        anom_score = float(self.anomaly_detector.predict_score(df_feats)[0])
        is_anomaly = bool(self.anomaly_detector.predict(df_feats)[0])

        # 3. Severity Estimation
        sev_result = self.severity_estimator.compute_severity(sample, predicted_anomaly=is_anomaly)

        # 4. Root-Cause Ranking
        ranked_causes = []
        if self.root_cause_classifier is not None:
            ranked_causes = self.root_cause_classifier.predict_ranked_causes(df_feats, top_k=top_k_causes)[0]

        # 5. KPI Attribution
        attr_result = self.attributor.attribute_sample(df_feats, top_k=top_k_channels)

        # 6. Network Health Score
        health_result = self.health_scorer.score_sample(sample, anomaly_probability=anom_score)

        # 7. Contextual Benchmarking
        bench_result = {}
        if self.benchmarker is not None:
            try:
                bench_result = self.benchmarker.benchmark_sample(sample)
            except Exception as e:
                logger.warning(f"Could not compute contextual benchmark: {e}")

        # 8. Similar Historical Cases
        similar_cases = []
        if self.retriever is not None:
            try:
                similar_cases = self.retriever.retrieve(sample, top_k=top_k_similar)
            except Exception as e:
                logger.warning(f"Could not retrieve similar historical cases: {e}")

        # 9. Human-Readable Narrative Summary
        narrative = self._generate_narrative(
            is_anomaly=is_anomaly,
            anomaly_score=anom_score,
            severity_tier=sev_result["tier"],
            ranked_causes=ranked_causes,
            top_channels=attr_result["top_channels"],
            health_score=health_result["health_score"],
        )

        return {
            "overview": {
                "is_anomaly": is_anomaly,
                "anomaly_confidence": round(anom_score * 100.0, 1),
                "severity_score": sev_result["score"],
                "severity_tier": sev_result["tier"],
                "health_score": health_result["health_score"],
                "health_rating": health_result["rating"],
            },
            "root_cause_analysis": {
                "ranked_causes": ranked_causes,
                "confidence_statement": "Probabilistic model ranking based on multi-layer KPI patterns.",
            },
            "kpi_attribution": attr_result,
            "severity_breakdown": sev_result,
            "health_breakdown": health_result,
            "contextual_benchmark": bench_result,
            "similar_historical_cases": similar_cases,
            "narrative_summary": narrative,
            "disclaimer": (
                "Diagnoses represent model inference and statistical associations. "
                "Correlations and feature attributions do NOT guarantee verified causal root causes."
            ),
        }

    def _generate_narrative(
        self,
        is_anomaly: bool,
        anomaly_score: float,
        severity_tier: str,
        ranked_causes: List[Dict[str, Any]],
        top_channels: List[Dict[str, Any]],
        health_score: float,
    ) -> str:
        """Construct a concise, plain-language diagnostic summary."""
        top_ch_names = ", ".join([f"{c['channel']} ({c['contribution_pct']}%)" for c in top_channels[:3]])

        if not is_anomaly:
            return (
                f"The network sample is operating within nominal parameters with a Health Score of {health_score}/100. "
                f"Anomaly risk is low ({anomaly_score*100:.1f}%). Primary monitored channels ({top_ch_names}) "
                f"exhibit standard baseline behavior without actionable degradation."
            )

        top_cause = ranked_causes[0]["cause"] if ranked_causes else "Unclassified Anomaly"
        top_cause_prob = (ranked_causes[0]["probability"] * 100.0) if ranked_causes else 0.0

        return (
            f"Anomalous network conditions detected with {anomaly_score*100:.1f}% confidence, assessed as "
            f"'{severity_tier}' severity (Health Score: {health_score}/100). The most probable supported explanation "
            f"is '{top_cause}' ({top_cause_prob:.1f}% probability). The primary channels driving this diagnosis are "
            f"{top_ch_names}. Please review physical RF interference and buffer levels."
        )
