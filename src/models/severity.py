"""Severity estimation mechanism for network anomalies.

Implements a transparent, multi-factor heuristic severity score based on validated
physical degradation characteristics, since TelecomTS lacks a ground-truth numeric severity target.
"""

from typing import Any, Dict, List, Optional, Union
import numpy as np
import pandas as pd

from src.data.preprocessing import sample_to_dataframe
from src.data.validation import enforce_feature_policy
from src.utils.logging import get_logger

logger = get_logger(__name__)


class HeuristicSeverityEstimator:
    """Transparent multi-component anomaly severity estimator.

    Computes an interpretable composite severity index [0.0 - 100.0] based on four
    empirically validated degradation indicators:
        1. Transport Block Error Impact (DL_BLER and UL_BLER)
        2. Buffer Congestion Surge (Estimated_UL_Buffer)
        3. Uplink SNR Degradation (UL_SNR)
        4. Radio Resource Saturation (PRB Utilization)
    """

    METHODOLOGY: str = (
        "Multi-factor analytical heuristic combining normalized radio, MAC, and buffer "
        "deviations from baseline operating limits. It does NOT represent a vendor-specific "
        "or ITU-T standardized severity tier."
    )

    def __init__(
        self,
        mild_threshold: float = 30.0,
        moderate_threshold: float = 65.0,
    ):
        self.mild_threshold = mild_threshold
        self.moderate_threshold = moderate_threshold

    def compute_severity(
        self,
        sample: Union[Dict[str, Any], pd.DataFrame],
        predicted_anomaly: Optional[bool] = None,
    ) -> Dict[str, Any]:
        """Compute severity score, component breakdown, and qualitative tier for a sample.

        Args:
            sample: Raw sample dict or preprocessed DataFrame.
            predicted_anomaly: Optional boolean flag. If False, severity is dampened.

        Returns:
            Dictionary containing:
                - score (float 0.0 - 100.0)
                - tier ('Normal' / 'Mild' / 'Moderate' / 'Critical')
                - components (dict of individual factors)
                - methodology (str)
        """
        if isinstance(sample, dict):
            clean_s = enforce_feature_policy(sample)
            df = sample_to_dataframe(clean_s, clean_leakage=False, add_time_index=False)
        elif isinstance(sample, pd.DataFrame):
            df = sample
        else:
            raise TypeError(f"Expected dict or DataFrame, got {type(sample)}")

        # 1. Transport Block Error Component (Max 35 points)
        # BLER > 0.1 is severe in 5G; BLER > 0.3 is critical
        dl_bler = float(df["DL_BLER"].mean()) if "DL_BLER" in df.columns else 0.0
        ul_bler = float(df["UL_BLER"].mean()) if "UL_BLER" in df.columns else 0.0
        combined_bler = (dl_bler + ul_bler) / 2.0
        bler_score = float(np.clip(combined_bler * 100.0, 0.0, 35.0))

        # 2. Uplink Buffer Congestion Component (Max 25 points)
        # Normal baseline mean is ~413 bytes; anomalies spike to 6,400+ bytes
        ul_buffer = float(df["Estimated_UL_Buffer"].mean()) if "Estimated_UL_Buffer" in df.columns else 0.0
        # Logarithmic scaling above normal baseline (400 bytes)
        if ul_buffer > 400.0:
            log_ratio = np.log10(ul_buffer / 400.0 + 1.0)
            buffer_score = float(np.clip(log_ratio * 15.0, 0.0, 25.0))
        else:
            buffer_score = 0.0

        # 3. Radio Signal Quality Component (Max 20 points)
        # Normal SNR is ~20 dB; degradation below 10 dB indicates severe physical noise
        ul_snr = float(df["UL_SNR"].mean()) if "UL_SNR" in df.columns else 20.0
        if ul_snr < 15.0:
            snr_score = float(np.clip((15.0 - ul_snr) * 2.0, 0.0, 20.0))
        else:
            snr_score = 0.0

        # 4. Radio Resource Saturation Component (Max 20 points)
        dl_util = float(df["PRB_Utilization_DL"].mean()) if "PRB_Utilization_DL" in df.columns else 0.0
        ul_util = float(df["PRB_Utilization_UL"].mean()) if "PRB_Utilization_UL" in df.columns else 0.0
        max_util = max(dl_util, ul_util)
        if max_util > 70.0:
            util_score = float(np.clip((max_util - 70.0) * 0.67, 0.0, 20.0))
        else:
            util_score = 0.0

        raw_total = bler_score + buffer_score + snr_score + util_score
        total_score = float(np.clip(raw_total, 0.0, 100.0))

        # If model explicitly marks it as normal and score is low, tier is Normal
        if predicted_anomaly is False and total_score < self.mild_threshold:
            tier = "Normal"
        elif total_score < self.mild_threshold:
            tier = "Mild"
        elif total_score < self.moderate_threshold:
            tier = "Moderate"
        else:
            tier = "Critical"

        return {
            "score": round(total_score, 1),
            "tier": tier,
            "components": {
                "block_error_impact": round(bler_score, 1),
                "buffer_congestion_impact": round(buffer_score, 1),
                "signal_quality_impact": round(snr_score, 1),
                "resource_saturation_impact": round(util_score, 1),
            },
            "methodology": self.METHODOLOGY,
        }
