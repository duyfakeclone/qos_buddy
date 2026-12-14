"""Network health scoring utility for QoS Buddy.

Computes a transparent, multi-tier composite Network Health Score (0 - 100)
evaluating physical layer, transport reliability, and anomaly risk.
"""

from typing import Any, Dict, List, Optional, Union
import numpy as np
import pandas as pd

from src.data.preprocessing import sample_to_dataframe
from src.data.validation import enforce_feature_policy
from src.utils.logging import get_logger

logger = get_logger(__name__)

METHODOLOGY_DOC: str = (
    "The QoS Buddy Network Health Score is a composite analytical rating [0 - 100] "
    "evaluating physical radio conditions, MAC layer transmission reliability, buffer "
    "stability, and machine learning anomaly risk. It is an observability heuristic and "
    "does NOT constitute an ITU-T or 3GPP certified network standard."
)


class NetworkHealthScorer:
    """Calculates composite network health scores with transparent component attribution."""

    def __init__(
        self,
        weight_physical: float = 0.25,
        weight_reliability: float = 0.35,
        weight_buffer: float = 0.20,
        weight_anomaly: float = 0.20,
    ):
        """Initialize scoring weights (must sum to 1.0)."""
        total = weight_physical + weight_reliability + weight_buffer + weight_anomaly
        self.w_phy = weight_physical / total
        self.w_rel = weight_reliability / total
        self.w_buf = weight_buffer / total
        self.w_anom = weight_anomaly / total

    def score_sample(
        self,
        sample: Union[Dict[str, Any], pd.DataFrame],
        anomaly_probability: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Compute the composite health score (0 - 100) and component breakdown.

        Args:
            sample: Raw sample dict or preprocessed DataFrame.
            anomaly_probability: Optional calibrated anomaly score in [0.0, 1.0].

        Returns:
            Dictionary containing overall score, rating tier, component sub-scores, and methodology.
        """
        if isinstance(sample, dict):
            clean_s = enforce_feature_policy(sample)
            df = sample_to_dataframe(clean_s, clean_leakage=False, add_time_index=False)
        elif isinstance(sample, pd.DataFrame):
            df = sample
        else:
            raise TypeError(f"Expected dict or DataFrame, got {type(sample)}")

        # 1. Physical Layer Sub-score (0 - 100): Evaluates SNR and RSRP based on 5G radio standards
        ul_snr = float(df["UL_SNR"].mean()) if "UL_SNR" in df.columns else 20.0
        rsrp = float(df["RSRP"].mean()) if "RSRP" in df.columns else -100.0

        # SNR mapping: 15+ dB provides full channel capacity (100 pts), 0 dB or negative -> 0 pts
        snr_sub = np.clip((ul_snr / 15.0) * 100.0, 0.0, 100.0)

        # RSRP mapping: >= -100 dBm is nominal cellular coverage (100 pts); degrades to 0 at -125 dBm
        if rsrp >= -100.0:
            rsrp_sub = 100.0
        else:
            rsrp_sub = np.clip(((rsrp + 125.0) / 25.0) * 100.0, 0.0, 100.0)

        physical_sub = float(0.5 * snr_sub + 0.5 * rsrp_sub)

        # 2. Transmission Reliability Sub-score (0 - 100): Evaluates BLER
        # 3GPP Outer Loop Link Adaptation naturally targets 10% BLER for optimal spectral efficiency.
        # Penalties apply when BLER exceeds the 10% nominal operating baseline.
        dl_bler = float(df["DL_BLER"].mean()) if "DL_BLER" in df.columns else 0.0
        ul_bler = float(df["UL_BLER"].mean()) if "UL_BLER" in df.columns else 0.0
        avg_bler = (dl_bler + ul_bler) / 2.0
        if avg_bler <= 0.10:
            reliability_sub = 100.0
        else:
            excess_bler = avg_bler - 0.10
            reliability_sub = float(np.clip((1.0 - (excess_bler / 0.40)) * 100.0, 0.0, 100.0))

        # 3. Buffer & Transport Stability Sub-score (0 - 100): Evaluates Buffer Congestion
        ul_buf = float(df["Estimated_UL_Buffer"].mean()) if "Estimated_UL_Buffer" in df.columns else 0.0
        # Normal baseline is ~400 bytes. Buffer > 10,000 bytes drops score towards 0
        if ul_buf <= 400.0:
            buffer_sub = 100.0
        else:
            ratio = np.log10(ul_buf / 400.0 + 1.0)
            buffer_sub = float(np.clip((1.0 - (ratio / 2.5)) * 100.0, 0.0, 100.0))

        # 4. Anomaly Risk Sub-score (0 - 100): Deducts points for predicted anomaly probability
        if anomaly_probability is not None:
            anomaly_sub = float(np.clip((1.0 - anomaly_probability) * 100.0, 0.0, 100.0))
        else:
            anomaly_sub = 100.0

        # Weighted Total Score
        total_score = (
            self.w_phy * physical_sub
            + self.w_rel * reliability_sub
            + self.w_buf * buffer_sub
            + self.w_anom * anomaly_sub
        )
        total_score = float(np.clip(total_score, 0.0, 100.0))

        # Determine qualitative rating
        if total_score >= 85.0:
            rating = "Excellent"
        elif total_score >= 70.0:
            rating = "Good"
        elif total_score >= 50.0:
            rating = "Degraded"
        else:
            rating = "Critical"

        return {
            "health_score": round(total_score, 1),
            "rating": rating,
            "components": {
                "physical_layer_quality": round(physical_sub, 1),
                "transmission_reliability": round(reliability_sub, 1),
                "buffer_stability": round(buffer_sub, 1),
                "anomaly_integrity": round(anomaly_sub, 1),
            },
            "methodology": METHODOLOGY_DOC,
        }
