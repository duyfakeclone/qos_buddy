"""Unit tests for the preprocessing pipeline."""

import pytest
import numpy as np
import pandas as pd

from src.data.preprocessing import (
    TelecomPreprocessor,
    apply_scaling,
    compute_scaling_statistics,
    encode_protocol_covariates,
    sample_to_dataframe,
)
from src.data.validation import NUMERICAL_KPIS, PROTOCOL_KPIS


@pytest.fixture
def sample_data():
    """Create a sample dictionary for preprocessing tests."""
    seq_len = 128
    kpis = {}
    for col in NUMERICAL_KPIS:
        # inject occasional NaN or inf to test robust handling
        arr = np.linspace(10.0, 50.0, seq_len)
        arr[5] = np.nan
        arr[10] = np.inf
        kpis[col] = list(arr)
    kpis["UL_Protocol"] = ["TCP"] * 64 + ["UDP"] * 64
    kpis["DL_Protocol"] = ["TCP"] * 128

    return {
        "start_time": "2025-01-01 00:00:00.000",
        "end_time": "2025-01-01 00:00:12.700",
        "sampling_rate": 10,
        "KPIs": kpis,
        "labels": {"zone": "A"},
    }


def test_sample_to_dataframe(sample_data):
    """Test converting raw sample to pandas DataFrame."""
    df = sample_to_dataframe(sample_data, clean_leakage=True, add_time_index=True)

    assert isinstance(df, pd.DataFrame)
    assert len(df) == 128
    assert "elapsed_sec" in df.columns
    assert "timestamp" in df.columns
    assert df["elapsed_sec"].iloc[0] == 0.0
    assert np.isclose(df["elapsed_sec"].iloc[1], 0.1)

    # Check that NaNs and Infs were filled
    for col in NUMERICAL_KPIS:
        assert not df[col].isna().any(), f"NaNs found in column {col}"
        assert not np.isinf(df[col]).any(), f"Infs found in column {col}"


def test_encode_protocol_covariates(sample_data):
    """Test one-hot encoding of protocol columns."""
    df = sample_to_dataframe(sample_data)
    encoded = encode_protocol_covariates(df)

    assert "UL_Protocol_TCP" in encoded.columns
    assert "UL_Protocol_UDP" in encoded.columns
    assert "DL_Protocol_TCP" in encoded.columns


def test_scaling_robust_and_apply(sample_data):
    """Test computing robust scaling statistics and applying them."""
    df = sample_to_dataframe(sample_data)
    stats = compute_scaling_statistics(df, method="robust")

    assert "RSRP" in stats
    assert "center" in stats["RSRP"]
    assert "scale" in stats["RSRP"]

    scaled_df = apply_scaling(df, stats)
    # The median should now be centered near 0
    assert np.isclose(scaled_df["RSRP"].median(), 0.0, atol=1e-5)


def test_telecom_preprocessor_pipeline(sample_data):
    """Test end-to-end TelecomPreprocessor cycle."""
    preprocessor = TelecomPreprocessor(scaling_method="standard", encode_protocols=True)
    preprocessor.fit([sample_data])

    assert preprocessor.fitted_stats is not None
    assert "RSRP" in preprocessor.fitted_stats

    out_df = preprocessor.transform(sample_data)
    assert isinstance(out_df, pd.DataFrame)
    assert len(out_df) == 128
    assert "UL_Protocol_TCP" in out_df.columns
    # With standard scaling, mean should be near 0
    assert np.isclose(out_df["RSRP"].mean(), 0.0, atol=1e-5)
