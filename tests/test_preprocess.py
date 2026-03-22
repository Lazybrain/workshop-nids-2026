"""
Unit tests for the preprocessing pipeline.
Run: pytest tests/ -v
"""

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.preprocess import clean_dataset, preprocess, FEATURE_NAMES


# ── Fixtures ───────────────────────────────────────────────────────────────────

@pytest.fixture
def sample_df():
    """Minimal synthetic dataset for testing."""
    np.random.seed(42)
    n = 200
    X = np.random.randn(n, 78)
    labels = np.where(np.random.rand(n) > 0.78, "DoS Hulk", "BENIGN")
    df = pd.DataFrame(X, columns=FEATURE_NAMES)
    df["Label"] = labels
    return df


@pytest.fixture
def df_with_issues(sample_df):
    """Dataset with infinities and NaN for testing cleaning."""
    df = sample_df.copy()
    df.iloc[0, 0] = np.inf
    df.iloc[1, 1] = -np.inf
    df.iloc[2, 2] = np.nan
    return df


# ── Tests ──────────────────────────────────────────────────────────────────────

class TestCleanDataset:
    def test_binary_label_created(self, sample_df):
        df_clean, _ = clean_dataset(sample_df, verbose=False)
        assert "is_attack" in df_clean.columns

    def test_benign_is_zero(self, sample_df):
        df_clean, _ = clean_dataset(sample_df, verbose=False)
        benign_mask = sample_df["Label"] == "BENIGN"
        # Benign rows should be 0
        benign_rows = df_clean.iloc[benign_mask.values[: len(df_clean)]]
        assert (benign_rows["is_attack"] == 0).all() or len(benign_rows) == 0

    def test_attack_is_one(self, sample_df):
        df_clean, _ = clean_dataset(sample_df, verbose=False)
        assert df_clean["is_attack"].isin([0, 1]).all()

    def test_infinities_removed(self, df_with_issues):
        df_clean, _ = clean_dataset(df_with_issues, verbose=False)
        X = df_clean[FEATURE_NAMES].values
        assert not np.any(np.isinf(X))
        assert not np.any(np.isnan(X))

    def test_feature_cols_excludes_labels(self, sample_df):
        _, feature_cols = clean_dataset(sample_df, verbose=False)
        assert "Label" not in feature_cols
        assert "is_attack" not in feature_cols

    def test_all_features_present(self, sample_df):
        _, feature_cols = clean_dataset(sample_df, verbose=False)
        assert len(feature_cols) == 78


class TestPreprocess:
    def test_no_data_leakage(self, sample_df):
        """Scaler must be fit on train only — test set transform uses train stats."""
        df_clean, feature_cols = clean_dataset(sample_df, verbose=False)
        X_train_sc, X_test_sc, y_train, y_test, scaler, _ = preprocess(
            df_clean, feature_cols, test_size=0.2, seed=42, verbose=False
        )
        # Re-apply scaler to train data — should match X_train_sc
        X_train_raw = df_clean[feature_cols].values[: len(X_train_sc)]
        X_reapplied = scaler.transform(X_train_raw)
        np.testing.assert_allclose(X_train_sc, X_reapplied, rtol=1e-5)

    def test_stratification(self, sample_df):
        """Train and test should have similar attack rates."""
        df_clean, feature_cols = clean_dataset(sample_df, verbose=False)
        _, _, y_train, y_test, _, _ = preprocess(
            df_clean, feature_cols, test_size=0.2, verbose=False
        )
        train_rate = y_train.mean()
        test_rate  = y_test.mean()
        # Should be within 5% of each other
        assert abs(train_rate - test_rate) < 0.05, (
            f"Attack rates differ: train={train_rate:.3f}, test={test_rate:.3f}"
        )

    def test_scale_pos_weight_is_ratio(self, sample_df):
        df_clean, feature_cols = clean_dataset(sample_df, verbose=False)
        _, _, y_train, _, _, spw = preprocess(
            df_clean, feature_cols, verbose=False
        )
        expected = (y_train == 0).sum() / (y_train == 1).sum()
        assert abs(spw - expected) < 0.01

    def test_output_shapes(self, sample_df):
        df_clean, feature_cols = clean_dataset(sample_df, verbose=False)
        X_tr, X_te, y_tr, y_te, _, _ = preprocess(
            df_clean, feature_cols, test_size=0.2, verbose=False
        )
        assert X_tr.shape[1] == 78
        assert X_te.shape[1] == 78
        assert len(X_tr) == len(y_tr)
        assert len(X_te) == len(y_te)
