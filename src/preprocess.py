"""
preprocess.py — Reusable Preprocessing Pipeline
=================================================
Handles loading, cleaning, splitting, and scaling of CIC-IDS2017 data.

Critical rule: fit StandardScaler on TRAINING data only.
               Fitting on test data = data leakage → inflated metrics → failure in production.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from typing import Tuple, List, Optional
import joblib


# ── Feature names (CIC-IDS2017 / CICFlowMeter) ────────────────────────────────
FEATURE_NAMES: List[str] = [
    "Flow Duration", "Total Fwd Packets", "Total Bwd Packets",
    "Total Length of Fwd Packets", "Total Length of Bwd Packets",
    "Fwd Packet Length Max", "Fwd Packet Length Min", "Fwd Packet Length Mean",
    "Fwd Packet Length Std", "Bwd Packet Length Max", "Bwd Packet Length Min",
    "Bwd Packet Length Mean", "Bwd Packet Length Std", "Flow Bytes/s",
    "Flow Packets/s", "Flow IAT Mean", "Flow IAT Std", "Flow IAT Max",
    "Flow IAT Min", "Fwd IAT Total", "Fwd IAT Mean", "Fwd IAT Std",
    "Fwd IAT Max", "Fwd IAT Min", "Bwd IAT Total", "Bwd IAT Mean",
    "Bwd IAT Std", "Bwd IAT Max", "Bwd IAT Min", "Fwd PSH Flags",
    "Bwd PSH Flags", "Fwd URG Flags", "Bwd URG Flags", "Fwd Header Length",
    "Bwd Header Length", "Fwd Packets/s", "Bwd Packets/s", "Min Packet Length",
    "Max Packet Length", "Packet Length Mean", "Packet Length Std",
    "Packet Length Variance", "FIN Flag Count", "SYN Flag Count",
    "RST Flag Count", "PSH Flag Count", "ACK Flag Count", "URG Flag Count",
    "CWE Flag Count", "ECE Flag Count", "Down/Up Ratio", "Average Packet Size",
    "Avg Fwd Segment Size", "Avg Bwd Segment Size", "Fwd Avg Bytes/Bulk",
    "Fwd Avg Packets/Bulk", "Fwd Avg Bulk Rate", "Bwd Avg Bytes/Bulk",
    "Bwd Avg Packets/Bulk", "Bwd Avg Bulk Rate", "Subflow Fwd Packets",
    "Subflow Fwd Bytes", "Subflow Bwd Packets", "Subflow Bwd Bytes",
    "Init_Win_bytes_forward", "Init_Win_bytes_backward", "act_data_pkt_fwd",
    "min_seg_size_forward", "Active Mean", "Active Std", "Active Max",
    "Active Min", "Idle Mean", "Idle Std", "Idle Max", "Idle Min",
]


# ── Loading ────────────────────────────────────────────────────────────────────

def load_dataset(path_or_url: str, label_col: str = "Label") -> pd.DataFrame:
    """
    Load CIC-IDS2017 CSV from a local path or URL.

    Args:
        path_or_url: Path to CSV file or HTTP/HTTPS URL.
        label_col:   Name of the label column.

    Returns:
        Raw DataFrame with all columns.
    """
    df = pd.read_csv(path_or_url)
    # Strip whitespace from column names (CICFlowMeter sometimes adds spaces)
    df.columns = df.columns.str.strip()
    print(f"Loaded: {df.shape[0]:,} rows × {df.shape[1]} columns")
    if label_col in df.columns:
        print(f"Class distribution:\n{df[label_col].value_counts().to_string()}")
    return df


# ── Cleaning ──────────────────────────────────────────────────────────────────

def clean_dataset(
    df: pd.DataFrame,
    label_col: str = "Label",
    verbose: bool = True,
) -> Tuple[pd.DataFrame, List[str]]:
    """
    Clean the dataset: binary labels, remove infinities and NaN.

    Args:
        df:        Raw DataFrame.
        label_col: Name of the label column.
        verbose:   Print cleaning statistics.

    Returns:
        (cleaned_df, feature_cols) tuple.
        cleaned_df has an 'is_attack' binary column added.
    """
    df = df.copy()

    # Binary label: 1 = ATTACK, 0 = BENIGN
    # Use != 'BENIGN' to catch ALL attack subtypes (DoS Hulk, PortScan, etc.)
    df["is_attack"] = (df[label_col] != "BENIGN").astype(int)

    # Feature columns (exclude label columns)
    feature_cols = [c for c in df.columns if c not in [label_col, "is_attack"]]

    # Remove infinities and NaN (CICFlowMeter produces these for zero-duration flows)
    n_before = len(df)
    df_clean = df[feature_cols + ["is_attack"]].copy()
    df_clean.replace([np.inf, -np.inf], np.nan, inplace=True)
    df_clean.dropna(inplace=True)
    n_after = len(df_clean)

    if verbose:
        print(f"Cleaning: {n_before:,} → {n_after:,} rows ({n_before - n_after:,} dropped)")
        attack_rate = df_clean["is_attack"].mean()
        print(f"Attack rate after cleaning: {attack_rate:.1%}")

    return df_clean, feature_cols


# ── Splitting & Scaling ────────────────────────────────────────────────────────

def preprocess(
    df_clean: pd.DataFrame,
    feature_cols: List[str],
    test_size: float = 0.2,
    seed: int = 42,
    scaler: Optional[StandardScaler] = None,
    verbose: bool = True,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, StandardScaler, float]:
    """
    Split and scale the dataset.

    ⚠ DATA LEAKAGE PREVENTION:
    The scaler is ALWAYS fitted on training data only.
    The test set is only transformed, never used for fitting.

    Args:
        df_clean:     Cleaned DataFrame (output of clean_dataset).
        feature_cols: List of feature column names.
        test_size:    Fraction of data for testing.
        seed:         Random seed.
        scaler:       Pre-fitted scaler (for inference). If None, fits a new one.
        verbose:      Print split statistics.

    Returns:
        (X_train_sc, X_test_sc, y_train, y_test, fitted_scaler, scale_pos_weight)
    """
    X = df_clean[feature_cols].values
    y = df_clean["is_attack"].values

    # Stratified split: preserves the attack ratio in both splits
    X_train, X_test, y_train, y_test = train_test_split(
        X, y,
        test_size=test_size,
        random_state=seed,
        stratify=y,  # Critical for imbalanced data
    )

    # Normalize: fit on TRAIN only, transform both
    if scaler is None:
        scaler = StandardScaler()
        X_train_sc = scaler.fit_transform(X_train)  # fit + transform
    else:
        X_train_sc = scaler.transform(X_train)       # transform only

    X_test_sc = scaler.transform(X_test)             # transform only — never fit!

    # Class weight for XGBoost
    neg_count = (y_train == 0).sum()
    pos_count = (y_train == 1).sum()
    scale_pos_weight = neg_count / pos_count

    if verbose:
        print(f"\nSplit:")
        print(f"  Train: {len(X_train):,} samples | {y_train.mean():.1%} attacks")
        print(f"  Test:  {len(X_test):,} samples  | {y_test.mean():.1%} attacks")
        print(f"\nClass weight (scale_pos_weight): {scale_pos_weight:.2f}")
        print(f"  → Attack class weighted {scale_pos_weight:.1f}× more than benign")

    return X_train_sc, X_test_sc, y_train, y_test, scaler, scale_pos_weight


# ── Artifact saving / loading ──────────────────────────────────────────────────

def save_scaler(scaler: StandardScaler, path: str) -> None:
    """Save fitted StandardScaler to disk."""
    joblib.dump(scaler, path)
    print(f"Scaler saved: {path}")


def load_scaler(path: str) -> StandardScaler:
    """Load fitted StandardScaler from disk."""
    return joblib.load(path)


def save_feature_cols(feature_cols: List[str], path: str) -> None:
    """Save ordered feature column list to disk."""
    joblib.dump(feature_cols, path)


def load_feature_cols(path: str) -> List[str]:
    """Load ordered feature column list from disk."""
    return joblib.load(path)
