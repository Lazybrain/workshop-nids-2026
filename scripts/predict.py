"""
predict.py — Batch Prediction Script
======================================
Run the trained model on a CSV file and output predictions.

Usage:
    python scripts/predict.py --input data/ids_sample_50k.csv --output predictions.csv
    python scripts/predict.py --input live_capture.csv --ensemble --threshold 0.041
"""

import argparse
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models import AnomalyAutoencoder
from src.preprocess import load_dataset, clean_dataset, load_scaler, load_feature_cols


def parse_args():
    parser = argparse.ArgumentParser(
        description="Batch prediction on a CIC-IDS2017-format CSV",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input",     required=True,  help="Input CSV file path")
    parser.add_argument("--output",    default="predictions.csv", help="Output CSV path")
    parser.add_argument("--model-dir", default="models/", help="Directory with model artifacts")
    parser.add_argument("--ensemble",  action="store_true", help="Also run Autoencoder")
    parser.add_argument("--threshold", type=float, default=None,
                        help="AE threshold override (default: use saved threshold)")
    parser.add_argument("--no-clean",  action="store_true",
                        help="Skip cleaning (use if data is already preprocessed)")
    return parser.parse_args()


def main():
    args    = parse_args()
    model_dir = Path(args.model_dir)
    DEVICE  = "cuda" if torch.cuda.is_available() else "cpu"

    print(f"🛡️  NIDS Batch Prediction")
    print(f"   Input:  {args.input}")
    print(f"   Output: {args.output}")
    print()

    # ── Load artifacts ────────────────────────────────────────────────────────
    print("Loading model artifacts...")
    xgb_model    = joblib.load(model_dir / "xgb_nids.pkl")
    scaler       = load_scaler(model_dir / "scaler.pkl")
    feature_cols = load_feature_cols(model_dir / "feature_cols.pkl")

    ae = None
    if args.ensemble:
        ae = AnomalyAutoencoder(input_dim=len(feature_cols))
        ae.load_state_dict(torch.load(model_dir / "autoencoder.pt", map_location=DEVICE))
        ae.eval()
        threshold = args.threshold or float(np.load(model_dir / "ae_threshold.npy")[0])
        ae._threshold = threshold
        print(f"   AE threshold: {threshold:.6f}")

    # ── Load and preprocess data ──────────────────────────────────────────────
    df_raw = load_dataset(args.input)

    if not args.no_clean:
        has_label = "Label" in df_raw.columns
        if not has_label:
            df_raw["Label"] = "UNKNOWN"
        df_clean, _ = clean_dataset(df_raw, verbose=True)
    else:
        df_clean = df_raw
        df_clean["is_attack"] = 0  # placeholder

    X = df_clean[feature_cols].values
    X_sc = scaler.transform(X)

    # ── Predict ───────────────────────────────────────────────────────────────
    print(f"\nRunning predictions on {len(X):,} flows...")
    proba     = xgb_model.predict_proba(X)[:, 1]
    pred_xgb  = (proba > 0.5).astype(int)
    labels    = np.where(pred_xgb == 1, "ATTACK", "BENIGN")

    result_df = df_clean.copy()
    result_df["xgb_confidence"] = proba.round(4)
    result_df["xgb_label"]      = labels

    if ae is not None:
        x_t = torch.FloatTensor(X_sc).to(DEVICE)
        ae_scores = ae.anomaly_score(x_t)
        ae_pred   = (ae_scores > ae._threshold).astype(int)

        result_df["ae_score"]   = ae_scores.round(6)
        result_df["ae_anomaly"] = ae_pred

        # Hybrid label
        hybrid = np.where(
            (pred_xgb == 1),       "ATTACK",
            np.where(ae_pred == 1, "SUSPICIOUS", "BENIGN")
        )
        result_df["hybrid_label"] = hybrid

    # ── Save ──────────────────────────────────────────────────────────────────
    result_df.to_csv(args.output, index=False)
    print(f"\n✅  Predictions saved: {args.output}")

    # Summary
    attack_count = (result_df["xgb_label"] == "ATTACK").sum()
    print(f"\nSummary:")
    print(f"   Total flows:     {len(result_df):,}")
    print(f"   XGB attacks:     {attack_count:,}  ({attack_count/len(result_df):.1%})")
    if "ae_anomaly" in result_df.columns:
        ae_count = result_df["ae_anomaly"].sum()
        suspicious = (result_df["hybrid_label"] == "SUSPICIOUS").sum()
        print(f"   AE anomalies:    {ae_count:,}  ({ae_count/len(result_df):.1%})")
        print(f"   Suspicious (zero-day candidates): {suspicious:,}")


if __name__ == "__main__":
    main()
