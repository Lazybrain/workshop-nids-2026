"""
train.py — Standalone Training Script
=======================================
Train XGBoost + Autoencoder from the command line without opening the notebook.

Usage:
    python scripts/train.py --data data/ids_sample_50k.csv --model-dir models/
    python scripts/train.py --data data/ids_sample_50k.csv --epochs 100 --verbose
    python scripts/train.py --help
"""

import argparse
import json
import sys
from pathlib import Path

import joblib
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

# Add parent directory to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.models import AnomalyAutoencoder, build_xgboost
from src.preprocess import load_dataset, clean_dataset, preprocess, save_scaler, save_feature_cols
from src.evaluate import full_report, compare_models


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train XGBoost + Autoencoder NIDS models",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--data",       required=True,  help="Path to CSV dataset")
    parser.add_argument("--model-dir",  default="models/", help="Output directory for model artifacts")
    parser.add_argument("--epochs",     type=int, default=50,   help="Autoencoder training epochs")
    parser.add_argument("--batch-size", type=int, default=256,  help="Autoencoder batch size")
    parser.add_argument("--encoding",   type=int, default=16,   help="Autoencoder bottleneck size")
    parser.add_argument("--threshold",  type=float, default=95.0, help="AE threshold percentile")
    parser.add_argument("--test-size",  type=float, default=0.2, help="Test split fraction")
    parser.add_argument("--seed",       type=int, default=42, help="Random seed")
    parser.add_argument("--verbose",    action="store_true", help="Verbose output")
    return parser.parse_args()


def main():
    args = parse_args()
    model_dir = Path(args.model_dir)
    model_dir.mkdir(parents=True, exist_ok=True)

    DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
    SEED   = args.seed
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    print(f"🛡️  NIDS Training Script")
    print(f"   Data:   {args.data}")
    print(f"   Output: {model_dir}")
    print(f"   Device: {DEVICE}")
    print()

    # ── Load & preprocess ─────────────────────────────────────────────────────
    df_raw = load_dataset(args.data)
    df_clean, feature_cols = clean_dataset(df_raw, verbose=args.verbose)
    X_train_sc, X_test_sc, y_train, y_test, scaler, scale_pos_weight = preprocess(
        df_clean, feature_cols, test_size=args.test_size, seed=SEED, verbose=args.verbose
    )

    X_train_raw = df_clean[feature_cols].values[:int(len(df_clean) * (1 - args.test_size))]

    # ── XGBoost ───────────────────────────────────────────────────────────────
    print("\n🌲  Training XGBoost...")
    xgb_model = build_xgboost(scale_pos_weight=scale_pos_weight, seed=SEED, device=DEVICE)
    xgb_model.fit(
        X_train_raw, y_train,
        eval_set=[(df_clean[feature_cols].values[int(len(df_clean)*(1-args.test_size)):], y_test)],
        verbose=50 if args.verbose else False,
    )

    y_pred_xgb  = xgb_model.predict(df_clean[feature_cols].values[int(len(df_clean)*(1-args.test_size)):])
    y_proba_xgb = xgb_model.predict_proba(df_clean[feature_cols].values[int(len(df_clean)*(1-args.test_size)):])[: ,1]
    metrics_xgb = full_report(y_test, y_pred_xgb, y_proba_xgb, "XGBoost")

    # ── Autoencoder ──────────────────────────────────────────────────────────
    print("\n🧠  Training Autoencoder (BENIGN only)...")
    X_benign = X_train_sc[y_train == 0]
    print(f"   Training samples: {len(X_benign):,} BENIGN flows")

    train_t  = torch.FloatTensor(X_benign).to(DEVICE)
    train_ds = TensorDataset(train_t, train_t)
    loader   = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)

    input_dim = X_train_sc.shape[1]
    ae        = AnomalyAutoencoder(input_dim=input_dim, encoding_dim=args.encoding).to(DEVICE)
    optimizer = optim.Adam(ae.parameters(), lr=1e-3, weight_decay=1e-5)
    scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)
    criterion = nn.MSELoss()

    for epoch in range(args.epochs):
        ae.train()
        ep_loss = sum(
            (lambda loss: (loss.backward(), optimizer.step(), optimizer.zero_grad(), loss.item())[-1])(
                criterion(ae(xb), xb)
            )
            for xb, _ in loader
        ) / len(loader)
        scheduler.step()
        if args.verbose and (epoch + 1) % 10 == 0:
            print(f"   Epoch [{epoch+1:02d}/{args.epochs}]  Loss: {ep_loss:.6f}")

    # Calibrate threshold
    val_benign = torch.FloatTensor(X_benign[:3000]).to(DEVICE)
    threshold  = ae.set_threshold(val_benign, percentile=args.threshold)
    print(f"   Threshold (P{args.threshold:.0f}): {threshold:.6f}")

    test_t    = torch.FloatTensor(X_test_sc).to(DEVICE)
    y_pred_ae = ae.predict(test_t)
    scores_ae = ae.anomaly_score(test_t)
    scores_norm = (scores_ae - scores_ae.min()) / (scores_ae.max() - scores_ae.min() + 1e-10)
    metrics_ae  = full_report(y_test, y_pred_ae, scores_norm, "Autoencoder")

    # ── Save artifacts ────────────────────────────────────────────────────────
    print(f"\n💾  Saving artifacts to {model_dir}/")

    joblib.dump(xgb_model, model_dir / "xgb_nids.pkl")
    save_scaler(scaler, model_dir / "scaler.pkl")
    save_feature_cols(feature_cols, model_dir / "feature_cols.pkl")
    torch.save(ae.state_dict(), model_dir / "autoencoder.pt")
    np.save(model_dir / "ae_threshold.npy", np.array([threshold]))

    # Save metrics JSON
    metrics = {
        "xgboost":     {k: v for k, v in metrics_xgb.items() if k != "Model"},
        "autoencoder": {k: v for k, v in metrics_ae.items() if k != "Model"},
    }
    with open(model_dir / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2, default=str)

    print("✅  All artifacts saved:")
    for f in sorted(model_dir.iterdir()):
        print(f"   {f.name}")

    print(f"\n🚀  To serve: uvicorn src.serve:app --host 0.0.0.0 --port 8000")


if __name__ == "__main__":
    main()
