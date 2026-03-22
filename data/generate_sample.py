"""
generate_sample.py — Synthetic Dataset Generator
===================================================
Generates a CIC-IDS2017-like dataset when the remote URL is unavailable.
The synthetic data has the same 78 features, same column names, same class
ratio (~78% BENIGN / ~22% ATTACK), and same attack subtype distribution.

Usage:
    python data/generate_sample.py
    python data/generate_sample.py --n 50000 --output data/ids_sample_50k.csv
    python data/generate_sample.py --n 100000 --seed 0 --output data/large.csv
"""

import argparse
import numpy as np
import pandas as pd
from sklearn.datasets import make_classification

FEATURE_NAMES = [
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

# Approximate CIC-IDS2017 attack distribution (normalised to 100%)
ATTACK_LABELS = [
    ("DoS Hulk",                 0.38),
    ("PortScan",                 0.22),
    ("DDoS",                     0.15),
    ("DoS GoldenEye",            0.08),
    ("FTP-Patator",              0.06),
    ("SSH-Patator",              0.04),
    ("DoS slowloris",            0.03),
    ("Bot",                      0.02),
    ("Web Attack - Brute Force", 0.02),
]


def generate(n: int = 50_000, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    X, y = make_classification(
        n_samples=n,
        n_features=len(FEATURE_NAMES),
        n_informative=22,
        n_redundant=12,
        n_clusters_per_class=3,
        weights=[0.78, 0.22],
        flip_y=0.005,
        random_state=seed,
    )

    # Make features non-negative (network statistics are always ≥ 0)
    X = np.abs(X) * rng.uniform(0.5, 120.0, size=(1, len(FEATURE_NAMES)))

    df = pd.DataFrame(X, columns=FEATURE_NAMES)

    # Assign attack sub-labels proportionally
    attack_types, attack_probs = zip(*ATTACK_LABELS)
    attack_probs = np.array(attack_probs) / sum(attack_probs)

    attack_assignment = rng.choice(attack_types, size=n, p=attack_probs)
    df["Label"] = np.where(y == 0, "BENIGN", attack_assignment)
    df.loc[y == 0, "Label"] = "BENIGN"

    return df


def main():
    parser = argparse.ArgumentParser(
        description="Generate a synthetic CIC-IDS2017-like dataset",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--n",      type=int, default=50_000,
                        help="Number of flows to generate")
    parser.add_argument("--seed",   type=int, default=42,
                        help="Random seed for reproducibility")
    parser.add_argument("--output", default="data/ids_sample_50k.csv",
                        help="Output CSV path")
    args = parser.parse_args()

    print(f"Generating {args.n:,} synthetic flows (seed={args.seed})...")
    df = generate(n=args.n, seed=args.seed)
    df.to_csv(args.output, index=False)

    print(f"✅  Saved: {args.output}  ({df.shape[0]:,} rows × {df.shape[1]} cols)")
    print(f"\nClass distribution:")
    print(df["Label"].value_counts().to_string())
    attack_rate = (df["Label"] != "BENIGN").mean()
    print(f"\nAttack ratio: {attack_rate:.1%}")


if __name__ == "__main__":
    main()