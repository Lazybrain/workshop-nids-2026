"""
models.py — Model Definitions
==============================
XGBoost classifier and PyTorch Autoencoder for NIDS.

Workshop: AI for Cybersecurity
Instructor: Dr. Zineb Hidila — EMSI/LPRI | NVIDIA DLI Ambassador
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from xgboost import XGBClassifier


# ── XGBoost ───────────────────────────────────────────────────────────────────

def build_xgboost(
    scale_pos_weight: float = 1.0,
    n_estimators: int = 200,
    max_depth: int = 6,
    learning_rate: float = 0.1,
    subsample: float = 0.8,
    colsample_bytree: float = 0.8,
    seed: int = 42,
    device: str = "cpu",
) -> XGBClassifier:
    """
    Build a configured XGBClassifier for imbalanced intrusion detection.

    Args:
        scale_pos_weight: Ratio neg/pos — penalizes missing attacks.
                          Compute as: (y_train==0).sum() / (y_train==1).sum()
        n_estimators:     Number of trees in the ensemble.
        max_depth:        Maximum tree depth (4–8 for security data).
        learning_rate:    Gradient descent step size.
        subsample:        Row subsampling ratio per tree.
        colsample_bytree: Feature subsampling ratio per tree.
        seed:             Random seed for reproducibility.
        device:           'cuda' or 'cpu'.

    Returns:
        Configured XGBClassifier (not yet trained).

    Example:
        >>> neg = (y_train == 0).sum()
        >>> pos = (y_train == 1).sum()
        >>> model = build_xgboost(scale_pos_weight=neg/pos)
        >>> model.fit(X_train, y_train)
    """
    return XGBClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        subsample=subsample,
        colsample_bytree=colsample_bytree,
        scale_pos_weight=scale_pos_weight,
        use_label_encoder=False,
        eval_metric="logloss",
        tree_method="hist",
        device=device,
        random_state=seed,
        verbosity=0,
    )


# ── Autoencoder ───────────────────────────────────────────────────────────────

class AnomalyAutoencoder(nn.Module):
    """
    Fully-connected Autoencoder for unsupervised network anomaly detection.

    Training strategy: Train ONLY on BENIGN traffic.
    At inference: high reconstruction error → anomaly (attack).

    Architecture:
        Encoder: input_dim → 64 → 32 → encoding_dim
        Decoder: encoding_dim → 32 → 64 → input_dim

    Anomaly Score = MSE(x, decoder(encoder(x)))
        - Normal traffic: low error (model has seen this pattern)
        - Attack traffic: high error (never seen this pattern)

    Args:
        input_dim:    Number of input features (78 for CIC-IDS2017).
        encoding_dim: Bottleneck size. Default 16 (≈20% of 78).
                      Too small → cannot represent normal variation.
                      Too large → attacks also reconstruct well.

    Example:
        >>> ae = AnomalyAutoencoder(input_dim=78, encoding_dim=16)
        >>> ae.to(device)
        >>> # Train on benign only:
        >>> X_benign = torch.FloatTensor(X_train_sc[y_train == 0]).to(device)
        >>> # ... training loop ...
        >>> # Calibrate threshold:
        >>> ae.set_threshold(X_benign, percentile=95)
        >>> # Score test flows:
        >>> scores = ae.anomaly_score(X_test_tensor)
    """

    def __init__(self, input_dim: int = 78, encoding_dim: int = 16):
        super().__init__()

        self.input_dim    = input_dim
        self.encoding_dim = encoding_dim
        self._threshold   = None  # Set via set_threshold()

        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, encoding_dim),
            nn.ReLU(),
        )

        self.decoder = nn.Sequential(
            nn.Linear(encoding_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 64),
            nn.BatchNorm1d(64),
            nn.ReLU(),
            nn.Linear(64, input_dim),
        )

        self._init_weights()

    def _init_weights(self):
        """Initialize linear layers with Xavier uniform for stable training."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Encode then decode. Returns reconstructed input."""
        return self.decoder(self.encoder(x))

    def anomaly_score(self, x: torch.Tensor) -> np.ndarray:
        """
        Per-sample reconstruction MSE.

        Args:
            x: Tensor of shape (N, input_dim) — normalized flow features.

        Returns:
            numpy array of shape (N,) — anomaly scores. Higher = more anomalous.
        """
        self.eval()
        with torch.no_grad():
            x_hat = self.forward(x)
            # Mean over feature dimension (dim=1), not over batch
            scores = torch.mean((x - x_hat) ** 2, dim=1)
        return scores.cpu().numpy()

    def set_threshold(
        self,
        X_benign: torch.Tensor,
        percentile: float = 95.0,
    ) -> float:
        """
        Calibrate anomaly threshold as the Nth percentile of benign errors.

        Always calibrate on a BENIGN validation set, never on the full dataset.
        Calling predict() without setting threshold first raises RuntimeError.

        Args:
            X_benign:   Tensor of benign validation flows (shape: N × input_dim).
            percentile: Detection threshold percentile. Default 95 → 5% FPR.
                        Lower percentile → higher recall, higher FPR.
                        Higher percentile → lower recall, lower FPR.

        Returns:
            The computed threshold value.
        """
        errors = self.anomaly_score(X_benign)
        self._threshold = float(np.percentile(errors, percentile))
        return self._threshold

    def predict(self, x: torch.Tensor) -> np.ndarray:
        """
        Binary prediction using calibrated threshold.

        Args:
            x: Tensor of shape (N, input_dim).

        Returns:
            Binary array: 1 = ATTACK, 0 = BENIGN.

        Raises:
            RuntimeError: If set_threshold() has not been called.
        """
        if self._threshold is None:
            raise RuntimeError(
                "Threshold not set. Call ae.set_threshold(X_benign) first."
            )
        scores = self.anomaly_score(x)
        return (scores > self._threshold).astype(int)

    @property
    def threshold(self) -> float | None:
        return self._threshold

    def __repr__(self) -> str:
        n_params = sum(p.numel() for p in self.parameters())
        return (
            f"AnomalyAutoencoder("
            f"input_dim={self.input_dim}, "
            f"encoding_dim={self.encoding_dim}, "
            f"params={n_params:,}, "
            f"threshold={self._threshold})"
        )
