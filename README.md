# 🛡️ AI for Cybersecurity — NIDS Prototype

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/lazybrain/workshop-nids-2026/blob/main/notebooks/workshop_nids.ipynb)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-blue.svg)](https://python.org)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**AI-Powered Network Intrusion Detection System** built during the *AI for Cybersecurity* workshop.  
**Instructor:** Dr. Zineb Hidila — NVIDIA DLI Ambassador | EMSI / LPRI — DSIS Research Team

> Detect network attacks using XGBoost + PyTorch Autoencoder ensemble, explained with SHAP, deployed with FastAPI.

---

## ⚡ Quickstart

### Google Colab (recommended — no install)
Click the badge above → Runtime → Run all

### Local
```bash
git clone https://github.com/lazybrain/workshop-nids-2026.git
cd workshop-nids-2026
pip install -r requirements.txt
jupyter notebook notebooks/workshop_nids.ipynb
```

### Deploy the API
```bash
# After running the notebook (saves models to ./models/)
uvicorn src.serve:app --host 0.0.0.0 --port 8000 --reload

# Test
curl -X POST http://localhost:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"features": {"Flow Packets/s": 450.5, "SYN Flag Count": 12, "Flow Duration": 0.002}}'
```

---

## 📁 Repository Structure

```
workshop-nids-2026/
│
├── 📓 notebooks/
│   └── workshop_nids.ipynb        ← Hands-on notebook (8 cells, 10 TODOs)
│
├── 🗂️ data/
│   ├── generate_sample.py         ← Synthetic dataset generator (offline fallback)
│   └── README_data.md             ← CIC-IDS2017 download instructions
│
├── ⚙️ src/
│   ├── serve.py                   ← FastAPI inference server
│   ├── preprocess.py              ← Reusable preprocessing pipeline
│   ├── evaluate.py                ← Evaluation utilities (metrics, plots)
│   └── models.py                  ← Model definitions (XGBoost + Autoencoder)
│
├── 🧪 tests/
│   ├── test_preprocess.py         ← Preprocessing unit tests
│   └── test_serve.py              ← API endpoint tests
│
├── 📜 scripts/
│   ├── train.py                   ← Standalone training script (CLI)
│   └── predict.py                 ← Batch prediction script
│
├── 📚 docs/
│   └── architecture.md            ← System architecture documentation
│
├── 🤖 models/                     ← Saved model artifacts (gitignored)
│
├── Makefile                       ← Common development commands
├── requirements.txt
├── requirements-dev.txt
├── setup.py
├── .gitignore
├── CONTRIBUTING.md
└── LICENSE
```

---

## 🧠 What You Build

| Component | Description | Cell |
|-----------|-------------|------|
| **Preprocessing Pipeline** | StandardScaler (no leakage), stratified split, class weights | 3 |
| **XGBoost Detector** | Supervised classifier with `scale_pos_weight` for imbalance | 4 |
| **SHAP Explainability** | TreeExplainer → waterfall plots → human-readable alerts | 5 |
| **Autoencoder (PyTorch)** | Unsupervised — trained on BENIGN only, MSE anomaly score | 6 |
| **Threshold Calibration** | P95 on benign validation set — controlled FPR | 7 |
| **Model Comparison** | XGBoost vs Autoencoder vs Hybrid (OR rule) | 8 |
| **FastAPI Server** | `/predict`, `/health`, `/features` endpoints | bonus |

---

## 📊 Dataset: CIC-IDS2017

| | |
|---|---|
| Source | Canadian Institute for Cybersecurity |
| Workshop sample | 50,000 flows |
| Features | 78 flow-level statistics (CICFlowMeter) |
| Attack types | DoS, DDoS, PortScan, Brute Force, Botnet, Web Attacks |
| Class ratio | ~78% BENIGN / ~22% ATTACK |

```bash
# If the URL is unavailable, generate a synthetic equivalent:
python data/generate_sample.py --n 50000 --output data/ids_sample_50k.csv
```

---

## 🎯 Performance Targets

| Metric | Target | What it means |
|--------|--------|---------------|
| Detection Rate (Recall) | > 95% | Catch at least 95% of real attacks |
| False Positive Rate | < 1% | Flag at most 1% of benign flows |
| AUC-ROC | > 0.98 | Near-perfect class separation |
| MTTD | < 60s | Alert fires within 60s of attack start |

---

## 🚀 Going Further

| Topic | Resource |
|-------|----------|
| Datasets | [CIC-IDS2018](https://www.unb.ca/cic/datasets/ids-2018.html), [UNSW-NB15](https://research.unsw.edu.au/projects/unsw-nb15-dataset), [NSL-KDD](https://www.kaggle.com/datasets/hassan06/nslkdd) |
| MLOps | [MLflow](https://mlflow.org), [DVC](https://dvc.org), [Evidently AI](https://evidentlyai.com) |
| Deployment | SIEM integration (Splunk HEC, Elastic Logstash, Microsoft Sentinel REST) |
| Certification | [CEH — EC-Council](https://www.eccouncil.org/train-certify/certified-ethical-hacker-ceh/) |
| Sequential models | LSTM, Transformer-based traffic analysis |

---



*Spring School — AI for Impact · EMSI / LPRI · Casablanca, Morocco*
