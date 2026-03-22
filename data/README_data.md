# Data Directory

## Workshop Sample (Automatic)

The notebook fetches the dataset automatically:

```python
DATA_URL = "https://raw.githubusercontent.com/lazybrain/workshop-nids-2026/main/data/ids_sample_50k.csv"
df = pd.read_csv(DATA_URL)
```

If the URL is unavailable (offline / Colab network issue), generate a
synthetic equivalent locally:

```bash
python data/generate_sample.py          # default: 50k flows
python data/generate_sample.py --n 100000 --output data/large.csv
```

Or via Make:

```bash
make data
```

---

## Full CIC-IDS2017 Dataset

**Source:** Canadian Institute for Cybersecurity  
**URL:** https://www.unb.ca/cic/datasets/ids-2017.html  
**Size:** ~2.8 M flows · ~500 MB (pre-processed CSVs)

Download the **MachineLearningCVE** folder — it contains the already
feature-extracted CSV files. No PCAP processing required.

Place the CSV files in this `data/` directory and update `DATA_URL` in
the notebook:

```python
DATA_URL = "data/Friday-WorkingHours-Afternoon-DDos.pcap_ISCX.csv"
```

### Feature Extraction from Raw PCAPs

If you have raw `.pcap` captures and want to extract features yourself:

```bash
pip install cicflowmeter
cicflowmeter -f capture.pcap -c data/my_flows.csv
```

---

## Feature Reference (78 total)

All features are **flow-level statistics** computed by CICFlowMeter over
the complete duration of a TCP/UDP conversation between two IP endpoints.

| Category | Features |
|----------|----------|
| Duration & counts | Flow Duration, Total Fwd/Bwd Packets |
| Packet length | Min, Max, Mean, Std (Fwd + Bwd separately) |
| Inter-arrival time | Flow IAT, Fwd IAT, Bwd IAT (Mean/Std/Max/Min) |
| TCP flags | FIN, SYN, RST, PSH, ACK, URG, CWE, ECE counts |
| Throughput | Flow Bytes/s, Flow Packets/s, Fwd/Bwd Packets/s |
| Subflow & bulk | Fwd/Bwd Avg Bulk Rate, Subflow Fwd/Bwd Bytes |
| Window sizes | Init_Win_bytes_forward/backward |

---

## Other Benchmark Datasets

| Dataset | Flows | Features | URL |
|---------|-------|----------|-----|
| CIC-IDS2018 | 16M | 80 | https://www.unb.ca/cic/datasets/ids-2018.html |
| UNSW-NB15 | 2.5M | 49 | https://research.unsw.edu.au/projects/unsw-nb15-dataset |
| NSL-KDD | 150k | 41 | https://www.kaggle.com/datasets/hassan06/nslkdd |
