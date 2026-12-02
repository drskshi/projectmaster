# Real-flow DDoS detection pipeline (Raspberry Pi 4)

Unsupervised detection of SYN, UDP, HTTP and ICMP floods from **recorded** Zeek flow logs (or CIC-IoT2023 CSVs). Statistical baseline (Mahalanobis), Isolation Forest and an autoencoder are trained on benign traffic only, thresholds are set on a separate benign validation session, and evaluation uses time-based session splits with ground-truth attack windows. No code here generates or sends traffic.

```
ddosdetect/
  features.py     Zeek parser (JSON + TSV), 12-feature schema, causal window features (same values in batch and live)
  models.py       log1p + z-score preprocessing, 3 detectors, threshold rules, per-feature explanations
  data.py         manifest loader, ground-truth labelling from attack windows, CIC-IoT2023 mapper
  metrics.py      precision/recall/F1/ROC-AUC/FPR, false alarms per benign hour, detection delay, per attack and per session
  experiment.py   multi-seed evaluation, explanation stability, ablations
  resources.py    Pi latency, throughput, CPU, RSS, temperature, throttling, power
  monitor.py      read-only conn.log monitor, explained alerts as JSONL
  tflite_ae.py    optional TensorFlow Lite autoencoder (FP32 / INT8)
configs/          manifest examples, CIC-IoT2023 column mapping
scripts/          setup_pi.sh, capture_pcap.sh, pcap_to_zeek.sh, run_all.sh
tests/            unit and end-to-end tests (fixtures are small synthetic Zeek logs used only for testing)
```

## Install (laptop or Pi)

```bash
cd code
bash scripts/setup_pi.sh          # or: python3 -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt
. .venv/bin/activate
python -m unittest discover -s tests -v
```

## Workflow on the isolated testbed

1. **Capture** each session passively on the Pi (benign sessions first, then one session per flood type):
   `bash scripts/capture_pcap.sh eth0 300 data/benign/session_01/capture.pcap`
   Note the epoch start and end of every attack in your capture notes (the script also writes `.start_epoch` and `.end_epoch`).
2. **Zeek**: `bash scripts/pcap_to_zeek.sh data/benign/session_01/capture.pcap data/benign/session_01` (produces `conn.log`).
3. **Manifest**: copy `configs/manifest.example.json`, list every session with its role (`train`, `val`, `test`). Train and val sessions must be benign. Attack sessions need `windows` (ground-truth start/end epoch) and `attacker_ips`. Validate with
   `python -m ddosdetect check --manifest configs/my_manifest.json`
4. **Everything at once**: `bash scripts/run_all.sh configs/my_manifest.json results/run1`
   or step by step:

```bash
python -m ddosdetect evaluate  --manifest M --out results/run1 --seeds 42 43 44 45 46   # metrics, delay, explanations, bundle.joblib
python -m ddosdetect ablate    --manifest M --out results/run1                          # RQ4 ablations
python -m ddosdetect benchmark --manifest M --model results/run1/bundle.joblib --out results/run1/pi_benchmark.json \
        --idle 30 --load 60 --power-idle-w 2.8 --power-load-w 4.1      # or --power-csv usb_meter.csv (timestamp,watts)
python -m ddosdetect monitor   --log data/test/syn_01/conn.log --model results/run1/bundle.joblib --alerts results/run1/alerts.jsonl --once
```

Outputs: `results.json`, `results.md`, `results_summary.csv`, `ablation.csv`, `pi_benchmark.json`, `alerts.jsonl`, `bundle.joblib`, `pi_environment.txt`.

## Research-question coverage

| Question | Where |
|---|---|
| Main RQ: precision, recall, F1, ROC-AUC, FPR, false alarms per benign hour, detection delay, latency, CPU, RAM, power | `evaluate`, `benchmark` |
| RQ2 generalisation: per-session results (`by_session`), per-flood recall, thresholds never see attack data, cross-dataset via the CIC manifest and `--features` common subset | `results.json` |
| RQ3 explainability: per-feature contribution per flood type; top-3 overlap across seeds | `explanations_seed0`, `explanation_stability` |
| RQ4 deployability: feature groups, AE size, trees, window length, threshold rule, TFLite FP32/INT8 | `ablate`, `export-tflite` |

## Design decisions to state in the report

- **Window features.** Protocol shares, SYN share and active hosts are computed over the preceding `--window` seconds (default 10 s) of all flows, and inter-arrival per source host. Benign flows that overlap a flood therefore see changed window values and can alert. Those alerts count as false alarms. Vary the window with `ablate`.
- **SYN signal.** A flow counts as half-open SYN when Zeek's history has `S` and no `h`.
- **Explanations.** Autoencoder: per-feature squared reconstruction error. Statistical baseline: per-feature share of the squared Mahalanobis distance. Isolation Forest: occlusion (score drop when a feature is replaced by its benign median). The monitor explains at most 20 alerts per second per model to bound CPU during a flood; the rest are logged with `top_features: null` and counted.
- **Detection delay** = time the first alerted attack flow is logged (flow start plus duration) minus the window start.
- **Preprocessing** (log1p, z-score, scale floor 0.05, clip ±100) is fitted on benign training rows only.

## Not verified here

- The code has been run end to end only on small synthetic Zeek logs built by `tests/fixtures.py` on a Mac, never on a Pi or on real captures. Pi timings, memory and power must come from your runs.
- `configs/cic_iot2023_columns.json` is an approximation from the dataset's published column names. `data.py` stops with the list of missing columns if the header differs, so check it against your CSV.
- `export-tflite` needs TensorFlow, which is not installed here, so it has not been run.
- Flood generation (hping3 and an HTTP flood tool) is deliberately not included. Generate attack traffic only inside your isolated, approved testbed.
