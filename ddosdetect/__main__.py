"""Command line: python -m ddosdetect <command> --help"""
from __future__ import annotations

import argparse
import csv
import json
import sys
from pathlib import Path

import joblib
import numpy as np

from .data import load_manifest
from .features import FEATURES, featurize_records, read_zeek


def cmd_convert(a):
    rows = featurize_records(read_zeek(a.input), a.window)
    Path(a.output).parent.mkdir(parents=True, exist_ok=True)
    names = FEATURES + ["ts", "tdet", "uid", "src", "dst"]
    with open(a.output, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=names + ["attack"])
        w.writeheader()
        for r in rows:
            w.writerow({**{k: r[k] for k in names}, "attack": a.label})
    print(f"wrote {len(rows)} flows to {a.output}")


def cmd_pcap(a):
    from .pcap_flows import convert
    print(json.dumps(convert(a.input, a.output, a.idle)))


def cmd_check(a):
    data = load_manifest(a.manifest, a.window)
    for role, flows in data.items():
        print(f"{role:5} flows={len(flows):7d} attack={int(flows.y.sum()):7d} sessions={sorted(set(flows.session.tolist()))}")
    for role in ("test",):
        for sid, m in data[role].meta.items():
            print(f"  {sid}: span={m['span_s']} s benign={m['benign_s']} s windows={m['windows']}")


def cmd_train(a):
    from .experiment import fit_models, make_bundle
    data = load_manifest(a.manifest, a.window, only_roles={"train", "val"})
    feats = a.features.split(",") if a.features else list(FEATURES)
    pre, models = fit_models(data["train"], data["val"], feats, a.seed, a.trees, a.hidden, a.epochs, a.rule, a.param)
    cfg = {"seed": a.seed, "trees": a.trees, "hidden": a.hidden, "epochs": a.epochs, "rule": a.rule, "param": a.param,
           "window_s": a.window, "features": feats}
    Path(a.model).parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(make_bundle(pre, models, cfg, data["train"], data["val"]), a.model)
    print(json.dumps({"saved": a.model, "train_rows": len(data["train"]), "val_rows": len(data["val"]),
                      "thresholds": {k: v.threshold for k, v in models.items()},
                      "train_seconds": {k: v.train_seconds for k, v in models.items()}}, indent=2))


def cmd_evaluate(a):
    from .experiment import evaluate
    feats = a.features.split(",") if a.features else None
    s = evaluate(a.manifest, a.out, a.seeds, feats, a.trees, a.hidden, a.epochs, a.rule, a.param, a.window)
    print(Path(a.out, "results.md").read_text(encoding="utf-8"))


def cmd_ablate(a):
    from .experiment import ablate
    rows = ablate(a.manifest, a.out, a.seeds, a.window, a.trees, a.hidden, a.epochs)
    print(f"wrote {len(rows)} ablation rows to {a.out}/ablation.csv")


def cmd_benchmark(a):
    from .resources import benchmark
    bundle = joblib.load(a.model)
    data = load_manifest(a.manifest, bundle["config"].get("window_s", 10.0), only_roles={"test"})
    X = data["test"].X
    rep = benchmark(a.model, X, a.idle, a.load, a.power_csv, a.power_idle_w, a.power_load_w)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(json.dumps(rep, indent=2))


def cmd_monitor(a):
    from .monitor import monitor
    stats = monitor(a.log, a.model, a.alerts, a.poll, a.once, not a.tail_only, a.max_seconds, a.only_model, 3, a.max_explain_per_s)
    print(json.dumps(stats))


def cmd_tflite(a):
    from .tflite_ae import train_and_export
    bundle = joblib.load(a.model)
    data = load_manifest(a.manifest, bundle["config"].get("window_s", 10.0), only_roles={"train", "val"})
    pre = bundle["preprocessor"]
    res = train_and_export(pre.transform(data["train"].X), pre.transform(data["val"].X), a.out, a.hidden, a.epochs)
    print(json.dumps(res, indent=2))


def build():
    p = argparse.ArgumentParser(prog="ddosdetect", description=__doc__)
    sub = p.add_subparsers(dest="cmd", required=True)

    def common(sp, models=True):
        sp.add_argument("--manifest", required=True)
        sp.add_argument("--window", type=float, default=10.0, help="feature window in seconds")
        if models:
            sp.add_argument("--features", help="comma-separated feature subset (default all 12)")
            sp.add_argument("--trees", type=int, default=100)
            sp.add_argument("--hidden", type=int, default=8)
            sp.add_argument("--epochs", type=int, default=200)
            sp.add_argument("--rule", default="quantile", choices=["quantile", "mean_std", "max"])
            sp.add_argument("--param", type=float, default=0.99)

    s = sub.add_parser("convert", help="Zeek conn.log -> feature CSV"); s.add_argument("--input", required=True)
    s.add_argument("--output", required=True); s.add_argument("--label", default="benign"); s.add_argument("--window", type=float, default=10.0)
    s.set_defaults(fn=cmd_convert)
    s = sub.add_parser("pcap2flows", help="pcap -> Zeek-style conn.log without Zeek"); s.add_argument("--input", required=True)
    s.add_argument("--output", required=True); s.add_argument("--idle", type=float, default=60.0); s.set_defaults(fn=cmd_pcap)
    s = sub.add_parser("check", help="load a manifest and print row counts and attack windows"); common(s, False); s.set_defaults(fn=cmd_check)
    s = sub.add_parser("train", help="benign-only training and threshold calibration"); common(s)
    s.add_argument("--model", required=True); s.add_argument("--seed", type=int, default=42); s.set_defaults(fn=cmd_train)
    s = sub.add_parser("evaluate", help="train per seed and evaluate on test sessions"); common(s)
    s.add_argument("--out", required=True); s.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44]); s.set_defaults(fn=cmd_evaluate)
    s = sub.add_parser("ablate", help="feature groups, AE size, trees, window, threshold rule"); common(s)
    s.add_argument("--out", required=True); s.add_argument("--seeds", type=int, nargs="+", default=[42]); s.set_defaults(fn=cmd_ablate)
    s = sub.add_parser("benchmark", help="Pi latency, throughput, CPU, RAM, temperature, power"); s.add_argument("--manifest", required=True)
    s.add_argument("--model", required=True); s.add_argument("--out", required=True)
    s.add_argument("--idle", type=float, default=30); s.add_argument("--load", type=float, default=60)
    s.add_argument("--power-csv"); s.add_argument("--power-idle-w", type=float); s.add_argument("--power-load-w", type=float)
    s.set_defaults(fn=cmd_benchmark)
    s = sub.add_parser("monitor", help="read-only alerting on a Zeek conn.log"); s.add_argument("--log", required=True)
    s.add_argument("--model", required=True); s.add_argument("--alerts", required=True); s.add_argument("--poll", type=float, default=1.0)
    s.add_argument("--once", action="store_true", help="process the file to the end and exit (replay)")
    s.add_argument("--tail-only", action="store_true", help="skip existing content, only score new lines")
    s.add_argument("--max-seconds", type=float); s.add_argument("--only-model", nargs="+"); s.add_argument("--max-explain-per-s", type=int, default=20); s.set_defaults(fn=cmd_monitor)
    s = sub.add_parser("export-tflite", help="optional TensorFlow Lite autoencoder (needs tensorflow)"); s.add_argument("--manifest", required=True)
    s.add_argument("--model", required=True); s.add_argument("--out", required=True)
    s.add_argument("--hidden", type=int, default=8); s.add_argument("--epochs", type=int, default=100); s.set_defaults(fn=cmd_tflite)
    return p


def main(argv=None):
    a = build().parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
