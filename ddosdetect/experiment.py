"""Training, evaluation over seeds, explanation stability and ablations."""
from __future__ import annotations

import csv
import json
import platform
import time
from pathlib import Path

import joblib
import numpy as np
import sklearn

from .data import load_manifest
from .features import ATTACKS, FEATURES, GROUPS
from .metrics import summarise
from .models import Preprocessor, make_detectors


def fit_models(train, val, features, seed, trees, hidden, epochs, rule, param):
    """Benign-only fit; thresholds from benign validation rows."""
    pre = Preprocessor(features).fit(train.X)
    Xt, Xv = pre.transform(train.X), pre.transform(val.X)
    models = {}
    for det in make_detectors(seed, trees, hidden, epochs):
        t0 = time.perf_counter()
        det.fit(Xt)
        det.train_seconds = time.perf_counter() - t0
        det.calibrate(det.score(Xv), rule, param)
        models[det.name] = det
    return pre, models


def make_bundle(pre, models, cfg, train, val):
    return {
        "features": pre.features, "preprocessor": pre, "models": models, "config": cfg,
        "train_rows": int(len(train)), "val_rows": int(len(val)),
        "policy": "benign-only training; thresholds calibrated on benign validation rows",
        "environment": {"python": platform.python_version(), "sklearn": sklearn.__version__,
                        "numpy": np.__version__, "machine": platform.machine()},
    }


def run_once(data, features, seed, trees=100, hidden=8, epochs=200, rule="quantile", param=0.99, explain=True):
    pre, models = fit_models(data["train"], data["val"], features, seed, trees, hidden, epochs, rule, param)
    test = data["test"]
    Xs = pre.transform(test.X)
    results, explanations = {}, {}
    for name, det in models.items():
        t0 = time.perf_counter()
        scores = det.score(Xs)
        elapsed = time.perf_counter() - t0
        res = summarise(test, scores, det.threshold)
        res["train_seconds"] = det.train_seconds
        res["score_ms_per_flow_batch"] = elapsed / max(len(test), 1) * 1000
        results[name] = res
        if explain:
            explanations[name] = explain_by_attack(det, test, Xs, features, scores)
    return pre, models, results, explanations


def explain_by_attack(det, test, Xs, features, scores):
    """Mean per-feature contribution over attack flows of each type (RQ3)."""
    out = {}
    for a in ATTACKS:
        m = test.attack == a
        if m.any():
            contrib = det.explain(Xs[m])
            mean = contrib.mean(axis=0)
            out[a] = {f: float(v) for f, v in zip(features, mean)}
    return out


def _agg(values):
    vals = [v for v in values if v is not None]
    if not vals:
        return None
    return {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "n": len(vals)}


SCALAR_KEYS = ["precision", "recall", "f1", "fpr", "roc_auc", "average_precision", "false_alarms",
               "false_alarms_per_benign_hour", "delay_mean_s", "delay_median_s", "train_seconds", "windows_missed"]


def aggregate(per_seed):
    """per_seed: list of {model: result}. Returns mean and std over seeds."""
    agg = {}
    for model in per_seed[0]:
        runs = [s[model] for s in per_seed]
        entry = {k: _agg([r.get(k) for r in runs]) for k in SCALAR_KEYS}
        entry["by_attack"] = {a: _agg([r["by_attack"].get(a, {}).get("recall") for r in runs])
                              for a in ATTACKS if any(a in r["by_attack"] for r in runs)}
        agg[model] = entry
    return agg


def top_k(vec: dict, k=3):
    return [f for f, _ in sorted(vec.items(), key=lambda kv: -kv[1])[:k]]


def explanation_stability(expl_per_seed, k=3):
    """Mean pairwise top-k overlap (Jaccard) of the feature ranking across seeds, per model and attack."""
    out = {}
    for model in expl_per_seed[0]:
        out[model] = {}
        for a in expl_per_seed[0][model]:
            tops = [set(top_k(e[model][a], k)) for e in expl_per_seed if a in e[model]]
            sims = [len(x & y) / len(x | y) for i, x in enumerate(tops) for y in tops[i + 1:]]
            mean_vec = {f: float(np.mean([e[model][a][f] for e in expl_per_seed if a in e[model]])) for f in expl_per_seed[0][model][a]}
            out[model][a] = {"top_features": top_k(mean_vec, k), "jaccard_across_seeds": float(np.mean(sims)) if sims else None}
    return out


def evaluate(manifest, out_dir, seeds=(42, 43, 44), features=None, trees=100, hidden=8, epochs=200,
             rule="quantile", param=0.99, window_s=10.0):
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    features = list(features or FEATURES)
    data = load_manifest(manifest, window_s)
    if not len(data["train"]) or not len(data["val"]) or not len(data["test"]):
        raise ValueError("manifest needs at least one train, one val and one test session")
    per_seed, expl_seed, runs = [], [], {}
    for i, seed in enumerate(seeds):
        pre, models, results, expl = run_once(data, features, seed, trees, hidden, epochs, rule, param)
        per_seed.append(results); expl_seed.append(expl); runs[str(seed)] = results
        if i == 0:
            cfg = {"seed": seed, "trees": trees, "hidden": hidden, "epochs": epochs, "rule": rule, "param": param,
                   "window_s": window_s, "features": features}
            joblib.dump(make_bundle(pre, models, cfg, data["train"], data["val"]), out_dir / "bundle.joblib")
    summary = {
        "config": {"seeds": list(seeds), "features": features, "trees": trees, "hidden": hidden, "epochs": epochs,
                   "rule": rule, "param": param, "window_s": window_s},
        "rows": {k: int(len(v)) for k, v in data.items()},
        "per_seed": runs, "aggregate": aggregate(per_seed),
        "explanation_stability": explanation_stability(expl_seed),
        "explanations_seed0": expl_seed[0],
    }
    (out_dir / "results.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_tables(summary, out_dir)
    return summary


def _fmt(cell, digits=4):
    if cell is None:
        return "n/a"
    return f"{cell['mean']:.{digits}f} ± {cell['std']:.{digits}f}"


def write_tables(summary, out_dir: Path):
    agg = summary["aggregate"]
    cols = ["precision", "recall", "f1", "roc_auc", "fpr", "false_alarms_per_benign_hour", "delay_median_s"]
    with open(out_dir / "results_summary.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["model"] + [f"{c}_{s}" for c in cols for s in ("mean", "std")])
        for model, e in agg.items():
            w.writerow([model] + [x for c in cols for x in ((e[c]["mean"], e[c]["std"]) if e[c] else ("", ""))])
    lines = ["| Model | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
    for model, e in agg.items():
        lines.append(f"| {model} | " + " | ".join(_fmt(e[c]) for c in cols) + " |")
    lines += ["", "Recall per attack type (mean ± std over seeds):", "",
              "| Model | " + " | ".join(ATTACKS) + " |", "|---|" + "---|" * len(ATTACKS)]
    for model, e in agg.items():
        lines.append(f"| {model} | " + " | ".join(_fmt(e["by_attack"].get(a)) for a in ATTACKS) + " |")
    (out_dir / "results.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def ablate(manifest, out_dir, seeds=(42,), base_window=10.0, trees=100, hidden=8, epochs=200):
    """RQ4: feature groups, autoencoder size, trees, window length, threshold rule."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cache = {}

    def data_for(w):
        if w not in cache:
            cache[w] = load_manifest(manifest, w)
        return cache[w]

    variants = [("baseline", {})]
    for g, cols in GROUPS.items():
        variants.append((f"drop_group:{g}", {"features": [f for f in FEATURES if f not in cols]}))
    variants += [(f"ae_hidden:{h}", {"hidden": h}) for h in (2, 4, 8, 16)]
    variants += [(f"trees:{t}", {"trees": t}) for t in (50, 100, 200)]
    variants += [(f"window_s:{w}", {"window_s": w}) for w in (1.0, 5.0, 10.0, 30.0)]
    variants += [("rule:q0.95", {"rule": "quantile", "param": 0.95}), ("rule:q0.99", {"rule": "quantile", "param": 0.99}),
                 ("rule:q0.999", {"rule": "quantile", "param": 0.999}), ("rule:mean+3sd", {"rule": "mean_std", "param": 3.0}),
                 ("rule:mean+4sd", {"rule": "mean_std", "param": 4.0})]
    rows = []
    for label, over in variants:
        kw = dict(features=list(FEATURES), trees=trees, hidden=hidden, epochs=epochs, rule="quantile", param=0.99)
        window = over.pop("window_s", base_window)
        kw.update(over)
        data = data_for(window)
        per_seed = [run_once(data, kw["features"], s, kw["trees"], kw["hidden"], kw["epochs"], kw["rule"], kw["param"], explain=False)[2]
                    for s in seeds]
        for model, e in aggregate(per_seed).items():
            rows.append({"variant": label, "model": model,
                         **{k: (e[k]["mean"] if e[k] else None) for k in ("precision", "recall", "f1", "roc_auc", "fpr", "false_alarms_per_benign_hour", "delay_median_s")}})
    with open(out_dir / "ablation.csv", "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (out_dir / "ablation.json").write_text(json.dumps(rows, indent=2), encoding="utf-8")
    return rows
