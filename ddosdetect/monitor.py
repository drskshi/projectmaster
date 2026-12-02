"""Read-only monitor for a Zeek conn.log: scores new connections and writes explained alerts.

It tails the log (or replays a finished one with once=True). It never blocks,
drops or injects traffic.
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

import joblib
import numpy as np

from .features import FlowFeaturizer, FEATURES, ZeekParser


def monitor(log, bundle_path, alerts_path, poll=1.0, once=False, from_start=True, max_seconds=None, models=None, top_n=3, max_explain_per_s=20):
    bundle = joblib.load(bundle_path)
    pre = bundle["preprocessor"]
    detectors = {k: v for k, v in bundle["models"].items() if not models or k in models}
    featurizer = FlowFeaturizer(bundle["config"].get("window_s", 10.0))
    parser = ZeekParser()
    log = Path(log)
    out = Path(alerts_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    position = 0 if from_start else (log.stat().st_size if log.exists() else 0)
    stats = {"flows": 0, "alerts": 0, "alerts_without_explanation": 0}
    explained = {}   # (model, whole second) -> explanations already written; bounds CPU during a flood
    started = time.time()
    buffer = ""
    while True:
        if log.exists():
            size = log.stat().st_size
            if size < position:             # log rotated or truncated
                position, buffer, parser = 0, "", ZeekParser()
            with log.open(encoding="utf-8", errors="replace") as fh:
                fh.seek(position)
                chunk = fh.read()
                position = fh.tell()
            buffer += chunk
            lines = buffer.split("\n")
            buffer = lines.pop()            # keep an unfinished last line for the next poll
            for line in lines:
                rec = parser.feed(line)
                if rec is None:
                    continue
                row = featurizer.push(rec)
                stats["flows"] += 1
                x = pre.transform(np.array([[row[f] for f in FEATURES]]))
                for name, det in detectors.items():
                    score = float(det.score(x)[0])
                    if score > det.threshold:
                        slot = (name, int(row["ts"]))
                        top_features = None
                        if explained.get(slot, 0) < max_explain_per_s:
                            explained[slot] = explained.get(slot, 0) + 1
                            contrib = np.asarray(det.explain(x)[0], dtype=float)
                            top = np.argsort(contrib)[::-1][:top_n]
                            top_features = [{"feature": pre.features[int(i)], "contribution": float(contrib[int(i)])} for i in top]
                            if len(explained) > 10_000:
                                explained = {k: v for k, v in explained.items() if k[1] >= int(row["ts"]) - 5}
                        else:
                            stats["alerts_without_explanation"] += 1
                        alert = {"ts": row["ts"], "detected_at": row["tdet"], "model": name, "score": score,
                                 "threshold": det.threshold, "src": row["src"], "dst": row["dst"], "uid": row["uid"],
                                 "top_features": top_features}
                        with out.open("a", encoding="utf-8") as fh:
                            fh.write(json.dumps(alert) + "\n")
                        stats["alerts"] += 1
        if once:
            break
        if max_seconds is not None and time.time() - started > max_seconds:
            break
        time.sleep(poll)
    return stats
