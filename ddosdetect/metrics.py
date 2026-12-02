"""Detection metrics, false alarms per benign hour and detection delay."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score

from .features import ATTACKS


def _safe_auc(fn, y, s):
    return float(fn(y, s)) if len(set(y.tolist())) == 2 else None


def detection_delays(flows, pred):
    """Delay from the start of each ground-truth attack window to the first alert on an attack flow."""
    delays, missed = [], 0
    for sid, info in flows.meta.items():
        for a, b in info.get("windows", []):
            mask = (flows.session == sid) & (flows.y == 1) & (flows.ts >= a) & (flows.ts <= b)
            alerted = mask & (pred == 1)
            if not alerted.any():
                missed += 1
                continue
            delays.append(max(float(flows.tdet[alerted].min() - a), 0.0))
    return {
        "windows_detected": len(delays), "windows_missed": missed,
        "delay_mean_s": float(np.mean(delays)) if delays else None,
        "delay_median_s": float(np.median(delays)) if delays else None,
        "delay_max_s": float(np.max(delays)) if delays else None,
    }


def benign_hours(flows):
    seconds = [m["benign_s"] for m in flows.meta.values() if m.get("benign_s") is not None]
    return sum(seconds) / 3600.0 if seconds else None


def summarise(flows, scores, threshold):
    y = flows.y
    pred = (scores > threshold).astype(int)
    fa = int(((pred == 1) & (y == 0)).sum())
    n_benign = int((y == 0).sum())
    hours = benign_hours(flows)
    out = {
        "threshold": float(threshold),
        "n_flows": int(len(y)), "n_attack": int(y.sum()), "n_benign": n_benign,
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "fpr": float(fa / max(n_benign, 1)),
        "roc_auc": _safe_auc(roc_auc_score, y, scores),
        "average_precision": _safe_auc(average_precision_score, y, scores),
        "false_alarms": fa,
        "false_alarms_per_benign_hour": float(fa / hours) if hours else None,
        "by_attack": {}, "by_session": {},
    }
    for a in ATTACKS:
        m = flows.attack == a
        if m.any():
            out["by_attack"][a] = {"recall": float(pred[m].mean()), "n": int(m.sum())}
    for sid in flows.meta:
        m = flows.session == sid
        if m.any():
            sy = y[m]
            sp = pred[m]
            out["by_session"][sid] = {
                "n": int(m.sum()), "n_attack": int(sy.sum()),
                "recall": float(recall_score(sy, sp, zero_division=0)) if sy.any() else None,
                "fpr": float(((sp == 1) & (sy == 0)).sum() / max((sy == 0).sum(), 1)),
                "roc_auc": _safe_auc(roc_auc_score, sy, scores[m]),
            }
    out.update(detection_delays(flows, pred))
    return out
