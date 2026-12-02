"""Raspberry Pi resource measurement: latency, throughput, CPU, memory, temperature, power.

Scoring recorded flows is the only workload. No traffic is generated or sent.
"""
from __future__ import annotations

import csv
import json
import os
import subprocess
import threading
import time
from pathlib import Path

import joblib
import numpy as np

try:
    import psutil
except ImportError:  # pragma: no cover
    psutil = None


def cpu_temp_c():
    for path in ("/sys/class/thermal/thermal_zone0/temp",):
        try:
            return int(Path(path).read_text().strip()) / 1000.0
        except (OSError, ValueError):
            pass
    return None


def throttled():
    try:
        out = subprocess.run(["vcgencmd", "get_throttled"], capture_output=True, text=True, timeout=3).stdout.strip()
        return out or None
    except (OSError, subprocess.SubprocessError):
        return None


class Sampler(threading.Thread):
    """Samples process CPU %, RSS and temperature once per second while a phase runs."""

    def __init__(self):
        super().__init__(daemon=True)
        self.stop_flag = threading.Event()
        self.samples = []
        self.proc = psutil.Process(os.getpid()) if psutil else None

    def run(self):
        if self.proc:
            self.proc.cpu_percent(None)
        while not self.stop_flag.wait(1.0):
            self.samples.append({
                "cpu_process_pct": self.proc.cpu_percent(None) if self.proc else None,
                "cpu_system_pct": psutil.cpu_percent(None) if psutil else None,
                "rss_mb": self.proc.memory_info().rss / 2**20 if self.proc else None,
                "temp_c": cpu_temp_c(),
            })

    def finish(self):
        self.stop_flag.set()
        self.join()
        out = {"n_samples": len(self.samples)}
        for key in ("cpu_process_pct", "cpu_system_pct", "rss_mb", "temp_c"):
            vals = [s[key] for s in self.samples if s[key] is not None]
            out[key] = {"mean": float(np.mean(vals)), "max": float(np.max(vals))} if vals else None
        return out


def power_from_csv(path, start, end):
    """Mean watts of a USB power-meter log with columns timestamp (epoch s) and watts."""
    vals = []
    with open(path, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            t = float(r["timestamp"])
            if start <= t <= end:
                vals.append(float(r["watts"]))
    return float(np.mean(vals)) if vals else None


def benchmark(bundle_path, flows_X, idle_s=30, load_s=60, power_csv=None, power_idle_w=None, power_load_w=None):
    bundle = joblib.load(bundle_path)
    pre = bundle["preprocessor"]
    Xs = pre.transform(flows_X)
    report = {"environment": bundle["environment"], "n_flows": int(len(Xs)), "temp_start_c": cpu_temp_c(),
              "throttled_start": throttled(), "model_bytes": os.path.getsize(bundle_path), "phases": {}, "models": {}}

    # idle phase
    s = Sampler(); t0 = time.time(); s.start(); time.sleep(idle_s); t1 = time.time()
    report["phases"]["idle"] = {**s.finish(), "start": t0, "end": t1}

    # per-model latency: one flow at a time (gateway-like) and in batches of 256
    for name, det in bundle["models"].items():
        sample = Xs[: min(len(Xs), 500)]
        single = []
        for row in sample:
            a = time.perf_counter(); det.score(row[None, :]); single.append((time.perf_counter() - a) * 1000)
        batch = []
        for i in range(0, len(Xs), 256):
            chunk = Xs[i:i + 256]
            a = time.perf_counter(); det.score(chunk); batch.append((time.perf_counter() - a) * 1000 / len(chunk))
        report["models"][name] = {
            "latency_single_ms": {"mean": float(np.mean(single)), "p95": float(np.percentile(single, 95)), "max": float(np.max(single))},
            "latency_batch256_ms_per_flow": float(np.mean(batch)),
            "throughput_flows_per_s_batch": float(1000.0 / np.mean(batch)),
        }

    # loaded phase: score everything repeatedly with all models for load_s seconds
    s = Sampler(); t0 = time.time(); s.start(); count = 0
    while time.time() - t0 < load_s:
        for det in bundle["models"].values():
            det.score(Xs)
        count += len(Xs) * len(bundle["models"])
    t1 = time.time()
    report["phases"]["load"] = {**s.finish(), "start": t0, "end": t1, "flows_scored": count,
                                "flows_per_s": count / (t1 - t0)}
    report["temp_end_c"] = cpu_temp_c(); report["throttled_end"] = throttled()

    for phase, manual in (("idle", power_idle_w), ("load", power_load_w)):
        ph = report["phases"][phase]
        ph["power_w"] = power_from_csv(power_csv, ph["start"], ph["end"]) if power_csv else manual
    if report["phases"]["idle"]["power_w"] is not None and report["phases"]["load"]["power_w"] is not None:
        report["power_delta_w"] = report["phases"]["load"]["power_w"] - report["phases"]["idle"]["power_w"]
    return report
