"""Flow parsing and the common 12-feature schema.

Reads Zeek conn.log files (JSON lines or the default tab-separated format) and
turns every connection record into one feature row. Window features are causal
(they only look at flows that started before the current one) and are computed
the same way whether flows arrive in one batch or one by one, so training and
live monitoring see identical values.

Nothing in this module opens a socket or sends traffic.
"""
from __future__ import annotations

import json
import math
from collections import Counter, deque
from typing import Dict, Iterator, Optional

FEATURES = [
    "packets_per_second", "bytes_per_second", "mean_packet_bytes", "flow_duration_ms",
    "syn_ratio", "udp_ratio", "icmp_ratio", "http_ratio", "inter_arrival_ms",
    "up_down_ratio", "active_hosts", "mqtt_modbus_ratio",
]
# Heavy-tailed features get log1p before scaling.
SKEWED = {
    "packets_per_second", "bytes_per_second", "mean_packet_bytes", "flow_duration_ms",
    "inter_arrival_ms", "up_down_ratio", "active_hosts",
}
# Feature groups used by the ablation study.
GROUPS = {
    "volume": ["packets_per_second", "bytes_per_second", "mean_packet_bytes", "up_down_ratio"],
    "timing": ["flow_duration_ms", "inter_arrival_ms"],
    "flag": ["syn_ratio"],
    "protocol": ["udp_ratio", "icmp_ratio", "http_ratio", "mqtt_modbus_ratio"],
    "topology": ["active_hosts"],
}
ATTACKS = ["syn", "udp", "http", "icmp"]
OT_PORTS = {1883, 8883, 502}
MIN_DURATION_S = 1e-3


def _num(value, default=0.0) -> float:
    try:
        x = float(value)
    except (TypeError, ValueError):
        return default
    return x if math.isfinite(x) else default


class ZeekParser:
    """Line-by-line Zeek parser that understands JSON and TSV logs."""

    def __init__(self) -> None:
        self.fields: Optional[list] = None

    def feed(self, line: str) -> Optional[dict]:
        line = line.rstrip("\r\n")
        if not line:
            return None
        if line.startswith("#"):
            if line.startswith("#fields"):
                self.fields = line.split("\t")[1:]
            return None
        if line[0] == "{":
            try:
                return json.loads(line)
            except json.JSONDecodeError:
                return None
        if self.fields:
            parts = line.split("\t")
            return {k: v for k, v in zip(self.fields, parts) if v not in ("-", "(empty)")}
        return None


def read_zeek(path) -> Iterator[dict]:
    parser = ZeekParser()
    with open(path, encoding="utf-8", errors="replace") as handle:
        for line in handle:
            record = parser.feed(line)
            if record is not None:
                yield record


class FlowFeaturizer:
    """Turns Zeek connection records into feature rows, one record at a time."""

    def __init__(self, window_s: float = 10.0) -> None:
        self.window_s = float(window_s)
        self.window: deque = deque()
        self.counts = Counter()
        self.hosts: Counter = Counter()
        self.last_seen: Dict[str, float] = {}
        self.latest = -math.inf

    def _expire(self, now: float) -> None:
        horizon = now - self.window_s
        while self.window and self.window[0][0] < horizon:
            _, origin, flags = self.window.popleft()
            for name in flags:
                self.counts[name] -= 1
            self.hosts[origin] -= 1
            if self.hosts[origin] <= 0:
                del self.hosts[origin]

    def push(self, rec: dict) -> dict:
        ts = _num(rec.get("ts"))
        duration = max(_num(rec.get("duration")), MIN_DURATION_S)
        orig_pkts, resp_pkts = _num(rec.get("orig_pkts")), _num(rec.get("resp_pkts"))
        # Prefer IP-level byte counts (they include headers); fall back to payload bytes.
        orig_bytes = _num(rec["orig_ip_bytes"]) if "orig_ip_bytes" in rec else _num(rec.get("orig_bytes"))
        resp_bytes = _num(rec["resp_ip_bytes"]) if "resp_ip_bytes" in rec else _num(rec.get("resp_bytes"))
        packets = max(orig_pkts + resp_pkts, 1.0)
        total_bytes = orig_bytes + resp_bytes
        history = str(rec.get("history", ""))
        proto = str(rec.get("proto", "")).lower()
        service = str(rec.get("service", "")).lower()
        origin = str(rec.get("id.orig_h", ""))
        responder = str(rec.get("id.resp_h", ""))
        resp_port = int(_num(rec.get("id.resp_p"), -1))

        flags = []
        if "S" in history and "h" not in history:      # originator SYN never answered
            flags.append("syn")
        if proto == "udp":
            flags.append("udp")
        if proto.startswith("icmp"):
            flags.append("icmp")
        if "http" in service:
            flags.append("http")
        if service in ("mqtt", "modbus") or resp_port in OT_PORTS:
            flags.append("ot")

        self.latest = max(self.latest, ts)
        self._expire(self.latest)
        self.window.append((ts, origin, flags))
        for name in flags:
            self.counts[name] += 1
        self.hosts[origin] += 1
        n = len(self.window)

        previous = self.last_seen.get(origin)
        inter_arrival = max(ts - previous, 0.0) if previous is not None else 0.0
        self.last_seen[origin] = ts
        if len(self.last_seen) > 100_000:
            cutoff = self.latest - 10 * self.window_s
            self.last_seen = {k: v for k, v in self.last_seen.items() if v >= cutoff}

        return {
            "packets_per_second": packets / duration,
            "bytes_per_second": total_bytes / duration,
            "mean_packet_bytes": total_bytes / packets,
            "flow_duration_ms": duration * 1000.0,
            "syn_ratio": self.counts["syn"] / n,
            "udp_ratio": self.counts["udp"] / n,
            "icmp_ratio": self.counts["icmp"] / n,
            "http_ratio": self.counts["http"] / n,
            "inter_arrival_ms": inter_arrival * 1000.0,
            "up_down_ratio": orig_bytes / max(resp_bytes, 1.0),
            "active_hosts": float(len(self.hosts)),
            "mqtt_modbus_ratio": self.counts["ot"] / n,
            "ts": ts,
            "tdet": ts + (_num(rec.get("duration"))),
            "uid": str(rec.get("uid", "")),
            "src": origin,
            "dst": responder,
        }


def featurize_records(records, window_s: float = 10.0) -> list:
    """Batch helper: sorts by start time, then featurises in order."""
    ordered = sorted(records, key=lambda r: _num(r.get("ts")))
    featurizer = FlowFeaturizer(window_s)
    return [featurizer.push(r) for r in ordered]
