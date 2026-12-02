"""Session manifest, ground-truth labelling and dataset loaders.

A manifest is a JSON file that lists capture sessions and the role of each one
(train, val, test). Training and validation sessions must be benign. Test
sessions carry ground-truth attack windows so that labels, false alarms per
benign hour and detection delay can be computed from timestamps.
"""
from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List

import numpy as np

from .features import ATTACKS, FEATURES, FlowFeaturizer, _num, read_zeek


@dataclass
class Flows:
    X: np.ndarray
    y: np.ndarray                 # 1 = attack, 0 = benign
    attack: np.ndarray            # "benign" or syn/udp/http/icmp
    session: np.ndarray
    ts: np.ndarray
    tdet: np.ndarray
    uid: np.ndarray
    src: np.ndarray
    dst: np.ndarray
    meta: Dict[str, dict] = field(default_factory=dict)   # per session: span, windows

    def __len__(self):
        return len(self.y)

    def take(self, mask):
        return Flows(self.X[mask], self.y[mask], self.attack[mask], self.session[mask], self.ts[mask],
                     self.tdet[mask], self.uid[mask], self.src[mask], self.dst[mask], self.meta)


def concat(parts: List[Flows]) -> Flows:
    meta = {}
    for p in parts:
        meta.update(p.meta)
    if not parts:
        return Flows(np.zeros((0, len(FEATURES))), *[np.array([]) for _ in range(8)], meta=meta)
    cat = lambda name: np.concatenate([getattr(p, name) for p in parts])
    return Flows(cat("X"), cat("y"), cat("attack"), cat("session"), cat("ts"), cat("tdet"),
                 cat("uid"), cat("src"), cat("dst"), meta)


def _empty_flows():
    return Flows(np.zeros((0, len(FEATURES))), np.zeros(0, int), np.array([], dtype=object), np.array([], dtype=object),
                 np.zeros(0), np.zeros(0), np.array([], dtype=object), np.array([], dtype=object),
                 np.array([], dtype=object))


def _label_zeek(rows, entry):
    attack = entry.get("attack", "benign")
    windows = [tuple(w) for w in entry.get("windows", [])]
    attackers = set(entry.get("attacker_ips", []))
    y = np.zeros(len(rows), dtype=int)
    if attack != "benign":
        if not windows:
            raise ValueError(f"session {entry['id']}: attack sessions need 'windows' (ground-truth start/end epoch seconds)")
        for i, r in enumerate(rows):
            in_window = any(a <= r["ts"] <= b for a, b in windows)
            if in_window and (not attackers or r["src"] in attackers):
                y[i] = 1
    return y


def load_zeek_session(entry, base: Path, window_s: float) -> Flows:
    path = base / entry["path"]
    records = sorted(read_zeek(path), key=lambda r: _num(r.get("ts")))
    featurizer = FlowFeaturizer(window_s)
    rows = [featurizer.push(r) for r in records]
    if not rows:
        raise ValueError(f"no connection records in {path}")
    y = _label_zeek(rows, entry)
    attack = np.where(y == 1, entry.get("attack", "benign"), "benign").astype(object)
    ts = np.array([r["ts"] for r in rows]); tdet = np.array([r["tdet"] for r in rows])
    span = float(tdet.max() - ts.min())
    windows = [tuple(w) for w in entry.get("windows", [])]
    attack_seconds = sum(max(0.0, min(b, tdet.max()) - max(a, ts.min())) for a, b in windows)
    return Flows(
        X=np.array([[r[f] for f in FEATURES] for r in rows], dtype=float), y=y, attack=attack,
        session=np.full(len(rows), entry["id"], dtype=object), ts=ts, tdet=tdet,
        uid=np.array([r["uid"] for r in rows], dtype=object), src=np.array([r["src"] for r in rows], dtype=object),
        dst=np.array([r["dst"] for r in rows], dtype=object),
        meta={entry["id"]: {"span_s": span, "attack_s": attack_seconds, "benign_s": max(span - attack_seconds, 0.0),
                            "attack": entry.get("attack", "benign"), "windows": windows}})


def load_feature_csv(entry, base: Path) -> Flows:
    """A CSV that already has the 12 feature columns (plus optional label/attack/ts/tdet/uid/src/dst)."""
    rows = list(csv.DictReader(open(base / entry["path"], encoding="utf-8")))
    if not rows:
        raise ValueError(f"empty file {entry['path']}")
    X = np.array([[_num(r.get(f), np.nan) for f in FEATURES] for r in rows], dtype=float)
    attack_name = entry.get("attack", "benign")
    label = np.array([r.get("attack") or r.get("label") or attack_name for r in rows], dtype=object)
    attack = np.array([a if a in ATTACKS else "benign" for a in label], dtype=object)
    y = (attack != "benign").astype(int)
    ts = np.array([_num(r.get("ts"), i) for i, r in enumerate(rows)])
    tdet = np.array([_num(r.get("tdet"), t) for r, t in zip(rows, ts)])
    return Flows(X, y, attack, np.full(len(rows), entry["id"], dtype=object), ts, tdet,
                 np.array([r.get("uid", "") for r in rows], dtype=object),
                 np.array([r.get("src", r.get("id_orig_h", "")) for r in rows], dtype=object),
                 np.array([r.get("dst", r.get("id_resp_h", "")) for r in rows], dtype=object),
                 meta={entry["id"]: {"span_s": None, "attack_s": None, "benign_s": None, "attack": attack_name, "windows": []}})


def _cic_value(spec, row):
    if spec is None:
        return np.nan
    scale = spec.get("scale", 1.0)
    if "col" in spec:
        return _num(row.get(spec["col"]), np.nan) * scale
    if "ratio" in spec:
        a, b = spec["ratio"]
        return _num(row.get(a), np.nan) / max(_num(row.get(b), 0.0), spec.get("floor", 1e-6)) * scale
    if "max" in spec:
        return max(_num(row.get(c), 0.0) for c in spec["max"]) * scale
    raise ValueError(f"bad mapping {spec}")


def load_cic_csv(entry, base: Path, mapping_path: Path, benign_only: bool) -> Flows:
    """Maps a CIC-IoT2023-style CSV onto the common schema. Check configs/cic_iot2023_columns.json
    against the header of the CSV you downloaded: the mapping is a documented approximation."""
    cfg = json.loads(mapping_path.read_text(encoding="utf-8"))
    cols = cfg["features"]
    labels_map = cfg["labels"]
    rows, missing = [], set()
    with open(base / entry["path"], encoding="utf-8") as fh:
        reader = csv.DictReader(fh)
        header = set(reader.fieldnames or [])
        needed = {c for s in cols.values() if s for k in ("col",) if k in s for c in [s[k]]}
        needed |= {c for s in cols.values() if s for k in ("ratio", "max") if k in s for c in s[k]}
        missing = (needed | {cfg["label_column"]}) - header
        if missing:
            raise ValueError(f"CSV header lacks columns {sorted(missing)}; edit the mapping file")
        for r in reader:
            lab = str(r[cfg["label_column"]]).lower()
            kind = next((v for k, v in labels_map.items() if k in lab), "other")
            if benign_only and kind != "benign":
                continue
            if kind == "other":
                continue
            rows.append((r, kind))
    if not rows:
        raise ValueError(f"no usable rows in {entry['path']}")
    X = np.array([[_cic_value(cols[f], r) for f in FEATURES] for r, _ in rows], dtype=float)
    attack = np.array([k for _, k in rows], dtype=object)
    n = len(rows)
    return Flows(X, (attack != "benign").astype(int), attack, np.full(n, entry["id"], dtype=object),
                 np.arange(n, dtype=float), np.arange(n, dtype=float), np.array([""] * n, dtype=object),
                 np.array([""] * n, dtype=object), np.array([""] * n, dtype=object),
                 meta={entry["id"]: {"span_s": None, "attack_s": None, "benign_s": None, "attack": "mixed", "windows": []}})


def load_manifest(manifest_path, window_s: float = 10.0, only_roles=None):
    """Returns {"train": Flows, "val": Flows, "test": Flows}."""
    manifest_path = Path(manifest_path)
    base = manifest_path.parent
    spec = json.loads(manifest_path.read_text(encoding="utf-8"))
    out = {"train": [], "val": [], "test": []}
    for entry in spec["sessions"]:
        role = entry["role"]
        if role not in out:
            raise ValueError(f"session {entry['id']}: role must be train, val or test")
        if only_roles and role not in only_roles:
            continue
        fmt = entry.get("format", "zeek")
        if role in ("train", "val") and entry.get("attack", "benign") != "benign" and fmt != "cic_csv":
            raise ValueError(f"session {entry['id']}: {role} sessions must be benign (benign-only training policy)")
        if fmt == "zeek":
            flows = load_zeek_session(entry, base, window_s)
        elif fmt == "features_csv":
            flows = load_feature_csv(entry, base)
        elif fmt == "cic_csv":
            mapping = base / entry.get("mapping", "configs/cic_iot2023_columns.json")
            if not mapping.exists():
                mapping = Path(__file__).resolve().parents[1] / "configs" / "cic_iot2023_columns.json"
            flows = load_cic_csv(entry, base, mapping, benign_only=role in ("train", "val"))
        else:
            raise ValueError(f"unknown format {fmt}")
        if role in ("train", "val") and flows.y.any():
            raise ValueError(f"session {entry['id']}: attack rows found in a {role} session")
        out[role].append(flows)
    return {k: concat(v) if v else _empty_flows() for k, v in out.items()}
