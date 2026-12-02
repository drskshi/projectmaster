import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from fixtures import benign, flood, write_log
from ddosdetect.data import load_manifest
from ddosdetect.experiment import evaluate
from ddosdetect.features import FEATURES, FlowFeaturizer, featurize_records, read_zeek
from ddosdetect.monitor import monitor

T0 = 1_700_000_000


def build_workspace(tmp):
    tmp = Path(tmp)
    write_log(tmp / "b1.log", benign(500, T0, 1))
    write_log(tmp / "b2.log", benign(500, T0, 2))
    write_log(tmp / "bv.log", benign(400, T0, 3))
    sessions = [
        {"id": "b1", "path": "b1.log", "role": "train"}, {"id": "b2", "path": "b2.log", "role": "train"},
        {"id": "bv", "path": "bv.log", "role": "val"},
        {"id": "tb", "path": "tb.log", "role": "test"},
    ]
    write_log(tmp / "tb.log", benign(300, T0, 4))
    for kind in ("syn", "udp", "icmp", "http"):
        bg = benign(300, T0, 5)
        end = max(r["ts"] for r in bg)
        w = [T0 + 60, T0 + 90]
        write_log(tmp / f"{kind}.log", bg + flood(kind, w[0], w[1]))
        sessions.append({"id": f"t_{kind}", "path": f"{kind}.log", "role": "test", "attack": kind, "windows": [w],
                         "attacker_ips": ["192.168.50.20"]})
    (tmp / "manifest.json").write_text(json.dumps({"sessions": sessions}))
    return tmp / "manifest.json"


class FeatureTests(unittest.TestCase):
    def test_json_and_tsv_parse_identically(self):
        with tempfile.TemporaryDirectory() as d:
            recs = benign(30, T0)
            write_log(Path(d) / "a.json", recs); write_log(Path(d) / "a.tsv", recs, tsv=True)
            a = featurize_records(read_zeek(Path(d) / "a.json")); b = featurize_records(read_zeek(Path(d) / "a.tsv"))
            for x, y in zip(a, b):
                for f in FEATURES:
                    self.assertAlmostEqual(x[f], y[f], places=6)

    def test_streaming_equals_batch(self):
        recs = sorted(benign(80, T0) + flood("syn", T0 + 5, T0 + 8), key=lambda r: r["ts"])
        batch = featurize_records(recs)
        fz = FlowFeaturizer(10.0)
        stream = [fz.push(r) for r in recs]
        for x, y in zip(batch, stream):
            for f in FEATURES:
                self.assertEqual(x[f], y[f])

    def test_syn_flood_raises_syn_ratio(self):
        rows = featurize_records(benign(50, T0) + flood("syn", T0 + 5, T0 + 7))
        self.assertGreater(max(r["syn_ratio"] for r in rows), 0.5)
        self.assertEqual(rows[0]["syn_ratio"], 0.0)


class DataTests(unittest.TestCase):
    def test_labels_follow_windows_and_attacker(self):
        with tempfile.TemporaryDirectory() as d:
            data = load_manifest(build_workspace(d))
            t = data["test"]
            self.assertTrue(set(t.attack[t.y == 1]) == {"syn", "udp", "icmp", "http"})
            self.assertTrue(all(s == "192.168.50.20" for s in t.src[t.y == 1]))
            self.assertEqual(int(data["train"].y.sum()), 0)

    def test_attack_in_training_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            m = build_workspace(d)
            spec = json.loads(m.read_text()); spec["sessions"][0]["attack"] = "syn"; m.write_text(json.dumps(spec))
            with self.assertRaises(ValueError):
                load_manifest(m)


class EndToEndTests(unittest.TestCase):
    def test_evaluate_monitor_cycle(self):
        with tempfile.TemporaryDirectory() as d:
            m = build_workspace(d)
            out = Path(d) / "res"
            s = evaluate(m, out, seeds=(1, 2), epochs=40, trees=50)
            self.assertEqual(set(s["aggregate"]), {"statistical_baseline", "isolation_forest", "autoencoder"})
            for model, e in s["aggregate"].items():
                self.assertGreater(e["roc_auc"]["mean"], 0.8, model)
                self.assertIsNotNone(e["false_alarms_per_benign_hour"])
            self.assertTrue((out / "results.md").exists() and (out / "bundle.joblib").exists())
            alerts = Path(d) / "alerts.jsonl"
            stats = monitor(Path(d) / "syn.log", out / "bundle.joblib", alerts, once=True)
            self.assertGreater(stats["alerts"], 0)
            first = json.loads(alerts.read_text().splitlines()[0])
            self.assertEqual(len(first["top_features"]), 3)
            self.assertGreater(stats["alerts_without_explanation"], 0)  # explanation cap during the flood


if __name__ == "__main__":
    unittest.main()
