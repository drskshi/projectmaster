"""Builds small Zeek-format logs for the unit tests. These are test fixtures, not experimental data."""
import json
import random


def conn(ts, orig, resp, proto="tcp", service="mqtt", dur=0.5, op=6, rp=6, ob=400, rb=400, hist="ShADadFf", port=1883, uid=None):
    return {"ts": ts, "uid": uid or f"C{ts:.4f}{orig}", "id.orig_h": orig, "id.resp_h": resp, "id.resp_p": port, "proto": proto,
            "service": service, "duration": dur, "orig_pkts": op, "resp_pkts": rp, "orig_ip_bytes": ob, "resp_ip_bytes": rb, "history": hist}


def benign(n, t0, seed=1):
    rng = random.Random(seed)
    out, t = [], t0
    for _ in range(n):
        t += rng.uniform(0.2, 1.0)
        host = f"10.0.0.{rng.randint(2, 6)}"
        if rng.random() < 0.8:
            out.append(conn(t, host, "10.0.0.1", dur=rng.uniform(0.2, 2), op=rng.randint(4, 12), rp=rng.randint(4, 12),
                            ob=rng.randint(200, 900), rb=rng.randint(200, 900)))
        else:
            out.append(conn(t, host, "10.0.0.1", proto="udp", service="dns", port=53, dur=0.05, op=1, rp=1, ob=70, rb=120, hist=""))
    return out


def flood(kind, t0, t1, attacker="192.168.50.20", rate=200, seed=2):
    rng = random.Random(seed)
    out, t = [], t0
    while t < t1:
        t += rng.expovariate(rate)
        if kind == "syn":
            out.append(conn(t, attacker, "10.0.0.1", service="", dur=0, op=1, rp=0, ob=60, rb=0, hist="S", port=1883))
        elif kind == "udp":
            out.append(conn(t, attacker, "10.0.0.1", proto="udp", service="", dur=0.001, op=1, rp=0, ob=1200, rb=0, hist="", port=9999))
        elif kind == "icmp":
            out.append(conn(t, attacker, "10.0.0.1", proto="icmp", service="", dur=0.001, op=1, rp=0, ob=84, rb=0, hist="", port=8))
        elif kind == "http":
            out.append(conn(t, attacker, "10.0.0.1", service="http", dur=0.01, op=3, rp=1, ob=300, rb=60, hist="ShAdD", port=80))
    return out


def write_log(path, records, tsv=False):
    records = sorted(records, key=lambda r: r["ts"])
    with open(path, "w") as fh:
        if tsv:
            keys = list(records[0])
            fh.write("#separator \\x09\n#fields\t" + "\t".join(keys) + "\n")
            for r in records:
                fh.write("\t".join(str(r.get(k, "-")) for k in keys) + "\n")
        else:
            for r in records:
                fh.write(json.dumps(r) + "\n")
