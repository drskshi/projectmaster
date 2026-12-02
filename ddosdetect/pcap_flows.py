"""Pure-Python pcap -> Zeek-style conn records (no Zeek, no third-party packages).

Use this where Zeek cannot be installed (for example 32-bit Kali on a Raspberry Pi 3B+).
Reads classic pcap files written by tcpdump (Ethernet, Linux cooked or raw IPv4), groups
packets into bidirectional flows and writes one JSON line per flow with the fields the
pipeline reads: ts, uid, id.orig_h, id.resp_h, id.resp_p, proto, service, duration,
orig_pkts, resp_pkts, orig_ip_bytes, resp_ip_bytes, history.

Differences from Zeek: the service is guessed from the responder port, not from payload
analysis; IPv6 and non-IP packets are skipped (counted); a flow ends on FIN/RST or after
`idle_s` seconds without packets. Report this when describing the flow extractor.
"""
from __future__ import annotations

import json
import socket
import struct
from typing import Dict, Iterator, Tuple

PORT_SERVICE = {80: "http", 8080: "http", 8000: "http", 443: "ssl", 1883: "mqtt", 8883: "mqtt", 502: "modbus", 53: "dns"}
TCP_FLAGS = [(0x02, "S"), (0x10, "A"), (0x01, "F"), (0x04, "R")]


def _packets(fh) -> Iterator[Tuple[float, int, bytes]]:
    head = fh.read(24)
    if len(head) < 24:
        raise ValueError("not a pcap file (too short)")
    magic = head[:4]
    table = {b"\xd4\xc3\xb2\xa1": ("<", 1e-6), b"\xa1\xb2\xc3\xd4": (">", 1e-6),
             b"\x4d\x3c\xb2\xa1": ("<", 1e-9), b"\xa1\xb2\x3c\x4d": (">", 1e-9)}
    if magic not in table:
        raise ValueError("unsupported capture format; write classic pcap with tcpdump -w (pcapng is not supported)")
    endian, unit = table[magic]
    linktype = struct.unpack(endian + "I", head[20:24])[0]
    while True:
        rec = fh.read(16)
        if len(rec) < 16:
            return
        sec, frac, caplen, _ = struct.unpack(endian + "IIII", rec)
        yield sec + frac * unit, linktype, fh.read(caplen)


def _ip_payload(linktype: int, data: bytes):
    if linktype == 1:
        if len(data) < 14:
            return None
        ethertype, off = struct.unpack("!H", data[12:14])[0], 14
        while ethertype in (0x8100, 0x88A8) and len(data) >= off + 4:   # VLAN tags
            ethertype, off = struct.unpack("!H", data[off + 2:off + 4])[0], off + 4
        if ethertype != 0x0800:
            return None
        return data[off:]
    if linktype == 113:
        return data[16:] if len(data) > 16 and struct.unpack("!H", data[14:16])[0] == 0x0800 else None
    if linktype in (101, 12):
        return data
    raise ValueError(f"unsupported link type {linktype}")


def payload_len(ip, ihl, l4):
    total = struct.unpack("!H", ip[2:4])[0]
    return max(total - ihl - ((l4[12] >> 4) * 4), 0) if len(l4) >= 13 else 0


class _Flow:
    __slots__ = ("start", "last", "orig", "resp", "oport", "rport", "proto", "op", "rp", "ob", "rb", "hist", "done")

    def __init__(self, ts, orig, resp, oport, rport, proto):
        self.start = self.last = ts
        self.orig, self.resp, self.oport, self.rport, self.proto = orig, resp, oport, rport, proto
        self.op = self.rp = self.ob = self.rb = 0
        self.hist = ""
        self.done = False


def convert(pcap_path, out_path, idle_s: float = 60.0) -> Dict[str, int]:
    stats = {"packets": 0, "skipped": 0, "flows": 0}
    active: Dict[tuple, _Flow] = {}
    counter = 0

    def emit(f: _Flow, out):
        nonlocal counter
        counter += 1
        service = PORT_SERVICE.get(f.rport, "") if f.proto != "icmp" else ""
        rec = {"ts": round(f.start, 6), "uid": f"P{counter:08d}", "id.orig_h": f.orig, "id.orig_p": f.oport,
               "id.resp_h": f.resp, "id.resp_p": f.rport, "proto": f.proto, "duration": round(f.last - f.start, 6),
               "orig_pkts": f.op, "resp_pkts": f.rp, "orig_ip_bytes": f.ob, "resp_ip_bytes": f.rb}
        if service:
            rec["service"] = service
        if f.proto == "tcp":
            rec["history"] = f.hist
        out.write(json.dumps(rec) + "\n")
        stats["flows"] += 1

    with open(pcap_path, "rb") as fh, open(out_path, "w", encoding="utf-8") as out:
        last_sweep = 0.0
        for ts, linktype, data in _packets(fh):
            stats["packets"] += 1
            ip = _ip_payload(linktype, data)
            if ip is None or len(ip) < 20 or ip[0] >> 4 != 4:
                stats["skipped"] += 1
                continue
            ihl = (ip[0] & 0x0F) * 4
            total_len = struct.unpack("!H", ip[2:4])[0]
            proto_n = ip[9]
            src, dst = socket.inet_ntoa(ip[12:16]), socket.inet_ntoa(ip[16:20])
            l4 = ip[ihl:]
            flags, sport, dport = 0, 0, 0
            if proto_n == 6 and len(l4) >= 14:
                proto = "tcp"; sport, dport = struct.unpack("!HH", l4[:4]); flags = l4[13]
            elif proto_n == 17 and len(l4) >= 8:
                proto = "udp"; sport, dport = struct.unpack("!HH", l4[:4])
            elif proto_n == 1 and len(l4) >= 2:
                proto = "icmp"; sport, dport = l4[0], l4[1]       # type/code, as Zeek does
            else:
                stats["skipped"] += 1
                continue

            fwd, rev = (src, dst, sport, dport, proto), (dst, src, dport, sport, proto)
            key, is_orig = (fwd, True) if fwd in active else ((rev, False) if rev in active else (fwd, True))
            f = active.get(key)
            if f is not None and ts - f.last > idle_s:
                emit(active.pop(key), out); f = None
                key, is_orig = fwd, True
            if f is None:
                f = active[key] = _Flow(ts, src, dst, sport, dport, proto)
            f.last = ts
            if is_orig:
                f.op += 1; f.ob += total_len
            else:
                f.rp += 1; f.rb += total_len
            if proto == "tcp":
                letters = ["H"] if flags & 0x12 == 0x12 else [l for bit, l in TCP_FLAGS if flags & bit]   # SYN+ACK is H/h, as in Zeek
                if payload_len(ip, ihl, l4) > 0:
                    letters.append("D")
                for letter in letters:
                    ch = letter if is_orig else letter.lower()
                    if ch not in f.hist:
                        f.hist += ch
                if flags & 0x04 or (flags & 0x01 and f.rp and f.op and ("F" in f.hist and "f" in f.hist)):
                    emit(active.pop(key), out)
            if ts - last_sweep > idle_s:
                last_sweep = ts
                for k in [k for k, v in active.items() if ts - v.last > idle_s]:
                    emit(active.pop(k), out)
        for f in active.values():
            emit(f, out)
    return stats
