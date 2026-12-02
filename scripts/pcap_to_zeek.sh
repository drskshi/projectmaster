#!/usr/bin/env bash
# Runs Zeek on a recorded pcap and writes JSON logs next to it. Usage: scripts/pcap_to_zeek.sh <in.pcap> <out_dir>
set -euo pipefail
PCAP="$(realpath "${1:?input pcap}")"; OUT="${2:?output directory}"
mkdir -p "$OUT"; cd "$OUT"
zeek -C -r "$PCAP" LogAscii::use_json=T
ls -l conn.log && wc -l conn.log
