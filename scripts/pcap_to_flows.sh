#!/usr/bin/env bash
# pcap -> conn.log with the built-in converter (no Zeek needed). Usage: scripts/pcap_to_flows.sh <in.pcap> <out_dir>
set -euo pipefail
cd "$(dirname "$0")/.."
[ -d .venv ] && . .venv/bin/activate
IN="$(realpath "${1:?input pcap}")"; OUT="${2:?output directory}"
mkdir -p "$OUT"
python -m ddosdetect pcap2flows --input "$IN" --output "$OUT/conn.log"
wc -l "$OUT/conn.log"; head -2 "$OUT/conn.log"
