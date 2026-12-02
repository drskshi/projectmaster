#!/usr/bin/env bash
# Passive capture on the isolated testbed interface. Usage: scripts/capture_pcap.sh <interface> <seconds> <out.pcap>
set -euo pipefail
IFACE="${1:?interface, e.g. eth0}"; SECS="${2:?seconds}"; OUT="${3:?output pcap}"
mkdir -p "$(dirname "$OUT")"
date +%s > "${OUT%.pcap}.start_epoch"
sudo timeout "$SECS" tcpdump -i "$IFACE" -n -w "$OUT" || true
date +%s > "${OUT%.pcap}.end_epoch"
ls -lh "$OUT"
