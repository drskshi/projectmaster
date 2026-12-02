#!/usr/bin/env bash
# Prepares the Pi: system tools, a virtual environment and the Python requirements. Sends no traffic.
set -euo pipefail
cd "$(dirname "$0")/.."
if command -v apt-get >/dev/null 2>&1; then
  sudo apt-get update
  sudo apt-get install -y python3-venv python3-pip tcpdump jq
fi
python3 -m venv .venv
. .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
mkdir -p data/benign data/test results
python -m pip freeze > results/pi_environment.txt
echo "Environment ready. Install Zeek separately (zeek.org), then check: zeek --version"
