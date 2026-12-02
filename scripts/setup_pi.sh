#!/usr/bin/env bash
# Prepares the Pi: system tools, a virtual environment and the Python requirements. Sends no traffic.
# On 32-bit boards (armv7l/armhf, e.g. Kali on a Pi 3B+) pip has no prebuilt wheels and would compile
# numpy/scikit-learn from source, so the distribution's packages are used instead.
set -euo pipefail
cd "$(dirname "$0")/.."
ARCH="$(uname -m)"
if command -v apt-get >/dev/null 2>&1; then
  sudo apt-get update
  sudo apt-get install -y python3-venv python3-pip tcpdump jq
  if [ "$ARCH" = "armv7l" ] || [ "$ARCH" = "armv6l" ]; then
    sudo apt-get install -y python3-numpy python3-sklearn python3-joblib python3-psutil
  fi
fi
if [ "$ARCH" = "armv7l" ] || [ "$ARCH" = "armv6l" ]; then
  python3 -m venv --system-site-packages .venv
  . .venv/bin/activate
  python -c "import numpy, sklearn, joblib, psutil; print('system packages ok', numpy._version, sklearn.version_)"
else
  python3 -m venv .venv
  . .venv/bin/activate
  python -m pip install --upgrade pip
  python -m pip install --only-binary=:all: -r requirements.txt
fi
mkdir -p data/benign data/test results
python -m pip freeze > results/pi_environment.txt 2>/dev/null || true
echo "Environment ready. Install Zeek separately (zeek.org or 'sudo apt install zeek' on Kali), then check: zeek --version"
