#!/usr/bin/env bash
# DumpWatch installer for Ubuntu (run ON the Ubuntu PC, inside the copied dumpwatch folder):
#   cd ~/dumpwatch && bash deploy/install.sh
# Safe to run again (e.g. after copying a new version): it updates what is there.
#
# What it does:
#   1. system packages (curl, rsync, libGL for OpenCV)
#   2. uv + a Python 3.12 environment in .venv (independent of Ubuntu's own Python version)
#   3. PyTorch (CPU build unless an NVIDIA GPU is found; saves ~2 GB) and requirements.txt
#   4. runs the self-checks (tests/)
#   5. installs the systemd service: starts on boot, restarts after a crash
#   6. turns off sleep/suspend so the PC keeps watching
set -euo pipefail

DIR="$(cd "$(dirname "$0")/.." && pwd)"
USER_NAME="$(id -un)"
cd "$DIR"
echo "== DumpWatch install in $DIR for user $USER_NAME"

echo "== 1/6 system packages"
sudo apt-get update -qq
sudo apt-get install -y -qq curl rsync libgl1 libglib2.0-0 ca-certificates >/dev/null

echo "== 2/6 Python 3.12 environment (uv)"
if ! command -v uv >/dev/null 2>&1 && [ ! -x "$HOME/.local/bin/uv" ]; then
    curl -LsSf https://astral.sh/uv/install.sh | sh
fi
UV="$(command -v uv || echo "$HOME/.local/bin/uv")"
[ -d .venv ] || "$UV" venv --python 3.12 .venv
PY="$DIR/.venv/bin/python"

echo "== 3/6 PyTorch + requirements"
if command -v nvidia-smi >/dev/null 2>&1; then
    echo "   NVIDIA GPU found: default (CUDA) PyTorch"
    "$UV" pip install --python "$PY" torch torchvision
else
    echo "   no NVIDIA GPU: CPU-only PyTorch"
    "$UV" pip install --python "$PY" torch torchvision --index-url https://download.pytorch.org/whl/cpu
fi
grep -v '^python-kasa' requirements.txt > /tmp/dumpwatch-req.txt   # Kasa plug not used
"$UV" pip install --python "$PY" -r /tmp/dumpwatch-req.txt

echo "== 4/6 self-checks"
"$PY" tests/check_media.py
"$PY" tests/check_dumpster.py
echo "   (camera test: $PY dumpwatch.py --test-alarms   /   live log: journalctl -u dumpwatch -f)"

echo "== 5/6 systemd service"
sed -e "s|@USER@|$USER_NAME|g" -e "s|@DIR@|$DIR|g" deploy/dumpwatch.service \
    | sudo tee /etc/systemd/system/dumpwatch.service >/dev/null
sudo systemctl daemon-reload
sudo systemctl enable dumpwatch.service
echo "   installed and enabled (starts on boot)."
echo "   NOT started now: start it only after DumpWatch on the Mac is stopped (else double alerts):"
echo "     sudo systemctl start dumpwatch"

echo "== 6/6 never sleep"
sudo systemctl mask sleep.target suspend.target hibernate.target hybrid-sleep.target >/dev/null
echo "   sleep/suspend disabled."

echo
echo "Done. Also set in the PC's BIOS/UEFI: 'Restore on AC power loss' = Power On,"
echo "so it starts again by itself after a power cut."
