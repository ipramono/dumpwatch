#!/usr/bin/env bash
# Copy DumpWatch from this Mac to the Ubuntu PC (run on the Mac, in the dumpwatch folder):
#   bash deploy/push.sh user@host            (or set DUMPWATCH_HOST=user@host once and leave it out)
# Only the program, settings and the detection model are copied. The zone/dumpster files are not:
# the PC owns them (phone button "Use as new spot" changes them there); use deploy/remote-setup.sh.
# Evidence, logs, test leftovers, secrets for old setups and the Mac's .venv are not.
# The SAM setup model is not copied either: run --setup-dumpster on the Mac (over Tailscale).
set -euo pipefail
TARGET="${1:-${DUMPWATCH_HOST:?usage: bash deploy/push.sh user@host  (or export DUMPWATCH_HOST=user@host)}}"
cd "$(dirname "$0")/.."
rsync -avz --human-readable \
    --exclude '.venv/' --exclude '__pycache__/' --exclude 'events/' --exclude 'models-unused/' \
    --exclude 'ai-eval/' --exclude 'wyze-events/' --exclude 'wyze-bridge.env' --exclude 'anthropic.env' \
    --exclude 'dumpwatch.log' --exclude '*.wyze.*' --exclude 'sam2.1_*.pt' --exclude '.DS_Store' \
    --exclude 'zone.json' --exclude 'dumpster.json' --exclude 'dumpster_ref_*.png' --exclude 'zone_snapshot.jpg' \
    --exclude 'setup-backups/' --exclude '*_openvino_model/' --exclude '.git/' --exclude 'config.yaml' --exclude 'config.yaml.bak*' --exclude 'camera_cert.sha256' --exclude '.cache/' --exclude 'dashboard_changes.jsonl' \
    ./ "$TARGET:dumpwatch/"
echo
echo "Copied. On the PC:  cd ~/dumpwatch && bash deploy/install.sh"
