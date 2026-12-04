#!/usr/bin/env bash
# Set up the dumpster outline and dump zone from the Mac, while DumpWatch runs on the PC.
# The PC has no screen, so the clicking happens here: the Mac reaches the camera through
# the PC (SSH tunnel over Tailscale), and the results are copied back to the PC.
#
#   bash deploy/remote-setup.sh                 # SAM: click the dumpster once (--setup-dumpster)
#   bash deploy/remote-setup.sh zone            # just click the dump zone corners (--setup-zone)
#   bash deploy/remote-setup.sh dumpster user@host   # PC to use (default: $DUMPWATCH_HOST)
#
# Run it in the Mac's Terminal (it opens picture windows, and asks for the PC user's sudo password
# at the end to restart the service, unless deploy/sudo-rule.sh is installed). The camera IP is read
# from the PC's config.yaml.
# The old files on the PC are kept in ~/dumpwatch/setup-backups/<time>/.
set -euo pipefail
MODE="${1:-dumpster}"
HOST="${2:-${DUMPWATCH_HOST:?give the PC as user@host, or export DUMPWATCH_HOST=user@host}}"
case "$MODE" in dumpster|zone) ;; *) echo "usage: $0 [dumpster|zone] [user@host]"; exit 2;; esac
cd "$(dirname "$0")/.."
PY=.venv/bin/python
FILES="config.yaml zone.json dumpster.json dumpster_ref_day.png dumpster_ref_night.png zone_snapshot.jpg"

WORK="$(mktemp -d /tmp/dumpwatch-setup.XXXXXX)"
SOCK="$WORK/ssh.sock"
cleanup() { ssh -S "$SOCK" -O exit "$HOST" 2>/dev/null || true; rm -rf "$WORK"; }
trap cleanup EXIT

echo "== Copying the current setup files from the PC"
for f in $FILES; do scp -q "$HOST:dumpwatch/$f" "$WORK/" 2>/dev/null || true; done
[ -f "$WORK/config.yaml" ] || { echo "Could not read config.yaml from $HOST"; exit 1; }
mkdir -p "$WORK/before"; cp "$WORK"/*.* "$WORK/before/" 2>/dev/null || true

CAM_IP="$("$PY" - "$WORK/config.yaml" <<'EOF'
import sys, re, yaml
src = yaml.safe_load(open(sys.argv[1]))["camera"]["source"]
print(re.search(r"@([\d.]+)(:\d+)?/", src).group(1))
EOF
)"
echo "   camera IP (as the PC sees it): $CAM_IP"

echo "== Opening a tunnel to the camera through the PC"
ssh -f -N -M -S "$SOCK" -o ExitOnForwardFailure=yes \
    -L 18554:"$CAM_IP":554 -L 18443:"$CAM_IP":443 "$HOST"

# Point the working copy of config.yaml at the tunnel (video + camera API for the night picture)
"$PY" - "$WORK/config.yaml" "$CAM_IP" <<'EOF'
import sys, re
p, ip = sys.argv[1], re.escape(sys.argv[2])
s = open(p).read()
s = re.sub(rf"@{ip}(:554)?/", "@127.0.0.1:18554/", s)
s = re.sub(rf"(host:\s*){ip}\b", r"\g<1>127.0.0.1:18443", s)
open(p, "w").write(s)
EOF

echo "== Starting setup on the Mac (the picture can take ~10 s over a slow connection)"
"$PY" dumpwatch.py --config "$WORK/config.yaml" --setup-"$MODE"

CHANGED=""
for f in zone.json dumpster.json dumpster_ref_day.png dumpster_ref_night.png zone_snapshot.jpg; do
    [ -f "$WORK/$f" ] || continue
    cmp -s "$WORK/$f" "$WORK/before/$f" 2>/dev/null || CHANGED="$CHANGED $f"
done
REMOVED=""
for f in dumpster_ref_day.png dumpster_ref_night.png; do   # a new outline deletes old reference pictures
    [ -f "$WORK/before/$f" ] && [ ! -f "$WORK/$f" ] && REMOVED="$REMOVED $f"
done
if [ -z "$CHANGED$REMOVED" ]; then echo "Nothing changed; the PC is left as it was."; exit 0; fi
echo "Changed:${CHANGED:- none}   Removed:${REMOVED:- none}"
read -r -p "Copy these to the PC and restart DumpWatch there? [y/N] " ok
[ "$ok" = y ] || [ "$ok" = Y ] || { echo "Not copied."; exit 0; }

STAMP="$(date +%Y%m%d-%H%M%S)"
ssh "$HOST" "cd ~/dumpwatch && mkdir -p setup-backups/$STAMP && \
    for f in $FILES; do [ -f \$f ] && cp -p \$f setup-backups/$STAMP/; done; \
    rm -f $REMOVED; true"
for f in $CHANGED; do scp -q "$WORK/$f" "$HOST:dumpwatch/$f"; done
# Keep the Mac's copies the same, for reference (push.sh does not send these files)
for f in $CHANGED; do cp "$WORK/$f" "./$f"; done
for f in $REMOVED; do rm -f "./$f"; done
echo "Copied. Old files on the PC: ~/dumpwatch/setup-backups/$STAMP/"
echo "== Restarting DumpWatch on the PC"
ssh -t "$HOST" 'sudo systemctl restart dumpwatch && sleep 3 && systemctl is-active dumpwatch'
