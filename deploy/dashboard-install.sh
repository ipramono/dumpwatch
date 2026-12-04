#!/usr/bin/env bash
# Install the DumpWatch dashboard on the PC, and (with a token) the Cloudflare Tunnel that
# publishes it. Run on the PC from ~/dumpwatch, after deploy/push.sh:
#
#   sudo bash deploy/dashboard-install.sh                 # dashboard service only
#   sudo bash deploy/dashboard-install.sh <TUNNEL_TOKEN>  # ...plus cloudflared with that tunnel
#
# The tunnel token comes from Cloudflare Zero Trust > Networks > Tunnels > (tunnel) > Install
# connector (the long text after "service install"). It is a secret: anyone with it can run
# the tunnel. cloudflared keeps it in its own service file; it is not saved anywhere else.
set -euo pipefail
[ "$(id -u)" = 0 ] || { echo "Run with sudo"; exit 1; }
cd "$(dirname "$0")/.."
DIR="$(pwd)"
USER_NAME="${SUDO_USER:?run it with sudo from the DumpWatch user account}"
TOKEN="${1:-}"

echo "== 1/4 Python packages for the dashboard"
# The venv is made by uv (deploy/install.sh) and has no pip of its own.
UV="$(sudo -u "$USER_NAME" bash -lc 'command -v uv || echo "$HOME/.local/bin/uv"')"
sudo -u "$USER_NAME" "$UV" pip install -q --python .venv/bin/python "flask>=3.0" waitress "pyjwt[crypto]" segno
sudo -u "$USER_NAME" .venv/bin/python -c "import flask, waitress, jwt, segno; print('   ok')"

echo "== 2/4 dashboard service (dumpwatch-dashboard, 127.0.0.1:8090)"
sed -e "s|@USER@|$USER_NAME|g" -e "s|@DIR@|$DIR|g" deploy/dumpwatch-dashboard.service \
    > /etc/systemd/system/dumpwatch-dashboard.service
systemctl daemon-reload
systemctl enable --now dumpwatch-dashboard.service
systemctl restart dumpwatch-dashboard.service
sleep 3
systemctl is-active dumpwatch-dashboard.service

echo "== 3/4 password-free restart of the dashboard for $USER_NAME (updates after push.sh)"
SC="$(command -v systemctl)"
TMP="$(mktemp)"
cat > "$TMP" <<EOF
# DumpWatch dashboard: restart it without a password (deploy/dashboard-install.sh)
$USER_NAME ALL=(root) NOPASSWD: $SC restart dumpwatch-dashboard
EOF
visudo -cf "$TMP" >/dev/null && install -m 0440 -o root -g root "$TMP" /etc/sudoers.d/dumpwatch-dashboard
rm -f "$TMP"

echo "== 4/4 Cloudflare Tunnel (cloudflared)"
if ! command -v cloudflared >/dev/null; then
    ARCH="$(dpkg --print-architecture)"
    TMPD="$(mktemp -d)"
    curl -fsSL -o "$TMPD/cloudflared.deb" \
        "https://github.com/cloudflare/cloudflared/releases/latest/download/cloudflared-linux-$ARCH.deb"
    dpkg -i "$TMPD/cloudflared.deb" >/dev/null
    rm -rf "$TMPD"
fi
cloudflared --version
if [ -n "$TOKEN" ]; then
    if systemctl list-unit-files cloudflared.service >/dev/null 2>&1 && [ -f /etc/systemd/system/cloudflared.service ]; then
        echo "   cloudflared service already installed; replacing it with this token"
        cloudflared service uninstall >/dev/null 2>&1 || true
    fi
    cloudflared service install "$TOKEN"
    sleep 5
    systemctl is-active cloudflared
else
    echo "   no token given: cloudflared installed, tunnel not set up yet"
fi
echo "Done."
