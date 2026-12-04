#!/usr/bin/env bash
# Let the DumpWatch user start, stop and restart the dumpwatch service without a password,
# so it can be managed remotely (and by deploy/remote-setup.sh) without typing one.
# Only these exact commands are allowed; everything else still asks for the password.
# Run once on the PC:   sudo bash ~/dumpwatch/deploy/sudo-rule.sh
# Undo:                 sudo rm /etc/sudoers.d/dumpwatch
set -euo pipefail
[ "$(id -u)" = 0 ] || { echo "Run with sudo"; exit 1; }
U="${SUDO_USER:?run it with sudo from the DumpWatch user account}"
SC="$(command -v systemctl)"
TMP="$(mktemp)"
cat > "$TMP" <<EOF
# DumpWatch: manage only the dumpwatch service without a password (deploy/sudo-rule.sh)
$U ALL=(root) NOPASSWD: $SC restart dumpwatch, $SC start dumpwatch, $SC stop dumpwatch
EOF
visudo -cf "$TMP"                       # refuse to install a broken rule (it could lock out sudo)
install -m 0440 -o root -g root "$TMP" /etc/sudoers.d/dumpwatch
rm -f "$TMP"
echo "Installed /etc/sudoers.d/dumpwatch for $U:"
sudo -l -U "$U" | grep dumpwatch
