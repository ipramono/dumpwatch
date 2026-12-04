#!/usr/bin/env bash
# For PCs whose BIOS only boots \EFI\Microsoft\Boot\bootmgfw.efi (the Getorli mini PC ignores
# every other boot entry). Ubuntu's boot files are copied to that path once by hand; this adds
# an apt hook that copies them again after every package install/upgrade, so a shim or GRUB
# update never leaves the BIOS starting an old copy.
# Run once on the PC:  sudo bash deploy/efi-boot-hook.sh
set -euo pipefail
[ "$(id -u)" -eq 0 ] || { echo "Run with sudo"; exit 1; }

cat > /usr/local/sbin/efi-mirror-ubuntu <<'EOF'
#!/bin/sh
# Copy Ubuntu's EFI boot files to the Windows Boot Manager path (see dumpwatch/deploy/efi-boot-hook.sh).
SRC=/boot/efi/EFI/ubuntu
DST=/boot/efi/EFI/Microsoft/Boot
[ -f "$SRC/shimx64.efi" ] && [ -d "$DST" ] || exit 0
cmp -s "$SRC/shimx64.efi" "$DST/bootmgfw.efi" || cp "$SRC/shimx64.efi" "$DST/bootmgfw.efi"
for f in grubx64.efi mmx64.efi; do
    [ -f "$SRC/$f" ] && { cmp -s "$SRC/$f" "$DST/$f" || cp "$SRC/$f" "$DST/$f"; }
done
exit 0
EOF
chmod 755 /usr/local/sbin/efi-mirror-ubuntu

echo 'DPkg::Post-Invoke { "/usr/local/sbin/efi-mirror-ubuntu || true"; };' \
    > /etc/apt/apt.conf.d/99-efi-mirror-ubuntu

/usr/local/sbin/efi-mirror-ubuntu
echo "EFI mirror hook installed; boot files are in sync:"
ls -l /boot/efi/EFI/Microsoft/Boot/bootmgfw.efi /boot/efi/EFI/ubuntu/shimx64.efi
