#!/bin/bash
# Run in a disposable Linux VM with configfs mounted and vkms loaded
# with create_default_dev=0. The test creates a new virtual device.
set -euo pipefail
owner=$PWD/owner
producer=$PWD/producer
card=/dev/dri/card0
test ! -e "$card"
tmp=$(mktemp -d /tmp/dual-kms.XXXXXXXX)
trap 'rm -f "$tmp/before" "$tmp/after"; rmdir "$tmp"' EXIT
cd /sys/kernel/config/vkms
mkdir dual
cd dual
for i in 0 1; do
    mkdir planes/p$i crtcs/c$i encoders/e$i connectors/o$i
    echo 1 > planes/p$i/type
    ln -s "$PWD/crtcs/c$i" planes/p$i/possible_crtcs/c$i
    ln -s "$PWD/crtcs/c$i" encoders/e$i/possible_crtcs/c$i
    ln -s "$PWD/encoders/e$i" connectors/o$i/possible_encoders/e$i
    echo 1 > connectors/o$i/status
done
echo 1 > enabled
sleep .5
test "$(readlink -f /sys/class/drm/card0/device)" = /sys/devices/faux/dual
inventory() {
    "$owner" --inventory "$card" >"$1"
}
inventory "$tmp/before"
if "$owner" --check-console "$card"; then exit 1; fi
# DSP1 starts with an eight-byte header and uses 296 bytes per output.
for offset in 8 304; do
    read -r id <<<"$(od -An -tu4 -j"$offset" -N4 "$tmp/before")"
    "$owner" --connector "$id" --check-console "$card"
    for mode in normal cancel stale size; do
        rc=0
        log=$("$owner" --connector "$id" "$card" 77 "$producer" "$card" "$mode" "$id" 2>&1) || rc=$?
        echo "$log"
        case "$mode" in
            normal) test "$rc" = 0; expected="last=135 restored=1 error=0" ;;
            cancel) test "$rc" = 0; expected="last=107 restored=1 error=0" ;;
            stale|size) test "$rc" = 1; expected="last=107 restored=1 error=1" ;;
        esac
        [[ "$log" == *"$expected"* ]]
        inventory "$tmp/after"
        cmp "$tmp/before" "$tmp/after"
    done
done
echo "PASS both controllers and all recovery paths"
