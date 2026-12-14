#!/bin/bash
set -eu
cd "$WINEPREFIX/drive_c/Program Files (x86)/Steam"
vr_host_pid=
cleanup() {
    if [[ -n $vr_host_pid ]]; then
        kill "$vr_host_pid" 2>/dev/null || true
        wait "$vr_host_pid" 2>/dev/null || true
    fi
}
trap cleanup EXIT

if [[ -n ${CRANOS_NVENC_DEVICE:-} && -c ${CRANOS_NVENC_DEVICE:-} && -n ${CRANOS_VR_PORT:-} && -x /usr/bin/cranvr-nvenc-host ]]; then
    /usr/bin/cranvr-nvenc-host \
        --cranos-nvenc-device "$CRANOS_NVENC_DEVICE" \
        --drm-node /dev/dri/renderD128 \
        --slot-socket /tmp/cranvr-slots.sock \
        --control-file /tmp/cranvr-control.txt \
        --port "$CRANOS_VR_PORT" \
        --fps "${CRANVR_FPS:-90}" \
        --eye-width "${CRANVR_EYE_WIDTH:-1024}" \
        --mbps "${CRANVR_MBPS:-80}" &
    vr_host_pid=$!
    export CRANVR_VK_LAYER=1
    export CRANVR_SLOT_SOCKET=/tmp/cranvr-slots.sock
    export BASALT_CONTROL='Z:\tmp\cranvr-control.txt'
    export DXVK_DEBUG=markers
fi

options=(-language english)
desktop_size=1120x700
if [[ ${CRANOS_VENUS:-0} == 1 ]]; then
    desktop_size=1024x640
else
    options+=(-cef-disable-gpu)
fi
if [[ -f /mnt/steam-no-cef-sandbox ]]; then
    options+=(-no-cef-sandbox)
fi
wine explorer.exe "/desktop=Games,$desktop_size" 'C:\Program Files (x86)\Steam\steam.exe' "${options[@]}"
wineserver -w
