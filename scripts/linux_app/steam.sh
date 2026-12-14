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
    slot_sock="${CRANVR_SLOT_SOCKET:-/tmp/cranvr-slots.sock}"
    ctrl_file="${CRANVR_CONTROL_FILE:-/tmp/cranvr-control.txt}"
    ready_polls="${CRANVR_READY_POLLS:-50}"
    if [[ ! $ready_polls =~ ^[1-9][0-9]*$ ]]; then
        echo "steam.sh: invalid CRANVR_READY_POLLS='$ready_polls'" >&2
        exit 78
    fi
    if [[ -z ${CRANVR_SLOT_SOCKET:-} ]]; then
        rm -f "$slot_sock"
    fi
    if [[ -z ${CRANVR_CONTROL_FILE:-} ]]; then
        rm -f "$ctrl_file"
    fi
    /usr/bin/cranvr-nvenc-host \
        --cranos-nvenc-device "$CRANOS_NVENC_DEVICE" \
        --drm-node /dev/dri/renderD128 \
        --slot-socket "$slot_sock" \
        --control-file "$ctrl_file" \
        --port "$CRANOS_VR_PORT" \
        --fps "${CRANVR_FPS:-90}" \
        --eye-width "${CRANVR_EYE_WIDTH:-1024}" \
        --mbps "${CRANVR_MBPS:-80}" &
    vr_host_pid=$!
    vr_ready=0
    for ((i = 0; i < ready_polls; i++)); do
        if [[ -S $slot_sock && -s $ctrl_file ]] && kill -0 "$vr_host_pid" 2>/dev/null; then
            vr_ready=1
            break
        fi
        if ! kill -0 "$vr_host_pid" 2>/dev/null; then
            echo "steam.sh: cranvr-nvenc-host exited before initializing $slot_sock" >&2
            exit 78
        fi
        sleep 0.1
    done
    if [[ $vr_ready != 1 ]]; then
        echo "steam.sh: timed out waiting for cranvr-nvenc-host socket $slot_sock" >&2
        exit 78
    fi
    export CRANVR_VK_LAYER=1
    export CRANVR_SLOT_SOCKET="$slot_sock"
    export BASALT_CONTROL="Z:${ctrl_file//\//\\}"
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
