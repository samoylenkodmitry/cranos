#!/bin/bash
# Thin container entry point: all VR/Steam/OpenVR/OpenXR/NVENC/library orchestration
# lives in Rust (`cranvr-nvenc-host launch` from samoylenkodmitry/cranvr).
set -eu
if [[ -x /usr/bin/cranvr-nvenc-host ]]; then
    exec /usr/bin/cranvr-nvenc-host launch "$@"
fi
cd "$WINEPREFIX/drive_c/Program Files (x86)/Steam"
args=(-no-browser -nofriendsui -nochatui -silent)
if [[ -f /mnt/steam-no-cef-sandbox ]]; then
    args+=(-no-cef-sandbox)
fi
if [[ ${CRANOS_VENUS:-0} == 1 ]]; then
    args+=(-cef-disable-gpu)
    geom="${CRANOS_X11_GEOMETRY:-}"
    if [[ -z $geom ]]; then
        if [[ ${CRANOS_WAYLAND:-0} == 1 ]]; then geom=1024x640; else geom=1120x700; fi
    fi
    exec wine explorer.exe "/desktop=Games,$geom" steam.exe "${args[@]}" "$@"
fi
exec wine steam.exe "${args[@]}" "$@"
