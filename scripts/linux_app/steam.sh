#!/bin/bash
set -eu
cd "$WINEPREFIX/drive_c/Program Files (x86)/Steam"
options=(-language english)
if [[ ${CRANOS_VENUS:-0} != 1 ]]; then
    options+=(-cef-disable-gpu)
fi
if [[ -f /mnt/steam-no-cef-sandbox ]]; then
    options+=(-no-cef-sandbox)
fi
wine explorer.exe '/desktop=Games,1120x700' 'C:\Program Files (x86)\Steam\steam.exe' "${options[@]}"
wineserver -w
