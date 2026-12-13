#!/bin/bash
set -eu
cd "$WINEPREFIX/drive_c/Program Files (x86)/Steam"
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
