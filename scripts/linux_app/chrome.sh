#!/bin/bash
# Optional offline content. The archive server binds only to guest loopback.
set -euo pipefail
page=about:blank
if [[ -f /mnt/library.zim ]]; then
    kiwix-serve --address=127.0.0.1 --port=8088 --threads=2 /mnt/library.zim >/tmp/library.log 2>&1 &
    server=$!
    trap 'kill "$server" 2>/dev/null || true' EXIT
    page=http://127.0.0.1:8088/
    if [[ -s /mnt/article ]]; then
        page="http://127.0.0.1:8088/content/library/$(< /mnt/article)"
    fi
fi
if [[ ${CRANOS_WEB:-0} == 1 && -s /mnt/url ]]; then
    page=$(< /mnt/url)
fi
/opt/google/chrome/chrome --user-data-dir="$HOME/profile" --no-first-run \
    --no-default-browser-check --disable-background-networking --disable-gpu \
    --disable-sync --ozone-platform=x11 --window-position=0,0 --window-size=1120,700 "$page"
