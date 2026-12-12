#!/bin/bash
set -euo pipefail
test "$UID" = 1000
cd "$HOME"
options=(-extension GLX)
if [[ -n ${WINEPREFIX:-} ]]; then
    options=(+extension GLX)
    export LIBGL_ALWAYS_SOFTWARE=1 GALLIUM_DRIVER=llvmpipe LP_NUM_THREADS=1
fi
Xvfb :0 -screen 0 1120x700x24 -nolisten tcp -noreset "${options[@]}" &
server=$!
trap 'kill "$server" 2>/dev/null || true' EXIT
for ((i=0;i<100;i++)); do
    test -S /tmp/.X11-unix/X0 && break
    kill -0 "$server" || exit 10
    sleep .03
done
/mnt/x11 &
bridge=$!
trap 'kill "$server" "$bridge" 2>/dev/null || true' EXIT
/usr/bin/bash "$1" > /tmp/output 2>&1 &
client=$!
rc=0
wait -n "$server" "$bridge" "$client" || rc=$?
tail -n 32 /tmp/output
exit "$rc"
