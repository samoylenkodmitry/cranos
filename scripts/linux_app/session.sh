#!/bin/bash
set -euo pipefail
test "$UID" = 1000
cd "$HOME"
wl_pid=
server=
bridge=
cleanup() {
    kill ${bridge:-} ${server:-} ${wl_pid:-} 2>/dev/null || true
}
trap cleanup EXIT

if [[ ${CRANOS_VENUS:-0} == 1 && -c /dev/dri/renderD128 ]]; then
    export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/virtio_icd.json
    export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/virtio_icd.json
    export MESA_LOADER_DRIVER_OVERRIDE=zink
    export GALLIUM_DRIVER=zink
    export LIBGL_ALWAYS_SOFTWARE=0
    if [[ -n ${WINEPREFIX:-} && -f /mnt/etc/cran-dxvk ]]; then
        export WINEDLLOVERRIDES="${WINEDLLOVERRIDES:-mscoree,mshtml=};d3d11,dxgi,d3d10core,d3d9=n,b"
    fi
    if [[ -x /mnt/wl_headless && -x /usr/bin/Xwayland ]]; then
        /mnt/wl_headless --width 1120 --height 700 --drm /dev/dri/renderD128 --socket wayland-0 &
        wl_pid=$!
        for ((i=0;i<100;i++)); do
            test -S "$XDG_RUNTIME_DIR/wayland-0" && break
            kill -0 "$wl_pid" || exit 12
            sleep .03
        done
        WAYLAND_DISPLAY=wayland-0 Xwayland :0 -geometry 1120x700 -nolisten tcp -noreset &
        server=$!
    else
        Xvfb :0 -screen 0 1120x700x24 -nolisten tcp -noreset +extension GLX &
        server=$!
    fi
else
    options=(-extension GLX)
    if [[ -n ${WINEPREFIX:-} ]]; then
        options=(+extension GLX)
        export LIBGL_ALWAYS_SOFTWARE=1 GALLIUM_DRIVER=llvmpipe LP_NUM_THREADS=1
    fi
    Xvfb :0 -screen 0 1120x700x24 -nolisten tcp -noreset "${options[@]}" &
    server=$!
fi

for ((i=0;i<100;i++)); do
    test -S /tmp/.X11-unix/X0 && break
    kill -0 "$server" || exit 10
    sleep .03
done
/mnt/x11 &
bridge=$!
/usr/bin/bash "$1" > /tmp/output 2>&1 &
client=$!
rc=0
if [[ -n $wl_pid ]]; then
    wait -n "$wl_pid" "$server" "$bridge" "$client" || rc=$?
else
    wait -n "$server" "$bridge" "$client" || rc=$?
fi
tail -n 32 /tmp/output
exit "$rc"
