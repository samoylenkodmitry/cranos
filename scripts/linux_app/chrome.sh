#!/bin/bash
# Optional offline content. The archive server binds only to guest loopback.
set -euo pipefail
page=about:blank
if [[ -n ${CRANOS_OPEN_FILE:-} && -r $CRANOS_OPEN_FILE ]]; then
    encoded_path=$CRANOS_OPEN_FILE
    encoded_path=${encoded_path//%/%25}
    encoded_path=${encoded_path//#/%23}
    encoded_path=${encoded_path//\?/%3F}
    encoded_path=${encoded_path// /%20}
    page="file://$encoded_path"
elif [[ -f /mnt/library.zim ]]; then
    kiwix-serve --address=127.0.0.1 --port=8088 --threads=2 /mnt/library.zim >/tmp/library.log 2>&1 &
    server=$!
    trap 'kill "$server" 2>/dev/null || true' EXIT
    page=http://127.0.0.1:8088/
    if [[ -s /mnt/article ]]; then
        page="http://127.0.0.1:8088/content/library/$(< /mnt/article)"
    fi
elif [[ ${CRANOS_WEB:-0} == 1 && -s /mnt/url ]]; then
    page=$(< /mnt/url)
fi
gpu_flags=()
size=1120,700
platform=x11
if [[ ( ${CRANOS_VENUS:-0} == 1 || ${CRANOS_DIRECT_GPU:-0} == 1 ) && -c /dev/dri/renderD128 ]]; then
    # Use a 256-byte aligned row for the linear Xwayland presentation buffer.
    size=1024,640
    if [[ ${CRANOS_WAYLAND:-0} == 1 ]]; then
        platform=wayland
    fi
    # Keep Skia on GL. Core WebGPU also needs optimal image exchange
    # between Dawn and ANGLE on the current device.
    gpu_flags=(--use-gl=angle --use-angle=vulkan)
    # Chrome can cycle through a blank third buffer on Venus at some
    # Wayland window sizes. Keep both compositor buffers GPU-backed.
    if [[ ${CRANOS_VENUS:-0} == 1 && $platform == wayland ]]; then
        gpu_flags+=(--double-buffer-compositing)
    fi
    if [[ ${CRANOS_VENUS:-0} == 1 && $platform == wayland &&
          -f /mnt/etc/cran-venus-core && ${CRANOS_VENUS_OPAQUE_FD:-0} == 1 ]]; then
        gpu_flags+=(--enable-features=ForceEnableWebGpuInterop)
    elif [[ ${CRANOS_VENUS:-0} == 1 ]]; then
        gpu_flags+=(--use-webgpu-adapter=opengles)
    fi
fi
/opt/google/chrome/chrome --user-data-dir="$HOME/profile" --no-first-run \
    --no-default-browser-check --disable-background-networking \
    --disable-sync --ozone-platform="$platform" --window-position=0,0 --window-size="$size" \
    ${gpu_flags[@]+"${gpu_flags[@]}"} "$page"
