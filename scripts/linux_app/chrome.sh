#!/bin/bash
# Optional offline content. The archive server binds only to guest loopback.
set -euo pipefail
page=about:blank
if [[ -n ${CRANOS_OPEN_FILE:-} ]]; then
    [[ -r $CRANOS_OPEN_FILE ]] || exit 2
    encoded_path=$CRANOS_OPEN_FILE
    if [[ -d $CRANOS_OPEN_FILE && $encoded_path != */ ]]; then
        encoded_path="$encoded_path/"
    fi
    encoded_path=${encoded_path//%/%25}
    encoded_path=${encoded_path//#/%23}
    encoded_path=${encoded_path//\?/%3F}
    encoded_path=${encoded_path// /%20}
    page="file://$encoded_path"
elif [[ -n ${CRANOS_OPEN_URL:-} ]]; then
    page=$CRANOS_OPEN_URL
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
# Fill the X display. A larger window puts the scrollbar outside the display.
size=${CRANOS_X11_GEOMETRY:-1120x700}
size=${size/x/,}
platform=x11
if [[ ( ${CRANOS_VENUS:-0} == 1 || ${CRANOS_DIRECT_GPU:-0} == 1 ) && -c /dev/dri/renderD128 ]]; then
    # 1280x720 (5120 B/row = 20 * 256 B) keeps 256-byte alignment for linear Venus buffers
    # and matches the host Guest viewport 1:1 with zero CPU scaling.
    size=1280,720
    if [[ ${CRANOS_WAYLAND:-0} == 1 ]]; then
        platform=wayland
    fi
    # Keep Skia on GL/ANGLE Vulkan with hardware rasterization enabled. Core WebGPU also
    # needs optimal image exchange between Dawn and ANGLE on the current device.
    gpu_flags=(
        --use-gl=angle --use-angle=vulkan
        --ignore-gpu-blocklist --enable-gpu-rasterization --enable-zero-copy
        --disable-gpu-process-crash-limit
    )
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
if [[ -n ${CRANOS_OPEN_HANDLER:-} ]]; then
    cat >"$CRANOS_OPEN_HANDLER" <<'OPENSH'
#!/bin/bash
set -euo pipefail
[[ $# -eq 1 && -r $1 ]] || exit 2
encoded=$1
if [[ -d $1 && $encoded != */ ]]; then
    encoded="$encoded/"
fi
encoded=${encoded//%/%25}
encoded=${encoded//#/%23}
encoded=${encoded//\?/%3F}
encoded=${encoded// /%20}
platform=x11
if [[ -n ${WAYLAND_DISPLAY:-} ]]; then
    platform=wayland
fi
exec /opt/google/chrome/chrome --user-data-dir="$HOME/profile" --ozone-platform="$platform" "file://$encoded"
OPENSH
    chmod 700 "$CRANOS_OPEN_HANDLER"
fi
audio_flags=()
if [[ ${CRANOS_AUDIO:-0} == 1 && -c /dev/snd/pcmC0D0p ]]; then
    audio_flags=(--alsa-output-device=default)
fi
# Never remove Singleton* files when an instance for this profile is already running;
# warm-open handoffs must forward into the live browser without breaking its session.
if [[ -S "$HOME/profile/SingletonSocket" && -n ${CRANOS_OPEN_FILE:-} && -x ${CRANOS_OPEN_HANDLER:-} ]]; then
    exec "$CRANOS_OPEN_HANDLER" "$CRANOS_OPEN_FILE"
fi
if [[ ! -S "$HOME/profile/SingletonSocket" ]]; then
    rm -f "$HOME/profile/SingletonLock" "$HOME/profile/SingletonSocket" "$HOME/profile/SingletonCookie"
fi
/opt/google/chrome/chrome --user-data-dir="$HOME/profile" --no-first-run \
    --no-default-browser-check --disable-background-networking \
    --disable-domain-reliability --disable-client-side-phishing-detection \
    --password-store=basic --no-service-autorun \
    --disable-sync --disable-features=Translate,OptimizationHints,MediaRouter \
    --no-pings --metrics-recording-only \
    --ozone-platform="$platform" --window-position=0,0 --window-size="$size" \
    ${audio_flags[@]+"${audio_flags[@]}"} \
    ${gpu_flags[@]+"${gpu_flags[@]}"} "$page"
