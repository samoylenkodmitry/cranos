#!/bin/bash
# Verify hardware Mesa Venus Vulkan inside a CranOS render=venus guest
# (native Wayland + venus_gbm when CRANOS_WAYLAND=1, or Xwayland DRI3 + Zink otherwise).
set -euo pipefail
shopt -s nocasematch
test -c /dev/dri/renderD128
vk_summary=$(vulkaninfo --summary 2>&1)
printf '%s\n' "$vk_summary"
if ! [[ $vk_summary =~ virtio|venus|rtx|nvidia ]]; then
    echo "FAIL: no hardware Venus/RTX Vulkan device reported" >&2
    exit 1
fi
if [[ $vk_summary == *"llvmpipe"* ]]; then
    echo "FAIL: software llvmpipe selected instead of hardware Venus" >&2
    exit 1
fi
if [[ ${CRANOS_WAYLAND:-0} == 1 ]]; then
    test -S "${XDG_RUNTIME_DIR:?}/${WAYLAND_DISPLAY:?}"
    test -f /usr/lib/gbm/venus_gbm.so
    echo "PASS_VENUS_WAYLAND_GUEST"
    exit 0
fi
if [[ $vk_summary == *"No DRI3 support"* ]]; then
    echo "FAIL: X11 DRI3 missing on display server" >&2
    exit 1
fi
gl_info=$(glxinfo -B 2>&1 || true)
printf '%s\n' "$gl_info"
if ! [[ $gl_info == *"zink"* ]]; then
    echo "FAIL: Mesa Zink not active in GLX" >&2
    exit 1
fi
echo "PASS_VENUS_ZINK_GUEST"
