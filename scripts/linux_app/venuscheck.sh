#!/bin/bash
# Verify hardware Mesa Venus Vulkan + Mesa Zink OpenGL inside a CranOS render=venus guest.
set -euo pipefail
test -c /dev/dri/renderD128
vk_summary=$(vulkaninfo --summary 2>&1)
printf '%s\n' "$vk_summary"
printf '%s\n' "$vk_summary" | grep -qiE 'virtio|venus|rtx|nvidia'
if printf '%s\n' "$vk_summary" | grep -qi 'llvmpipe'; then
    echo "FAIL: software llvmpipe selected instead of hardware Venus" >&2
    exit 1
fi
gl_info=$(glxinfo -B 2>&1 || true)
printf '%s\n' "$gl_info"
printf '%s\n' "$gl_info" | grep -qi 'zink'
echo "PASS_VENUS_ZINK_GUEST"
