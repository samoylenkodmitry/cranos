#!/bin/bash
# Milestone 7 bare-metal stereo Vulkan -> NVENC side-channel verification inside an isolated
# CranOS render=venus+nvenc app guest.
set -euo pipefail
test -c "${CRANOS_NVENC_DEVICE:?missing CRANOS_NVENC_DEVICE}"
test -c /dev/dri/renderD128
exec /mnt/nvenc_guest_probe "$CRANOS_NVENC_DEVICE" /dev/dri/renderD128 /tmp/nvenc_probe.h265
