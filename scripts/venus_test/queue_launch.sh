#!/bin/bash
# Entry point for a disposable copy of the read-only Linux image.
set -euo pipefail
[[ $1 == chrometest && ${CRANOS_VENUS:-0} == 1 && ${CRANOS_WAYLAND:-0} == 1 ]]
[[ -z ${CRANOS_HOME:-} && -z ${CRANOS_WEB:-} && -z ${CRANOS_VR_PORT:-} ]]
export TEST_APP=chrome CRANOS_TEST_QUEUES=1 CRANOS_TEST_DISPLAY=1
export CRANOS_WL_EVENTS=/tmp/wl_events CRANOS_WL_DUMP=/tmp/wl_frame.ppm
export CRANOS_WL_CLIPBOARD=/tmp/wl_clip.txt CRANOS_WL_OBSERVER=/mnt/queues/observer
export VK_LAYER_PATH=/mnt/queues VK_INSTANCE_LAYERS=VK_LAYER_CRANOS_queue_counts
"$CRANOS_WL_OBSERVER" --prepare-fifo
exec bash /mnt/queues/launch.sh chrome
