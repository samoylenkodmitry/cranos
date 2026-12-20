#!/bin/bash
# A matching guest initramfs supplies this hook and the two stock modules.
set -euo pipefail
if [[ ! -c /dev/dri/renderD128 ]]; then
    insmod /virtio_dma_buf.ko
    insmod /virtio_gpu.ko
fi
chown 1000:1000 /dev/dri/renderD128
if [[ ${CRANOS_VENUS:-0} != 1 && -x /rendercheck ]]; then
    setpriv --reuid=1000 --regid=1000 --clear-groups /rendercheck
fi
