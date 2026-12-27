#!/bin/bash
# Boot script of the graphics service that draws with the processor. See build_software.py.
set -euo pipefail
export PATH=/usr/bin:/bin LD_LIBRARY_PATH=/usr/lib
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json
mount -n -t proc proc /proc 2>/dev/null || true
mount -n -t sysfs sysfs /sys 2>/dev/null || true
mount -n -t devtmpfs devtmpfs /dev 2>/dev/null || true
mkdir -p /dev/shm /tmp /run
mount -n -t tmpfs tmpfs /dev/shm 2>/dev/null || true
mount -n -t tmpfs tmpfs /tmp 2>/dev/null || true
mount -n -t tmpfs tmpfs /run 2>/dev/null || true
if [[ -d /mnt/usr && ! -e /usr/lib/libvirglrenderer.so.1 ]]; then
    ln -sfn /mnt/usr /usr
    ln -sfn /mnt/usr/lib /lib
    ln -sfn /mnt/usr/lib /lib64
    ln -sfn /mnt/usr/bin /bin
fi
echo 0 > /proc/sys/vm/compact_unevictable_allowed || true
insmod /mnt/modules/virtio_mmio.ko device=4K@0xd0005000:3 2>/dev/null || true
insmod /mnt/modules/cranos_pfnmap.ko
# The memory of the driver leaves its process as a buffer of the kernel.
[[ -c /dev/udmabuf && -c /dev/hvc0 ]]
# Each program has its own user in the service.
chmod 666 /dev/udmabuf
mkdir -p /run/shaders
mount -n -t tmpfs -o size=10%,nr_inodes=64k,mode=711,nosuid,nodev,noexec tmpfs /run/shaders
exec /usr/bin/cranos_gpu_service --device /dev/hvc0 --shader-folder /run/shaders --ready-worker 3000 \
    --compute-worker /usr/bin/cranos_compute_worker \
    --compute-worker-arg --software
