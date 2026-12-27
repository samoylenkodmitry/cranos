#!/bin/bash
# Boot script executed inside CranOS's on-demand Linux GPU-service micro-VM.
set -euo pipefail

export PATH=/usr/bin:/bin
export LD_LIBRARY_PATH=/usr/lib
export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json

mount -n -t proc proc /proc 2>/dev/null || true
# Keep KERN_WARNING (level 4, e.g. NVRM: Xid fault lines) visible on ttyS0 for host fault logs.
if [[ -w /proc/sys/kernel/printk ]]; then
    echo "5 4 1 7" > /proc/sys/kernel/printk 2>/dev/null || true
fi
mount -n -t sysfs sysfs /sys 2>/dev/null || true
mount -n -t devtmpfs devtmpfs /dev 2>/dev/null || true
mkdir -p /dev/shm /tmp /run
mount -n -t tmpfs tmpfs /dev/shm 2>/dev/null || true
mount -n -t tmpfs tmpfs /tmp 2>/dev/null || true
mount -n -t tmpfs tmpfs /run 2>/dev/null || true

# When launched from CranOS's initramfs with gpu-service.img mounted read-only at /mnt,
# link /usr, /lib, /lib64, /bin so kernel firmware loading (/lib/firmware/nvidia/*) and
# libvirglrenderer's hardcoded /usr/lib/virgl_render_server resolve cleanly.
if [[ -d /mnt/usr && ! -e /usr/lib/libvirglrenderer.so.1 ]]; then
    ln -sfn /mnt/usr /usr
    ln -sfn /mnt/usr/lib /lib
    ln -sfn /mnt/usr/lib /lib64
    ln -sfn /mnt/usr/bin /bin
fi

# Prevent unevictable page compaction so supervisor-pinned SHM PFNs remain stable.
if [[ -w /proc/sys/vm/compact_unevictable_allowed ]]; then
    echo 0 > /proc/sys/vm/compact_unevictable_allowed || true
fi

# Load VirtIO-MMIO control channel (0xD000_5000, IRQ 3) if not already loaded by initrd.
if [[ -f /mnt/modules/virtio_mmio.ko ]]; then
    insmod /mnt/modules/virtio_mmio.ko device=4K@0xd0005000:3 2>/dev/null || true
elif [[ -f /modules/virtio_mmio.ko ]]; then
    insmod /modules/virtio_mmio.ko device=4K@0xd0005000:3 2>/dev/null || true
fi

MOD_DIR=/mnt/modules
[[ -d $MOD_DIR ]] || MOD_DIR=/modules

# Load NVIDIA kernel stack in dependency order (firmware lives in /lib/firmware/nvidia/*).
# Under acpi=off, wmi.ko and video.ko return -ENODEV; fall back to the headless backlight stub
# so nvidia-modeset.ko and nvidia-drm.ko (needed for /dev/dri/renderD128 DMA-BUF export) load cleanly.
if [[ -f $MOD_DIR/wmi.ko && -f $MOD_DIR/video.ko ]] \
    && insmod "$MOD_DIR/wmi.ko" 2>/dev/null \
    && insmod "$MOD_DIR/video.ko" 2>/dev/null; then
    :
elif [[ -f $MOD_DIR/acpi_video_headless.ko ]]; then
    insmod "$MOD_DIR/acpi_video_headless.ko"
else
    echo "error: failed to load wmi/video and $MOD_DIR/acpi_video_headless.ko is missing" >&2
    exit 1
fi

for mod in cec drm_display_helper ttm drm_ttm_helper nvidia nvidia-modeset nvidia-uvm nvidia-drm; do
    if [[ -f $MOD_DIR/$mod.ko ]]; then
        if [[ $mod == nvidia ]]; then
            insmod "$MOD_DIR/$mod.ko" NVreg_DynamicPowerManagement=0 NVreg_EnableMSI=1 NVreg_GpuInitOnProbe=1
        elif [[ $mod == nvidia-drm ]]; then
            insmod "$MOD_DIR/$mod.ko" modeset=1 fbdev=0
        else
            insmod "$MOD_DIR/$mod.ko"
        fi
    fi
done
if [[ -f $MOD_DIR/cranos_pfnmap.ko ]]; then
    insmod "$MOD_DIR/cranos_pfnmap.ko"
else
    echo "error: required $MOD_DIR/cranos_pfnmap.ko is missing" >&2
    exit 1
fi

# Ensure NVIDIA and DRM render character nodes exist when devtmpfs lacks udev helpers.
if [[ ! -c /dev/nvidiactl ]]; then
    mknod -m 666 /dev/nvidiactl c 195 255
fi
if [[ ! -c /dev/nvidia0 ]]; then
    mknod -m 666 /dev/nvidia0 c 195 0
fi
if [[ ! -c /dev/nvidia-modeset ]]; then
    mknod -m 666 /dev/nvidia-modeset c 195 254
fi
if [[ ! -c /dev/nvidia-uvm ]] && grep -q nvidia-uvm /proc/devices; then
    uvm_major=$(awk '$2=="nvidia-uvm"{print $1}' /proc/devices)
    if [[ -n $uvm_major ]]; then
        mknod -m 666 /dev/nvidia-uvm c "$uvm_major" 0
    fi
fi
mkdir -p /dev/dri
if [[ ! -c /dev/dri/renderD128 ]]; then
    mknod -m 666 /dev/dri/renderD128 c 226 128
fi

# Each program has its own user in the service. The workers open the card through these files.
for node in nvidiactl nvidia0 nvidia-modeset nvidia-uvm dri/renderD128; do
    [[ ! -c /dev/$node ]] || chmod 666 "/dev/$node"
done

# Inventory is read-only. Never probe a different GPU just because its
# primary node has a lower number. On nvidia-drm with fbdev=0, opening and
# closing /dev/dri/card* triggers nvkms ownership takeover + nv_drm_lastclose(),
# detaching the active UEFI GOP SOR/head and blanking the physical display.
nvidia_fbdev_off=0
if [[ -r /sys/module/nvidia_drm/parameters/fbdev ]] \
    && [[ $(cat /sys/module/nvidia_drm/parameters/fbdev 2>/dev/null || true) == [0Nn]* ]]; then
    nvidia_fbdev_off=1
fi
display_args=()
primary=
for card in /dev/dri/card[0-9]*; do
    [[ -c $card && /sys/class/drm/${card##*/}/device -ef /sys/class/drm/renderD128/device ]] || continue
    primary=$card
    if [[ $nvidia_fbdev_off == 0 ]] \
        && /usr/bin/cranos_display_owner --inventory "$card" > /run/cranos-displays; then
        display_args=(--drm-card "$card" --display-inventory /run/cranos-displays)
    elif [[ $nvidia_fbdev_off == 1 ]] \
        && /usr/bin/cranos_display_owner --inventory-sysfs "${card##*/}" > /run/cranos-displays; then
        display_args=(--drm-card "$card" --display-inventory /run/cranos-displays)
    else
        display_args=(--drm-card "$card")
    fi
    break
done
if [[ -f /mnt/etc/cranos-check-console || -f /etc/cranos-check-console ]]; then
    if [[ -z $primary ]]; then
        echo "display owner return=unavailable reason=no-matching-primary" >&2
    elif ! /usr/bin/cranos_display_owner --check-console "$primary"; then
        echo "GPU service continues without display ownership" >&2
    fi
fi

# The compiled shaders of the containers, see shader_store.h. Without this place each start compiles them again.
shader_args=()
if mkdir -p /run/shaders && mount -n -t tmpfs -o size=10%,nr_inodes=64k,mode=711,nosuid,nodev,noexec tmpfs /run/shaders; then
    shader_args=(--shader-folder /run/shaders --ready-worker 3000)
fi

if [[ -c /dev/hvc0 ]]; then
    nvenc_pid=
    cleanup_nvenc() {
        if [[ -n ${nvenc_pid:-} ]]; then
            kill "$nvenc_pid" 2>/dev/null || true
            wait "$nvenc_pid" 2>/dev/null || true
        fi
    }
    trap cleanup_nvenc EXIT
    nvenc_args=()
    if [[ -x /usr/bin/cranos_nvenc_worker ]]; then
        /usr/bin/cranos_nvenc_worker --socket /run/cranos-nvenc.sock &
        nvenc_pid=$!
        for ((attempt = 0; attempt < 40; attempt++)); do
            [[ -S /run/cranos-nvenc.sock ]] && break
            kill -0 "$nvenc_pid" 2>/dev/null || break
            sleep 0.05
        done
        if [[ -S /run/cranos-nvenc.sock ]]; then
            nvenc_args=(--nvenc-socket /run/cranos-nvenc.sock)
        fi
    fi
    compute_args=()
    if [[ -x /usr/bin/cranos_compute_worker ]]; then
        compute_args=(--compute-worker /usr/bin/cranos_compute_worker)
    fi
    /usr/bin/cranos_gpu_service --device /dev/hvc0 "${nvenc_args[@]}" "${display_args[@]}" "${compute_args[@]}" \
        "${shader_args[@]}"
    exit $?
fi

# Standalone bare-metal Milestone 2b verification path (before 0xD000_5000 is attached):
# print NVIDIA GPU + real interrupt proof, run Venus + NVENC self-tests, and unload cleanly.
for info in /proc/driver/nvidia/gpus/*/information; do
    [[ -r $info ]] && cat "$info"
done
grep -i nvidia /proc/interrupts || true
/usr/bin/cranos_gpu_service --self-test
if [[ -x /usr/bin/cranos_nvenc_worker ]]; then
    /usr/bin/cranos_nvenc_worker --self-test
fi
for mod in cranos_pfnmap nvidia-drm nvidia-uvm nvidia-modeset nvidia acpi_video_headless; do
    rmmod "$mod" 2>/dev/null || true
done
