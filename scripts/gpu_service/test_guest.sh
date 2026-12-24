# The start of a guest that tests the graphics card of CranOS. The scripts of build_card_test.py read this file.
# It loads the driver of the graphics service. `test_name` is the name of the lines, `driver` says if a card is there.
set -uo pipefail
export PATH=/usr/bin:/bin LD_LIBRARY_PATH=/usr/lib
mount -n -t proc proc /proc 2>/dev/null
# The tests stop or break the card of the computer that runs them. They must never run outside of their guest.
if [[ ! -f /mnt/etc/cranos-card-test ]] || ! grep -q "nokaslr acpi=off" /proc/cmdline; then
    echo "This script runs only in a test guest of CranOS." >&2
    exit 1
fi
mount -n -t sysfs sysfs /sys 2>/dev/null
mount -n -t devtmpfs devtmpfs /dev 2>/dev/null
# CranOS returns the text of the serial port. The kernel writes its log there, but only the urgent lines.
# Each line goes out at once, because the computer can stop at any step.
say() {
    local text=${1//$'\n'/ }
    printf '<1>%s: %s\n' "$test_name" "${text:0:900}" >/dev/kmsg
}
mkdir -p /tmp /run
mount -n -t tmpfs -o size=90% tmpfs /tmp
mount -n -t tmpfs tmpfs /run 2>/dev/null
if [[ -d /mnt/usr && ! -e /usr/lib/libvulkan.so.1 ]]; then
    ln -sfn /mnt/usr /usr
    ln -sfn /mnt/usr/lib /lib
    ln -sfn /mnt/usr/lib /lib64
    ln -sfn /mnt/usr/bin /bin
fi
read -r driver </mnt/etc/cranos-card-test

# The arguments are more options for the driver.
load_driver() {
    local name major
    insmod /mnt/modules/wmi.ko 2>/dev/null && insmod /mnt/modules/video.ko 2>/dev/null \
        || insmod /mnt/modules/acpi_video_headless.ko
    for name in cec drm_display_helper ttm drm_ttm_helper; do
        [[ ! -f /mnt/modules/$name.ko ]] || insmod /mnt/modules/$name.ko
    done
    insmod /mnt/modules/nvidia.ko NVreg_DynamicPowerManagement=0 NVreg_EnableMSI=1 NVreg_GpuInitOnProbe=1 "$@"
    insmod /mnt/modules/nvidia-modeset.ko
    insmod /mnt/modules/nvidia-uvm.ko
    insmod /mnt/modules/nvidia-drm.ko modeset=1 fbdev=0
    [[ -c /dev/nvidiactl ]] || mknod -m 666 /dev/nvidiactl c 195 255
    [[ -c /dev/nvidia0 ]] || mknod -m 666 /dev/nvidia0 c 195 0
    [[ -c /dev/nvidia-modeset ]] || mknod -m 666 /dev/nvidia-modeset c 195 254
    major=$(awk '$2 == "nvidia-uvm" { print $1 }' /proc/devices)
    [[ -c /dev/nvidia-uvm || -z $major ]] || mknod -m 666 /dev/nvidia-uvm c "$major" 0
}

# The last lines of the driver.
say_driver() {
    dmesg 2>/dev/null | grep -E "NVRM|Xid" | tail -n 5 | while read -r line; do say "${line:0:150}"; done
}
