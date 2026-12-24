#!/bin/bash
# Can the driver save the whole graphics card into the memory of its guest? See build_suspend_test.py.
#
# Two programs fill memory of the card. The driver saves the card, the card loses its state with a reset, the
# driver brings the card back. Then both programs must find their content and work on.
set -uo pipefail
export PATH=/usr/bin:/bin LD_LIBRARY_PATH=/usr/lib
mount -n -t proc proc /proc 2>/dev/null
# This script suspends the card of the computer that runs it. It must never run outside of its guest.
if [[ ! -f /mnt/etc/cranos-suspend-test ]] || ! grep -q "nokaslr acpi=off" /proc/cmdline; then
    echo "This script runs only in a test guest of CranOS." >&2
    exit 1
fi
mount -n -t sysfs sysfs /sys 2>/dev/null
mount -n -t devtmpfs devtmpfs /dev 2>/dev/null
# CranOS returns the text of the serial port. The kernel writes its log there, but only the urgent lines.
# Each line goes out at once, because the computer can stop at any step.
say() {
    local text=${1//$'\n'/ }
    printf '<1>suspend-test: %s\n' "${text:0:900}" >/dev/kmsg
}
mkdir -p /tmp /run
# The driver writes the memory of the card to a file in /tmp.
mount -n -t tmpfs -o size=90% tmpfs /tmp
mount -n -t tmpfs tmpfs /run 2>/dev/null
if [[ -d /mnt/usr && ! -e /usr/lib/libvulkan.so.1 ]]; then
    ln -sfn /mnt/usr /usr
    ln -sfn /mnt/usr/lib /lib
    ln -sfn /mnt/usr/lib /lib64
    ln -sfn /mnt/usr/bin /bin
fi
read -r driver </mnt/etc/cranos-suspend-test
if [[ $driver == nvidia ]]; then
    export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json
    power=/proc/driver/nvidia/suspend
    insmod /mnt/modules/wmi.ko 2>/dev/null && insmod /mnt/modules/video.ko 2>/dev/null \
        || insmod /mnt/modules/acpi_video_headless.ko
    for name in cec drm_display_helper ttm drm_ttm_helper; do
        [[ ! -f /mnt/modules/$name.ko ]] || insmod /mnt/modules/$name.ko
    done
    # The driver has the file `suspend` only without the notifiers of the kernel. The second option saves the
    # memory of the programs too, and not only the one of the driver.
    insmod /mnt/modules/nvidia.ko NVreg_DynamicPowerManagement=0 NVreg_EnableMSI=1 NVreg_GpuInitOnProbe=1 \
        NVreg_UseKernelSuspendNotifiers=0 NVreg_PreserveVideoMemoryAllocations=1 NVreg_TemporaryFilePath=/tmp
    insmod /mnt/modules/nvidia-modeset.ko
    insmod /mnt/modules/nvidia-uvm.ko
    insmod /mnt/modules/nvidia-drm.ko modeset=1 fbdev=0
    [[ -c /dev/nvidiactl ]] || mknod -m 666 /dev/nvidiactl c 195 255
    [[ -c /dev/nvidia0 ]] || mknod -m 666 /dev/nvidia0 c 195 0
    [[ -c /dev/nvidia-modeset ]] || mknod -m 666 /dev/nvidia-modeset c 195 254
    major=$(awk '$2 == "nvidia-uvm" { print $1 }' /proc/devices)
    [[ -c /dev/nvidia-uvm || -z $major ]] || mknod -m 666 /dev/nvidia-uvm c "$major" 0
    for card in /sys/bus/pci/drivers/nvidia/0*; do break; done
    reset=$card/reset
else
    # The same steps without a card. They test this script and nothing more.
    export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/lvp_icd.json
    power=/run/power reset=/run/reset
    : >$power; : >$reset
fi

milliseconds() { local now=${EPOCHREALTIME/./}; echo $((now / 1000)); }
used_mib() { df -k /tmp | awk 'END { printf "%d", $3 / 1024 }'; }
free_mib() { awk '/MemAvailable/ { printf "%d", $2 / 1024 }' /proc/meminfo; }

# Writes one word to a file of the kernel. Prints the time or the error. The write can hang forever.
order() {
    local begin pid
    begin=$(milliseconds)
    (echo "$2" >"$1") 2>/run/error &
    pid=$!
    while kill -0 $pid 2>/dev/null; do
        if (($(milliseconds) - begin > 60000)); then
            echo "HANGS"
            cat /proc/$pid/stack
            return 1
        fi
        sleep 0.02
    done
    if wait $pid; then
        echo "$(($(milliseconds) - begin)) ms"
    else
        echo "FAILS $(tr '\n' ' ' </run/error)"
        return 1
    fi
}

last() { tail -n 1 /run/"$1" 2>/dev/null; }
round() { local line; line=$(last "$1"); [[ $line =~ round=([0-9]+) ]] && echo "${BASH_REMATCH[1]}" || echo 0; }

# Both programs must check the memory two more times. The content must be right.
goes_on() {
    local a b tries
    a=$(round a) b=$(round b)
    for ((tries = 0; tries < 200; tries++)); do
        if (($(round a) >= a + 2 && $(round b) >= b + 2)); then
            [[ $(last a) == *"bad=0 "* && $(last b) == *"bad=0 "* ]] && echo yes || echo "NO, wrong content"
            return
        fi
        kill -0 "$first" 2>/dev/null && kill -0 "$second" 2>/dev/null || break
        sleep 0.1
    done
    echo "NO, no more rounds"
}

# Ends the old programs and starts two new ones. Then `works` says if they work.
start_programs() {
    [[ -z ${first:-} ]] || kill -9 "$first" "$second" 2>/dev/null
    card_memory >/run/a 2>&1 &
    first=$!
    card_memory >/run/b 2>&1 &
    second=$!
    works=$(goes_on)
}

# Saves the card, resets it or not, and brings it back. The arguments: word for the driver, yes or no.
turn() {
    local name="$1, reset=$2" text before result=ok
    text="$name:"
    say "$text starts"
    before=$(used_mib)
    if ! text+=" save $(order "$power" "$1")"; then
        result="no save"
    else
        text+=", saved=$(($(used_mib) - before)) MiB, free=$(free_mib) MiB"
        if [[ $2 == yes ]]; then
            text+=", reset $(order "$reset" 1)" || result="no reset"
            sleep 3
        fi
        text+=", back $(order "$power" resume)" || result="not back"
        works=$(goes_on)
        text+=", programs go on: $works, round $(round a) and $(round b)"
        [[ $works == yes || $result != ok ]] || result="programs fail"
    fi
    say "$text"
    [[ $text != *HANGS* ]] || result=hangs
    answer+=" [$name: $result]"
    [[ $result != hangs ]] || return 1
    # The next turn needs working programs. A failure of this one says nothing about the next one.
    [[ $result != ok ]] || return 0
    start_programs
    say "new programs work: $works"
    [[ $works == yes ]]
}

answer=
start_programs
say "driver $driver. $(grep -E "PreserveVideoMemory|KernelSuspendNotifiers|TemporaryFilePath" \
    /proc/driver/nvidia/params 2>/dev/null)"
[[ -f $power && -f $reset ]] || say "missing: $(cat "$power" "$reset" 2>&1 >/dev/null)"
say "before: programs work: $works. $(last a). $(last b). free=$(free_mib) MiB"
if [[ $works == yes ]] && turn suspend no && turn hibernate no && turn suspend yes && turn hibernate yes; then
    # The same reset without a save. The programs must fail here, or the reset proves nothing.
    say "no save, reset=yes: starts"
    lost="reset $(order "$reset" 1), programs go on: $(goes_on)"
    say "no save, reset=yes: $lost"
    if [[ $lost == *yes ]]; then
        answer+=" [reset without a save: programs go on, so the reset proves nothing]"
    else
        answer+=" [reset without a save: programs fail, as they must]"
    fi
fi
say "programs: $(last a) / $(last b)"
dmesg 2>/dev/null | grep -E "NVRM|Xid" | tail -n 5 | while read -r line; do say "${line:0:150}"; done
say "answer:${answer:- the programs do not work before the first save}"
