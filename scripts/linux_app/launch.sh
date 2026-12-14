#!/bin/bash
# This script runs only inside the disposable Linux guest.
set -euo pipefail
test -r /mnt/etc/cran-guest
[[ $# -eq 1 && $1 =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]{0,47}$ && -f /mnt/apps/$1.sh ]] || exit 64
cp -R /mnt/etc /etc
read -r uuid < /proc/sys/kernel/random/uuid
printf '%s\n' "${uuid//-/}" >/etc/machine-id
mkdir -p /var/tmp /var/cache /run
chmod 1777 /var/tmp
ln -s /mnt/opt /opt
mkdir -p /tmp/.X11-unix /dev/shm /sys /run /tmp/home /tmp/run
mount -n -t sysfs sysfs /sys
mount -n -t tmpfs -o mode=1777,size=192m tmpfs /dev/shm
grow_tmpfs() {
    local line fs mp opts mem_kb=0 cur_kb=0
    while read -r _ mp fs opts _; do
        if [[ $mp == /tmp ]]; then
            if [[ $fs == tmpfs && $opts =~ (^|,)size=([0-9]+)k(,|$) ]]; then
                cur_kb=${BASH_REMATCH[2]}
            else
                cur_kb=0
            fi
        fi
    done < /proc/mounts
    (( cur_kb > 0 )) || return 0
    while read -r line; do
        if [[ $line =~ ^MemTotal:[[:space:]]+([0-9]+)[[:space:]]+kB$ ]]; then
            mem_kb=${BASH_REMATCH[1]}
            break
        fi
    done < /proc/meminfo
    if (( mem_kb / 2 > cur_kb )); then
        mount -n -o remount,size=50% /tmp
    fi
}
grow_tmpfs
chmod 1777 /tmp /tmp/.X11-unix
# Keep private overlay metadata outside the user-writable directory.
mkdir -m 700 /tmp/volume
if [[ ${CRANOS_HOME:-0} == 1 ]]; then
    # The volume grant has its own VirtIO serial. Linux may reorder disks.
    home_device=
    for disk in vda vdb vdc; do
        serial=/sys/class/block/$disk/serial
        if [[ -r $serial && $(< "$serial") == cranos-volume ]]; then
            [[ -z $home_device ]] || exit 71
            home_device=/dev/$disk
        fi
    done
    [[ -n $home_device ]] || exit 72
    mount -n -t ext4 -o nodev,nosuid,sync,dirsync,errors=remount-ro "$home_device" /tmp/volume || exit 73
    chmod 700 /tmp/volume
    [[ ! -L /tmp/volume/files ]] || exit 74
    mkdir -p /tmp/volume/files
    mount -n --bind /tmp/volume/files /tmp/home
fi
members=("$1")
if [[ $1 == shared ]]; then
    read -r -a members < /mnt/etc/cran-group
fi
if [[ " ${members[*]} " == *" wine "* || " ${members[*]} " == *" steam "* ]]; then
    insmod /mnt/overlay.ko
    # Overlayfs requires an empty work directory after a cancelled guest.
    # The upper layer contains the durable prefix. Never remove that layer.
    [[ ! -L /tmp/volume/changes && ! -L /tmp/home/prefix ]] || exit 75
    rm -rf -- /tmp/volume/overlay-work
    mkdir /tmp/volume/overlay-work
    mkdir -p /tmp/volume/changes /tmp/home/prefix
    mount -n -t overlay -o lowerdir=/mnt/prefix,upperdir=/tmp/volume/changes,workdir=/tmp/volume/overlay-work overlay /tmp/home/prefix
    chown 1000:1000 /tmp/home/prefix
    export WINEPREFIX=/tmp/home/prefix WINEDEBUG=fixme-all WINEDLLOVERRIDES="mscoree,mshtml="
fi
if [[ -f /mnt/etc/cran-vr-audio && ( -n ${CRANOS_VR_PORT:-} || ${CRANOS_VR_AUDIO:-0} == 1 ) ]]; then
    for mod in soundcore snd snd-timer snd-pcm; do
        insmod "/mnt/$mod.ko"
    done
    insmod /mnt/snd-aloop.ko index=0 id=Loopback enable=1 pcm_substreams=1
    for dev in /dev/snd/*; do
        [[ -c $dev ]] || continue
        chown 1000:1000 "$dev"
        chmod 600 "$dev"
    done
fi
chown 1000:1000 /tmp/home /tmp/run
chmod 700 /tmp/home /tmp/run
export XDG_RUNTIME_DIR=/tmp/run HOME=/tmp/home LANG=C.UTF-8 DISPLAY=:0
export XDG_CONFIG_HOME=/tmp/home/config XDG_CACHE_HOME=/tmp/home/cache
ip link set lo up
if [[ ${CRANOS_NVENC:-0} == 1 ]]; then
    nvenc_dev=
    dev_hvc=()
    for dev in /dev/hvc*; do
        if [[ -c $dev ]] && ( : < "$dev" ) 2>/dev/null; then
            dev_hvc+=("$dev")
        fi
    done
    addr_matches=()
    for hvc in /sys/class/tty/hvc*; do
        [[ -d $hvc/device ]] || continue
        dev=/dev/${hvc##*/}
        [[ -c $dev ]] && ( : < "$dev" ) 2>/dev/null || continue
        phys=$(cd "$hvc/device" && pwd -P)
        if [[ $phys == *d0005000* ]]; then
            addr_matches+=("$dev")
        fi
    done
    if [[ ${#addr_matches[@]} -eq 1 ]]; then
        nvenc_dev=${addr_matches[0]}
    elif [[ ${#addr_matches[@]} -eq 0 && ${#dev_hvc[@]} -eq 1 ]]; then
        nvenc_dev=${dev_hvc[0]}
    fi
    [[ -n $nvenc_dev ]] || exit 76
    chown 1000:1000 "$nvenc_dev"
    chmod 600 "$nvenc_dev"
    export CRANOS_NVENC_DEVICE="$nvenc_dev"
fi
if [[ ${CRANOS_WEB:-0} == 1 || -n ${CRANOS_VR_PORT:-} ]]; then
    [[ -x /mnt/net ]] || exit 77
    net_ready="${CRANOS_NET_READY:-/tmp/cranos-net.ready}"
    rm -f "$net_ready"
    CRANOS_NET_READY="$net_ready" /mnt/net &
    network=$!
    for ((i=0;i<100;i++)); do
        if [[ -f $net_ready ]]; then
            break
        fi
        # Preserve compatibility with older /mnt/net helpers that only open cran0 without writing
        # $net_ready; a new dual-interface helper registers usb0 first and writes $net_ready last.
        if [[ -d /sys/class/net/cran0 && ! -d /sys/class/net/usb0 ]]; then
            break
        fi
        kill -0 "$network" || exit 11
        sleep .03
    done
    if [[ (! -d /sys/class/net/cran0 && ! -d /sys/class/net/usb0) || (-d /sys/class/net/usb0 && ! -f $net_ready) ]]; then
        kill "$network" 2>/dev/null || true
        exit 11
    fi
    if [[ -d /sys/class/net/cran0 ]]; then
        ip addr add 10.77.0.2/30 dev cran0
        ip link set cran0 up
        ip route add default dev cran0
    fi
    if [[ -d /sys/class/net/usb0 ]]; then
        ip link set usb0 up
    fi
    if [[ -n ${CRANOS_VR_UDP_PORTS:-} ]]; then
        printf '%s\n' "${CRANOS_VR_UDP_PORTS/-/ }" >/proc/sys/net/ipv4/ip_local_port_range
    fi
    kill -0 "$network"
fi
exec setpriv --reuid=1000 --regid=1000 --clear-groups /usr/bin/bash /mnt/session.sh "/mnt/apps/$1.sh"
