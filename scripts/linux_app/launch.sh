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
chmod 1777 /tmp /tmp/.X11-unix
members=("$1")
if [[ $1 == shared ]]; then
    read -r -a members < /mnt/etc/cran-group
fi
if [[ " ${members[*]} " == *" wine "* || " ${members[*]} " == *" steam "* ]]; then
    insmod /mnt/overlay.ko
    mkdir /tmp/changes /tmp/work /tmp/home/prefix
    mount -n -t overlay -o lowerdir=/mnt/prefix,upperdir=/tmp/changes,workdir=/tmp/work overlay /tmp/home/prefix
    chown 1000:1000 /tmp/home/prefix
    export WINEPREFIX=/tmp/home/prefix WINEDEBUG=fixme-all WINEDLLOVERRIDES="mscoree,mshtml="
fi
chown 1000:1000 /tmp/home /tmp/run
chmod 700 /tmp/home /tmp/run
export XDG_RUNTIME_DIR=/tmp/run HOME=/tmp/home LANG=C.UTF-8 DISPLAY=:0
export XDG_CONFIG_HOME=/tmp/home/config XDG_CACHE_HOME=/tmp/home/cache
ip link set lo up
if [[ -e /mnt/net && ${CRANOS_WEB:-0} == 1 ]]; then
    /mnt/net &
    network=$!
    for ((i=0;i<100;i++)); do
        test -d /sys/class/net/cran0 && break
        kill -0 "$network" || exit 11
        sleep .03
    done
    ip addr add 10.77.0.2/30 dev cran0
    ip link set cran0 up
    ip route add default dev cran0
    kill -0 "$network"
fi
exec setpriv --reuid=1000 --regid=1000 --clear-groups /usr/bin/bash /mnt/session.sh "/mnt/apps/$1.sh"
