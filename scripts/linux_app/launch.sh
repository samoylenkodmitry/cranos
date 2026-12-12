#!/bin/bash
# This script runs only inside the disposable Linux guest.
set -euo pipefail
test -r /mnt/etc/cran-guest
[[ $# -eq 1 && $1 =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]{0,47}$ && -f /mnt/apps/$1.sh ]] || exit 64
cp -r /mnt/etc /etc
read -r uuid < /proc/sys/kernel/random/uuid
printf '%s\n' "${uuid//-/}" >/etc/machine-id
mkdir -p /var/tmp /var/cache /run
chmod 1777 /var/tmp
ln -s /mnt/opt /opt
mkdir -p /tmp/.X11-unix /dev/shm /sys /run /tmp/home /tmp/run
mount -n -t sysfs sysfs /sys
mount -n -t tmpfs -o mode=1777,size=192m tmpfs /dev/shm
chmod 1777 /tmp /tmp/.X11-unix
chown 1000:1000 /tmp/home /tmp/run
chmod 700 /tmp/home /tmp/run
export XDG_RUNTIME_DIR=/tmp/run HOME=/tmp/home LANG=C.UTF-8 DISPLAY=:0
export XDG_CONFIG_HOME=/tmp/home/config XDG_CACHE_HOME=/tmp/home/cache
ip link set lo up
exec setpriv --reuid=1000 --regid=1000 --clear-groups /usr/bin/bash /mnt/session.sh "/mnt/apps/$1.sh"
