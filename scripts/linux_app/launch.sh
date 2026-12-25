#!/bin/bash
# This script runs only inside the disposable Linux guest.
set -euo pipefail
test -r /mnt/etc/cran-guest
[[ $# -eq 1 && $1 =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]{0,47}$ ]] || exit 64
if [[ $1 == base ]]; then
    [[ -x /mnt/cranos_snap_wait ]] || exit 64
elif [[ $1 != zygote ]]; then
    [[ -f /mnt/apps/$1.sh ]] || exit 64
else
    [[ -x /mnt/cranos_zygote ]] || exit 64
fi
# An image from an early builder lacks some commands of these scripts. The guest tools have them.
commands=/mnt/cranos/commands
[[ :$PATH: == *":$commands:"* ]] || export PATH=$PATH:$commands
if [[ ${CRANOS_SKIP_BASE_INIT:-0} != 1 ]]; then
# GTK starts bwrap for each image. The kernel rejects its pivot_root call on the initramfs
# root. bwrap also needs a real /usr with the usual links to it. Build that root here and
# mount it over the old one, as switch_root does. A chroot without the move would disable
# user namespaces and the Chrome sandbox.
if [[ ${CRANOS_ROOT_MOVED:-0} != 1 ]]; then
    mkdir /guest_root
    mount -n -t tmpfs -o mode=0755 tmpfs /guest_root
    cd /guest_root
    for path in /*; do
        name=${path#/}
        case $name in
            guest_root|usr|bin|sbin|lib|lib64) continue ;;
        esac
        if [[ -d $path && ! -L $path ]]; then
            mkdir "$name"
            mount -n --rbind "$path" "$name"
        else
            cp -a "$path" "$name"
        fi
    done
    mkdir usr
    mount -n --rbind /mnt/usr usr
    ln -s usr/bin bin
    ln -s usr/bin sbin
    ln -s usr/lib lib
    ln -s usr/lib lib64
    mount -n --move . /
    CRANOS_ROOT_MOVED=1 exec chroot . /usr/bin/bash "$0" "$@"
fi
mkdir -p /etc
for f in /mnt/etc/* /mnt/etc/.[!.]*; do
    [[ -e $f || -L $f ]] || continue
    base=${f##*/}
    [[ $base == machine-id ]] || ln -sfn "$f" "/etc/$base"
done
# Images from before the rules for the general font names have this one line. It gives one font for
# sans-serif, serif and monospace. An image with other font settings keeps them.
if [[ -f /mnt/cranos/fonts.conf && -f /mnt/etc/fonts/fonts.conf && $(< /mnt/etc/fonts/fonts.conf) == \
      '<fontconfig><dir>/usr/share/fonts</dir><cachedir>/tmp/fonts</cachedir></fontconfig>' ]]; then
    rm /etc/fonts
    mkdir /etc/fonts
    ln -s /mnt/etc/fonts/* /etc/fonts/
    ln -sfn /mnt/cranos/fonts.conf /etc/fonts/fonts.conf
fi
if [[ -n ${TZDIR:-} && -n ${TZ:-} && -f $TZDIR/$TZ ]]; then
    ln -sfn "$TZDIR/$TZ" /etc/localtime
    unset TZ TZDIR
fi
read -r uuid < /proc/sys/kernel/random/uuid
printf '%s\n' "${uuid//-/}" >/etc/machine-id
mkdir -p /var/tmp /var/cache /run
chmod 1777 /var/tmp
ln -sfn /mnt/opt /opt
mkdir -p /tmp/.X11-unix /dev/shm /dev/pts /sys /run /tmp/home /tmp/run
ln -sfn /proc/self/fd /dev/fd
ln -sfn /proc/self/fd/0 /dev/stdin
ln -sfn /proc/self/fd/1 /dev/stdout
ln -sfn /proc/self/fd/2 /dev/stderr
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
has_mount() {
    local _dev mp _rest
    while read -r _dev mp _rest || [[ -n ${_dev:-} ]]; do
        [[ $mp == "$1" ]] && return 0
    done < /proc/mounts
    return 1
}
if ! has_mount /dev/pts; then
    mount -n -t devpts -o newinstance,ptmxmode=0666,mode=0620 devpts /dev/pts 2>/dev/null \
        || mount -n -t devpts devpts /dev/pts 2>/dev/null || true
fi
if [[ -c /dev/pts/ptmx ]]; then
    ln -sfn /dev/pts/ptmx /dev/ptmx 2>/dev/null || true
fi
chmod 666 /dev/ptmx /dev/pts/ptmx 2>/dev/null || true
ip link set lo up
# Keep private overlay metadata outside the user-writable directory.
mkdir -m 700 /tmp/volume
chown 1000:1000 /tmp/home /tmp/run
chmod 700 /tmp/home /tmp/run
if [[ ! -c /dev/fuse && -r /proc/modules && -f /mnt/fuse.ko ]]; then
    insmod /mnt/fuse.ko || true
fi
mkdir -p /sys/fs/cgroup
if mount -n -t cgroup2 cgroup2 /sys/fs/cgroup 2>/dev/null; then
    [[ -w /sys/fs/cgroup/cgroup.subtree_control ]] && printf '+memory +pids\n' > /sys/fs/cgroup/cgroup.subtree_control 2>/dev/null || true
fi
# An image from an older builder has no program that gives a link to the desktop.
# A program from a template of the image takes these names from here, also with cranos_init.
if [[ -x /mnt/cranos/bin/xdg-open && ! -f /mnt/usr/share/applications/cranos-open.desktop ]]; then
    export PATH=/mnt/cranos/bin:$PATH XDG_DATA_DIRS=/mnt/cranos/share:/usr/share:/usr/local/share
fi
# The desktop draws the title bar with its buttons. These defaults tell a program that draws its own
# title bar to put no buttons there. GTK reads the last folder last, then the home of the person.
if [[ -d /mnt/cranos/window ]]; then
    export XDG_CONFIG_DIRS=${XDG_CONFIG_DIRS:-/etc/xdg}:/mnt/cranos/window
    # A portal of the image finds the service with the look of the desktop there.
    export XDG_DATA_DIRS=${XDG_DATA_DIRS:-/usr/share:/usr/local/share}:/mnt/cranos/window
    if [[ ! -e /etc/dconf/profile/user ]]; then
        export DCONF_PROFILE=/mnt/cranos/window/dconf-profile
        # The database "cranos_look" of the profile. An older desktop does not give the look.
        look=/tools/look.db
        [[ -f $look ]] || look=/mnt/cranos/window/dconf
        mkdir -p /tmp/run/dconf-service
        ln -sfn "$look" /tmp/run/dconf-service/cranos_look
        chown 1000:1000 /tmp/run/dconf-service
    fi
    if [[ ! -e /etc/glib-2.0/settings/defaults ]]; then
        { mkdir -p /etc/glib-2.0/settings && ln -s /mnt/cranos/window/gsettings /etc/glib-2.0/settings/defaults; } \
            2>/dev/null || true
    fi
fi
fi
if [[ $1 == base ]]; then
    exec /mnt/cranos_snap_wait --base-template
fi
# The fork has now attached its own image. The native helper can finish the
# session or return to this script without repeating the root setup.
if [[ ${CRANOS_LINUX_FORK:-0} == 1 && ${CRANOS_SKIP_BASE_INIT:-0} != 1 &&
      -x /mnt/cranos_init && -f /mnt/etc/cran-init-v1 ]]; then
    export CRANOS_SKIP_BASE_INIT=1
    exec /mnt/cranos_init "$1"
fi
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
    mount -n -t ext4 -o nodev,nosuid,noatime,commit=1,errors=remount-ro "$home_device" /tmp/volume || exit 73
    [[ -w /proc/sys/vm/dirty_writeback_centisecs ]] && printf '50\n' > /proc/sys/vm/dirty_writeback_centisecs || true
    [[ -w /proc/sys/vm/dirty_expire_centisecs ]] && printf '100\n' > /proc/sys/vm/dirty_expire_centisecs || true
    chmod 700 /tmp/volume
    [[ ! -L /tmp/volume/files ]] || exit 74
    mkdir -p /tmp/volume/files
    mount -n --bind /tmp/volume/files /tmp/home
fi
has_fs() {
    local a b
    while read -r a b || [[ -n ${a:-} ]]; do
        [[ $a == "$1" || $b == "$1" ]] && return 0
    done < /proc/filesystems
    return 1
}
if [[ ${CRANOS_AUDIO:-0} == 1 && -f /mnt/etc/cran-audio-v1 ]] ||
   [[ -f /mnt/etc/cran-vr-audio && ( -n ${CRANOS_VR_PORT:-} || ${CRANOS_VR_BUS:-0} == 1 || ${CRANOS_VR_AUDIO:-0} == 1 ) ]]; then
    if [[ ! -c /dev/snd/pcmC0D1c && -r /proc/modules ]]; then
        for mod in soundcore snd snd-timer snd-pcm; do
            [[ ! -f "/mnt/$mod.ko" ]] || insmod "/mnt/$mod.ko"
        done
        [[ ! -f /mnt/snd-aloop.ko ]] || insmod /mnt/snd-aloop.ko index=0 id=Loopback enable=1 pcm_substreams=1
    fi
    for dev in /dev/snd/*; do
        [[ -c $dev ]] || continue
        chown 1000:1000 "$dev"
        chmod 666 "$dev"
    done
    # Always route VR game containers through CranOS's unified audio mixer (`--speakers`),
    # which fans mixed PCM out to CranOS HDA speakers, Quest headset, or Both according to system audio config.
    if [[ ${CRANOS_AUDIO:-0} != 1 && ${CRANOS_VR_BUS:-0} == 1 && -x /mnt/vr_audio && -f /mnt/etc/cran-audio-v1 ]]; then
        export CRANOS_AUDIO=1
    fi
    if [[ ${CRANOS_AUDIO:-0} == 1 ]]; then
        [[ -x /mnt/vr_audio && -c /dev/snd/pcmC0D1c ]] || exit 78
        # The busy programs of the guest must not hold up its sound.
        (
            ulimit -r 10 || true
            exec setpriv --reuid=1000 --regid=1000 --clear-groups /mnt/vr_audio --speakers
        ) &
    fi
fi
# The folder service then keeps the marks of overlayfs in the home. An older service does not read this.
[[ ! -d /mnt/prefix ]] || export CRANOS_VFS_LAYERS=1
if [[ ${CRANOS_VFS_RO:-0} == 1 ]]; then
    [[ -x /mnt/vfs_ro && -f /mnt/etc/cran-vfs-ro-v1 ]] || exit 79
    if [[ ! -c /dev/fuse && -r /proc/modules && -f /mnt/fuse.ko ]]; then
        insmod /mnt/fuse.ko
    fi
    vfs_root="${CRANOS_VFS_ROOT:-/cranos}"
    vfs_ready="${CRANOS_VFS_READY:-/tmp/cranos-vfs.ready}"
    mkdir -p "$vfs_root"
    rm -f "$vfs_ready"
    vfs_args=("$vfs_root" "$vfs_ready")
    if [[ ${CRANOS_DIR_HOME:-0} == 1 || ",${CRANOS_MOUNTS:-}," == *":rw,"* ]]; then
        vfs_args=(--rw "${vfs_args[@]}")
    fi
    /mnt/vfs_ro "${vfs_args[@]}" &
    vfs_pid=$!
    for ((i=0;i<500;i++)); do
        [[ -f $vfs_ready ]] && break
        kill -0 "$vfs_pid" 2>/dev/null || exit 79
        if (( i < 40 )); then sleep .002; else sleep .02; fi
    done
    if [[ ! -f $vfs_ready ]] || ! kill -0 "$vfs_pid" 2>/dev/null; then
        kill "$vfs_pid" 2>/dev/null || true
        exit 79
    fi
    export CRANOS_VFS_ROOT="$vfs_root"
fi
chown 1000:1000 /tmp/home /tmp/run
chmod 700 /tmp/home /tmp/run
export XDG_RUNTIME_DIR=/tmp/run HOME=/tmp/home LANG=C.UTF-8 DISPLAY=:0
export XDG_CONFIG_HOME=/tmp/home/config XDG_CACHE_HOME=/tmp/home/cache
# Scoped live VFS grants (/grants) and per-container configured host mounts (/host/<alias>).
vfs_base=
if [[ ${CRANOS_VFS_RO:-0} == 1 && -n ${CRANOS_VFS_ROOT:-} && -d ${CRANOS_VFS_ROOT:-} ]]; then
    vfs_base="$CRANOS_VFS_ROOT"
elif [[ -n ${CRANOS_MOUNTS:-} || ${CRANOS_DIR_HOME:-0} == 1 ]] || ( [[ ${CRANOS_GRANTS:-1} == 1 ]] && [[ -x /mnt/vfs_ro ]] && ( [[ -c /dev/fuse || -f /mnt/fuse.ko ]] ) ); then
    if [[ -n ${CRANOS_MOUNTS:-} || ${CRANOS_DIR_HOME:-0} == 1 ]]; then
        [[ -x /mnt/vfs_ro ]] || exit 79
    fi
    if [[ ! -c /dev/fuse && -r /proc/modules && -f /mnt/fuse.ko ]]; then
        insmod /mnt/fuse.ko
    fi
    vfs_base=/run/cranos-vfs
    vfs_scoped_ready=/tmp/cranos-vfs-scoped.ready
    mkdir -p -m 700 "$vfs_base"
    rm -f "$vfs_scoped_ready"
    vfs_scoped_args=("$vfs_base" "$vfs_scoped_ready")
    if [[ ${CRANOS_DIR_HOME:-0} == 1 || ",${CRANOS_MOUNTS:-}," == *":rw,"* ]]; then
        vfs_scoped_args=(--rw "${vfs_scoped_args[@]}")
    fi
    if [[ -f /mnt/etc/cran-vfs-daemon-v1 ]]; then
        if ! /mnt/vfs_ro --daemon "${vfs_scoped_args[@]}" || [[ ! -s $vfs_scoped_ready ]]; then
            if [[ -n ${CRANOS_MOUNTS:-} || ${CRANOS_DIR_HOME:-0} == 1 ]]; then
                exit 79
            fi
            vfs_base=
        fi
    else
        /mnt/vfs_ro "${vfs_scoped_args[@]}" &
        vfs_scoped_pid=$!
        for ((i=0;i<500;i++)); do
            [[ -f $vfs_scoped_ready ]] && break
            kill -0 "$vfs_scoped_pid" 2>/dev/null || break
            if (( i < 40 )); then sleep .002; else sleep .02; fi
        done
        if [[ ! -f $vfs_scoped_ready ]] || ! kill -0 "$vfs_scoped_pid" 2>/dev/null; then
            kill "$vfs_scoped_pid" 2>/dev/null || true
            if [[ -n ${CRANOS_MOUNTS:-} || ${CRANOS_DIR_HOME:-0} == 1 ]]; then
                exit 79
            fi
            vfs_base=
        fi
    fi
fi
if [[ -n $vfs_base ]]; then
    if [[ ${CRANOS_DIR_HOME:-0} == 1 && ${CRANOS_HOME:-0} != 1 ]]; then
        [[ -d "$vfs_base/home" ]] || exit 79
        mount -n --bind "$vfs_base/home" /tmp/home
    fi
    if [[ ${CRANOS_GRANTS:-1} == 1 && -d "$vfs_base/grants" ]]; then
        mkdir -p /grants
        mount -n --bind "$vfs_base/grants" /grants
    fi
    if [[ -n ${CRANOS_MOUNTS:-} ]]; then
        IFS=',' read -r -a cranos_mount_specs <<< "$CRANOS_MOUNTS"
        for spec in "${cranos_mount_specs[@]}"; do
            [[ -n $spec ]] || continue
            alias="${spec%%:*}"
            mode="${spec#*:}"
            [[ $alias =~ ^[A-Za-z0-9][A-Za-z0-9_-]{0,31}$ && $mode =~ ^(ro|cow|rw)$ ]] || exit 79
            src="$vfs_base/mounts/$alias"
            dst="/host/$alias"
            [[ -d $src ]] || exit 79
            mkdir -p "$dst"
            if [[ $mode == ro || $mode == rw ]]; then
                mount -n --bind "$src" "$dst"
            else
                if ! has_fs overlay && [[ -r /proc/modules && -f /mnt/overlay.ko ]]; then
                    insmod /mnt/overlay.ko
                fi
                if [[ ${CRANOS_HOME:-0} == 1 ]]; then
                    cow_root="/tmp/volume/cow/$alias"
                else
                    cow_root="/tmp/cow/$alias"
                fi
                cow_upper="$cow_root/upper"
                cow_work="$cow_root/work"
                rm -rf -- "$cow_work"
                mkdir -p "$cow_upper" "$cow_work"
                mount -n -t overlay -o "lowerdir=$src,upperdir=$cow_upper,workdir=$cow_work" overlay "$dst"
                chown 1000:1000 "$dst" "$cow_upper" 2>/dev/null || true
            fi
        done
    fi
    # Keep current mounts accessible through ~/Host even after the user edits the sidebars.
    host_bookmarks=()
    # The application writes its settings here. An older launcher left these folders to root in a
    # saved home, so give them to the application at each start.
    home_owned=(/tmp/home/Host /tmp/home/{.config,config}{,/gtk-3.0})
    mkdir -p "${home_owned[@]}"
    if [[ ${CRANOS_VFS_RO:-0} == 1 && -d /cranos ]]; then
        if [[ ! -e /tmp/home/Host/CranOS && ! -L /tmp/home/Host/CranOS ]]; then
            ln -s /cranos /tmp/home/Host/CranOS
        fi
        host_bookmarks+=("file:///cranos CranOS Host")
    fi
    if [[ -n ${CRANOS_MOUNTS:-} ]]; then
        IFS=',' read -r -a cranos_bm_specs <<< "$CRANOS_MOUNTS"
        for spec in "${cranos_bm_specs[@]}"; do
            [[ -n $spec ]] || continue
            alias="${spec%%:*}"
            [[ -d "/host/$alias" ]] || continue
            if [[ ! -e "/tmp/home/Host/$alias" && ! -L "/tmp/home/Host/$alias" ]]; then
                ln -s "/host/$alias" "/tmp/home/Host/$alias"
            fi
            host_bookmarks+=("file:///host/$alias Host: $alias")
        done
    fi
    if [[ ${#host_bookmarks[@]} -gt 0 ]]; then
        qt_urls="file:///tmp/home, file:///tmp/home/Host"
        for bm in "${host_bookmarks[@]}"; do
            qt_urls="$qt_urls, ${bm%% *}"
        done
        # Seed each missing file separately. A saved home can have different settings in
        # the two config folders. An empty bookmarks file is also a user preference.
        for config_dir in /tmp/home/{.config,config}; do
            gtk_file="$config_dir/gtk-3.0/bookmarks"
            qt_file="$config_dir/QtProject.conf"
            if [[ ! -e $gtk_file && ! -L $gtk_file ]]; then
                printf '%s\n' "file:///tmp/home/Host Host" "${host_bookmarks[@]}" > "$gtk_file"
                home_owned+=("$gtk_file")
            fi
            if [[ ! -e $qt_file && ! -L $qt_file ]]; then
                printf '[FileDialog]\nshortcuts=%s\nsidebarUrls=%s\n' "$qt_urls" "$qt_urls" > "$qt_file"
                home_owned+=("$qt_file")
            fi
        done
    fi
    chown 1000:1000 "${home_owned[@]}" 2>/dev/null || true
fi
unset CRANOS_VFS_LAYERS
# An image can bring a prepared folder for the home. The home keeps its changes in a layer on top. So a new home
# has the whole folder at once, an update of the image reaches each home, and a file of the home always wins.
# A home that uses the default folder of Wine keeps it.
if [[ -d /mnt/prefix && ( -e /tmp/home/prefix || ! -e /tmp/home/.wine ) ]]; then
    if ! has_fs overlay && [[ -r /proc/modules && -f /mnt/overlay.ko ]]; then
        insmod /mnt/overlay.ko
    fi
    changes=/tmp/volume/changes layer_work=/tmp/volume/overlay-work version=/tmp/volume/prefix-version
    folder_home=0
    if [[ -n $vfs_base && ${CRANOS_DIR_HOME:-0} == 1 && ${CRANOS_HOME:-0} != 1 ]]; then
        folder_home=1
        changes=$vfs_base/home/prefix layer_work=$vfs_base/home/.cran-overlay-work
        version=$vfs_base/home/.cran-prefix-version
    fi
    if [[ -L $changes || -L /tmp/home/prefix ]]; then
        # A person can have the folder at another place.
        [[ $folder_home == 1 ]] || exit 75
    else
        # Overlayfs requires an empty work directory after a cancelled guest.
        # The upper layer contains the durable prefix. Never remove that layer.
        rm -rf -- "$layer_work"
        mkdir "$layer_work"
        mkdir -p "$changes" /tmp/home/prefix
        if mount -n -t overlay -o "lowerdir=/mnt/prefix,upperdir=$changes,workdir=$layer_work" overlay /tmp/home/prefix; then
            # Wine renews its registry after an update. It compares the version in this file with its own.
            # The registry is in the home, so the home keeps the version of its first start until Wine
            # writes a new one.
            if [[ -r /mnt/prefix/.update-timestamp && ! -e $changes/.update-timestamp ]]; then
                now=$(< /mnt/prefix/.update-timestamp)
                if [[ ! -s $version ]]; then
                    printf '%s\n' "$now" > "$version"
                elif [[ $(< "$version") != "$now" ]]; then
                    printf '%s\n' "$(< "$version")" > /tmp/home/prefix/.update-timestamp
                    chown 1000:1000 /tmp/home/prefix/.update-timestamp
                fi
            fi
        elif [[ $folder_home == 1 ]]; then
            echo "launch.sh: this volume cannot hold changes of the prepared folder, so the program fills its own" >&2
            rm -rf -- "$layer_work"
        else
            exit 75
        fi
        chown 1000:1000 /tmp/home/prefix
    fi
    export WINEPREFIX=/tmp/home/prefix WINEDEBUG=fixme-all WINEDLLOVERRIDES="mscoree,mshtml="
fi
if [[ -n ${CRANOS_OPEN_FILE:-} ]]; then
    if [[ $CRANOS_OPEN_FILE == /grants/* && $CRANOS_OPEN_FILE != *..* && -e $CRANOS_OPEN_FILE && ! -L $CRANOS_OPEN_FILE ]]; then
        export CRANOS_OPEN_FILE="$CRANOS_OPEN_FILE"
    elif [[ -f $CRANOS_OPEN_FILE && ! -L $CRANOS_OPEN_FILE ]]; then
        open_base=${CRANOS_OPEN_FILE##*/}
        if [[ $open_base =~ ^[A-Za-z0-9_-][A-Za-z0-9._-]{0,95}$ && $open_base != . && $open_base != .. ]]; then
            mkdir -p /tmp/open
            cp -- "$CRANOS_OPEN_FILE" "/tmp/open/$open_base"
            chown 1000:1000 /tmp/open "/tmp/open/$open_base"
            chmod 755 /tmp/open
            chmod 444 "/tmp/open/$open_base"
            export CRANOS_OPEN_FILE="/tmp/open/$open_base"
        else
            echo "launch.sh: rejected unsafe CRANOS_OPEN_FILE basename: $open_base" >&2
            unset CRANOS_OPEN_FILE
        fi
    else
        echo "launch.sh: CRANOS_OPEN_FILE missing or symlink: $CRANOS_OPEN_FILE" >&2
        unset CRANOS_OPEN_FILE
    fi
fi
if [[ ${CRANOS_DIRECT_GPU:-0} == 1 ]]; then
    mod_dir=/mnt/modules
    [[ -d $mod_dir ]] || mod_dir=/mnt
    if [[ -f $mod_dir/wmi.ko && -f $mod_dir/video.ko ]] \
        && insmod "$mod_dir/wmi.ko" 2>/dev/null \
        && insmod "$mod_dir/video.ko" 2>/dev/null; then
        :
    elif [[ -f $mod_dir/acpi_video_headless.ko ]]; then
        insmod "$mod_dir/acpi_video_headless.ko"
    fi
    for mod in cec drm_display_helper ttm drm_ttm_helper nvidia nvidia-modeset nvidia-uvm nvidia-drm; do
        if [[ -f $mod_dir/$mod.ko ]]; then
            if [[ $mod == nvidia ]]; then
                insmod "$mod_dir/$mod.ko" NVreg_DynamicPowerManagement=0 NVreg_EnableMSI=1 NVreg_GpuInitOnProbe=1
            elif [[ $mod == nvidia-drm ]]; then
                insmod "$mod_dir/$mod.ko" modeset=1 fbdev=0
            else
                insmod "$mod_dir/$mod.ko"
            fi
        fi
    done
    [[ -c /dev/nvidiactl ]] || mknod -m 666 /dev/nvidiactl c 195 255
    [[ -c /dev/nvidia0 ]] || mknod -m 666 /dev/nvidia0 c 195 0
    [[ -c /dev/nvidia-modeset ]] || mknod -m 666 /dev/nvidia-modeset c 195 254
    if [[ ! -c /dev/nvidia-uvm ]]; then
        uvm_major=
        while read -r major name; do
            if [[ $name == nvidia-uvm ]]; then
                uvm_major=$major
                break
            fi
        done < /proc/devices
        [[ -n $uvm_major ]] && mknod -m 666 /dev/nvidia-uvm c "$uvm_major" 0
    fi
    mkdir -p /dev/dri
    [[ -c /dev/dri/renderD128 ]] || mknod -m 666 /dev/dri/renderD128 c 226 128
    for dev in /dev/nvidiactl /dev/nvidia0 /dev/nvidia-modeset /dev/nvidia-uvm /dev/dri/renderD128; do
        [[ -c $dev ]] && chmod 666 "$dev"
    done
    nvenc_worker=
    if [[ -x /usr/bin/cranos_nvenc_worker ]]; then
        nvenc_worker=/usr/bin/cranos_nvenc_worker
    elif [[ -x /mnt/cranos_nvenc_worker ]]; then
        nvenc_worker=/mnt/cranos_nvenc_worker
    fi
    if [[ -n ${CRANOS_VR_PORT:-} ]]; then
        [[ -n $nvenc_worker ]] || { echo "Missing direct GPU encoder worker" >&2; exit 78; }
        nvenc_sock="${CRANOS_NVENC_SOCKET:-/tmp/cranos-nvenc.sock}"
        rm -f "$nvenc_sock"
        VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json \
            VK_DRIVER_FILES=/usr/share/vulkan/icd.d/nvidia_icd.json \
            __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json \
            "$nvenc_worker" --socket "$nvenc_sock" >/tmp/nvenc-worker.log 2>&1 &
        nvenc_worker_pid=$!
        for ((i=0;i<60;i++)); do
            [[ -S $nvenc_sock ]] && break
            kill -0 "$nvenc_worker_pid" 2>/dev/null || break
            sleep .05
        done
        if [[ ! -S $nvenc_sock ]] || ! kill -0 "$nvenc_worker_pid" 2>/dev/null; then
            kill "$nvenc_worker_pid" 2>/dev/null || true
            echo "Direct GPU encoder failed to open its socket" >&2
            exit 78
        fi
        chmod 666 "$nvenc_sock"
        export CRANOS_NVENC_SOCKET="$nvenc_sock"
    fi
fi
if [[ ${CRANOS_NVENC:-0} == 1 || ${CRANOS_VR_BUS:-0} == 1 ]]; then
    [[ ${CRANOS_NVENC:-0} == 1 ]] || exit 76
    bus_matches=()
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
        elif [[ $phys == *d0006000* ]]; then
            bus_matches+=("$dev")
        fi
    done
    # Linux 6.18 registers parentless HVC ttys. In this guest the two
    # virtio consoles are the only HVC adapters. The driver numbers its
    # terminals from one and the tty layer numbers the same pair from zero.
    # Follow the platform resource to the port before reading its terminal.
    resolve_console_ports() {
        local path name base _ device addr key value node
        local gpu_mmio= bus_mmio=
        while read -r base _ device; do
            [[ $device =~ ^virtio-mmio\.[0-9]+$ ]] || continue
            case ${base%%-*} in
                d0005000) gpu_mmio=$device ;;
                d0006000) bus_mmio=$device ;;
            esac
        done </proc/iomem
        [[ -n $gpu_mmio && -n $bus_mmio && $gpu_mmio != "$bus_mmio" ]] || return 1
        for path in /sys/class/virtio-ports/vport*p0; do
            [[ -d $path ]] || continue
            name=${path##*/}
            addr=$(cd "$path" && pwd -P)
            case $addr in
                */"$gpu_mmio"/virtio*|*/"$bus_mmio"/virtio*) ;;
                *) return 1 ;;
            esac
            node=
            while read -r key value; do
                if [[ $key == console_vtermno: && $value =~ ^[12]$ ]]; then
                    node=/dev/hvc$((value - 1))
                fi
            done <"/sys/kernel/debug/virtio-ports/$name"
            [[ -n $node && ( $node == "${dev_hvc[0]}" || $node == "${dev_hvc[1]}" ) ]] || return 1
            if [[ $addr == */"$gpu_mmio"/virtio* ]]; then
                addr_matches+=("$node")
            else
                bus_matches+=("$node")
            fi
        done
    }
    if [[ ${CRANOS_VR_BUS:-0} == 1 ]]; then
        [[ -z ${CRANOS_VR_PORT:-} ]] || exit 76
        if [[ ${#addr_matches[@]} == 0 && ${#bus_matches[@]} == 0 && ${#dev_hvc[@]} == 2 ]]; then
            mount -n -t debugfs -o ro,nodev,nosuid,noexec debugfs /sys/kernel/debug || exit 76
            resolved=1
            resolve_console_ports || resolved=0
            umount -n /sys/kernel/debug || exit 76
            [[ $resolved == 1 ]] || exit 76
        fi
        [[ ${#addr_matches[@]} == 1 && ${#bus_matches[@]} == 1 ]] || exit 76
        nvenc_dev=${addr_matches[0]}
        bus_dev=${bus_matches[0]}
        [[ $bus_dev != "$nvenc_dev" ]] || exit 76
        chown 1000:1000 "$bus_dev"
        chmod 600 "$bus_dev"
        export CRANOS_VR_BUS_DEVICE="$bus_dev"
    elif [[ ${#addr_matches[@]} -eq 1 ]]; then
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
        if (( i < 50 )); then sleep .001; else sleep .025; fi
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
# The session bus of the programs. Its daemon starts with the first program that connects.
if [[ -x /mnt/cranos_notify ]] &&
    setpriv --reuid=1000 --regid=1000 --clear-groups /mnt/cranos_notify --start-bus "$XDG_RUNTIME_DIR/bus"; then
    # Nothing in the guest reads the names of buttons aloud.
    export DBUS_SESSION_BUS_ADDRESS="unix:path=$XDG_RUNTIME_DIR/bus" NO_AT_BRIDGE=1 GTK_A11Y=none
fi
# The tools of this CranOS that did not start in this image (guest_tools.c).
if [[ -s /tools/kept ]]; then
    printf '%s\n' "$(< /tools/kept)" >&2
fi
if [[ ${1:-} == zygote ]]; then
    if [[ ${CRANOS_LIVE_SNAP:-0} == 1 && -x /mnt/cranos_snap_wait ]]; then
        exec /mnt/cranos_snap_wait --live-session -- /mnt/cranos_zygote
    fi
    exec /mnt/cranos_zygote
fi
if [[ ${1:-} == pkgbuilder ]]; then
    exec /usr/bin/bash /mnt/apps/pkgbuilder.sh
fi
# The package data decides if a program can take one more file after its start. The display process
# gives such a file to this handler.
if [[ -n ${1:-} && -f /mnt/apps/$1.open && -x /mnt/open_again.sh ]]; then
    export CRANOS_OPEN_HANDLER=/mnt/open_again.sh CRANOS_OPEN_APP=/mnt/apps/$1.sh
fi
session=(/usr/bin/bash /mnt/session.sh "/mnt/apps/$1.sh")
if [[ ${CRANOS_SNAPSHOT_PREPARE:-0} == 1 && -x /mnt/cranos_snap_wait ]]; then
    session=(/mnt/cranos_snap_wait -- "${session[@]}")
fi
wrap_live_snap=()
if [[ ${CRANOS_LIVE_SNAP:-0} == 1 && ${CRANOS_SNAPSHOT_PREPARE:-0} != 1 && -x /mnt/cranos_snap_wait ]]; then
    wrap_live_snap=(/mnt/cranos_snap_wait --live-session --)
fi
if [[ ${CRANOS_VENUS:-0} == 1 && ${CRANOS_WAYLAND:-0} == 1 && -c /dev/dri/card0 ]]; then
    owner=/mnt/venus-output
    if [[ -x /venus-output ]]; then owner=/venus-output; fi
    if [[ -x $owner && ! -e /mnt/apps/$1.x11 ]]; then
        exec "${wrap_live_snap[@]}" setpriv --reuid=1000 --regid=1000 --clear-groups "$owner" "${session[@]}" 197<>/dev/dri/card0
    fi
fi
exec "${wrap_live_snap[@]}" setpriv --reuid=1000 --regid=1000 --clear-groups "${session[@]}"
