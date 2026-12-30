#!/bin/bash
set -euo pipefail
test "$UID" = 1000
export XDG_DATA_DIRS="${XDG_DATA_DIRS:-/usr/share:/usr/local/share}"
cd "$HOME"
wl_pid=
xwl_pid=
server=
bridge=
client=
# Each client is the first process of its own process group. "set -m" gives it this group.
clients=()
# The display process asks this process to end the session.
export CRANOS_SESSION_PID=$$
trap 'exit 0' TERM
rm -f /tmp/cranos-programs /tmp/cranos-no-window
own_group=
read -r _ _ _ _ own_group _ 2>/dev/null </proc/$$/stat || true

# Reads the time since the start of this Linux into "uptime", in hundredths of a second as in
# /proc/<number>/stat.
read_uptime() {
    uptime=0
    if read -r uptime _ </proc/uptime; then uptime=$((10#${uptime/./})); fi
} 2>/dev/null
# launch.sh has started its services before this moment. The first program starts later.
read_uptime
session_began=$uptime
# The clock of a process has steps of 10 ms. The number of the last process tells the order in the same step.
read -r _ _ _ _ last_service </proc/loadavg || last_service=0

# What is known about a process from the message bus: the files that it writes, the end of its work, and if it can
# show a window.
bus_files=() bus_until=() bus_shows=()
# The time when the last window went away. "person_quit" is set when the person ended the programs.
window_gone=0 person_quit=

# True for the processes of any program that write into the log. A new line moves its place for all of them.
is_log() {
    [[ $1 -ef /tmp/output || $1 -ef /dev/fd/1 || $1 -ef /dev/fd/2 ]]
}

# True while the process $1 from the message bus, started at $2, holds the session. $3 is its state: D waits
# for a disk.
# - A process can copy files without a window. It ends its work when it opens no new file for writing and moves
#   in none for 10 seconds. The first look tells little, so it counts for one second,
#   or for 0.3 seconds after a Quit.
# - A program can ask the bus to start the process with its next window and end at once. Such a process is not
#   more than 10 seconds older than the end of the last window. It gets 30 seconds for its window. After 2 seconds
#   it has loaded its libraries. Without one for a display it is a service.
# - After a Quit no later window is wanted. A service without an open file does not count at all then.
bus_process_counts() {
    local fd key value one flags files= told= maps
    for fd in /proc/$1/fd/*; do
        [[ -L $fd ]] || continue
        told=1
        [[ -f $fd ]] && ! is_log "$fd" || continue
        one=$fd flags=0
        while read -r key value; do
            case $key in pos:|ino:) one+=" $value" ;; flags:) flags=$value ;; esac
        done 2>/dev/null <"/proc/$1/fdinfo/${fd##*/}"
        (( (8#$flags & 3) == 0 )) || files+="$one "
    done
    # Linux tells nothing about this process.
    [[ -n $told ]] || return 0
    if [[ -z ${bus_until[$1]:-} ]]; then
        bus_until[$1]=$uptime
        if [[ -z $person_quit ]]; then
            (( bus_until[$1] += 100 ))
        elif [[ -n $files ]]; then
            (( bus_until[$1] += 30 ))
        fi
    elif [[ ${bus_files[$1]} != "$files" || $3 == D ]]; then
        bus_until[$1]=$((uptime + 1000))
    fi
    bus_files[$1]=$files
    (( bus_until[$1] <= uptime )) || return 0
    [[ -z $person_quit ]] && (( $2 + 1000 >= window_gone && $2 + 3000 > uptime )) || return 1
    (( $2 + 200 <= uptime )) || return 0
    if [[ -z ${bus_shows[$1]:-} ]]; then
        bus_shows[$1]=1
        if { maps=$(<"/proc/$1/maps"); } 2>/dev/null; then
            [[ $maps == */libX11.so* || $maps == */libxcb.so* || $maps == */libwayland-client.so* ]] || bus_shows[$1]=0
        fi
    fi
    (( bus_shows[$1] ))
}

# True for a process that the message bus started, and for its children. The bus puts these names into their
# environment. It does not stay their parent.
started_by_bus() {
    local entry
    while IFS= read -r -d '' entry; do
        [[ $entry != DBUS_STARTER_* ]] || return 0
    done 2>/dev/null <"/proc/$1/environ"
    return 1
}

# True while a process does the work of a program. A start script can end before its program, and a
# program can leave its process group. The display processes have the group of this script. These
# processes are services, they stay after the program:
# - A service of launch.sh or of cranos_init is older than this session.
# - The message bus starts services. bus_process_counts() has the rule for them.
# - The names belong to services that a program starts itself. Nothing tells them from a program.
any_program_runs() {
    local stat line fields pid name
    for stat in /proc/[0-9]*/stat; do
        { [[ -O $stat ]] && read -r line <"$stat"; } 2>/dev/null || continue
        fields=(${line##*) })
        [[ ${fields[0]} != Z && ${fields[2]} != "$own_group" ]] || continue
        pid=${line%% *} name=${line#*(}
        (( ${fields[19]:-0} > session_began || (${fields[19]:-0} == session_began && pid > last_service) )) || continue
        case ${name%)*} in
            cranos*|dbus-*|xdg-dbus-proxy|gpg-agent|ssh-agent|pipewire*|wireplumber|pulseaudio|kioworker*|ibus-*) ;;
            *)
                started_by_bus "$pid" || return 0
                ! bus_process_counts "$pid" "${fields[19]:-0}" "${fields[0]}" || return 0
                ;;
        esac
    done
    return 1
}

# True while a program of this session runs. A zombie has ended.
programs_run() {
    local stat line fields
    for stat in /proc/[0-9]*/stat; do
        read -r line <"$stat" || continue
        fields=(${line##*) })
        [[ ${fields[0]} == Z || " ${clients[*]} " != *" ${fields[2]} "* ]] || return 0
    done 2>/dev/null
    return 1
}

# Counts the finished writes of this guest into "written". True while a write is on its way.
# files_written.h does the same for the other supervisors.
count_writes() {
    local fields writes busy=0
    written=0
    if read -r written </run/cranos-vfs-changes; then busy=$((written & 1)); fi
    while read -r -a fields; do
        # The last number has reads too, so the file of the disk is better.
        read -r _ writes <"/sys/class/block/${fields[2]}/inflight" || writes=${fields[11]}
        ((written += fields[7], busy |= writes > 0)) || true
    done </proc/diskstats
    ((busy))
} 2>/dev/null

# Ends the services of this session, as a logout does. A process belongs to it when it has the number of this
# session or the address of its bus. session_services.h tells why, and it does the same for the other supervisors.
end_services() {
    local stat line fields pid entry left=() still quiet written seen=
    local bus=DBUS_STARTER_ADDRESS=${DBUS_SESSION_BUS_ADDRESS:-none}
    for stat in /proc/[0-9]*/stat; do
        { [[ -O $stat ]] && read -r line <"$stat"; } 2>/dev/null || continue
        fields=(${line##*) }) pid=${line%% *}
        [[ ${fields[0]} != Z && ${fields[2]} != "$own_group" ]] || continue
        while IFS= read -r -d '' entry; do
            if [[ $entry == "CRANOS_SESSION_PID=$$" || $entry == "$bus" || $entry == "$bus,"* ]]; then
                kill -s TERM "$pid" && left+=("$pid")
                break
            fi
        done 2>/dev/null <"/proc/$pid/environ" || true
    done
    (( ${#left[@]} )) || return 0
    # A service that writes no file for half a second does not answer.
    for (( quiet = 0; quiet < 25; quiet++ )); do
        still=()
        for pid in "${left[@]}"; do
            { read -r line <"/proc/$pid/stat"; } 2>/dev/null || continue
            [[ ${line##*) } == Z* ]] || still+=("$pid")
        done
        (( ${#still[@]} )) || return 0
        if count_writes || [[ $written != "$seen" ]]; then quiet=0; fi
        seen=$written
        sleep .02
    done
}

# The programs end first, so they can write their files and still have their display. A program that
# writes no file for 5 seconds ends by force. The services end next, because the programs use them.
cleanup() {
    # The request to end can come during "IFS= read". Bash then runs this function without IFS, and no line
    # falls into its words.
    local IFS=$' \t\n'
    local signal client last written seen=
    trap '' TERM
    # open_again.sh starts a program for a later file and writes its group here.
    while read -r client; do
        if [[ $client =~ ^[1-9][0-9]{1,8}$ ]]; then clients+=("$client"); fi
    done 2>/dev/null </tmp/cranos-programs || true
    if (( ${#clients[@]} )); then
        for signal in TERM KILL; do
            for client in "${clients[@]}"; do
                kill -s "$signal" -- "-$client" 2>/dev/null || true
            done
            last=$SECONDS
            while (( SECONDS - last <= 5 )); do
                programs_run || break 2
                if count_writes || [[ $written != "$seen" ]]; then last=$SECONDS; fi
                seen=$written
                sleep .05
            done
        done
    fi
    end_services
    kill ${bridge:-} ${xwl_pid:-} ${server:-} ${wl_pid:-} 2>/dev/null || true
}
trap cleanup EXIT

# A live process can still be initializing. A client needs the actual socket.
wait_for_display() {
    local pid=$1 path=$2 i
    if [[ -x /mnt/cranos_snap_wait && -f /mnt/etc/cran-wait-socket-v1 ]]; then
        /mnt/cranos_snap_wait --wait-socket "$pid" "$path" 2500
        return $?
    fi
    for ((i=0;i<100;i++)); do
        kill -0 "$pid" 2>/dev/null || return 1
        [[ -S $path ]] && return 0
        if (( i < 40 )); then sleep .002; else sleep .025; fi
    done
    [[ -S $path ]] && kill -0 "$pid" 2>/dev/null
}

# The display process prepares the card while the first program starts. A start script that reads this
# answer waits for it. Any other program starts at once. `card_answer.h` holds the same rules.
card_file=
card_answer() {
    local script=$1 scripts text
    [[ -n $card_file ]] || return 0
    scripts=("$script")
    # The script of a group starts the scripts of its members.
    [[ ${script##*/} != shared.sh ]] || scripts=("${script%/*}"/*.sh)
    for script in "${scripts[@]}"; do
        text=
        IFS= read -r -d '' text <"$script" || true
        [[ $text == *CRANOS_VENUS_OPAQUE_FD* ]] || continue
        while [[ -e $card_file.later ]] && kill -0 "$wl_pid" 2>/dev/null; do
            sleep .002
        done
        [[ ! -f $card_file ]] || export CRANOS_VENUS_OPAQUE_FD=1
        return 0
    done
}

# A keep-alive session runs until a display process ends. A clean end keeps
# status 0, because a test observer ends after its last check. Name any other
# process as the last output line, so that the host log and the window hold
# the reason.
finish_display() {
    local rc=0 status
    while (( $# )); do
        if [[ -n $2 ]] && ! kill -0 "$2" 2>/dev/null; then
            status=0
            wait "$2" || status=$?
            if (( status )); then
                printf '%s ended with status %s\n' "$1" "$status"
                rc=13
            fi
        fi
        shift 2
    done
    exit "$rc"
}

# The clients whose first process still runs, with their names.
running=()
failed=
failed_status=0
shown=
# The checks in a row without a window, and those also without a program.
no_window=0
no_program=0
start_client() {
    local name=${1##*/}
    client=$!
    set +m
    clients+=("$client")
    printf '%s\n' "$client" >/tmp/cranos-app.pid
    running+=("$client ${name%.sh}")
}

# The window stays black until the display process draws a frame and creates the marker file. End the
# session if a client failed by then and no other client can still draw. After the first frame the
# session ends when two checks find no window and no program. The program can ask the message bus for the
# process with its next window and end at once. The bus needs a moment to start this process. A program
# that failed can leave processes that never end, so this session ends after one second without a window.
# The status is the one of the last client.
check_clients() {
    local entry status left=()
    if [[ -z $shown && -e /tmp/cranos-first-present ]]; then
        shown=1 failed= failed_status=0
    fi
    for entry in ${running[@]+"${running[@]}"}; do
        if kill -0 "${entry%% *}" 2>/dev/null; then
            left+=("$entry")
            continue
        fi
        status=0
        wait "${entry%% *}" || status=$?
        if (( status )); then
            failed="${entry#* } ended with status $status" failed_status=$status
        elif [[ -n $shown ]]; then
            failed= failed_status=0
        fi
    done
    running=(${left[@]+"${left[@]}"})
    if [[ -z $shown ]]; then
        if [[ -n $failed && ${#running[@]} == 0 ]]; then
            tail -n 32 /tmp/output
            printf '%s before a frame\n' "$failed"
            exit 14
        fi
    elif (( ${#running[@]} )) || [[ ! -e /tmp/cranos-no-window ]]; then
        no_window=0 no_program=0
    else
        read_uptime
        (( ++no_window > 1 )) || window_gone=$uptime
        (( ++no_program ))
        # The display process writes this word into its file.
        person_quit=
        { read -r person_quit </tmp/cranos-no-window; } 2>/dev/null || true
        if any_program_runs; then no_program=0; fi
        if (( no_program > 1 || (failed_status && no_window > 4) )); then
            tail -n 32 /tmp/output
            [[ -z $failed ]] || printf '%s\n' "$failed"
            exit "$failed_status"
        fi
    fi
}

if [[ -n ${WINEPREFIX:-} && -f /mnt/etc/cran-wine-patches ]]; then
    _cran_patches=$(< /mnt/etc/cran-wine-patches)
    if [[ -n $_cran_patches ]]; then
        export WINEDLLOVERRIDES="${WINEDLLOVERRIDES:-mscoree,mshtml=};${_cran_patches}=n,b"
    fi
elif [[ -n ${WINEPREFIX:-} && -f /mnt/etc/cran-wts-override ]]; then
    export WINEDLLOVERRIDES="${WINEDLLOVERRIDES:-mscoree,mshtml=};wtsapi32=n,b"
fi

has_x11_randr() {
    [[ -f /mnt/etc/cran-x11-randr-v1 && ( -e /usr/lib/libXrandr.so.2 || -e /usr/lib64/libXrandr.so.2 || -e /usr/lib/x86_64-linux-gnu/libXrandr.so.2 ) ]]
}

wait_for_x11_ready() {
    local pid=$1 path=$2 i st
    for ((i=0;i<250;i++)); do
        [[ -e $path ]] && return 0
        kill -0 "$pid" 2>/dev/null || return 0
        if read -r st 2>/dev/null <"/proc/$pid/stat" && [[ ${st##*) } == Z* ]]; then
            return 0
        fi
        sleep .002
    done
}

x11_randr=0
if [[ ( ${CRANOS_VENUS:-0} == 1 || ${CRANOS_DIRECT_GPU:-0} == 1 ) && -c /dev/dri/renderD128 ]]; then
    if [[ ${CRANOS_VENUS:-0} == 1 ]]; then
        export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/virtio_icd.json
        export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/virtio_icd.json
        export MESA_LOADER_DRIVER_OVERRIDE=zink
        export GALLIUM_DRIVER=zink
        export LIBGL_ALWAYS_SOFTWARE=0
        gbm_backend=venus
    else
        export VK_ICD_FILENAMES=/usr/share/vulkan/icd.d/nvidia_icd.json
        export VK_DRIVER_FILES=/usr/share/vulkan/icd.d/nvidia_icd.json
        export LIBGL_ALWAYS_SOFTWARE=0
        export __GLX_VENDOR_LIBRARY_NAME=nvidia
        export __EGL_VENDOR_LIBRARY_FILENAMES=/usr/share/glvnd/egl_vendor.d/10_nvidia.json
        gbm_backend=nvidia-drm
    fi
    if [[ -n ${WINEPREFIX:-} && -f /mnt/etc/cran-dxvk ]]; then
        export WINEDLLOVERRIDES="${WINEDLLOVERRIDES:-mscoree,mshtml=};d3d11,dxgi,d3d10core,d3d9=n,b"
    fi
    app_name=${1##*/}
    use_wayland=0
    if [[ ${CRANOS_WAYLAND:-0} == 1 && -x /mnt/wl_headless ]]; then
        if [[ ! -e /mnt/apps/${app_name%.sh}.x11 ]]; then
            use_wayland=1
        elif [[ -n ${CRANVR_LAUNCH_APPID:-} || ( -n ${CRANOS_OPEN_FILE:-} && ${CRANOS_OPEN_FILE##*/} == cranvr_launch.env ) ]]; then
            # A direct start of a VR game has no window of the program itself. The mirror window of
            # the game uses Wayland and the graphics card.
            use_wayland=1
        fi
    fi
    if (( use_wayland )); then
        wl_socket=wayland-0
        if [[ $app_name == shared.sh ]]; then
            wl_socket=cranos-group-0
        fi
        export WAYLAND_DISPLAY=$wl_socket
        export MOZ_ENABLE_WAYLAND=1
        export GDK_BACKEND=wayland
        export GBM_BACKEND=$gbm_backend
        export GBM_BACKENDS_PATH=/usr/lib/gbm
        unset DISPLAY
        wl_args=(--width 1280 --height 720 --drm /dev/dri/renderD128 --socket "$wl_socket")
        if [[ $app_name == shared.sh || ${CRANOS_KEEP_ALIVE:-0} == 1 ]]; then
            wl_args+=(--switch-windows)
        fi
        if [[ ${CRANOS_WAYLAND_HYPERCALL:-1} == 1 ]]; then
            wl_args+=(--hypercall)
        fi
        if [[ -n ${CRANOS_WL_DUMP:-} ]]; then
            wl_args+=(--dump "$CRANOS_WL_DUMP")
        fi
        if [[ -n ${CRANOS_WL_EVENTS:-} ]]; then
            wl_args+=(--event-fifo "$CRANOS_WL_EVENTS")
        fi
        if [[ -n ${CRANOS_WL_CLIPBOARD:-} ]]; then
            wl_args+=(--clipboard-out "$CRANOS_WL_CLIPBOARD")
        fi
        unset CRANOS_WL_OPAQUE_FD_FILE
        if [[ ${CRANOS_VENUS:-0} == 1 && -f /mnt/etc/cran-venus-core ]]; then
            card_file=$XDG_RUNTIME_DIR/venus-opaque-fd
            export CRANOS_WL_OPAQUE_FD_FILE=$card_file
            rm -f "$card_file" "$card_file.later"
        fi
        /mnt/wl_headless "${wl_args[@]}" &
        wl_pid=$!
        printf '%s\n' "$wl_pid" >/tmp/cranos-wl.pid
        if [[ -n ${CRANOS_WL_OUTPUT:-} ]]; then
            exec 198>&-
            unset CRANOS_WL_OUTPUT
        fi
        wait_for_display "$wl_pid" "$XDG_RUNTIME_DIR/$wl_socket" || exit 12
        export CRANOS_VENUS_OPAQUE_FD=0
        unset CRANOS_WL_OPAQUE_FD_FILE
        if [[ -x ${CRANOS_WL_OBSERVER:-} ]]; then
            "$CRANOS_WL_OBSERVER" &
            bridge=$!
        fi
        card_answer "$1"
        set -m
        /usr/bin/bash "$1" > /tmp/output 2>&1 </dev/null &
        start_client "$1"
        rc=0
        if [[ ${CRANOS_KEEP_ALIVE:-0} == 1 ]]; then
            # In-container keep-alive loop (#14): when an app exits, keep wl_headless alive
            # so the host container bar can relaunch or switch apps with one click.
            ctl=/tmp/cranos-ctl.fifo
            for ((i=0;i<50;i++)); do
                [[ -p $ctl ]] && break
                sleep .01
            done
            if [[ ! -p $ctl ]] && command -v mkfifo >/dev/null 2>&1; then
                mkfifo -m 600 "$ctl"
            fi
        fi
        if [[ ${CRANOS_KEEP_ALIVE:-0} == 1 && -p ${ctl:-} ]]; then
            exec 3<>"$ctl"
            ctl_apps=()
            if [[ -n ${CRANOS_CTL_APPS:-} ]]; then
                IFS=',' read -r -a ctl_apps <<< "$CRANOS_CTL_APPS"
            else
                for f in /mnt/apps/*.sh; do
                    [[ -f $f ]] || continue
                    base=${f##*/}
                    prog=${base%.sh}
                    if [[ $prog == shared || $prog == venuscheck || $prog == nvencprobe || $prog == pkgbuilder ]]; then
                        continue
                    fi
                    ctl_apps+=("$prog")
                done
            fi
            while kill -0 "$wl_pid" 2>/dev/null; do
                if [[ -n ${bridge:-} ]] && ! kill -0 "$bridge" 2>/dev/null; then
                    break
                fi
                check_clients
                if IFS= read -r -t 0.25 idx <&3; then
                    target=""
                    if [[ $idx == 0 ]]; then
                        target="$1"
                    elif [[ $idx =~ ^[0-9]+$ ]] && (( idx >= 1 && idx <= ${#ctl_apps[@]} )); then
                        target="/mnt/apps/${ctl_apps[$((idx - 1))]}.sh"
                    fi
                    if [[ -n $target && -f $target ]]; then
                        card_answer "$target"
                        if [[ -e ${target%.sh}.x11 && -x /usr/bin/Xwayland ]]; then
                            if [[ -z ${xwl_pid:-} ]] || ! kill -0 "$xwl_pid" 2>/dev/null; then
                                __EGL_VENDOR_LIBRARY_FILENAMES=/dev/null Xwayland :0 -shm -geometry 1280x720 -nolisten tcp -noreset >/tmp/xwayland.log 2>&1 &
                                xwl_pid=$!
                                wait_for_display "$xwl_pid" /tmp/.X11-unix/X0 || true
                            fi
                            set -m
                            ( unset WAYLAND_DISPLAY CRANOS_WAYLAND; CRANOS_X11_GEOMETRY=1280x720 DISPLAY=:0 GDK_BACKEND=x11 MESA_VK_WSI_DEBUG=${MESA_VK_WSI_DEBUG:-sw} LIBGL_KOPPER_DRI2=${LIBGL_KOPPER_DRI2:-1} exec /usr/bin/bash "$target" ) >> /tmp/output 2>&1 </dev/null &
                        else
                            set -m
                            /usr/bin/bash "$target" >> /tmp/output 2>&1 </dev/null &
                        fi
                        start_client "$target"
                    fi
                fi
            done
            exec 3>&- || true
            tail -n 32 /tmp/output
            finish_display wl_headless "$wl_pid" observer "$bridge"
        else
            if [[ -n $bridge ]]; then
                wait -n "$wl_pid" "$bridge" "$client" || rc=$?
            else
                wait -n "$wl_pid" "$client" || rc=$?
            fi
        fi
        tail -n 32 /tmp/output
        exit "$rc"
    fi
    # The fallback X server owns the display for all its clients.
    unset CRANOS_WAYLAND WAYLAND_DISPLAY
    # It has no DRI3, so it cannot take a picture from the graphics card. Mesa then copies each picture into
    # shared memory. Without this a 3D program ends at its first picture. The GLX library of Mesa refuses the card on a
    # server without DRI3. LIBGL_KOPPER_DRI2 lets it draw with the card there too.
    export MESA_VK_WSI_DEBUG=${MESA_VK_WSI_DEBUG:-sw} LIBGL_KOPPER_DRI2=${LIBGL_KOPPER_DRI2:-1}
    if [[ -x /mnt/wl_headless && -x /usr/bin/Xwayland ]]; then
        CRANOS_WL_KEYBOARD=0 /mnt/wl_headless --no-vulkan --width 1120 --height 700 --drm /dev/dri/renderD128 --socket xwayland-0 &
        wl_pid=$!
        wait_for_display "$wl_pid" "$XDG_RUNTIME_DIR/xwayland-0" || exit 12
        __EGL_VENDOR_LIBRARY_FILENAMES=/dev/null WAYLAND_DISPLAY=xwayland-0 Xwayland :0 -shm -geometry 1120x700 -nolisten tcp -noreset &
        server=$!
    elif has_x11_randr; then
        x11_randr=1
        __EGL_VENDOR_LIBRARY_FILENAMES=/dev/null LD_PRELOAD=/mnt/cranos/fresh_screen.so Xvfb :0 -screen 0 3840x2160x24 -nolisten tcp -noreset +extension GLX &
        server=$!
    else
        __EGL_VENDOR_LIBRARY_FILENAMES=/dev/null LD_PRELOAD=/mnt/cranos/fresh_screen.so Xvfb :0 -screen 0 1120x700x24 -nolisten tcp -noreset +extension GLX &
        server=$!
    fi
else
    # GTK 4 draws with its own renderer for the processor (gtk_renderer.h).
    export GSK_RENDERER=${GSK_RENDERER:-cairo}
    options=(-extension GLX)
    if [[ -n ${WINEPREFIX:-} ]]; then
        options=(+extension GLX)
        export LIBGL_ALWAYS_SOFTWARE=1 GALLIUM_DRIVER=llvmpipe LP_NUM_THREADS=1
    fi
    if has_x11_randr; then
        x11_randr=1
        __EGL_VENDOR_LIBRARY_FILENAMES=/dev/null LD_PRELOAD=/mnt/cranos/fresh_screen.so Xvfb :0 -screen 0 3840x2160x24 -nolisten tcp -noreset "${options[@]}" &
    else
        __EGL_VENDOR_LIBRARY_FILENAMES=/dev/null LD_PRELOAD=/mnt/cranos/fresh_screen.so Xvfb :0 -screen 0 1120x700x24 -nolisten tcp -noreset "${options[@]}" &
    fi
    server=$!
fi

wait_for_display "$server" /tmp/.X11-unix/X0 || exit 10
if (( x11_randr )); then
    rm -f /tmp/cranos-x11-ready
    CRANOS_X11_INIT_MODE="${CRANOS_X11_GEOMETRY:-1120x700}" CRANOS_X11_READY=/tmp/cranos-x11-ready /mnt/x11 &
    bridge=$!
    printf '%s\n' "$bridge" >/tmp/cranos-x11.pid
    wait_for_x11_ready "$bridge" /tmp/cranos-x11-ready
else
    /mnt/x11 &
    bridge=$!
    printf '%s\n' "$bridge" >/tmp/cranos-x11.pid
fi
if [[ -n ${WINEPREFIX:-} && -x /mnt/cranos_look ]]; then
    /mnt/cranos_look --sync-wine || true
fi
set -m
/usr/bin/bash "$1" > /tmp/output 2>&1 </dev/null &
start_client "$1"
rc=0
if [[ ${CRANOS_KEEP_ALIVE:-0} == 1 ]]; then
    ctl=/tmp/cranos-ctl.fifo
    for ((i=0;i<50;i++)); do
        [[ -p $ctl ]] && break
        sleep .01
    done
    if [[ ! -p $ctl ]] && command -v mkfifo >/dev/null 2>&1; then
        mkfifo -m 600 "$ctl"
    fi
fi
if [[ ${CRANOS_KEEP_ALIVE:-0} == 1 && -p ${ctl:-} ]]; then
    exec 3<>"$ctl"
    ctl_apps=()
    if [[ -n ${CRANOS_CTL_APPS:-} ]]; then
        IFS=',' read -r -a ctl_apps <<< "$CRANOS_CTL_APPS"
    else
        for f in /mnt/apps/*.sh; do
            [[ -f $f ]] || continue
            base=${f##*/}
            prog=${base%.sh}
            if [[ $prog == shared || $prog == venuscheck || $prog == nvencprobe || $prog == pkgbuilder ]]; then
                continue
            fi
            ctl_apps+=("$prog")
        done
    fi
    while kill -0 "$server" 2>/dev/null && kill -0 "$bridge" 2>/dev/null; do
        if [[ -n ${wl_pid:-} ]] && ! kill -0 "$wl_pid" 2>/dev/null; then
            break
        fi
        check_clients
        if IFS= read -r -t 0.25 idx <&3; then
            target=""
            if [[ $idx == 0 ]]; then
                target="$1"
            elif [[ $idx =~ ^[0-9]+$ ]] && (( idx >= 1 && idx <= ${#ctl_apps[@]} )); then
                target="/mnt/apps/${ctl_apps[$((idx - 1))]}.sh"
            fi
            if [[ -n $target && -f $target ]]; then
                set -m
                /usr/bin/bash "$target" >> /tmp/output 2>&1 </dev/null &
                start_client "$target"
            fi
        fi
    done
    exec 3>&- || true
    tail -n 32 /tmp/output
    finish_display "X server" "$server" "X11 bridge" "$bridge" wl_headless "$wl_pid"
elif [[ -n $wl_pid ]]; then
    wait -n "$wl_pid" "$server" "$bridge" "$client" || rc=$?
else
    wait -n "$server" "$bridge" "$client" || rc=$?
fi
tail -n 32 /tmp/output
exit "$rc"
