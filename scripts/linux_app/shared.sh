#!/bin/bash
# One explicitly trusted group inside a single guest.
set -euo pipefail
[[ $UID == 1000 ]] || exit 64
if [[ -z ${DBUS_SESSION_BUS_ADDRESS:-} ]]; then
    exec dbus-run-session -- bash "$0"
fi
read -r -a members < /mnt/etc/cran-group
(( ${#members[@]} >= 2 )) || exit 64
export NO_AT_BRIDGE=1

# Wire Chrome/Chromium KeePassXC-Browser Native Messaging when present in this shared container.
if [[ -f /etc/opt/chrome/native-messaging-hosts/org.keepassxc.keepassxc_browser.json ]]; then
    for nm_dir in \
        "$HOME/profile/NativeMessagingHosts" \
        "$HOME/.config/google-chrome/NativeMessagingHosts" \
        "$HOME/.config/chromium/NativeMessagingHosts"; do
        mkdir -p "$nm_dir"
        ln -sfn /etc/opt/chrome/native-messaging-hosts/org.keepassxc.keepassxc_browser.json \
            "$nm_dir/org.keepassxc.keepassxc_browser.json"
    done
    if [[ ! -f "$HOME/.config/keepassxc/keepassxc.ini" ]]; then
        mkdir -p "$HOME/.config/keepassxc"
        printf '[Browser]\nEnabled=true\nUpdateBinaryPath=false\n' \
            > "$HOME/.config/keepassxc/keepassxc.ini"
    fi
fi

# Wayland clients use the guest compositor directly. X11-only clients
# share one X server and window manager. Older images use X11 for all.
declare -A backend=() clients=()
xcount=0
for name in "${members[@]}"; do
    [[ $name =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]{0,47}$ && $name != shared && -f /mnt/apps/$name.sh ]] || exit 64
    if [[ -n ${WAYLAND_DISPLAY:-} && ! -e /mnt/apps/$name.x11 ]]; then
        backend[$name]=wayland
    else
        backend[$name]=x11
        (( ++xcount ))
    fi
done

server=
manager=
stop_x11() {
    if [[ -n $manager ]]; then
        kill "$manager" 2>/dev/null || true
        manager=
    fi
    if [[ -n $server ]]; then
        kill "$server" 2>/dev/null || true
        server=
    fi
}
trap stop_x11 EXIT

x11_geometry=${CRANOS_X11_GEOMETRY:-1120x700}
if (( xcount )); then
    if [[ -n ${WAYLAND_DISPLAY:-} ]]; then
        # Xwayland uses a shared-memory window. The native clients keep
        # their own Vulkan surfaces and do not need X11 DRI3.
        x11_geometry=1024x640
        __EGL_VENDOR_LIBRARY_FILENAMES=/dev/null Xwayland :0 -shm -geometry "$x11_geometry" -nolisten tcp -noreset &
        server=$!
        for ((i=0;i<100;i++)); do
            test -S /tmp/.X11-unix/X0 && break
            kill -0 "$server" || exit 12
            sleep .03
        done
        (( i < 100 )) || exit 12
    fi
    DISPLAY=:0 GDK_BACKEND=x11 xfwm4 --compositor=off --sm-client-disable &
    manager=$!
    for ((i=0;i<150;i++)); do
        kill -0 "$manager" || exit 12
        if [[ $(DISPLAY=:0 xprop -root _NET_SUPPORTING_WM_CHECK) == *"window id #"* ]]; then
            break
        fi
        sleep .05
    done
    (( i < 150 )) || exit 12
fi

for name in "${members[@]}"; do
    if [[ ${backend[$name]} == x11 ]]; then
        ( unset WAYLAND_DISPLAY CRANOS_WAYLAND; CRANOS_X11_GEOMETRY=$x11_geometry DISPLAY=:0 GDK_BACKEND=x11 MESA_VK_WSI_DEBUG=${MESA_VK_WSI_DEBUG:-sw} LIBGL_KOPPER_DRI2=${LIBGL_KOPPER_DRI2:-1} exec bash "/mnt/apps/$name.sh" ) &
    else
        bash "/mnt/apps/$name.sh" &
    fi
    clients[$!]=${backend[$name]}
done

rc=0
while (( ${#clients[@]} )); do
    # Ignore a retired X server when the last X11 member closes.
    wait -n -p done_pid "${!clients[@]}" ${manager:+"$manager"} ${server:+"$server"} || rc=$?
    [[ -n ${done_pid:-} && -n ${clients[$done_pid]:-} ]] || exit 12
    if [[ ${clients[$done_pid]} == x11 ]]; then
        xcount=$((xcount - 1))
        if (( xcount == 0 )); then
            stop_x11
        fi
    fi
    unset 'clients[$done_pid]'
done
exit "$rc"
