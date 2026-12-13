#!/bin/bash
# One explicitly trusted group inside a single guest. Closing this session
# ends every member. Closing one X11 program leaves its siblings running.
set -euo pipefail
[[ $UID == 1000 ]] || exit 64
if [[ -z ${DBUS_SESSION_BUS_ADDRESS:-} ]]; then
    exec dbus-run-session -- bash "$0"
fi
read -r -a members < /mnt/etc/cran-group
(( ${#members[@]} >= 2 )) || exit 64
export GDK_BACKEND=x11 NO_AT_BRIDGE=1
xfwm4 --compositor=off --sm-client-disable &
manager=$!
for ((i=0;i<150;i++)); do
    kill -0 "$manager" || exit 12
    if [[ $(xprop -root _NET_SUPPORTING_WM_CHECK) == *"window id #"* ]]; then
        break
    fi
    sleep .05
done
(( i < 150 )) || exit 12
for name in "${members[@]}"; do
    [[ $name =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]{0,47}$ && $name != shared && -f /mnt/apps/$name.sh ]] || exit 64
    bash "/mnt/apps/$name.sh" &
done
rc=0
for name in "${members[@]}"; do
    wait -n -p done_pid || rc=$?
    [[ ${done_pid:-} != "$manager" ]] || exit 12
done
exit "$rc"
