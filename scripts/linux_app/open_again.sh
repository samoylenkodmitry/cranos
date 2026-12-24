#!/bin/bash
# Gives one more file or link to the program of this session. The display process runs this script
# when the desktop sends a file to a guest that already runs. The start script of the program gets
# the new file. The program itself decides if it opens a tab or one more window.
set -euo pipefail
[[ $# == 1 ]] || exit 64
target=$1
# A restored guest runs this script outside the session. The display process holds the variables
# of the session.
for pid_file in /tmp/cranos-wl.pid /tmp/cranos-x11.pid; do
    [[ -r $pid_file ]] || continue
    environ=/proc/$(< "$pid_file")/environ
    [[ -r $environ ]] || continue
    while IFS= read -r -d '' variable; do
        [[ $variable =~ ^[A-Za-z_][A-Za-z0-9_]*= ]] && export "${variable?}"
    done < "$environ"
    break
done
[[ -f ${CRANOS_OPEN_APP:-} ]] || exit 64
unset CRANOS_OPEN_FILE CRANOS_OPEN_URL CRANOS_OPEN_HANDLER
case $target in
    /*)
        [[ -r $target ]] || exit 2
        export CRANOS_OPEN_FILE=$target
        ;;
    http://*|https://*|mailto:*) export CRANOS_OPEN_URL=$target ;;
    *) exit 2 ;;
esac
# The display process writes this file after its own start.
if [[ -f ${CRANOS_WL_OPAQUE_FD_FILE:-} ]]; then
    export CRANOS_VENUS_OPAQUE_FD=1
fi
unset CRANOS_WL_OPAQUE_FD_FILE
export CRANOS_OPEN_AGAIN=1
# This process leads its own group. The supervisor of the session ends the groups in this list, so
# the program can write its files before the end.
printf '%s\n' "$$" >>/tmp/cranos-programs
cd "$HOME"
exec /usr/bin/bash "$CRANOS_OPEN_APP" >>/tmp/output 2>&1
