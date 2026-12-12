#!/bin/bash
set -euo pipefail
tree=$(realpath "$1")
mkdir "$tree/prefix"
bwrap --unshare-all --die-with-parent --new-session --clearenv \
    --ro-bind "$tree/usr" /usr --ro-bind "$tree/etc" /etc \
    --symlink usr/bin /bin --symlink usr/lib /lib64 --symlink usr/lib /lib \
    --dev /dev --proc /proc --tmpfs /tmp --dir /tmp/home --dir /tmp/.X11-unix \
    --bind "$tree/prefix" /tmp/home/prefix --chdir /tmp/home \
    --setenv HOME /tmp/home --setenv PATH /usr/bin:/bin --setenv LANG C.UTF-8 \
    --setenv WINEPREFIX /tmp/home/prefix --setenv WINEDEBUG fixme-all \
    --setenv WINEDLLOVERRIDES 'mscoree,mshtml=' --setenv DISPLAY :0 \
    /usr/bin/bash -euc '
        Xvfb :0 -screen 0 1120x700x24 -nolisten tcp -noreset -extension GLX &
        server=$!
        for ((i=0;i<100;i++)); do
            test -S /tmp/.X11-unix/X0 && break
            kill -0 "$server" || exit 10
            sleep .03
        done
        wine wineboot.exe -i
        wine cmd.exe /c ver
        wine "C:\windows\syswow64\cmd.exe" /c ver
        wineserver -w
    '
du -sh "$tree/prefix"
