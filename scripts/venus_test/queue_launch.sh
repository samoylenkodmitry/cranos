#!/bin/bash
# Entry point for a disposable copy of the read-only Linux image.
set -euo pipefail
[[ ${CRANOS_VENUS:-0} == 1 && ${CRANOS_WAYLAND:-0} == 1 ]]
[[ -z ${CRANOS_HOME:-} && -z ${CRANOS_WEB:-} && -z ${CRANOS_VR_PORT:-} ]]
export CRANOS_TEST_DISPLAY=1
case "$1" in
    gpubusy|gpuprobe|gpuref|gpudirect)
        if [[ $1 == gpudirect ]]; then export CRANOS_WL_DIRECT=1; fi
        if [[ $1 == gpuref ]]; then export CRANOS_WL_SCALAR_READBACK=1; fi
        if [[ $1 != gpubusy ]]; then
            export CRANOS_INPUT_PROBE=520,360
        fi
        export CRANOS_BUSY=1
        # Real CranOS input must reach the compositor. KVM uses the test FIFO.
        if [[ ${CRANOS_WAYLAND_HYPERCALL:-1} == 1 ]]; then
            exec bash /mnt/queues/launch.sh chrome
        fi
        export TEST_APP=busy
        app=chrome
        ;;
    chrometest|gpuunmap|gpucancel)
        if [[ $1 == gpuunmap ]]; then
            [[ ${CRANOS_WAYLAND_HYPERCALL:-1} == 1 ]]
            /mnt/queues/observer --cancel-on-unmap
        elif [[ $1 == gpucancel ]]; then
            [[ ${CRANOS_WAYLAND_HYPERCALL:-1} == 1 && -x /mnt/venus-output ]]
            /mnt/queues/observer --cancel-on-display
        fi
        export TEST_APP=chrome CRANOS_TEST_QUEUES=1 CRANOS_WL_GPU_TIMING=1
        app=chrome
        ;;
    closechrome|closepeer)
        read -r browser peer rest < /mnt/etc/cran-group
        [[ $browser == chrome && -z $rest ]]
        case "$peer" in
            wine) export TEST_APP=shared-wine CRANOS_TEST_D3D=1 DXVK_LOG_LEVEL=info DXVK_LOG_PATH=none ;;
            calc) export TEST_APP=shared ;;
            *) exit 64 ;;
        esac
        export CLOSE_FIRST=$peer
        if [[ $1 == closechrome ]]; then export CLOSE_FIRST=chrome; fi
        app=shared
        ;;
    *) exit 64 ;;
esac
export CRANOS_WL_TIMING=/tmp/wl_timing
export CRANOS_WL_EVENTS=/tmp/wl_events CRANOS_WL_DUMP=/tmp/wl_frame.ppm
export CRANOS_WL_CLIPBOARD=/tmp/wl_clip.txt CRANOS_WL_OBSERVER=/mnt/queues/observer
"$CRANOS_WL_OBSERVER" --prepare-fifo
bash /mnt/queues/launch.sh "$app"
# session.sh can also exit on the last client. Require the observer's verdict.
test -f /tmp/observer-passed
