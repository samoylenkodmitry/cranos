#!/bin/bash
# Can the local model and the programs use the graphics card at the same time? See build_card_test.py.
#
# `share_compute` runs two kernels of the model on a queue of its own. `share_draw` draws like a window. Both run
# alone and together. At the end the model sends a broken chain. The window must go on, and a new queue must work.
#
# On a Linux with the driver, `share_test.sh --here` runs the parts that cannot disturb the computer, so all parts
# but the broken chain. Both programs must be in PATH.
if [[ ${1:-} == --here ]]; then
    set -uo pipefail
    test_name=share-test driver=nvidia
    say() { echo "$test_name: $1"; }
    say_driver() { :; }
else
    test_name=share-test
    source /mnt/test_guest.sh || exit 1
    [[ $driver != nvidia ]] || load_driver
fi

work=$(mktemp -d)
mkfifo "$work/draw" "$work/model"
exec {from_draw}<>"$work/draw" {from_model}<>"$work/model"
rm -r "$work"

# A window: frames per second (0 is without a pause), draws in a frame, work for each pixel.
start_draw() {
    share_draw $1 >&$from_draw 2>&1 &
    draw=$!
    sleep 1
    frames >/dev/null
}
end_draw() { kill $draw 2>/dev/null; wait $draw 2>/dev/null; draw=; }
# The frames since the last call.
frames() {
    local line=
    kill -USR1 $draw 2>/dev/null && read -t 4 -r line <&$from_draw && echo "${line#draw: }" || echo "NO FRAMES $line"
}

# Runs the model. `together` gets the frames of the window in this time, `model` the lines of the model.
start_model() {
    local line pid rc
    model='' together=
    share_compute $1 >&$from_model 2>&1 &
    pid=$!
    while read -t 15 -r line <&$from_model; do
        case $line in
        go) [[ -z $draw ]] || frames >/dev/null ;;
        "model: "* | "broken chain: "*)
            model+="${line#model: }"
            [[ -z $draw ]] || together=$(frames)
            wait $pid
            rc=$?
            (( rc == 0 )) || model+=" THE MODEL FAILED ($rc)"
            return $rc ;;
        *) model+="$line, " ;;
        esac
        # A failed program leaves its last line in the pipe.
        kill -0 $pid 2>/dev/null || break
    done
    kill -9 $pid 2>/dev/null
    wait $pid 2>/dev/null
    model+=" THE MODEL ENDS TOO EARLY"
    return 1
}

pair() {
    local alone rc=0
    start_draw "$2"
    sleep 1
    alone=$(frames)
    start_model "$3" || rc=$?
    end_draw
    say "$1, $3: model $model. Window $together. Window alone $alone"
    [[ $rc -eq 0 && $model != *EARLY* && $together$alone != *"NO FRAMES"* ]] || failed+=" [$1, $3]"
}

draw='' failed=
# CranOS shows this much of its memory to the card.
window=$(grep -o 'cranos.window=[0-9]*' /proc/cmdline | cut -d= -f2)
say "driver $driver. Window of CranOS: ${window:-0} MiB. Numbers: median / 99 percent / worst"
alone_rc=0
start_model "--more 1" || alone_rc=$?
say "model alone: $model"
if [[ $alone_rc -eq 0 && $model != *EARLY* ]]; then
    for load in "normal window:60 13 1" "heavy window:60 10 150" "window without a pause:0 10 100"; do
        for way in "--ahead 1" "--ahead 1 --level 2" "--ahead 16 --slice 2000" "--ahead 16 --slice 2000 --level 2"; do
            pair "${load%:*}" "${load#*:}" "$way"
        done
    done
    pair "heavy window, blocks and window memory" "60 10 150" "--more 1 --seconds 1"
    if [[ ${window:-0} != 0 ]]; then
        window_rc=0
        start_model "--window $window --seconds 1" || window_rc=$?
        say "window of CranOS, model alone: $model"
        [[ $window_rc -eq 0 && $model != *EARLY* ]] || failed+=" [the window of CranOS]"
        pair "heavy window and the window of CranOS" "60 10 150" "--window $window --seconds 1"
    fi
    if [[ ${1:-} != --here ]]; then
        say "broken chain: starts"
        start_draw "60 13 1"
        broken_rc=0
        start_model "--broken 1" || broken_rc=$?
        text="$model. Window in this time: $together."
        frames >/dev/null
        sleep 2
        after=$(frames)
        new_rc=0
        start_model "--seconds 1" || new_rc=$?
        say "$text Window after it: $after. New queue: $model. Window: $together"
        end_draw
        [[ $broken_rc -eq 0 ]] || failed+=" [broken chain]"
        [[ $after != *"NO FRAMES"* ]] || failed+=" [the window stops after a broken chain]"
        [[ $new_rc -eq 0 && $model != *EARLY* ]] || failed+=" [no new queue after a broken chain]"
        # The last step, because nobody knows what the card does after a refused write.
        if [[ ${window:-0} != 0 ]]; then
            say "write into the window of CranOS: starts"
            write_rc=0
            start_model "--write $window --seconds 1" || write_rc=$?
            say "write into the window of CranOS: $model"
            [[ $write_rc -eq 0 && $model != *EARLY* ]] || failed+=" [write into the window of CranOS]"
        fi
    fi
else
    failed=" [the model has no queue]"
fi
say_driver
say "answer: ${failed:-all parts work}"
