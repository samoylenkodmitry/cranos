#!/bin/bash
# Shared CranOS Wine executable + arguments launcher (Wayland & X11).
set -euo pipefail

if [[ ${CRANOS_TEST_D3D:-0} == 1 ]]; then
    wine cmd.exe /c ver
    wine 'C:\windows\syswow64\cmd.exe' /c ver
    exec wine /d3dcheck.exe
fi

# When running under Wayland without X11 fallback requested, prefer Wine's
# native Wayland driver if present so windows map directly on WAYLAND_DISPLAY.
if [[ -n ${WAYLAND_DISPLAY:-} && ${CRANOS_WINE_X11:-0} != 1 ]]; then
    if [[ -f /usr/lib/wine/x86_64-unix/winewayland.so || -f /mnt/usr/lib/wine/x86_64-unix/winewayland.so ]]; then
        unset DISPLAY
    fi
fi

if [[ -n ${CRANOS_WINE_WORKDIR:-} && -d ${CRANOS_WINE_WORKDIR:-} ]]; then
    cd "$CRANOS_WINE_WORKDIR"
fi

target_argv=()
if [[ -n ${CRANOS_WINE_EXE:-} ]]; then
    target_argv=("$CRANOS_WINE_EXE")
    if [[ -n ${CRANOS_WINE_ARGS:-} ]]; then
        # Split whitespace-delimited arguments explicitly without glob expansion.
        set -f
        read -r -a extra_args <<< "$CRANOS_WINE_ARGS"
        set +f
        target_argv+=("${extra_args[@]}")
    fi
elif [[ $# -gt 0 && ( $# -gt 1 || "$1" != "${CRANOS_OPEN_FILE:-}" ) ]]; then
    target_argv=("$@")
elif [[ -n ${CRANOS_OPEN_FILE:-} ]]; then
    [[ -r $CRANOS_OPEN_FILE ]] || exit 2
    # Never place a document path in executable position; delegate to Wine's URL/shell opener.
    target_argv=("start" "/unix" "$CRANOS_OPEN_FILE")
    unset CRANOS_OPEN_FILE
else
    target_argv=("winecfg.exe")
fi

# Pass CRANOS_OPEN_FILE once as a Windows-normalized argument when launching an exe.
if [[ -n ${CRANOS_OPEN_FILE:-} ]]; then
    [[ -r $CRANOS_OPEN_FILE ]] || exit 2
    if command -v winepath >/dev/null 2>&1; then
        win_doc="$(winepath -w "$CRANOS_OPEN_FILE" 2>/dev/null || printf '%s' "$CRANOS_OPEN_FILE")"
    else
        win_doc="$CRANOS_OPEN_FILE"
    fi
    target_argv+=("$win_doc")
    unset CRANOS_OPEN_FILE
fi

exec wine "${target_argv[@]}"
