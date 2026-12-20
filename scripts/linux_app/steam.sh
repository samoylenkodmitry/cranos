#!/bin/bash
set -eu
cd "$WINEPREFIX/drive_c/Program Files (x86)/Steam"
vr_host_pid=
vr_audio_pid=
locked_vrpath_dir=
locked_vrpath_file=
unlock_vrpath() {
    local dir="$1"
    local file="$2"
    if [[ -n $dir && -d $dir ]]; then
        chmod u+rwx "$dir" 2>/dev/null || true
    fi
    if [[ -n $file && -f $file ]]; then
        chmod u+rw "$file" 2>/dev/null || true
    fi
}
cleanup() {
    if [[ -n $locked_vrpath_dir || -n $locked_vrpath_file ]]; then
        unlock_vrpath "$locked_vrpath_dir" "$locked_vrpath_file"
    fi
    if [[ -n $vr_audio_pid ]]; then
        kill "$vr_audio_pid" 2>/dev/null || true
        wait "$vr_audio_pid" 2>/dev/null || true
    fi
    if [[ -n $vr_host_pid ]]; then
        kill "$vr_host_pid" 2>/dev/null || true
        wait "$vr_host_pid" 2>/dev/null || true
    fi
    if [[ -s /tmp/home/cranvr-nvenc-host.log ]]; then
        echo "--- cranvr-nvenc-host log ---" >&2
        tail -n 30 /tmp/home/cranvr-nvenc-host.log >&2 || true
    elif [[ -s /tmp/cranvr-nvenc-host.log ]]; then
        cp -f /tmp/cranvr-nvenc-host.log /tmp/home/cranvr-nvenc-host.log 2>/dev/null || true
        echo "--- cranvr-nvenc-host log ---" >&2
        tail -n 30 /tmp/cranvr-nvenc-host.log >&2 || true
    fi
}
trap cleanup EXIT

unblock_steamvr_driver() {
    local vrsettings="$1"
    [[ -f $vrsettings ]] || return 0
    local text
    text=$(<"$vrsettings")
    [[ $text == *'"driver_cranvr"'* && $text == *'"blocked_by_safe_mode"'* ]] || return 0
    local key_re='("driver_cranvr"[[:space:]]*:[[:space:]]*)\{'
    [[ $text =~ $key_re ]] || return 0
    local match="${BASH_REMATCH[0]}"
    local prefix="${text%%"$match"*}"
    local rest="${text#*"$match"}"
    local len=${#rest}
    local i=0 depth=1 in_str=0 esc=0 ch
    while (( i < len && depth > 0 )); do
        ch="${rest:i:1}"
        if (( in_str )); then
            if (( esc )); then
                esc=0
            elif [[ $ch == '\' ]]; then
                esc=1
            elif [[ $ch == '"' ]]; then
                in_str=0
            fi
        else
            case "$ch" in
                '"') in_str=1 ;;
                '{') depth=$((depth + 1)) ;;
                '}') depth=$((depth - 1)) ;;
            esac
        fi
        i=$((i + 1))
    done
    (( depth == 0 )) || return 0
    local body="${rest:0:i}"
    local suffix="${rest:i}"
    local blocked_re='("blocked_by_safe_mode"[[:space:]]*:[[:space:]]*)true([^[:alnum:]_]|$)'
    if [[ $body =~ $blocked_re ]]; then
        local bmatch="${BASH_REMATCH[0]}"
        local brepl="${BASH_REMATCH[1]}false${BASH_REMATCH[2]}"
        local bpre="${body%%"$bmatch"*}"
        local bpost="${body#*"$bmatch"}"
        body="${bpre}${brepl}${bpost}"
        printf '%s\n' "${prefix}${match}${body}${suffix}" > "$vrsettings"
    fi
}

resolve_vr_user_dir() {
    local users_dir="$WINEPREFIX/drive_c/users"
    local user_dir=""
    local cand
    for cand in "${USER:-}" "${LOGNAME:-}" app; do
        if [[ -n $cand && -d "$users_dir/$cand" ]]; then
            user_dir="$users_dir/$cand"
            break
        fi
    done
    if [[ -z $user_dir && -d $users_dir ]]; then
        for cand in "$users_dir"/*; do
            if [[ -d $cand && ${cand##*/} != Public && ${cand##*/} != Default ]]; then
                user_dir="$cand"
                break
            fi
        done
    fi
    if [[ -z $user_dir ]]; then
        user_dir="$users_dir/${USER:-${LOGNAME:-app}}"
    fi
    printf '%s' "$user_dir"
}

write_vrpath_if_changed() {
    local expected="$1"
    local lock_ro="${2:-0}"
    local user_dir
    user_dir=$(resolve_vr_user_dir)
    if [[ -n $user_dir ]]; then
        local openvr_dir="$user_dir/AppData/Local/openvr"
        local vrpath="$openvr_dir/openvrpaths.vrpath"
        unlock_vrpath "$openvr_dir" "$vrpath"
        mkdir -p "$openvr_dir"
        if [[ ! -f $vrpath || $(<"$vrpath") != "$expected" ]]; then
            printf '%s' "$expected" > "$vrpath"
        fi
        if (( lock_ro )); then
            chmod 444 "$vrpath"
            chmod 555 "$openvr_dir"
            locked_vrpath_dir="$openvr_dir"
            locked_vrpath_file="$vrpath"
        else
            locked_vrpath_dir=
            locked_vrpath_file=
        fi
    fi
}

OPENXR_DIRECT_REG_VALUE='"ActiveRuntime"="C:\\cranvr\\basalt\\basalt_openxr.json"'

system_reg_active_runtime_is_basalt() {
    local sys_reg="$1"
    [[ -f $sys_reg ]] || return 1
    local seen_section=0
    local in_section=0
    local line
    local sec_re='^\[[Ss][Oo][Ff][Tt][Ww][Aa][Rr][Ee]\\\\[Kk][Hh][Rr][Oo][Nn][Oo][Ss]\\\\[Oo][Pp][Ee][Nn][Xx][Rr]\\\\1\]([[:space:]]|$)'
    while IFS= read -r line || [[ -n $line ]]; do
        line="${line%$'\r'}"
        if [[ $line == '#arch=win32'* ]]; then
            if (( ! seen_section )); then
                return 1
            fi
            in_section=0
            continue
        fi
        if [[ $line == '['* ]]; then
            seen_section=1
            if [[ $line =~ $sec_re ]]; then
                in_section=1
            else
                in_section=0
            fi
            continue
        fi
        if (( in_section )) && [[ $line == "$OPENXR_DIRECT_REG_VALUE" ]]; then
            return 0
        fi
    done < "$sys_reg"
    return 1
}

register_openxr_direct_runtime() {
    local expected='{"jsonid": "vrpathreg", "runtime": ["C:\\cranvr\\opencomposite"], "version": 1}'
    # Steam rewrites openvrpaths.vrpath back to SteamVR at startup when writable.
    # Lock the file and directory read-only for the OpenComposite session and unlock on exit.
    write_vrpath_if_changed "$expected" 1
    local sys_reg="$WINEPREFIX/system.reg"
    if ! system_reg_active_runtime_is_basalt "$sys_reg"; then
        wine reg add 'HKLM\SOFTWARE\Khronos\OpenXR\1' /v ActiveRuntime /t REG_SZ \
            /d 'C:\cranvr\basalt\basalt_openxr.json' /f >/dev/null
    fi
}

register_steamvr_driver() {
    local steam_dir="$WINEPREFIX/drive_c/Program Files (x86)/Steam"
    local driver_manifest="$WINEPREFIX/drive_c/cranvr/steamvr/driver.vrdrivermanifest"
    local steamvr_dir="$steam_dir/steamapps/common/SteamVR"
    if [[ -f $driver_manifest && -d $steamvr_dir ]]; then
        local expected='{"config": ["C:\\Program Files (x86)\\Steam\\config"], "external_drivers": ["C:\\cranvr\\steamvr"], "jsonid": "vrpathreg", "log": ["C:\\Program Files (x86)\\Steam\\logs"], "runtime": ["C:\\Program Files (x86)\\Steam\\steamapps\\common\\SteamVR"], "version": 1}'
        write_vrpath_if_changed "$expected" 0
        local sys_reg="$WINEPREFIX/system.reg"
        if system_reg_active_runtime_is_basalt "$sys_reg"; then
            if [[ -f "$steamvr_dir/steamxr_win64.json" ]]; then
                wine reg add 'HKLM\SOFTWARE\Khronos\OpenXR\1' /v ActiveRuntime /t REG_SZ \
                    /d 'C:\Program Files (x86)\Steam\steamapps\common\SteamVR\steamxr_win64.json' /f >/dev/null
            else
                wine reg delete 'HKLM\SOFTWARE\Khronos\OpenXR\1' /v ActiveRuntime /f >/dev/null
            fi
        fi
    fi
    unblock_steamvr_driver "$steam_dir/config/steamvr.vrsettings"
}

select_vr_runtime() {
    local requested="${CRANVR_OPENVR:-auto}"
    local steam_dir="$WINEPREFIX/drive_c/Program Files (x86)/Steam"
    local has_direct=0
    local has_steamvr=0
    if [[ -f "$WINEPREFIX/drive_c/cranvr/opencomposite/bin/vrclient_x64.dll" &&
          -f "$WINEPREFIX/drive_c/cranvr/basalt/basalt_openxr.json" &&
          -f "$WINEPREFIX/drive_c/cranvr/basalt/basalt_openxr.dll" ]]; then
        has_direct=1
    fi
    if [[ -f "$WINEPREFIX/drive_c/cranvr/steamvr/driver.vrdrivermanifest" &&
          -d "$steam_dir/steamapps/common/SteamVR" ]]; then
        has_steamvr=1
    fi
    case "$requested" in
        auto)
            if (( has_direct )); then
                printf 'opencomposite'
            elif (( has_steamvr )); then
                printf 'steamvr'
            else
                printf 'none'
            fi
            ;;
        opencomposite)
            if (( ! has_direct )); then
                echo "steam.sh: CRANVR_OPENVR=opencomposite requires C:\\cranvr\\opencomposite and C:\\cranvr\\basalt" >&2
                exit 78
            fi
            printf 'opencomposite'
            ;;
        steamvr)
            if (( ! has_steamvr )); then
                echo "steam.sh: CRANVR_OPENVR=steamvr requires SteamVR and C:\\cranvr\\steamvr" >&2
                exit 78
            fi
            printf 'steamvr'
            ;;
        *)
            echo "steam.sh: invalid CRANVR_OPENVR='$requested' (expected auto, opencomposite, or steamvr)" >&2
            exit 78
            ;;
    esac
}

vr_backend_args=()
if [[ -n ${CRANOS_NVENC_DEVICE:-} && -c ${CRANOS_NVENC_DEVICE:-} ]]; then
    vr_backend_args=(--cranos-nvenc-device "$CRANOS_NVENC_DEVICE" --drm-node /dev/dri/renderD128)
elif [[ ${CRANOS_DIRECT_GPU:-0} == 1 && -n ${CRANOS_NVENC_SOCKET:-} && -S ${CRANOS_NVENC_SOCKET:-} ]]; then
    vr_backend_args=(--nvenc-socket "$CRANOS_NVENC_SOCKET")
fi
vr_transport=()
if [[ ${CRANOS_VR_BUS:-0} == 1 || -n ${CRANOS_VR_BUS_DEVICE:-} ]]; then
    if [[ ! -c ${CRANOS_VR_BUS_DEVICE:-} || ! -c ${CRANOS_NVENC_DEVICE:-} ||
          $CRANOS_NVENC_DEVICE -ef $CRANOS_VR_BUS_DEVICE || ! -x /usr/bin/cranvr-nvenc-host ||
          -n ${CRANOS_VR_PORT:-} ]]; then
        echo "steam.sh: invalid CranOS VR bus or encoder device" >&2
        exit 78
    fi
    vr_transport=(--cranos-vr-bus "$CRANOS_VR_BUS_DEVICE")
elif [[ ${#vr_backend_args[@]} -gt 0 && -n ${CRANOS_VR_PORT:-} && -x /usr/bin/cranvr-nvenc-host ]]; then
    vr_transport=(--port "$CRANOS_VR_PORT")
fi
if [[ ${#vr_transport[@]} -eq 0 && -n ${CRANVR_OPENVR:-} ]]; then
    echo "steam.sh: CRANVR_OPENVR='${CRANVR_OPENVR}' requires a valid VR encoder, transport, and cranvr-nvenc-host" >&2
    exit 78
fi
if [[ ${#vr_transport[@]} -gt 0 ]]; then
    vr_runtime=$(select_vr_runtime)
    slot_sock="${CRANVR_SLOT_SOCKET:-/tmp/cranvr-slots.sock}"
    ctrl_file="${CRANVR_CONTROL_FILE:-/tmp/cranvr-control.txt}"
    ready_polls="${CRANVR_READY_POLLS:-50}"
    if [[ ! $ready_polls =~ ^[1-9][0-9]*$ ]]; then
        echo "steam.sh: invalid CRANVR_READY_POLLS='$ready_polls'" >&2
        exit 78
    fi
    if [[ -z ${CRANVR_SLOT_SOCKET:-} ]]; then
        rm -f "$slot_sock"
    fi
    if [[ -z ${CRANVR_CONTROL_FILE:-} ]]; then
        rm -f "$ctrl_file"
    fi
    vr_host_args=(
        "${vr_backend_args[@]}"
        --slot-socket "$slot_sock"
        --control-file "$ctrl_file"
        "${vr_transport[@]}"
        --fps "${CRANVR_FPS:-90}"
        --eye-width "${CRANVR_EYE_WIDTH:-1024}"
        --mbps "${CRANVR_MBPS:-80}"
    )
    if [[ -n ${CRANVR_EYE_HEIGHT:-} ]]; then
        vr_host_args+=(--eye-height "$CRANVR_EYE_HEIGHT")
    fi
    vr_audio_bin="${CRANVR_AUDIO_BIN:-/mnt/vr_audio}"
    vr_audio_dev="${CRANVR_AUDIO_CAPTURE_DEV:-/dev/snd/pcmC0D1c}"
    audio_sock=
    if [[ -x $vr_audio_bin && -c $vr_audio_dev ]]; then
        audio_sock="${CRANVR_AUDIO_SOCKET:-/tmp/cranvr-audio.sock}"
        if [[ -z ${CRANVR_AUDIO_SOCKET:-} ]]; then
            rm -f "$audio_sock"
        fi
        vr_host_args+=(--audio-socket "$audio_sock")
    fi
    nvenc_log=/tmp/cranvr-nvenc-host.log
    if [[ -d /tmp/home && -w /tmp/home ]]; then
        nvenc_log=/tmp/home/cranvr-nvenc-host.log
    fi
    /usr/bin/cranvr-nvenc-host "${vr_host_args[@]}" > "$nvenc_log" 2>&1 &
    vr_host_pid=$!
    vr_ready=0
    for ((i = 0; i < ready_polls; i++)); do
        if [[ -S $slot_sock && -s $ctrl_file ]] && kill -0 "$vr_host_pid" 2>/dev/null; then
            vr_ready=1
            break
        fi
        if ! kill -0 "$vr_host_pid" 2>/dev/null; then
            echo "steam.sh: cranvr-nvenc-host exited before initializing $slot_sock" >&2
            exit 78
        fi
        sleep 0.1
    done
    if [[ $vr_ready != 1 ]]; then
        echo "steam.sh: timed out waiting for cranvr-nvenc-host socket $slot_sock" >&2
        exit 78
    fi
    if [[ -n $audio_sock ]]; then
        "$vr_audio_bin" "$audio_sock" "${CRANVR_AUDIO_ALSA_DEV:-hw:Loopback,1,0}" &
        vr_audio_pid=$!
    fi
    export CRANVR_VK_LAYER=1
    export CRANVR_SLOT_SOCKET="$slot_sock"
    export BASALT_CONTROL="Z:${ctrl_file//\//\\}"
    if [[ $vr_runtime == opencomposite ]]; then
        register_openxr_direct_runtime
        export CRANVR_DXVK_SLOTS=1
        export XR_RUNTIME_JSON='C:\cranvr\basalt\basalt_openxr.json'
        # Disable Steam's D3D11 GameOverlay hook, which detours ID3D11Device during
        # OpenXR swapchain creation and crashes Unity OpenXR games under DXVK.
        export WINEDLLOVERRIDES="${WINEDLLOVERRIDES:+$WINEDLLOVERRIDES;}gameoverlayrenderer64=d;gameoverlayrenderer=d"
        # Direct OpenXR runs inside the game process itself, so DXVK must
        # forward WKPDID_D3DDebugObjectName for the game rather than vrserver.exe.
        vr_config="${DXVK_CONFIG:+$DXVK_CONFIG;}dxvk.enableDebugUtils=True"
    else
        unset CRANVR_DXVK_SLOTS XR_RUNTIME_JSON
        if [[ $vr_runtime == steamvr ]]; then
            register_steamvr_driver
        else
            unblock_steamvr_driver "$WINEPREFIX/drive_c/Program Files (x86)/Steam/config/steamvr.vrsettings"
        fi
        # The SteamVR driver names the stereo textures in vrserver. DXVK 3.2.1
        # forwards those names with Capture alone. Leave game annotations off.
        vr_config="${DXVK_CONFIG:+$DXVK_CONFIG;}[vrserver.exe];dxvk.enableDebugUtils=True"
    fi
    # Windows DXVK drops the entire variable at MAX_PATH. Preserve a long
    # caller configuration and keep the previous capture path in that case.
    if (( ${#vr_config} < 260 )); then
        export DXVK_CONFIG="$vr_config"
    else
        export DXVK_DEBUG="${DXVK_DEBUG:-markers}"
    fi
fi

register_host_steam_library_vdf() {
    local vdf="$1"
    local win_path="$2"
    mkdir -p "${vdf%/*}"
    if [[ ! -f $vdf ]]; then
        printf '"libraryfolders"\n{\n\t"0"\n\t{\n\t\t"path"\t\t"C:\\\\Program Files (x86)\\\\Steam"\n\t\t"label"\t\t""\n\t}\n\t"1"\n\t{\n\t\t"path"\t\t"%s"\n\t\t"label"\t\t"Host NTFS"\n\t}\n}\n' "$win_path" > "$vdf"
        return 0
    fi
    local content
    content=$(<"$vdf")
    local bare_drive="${win_path%%\\\\}"
    if [[ $content == *"$win_path"* || $content == *"\"${bare_drive}\""* ]]; then
        return 0
    fi
    local next_idx=1
    local re
    while true; do
        re="(^|$'\n')[[:space:]]*\"${next_idx}\"[[:space:]]*($'\n'|$)"
        [[ $content =~ $re ]] || break
        next_idx=$((next_idx + 1))
    done
    local trimmed="${content%\}*}"
    if [[ $trimmed == "$content" ]]; then
        return 0
    fi
    printf '%s\t"%d"\n\t{\n\t\t"path"\t\t"%s"\n\t\t"label"\t\t"Host NTFS"\n\t}\n}\n' \
        "$trimmed" "$next_idx" "$win_path" > "$vdf"
}

mount_host_steam_libraries() {
    local host_root="${CRANOS_HOST_MOUNTS_ROOT:-/host}"
    [[ -d $host_root ]] || return 0
    local steam_dir="$WINEPREFIX/drive_c/Program Files (x86)/Steam"
    local letters=(d e f g h i j k)
    local uppers=(D E F G H I J K)
    local li=0
    local dir
    for dir in "$host_root"/*; do
        [[ -d "$dir/steamapps" ]] || continue
        (( li < ${#letters[@]} )) || break
        local low="${letters[li]}"
        local up="${uppers[li]}"
        li=$((li + 1))
        mkdir -p "$WINEPREFIX/dosdevices"
        ln -sfn "$dir" "$WINEPREFIX/dosdevices/${low}:"
        register_host_steam_library_vdf "$steam_dir/steamapps/libraryfolders.vdf" "${up}:\\\\"
        register_host_steam_library_vdf "$steam_dir/config/libraryfolders.vdf" "${up}:\\\\"
    done
}

mount_host_steam_libraries

# Optional direct VR game launch staged by CranVR Play tab ($CRANOS_OPEN_FILE or /host/esp/CRANVR.ENV).
vr_env_src=
if [[ -z ${CRANVR_LAUNCH_APPID:-} ]]; then
    if [[ -n ${CRANOS_OPEN_FILE:-} && ${CRANOS_OPEN_FILE##*/} == cranvr_launch.env && -f $CRANOS_OPEN_FILE ]]; then
        vr_env_src="$CRANOS_OPEN_FILE"
    elif [[ -f /host/esp/CRANVR.ENV ]]; then
        vr_env_src="/host/esp/CRANVR.ENV"
    fi
fi
if [[ -n $vr_env_src ]]; then
    while IFS='=' read -r k v; do
        case "$k" in
            CRANVR_LAUNCH_APPID|CRANVR_LAUNCH_NAME|CRANVR_LAUNCH_INSTALLDIR|CRANVR_LAUNCH_EXE|CRANVR_EYE_PER_PASS)
                export "$k=$v"
                ;;
        esac
    done < "$vr_env_src"
fi

options=(-cef-disable-gpu -language english)
desktop_size=${CRANOS_X11_GEOMETRY:-1120x700}
if [[ -z ${CRANOS_X11_GEOMETRY:-} && ${CRANOS_WAYLAND:-0} == 1 ]]; then
    desktop_size=1024x640
fi
if [[ -f /mnt/steam-no-cef-sandbox ]]; then
    options+=(-no-cef-sandbox)
fi

resolve_direct_vr_exe() {
    local install_dir="$1"
    local exe_rel="$2"
    local steam_dir="$WINEPREFIX/drive_c/Program Files (x86)/Steam"
    local cand="$steam_dir/steamapps/common/$install_dir/$exe_rel"
    if [[ -f $cand ]]; then
        printf '%s' "$cand"
        return 0
    fi
    local host_root="${CRANOS_HOST_MOUNTS_ROOT:-/host}"
    local dir
    for dir in "$host_root"/*; do
        cand="$dir/steamapps/common/$install_dir/$exe_rel"
        if [[ -f $cand ]]; then
            printf '%s' "$cand"
            return 0
        fi
    done
    return 1
}

read_log_size_bytes() {
    local path="$1"
    if [[ ! -f $path ]]; then
        printf '0'
        return 0
    fi
    local LC_ALL=C
    local content=""
    IFS= read -r -d '' content < "$path" || true
    printf '%d' "${#content}"
}

read_log_tail_from() {
    local path="$1"
    local offset="$2"
    [[ -f $path ]] || return 0
    local LC_ALL=C
    local content=""
    IFS= read -r -d '' content < "$path" || true
    local len=${#content}
    if (( len < offset )); then
        offset=0
    fi
    printf '%s' "${content:offset}"
}

steam_wants_offline_mode() {
    local login_vdf="$WINEPREFIX/drive_c/Program Files (x86)/Steam/config/loginusers.vdf"
    [[ -f $login_vdf ]] || return 1
    local content=""
    IFS= read -r -d '' content < "$login_vdf" || true
    local re='"WantsOfflineMode"[[:space:]]*"1"'
    [[ $content =~ $re ]]
}

wait_for_steam_logon() {
    local steam_dir="$WINEPREFIX/drive_c/Program Files (x86)/Steam"
    local conn_log="$steam_dir/logs/connection_log.txt"
    local conn_off="$1"
    local offline=0
    if steam_wants_offline_mode; then
        offline=1
    fi
    local ok_re="RecvMsgClientLogOnResponse\(\) : \[U:1:[1-9][0-9]*\] 'OK'"
    local offline_re='CCMInterface::SetSteamID\( \[U:1:[1-9][0-9]*\]'
    local step
    for ((step = 0; step < 80; step++)); do
        if [[ -f $conn_log ]]; then
            local tail_chunk
            tail_chunk=$(read_log_tail_from "$conn_log" "$conn_off")
            if (( offline )); then
                if [[ $tail_chunk =~ $offline_re ]]; then
                    return 0
                fi
            else
                if [[ $tail_chunk =~ $ok_re ]]; then
                    return 0
                fi
            fi
        fi
        sleep 0.5
    done
    return 1
}

if [[ -n ${CRANVR_LAUNCH_APPID:-} && -n ${CRANVR_LAUNCH_INSTALLDIR:-} && -n ${CRANVR_LAUNCH_EXE:-} ]]; then
    game_unix=$(resolve_direct_vr_exe "$CRANVR_LAUNCH_INSTALLDIR" "$CRANVR_LAUNCH_EXE" || true)
    if [[ -n $game_unix ]]; then
        if [[ ${CRANVR_EYE_PER_PASS:-0} == 1 ]]; then
            export BASALT_MAX_ARRAY_SIZE=1
        fi
        game_log=/tmp/cranvr-game.log
        if [[ -d /tmp/home && -w /tmp/home ]]; then
            game_log=/tmp/home/cranvr-game.log
        fi
        printf 'steam.sh: direct VR launch appid=%s exe=%s eye_per_pass=%s wayland=%s\n' \
            "$CRANVR_LAUNCH_APPID" "$game_unix" "${CRANVR_EYE_PER_PASS:-0}" "${WAYLAND_DISPLAY:-none}" > "$game_log"
        # Remove stale crash marker and start Steam headless in background for Steamworks IPC,
        # waiting for Steam user logon (matching macOS cranvr) before starting the game.
        steam_dir="$WINEPREFIX/drive_c/Program Files (x86)/Steam"
        rm -f "$steam_dir/.crash"
        conn_off=$(read_log_size_bytes "$steam_dir/logs/connection_log.txt")
        printf 'steam.sh: starting headless Steam session (conn_off=%s)\n' "$conn_off" >> "$game_log"
        wine 'C:\Program Files (x86)\Steam\steam.exe' -silent -no-browser -nofriendsui -nobigpicture "${options[@]}" >/tmp/steam-bg.log 2>&1 &
        if wait_for_steam_logon "$conn_off"; then
            printf 'steam.sh: Steam user session ready\n' >> "$game_log"
            sleep 1
        else
            printf 'steam.sh: Steam logon wait timed out; attempting launch anyway\n' >> "$game_log"
        fi
        game_dir="${game_unix%/*}"
        game_args=()
        if [[ -d "${game_unix%.exe}_Data" ]]; then
            game_args+=(-screen-fullscreen 0 -screen-width 960 -screen-height 540)
        fi
        game_rc=0
        (
            cd "$game_dir"
            WINEDEBUG="-all" \
            CRANVR_GAME="$CRANVR_LAUNCH_EXE" \
            SteamAppId="$CRANVR_LAUNCH_APPID" \
            SteamGameId="$CRANVR_LAUNCH_APPID" \
            wine "$game_unix" "${game_args[@]}" >> "$game_log" 2>&1
        ) || game_rc=$?
        printf 'steam.sh: game exited rc=%d\n' "$game_rc" >> "$game_log"
        if (( game_rc != 0 )); then
            tail -n 25 "$game_log" >&2 || true
        fi
        wine 'C:\Program Files (x86)\Steam\steam.exe' -shutdown >/dev/null 2>&1 || true
        wineserver -w || true
        exit "$game_rc"
    fi
fi

wine explorer.exe "/desktop=Games,$desktop_size" 'C:\Program Files (x86)\Steam\steam.exe' "${options[@]}"
wineserver -w
