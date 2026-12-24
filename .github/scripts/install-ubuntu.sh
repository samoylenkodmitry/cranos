#!/usr/bin/env bash
# GitHub Ubuntu runners can pick a mirror that keeps transferring at a few KiB/s.
# Keep unrelated package feeds out of CI. Only interrupt network operations.
set -euo pipefail
mirror=/etc/apt/sources.list.d/ubuntu.sources
sources=$mirror
options=(-o Dir::Etc::sourceparts=- -o Acquire::Languages=none -y --no-install-recommends)

fetch_from_ubuntu() {
    local deadline=$1 limit=90
    shift
    if (( deadline )); then
        limit=$((deadline - SECONDS))
        # A timeout of zero would disable the limit.
        (( limit > 0 )) || return 1
    fi
    sudo timeout --kill-after=10s "${limit}s" apt-get "${options[@]}" -o "Dir::Etc::sourcelist=$sources" "$@"
}

fetch_from_mirror() {
    local deadline=$((SECONDS + 45))
    fetch_from_ubuntu "$deadline" update -qq --error-on=any || return 1
    mirror_ready=true
    fetch_from_ubuntu "$deadline" install --download-only "$@"
}

# The first mirror gets 45 s for the index and packages together.
# The fallback gets 90 s for the index and 90 s for the packages.
mirror_ready=false
if ! fetch_from_mirror "$@"; then
    echo '::warning::Ubuntu mirror failed or timed out. Retrying via the Ubuntu archive.'
    # Preserve the runner's suites, components and signing keys in a temporary source file.
    archive=$(mktemp --suffix=.sources)
    trap 'rm -f "$archive"' EXIT
    sed -E 's|^URIs:.*|URIs: https://archive.ubuntu.com/ubuntu/|' "$mirror" > "$archive"
    sources=$archive
    # Keep the mirror index in case the archive stalls during its update.
    fetch_from_ubuntu 0 update -qq --error-on=any --no-list-cleanup || {
        status=$?
        if [[ $mirror_ready != true ]]; then
            exit "$status"
        fi
        echo '::warning::Ubuntu archive update failed. Resuming downloads with the verified mirror index.'
        sources=$mirror
    }
    fetch_from_ubuntu 0 install --download-only "$@"
fi

sudo apt-get "${options[@]}" -o "Dir::Etc::sourcelist=$sources" install --no-download "$@"
