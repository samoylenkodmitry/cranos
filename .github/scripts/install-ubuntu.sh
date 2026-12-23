#!/usr/bin/env bash
# GitHub Ubuntu runners can pick a mirror that keeps transferring at a few KiB/s.
# Keep unrelated package feeds out of CI. Only interrupt network operations.
set -euo pipefail
sources=/etc/apt/sources.list.d/ubuntu.sources
options=(-o Dir::Etc::sourceparts=- -y --no-install-recommends)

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

fetch_packages() {
    local deadline=$1
    shift
    fetch_from_ubuntu "$deadline" update -qq --error-on=any &&
        fetch_from_ubuntu "$deadline" install --download-only "$@"
}

# QEMU jobs usually finish setup in 15 s. Share one deadline between the
# index and package downloads on the first mirror. The archive gets 90 s each.
mirror_deadline=0
if [[ " $* " == *" qemu-system-x86 "* ]]; then
    mirror_deadline=$((SECONDS + 45))
fi
if ! fetch_packages "$mirror_deadline" "$@"; then
    echo '::warning::Ubuntu mirror failed or timed out. Retrying via the Ubuntu archive.'
    # Preserve the runner's suites, components and signing keys in a temporary source file.
    archive=$(mktemp --suffix=.sources)
    sed -E 's|^URIs:.*|URIs: https://archive.ubuntu.com/ubuntu/|' "$sources" > "$archive"
    sources=$archive
    fetch_packages 0 "$@"
fi

sudo apt-get "${options[@]}" -o "Dir::Etc::sourcelist=$sources" install --no-download "$@"
