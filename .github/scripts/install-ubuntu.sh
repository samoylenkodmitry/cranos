#!/usr/bin/env bash
# GitHub Ubuntu runners can pick a mirror that keeps transferring at a few KiB/s.
# Keep unrelated package feeds out of CI. Only interrupt network operations.
set -euo pipefail
sources=/etc/apt/sources.list.d/ubuntu.sources
options=(-o Dir::Etc::sourceparts=- -y --no-install-recommends)

fetch_packages() {
    local source_file=$1
    shift
    local apt=(sudo timeout --kill-after=10s 90s apt-get "${options[@]}" -o "Dir::Etc::sourcelist=$source_file")
    "${apt[@]}" update -qq --error-on=any &&
        "${apt[@]}" install --download-only "$@"
}

if ! fetch_packages "$sources" "$@"; then
    echo '::warning::Ubuntu mirror failed or timed out. Retrying via the Ubuntu archive.'
    # Preserve the runner's suites, components and signing keys in a temporary source file.
    archive=$(mktemp --suffix=.sources)
    sed -E 's|^URIs:.*|URIs: https://archive.ubuntu.com/ubuntu/|' "$sources" > "$archive"
    sources=$archive
    fetch_packages "$sources" "$@"
fi

sudo apt-get "${options[@]}" -o "Dir::Etc::sourcelist=$sources" install --no-download "$@"
