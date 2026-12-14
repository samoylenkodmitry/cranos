#!/bin/bash
# Build an isolated x86-64 guest ICD. Never install it on the build host.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
out=${1:?usage: build_venus.sh OUTPUT.so [mesa-26.3.1.tar.xz]}
[[ $(uname -sm) == "Linux x86_64" && ! -e $out ]]
work=$(mktemp -d "$(dirname "$out")/.venus.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
src=$work/mesa-26.3.1
archive=${2:-$work/mesa-26.3.1.tar.xz}
if [[ $# == 1 ]]; then
    curl -fSL --retry 2 https://archive.mesa3d.org/mesa-26.3.1.tar.xz -o "$archive"
fi
sha=4e4e438eac7b840a9383988cbb7c08dad8041da544b9319fc26d319fa7348961
[[ $(sha256sum <"$archive") == "$sha  -" ]]
tar -xJf "$archive" -C "$work"
patch -d "$src" -p1 --fuzz=0 <"$here/venus-26.3.1.patch"
protocol=$src/subprojects/venus-protocol-1.1.3
git clone --depth 1 --branch v1.1.3 https://gitlab.freedesktop.org/virgl/venus-protocol.git "$protocol"
[[ $(git -C "$protocol" rev-parse HEAD) == ca19b6358d7cc491bc3e4de76f04c6700876a8fa ]]
meson setup "$work/build" "$src" --wrap-mode=nodownload -Dbuildtype=release -Db_ndebug=true \
    -Dgallium-drivers= -Dvulkan-drivers=virtio -Dplatforms=wayland,x11 -Dglx=disabled \
    -Degl=disabled -Dgles1=disabled -Dgles2=disabled -Dopengl=false -Dllvm=disabled \
    -Dvideo-codecs= -Dvalgrind=disabled -Dlibunwind=disabled -Dbuild-tests=false
icd=src/virtio/vulkan/libvulkan_virtio.so
ninja -C "$work/build" -j "${JOBS:-8}" "$icd"
ln -T "$work/build/$icd" "$out"
sha256sum "$out"
