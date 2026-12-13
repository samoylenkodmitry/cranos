#!/bin/bash
# Build on x86-64 Arch Linux with the same kernel release as the guest.
set -euo pipefail
if [[ $# -lt 2 || $# -gt 3 || -e $2 || ( $# == 3 && $3 != --check ) ]]; then
    echo "Usage: bash $0 kernel-release new-output.cpo [--check]" >&2
    exit 2
fi
src=$(cd "$(dirname "$0")" && pwd)
work=$(mktemp -d -- "$(dirname "$2")/.render.XXXXXXXX")
trap 'rm -rf -- "$work"' EXIT
tmp=$work/files
mkdir "$tmp"
cc -Os -ffreestanding -fno-stack-protector -static -nostdlib -mstackrealign \
    "$src/../cranos_builder_init.c" -o "$tmp/init"
cp "$src/render.sh" "$tmp/"
for name in virtio_mmio virtio_dma_buf virtio_gpu; do
    path=$(modinfo -k "$1" -F filename "$name")
    case "$path" in
        *.ko.zst) zstd -dq "$path" -o "$tmp/$name.ko" ;;
        *.ko) cp "$path" "$tmp/$name.ko" ;;
        *) echo "Unsupported module $path" >&2; exit 1 ;;
    esac
done
if [[ ${3:-} == --check ]]; then
    cc -O2 -Wall -Wextra -Werror $(pkg-config --cflags libdrm) "$src/rendercheck.c" -o "$tmp/rendercheck"
fi
(cd "$tmp" && printf '%s\n' * | cpio -o -H newc) > "$work/initrd"
ln -T "$work/initrd" "$2"
