#!/usr/bin/bash
# Compile app.rs inside the disposable Linux builder. CI supplies a host
# sysroot and links at the same high address to catch truncated relocations.
set -eu
rustc --edition 2024 --crate-type lib --emit=obj -C panic=abort -C opt-level=2 \
    -C relocation-model=pic --sysroot "${APP_SYSROOT:-/mnt/rust}" app.rs -o app.o
ld -T "${APP_LINKER_SCRIPT:-/mnt/scripts/sandbox.ld}" -nostdlib -static -o out/app.elf app.o
