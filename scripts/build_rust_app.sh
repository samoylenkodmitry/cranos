#!/usr/bin/bash
# Compile app.rs inside the disposable Linux builder. CI supplies a host
# sysroot and links at the same high address to catch truncated relocations.
set -eu
sysroot=${APP_SYSROOT:-/mnt/rust}
libs="$sysroot/lib/rustlib/x86_64-unknown-linux-gnu/lib"
rustc --edition 2024 --crate-type lib --emit=obj -C panic=abort -C opt-level=2 \
    -C relocation-model=pic --sysroot "$sysroot" app.rs -o app.o
# Non-inlined operations such as str::split can reference core. Keep only the
# reachable sections so a single helper does not pull in the entire library.
ld -T "${APP_LINKER_SCRIPT:-/mnt/scripts/sandbox.ld}" -nostdlib -static \
    --gc-sections --undefined=_start --strip-debug -o out/app.elf app.o \
    --start-group "$libs"/libcore-*.rlib "$libs"/libcompiler_builtins-*.rlib --end-group
