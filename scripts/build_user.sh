#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TOOLCHAIN="${CRANOS_BUILD_TOOLCHAIN:-nightly}"
# Single-threaded Ring-3 payloads stay on x86_64-unknown-cranos.json (os=zkvm) while preserving
# `-C no-redzone=yes` for the first group until preemption parity is proven with a red zone.
RUSTFLAGS="-C link-arg=-T$ROOT/crates/cranos-user/app.ld -C code-model=large -C no-redzone=yes --cfg getrandom_backend=\"custom\"" \
    cargo "+$TOOLCHAIN" build -p cranos-user \
    --bin cranos-user --bin stalled --bin private --bin music --bin stream --bin schedule --bin input --bin cadence --bin selected \
    --release --target "$ROOT/x86_64-unknown-cranos.json" \
    -Z json-target-spec -Z build-std=std,panic_abort -Z build-std-features=compiler-builtins-mem \
    --manifest-path "$ROOT/Cargo.toml"
mkdir -p "$ROOT/dist"
cp "$ROOT/target/x86_64-unknown-cranos/release/cranos-user" "$ROOT/dist/cranos-user.elf"
cp "$ROOT/target/x86_64-unknown-cranos/release/stalled" "$ROOT/dist/stalled.elf"
cp "$ROOT/target/x86_64-unknown-cranos/release/private" "$ROOT/dist/private.elf"
cp "$ROOT/target/x86_64-unknown-cranos/release/music" "$ROOT/dist/music.elf"
cp "$ROOT/target/x86_64-unknown-cranos/release/stream" "$ROOT/dist/stream.elf"
cp "$ROOT/target/x86_64-unknown-cranos/release/schedule" "$ROOT/dist/schedule.elf"
cp "$ROOT/target/x86_64-unknown-cranos/release/input" "$ROOT/dist/input.elf"
cp "$ROOT/target/x86_64-unknown-cranos/release/cadence" "$ROOT/dist/cadence.elf"
cp "$ROOT/target/x86_64-unknown-cranos/release/selected" "$ROOT/dist/selected.elf"
# The hosted tools use different RUSTFLAGS. Omit the desktop dependencies here so
# Cargo does not compile the renderer a second time for these headless binaries.
RUSTFLAGS="-C link-arg=-T$ROOT/crates/cranos-user/app.ld --cfg getrandom_backend=\"custom\"" \
    cargo "+$TOOLCHAIN" build --no-default-features \
    -p cranos-user --bin worker --bin driver_probe -p cranos-hosted --bin cranos_ld --release \
    --target "$ROOT/x86_64-unknown-cranos.json" \
    -Z json-target-spec -Z build-std=std,panic_abort -Z build-std-features=compiler-builtins-mem \
    --manifest-path "$ROOT/Cargo.toml"
cp "$ROOT/target/x86_64-unknown-cranos/release/worker" "$ROOT/dist/worker.elf"
cp "$ROOT/target/x86_64-unknown-cranos/release/cranos_ld" "$ROOT/dist/cranos-ld.elf"
cp "$ROOT/target/x86_64-unknown-cranos/release/driver_probe" "$ROOT/dist/driver-probe.elf"
