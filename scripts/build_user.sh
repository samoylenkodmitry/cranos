#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
RUSTFLAGS="-C link-arg=-T$ROOT/crates/cranos-user/app.ld -C code-model=large --cfg getrandom_backend=\"custom\"" \
    cargo +nightly build -p cranos-user --release --target "$ROOT/x86_64-cranos.json" \
    -Z json-target-spec -Z build-std=std,panic_abort -Z build-std-features=compiler-builtins-mem \
    --manifest-path "$ROOT/Cargo.toml"
mkdir -p "$ROOT/dist"
cp "$ROOT/target/x86_64-cranos/release/cranos-user" "$ROOT/dist/cranos-user.elf"
cp "$ROOT/target/x86_64-cranos/release/stalled" "$ROOT/dist/stalled.elf"
cp "$ROOT/target/x86_64-cranos/release/private" "$ROOT/dist/private.elf"
cp "$ROOT/target/x86_64-cranos/release/music" "$ROOT/dist/music.elf"
cp "$ROOT/target/x86_64-cranos/release/stream" "$ROOT/dist/stream.elf"
cp "$ROOT/target/x86_64-cranos/release/schedule" "$ROOT/dist/schedule.elf"
cp "$ROOT/target/x86_64-cranos/release/input" "$ROOT/dist/input.elf"
cp "$ROOT/target/x86_64-cranos/release/cadence" "$ROOT/dist/cadence.elf"
cp "$ROOT/target/x86_64-cranos/release/selected" "$ROOT/dist/selected.elf"
# Build hosted Ring-3 headless worker, native static linker, and Ring-3 driver probe against the dedicated hosted user target spec.
RUSTFLAGS="-C link-arg=-T$ROOT/crates/cranos-user/app.ld --cfg getrandom_backend=\"custom\"" \
    cargo +nightly build -p cranos-user --bin worker --bin driver_probe -p cranos-hosted --bin cranos_ld --release \
    --target "$ROOT/x86_64-unknown-cranos.json" \
    -Z json-target-spec -Z build-std=std,panic_abort -Z build-std-features=compiler-builtins-mem \
    --manifest-path "$ROOT/Cargo.toml"
cp "$ROOT/target/x86_64-unknown-cranos/release/worker" "$ROOT/dist/worker.elf"
cp "$ROOT/target/x86_64-unknown-cranos/release/cranos_ld" "$ROOT/dist/cranos-ld.elf"
cp "$ROOT/target/x86_64-unknown-cranos/release/driver_probe" "$ROOT/dist/driver-probe.elf"
