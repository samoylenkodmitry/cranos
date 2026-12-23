#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
TOOLCHAIN="${CRANOS_BUILD_TOOLCHAIN:-nightly}"
PROFILE="${CRANOS_PROFILE:-release}"
CARGO_FLAG="--release"
TARGET_SUBDIR="release"
if [[ "$PROFILE" == "dev" ]]; then
    CARGO_FLAG=""
    TARGET_SUBDIR="debug"
fi

# Bash 3.2 treats an empty array as unset under nounset.
KERNEL_ARGS=(-p cranos-kernel)
if [[ -n "${CRANOS_FEATURES:-}" ]]; then
    KERNEL_ARGS+=(--features "$CRANOS_FEATURES")
fi

echo "==> [1/2] Building cranos-kernel (x86_64-cranos.json, $PROFILE${CRANOS_FEATURES:+, features=$CRANOS_FEATURES})..."
RUSTFLAGS="-C link-arg=-T$ROOT/crates/cranos-kernel/linker.ld --cfg getrandom_backend=\"custom\"" \
    cargo "+$TOOLCHAIN" build \
    "${KERNEL_ARGS[@]}" \
    $CARGO_FLAG \
    --target "$ROOT/x86_64-cranos.json" \
    -Z json-target-spec \
    -Z build-std=std,panic_abort \
    -Z build-std-features=compiler-builtins-mem \
    --manifest-path "$ROOT/Cargo.toml"

KERNEL_ELF="$ROOT/target/x86_64-cranos/$TARGET_SUBDIR/cranos-kernel"
ls -lh "$KERNEL_ELF"

echo "==> [2/2] Building cranos-boot (x86_64-unknown-uefi, $PROFILE)..."
# Cargo can relink a cached kernel with an older timestamp when switching
# features. Give include_bytes! a fresh input whenever the payload changes.
BOOT_INPUT="$KERNEL_ELF.elf"
if ! cmp -s "$KERNEL_ELF" "$BOOT_INPUT"; then
    cp "$KERNEL_ELF" "$BOOT_INPUT"
fi
CRANOS_KERNEL_ELF="$BOOT_INPUT" \
    cargo "+$TOOLCHAIN" build \
    -p cranos-boot \
    $CARGO_FLAG \
    --target x86_64-unknown-uefi \
    --manifest-path "$ROOT/Cargo.toml"

mkdir -p "$ROOT/dist"
cp "$ROOT/target/x86_64-unknown-uefi/$TARGET_SUBDIR/cranos-boot.efi" "$ROOT/dist/cranos.efi"
ls -lh "$ROOT/dist/cranos.efi"
echo "==> Built $ROOT/dist/cranos.efi"
