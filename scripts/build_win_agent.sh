#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT="${1:-${ROOT}/build/cranos-win-agent.exe}"
mkdir -p "$(dirname "${OUT}")"

TARGET="x86_64-pc-windows-gnu"
MANIFEST="${ROOT}/tools/cranos-win-agent/Cargo.toml"

if ! command -v x86_64-w64-mingw32-gcc >/dev/null 2>&1; then
    echo "error: x86_64-w64-mingw32-gcc not found (install mingw-w64)" >&2
    exit 1
fi

echo "==> Building cranos-win-agent.exe (${TARGET}, release)..."
# The linker writes no time into the file, so the same source gives the same file.
RUSTFLAGS="-C link-arg=-Wl,--no-insert-timestamp" \
CARGO_TARGET_X86_64_PC_WINDOWS_GNU_LINKER=x86_64-w64-mingw32-gcc \
    cargo "+${CRANOS_BUILD_TOOLCHAIN:-nightly}" build --locked --release --target "${TARGET}" --manifest-path "${MANIFEST}"

BIN="${ROOT}/tools/cranos-win-agent/target/${TARGET}/release/cranos-win-agent.exe"
# An unchanged file keeps its time, so the kernel is not built again.
cmp -s "${BIN}" "${OUT}" || cp "${BIN}" "${OUT}"
ls -lh "${OUT}"
shasum -a 256 "${OUT}" 2>/dev/null || sha256sum "${OUT}"
