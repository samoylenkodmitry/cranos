#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="${ROOT}/build"
mkdir -p "${OUT_DIR}"

TARGET="x86_64-pc-windows-gnu"
MANIFEST="${ROOT}/tools/cranos-win-agent/Cargo.toml"

if ! command -v x86_64-w64-mingw32-gcc >/dev/null 2>&1; then
    echo "error: x86_64-w64-mingw32-gcc not found (install mingw-w64)" >&2
    exit 1
fi

echo "==> Building cranos-win-agent.exe (${TARGET}, release)..."
CARGO_TARGET_X86_64_PC_WINDOWS_GNU_LINKER=x86_64-w64-mingw32-gcc \
    cargo +nightly build --release --target "${TARGET}" --manifest-path "${MANIFEST}"

BIN="${ROOT}/tools/cranos-win-agent/target/${TARGET}/release/cranos-win-agent.exe"
cp "${BIN}" "${OUT_DIR}/cranos-win-agent.exe"
ls -lh "${OUT_DIR}/cranos-win-agent.exe"
shasum -a 256 "${OUT_DIR}/cranos-win-agent.exe" 2>/dev/null || sha256sum "${OUT_DIR}/cranos-win-agent.exe"
