#!/usr/bin/env bash
# Offline A/B Slot B rebuild contract for CranOS (run inside the disposable builder
# Linux micro-VM or any air-gapped build host with cached crates and optional Mesa NAK).
#
# Emits:
#   <out-dir>/CRANOS_B.ELF  - built raw ELF64 cranos-kernel binary (256 KiB..=128 MiB)
#   <out-dir>/SLOTB.MET     - metadata parsed verbatim by cranos-boot/src/slot_ab.rs
#   <out-dir>/SHADERS.CRNP  - optional Turing sm_75 shader pack when --rebuild-shaders is passed
#
# Optional flags:
#   --out-dir <dir>         Output directory (default: dist/slot_b)
#   --features <list>       Cargo features for cranos-kernel (default: "")
#   --tries <n>             Trial boot budget for SLOTB.MET (default: 1, range 1..=5)
#   --from-elf <path>       Package and validate an already-built kernel ELF without compiling
#   --rebuild-shaders       Recompile Cranpose sm_75 CRNP v1 pack offline via Mesa NAK
#   --cranpose-dir <dir>    Cranpose checkout path when using --rebuild-shaders
#   --arm-url <base-url>    Upload metadata check note and invoke POST <base-url>/boot/arm_b
#                           after copying CRANOS_B.ELF to ESP (for live CranOS loopback arming)
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
OUT_DIR="$ROOT/dist/slot_b"
FEATURES=""
TRIES=1
FROM_ELF=""
REBUILD_SHADERS=0
CRANPOSE_DIR="${CRANPOSE_DIR:-$ROOT/../Cranpose}"
ARM_URL=""

while [[ $# -gt 0 ]]; do
  case "$1" in
    --out-dir) OUT_DIR="$2"; shift 2 ;;
    --features) FEATURES="$2"; shift 2 ;;
    --tries) TRIES="$2"; shift 2 ;;
    --from-elf) FROM_ELF="$2"; shift 2 ;;
    --rebuild-shaders) REBUILD_SHADERS=1; shift ;;
    --cranpose-dir) CRANPOSE_DIR="$2"; shift 2 ;;
    --arm-url) ARM_URL="${2%/}"; shift 2 ;;
    *) echo "unknown argument: $1" >&2; exit 2 ;;
  esac
done

if ! [[ "$TRIES" =~ ^[1-5]$ ]]; then
  echo "tries must be in 1..=5 (got $TRIES)" >&2
  exit 2
fi

mkdir -p "$OUT_DIR"

if [[ -n "$FROM_ELF" ]]; then
  KERNEL_ELF="$FROM_ELF"
else
  # A slot without guest tools would send its programs back to the tools of their images.
  if [[ -z "${CRANOS_GUEST_TOOLS:-}" && "$(uname -sm)" != "Linux x86_64" ]]; then
    echo "set CRANOS_GUEST_TOOLS to the archive from CI" >&2
    exit 1
  fi
  # An installed kernel without its Linux kernel would start no program and no storage service.
  if [[ "${CRANOS_GUEST_KERNEL:-}" == none ]]; then
    echo "set CRANOS_GUEST_KERNEL to the bzImage from CI" >&2
    exit 1
  fi
  CRANOS_FEATURES="$FEATURES" CARGO_NET_OFFLINE=true bash "$ROOT/scripts/build.sh"
  KERNEL_ELF="$ROOT/target/x86_64-cranos/release/cranos-kernel.elf"
fi

if [[ ! -f "$KERNEL_ELF" ]]; then
  echo "missing kernel ELF: $KERNEL_ELF" >&2
  exit 1
fi

MAGIC_HEX="$(od -An -tx1 -N4 "$KERNEL_ELF" | tr -d ' \n')"
if [[ "$MAGIC_HEX" != "7f454c46" ]]; then
  echo "expected ELF64 kernel magic 7f454c46 (got $MAGIC_HEX)" >&2
  exit 1
fi
SIZE="$(wc -c < "$KERNEL_ELF" | tr -d ' ')"
MIN_BYTES=$((256 * 1024))
MAX_BYTES=$((128 * 1024 * 1024))

if (( SIZE < MIN_BYTES || SIZE > MAX_BYTES )); then
  echo "kernel ELF size $SIZE outside slot_ab range ($MIN_BYTES..=$MAX_BYTES)" >&2
  exit 1
fi

if command -v sha256sum >/dev/null 2>&1; then
  SHA256="$(sha256sum "$KERNEL_ELF" | awk '{print $1}')"
else
  SHA256="$(shasum -a 256 "$KERNEL_ELF" | awk '{print $1}')"
fi

if ! [[ "$SHA256" =~ ^[0-9a-f]{64}$ ]]; then
  echo "unexpected sha256 output: $SHA256" >&2
  exit 1
fi

cp "$KERNEL_ELF" "$OUT_DIR/CRANOS_B.ELF"
cat > "$OUT_DIR/SLOTB.MET" <<EOF
tries=$TRIES
promoted=0
size=$SIZE
sha256=$SHA256
EOF

if [[ "$REBUILD_SHADERS" -eq 1 ]]; then
  shader_args=(--pack "$OUT_DIR/SHADERS.CRNP")
  if [[ -n "${CRANPOSE_SHADER_MANIFEST:-}" && -f "$CRANPOSE_SHADER_MANIFEST" ]]; then
    shader_args+=(--manifest "$CRANPOSE_SHADER_MANIFEST")
  fi
  cargo run --release --locked \
    --manifest-path "$ROOT/tools/cranos-shader-precompile/Cargo.toml" \
    -- "${shader_args[@]}"
fi

echo "SLOT_B_STAGED magic=$MAGIC_HEX size=$SIZE tries=$TRIES sha256=$SHA256 dir=$OUT_DIR"

if [[ -n "$ARM_URL" ]]; then
  curl -fsS -X POST "$ARM_URL/boot/arm_b?tries=$TRIES" -d '{}'
  echo
fi
