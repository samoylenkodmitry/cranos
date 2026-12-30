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

# The kernel holds the tools that run in each Linux guest. Only Linux can compile them. Another
# machine can name an archive from CI in CRANOS_GUEST_TOOLS.
if [[ -z "${CRANOS_GUEST_TOOLS:-}" && "$(uname -sm)" == "Linux x86_64" ]]; then
    export CRANOS_GUEST_TOOLS="$ROOT/target/guest-tools.cpio.gz"
    # The common Linux starts this X server before CranOS stores it. The first build downloads its sources.
    if [[ -z "${CRANOS_X_SERVER:-}" ]]; then
        CRANOS_X_SERVER="$(python3 -B "$ROOT/scripts/x_server/build.py" --cached)" || CRANOS_X_SERVER=none
    fi
    if [[ "$CRANOS_X_SERVER" == none ]]; then
        echo "WARNING: this EFI has no X server. Each X11 program starts the one of its image and needs more time." >&2
        python3 -B "$ROOT/scripts/linux_app/guest_tools.py" "$CRANOS_GUEST_TOOLS"
    else
        python3 -B "$ROOT/scripts/linux_app/guest_tools.py" "$CRANOS_GUEST_TOOLS" --x-server "$CRANOS_X_SERVER"
    fi
elif [[ -z "${CRANOS_GUEST_TOOLS:-}" ]]; then
    echo "WARNING: this EFI has no guest tools. Linux programs run with the tools of their image." >&2
    echo "         Set CRANOS_GUEST_TOOLS to guest-tools.cpio.gz from CI before you install it." >&2
elif [[ ! -s "$CRANOS_GUEST_TOOLS" ]]; then
    echo "CRANOS_GUEST_TOOLS names no archive: $CRANOS_GUEST_TOOLS" >&2
    exit 1
else
    CRANOS_GUEST_TOOLS="$(cd "$(dirname "$CRANOS_GUEST_TOOLS")" && pwd)/$(basename "$CRANOS_GUEST_TOOLS")"
    export CRANOS_GUEST_TOOLS
fi

# CranOS starts its Linux guests with this kernel and takes none from an installed system. The first
# build takes some minutes. Only Linux can compile it.
if [[ -z "${CRANOS_GUEST_KERNEL:-}" && "$(uname -sm)" == "Linux x86_64" ]]; then
    folder="$(python3 -B "$ROOT/scripts/guest_kernel/build.py" --cached --jobs "${CARGO_BUILD_JOBS:-$(nproc)}")"
    export CRANOS_GUEST_KERNEL="$folder/bzImage"
elif [[ "${CRANOS_GUEST_KERNEL:-}" == none ]]; then
    echo "WARNING: this EFI has no Linux kernel. It starts no Linux program and no storage service." >&2
    unset CRANOS_GUEST_KERNEL
elif [[ ! -s "${CRANOS_GUEST_KERNEL:-}" ]]; then
    echo "Set CRANOS_GUEST_KERNEL to the bzImage from the artifact guest-kernel of CI." >&2
    echo "Set it to none for a test without Linux programs. Do not install such an EFI." >&2
    exit 1
else
    CRANOS_GUEST_KERNEL="$(cd "$(dirname "$CRANOS_GUEST_KERNEL")" && pwd)/$(basename "$CRANOS_GUEST_KERNEL")"
    export CRANOS_GUEST_KERNEL
fi

# The kernel holds the program that shows the windows of a Windows guest. MinGW links it.
if [[ -z "${CRANOS_WINDOWS_AGENT:-}" ]] && command -v x86_64-w64-mingw32-gcc >/dev/null 2>&1; then
    export CRANOS_WINDOWS_AGENT="$ROOT/target/cranos-win-agent.exe"
    bash "$ROOT/scripts/build_win_agent.sh" "$CRANOS_WINDOWS_AGENT"
elif [[ -z "${CRANOS_WINDOWS_AGENT:-}" ]]; then
    echo "WARNING: this EFI has no agent for Windows. No Windows container can start with it." >&2
    echo "         Install MinGW, or set CRANOS_WINDOWS_AGENT to cranos-win-agent.exe from CI." >&2
elif [[ ! -s "$CRANOS_WINDOWS_AGENT" ]]; then
    echo "CRANOS_WINDOWS_AGENT names no program: $CRANOS_WINDOWS_AGENT" >&2
    exit 1
else
    CRANOS_WINDOWS_AGENT="$(cd "$(dirname "$CRANOS_WINDOWS_AGENT")" && pwd)/$(basename "$CRANOS_WINDOWS_AGENT")"
    export CRANOS_WINDOWS_AGENT
fi

# A time server cannot set the clock to a time before this one.
if [[ -z "${CRANOS_BUILD_TIME:-}" ]]; then
    CRANOS_BUILD_TIME="$(git -C "$ROOT" log -1 --format=%ct 2>/dev/null || true)"
    export CRANOS_BUILD_TIME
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
# This input holds the loaded parts only. The symbols stay in $KERNEL_ELF.
BOOT_INPUT="$KERNEL_ELF.elf"
python3 -B "$ROOT/scripts/boot_kernel.py" "$KERNEL_ELF" "$BOOT_INPUT"
export CRANOS_KERNEL_ELF="$BOOT_INPUT"
# The firmware reads the whole EFI at each power-on, so the kernel lies in it packed.
cargo "+$TOOLCHAIN" run -q --release -p cranos-boot --example pack_kernel \
    --manifest-path "$ROOT/Cargo.toml" -- "$BOOT_INPUT" "$KERNEL_ELF.lz4"
CRANOS_KERNEL_PACKED="$KERNEL_ELF.lz4" \
    cargo "+$TOOLCHAIN" build \
    -p cranos-boot \
    $CARGO_FLAG \
    --target x86_64-unknown-uefi \
    --manifest-path "$ROOT/Cargo.toml"

mkdir -p "$ROOT/dist"
cp "$ROOT/target/x86_64-unknown-uefi/$TARGET_SUBDIR/cranos-boot.efi" "$ROOT/dist/cranos.efi"
ls -lh "$ROOT/dist/cranos.efi"
echo "==> Built $ROOT/dist/cranos.efi"
