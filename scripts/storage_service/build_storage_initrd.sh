#!/usr/bin/env bash
set -euo pipefail

# Builds a tiny static CPIO initrd containing `/init` (`storage_svc.c`) for CranOS's
# isolated single-owner multi-FS storage-service micro-VM. Arguments after the output path go to
# the compiler. test_storage_faults_boot.py uses them for its test builds.
SCRIPT_DIR="$(cd "$(dirname "$0")" && pwd)"
OUT="${1:-$SCRIPT_DIR/initrd-storage.cpio}"
if [[ $# -gt 0 ]]; then shift; fi
WORK="$(mktemp -d)"
trap 'rm -rf "$WORK"' EXIT

CC_BIN="${CC:-gcc}"
echo "==> Compiling storage_svc.c statically with $CC_BIN..."
"$CC_BIN" -O2 -static -Wall -Wextra -Werror "$@" \
    -o "$WORK/init" "$SCRIPT_DIR/storage_svc.c"
strip "$WORK/init" 2>/dev/null || true

mkdir -p "$WORK/root"/{proc,sys,dev,srv/parts}
cp "$WORK/init" "$WORK/root/init"
chmod 0755 "$WORK/root/init"

(cd "$WORK/root" && find . -print0 | cpio --null -ov --format=newc 2>/dev/null) > "$OUT"
ls -lh "$OUT"
echo "==> Built $OUT"
