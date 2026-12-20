#!/bin/bash
# Disposable in-CranOS Arch Linux Official & AUR container packager.
# Reads /host/esp/CRANINST.JSN, downloads/builds the requested package in an
# isolated scratch root, packages <image>.img (standalone or shared with Chrome
# + KeePassXC Native Messaging) into /host/cranos/, and writes /host/esp/CRANINST.OK.
set -euo pipefail

JOB_FILE="${CRANOS_INSTALL_JOB:-${CRANOS_OPEN_FILE:-/host/esp/CRANINST.JSN}}"
OUT_DIR="${CRANOS_IMAGES_OUT:-/host/cranos}"
DONE_FILE="${CRANOS_INSTALL_DONE:-$OUT_DIR/CRANINST.OK}"
LOG_FILE="/tmp/cranos-pkgbuilder.log"
JOB_ID=0

write_receipt() {
    local ok="$1" pkg="$2" img="${3:-}" prog="${4:-}" label="${5:-}" err="${6:-}"
    mkdir -p "${DONE_FILE%/*}"
    python3 - "$DONE_FILE" "$ok" "$pkg" "$img" "$prog" "$label" "$err" "$JOB_ID" <<'PY'
import json, sys
dst, ok, pkg, img, prog, label, err, job_id = sys.argv[1:9]
doc = {"ok": ok == "1", "package": pkg, "job_id": int(job_id)}
if ok == "1":
    doc.update({"image": img, "program": prog, "label": label})
else:
    doc["error"] = err or "package install failed"
with open(dst, "w", encoding="utf-8") as f:
    json.dump(doc, f)
PY
}

if [[ ! -f $JOB_FILE ]]; then
    echo "pkgbuilder: missing job file $JOB_FILE" >&2
    exit 2
fi

readarray -t JOB < <(python3 - "$JOB_FILE" <<'PY'
import json, sys
j = json.load(open(sys.argv[1], encoding="utf-8"))
print(j.get("package", ""))
print(j.get("source", "official"))
print("1" if j.get("share_with_chrome") else "0")
print("1" if j.get("web", True) else "0")
print("1" if j.get("gpu", True) else "0")
print("1" if j.get("audio", True) else "0")
print(int(j.get("job_id", 0)))
PY
)

PKG="${JOB[0]:-}"
SOURCE="${JOB[1]:-official}"
SHARE_CHROME="${JOB[2]:-0}"
USE_WEB="${JOB[3]:-1}"
USE_GPU="${JOB[4]:-1}"
USE_AUDIO="${JOB[5]:-1}"
JOB_ID="${JOB[6]:-0}"

if [[ ! $PKG =~ ^[a-z0-9][a-z0-9@._+-]{0,63}$ ]]; then
    write_receipt 0 "${PKG:-unknown}" "" "" "" "invalid package name"
    exit 1
fi

echo "==> CranOS Arch/AUR Installer: $PKG ($SOURCE, share_chrome=$SHARE_CHROME)"
exec > >(tee -a "$LOG_FILE") 2>&1

trap 'rc=$?; if [[ $rc != 0 ]]; then write_receipt 0 "$PKG" "" "" "" "build exited with status $rc (see pkgbuilder log)"; fi' EXIT

if [[ $SOURCE == aur ]]; then
    mkdir -p /tmp/aur-build
    cd /tmp/aur-build
    curl -fsSL "https://aur.archlinux.org/cgit/aur.git/snapshot/${PKG}.tar.gz" -o "${PKG}.tar.gz"
    tar -xzf "${PKG}.tar.gz"
    cd "$PKG"
    makepkg -si --noconfirm --needed
else
    pacman -Sy --noconfirm --needed "$PKG"
fi

SAFE_ID="${PKG//[^a-zA-Z0-9_-]/_}"
IMG_NAME="pkg_${SAFE_ID}"
KREL="$(uname -r)"
STAGE_OUT="$(mktemp -d /tmp/cranos-pkg-out.XXXXXX)"
rmdir "$STAGE_OUT"

ARGS=(
    --out "$STAGE_OUT"
    --image "$IMG_NAME"
    --pkg "$PKG"
)
if [[ $USE_WEB == 1 ]]; then ARGS+=(--web "$KREL"); fi
if [[ $USE_GPU == 1 && -d /mnt/venus ]]; then ARGS+=(--venus /mnt/venus); fi
if [[ $USE_AUDIO == 1 ]]; then ARGS+=(--audio "$KREL"); fi
ARGS+=(--vfs-ro "$KREL")

if [[ $SHARE_CHROME == 1 ]]; then
    IMG_NAME="shared_chrome_${SAFE_ID}"
    ARGS=(
        --out "$STAGE_OUT"
        --image "$IMG_NAME"
        --pkg google-chrome
        --pkg "$PKG"
        --member "chrome=/opt/google/chrome/chrome --user-data-dir=/tmp/home/profile --no-first-run --no-default-browser-check --ozone-platform=wayland --window-position=0,0 --window-size=1280,720 --use-gl=angle --use-angle=vulkan --ignore-gpu-blocklist --enable-gpu-rasterization --enable-zero-copy --double-buffer-compositing"
        --member "${SAFE_ID}:x11=/usr/bin/${PKG}"
        --label "Chrome + ${PKG}"
    )
    if [[ $USE_WEB == 1 ]]; then ARGS+=(--web "$KREL"); fi
    if [[ $USE_GPU == 1 && -d /mnt/venus ]]; then ARGS+=(--venus /mnt/venus); fi
    if [[ $USE_AUDIO == 1 ]]; then ARGS+=(--audio "$KREL"); fi
    ARGS+=(--vfs-ro "$KREL")
    PROG="shared"
    LABEL="Chrome + ${PKG}"
else
    PROG="$SAFE_ID"
    LABEL="$PKG"
fi

python3 -B /mnt/arch_pkg.py "${ARGS[@]}"
mkdir -p "$OUT_DIR"
cp -f "$STAGE_OUT/${IMG_NAME}.img" "$OUT_DIR/${IMG_NAME}.img.tmp"
mv -f "$OUT_DIR/${IMG_NAME}.img.tmp" "$OUT_DIR/${IMG_NAME}.img"
rm -rf "$STAGE_OUT"
write_receipt 1 "$PKG" "$IMG_NAME" "$PROG" "$LABEL" ""
trap - EXIT
echo "==> Installed $IMG_NAME ($PROG) cleanly."
