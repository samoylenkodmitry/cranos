#!/bin/bash
# Disposable in-CranOS Arch Linux Official & AUR container packager.
# Reads /host/esp/CRANINST.JSN (or CRANOS_OPEN_FILE), installs the requested
# package into a writable /tmp/sysroot via pacman --root, packages <image>.img
# via arch_pkg.py --sysroot --prebuilt-dir /mnt/prebuilt into /host/cranos/,
# and writes CRANINST.OK so CranOS hot-registers the new app into LINUX.CFG.
set -euo pipefail

JOB_FILE="${CRANOS_INSTALL_JOB:-${CRANOS_OPEN_FILE:-/host/esp/CRANINST.JSN}}"
OUT_DIR="${CRANOS_IMAGES_OUT:-/host/cranos}"
DONE_FILE="${CRANOS_INSTALL_DONE:-$OUT_DIR/CRANINST.OK}"
ESP_DONE_FILE="/host/esp/CRANINST.OK"
LOG_FILE="/tmp/cranos-pkgbuilder.log"
JOB_ID=0

write_receipt() {
    local ok="$1" pkg="$2" img="${3:-}" prog="${4:-}" label="${5:-}" err="${6:-}"
    mkdir -p "${DONE_FILE%/*}" 2>/dev/null || true
    python3 - "$DONE_FILE" "$ESP_DONE_FILE" "$ok" "$pkg" "$img" "$prog" "$label" "$err" "$JOB_ID" <<'PY'
import json, os, sys
dst, esp_dst, ok, pkg, img, prog, label, err, job_id = sys.argv[1:10]
doc = {"ok": ok == "1", "package": pkg, "job_id": int(job_id)}
if ok == "1":
    doc.update({"image": img, "program": prog, "label": label})
else:
    doc["error"] = err or "package install failed"
payload = json.dumps(doc)
for path in (dst, esp_dst):
    try:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", encoding="utf-8") as f:
            f.write(payload)
    except OSError:
        pass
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
print(j.get("target_image") or "")
print("1" if j.get("web", True) else "0")
print("1" if j.get("gpu", True) else "0")
print("1" if j.get("audio", True) else "0")
print(int(j.get("job_id", 0)))
PY
)

PKG="${JOB[0]:-}"
SOURCE="${JOB[1]:-official}"
TARGET_IMAGE="${JOB[2]:-}"
USE_WEB="${JOB[3]:-1}"
USE_GPU="${JOB[4]:-1}"
USE_AUDIO="${JOB[5]:-1}"
JOB_ID="${JOB[6]:-0}"

if [[ ! $PKG =~ ^[a-z0-9][a-z0-9@._+-]{0,63}$ ]]; then
    write_receipt 0 "${PKG:-unknown}" "" "" "" "invalid package name"
    exit 1
fi

echo "==> CranOS Arch/AUR Installer: $PKG ($SOURCE, target_image=${TARGET_IMAGE:-isolated})"
exec > >(tee -a "$LOG_FILE") 2>&1

trap 'rc=$?; if [[ $rc != 0 ]]; then write_receipt 0 "$PKG" "" "" "" "build exited with status $rc (see pkgbuilder log)"; fi' EXIT

SYSROOT="/tmp/sysroot"
PKGCACHE="/tmp/pkgcache"
PACMAN_CONF="/tmp/pacman.conf"
mkdir -p "$SYSROOT/var/lib/pacman" "$SYSROOT/var/cache/pacman/pkg" "$PKGCACHE"

cat >"$PACMAN_CONF" <<'EOF'
[options]
Architecture = x86_64
SigLevel = Never
ParallelDownloads = 4
NoExtract = usr/share/man/* usr/share/doc/* usr/share/gtk-doc/* usr/share/info/* usr/include/*

[core]
Include = /mnt/etc/pacman.d/mirrorlist

[extra]
Include = /mnt/etc/pacman.d/mirrorlist
EOF

if [[ $SOURCE == aur ]]; then
    mkdir -p /tmp/aur-build
    cd /tmp/aur-build
    curl -fsSL "https://aur.archlinux.org/cgit/aur.git/snapshot/${PKG}.tar.gz" -o "${PKG}.tar.gz"
    tar -xzf "${PKG}.tar.gz"
    cd "$PKG"
    if ! command -v makepkg >/dev/null 2>&1; then
        write_receipt 0 "$PKG" "" "" "" "AUR build requires makepkg toolchain in pkgbuilder.img"
        exit 1
    fi
    makepkg -s --noconfirm --needed
    PKG_TAR="$(ls -1 *.pkg.tar.* | head -n1)"
    pacman --config "$PACMAN_CONF" --root "$SYSROOT" --dbpath "$SYSROOT/var/lib/pacman" \
        --cachedir "$PKGCACHE" -Sy --noconfirm --needed
    pacman --config "$PACMAN_CONF" --root "$SYSROOT" --dbpath "$SYSROOT/var/lib/pacman" \
        --cachedir "$PKGCACHE" -U --noconfirm "$PKG_TAR"
else
    pacman --config "$PACMAN_CONF" --root "$SYSROOT" --dbpath "$SYSROOT/var/lib/pacman" \
        --cachedir "$PKGCACHE" -Sy --noconfirm --needed "$PKG"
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
    --sysroot "$SYSROOT"
    --prebuilt-dir /mnt/prebuilt
)
if [[ $USE_WEB == 1 ]]; then ARGS+=(--web "$KREL"); fi
if [[ $USE_GPU == 1 && -d /mnt/venus ]]; then ARGS+=(--venus /mnt/venus); fi
if [[ $USE_AUDIO == 1 ]]; then ARGS+=(--audio "$KREL"); fi
ARGS+=(--vfs-ro "$KREL")

python3 -B /mnt/arch_pkg.py "${ARGS[@]}"

read -r PROG LABEL < <(python3 - "$STAGE_OUT/LINUX.CFG" "$SAFE_ID" "$PKG" <<'PY'
import sys
cfg_path, fallback_prog, fallback_label = sys.argv[1:4]
try:
    line = open(cfg_path, encoding="utf-8").readline().strip()
    parts = line.split(None, 2)
    prog = parts[1].split("+", 1)[0]
    label = parts[2]
    print(prog, label)
except Exception:
    print(fallback_prog, fallback_label)
PY
)

mkdir -p "$OUT_DIR"
cp -f "$STAGE_OUT/${IMG_NAME}.img" "$OUT_DIR/${IMG_NAME}.img.tmp"
mv -f "$STAGE_OUT/${IMG_NAME}.img.tmp" "$OUT_DIR/${IMG_NAME}.img" 2>/dev/null \
    || mv -f "$OUT_DIR/${IMG_NAME}.img.tmp" "$OUT_DIR/${IMG_NAME}.img"
sync
rm -rf "$STAGE_OUT" "$SYSROOT" "$PKGCACHE"
write_receipt 1 "$PKG" "$IMG_NAME" "$PROG" "$LABEL" ""
trap - EXIT
echo "==> Installed $IMG_NAME ($PROG / $LABEL) cleanly."
