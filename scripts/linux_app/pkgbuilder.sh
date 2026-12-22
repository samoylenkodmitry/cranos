#!/bin/bash
# Disposable in-CranOS Arch Linux Official & AUR container packager.
# Reads /host/esp/CRANINST.JSN (or CRANOS_OPEN_FILE), installs the requested
# package into a writable /tmp/sysroot via pacman --root, packages <image>.img
# via arch_pkg.py --sysroot --prebuilt-dir /mnt/prebuilt into /host/cranos/,
# and writes CRANINST.OK so CranOS hot-registers the new app into LINUX.CFG.
set -euo pipefail

if [[ -n ${CRANOS_IMAGES_OUT:-} ]]; then
    OUT_DIR="$CRANOS_IMAGES_OUT"
elif [[ -d /host/pkgout ]]; then
    OUT_DIR="/host/pkgout"
else
    OUT_DIR="/host/cranos"
fi
if [[ -n ${CRANOS_INSTALL_JOB:-} ]]; then
    JOB_FILE="$CRANOS_INSTALL_JOB"
elif [[ -n ${CRANOS_OPEN_FILE:-} && -f ${CRANOS_OPEN_FILE:-} ]]; then
    JOB_FILE="$CRANOS_OPEN_FILE"
elif [[ -f "$OUT_DIR/CRANINST.JSN" ]]; then
    JOB_FILE="$OUT_DIR/CRANINST.JSN"
else
    JOB_FILE="/host/esp/CRANINST.JSN"
fi
DONE_FILE="${CRANOS_INSTALL_DONE:-$OUT_DIR/CRANINST.OK}"
ESP_DONE_FILE="/host/esp/CRANINST.OK"
LOG_FILE="/tmp/cranos-pkgbuilder.log"
JOB_ID=0

serial_log() {
    echo "$*" >&2
    if [[ -w /dev/ttyS0 ]]; then
        printf '[pkgbuilder] %s\n' "$*" >/dev/ttyS0 2>/dev/null || true
    fi
}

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
    serial_log "missing job file $JOB_FILE"
    write_receipt 0 "unknown" "" "" "" "missing job file $JOB_FILE"
    exit 2
fi

JOB_OUT="$(python3 - "$JOB_FILE" <<'PY'
import json, sys
j = json.load(open(sys.argv[1], encoding="utf-8"))
print(j.get("package", ""))
print(j.get("source", "official"))
print(j.get("target_image") or "")
print("1" if j.get("web", True) else "0")
print("1" if j.get("gpu", True) else "0")
print("1" if j.get("audio", True) else "0")
print(int(j.get("job_id", 0)))
print("1" if j.get("gpu_in_use") else "0")
print(j.get("image") or "")
print(j.get("program") or "")
PY
)"
readarray -t JOB <<< "$JOB_OUT"

PKG="${JOB[0]:-}"
SOURCE="${JOB[1]:-official}"
TARGET_IMAGE="${JOB[2]:-}"
USE_WEB="${JOB[3]:-1}"
USE_GPU="${JOB[4]:-1}"
USE_AUDIO="${JOB[5]:-1}"
JOB_ID="${JOB[6]:-0}"
GPU_IN_USE="${JOB[7]:-0}"
IMG_NAME="${JOB[8]:-}"
PROGRAM="${JOB[9]:-}"

if [[ ! $PKG =~ ^[a-z0-9][a-z0-9@._+-]{0,63}$ ]]; then
    write_receipt 0 "${PKG:-unknown}" "" "" "" "invalid package name"
    exit 1
fi
SAFE_ID="${PKG//[^a-zA-Z0-9_-]/_}"
IMG_NAME="${IMG_NAME:-pkg_$SAFE_ID}"
if [[ ! $IMG_NAME =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ || ! $PROGRAM =~ ^([a-zA-Z0-9][a-zA-Z0-9_-]*)?$ ]]; then
    write_receipt 0 "$PKG" "" "" "" "invalid image or program name"
    exit 1
fi
# An installed container needs Venus. Keep its image when this builder has no driver for a new one.
if [[ $GPU_IN_USE == 1 && ! -d /mnt/venus ]]; then
    write_receipt 0 "$PKG" "" "" "" "pkgbuilder.img has no Venus driver for the installed container"
    exit 1
fi

serial_log "starting $PKG ($SOURCE, out=$OUT_DIR, target_image=${TARGET_IMAGE:-isolated})"
exec >>"$LOG_FILE" 2>&1

trap 'rc=$?; if [[ $rc != 0 ]]; then tail -n 12 "$LOG_FILE" >/dev/ttyS0 2>/dev/null || true; cp -f "$LOG_FILE" "$OUT_DIR/pkgbuilder.log" 2>/dev/null || true; reason="${FAIL_REASON:-build exited with status $rc (see pkgbuilder.log)}"; serial_log "failed rc=$rc: $reason"; write_receipt 0 "$PKG" "" "" "" "$reason"; fi' EXIT

SYSROOT="/tmp/sysroot"
PKGCACHE="/tmp/pkgcache"
PACMAN_CONF="/tmp/pacman.conf"
PACMAN_GPG="/tmp/pacman-gnupg"
FAIL_REASON=""
mount -n -o remount,size=75% /tmp 2>/dev/null || true
mkdir -p "$SYSROOT/var/lib/pacman" "$SYSROOT/var/cache/pacman/pkg" "$PKGCACHE"

# The image holds the public Arch keyring. gpg writes locks and trust updates next to it.
FAIL_REASON="pkgbuilder.img has no usable Arch keyring"
mkdir -m 700 "$PACMAN_GPG"
cp /mnt/etc/pacman.d/gnupg/{pubring.gpg,trustdb.gpg,gpg.conf} "$PACMAN_GPG/"
FAIL_REASON=""

# Arch signs packages and does not sign its databases. A mirror can therefore choose the
# checksums in a database. Only the package signature proves the origin of a file.
# LocalFileSigLevel covers the package that makepkg builds in this guest.
cat >"$PACMAN_CONF" <<'EOF'
[options]
Architecture = x86_64
GPGDir = /tmp/pacman-gnupg
SigLevel = Required DatabaseOptional
LocalFileSigLevel = Optional
ParallelDownloads = 4
NoExtract = usr/share/man/* usr/share/doc/* usr/share/gtk-doc/* usr/share/info/* usr/include/*

[core]
Include = /mnt/etc/pacman.d/mirrorlist

[extra]
Include = /mnt/etc/pacman.d/mirrorlist
EOF
cp -f "$PACMAN_CONF" /etc/pacman.conf

# The receipt repeats the last two errors of pacman. They name the package and the cause.
# An error can follow a prompt on the same line because --noconfirm prints no line break.
# The kernel reads 4096 bytes of the receipt, so keep the text short and plain ASCII.
run_pacman() {
    if pacman --config "$PACMAN_CONF" --root "$SYSROOT" --dbpath "$SYSROOT/var/lib/pacman" \
        --cachedir "$PKGCACHE" --noconfirm "$@"; then
        return 0
    fi
    FAIL_REASON="$(sed -n 's/^\(.*\[Y\/n\] \)\{0,1\}error: //p' "$LOG_FILE" | tail -n 2 | tr '\n' ';' \
        | tr -cd '\40-\176' | sed 's/;$//; s/;/; /g' | cut -c1-400)"
    FAIL_REASON="pacman: ${FAIL_REASON:-failed without an error message (see pkgbuilder.log)}"
    return 1
}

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
    run_pacman -Sy --needed
    run_pacman -U "$PKG_TAR"
else
    run_pacman -Sy --needed "$PKG"
fi
rm -rf "$PKGCACHE"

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
# A package update can rename its executable. The entry of the user keeps its program name.
if [[ -n $PROGRAM ]]; then ARGS+=(--program "$PROGRAM"); fi

serial_log "packaging $IMG_NAME via arch_pkg.py..."
python3 -B /mnt/arch_pkg.py "${ARGS[@]}"

PROG_LABEL="$(python3 - "$STAGE_OUT/LINUX.CFG" "$SAFE_ID" "$PKG" <<'PY'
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
)"
read -r PROG LABEL <<< "$PROG_LABEL"

serial_log "writing $OUT_DIR/${IMG_NAME}.img..."
mkdir -p "$OUT_DIR"
cp -f "$STAGE_OUT/${IMG_NAME}.img" "$OUT_DIR/${IMG_NAME}.img.tmp"
# The volume is a FUSE mount. A plain sync stops in this guest, so name the file and the directory.
sync "$OUT_DIR/${IMG_NAME}.img.tmp"
mv -f "$OUT_DIR/${IMG_NAME}.img.tmp" "$OUT_DIR/${IMG_NAME}.img"
sync "$OUT_DIR"
rm -rf "$STAGE_OUT" "$SYSROOT" "$PKGCACHE"
write_receipt 1 "$PKG" "$IMG_NAME" "$PROG" "$LABEL" ""
trap - EXIT
serial_log "installed $IMG_NAME ($PROG / $LABEL) cleanly."
