#!/bin/bash
# Disposable in-CranOS Arch Linux Official & AUR container packager.
# Reads the job from CRANOS_OPEN_FILE, installs the requested package into a
# writable /tmp/sysroot via pacman --root and packages <image>.img via
# arch_pkg.py --sysroot --prebuilt-dir /mnt/prebuilt. /host/pkgout receives the
# image and CRANINST.OK. It is an empty folder. CranOS checks both files, moves
# the image into place and adds the app to LINUX.CFG. An older CranOS mounts the
# folder of all images there.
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
print("1" if j.get("web", True) else "0")
print("1" if j.get("gpu", True) else "0")
print("1" if j.get("audio", True) else "0")
print(int(j.get("job_id", 0)))
print("1" if j.get("gpu_in_use") else "0")
print(j.get("image") or "")
print("1" if j.get("add") else "0")
print(" ".join(j.get("programs") or filter(None, [j.get("program")])))
# A new CranOS sends the package list of the installed image, or null for an image without a list.
print("1" if "installed" in j else "0")
if j.get("installed") is not None:
    with open("/tmp/cranos-installed", "w", encoding="utf-8") as f:
        f.write(j["installed"])
PY
)"
readarray -t JOB <<< "$JOB_OUT"

PKG="${JOB[0]:-}"
SOURCE="${JOB[1]:-official}"
USE_WEB="${JOB[2]:-1}"
USE_GPU="${JOB[3]:-1}"
USE_AUDIO="${JOB[4]:-1}"
JOB_ID="${JOB[5]:-0}"
GPU_IN_USE="${JOB[6]:-0}"
IMG_NAME="${JOB[7]:-}"
ADD="${JOB[8]:-0}"
read -ra PROGRAMS <<< "${JOB[9]:-}"

if [[ ! $PKG =~ ^[a-z0-9][a-z0-9@._+-]{0,63}$ ]]; then
    write_receipt 0 "${PKG:-unknown}" "" "" "" "invalid package name"
    exit 1
fi
SAFE_ID="${PKG//[^a-zA-Z0-9_-]/_}"
IMG_NAME="${IMG_NAME:-pkg_$SAFE_ID}"
if [[ ! "$IMG_NAME ${PROGRAMS[*]}" =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*\ ([a-zA-Z0-9][a-zA-Z0-9_-]*\ ?)*$ ]]; then
    write_receipt 0 "$PKG" "" "" "" "invalid image or program name"
    exit 1
fi
# An installed container needs Venus. Keep its image when this builder has no driver for a new one.
if [[ $GPU_IN_USE == 1 && ! -d /mnt/venus ]]; then
    write_receipt 0 "$PKG" "" "" "" "pkgbuilder.img has no Venus driver for the installed container"
    exit 1
fi

PACKAGES="/tmp/cranos-packages"
PLAN=("$PKG" "$SOURCE" "${PROGRAMS[@]}")
if [[ ${JOB[10]:-0} == 1 ]]; then PLAN=(/tmp/cranos-installed "${PLAN[@]}" --list); else PLAN=("$OUT_DIR/$IMG_NAME.img" "${PLAN[@]}"); fi
if [[ $ADD == 1 ]]; then PLAN+=(--add); fi
if ! python3 -B /mnt/image_packages.py "${PLAN[@]}" >"$PACKAGES" 2>/tmp/cranos-plan-error; then
    write_receipt 0 "$PKG" "" "" "" "$(tail -n 1 /tmp/cranos-plan-error | cut -c1-400)"
    exit 1
fi

serial_log "starting $PKG ($SOURCE, out=$OUT_DIR, image=$IMG_NAME, add=$ADD)"
exec 3>&2 >>"$LOG_FILE" 2>&1

# The folder of the job ends with the install. The host log gets the end of this log.
last_line() { grep -v '^[[:space:]]*$' "$LOG_FILE" | tail -n 1 | tr -cd '\40-\176' | cut -c1-400 || true; }
trap 'rc=$?; if [[ $rc != 0 ]]; then tail -n 12 "$LOG_FILE" >&3 || true; reason="${FAIL_REASON:-$(last_line)}"; reason="${reason:-the build exited with status $rc}"; serial_log "failed rc=$rc: $reason"; write_receipt 0 "$PKG" "" "" "" "$reason"; fi' EXIT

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
    FAIL_REASON="pacman: ${FAIL_REASON:-failed without an error message}"
    return 1
}

OFFICIAL=()
AUR=()
while read -r name source _; do
    if [[ $source == aur ]]; then AUR+=("$name"); else OFFICIAL+=("$name"); fi
done <"$PACKAGES"
if [[ ${#OFFICIAL[@]} != 0 ]]; then
    serial_log "downloading ${#OFFICIAL[@]} official package(s)..."
fi
run_pacman -Sy --needed "${OFFICIAL[@]}"
if [[ ${#AUR[@]} != 0 ]]; then
    serial_log "building ${#AUR[@]} AUR package(s)..."
    # A build needs the headers that the image leaves out.
    sed '/^NoExtract/s, usr/include/\*,,' "$PACMAN_CONF" >/tmp/pacman-build.conf
    if ! python3 -B /mnt/aur.py --work /tmp/aur --config /tmp/pacman-build.conf --cache "$PKGCACHE" \
        "${AUR[@]}" >/tmp/aur-files; then
        FAIL_REASON="$(grep '^AUR: ' "$LOG_FILE" | tail -n 1 | tr -cd '\40-\176' | cut -c1-400)"
        FAIL_REASON="${FAIL_REASON:-$(last_line)}"
        exit 1
    fi
    readarray -t AUR_FILES </tmp/aur-files
    run_pacman -U --needed "${AUR_FILES[@]}"
    rm -rf /tmp/aur/packages
fi
rm -rf "$PKGCACHE"

KREL="$(uname -r)"
STAGE_OUT="$(mktemp -d /tmp/cranos-pkg-out.XXXXXX)"
rmdir "$STAGE_OUT"

ARGS=(
    --out "$STAGE_OUT"
    --image "$IMG_NAME"
    --packages "$PACKAGES"
    --sysroot "$SYSROOT"
    --prebuilt-dir /mnt/prebuilt
)
if [[ $USE_WEB == 1 ]]; then ARGS+=(--web "$KREL"); fi
if [[ $USE_GPU == 1 && -d /mnt/venus ]]; then ARGS+=(--venus /mnt/venus); fi
if [[ $USE_AUDIO == 1 ]]; then ARGS+=(--audio "$KREL"); fi
ARGS+=(--vfs-ro "$KREL")

serial_log "packaging $IMG_NAME via arch_pkg.py..."
python3 -B /mnt/arch_pkg.py "${ARGS[@]}"

# The catalog is empty after a package without an application, such as a dictionary.
read -r _ PROG LABEL <"$STAGE_OUT/LINUX.CFG" || true
PROG="${PROG%%+*}"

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
