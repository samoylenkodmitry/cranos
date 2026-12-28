#!/usr/bin/env bash
# Safely installs CranOS as an independent UEFI boot entry on an Arch UKI host
# (such as samarch).
#
# Safety guarantees for Arch UKI setups:
#   - NEVER touches /boot/efi/EFI/Linux/* or /boot/vmlinuz-*.
#   - NEVER removes any existing UEFI boot entry.
#   - NEVER changes the #1 default BootOrder entry (e.g. Arch UKI cachyos-bore).
#   - Places CranOS in its own isolated /boot/efi/EFI/cranos/cranos.efi path.
#   - Places the LLM GGUF in /cranos/model.gguf on the root ext4 partition (or
#     /media/data/cranos/model.gguf when /media/data is a separate ext4 mount),
#     so the 512 MiB ESP only stores the ~7 MiB cranos.efi binary.
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
EFI_SRC="$ROOT/dist/cranos.efi"
MODEL_SRC=""
PKGBUILDER_SRC=""
GUEST_KERNEL_SRC=""
APP_INITRD_SRC=""
STORAGE_INITRD_SRC=""
REPLACE_BUILDER=0
POSITIONAL=()

while [[ $# -gt 0 ]]; do
    case "$1" in
        --pkgbuilder) PKGBUILDER_SRC="$2"; shift 2 ;;
        --guest-kernel) GUEST_KERNEL_SRC="$2"; shift 2 ;;
        --app-initrd) APP_INITRD_SRC="$2"; shift 2 ;;
        --storage-initrd) STORAGE_INITRD_SRC="$2"; shift 2 ;;
        --replace-builder) REPLACE_BUILDER=1; shift ;;
        *) POSITIONAL+=("$1"); shift ;;
    esac
done
if [[ ${#POSITIONAL[@]} -ge 1 ]]; then EFI_SRC="${POSITIONAL[0]}"; fi
if [[ ${#POSITIONAL[@]} -ge 2 ]]; then MODEL_SRC="${POSITIONAL[1]}"; fi

ESP_MOUNT="/boot/efi"
EFI_DIR="$ESP_MOUNT/EFI/cranos"
EFI_DST="$EFI_DIR/cranos.efi"
EFI_REL='\EFI\cranos\cranos.efi'
LABEL="CranOS Bare-Metal AI"

if [[ $EUID -ne 0 ]]; then
    echo "Run with sudo: sudo bash $0 [cranos.efi] [model.gguf] [--pkgbuilder IMG --guest-kernel VMLINUZ --app-initrd CRANOSBL.CPO --storage-initrd STORAGE.CPO]" >&2
    exit 1
fi

if [[ ! -f "$EFI_SRC" ]]; then
    echo "Missing EFI binary: $EFI_SRC" >&2
    exit 1
fi

if [[ ! -d "$ESP_MOUNT/EFI" ]]; then
    echo "ESP is not mounted at $ESP_MOUNT" >&2
    exit 1
fi

CRANOS_DATA_DIR="/cranos"
if mountpoint -q /media/data 2>/dev/null; then
    CRANOS_DATA_DIR="/media/data/cranos"
fi

# Preflight optional builder arguments, krel match, and existing-kernel compatibility BEFORE
# modifying cranos.efi or any other live file on the ESP or data partition.
BUILDER_COMMON_ARGS=()
if [[ -n "$PKGBUILDER_SRC" || -n "$GUEST_KERNEL_SRC" || -n "$APP_INITRD_SRC" || -n "$STORAGE_INITRD_SRC" ]]; then
    if [[ -z "$PKGBUILDER_SRC" || -z "$GUEST_KERNEL_SRC" || -z "$APP_INITRD_SRC" || -z "$STORAGE_INITRD_SRC" ]]; then
        echo "error: --pkgbuilder, --guest-kernel, --app-initrd, and --storage-initrd must all be supplied together" >&2
        exit 1
    fi
    BUILDER_COMMON_ARGS=(
        --pkgbuilder "$PKGBUILDER_SRC"
        --guest-kernel "$GUEST_KERNEL_SRC"
        --app-initrd "$APP_INITRD_SRC"
        --storage-initrd "$STORAGE_INITRD_SRC"
        --cranos-dir "$CRANOS_DATA_DIR"
    )
    if [[ $REPLACE_BUILDER == 1 ]]; then
        BUILDER_COMMON_ARGS+=(--replace-builder)
    fi
    echo "==> Preflighting optional package builder bundle before modifying ESP..."
    python3 "$ROOT/scripts/linux_app/media_builder.py" preflight "${BUILDER_COMMON_ARGS[@]}"
fi

esp_src="$(findmnt -no SOURCE "$ESP_MOUNT" | tail -n1)"
disk="/dev/$(lsblk -no PKNAME "$esp_src")"
part="$(lsblk -no PARTN "$esp_src")"

echo "==> Installing CranOS EFI binary into isolated $EFI_DST (leaving EFI/Linux untouched)..."
mkdir -p "$EFI_DIR"
install -m 0644 "$EFI_SRC" "$EFI_DST"

# Best-effort mirror of CranOS-owned runtime assets (shaders, hwids, Wi-Fi ucode) into CranOS
# storage so CranOS boots independently of host-Linux `/usr` and `/boot` paths.
EFI_SRC_DIR="$(dirname "$EFI_SRC")"
if [[ -f "$EFI_SRC_DIR/SHADERS.CRNP" ]]; then
    install -m 0644 "$EFI_SRC_DIR/SHADERS.CRNP" "$EFI_DIR/SHADERS.CRNP"
    mkdir -p "$CRANOS_DATA_DIR"
    install -m 0644 "$EFI_SRC_DIR/SHADERS.CRNP" "$CRANOS_DATA_DIR/SHADERS.CRNP"
fi
for ids_name in pci.ids usb.ids; do
    if [[ -f "/usr/share/hwdata/$ids_name" ]]; then
        mkdir -p "$CRANOS_DATA_DIR/hwdata"
        install -m 0644 "/usr/share/hwdata/$ids_name" "$CRANOS_DATA_DIR/hwdata/$ids_name"
    fi
done
for fw_dir in /usr/lib/firmware/intel/iwlwifi /usr/lib/firmware; do
    for fw_file in "$fw_dir"/iwlwifi-cc-a0-*.ucode "$fw_dir"/iwlwifi-cc-a0-*.ucode.zst; do
        if [[ -f "$fw_file" ]]; then
            mkdir -p "$CRANOS_DATA_DIR/firmware/intel/iwlwifi"
            install -m 0644 "$fw_file" "$CRANOS_DATA_DIR/firmware/intel/iwlwifi/$(basename "$fw_file")"
        fi
    done
done

if [[ -n "$MODEL_SRC" && -f "$MODEL_SRC" ]]; then
    if mountpoint -q /media/data 2>/dev/null; then
        MODEL_DIR="/media/data/cranos"
    else
        MODEL_DIR="/cranos"
    fi
    MODEL_DST="$MODEL_DIR/model.gguf"
    mkdir -p "$MODEL_DIR"
    if [[ "$(realpath "$MODEL_SRC")" != "$(realpath -m "$MODEL_DST")" ]]; then
        ln -f "$(realpath "$MODEL_SRC")" "$MODEL_DST" 2>/dev/null \
            || install -m 0644 "$MODEL_SRC" "$MODEL_DST"
    fi
    echo "==> Model ready at $MODEL_DST ($(du -h "$MODEL_DST" | awk '{print $1}'))"
fi

if [[ ${#BUILDER_COMMON_ARGS[@]} -gt 0 ]]; then
    echo "==> Installing verified optional package builder (preserving existing builder/catalog/homes)..."
    python3 "$ROOT/scripts/linux_app/media_builder.py" install "${BUILDER_COMMON_ARGS[@]}" --esp-dir "$EFI_DIR"
fi

find_boot_num() {
    efibootmgr -v | TARGET="$1" awk -F'[*\t]' '
        !found && index(tolower($0), tolower(ENVIRON["TARGET"])) > 0 {
            if (match($1, /Boot([0-9A-Fa-f]+)/, m)) {
                print toupper(m[1])
                found = 1
            }
        }
    '
}

# Save current BootOrder so the existing #1 default entry stays first.
ORIG_ORDER="$(efibootmgr | awk '/^BootOrder:/ { print $2 }')"

if [[ -n "$(find_boot_num "$EFI_REL")" ]]; then
    echo "==> UEFI boot entry for $EFI_REL already exists."
else
    echo "==> Creating independent UEFI boot entry '$LABEL' on $disk partition $part..."
    efibootmgr -c -d "$disk" -p "$part" -L "$LABEL" -l "$EFI_REL" >/dev/null
    CRANOS_NUM="$(find_boot_num "$EFI_REL")"
    if [[ -n "$ORIG_ORDER" && -n "$CRANOS_NUM" ]]; then
        CLEAN_ORIG="$(echo "$ORIG_ORDER" | tr ',' '\n' | grep -vi "^${CRANOS_NUM}$" | tr '\n' ',' | sed 's/,$//' || true)"
        if [[ -n "$CLEAN_ORIG" ]]; then
            efibootmgr -o "${CLEAN_ORIG},${CRANOS_NUM}" >/dev/null
        fi
    fi
fi

echo ""
echo "==> Current UEFI Boot Entries (default #1 preserved):"
efibootmgr
echo ""
CRANOS_NUM="$(find_boot_num "$EFI_REL")"
echo "To boot CranOS once on next reboot without changing default boot order:"
echo "  sudo efibootmgr --bootnext ${CRANOS_NUM:-XXXX} && sudo reboot"
echo "Or press F7 / F12 at BIOS POST to pick '$LABEL' from the UEFI Boot Menu."
