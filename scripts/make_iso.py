#!/usr/bin/env python3
"""Build a UEFI hybrid ISO 9660 image (`cranos.iso`) for Ventoy, Rufus, Etcher, `dd`, and OVMF.

Reuses `make_usb_image.build_image(..., compact_fat32=True, raw_partition_only=True)` to emit
a rootless FAT32 EFI System Partition (`/EFI/cranos/efiboot.img`) containing
`/EFI/BOOT/BOOTX64.EFI` and optional `/EFI/cranos/` assets (such as `SHADERS.CRNP`,
`CRANOSBL.CPO`, `CRANOSWL.CPO`), then wraps it with `xorriso` into an ISO 9660 Level-3 +
Rock Ridge + Joliet image using `-e EFI/cranos/efiboot.img -no-emul-boot -efi-boot-part
--efi-boot-image` so the El Torito UEFI (`0xEF`) catalog and GPT EFI System Partition share
the exact same extent inside the ISO Primary Volume Descriptor (required by EDK2 when the
EFI boot image exceeds the 16-bit 32 MiB El Torito sector count field).

Symlink staging streams large `.zim` archives and `.gguf` models directly into the ISO without
making temporary multi-gigabyte copies.
"""

from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent / "linux_app"))
import make_usb_image  # noqa: E402
import media_builder  # noqa: E402


def link_entry(src: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() or dest.is_symlink():
        dest.unlink()
    os.symlink(src.resolve(), dest)


def resolve_iso_builder(
    pkgbuilder: Path | None,
    guest_kernel: Path | None,
    esp_by_name: dict[str, Path],
) -> media_builder.BuilderMediaReport | None:
    if pkgbuilder is None:
        return None
    if guest_kernel is None:
        raise ValueError("--pkgbuilder requires --guest-kernel so build-time kernel match can be verified")
    app_initrd = esp_by_name.get("CRANOSBL.CPO")
    storage_initrd = esp_by_name.get("STORAGE.CPO")
    if app_initrd is None or storage_initrd is None:
        raise ValueError("--pkgbuilder requires both CRANOSBL.CPO and STORAGE.CPO via --esp-file")
    return media_builder.validate_media_builder(pkgbuilder, guest_kernel, app_initrd, storage_initrd)


def prepare_esp_entries(
    extra_esp: list[tuple[str, str]],
    esp_by_name: dict[str, Path],
    builder_report: media_builder.BuilderMediaReport | None,
    tmp_path: Path,
) -> list[tuple[str, str]]:
    """Return ESP files for the ISO boot partition.

    On a live ISO 9660 boot without an ext4 `vol0:` partition, `pkgbuilder.img` and `vmlinuz`
    placed in `/cranos/` on ISO 9660 are install-media payload files for installation to an ext4
    target volume (via `install-samarch-uefi.sh` / `media_builder.py install`), not runnable
    directly from ISO 9660 via `vol0:`. The ISO's live-boot `LINUX.CFG` therefore stays unchanged
    so a live ISO boot never reports a missing builder disk; the catalog snippet is carried beside
    the bundle as `/cranos/LINUX.CFG.pkgbuilder`.
    """
    _ = (esp_by_name, builder_report, tmp_path)
    return list(extra_esp)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("efi", type=Path, help="Path to compiled cranos.efi")
    ap.add_argument("out", type=Path, help="Output .iso path")
    ap.add_argument("--volid", default="CRANOS", help="ISO 9660 volume label (default: CRANOS)")
    ap.add_argument(
        "--esp-file",
        type=Path,
        action="append",
        default=[],
        help="Extra file placed inside /EFI/cranos/ of the FAT32 boot partition (repeatable)",
    )
    ap.add_argument(
        "--zim-dir",
        type=Path,
        action="append",
        default=[],
        help="Directory whose *.zim files are included under /kiwix/ in the ISO (repeatable)",
    )
    ap.add_argument(
        "--zim",
        type=Path,
        action="append",
        default=[],
        help="Single .zim archive included under /kiwix/ in the ISO (repeatable)",
    )
    ap.add_argument(
        "--model",
        type=Path,
        action="append",
        default=[],
        help="Optional .gguf model placed under /models/ in the ISO (repeatable)",
    )
    ap.add_argument(
        "--cranos-file",
        type=Path,
        action="append",
        default=[],
        help="Optional file or directory placed under /cranos/ in the ISO (repeatable)",
    )
    ap.add_argument(
        "--pkgbuilder",
        type=Path,
        default=None,
        help="Optional matched pkgbuilder.img to bundle under /cranos/pkgbuilder.img (requires --guest-kernel, CRANOSBL.CPO, and STORAGE.CPO)",
    )
    ap.add_argument(
        "--guest-kernel",
        type=Path,
        default=None,
        help="Shipped guest Linux bzImage verified against --pkgbuilder and placed under /cranos/",
    )
    ap.add_argument("--airgap", action="store_true", help="Write /EFI/cranos/AIRGAP in the ESP")
    ap.add_argument("--token", default=None, help="Bearer token written to /EFI/cranos/TOKEN")
    ap.add_argument("--net", default=None, help="Static IPv4 config written to /EFI/cranos/NET.CFG")
    ap.add_argument("--watchdog", type=int, default=None, help="Auto-reboot watchdog seconds")
    args = ap.parse_args()

    extra_esp: list[tuple[str, str]] = []
    esp_by_name: dict[str, Path] = {}
    for path in args.esp_file:
        if not path.is_file():
            print(f"error: --esp-file not found: {path}", file=sys.stderr)
            return 1
        extra_esp.append((path.name, str(path)))
        esp_by_name[path.name.upper()] = path

    try:
        builder_report = resolve_iso_builder(args.pkgbuilder, args.guest_kernel, esp_by_name)
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    xorriso = shutil.which("xorriso")
    if not xorriso:
        print("error: xorriso is required to build cranos.iso", file=sys.stderr)
        return 1
    if not args.efi.is_file():
        print(f"error: EFI binary not found: {args.efi}", file=sys.stderr)
        return 1

    with tempfile.TemporaryDirectory(prefix="cranos_iso_") as tmp:
        tmp_path = Path(tmp)
        stage = tmp_path / "root"
        efiboot = stage / "EFI" / "cranos" / "efiboot.img"
        efiboot.parent.mkdir(parents=True, exist_ok=True)

        esp_entries = prepare_esp_entries(extra_esp, esp_by_name, builder_report, tmp_path)

        make_usb_image.build_image(
            str(args.efi),
            str(efiboot),
            None,
            airgap=args.airgap,
            token=args.token,
            net_cfg=args.net,
            watchdog=args.watchdog,
            extra_esp_files=esp_entries,
            compact_fat32=True,
            raw_partition_only=True,
        )

        # Mirror small EFI files in the ISO tree for inspection alongside the appended ESP.
        for path in args.esp_file:
            link_entry(path, stage / "cranos" / path.name)

        zim_count = 0
        for zdir in args.zim_dir:
            if not zdir.is_dir():
                print(f"error: --zim-dir not found: {zdir}", file=sys.stderr)
                return 1
            for zfile in sorted(zdir.glob("*.zim")):
                if zfile.is_file():
                    link_entry(zfile, stage / "kiwix" / zfile.name)
                    zim_count += 1
        for zfile in args.zim:
            if not zfile.is_file():
                print(f"error: --zim not found: {zfile}", file=sys.stderr)
                return 1
            link_entry(zfile, stage / "kiwix" / zfile.name)
            zim_count += 1

        model_count = 0
        for mfile in args.model:
            if not mfile.is_file():
                print(f"error: --model not found: {mfile}", file=sys.stderr)
                return 1
            link_entry(mfile, stage / "models" / mfile.name)
            model_count += 1

        for citem in args.cranos_file:
            if not citem.exists():
                print(f"error: --cranos-file not found: {citem}", file=sys.stderr)
                return 1
            link_entry(citem, stage / "cranos" / citem.name)

        if builder_report is not None and args.pkgbuilder is not None and args.guest_kernel is not None:
            link_entry(args.pkgbuilder, stage / "cranos" / "pkgbuilder.img")
            link_entry(args.guest_kernel, stage / "cranos" / "vmlinuz-cranos-app")
            link_entry(args.guest_kernel, stage / "cranos" / "vmlinuz-cranos-storage")
            (stage / "cranos" / "LINUX.CFG.pkgbuilder").write_text(
                media_builder.BUILDER_CATALOG_ROW,
                encoding="utf-8",
            )

        (stage / "README-CRANOS.txt").write_text(
            "CranOS UEFI Hybrid ISO 9660\n"
            "- Drop this ISO onto a Ventoy UEFI USB drive, burn to optical media, or write with dd.\n"
            "- Boot partition (GPT part 2 / El Torito 0xEF): /EFI/BOOT/BOOTX64.EFI\n"
            f"- Bundled Kiwix ZIM archives under /kiwix/: {zim_count}\n"
            f"- Bundled GGUF models under /models/: {model_count}\n"
            + (
                f"- Carried install-media package builder bundle under /cranos/ "
                f"(krel={builder_report.kernel_release}; install onto a CranOS ext4 target volume "
                f"with scripts/install-samarch-uefi.sh or scripts/linux_app/media_builder.py install — "
                f"live ISO-only boots do not launch guests directly from ISO 9660)\n"
                if builder_report is not None
                else ""
            ),
            encoding="utf-8",
        )

        args.out.parent.mkdir(parents=True, exist_ok=True)
        if args.out.exists():
            args.out.unlink()

        cmd = [
            xorriso,
            "-as",
            "mkisofs",
            "-iso-level",
            "3",
            "-full-iso9660-filenames",
            "-follow-links",
            "-rock",
            "-joliet",
            "-joliet-long",
            "-volid",
            args.volid[:32],
            "-e",
            "EFI/cranos/efiboot.img",
            "-no-emul-boot",
            "-efi-boot-part",
            "--efi-boot-image",
            "-output",
            str(args.out),
            str(stage),
        ]
        subprocess.run(cmd, check=True)

    size_mib = args.out.stat().st_size / (1024 * 1024)
    print(f"[make-iso] Wrote {args.out} ({size_mib:.1f} MiB, zims={zim_count}, models={model_count})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
