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
import make_usb_image  # noqa: E402


def link_entry(src: Path, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() or dest.is_symlink():
        dest.unlink()
    os.symlink(src.resolve(), dest)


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
    ap.add_argument("--airgap", action="store_true", help="Write /EFI/cranos/AIRGAP in the ESP")
    ap.add_argument("--token", default=None, help="Bearer token written to /EFI/cranos/TOKEN")
    ap.add_argument("--net", default=None, help="Static IPv4 config written to /EFI/cranos/NET.CFG")
    ap.add_argument("--watchdog", type=int, default=None, help="Auto-reboot watchdog seconds")
    args = ap.parse_args()

    xorriso = shutil.which("xorriso")
    if not xorriso:
        print("error: xorriso is required to build cranos.iso", file=sys.stderr)
        return 1
    if not args.efi.is_file():
        print(f"error: EFI binary not found: {args.efi}", file=sys.stderr)
        return 1

    extra_esp: list[tuple[str, str]] = []
    for path in args.esp_file:
        if not path.is_file():
            print(f"error: --esp-file not found: {path}", file=sys.stderr)
            return 1
        extra_esp.append((path.name, str(path)))

    with tempfile.TemporaryDirectory(prefix="cranos_iso_") as tmp:
        tmp_path = Path(tmp)
        stage = tmp_path / "root"
        efiboot = stage / "EFI" / "cranos" / "efiboot.img"
        efiboot.parent.mkdir(parents=True, exist_ok=True)

        make_usb_image.build_image(
            str(args.efi),
            str(efiboot),
            None,
            airgap=args.airgap,
            token=args.token,
            net_cfg=args.net,
            watchdog=args.watchdog,
            extra_esp_files=extra_esp,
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

        (stage / "README-CRANOS.txt").write_text(
            "CranOS UEFI Hybrid ISO 9660\n"
            "- Drop this ISO onto a Ventoy UEFI USB drive, burn to optical media, or write with dd.\n"
            "- Boot partition (GPT part 2 / El Torito 0xEF): /EFI/BOOT/BOOTX64.EFI\n"
            f"- Bundled Kiwix ZIM archives under /kiwix/: {zim_count}\n"
            f"- Bundled GGUF models under /models/: {model_count}\n",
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
