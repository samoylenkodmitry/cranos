#!/usr/bin/env python3
"""Build-time verification and non-destructive media staging for optional `pkgbuilder.img`.

Verifies that a bundled `pkgbuilder.img` matches the shipped guest Linux kernel (`vmlinuz`)
release string, has the required capability markers, and is accompanied by the required
app (`CRANOSBL.CPO`) and storage (`STORAGE.CPO`) initrds before including it on CranOS
install media or installing it to a host disk.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import os
from pathlib import Path
import re
import shutil
import struct
import sys

BUILDER_CATALOG_ROW = "pkgbuilder pkgbuilder+web+ram=8192+vcpus=4 Arch Package Builder\n"
REQUIRED_MARKERS = (
    "cran-install-names-v1",
    "cran-install-list-v1",
    "cran-install-aur-v1",
)
KREL_MARKER = "cran-krel-v1"
EXT4_SUPER_OFFSET = 1024
EXT4_MAGIC = 0xEF53
EXT4_INCOMPAT_64BIT = 0x80
EXT4_EXTENTS_FL = 0x80000
EXT4_EXTENT_MAGIC = 0xF30A


@dataclass(frozen=True)
class BuilderMediaReport:
    kernel_release: str
    builder_release: str
    has_venus: bool
    markers: tuple[str, ...]


def read_bzimage_krel(kernel_path: Path) -> str:
    """Extract the Linux kernel release string from an x86_64 bzImage setup header."""
    data = kernel_path.read_bytes()
    if len(data) < 0x220 or data[0x202:0x206] != b"HdrS":
        raise ValueError(f"{kernel_path} is not a valid x86_64 Linux bzImage (missing HdrS header)")
    version_off = struct.unpack_from("<H", data, 0x20E)[0]
    if version_off == 0:
        raise ValueError(f"{kernel_path} has no kernel_version pointer in its bzImage header")
    start = 0x200 + version_off
    if start >= len(data):
        raise ValueError(f"{kernel_path} kernel_version pointer 0x{start:x} is out of bounds")
    end = data.find(b"\x00", start, min(len(data), start + 256))
    if end == -1:
        end = min(len(data), start + 256)
    raw = data[start:end].decode("ascii", errors="replace").strip()
    release = raw.split()[0] if raw else ""
    if not release or not re.match(r"^[0-9]+\.[0-9]+", release):
        raise ValueError(f"{kernel_path} has an unrecognized kernel release string: {raw!r}")
    return release


class _Ext4Reader:
    """Minimal read-only ext2/ext4 reader (supports 32/64-bit group descriptors and extents)."""

    def __init__(self, image_path: Path) -> None:
        self._fp = image_path.open("rb")
        self._fp.seek(EXT4_SUPER_OFFSET)
        sb = self._fp.read(1024)
        if len(sb) < 256:
            self._fp.close()
            raise ValueError(f"{image_path} is too small to contain an ext4 superblock")
        magic = struct.unpack_from("<H", sb, 0x38)[0]
        if magic != EXT4_MAGIC:
            self._fp.close()
            raise ValueError(f"{image_path} is not a valid ext4 image (magic=0x{magic:04x})")
        log_block_size = struct.unpack_from("<I", sb, 0x18)[0]
        self.block_size = 1024 << log_block_size
        self.inodes_per_group = struct.unpack_from("<I", sb, 0x28)[0]
        rev_level = struct.unpack_from("<I", sb, 0x4C)[0]
        self.inode_size = struct.unpack_from("<H", sb, 0x58)[0] if rev_level >= 1 else 128
        self.incompat = struct.unpack_from("<I", sb, 0x60)[0]
        desc_size = struct.unpack_from("<H", sb, 0xFE)[0] if (self.incompat & EXT4_INCOMPAT_64BIT) else 32
        self.desc_size = max(desc_size, 32)
        self.gdt_offset = 2048 if self.block_size == 1024 else self.block_size

    def __enter__(self) -> "_Ext4Reader":
        return self

    def __exit__(self, *exc) -> None:
        self._fp.close()

    def _read_at(self, offset: int, size: int) -> bytes:
        self._fp.seek(offset)
        return self._fp.read(size)

    def _inode_bytes(self, ino: int) -> bytes:
        group = (ino - 1) // self.inodes_per_group
        index = (ino - 1) % self.inodes_per_group
        gd = self._read_at(self.gdt_offset + group * self.desc_size, self.desc_size)
        itable_lo = struct.unpack_from("<I", gd, 8)[0]
        itable_hi = struct.unpack_from("<I", gd, 40)[0] if self.desc_size >= 64 else 0
        itable_block = (itable_hi << 32) | itable_lo
        return self._read_at(itable_block * self.block_size + index * self.inode_size, self.inode_size)

    def _extent_blocks(self, node: bytes) -> list[tuple[int, int, int]]:
        magic, entries, _max_e, depth = struct.unpack_from("<HHHH", node, 0)
        if magic != EXT4_EXTENT_MAGIC:
            raise ValueError(f"corrupt ext4 extent header magic 0x{magic:04x}")
        out: list[tuple[int, int, int]] = []
        if depth == 0:
            for i in range(entries):
                ee_block, ee_len, ee_start_hi, ee_start_lo = struct.unpack_from("<IHHI", node, 12 + i * 12)
                # High bit marks uninitialized extents (zeros); ignore or cap cleanly.
                length = ee_len & 0x7FFF
                phys = (ee_start_hi << 32) | ee_start_lo
                out.append((ee_block, length, phys))
        else:
            for i in range(entries):
                _ei_block, ei_leaf_lo, ei_leaf_hi = struct.unpack_from("<IIH", node, 12 + i * 12)
                leaf = (ei_leaf_hi << 32) | ei_leaf_lo
                child = self._read_at(leaf * self.block_size, self.block_size)
                out.extend(self._extent_blocks(child))
        return out

    def _read_inode_data(self, ino: int, max_bytes: int | None = None) -> bytes:
        raw = self._inode_bytes(ino)
        mode = struct.unpack_from("<H", raw, 0)[0]
        size_lo = struct.unpack_from("<I", raw, 4)[0]
        flags = struct.unpack_from("<I", raw, 32)[0]
        is_reg = (mode & 0xF000) == 0x8000
        size_hi = struct.unpack_from("<I", raw, 108)[0] if (is_reg and len(raw) >= 112) else 0
        file_size = (size_hi << 32) | size_lo
        target_size = min(file_size, max_bytes) if max_bytes is not None else file_size
        i_block = raw[40:100]
        if flags & EXT4_EXTENTS_FL:
            buf = bytearray(target_size)
            for logical, count, phys in self._extent_blocks(i_block):
                for b in range(count):
                    dst_off = (logical + b) * self.block_size
                    if dst_off >= target_size:
                        break
                    chunk_len = min(self.block_size, target_size - dst_off)
                    buf[dst_off : dst_off + chunk_len] = self._read_at((phys + b) * self.block_size, chunk_len)
            return bytes(buf)
        # Direct blocks (0..11) plus single-indirect block (12).
        blocks = list(struct.unpack_from("<12I", i_block, 0))
        indirect = struct.unpack_from("<I", i_block, 48)[0]
        if indirect and len(blocks) * self.block_size < target_size:
            ind_data = self._read_at(indirect * self.block_size, self.block_size)
            blocks.extend(struct.unpack_from(f"<{self.block_size // 4}I", ind_data, 0))
        out = bytearray()
        for blk in blocks:
            if len(out) >= target_size:
                break
            chunk_len = min(self.block_size, target_size - len(out))
            if blk == 0:
                out.extend(b"\x00" * chunk_len)
            else:
                out.extend(self._read_at(blk * self.block_size, chunk_len))
        return bytes(out[:target_size])

    def _list_dir(self, ino: int) -> dict[str, int]:
        data = self._read_inode_data(ino)
        entries: dict[str, int] = {}
        off = 0
        while off + 8 <= len(data):
            child_ino, rec_len, name_len, _file_type = struct.unpack_from("<IHBB", data, off)
            if rec_len < 8 or off + rec_len > len(data):
                break
            if child_ino != 0 and name_len > 0 and off + 8 + name_len <= len(data):
                name = data[off + 8 : off + 8 + name_len].decode("utf-8", errors="replace")
                entries[name] = child_ino
            off += rec_len
        return entries

    def lookup(self, rel_path: str) -> int | None:
        ino = 2
        for part in [p for p in rel_path.strip("/").split("/") if p]:
            ino = self._list_dir(ino).get(part)
            if ino is None:
                return None
        return ino

    def exists(self, rel_path: str) -> bool:
        return self.lookup(rel_path) is not None

    def read_file(self, rel_path: str, max_bytes: int = 2 * 1024 * 1024) -> bytes | None:
        ino = self.lookup(rel_path)
        if ino is None:
            return None
        return self._read_inode_data(ino, max_bytes=max_bytes)


def read_builder_krel(builder_img: Path) -> str:
    """Return the kernel release that `pkgbuilder.img` was built for."""
    with _Ext4Reader(builder_img) as ext4:
        marker = ext4.read_file(KREL_MARKER, max_bytes=256)
        if marker is not None:
            rel = marker.decode("ascii", errors="replace").strip().splitlines()
            if rel and rel[0].strip():
                return rel[0].strip()
        for mod in ("prebuilt/tun.ko", "tun.ko", "prebuilt/fuse.ko", "fuse.ko"):
            ko = ext4.read_file(mod, max_bytes=2 * 1024 * 1024)
            if ko is not None:
                m = re.search(rb"vermagic=([0-9]+\.[0-9][^\s\x00]+)", ko)
                if m:
                    return m.group(1).decode("ascii", errors="replace")
    raise ValueError(
        f"{builder_img} contains neither /{KREL_MARKER} nor a module with vermagic=; "
        "rebuild pkgbuilder.img with scripts/linux_app/build_pkgbuilder.py"
    )


def validate_media_builder(
    builder_img: Path,
    guest_kernel: Path,
    app_initrd: Path,
    storage_initrd: Path,
) -> BuilderMediaReport:
    """Verify at build time that `pkgbuilder.img` matches the guest kernel and required initrds."""
    for label, path in (
        ("pkgbuilder.img", builder_img),
        ("guest kernel (vmlinuz)", guest_kernel),
        ("app initrd (CRANOSBL.CPO)", app_initrd),
        ("storage initrd (STORAGE.CPO)", storage_initrd),
    ):
        if not path.is_file() or path.stat().st_size == 0:
            raise ValueError(f"Missing required {label}: {path}")

    kernel_release = read_bzimage_krel(guest_kernel)
    builder_release = read_builder_krel(builder_img)
    if builder_release != kernel_release:
        raise ValueError(
            f"pkgbuilder.img kernel release {builder_release!r} does not match guest kernel "
            f"{kernel_release!r}; rebuild pkgbuilder.img with "
            f"scripts/linux_app/build_pkgbuilder.py --krel {kernel_release}"
        )

    with _Ext4Reader(builder_img) as ext4:
        present = tuple(m for m in REQUIRED_MARKERS if ext4.exists(m))
        missing = [m for m in REQUIRED_MARKERS if m not in present]
        if missing:
            raise ValueError(
                f"{builder_img} is missing required builder marker(s): {', '.join(missing)}"
            )
        has_venus = ext4.exists("venus")

    return BuilderMediaReport(
        kernel_release=kernel_release,
        builder_release=builder_release,
        has_venus=has_venus,
        markers=present,
    )


def has_pkgbuilder_catalog_row(text: str) -> bool:
    for line in text.splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        parts = stripped.split()
        if len(parts) >= 2 and (parts[0] == "pkgbuilder" or parts[1].split("+", 1)[0] == "pkgbuilder"):
            return True
    return False


def merge_pkgbuilder_catalog(existing_cfg: str | None, *, include_builder: bool) -> str | None:
    """Add the pkgbuilder row only when `include_builder` is True, preserving all existing rows."""
    if not include_builder:
        return existing_cfg
    if existing_cfg is None or not existing_cfg.strip():
        return BUILDER_CATALOG_ROW
    if has_pkgbuilder_catalog_row(existing_cfg):
        return existing_cfg
    prefix = existing_cfg if existing_cfg.endswith("\n") else existing_cfg + "\n"
    return prefix + BUILDER_CATALOG_ROW


def _stage_copy(src: Path, dst: Path) -> Path:
    """Copy `src` into a sibling staging file on `dst`'s filesystem and fsync it."""
    stage = dst.with_name(f".{dst.name}.cranos-stage")
    if stage.exists():
        stage.unlink()
    try:
        shutil.copy2(src, stage)
        with stage.open("rb") as f:
            os.fsync(f.fileno())
    except BaseException:
        try:
            if stage.exists():
                stage.unlink()
        except OSError:
            pass
        raise
    return stage


def _stage_text(text: str, dst: Path) -> Path:
    """Write `text` into a sibling staging file on `dst`'s filesystem and fsync it."""
    stage = dst.with_name(f".{dst.name}.cranos-stage")
    if stage.exists():
        stage.unlink()
    try:
        with stage.open("w", encoding="utf-8") as f:
            f.write(text)
            f.flush()
            os.fsync(f.fileno())
    except BaseException:
        try:
            if stage.exists():
                stage.unlink()
        except OSError:
            pass
        raise
    return stage


def _publish_staged(staged_pairs: list[tuple[Path, Path]]) -> None:
    """Atomically swap every `(staged, dst)` pair, restoring all live files if any rename fails."""
    backups: list[tuple[Path, Path]] = []
    promoted: list[Path] = []
    try:
        for staged, dst in staged_pairs:
            if dst.exists():
                bak = dst.with_name(f".{dst.name}.cranos-bak")
                if bak.exists():
                    bak.unlink()
                os.replace(dst, bak)
                backups.append((bak, dst))
            os.replace(staged, dst)
            promoted.append(dst)
    except BaseException:
        # Roll back every promoted destination and restore backups so live files stay consistent.
        for dst in reversed(promoted):
            try:
                if dst.exists():
                    dst.unlink()
            except OSError:
                pass
        for bak, dst in reversed(backups):
            try:
                if bak.exists():
                    os.replace(bak, dst)
            except OSError:
                pass
        for staged, _ in staged_pairs:
            try:
                if staged.exists():
                    staged.unlink()
            except OSError:
                pass
        raise
    else:
        for bak, _ in backups:
            try:
                if bak.exists():
                    bak.unlink()
            except OSError:
                pass


def builder_has_venus(builder_img: Path) -> bool:
    """Return True when this builder can give the graphics card to the programs that it installs."""
    try:
        with _Ext4Reader(builder_img) as ext4:
            return ext4.exists("venus")
    except ValueError:
        return False


def loses_venus(report: BuilderMediaReport, cranos_dir: Path, *, replace_builder: bool) -> bool:
    """Return True when a new builder without the Venus driver replaces one that has it."""
    installed = cranos_dir / "pkgbuilder.img"
    return replace_builder and not report.has_venus and installed.is_file() and builder_has_venus(installed)


def preflight_builder_install(
    *,
    builder_img: Path,
    guest_kernel: Path,
    app_initrd: Path,
    storage_initrd: Path,
    cranos_dir: Path,
    replace_builder: bool = False,
) -> BuilderMediaReport:
    """Validate bundle prerequisites AND destination compatibility before any write occurs."""
    report = validate_media_builder(builder_img, guest_kernel, app_initrd, storage_initrd)
    dst_builder = cranos_dir / "pkgbuilder.img"
    if not replace_builder and not dst_builder.is_file():
        # First builder install on a host that already has installed guest kernels: refuse to
        # silently overwrite an incompatible guest kernel (which existing apps depend on) unless
        # replacement is explicitly requested via --replace-builder.
        for name in ("vmlinuz-cranos-app", "vmlinuz-cranos-storage"):
            existing_kernel = cranos_dir / name
            if existing_kernel.is_file():
                existing_krel = read_bzimage_krel(existing_kernel)
                if existing_krel != report.kernel_release:
                    raise ValueError(
                        f"Existing guest kernel {existing_kernel} ({existing_krel}) does not match "
                        f"incoming builder kernel {report.kernel_release}; rebuild pkgbuilder.img "
                        f"with --krel {existing_krel} or pass --replace-builder to replace the "
                        f"guest kernel and initrds together"
                    )
    return report


def install_builder_media(
    *,
    builder_img: Path,
    guest_kernel: Path,
    app_initrd: Path,
    storage_initrd: Path,
    esp_dir: Path,
    cranos_dir: Path,
    replace_builder: bool = False,
) -> dict[str, object]:
    """Validate and install optional builder media with atomic staging, rollback, and upgrade preservation.

    When an existing `pkgbuilder.img` is present and `replace_builder=False`, the entire existing
    builder set (`pkgbuilder.img`, guest kernels, `CRANOSBL.CPO`, `STORAGE.CPO`, and any
    `initrd-storage.cpio` override) is preserved intact and the preserved builder's actual kernel
    release is reported; missing catalog entries are still reconciled cleanly.

    When no builder is installed yet and `replace_builder=False`, an incompatible existing guest
    kernel stops the install before any write; existing compatible kernels/initrds are preserved
    while missing files and `pkgbuilder.img` are installed.

    When installing fresh or with `replace_builder=True`, all files are staged on their destination
    filesystems before any live path is modified, and any copy or publish error rolls back cleanly.
    """
    report = preflight_builder_install(
        builder_img=builder_img,
        guest_kernel=guest_kernel,
        app_initrd=app_initrd,
        storage_initrd=storage_initrd,
        cranos_dir=cranos_dir,
        replace_builder=replace_builder,
    )
    esp_dir.mkdir(parents=True, exist_ok=True)
    cranos_dir.mkdir(parents=True, exist_ok=True)

    dst_builder = cranos_dir / "pkgbuilder.img"
    dst_app_kernel = cranos_dir / "vmlinuz-cranos-app"
    dst_storage_kernel = cranos_dir / "vmlinuz-cranos-storage"
    dst_app_initrd = esp_dir / "CRANOSBL.CPO"
    dst_storage_initrd = esp_dir / "STORAGE.CPO"
    dst_storage_override = cranos_dir / "initrd-storage.cpio"
    dst_catalog = esp_dir / "LINUX.CFG"

    existing_cfg = dst_catalog.read_text(encoding="utf-8") if dst_catalog.is_file() else None
    merged_cfg = merge_pkgbuilder_catalog(existing_cfg, include_builder=True)

    # Preserve the complete existing set when a builder already exists and --replace-builder is off.
    if dst_builder.is_file() and not replace_builder:
        try:
            preserved_krel = read_builder_krel(dst_builder)
        except ValueError:
            preserved_krel = "unknown"
        preserved_venus = builder_has_venus(dst_builder)
        staged_pairs: list[tuple[Path, Path]] = []
        try:
            if merged_cfg is not None and merged_cfg != existing_cfg:
                staged_pairs.append((_stage_text(merged_cfg, dst_catalog), dst_catalog))
            if staged_pairs:
                _publish_staged(staged_pairs)
        except BaseException:
            for staged, _ in staged_pairs:
                try:
                    if staged.exists():
                        staged.unlink()
                except OSError:
                    pass
            raise
        return {
            "kernel_release": preserved_krel,
            "builder_release": preserved_krel,
            "has_venus": preserved_venus,
            "kept_existing_builder": True,
            "kept_existing_kernel": True,
            "updated_storage_initrd_override": False,
        }

    # Clean install, first builder install alongside compatible kernels, or explicit --replace-builder:
    # stage every replacement file first so any copy/ENOSPC error leaves every live file untouched.
    copy_plan: list[tuple[Path, Path]] = [(builder_img, dst_builder)]
    kept_existing_kernel = False
    for src, dst in (
        (guest_kernel, dst_app_kernel),
        (guest_kernel, dst_storage_kernel),
        (app_initrd, dst_app_initrd),
        (storage_initrd, dst_storage_initrd),
    ):
        if not replace_builder and dst.is_file():
            if dst in (dst_app_kernel, dst_storage_kernel):
                kept_existing_kernel = True
            continue
        copy_plan.append((src, dst))

    updated_storage_override = replace_builder and dst_storage_override.is_file()
    if updated_storage_override:
        # svm.rs prefers vol0:/cranos/initrd-storage.cpio over /EFI/cranos/STORAGE.CPO when present.
        copy_plan.append((storage_initrd, dst_storage_override))

    staged_pairs = []
    try:
        for src, dst in copy_plan:
            staged_pairs.append((_stage_copy(src, dst), dst))
        if merged_cfg is not None and merged_cfg != existing_cfg:
            staged_pairs.append((_stage_text(merged_cfg, dst_catalog), dst_catalog))
        _publish_staged(staged_pairs)
    except BaseException:
        for staged, _ in staged_pairs:
            try:
                if staged.exists():
                    staged.unlink()
            except OSError:
                pass
        raise

    return {
        "kernel_release": report.kernel_release,
        "builder_release": report.builder_release,
        "has_venus": report.has_venus,
        "kept_existing_builder": False,
        "kept_existing_kernel": kept_existing_kernel,
        "updated_storage_initrd_override": updated_storage_override,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    for name in ("validate", "preflight", "install"):
        p = sub.add_parser(name)
        p.add_argument("--pkgbuilder", type=Path, required=True)
        p.add_argument("--guest-kernel", type=Path, required=True)
        p.add_argument("--app-initrd", type=Path, required=True)
        p.add_argument("--storage-initrd", type=Path, required=True)
        if name in ("preflight", "install"):
            p.add_argument("--cranos-dir", type=Path, required=True)
            p.add_argument("--replace-builder", action="store_true")
        if name == "install":
            p.add_argument("--esp-dir", type=Path, required=True)

    args = ap.parse_args(argv)
    try:
        if args.cmd == "validate":
            rep = validate_media_builder(
                args.pkgbuilder, args.guest_kernel, args.app_initrd, args.storage_initrd
            )
            print(
                f"[media-builder] OK krel={rep.kernel_release} venus={rep.has_venus} "
                f"markers={','.join(rep.markers)}"
            )
        elif args.cmd == "preflight":
            rep = preflight_builder_install(
                builder_img=args.pkgbuilder,
                guest_kernel=args.guest_kernel,
                app_initrd=args.app_initrd,
                storage_initrd=args.storage_initrd,
                cranos_dir=args.cranos_dir,
                replace_builder=args.replace_builder,
            )
            print(f"[media-builder] Preflight OK krel={rep.kernel_release} venus={rep.has_venus}")
            if loses_venus(rep, args.cranos_dir, replace_builder=args.replace_builder):
                print(
                    "warning: the installed pkgbuilder.img has the Venus driver and the new one has none. "
                    "New programs will get no graphics card. Build the new one with build_pkgbuilder.py --venus DIR.",
                    file=sys.stderr,
                )
        else:
            res = install_builder_media(
                builder_img=args.pkgbuilder,
                guest_kernel=args.guest_kernel,
                app_initrd=args.app_initrd,
                storage_initrd=args.storage_initrd,
                esp_dir=args.esp_dir,
                cranos_dir=args.cranos_dir,
                replace_builder=args.replace_builder,
            )
            print(
                f"[media-builder] Installed krel={res['kernel_release']} "
                f"kept_builder={res['kept_existing_builder']} kept_kernel={res['kept_existing_kernel']}"
            )
    except ValueError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
