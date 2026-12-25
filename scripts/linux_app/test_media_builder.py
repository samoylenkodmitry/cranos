#!/usr/bin/env python3
"""Tests for build-time pkgbuilder.img verification, ISO checks, and clean/upgrade staging."""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import struct
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
SCRIPTS = HERE.parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

import make_iso
import media_builder


def make_synthetic_bzimage(path: Path, release: str) -> Path:
    """Create a minimal valid x86_64 Linux bzImage header carrying `release`."""
    buf = bytearray(0x1000)
    buf[0x1F1] = 4  # setup_sects
    buf[0x202:0x206] = b"HdrS"
    version_off = 0x100  # -> 0x300 in file
    struct.pack_into("<H", buf, 0x20E, version_off)
    ver = f"{release} (builder@cranos) #1 SMP PREEMPT_DYNAMIC\x00".encode("ascii")
    buf[0x200 + version_off : 0x200 + version_off + len(ver)] = ver
    path.write_bytes(buf)
    return path


def make_synthetic_ext4(path: Path, files: dict[str, bytes]) -> Path:
    """Create a minimal valid ext4 filesystem image (4 KiB blocks, extents) without external tools.

    Supports flat root files and one-level subdirectories (e.g. `prebuilt/tun.ko` or `venus/icd`).
    """
    blk = 4096
    # Layout:
    # blk 0: boot + superblock at offset 1024
    # blk 1: group descriptor table (group 0)
    # blk 2..5: inode table (inodes 1..64, 256 bytes each -> 16 inodes/block)
    # blk 6+: data blocks
    total_blocks = 64
    img = bytearray(total_blocks * blk)

    # Superblock at offset 1024
    sb = 1024
    struct.pack_into("<I", img, sb + 0x00, 64)  # s_inodes_count
    struct.pack_into("<I", img, sb + 0x04, total_blocks)  # s_blocks_count_lo
    struct.pack_into("<I", img, sb + 0x18, 2)  # s_log_block_size -> 4096
    struct.pack_into("<I", img, sb + 0x20, total_blocks)  # s_blocks_per_group
    struct.pack_into("<I", img, sb + 0x28, 64)  # s_inodes_per_group
    struct.pack_into("<H", img, sb + 0x38, media_builder.EXT4_MAGIC)
    struct.pack_into("<I", img, sb + 0x4C, 1)  # s_rev_level = dynamic
    struct.pack_into("<H", img, sb + 0x58, 256)  # s_inode_size
    struct.pack_into("<I", img, sb + 0x60, media_builder.EXT4_INCOMPAT_64BIT)
    struct.pack_into("<H", img, sb + 0xFE, 64)  # s_desc_size

    # Group 0 descriptor at blk 1: inode table starts at block 2.
    struct.pack_into("<I", img, blk + 8, 2)

    next_ino = 12
    next_blk = 6

    def write_inode(ino: int, mode: int, data: bytes) -> None:
        nonlocal next_blk
        n_blocks = max(1, (len(data) + blk - 1) // blk)
        start_blk = next_blk
        next_blk += n_blocks
        assert next_blk <= total_blocks, "synthetic ext4 out of blocks"
        img[start_blk * blk : start_blk * blk + len(data)] = data

        off = 2 * blk + (ino - 1) * 256
        struct.pack_into("<H", img, off + 0, mode)
        struct.pack_into("<I", img, off + 4, len(data))
        struct.pack_into("<I", img, off + 32, media_builder.EXT4_EXTENTS_FL)
        # Extent header (depth 0, 1 entry) + 1 extent leaf
        struct.pack_into("<HHHH", img, off + 40, media_builder.EXT4_EXTENT_MAGIC, 1, 4, 0)
        struct.pack_into("<IHHI", img, off + 52, 0, n_blocks, 0, start_blk)

    def encode_dir(entries: list[tuple[int, str, int]]) -> bytes:
        out = bytearray()
        for idx, (ino, name, ftype) in enumerate(entries):
            nb = name.encode("utf-8")
            rec_len = ((8 + len(nb) + 3) // 4) * 4
            if idx == len(entries) - 1:
                rec_len = blk - len(out)
            out.extend(struct.pack("<IHBB", ino, rec_len, len(nb), ftype))
            out.extend(nb)
            out.extend(b"\x00" * (rec_len - 8 - len(nb)))
        return bytes(out)

    root_entries: list[tuple[int, str, int]] = [(2, ".", 2), (2, "..", 2)]
    subdirs: dict[str, list[tuple[str, bytes]]] = {}
    for rel, content in files.items():
        parts = [p for p in rel.strip("/").split("/") if p]
        if len(parts) == 1:
            ino = next_ino
            next_ino += 1
            write_inode(ino, 0o100644, content)
            root_entries.append((ino, parts[0], 1))
        elif len(parts) == 2:
            subdirs.setdefault(parts[0], []).append((parts[1], content))
        else:
            raise ValueError(f"unsupported depth: {rel}")

    for dirname, children in subdirs.items():
        dir_ino = next_ino
        next_ino += 1
        d_entries: list[tuple[int, str, int]] = [(dir_ino, ".", 2), (2, "..", 2)]
        for cname, cdata in children:
            c_ino = next_ino
            next_ino += 1
            write_inode(c_ino, 0o100644, cdata)
            d_entries.append((c_ino, cname, 1))
        write_inode(dir_ino, 0o040755, encode_dir(d_entries))
        root_entries.append((dir_ino, dirname, 2))

    write_inode(2, 0o040755, encode_dir(root_entries))
    path.write_bytes(img)
    return path


class MediaBuilderTests(unittest.TestCase):
    def setUp(self) -> None:
        self.td = tempfile.TemporaryDirectory(prefix="cranos-media-builder-")
        self.addCleanup(self.td.cleanup)
        self.tmp = Path(self.td.name)

    def _assets(
        self,
        *,
        kernel_krel: str = "6.18.65-1-lts",
        builder_files: dict[str, bytes] | None = None,
        name: str = "a",
    ) -> tuple[Path, Path, Path, Path]:
        sub = self.tmp / name
        sub.mkdir(parents=True, exist_ok=True)
        if builder_files is None:
            builder_files = {
                "cran-krel-v1": f"{kernel_krel}\n".encode("ascii"),
                "cran-install-names-v1": b"1\n",
                "cran-install-list-v1": b"1\n",
                "cran-install-aur-v1": b"1\n",
                "venus/icd.json": b"{}\n",
            }
        builder = make_synthetic_ext4(sub / "pkgbuilder.img", builder_files)
        kernel = make_synthetic_bzimage(sub / "vmlinuz", kernel_krel)
        app_initrd = sub / "CRANOSBL.CPO"
        storage_initrd = sub / "STORAGE.CPO"
        app_initrd.write_bytes(b"app-initrd")
        storage_initrd.write_bytes(b"storage-initrd")
        return builder, kernel, app_initrd, storage_initrd

    def test_build_pkgbuilder_writes_krel_marker(self) -> None:
        text = (HERE / "build_pkgbuilder.py").read_text(encoding="utf-8")
        self.assertIn(f'img.write("{media_builder.KREL_MARKER}"', text)

    def test_bzimage_krel_extraction_and_errors(self) -> None:
        good = make_synthetic_bzimage(self.tmp / "vmlinuz-ok", "6.18.65-1-lts")
        self.assertEqual(media_builder.read_bzimage_krel(good), "6.18.65-1-lts")

        bad_magic = self.tmp / "bad-magic"
        bad_magic.write_bytes(b"\x00" * 0x1000)
        with self.assertRaisesRegex(ValueError, "HdrS"):
            media_builder.read_bzimage_krel(bad_magic)

    def test_validate_matched_mismatched_vermagic_and_missing_prerequisites(self) -> None:
        builder, kernel, app_initrd, storage_initrd = self._assets(name="match")
        rep = media_builder.validate_media_builder(builder, kernel, app_initrd, storage_initrd)
        self.assertEqual(rep.kernel_release, "6.18.65-1-lts")
        self.assertEqual(rep.builder_release, "6.18.65-1-lts")
        self.assertTrue(rep.has_venus)

        # Negative control: mismatched kernel release must fail at build time.
        other_kernel = make_synthetic_bzimage(self.tmp / "vmlinuz-other", "6.19.1-1-lts")
        with self.assertRaisesRegex(ValueError, "does not match guest kernel.*--krel 6.19.1-1-lts"):
            media_builder.validate_media_builder(builder, other_kernel, app_initrd, storage_initrd)

        # Fallback to module vermagic= when /cran-krel-v1 is absent.
        vermagic_files = {
            "cran-install-names-v1": b"1\n",
            "cran-install-list-v1": b"1\n",
            "cran-install-aur-v1": b"1\n",
            "prebuilt/tun.ko": b"\x7fELF\x00vermagic=6.18.65-1-lts SMP preempt mod_unload \x00",
        }
        vb, vk, va, vs = self._assets(builder_files=vermagic_files, name="vermagic")
        rep2 = media_builder.validate_media_builder(vb, vk, va, vs)
        self.assertEqual(rep2.builder_release, "6.18.65-1-lts")
        self.assertFalse(rep2.has_venus)

        # Missing required initrd fails cleanly.
        with self.assertRaisesRegex(ValueError, "STORAGE.CPO"):
            media_builder.validate_media_builder(builder, kernel, app_initrd, self.tmp / "absent.cpo")

        # Missing required capability marker fails cleanly.
        no_aur = {
            "cran-krel-v1": b"6.18.65-1-lts\n",
            "cran-install-names-v1": b"1\n",
            "cran-install-list-v1": b"1\n",
        }
        nb, nk, na, ns = self._assets(builder_files=no_aur, name="no-aur")
        with self.assertRaisesRegex(ValueError, "cran-install-aur-v1"):
            media_builder.validate_media_builder(nb, nk, na, ns)

    def test_real_mkfs_ext4_validation_when_available(self) -> None:
        if shutil.which("mkfs.ext4") is None and not os.environ.get("CI"):
            self.skipTest("mkfs.ext4 not installed")
        root = self.tmp / "real-tree"
        (root / "venus").mkdir(parents=True)
        for name in media_builder.REQUIRED_MARKERS:
            (root / name).write_text("1\n", encoding="utf-8")
        (root / media_builder.KREL_MARKER).write_text("6.18.65-1-lts\n", encoding="utf-8")
        disk = self.tmp / "real-pkgbuilder.img"
        subprocess.run(["truncate", "-s", "4M", str(disk)], check=True)
        subprocess.run(["mkfs.ext4", "-q", "-F", "-m", "0", "-d", str(root), str(disk)], check=True)

        kernel = make_synthetic_bzimage(self.tmp / "real-vmlinuz", "6.18.65-1-lts")
        app_i = self.tmp / "real-app.cpo"
        st_i = self.tmp / "real-storage.cpo"
        app_i.write_bytes(b"app")
        st_i.write_bytes(b"st")

        rep = media_builder.validate_media_builder(disk, kernel, app_i, st_i)
        self.assertEqual(rep.builder_release, "6.18.65-1-lts")
        self.assertTrue(rep.has_venus)

        # Real mkfs.ext4 image without cran-krel-v1 falls back to prebuilt/tun.ko vermagic=.
        root2 = self.tmp / "real-tree-vermagic"
        (root2 / "prebuilt").mkdir(parents=True)
        for name in media_builder.REQUIRED_MARKERS:
            (root2 / name).write_text("1\n", encoding="utf-8")
        (root2 / "prebuilt" / "tun.ko").write_bytes(
            b"\x7fELF\x00vermagic=6.18.65-1-lts SMP preempt mod_unload \x00"
        )
        disk2 = self.tmp / "real-pkgbuilder-vm.img"
        subprocess.run(["truncate", "-s", "4M", str(disk2)], check=True)
        subprocess.run(["mkfs.ext4", "-q", "-F", "-m", "0", "-d", str(root2), str(disk2)], check=True)
        rep2 = media_builder.validate_media_builder(disk2, kernel, app_i, st_i)
        self.assertEqual(rep2.builder_release, "6.18.65-1-lts")
        self.assertFalse(rep2.has_venus)

    def test_clean_install_and_no_catalog_row_without_builder(self) -> None:
        self.assertIsNone(media_builder.merge_pkgbuilder_catalog(None, include_builder=False))
        existing = "desktop notes Notes\n"
        self.assertEqual(media_builder.merge_pkgbuilder_catalog(existing, include_builder=False), existing)

        builder, kernel, app_initrd, storage_initrd = self._assets(name="clean")
        esp = self.tmp / "clean-esp"
        cranos = self.tmp / "clean-cranos"
        # The password of the lock screen and the keys for the saved memory of programs.
        secret = {name: name.encode() for name in ("LOCK.KEY", "LOCK.BAK", "STORE.KEY", "STORE.BAK")}
        esp.mkdir()
        for name, content in secret.items():
            (esp / name).write_bytes(content)
        res = media_builder.install_builder_media(
            builder_img=builder,
            guest_kernel=kernel,
            app_initrd=app_initrd,
            storage_initrd=storage_initrd,
            esp_dir=esp,
            cranos_dir=cranos,
        )
        self.assertFalse(res["kept_existing_builder"])
        self.assertFalse(res["kept_existing_kernel"])
        self.assertEqual((cranos / "pkgbuilder.img").read_bytes(), builder.read_bytes())
        self.assertEqual((cranos / "vmlinuz-cranos-app").read_bytes(), kernel.read_bytes())
        self.assertEqual((cranos / "vmlinuz-cranos-storage").read_bytes(), kernel.read_bytes())
        self.assertEqual((esp / "CRANOSBL.CPO").read_bytes(), b"app-initrd")
        self.assertEqual((esp / "STORAGE.CPO").read_bytes(), b"storage-initrd")
        self.assertEqual((esp / "LINUX.CFG").read_text(encoding="utf-8"), media_builder.BUILDER_CATALOG_ROW)
        for name, content in secret.items():
            self.assertEqual((esp / name).read_bytes(), content)

    def test_upgrade_preserves_existing_builder_catalog_homes_and_matching_kernel(self) -> None:
        old_builder, old_kernel, old_app, old_st = self._assets(kernel_krel="6.18.60-1-lts", name="old")
        new_builder, new_kernel, new_app, new_st = self._assets(kernel_krel="6.18.65-1-lts", name="new")
        new_app.write_bytes(b"new-app-initrd")
        new_st.write_bytes(b"new-storage-initrd")

        esp = self.tmp / "upg-esp"
        cranos = self.tmp / "upg-cranos"
        esp.mkdir()
        (cranos / "homes" / "keepassxc").mkdir(parents=True)
        vault = cranos / "homes" / "keepassxc" / "vault.kdbx"
        vault.write_bytes(b"secret-user-vault")
        shutil.copy2(old_builder, cranos / "pkgbuilder.img")
        shutil.copy2(old_kernel, cranos / "vmlinuz-cranos-app")
        shutil.copy2(old_kernel, cranos / "vmlinuz-cranos-storage")
        shutil.copy2(old_app, esp / "CRANOSBL.CPO")
        shutil.copy2(old_st, esp / "STORAGE.CPO")
        (cranos / "initrd-storage.cpio").write_bytes(b"old-storage-override")
        custom_cfg = "desktop chrome+web+render=venus Chrome\n"
        (esp / "LINUX.CFG").write_text(custom_cfg, encoding="utf-8")

        # Upgrade without --replace-builder preserves the COMPLETE existing set (builder, kernels,
        # CRANOSBL.CPO, STORAGE.CPO, initrd-storage.cpio override, catalog, homes) and reports the
        # actual preserved kernel release (6.18.60-1-lts), not the incoming 6.18.65-1-lts.
        res = media_builder.install_builder_media(
            builder_img=new_builder,
            guest_kernel=new_kernel,
            app_initrd=new_app,
            storage_initrd=new_st,
            esp_dir=esp,
            cranos_dir=cranos,
        )
        self.assertTrue(res["kept_existing_builder"])
        self.assertTrue(res["kept_existing_kernel"])
        self.assertFalse(res["updated_storage_initrd_override"])
        self.assertEqual(res["kernel_release"], "6.18.60-1-lts")
        self.assertEqual(res["builder_release"], "6.18.60-1-lts")
        self.assertEqual((cranos / "pkgbuilder.img").read_bytes(), old_builder.read_bytes())
        self.assertEqual((cranos / "vmlinuz-cranos-app").read_bytes(), old_kernel.read_bytes())
        self.assertEqual((cranos / "vmlinuz-cranos-storage").read_bytes(), old_kernel.read_bytes())
        self.assertEqual((esp / "CRANOSBL.CPO").read_bytes(), old_app.read_bytes())
        self.assertEqual((esp / "STORAGE.CPO").read_bytes(), old_st.read_bytes())
        self.assertEqual((cranos / "initrd-storage.cpio").read_bytes(), b"old-storage-override")
        self.assertEqual(vault.read_bytes(), b"secret-user-vault")
        cfg_after = (esp / "LINUX.CFG").read_text(encoding="utf-8")
        self.assertEqual(cfg_after, custom_cfg + media_builder.BUILDER_CATALOG_ROW)

        # Running a second time does not duplicate the pkgbuilder row.
        media_builder.install_builder_media(
            builder_img=new_builder,
            guest_kernel=new_kernel,
            app_initrd=new_app,
            storage_initrd=new_st,
            esp_dir=esp,
            cranos_dir=cranos,
        )
        self.assertEqual((esp / "LINUX.CFG").read_text(encoding="utf-8"), cfg_after)

        # Injected partial-copy failure (writes 7 bytes to the staging file then raises ENOSPC)
        # MUST leave every live file untouched AND unlink the partial .cranos-stage file.
        orig_copy2 = media_builder.shutil.copy2
        calls = {"n": 0}

        def failing_copy2(src, dst, *a, **kw):
            calls["n"] += 1
            if calls["n"] == 2:
                Path(dst).write_bytes(b"partial")
                raise OSError("injected ENOSPC on kernel stage copy")
            return orig_copy2(src, dst, *a, **kw)

        media_builder.shutil.copy2 = failing_copy2
        try:
            with self.assertRaisesRegex(OSError, "injected ENOSPC"):
                media_builder.install_builder_media(
                    builder_img=new_builder,
                    guest_kernel=new_kernel,
                    app_initrd=new_app,
                    storage_initrd=new_st,
                    esp_dir=esp,
                    cranos_dir=cranos,
                    replace_builder=True,
                )
        finally:
            media_builder.shutil.copy2 = orig_copy2

        self.assertEqual((cranos / "pkgbuilder.img").read_bytes(), old_builder.read_bytes())
        self.assertEqual((cranos / "vmlinuz-cranos-app").read_bytes(), old_kernel.read_bytes())
        self.assertEqual((esp / "CRANOSBL.CPO").read_bytes(), old_app.read_bytes())
        self.assertEqual((esp / "STORAGE.CPO").read_bytes(), old_st.read_bytes())
        self.assertEqual((cranos / "initrd-storage.cpio").read_bytes(), b"old-storage-override")
        self.assertEqual([p.name for p in cranos.iterdir() if ".cranos-" in p.name], [])
        self.assertEqual([p.name for p in esp.iterdir() if ".cranos-" in p.name], [])

        # Injected publish rename failure mid-swap MUST roll back every already-swapped live file.
        orig_replace = media_builder.os.replace
        rep_calls = {"n": 0}

        def failing_replace(src, dst):
            rep_calls["n"] += 1
            # Fail on the 4th replace (after pkgbuilder.img backup + promote + kernel backup).
            if rep_calls["n"] == 4:
                raise OSError("injected publish rename failure")
            return orig_replace(src, dst)

        media_builder.os.replace = failing_replace
        try:
            with self.assertRaisesRegex(OSError, "injected publish rename failure"):
                media_builder.install_builder_media(
                    builder_img=new_builder,
                    guest_kernel=new_kernel,
                    app_initrd=new_app,
                    storage_initrd=new_st,
                    esp_dir=esp,
                    cranos_dir=cranos,
                    replace_builder=True,
                )
        finally:
            media_builder.os.replace = orig_replace

        self.assertEqual((cranos / "pkgbuilder.img").read_bytes(), old_builder.read_bytes())
        self.assertEqual((cranos / "vmlinuz-cranos-app").read_bytes(), old_kernel.read_bytes())
        self.assertEqual((esp / "CRANOSBL.CPO").read_bytes(), old_app.read_bytes())
        self.assertEqual((esp / "STORAGE.CPO").read_bytes(), old_st.read_bytes())
        self.assertEqual((cranos / "initrd-storage.cpio").read_bytes(), b"old-storage-override")
        self.assertEqual([p.name for p in cranos.iterdir() if ".cranos-" in p.name], [])
        self.assertEqual([p.name for p in esp.iterdir() if ".cranos-" in p.name], [])

        # Explicit replace_builder=True succeeds atomically, updating builder, kernels, initrds,
        # and the existing initrd-storage.cpio override while preserving catalog and homes.
        res2 = media_builder.install_builder_media(
            builder_img=new_builder,
            guest_kernel=new_kernel,
            app_initrd=new_app,
            storage_initrd=new_st,
            esp_dir=esp,
            cranos_dir=cranos,
            replace_builder=True,
        )
        self.assertFalse(res2["kept_existing_builder"])
        self.assertFalse(res2["kept_existing_kernel"])
        self.assertTrue(res2["updated_storage_initrd_override"])
        self.assertEqual(res2["kernel_release"], "6.18.65-1-lts")
        self.assertEqual((cranos / "pkgbuilder.img").read_bytes(), new_builder.read_bytes())
        self.assertEqual((cranos / "vmlinuz-cranos-app").read_bytes(), new_kernel.read_bytes())
        self.assertEqual((cranos / "vmlinuz-cranos-storage").read_bytes(), new_kernel.read_bytes())
        self.assertEqual((esp / "CRANOSBL.CPO").read_bytes(), b"new-app-initrd")
        self.assertEqual((esp / "STORAGE.CPO").read_bytes(), b"new-storage-initrd")
        self.assertEqual((cranos / "initrd-storage.cpio").read_bytes(), b"new-storage-initrd")
        self.assertEqual(vault.read_bytes(), b"secret-user-vault")
        self.assertEqual((esp / "LINUX.CFG").read_text(encoding="utf-8"), cfg_after)
        self.assertEqual([p.name for p in cranos.iterdir() if ".cranos-" in p.name], [])
        self.assertEqual([p.name for p in esp.iterdir() if ".cranos-" in p.name], [])

    def test_first_builder_install_stops_on_incompatible_existing_kernel_and_preserves_apps(self) -> None:
        _old_builder, old_kernel, old_app, old_st = self._assets(kernel_krel="6.18.60-1-lts", name="first-old")
        new_builder, new_kernel, new_app, new_st = self._assets(kernel_krel="6.18.65-1-lts", name="first-new")
        new_app.write_bytes(b"new-app-initrd")
        new_st.write_bytes(b"new-storage-initrd")

        esp = self.tmp / "first-esp"
        cranos = self.tmp / "first-cranos"
        esp.mkdir()
        cranos.mkdir()
        shutil.copy2(old_kernel, cranos / "vmlinuz-cranos-app")
        shutil.copy2(old_kernel, cranos / "vmlinuz-cranos-storage")
        shutil.copy2(old_app, esp / "CRANOSBL.CPO")
        shutil.copy2(old_st, esp / "STORAGE.CPO")
        app_cfg = "desktop firefox+web Firefox\n"
        (esp / "LINUX.CFG").write_text(app_cfg, encoding="utf-8")

        # Without --replace-builder, an incompatible existing guest kernel stops BEFORE any write.
        with self.assertRaisesRegex(ValueError, "Existing guest kernel.*6.18.60-1-lts.*--replace-builder"):
            media_builder.install_builder_media(
                builder_img=new_builder,
                guest_kernel=new_kernel,
                app_initrd=new_app,
                storage_initrd=new_st,
                esp_dir=esp,
                cranos_dir=cranos,
            )
        self.assertFalse((cranos / "pkgbuilder.img").exists())
        self.assertEqual((cranos / "vmlinuz-cranos-app").read_bytes(), old_kernel.read_bytes())
        self.assertEqual((cranos / "vmlinuz-cranos-storage").read_bytes(), old_kernel.read_bytes())
        self.assertEqual((esp / "CRANOSBL.CPO").read_bytes(), old_app.read_bytes())
        self.assertEqual((esp / "STORAGE.CPO").read_bytes(), old_st.read_bytes())
        self.assertEqual((esp / "LINUX.CFG").read_text(encoding="utf-8"), app_cfg)

        # A matching 6.18.60 builder succeeds without overwriting the existing kernels, initrds, or app row.
        res = media_builder.install_builder_media(
            builder_img=_old_builder,
            guest_kernel=old_kernel,
            app_initrd=new_app,
            storage_initrd=new_st,
            esp_dir=esp,
            cranos_dir=cranos,
        )
        self.assertFalse(res["kept_existing_builder"])
        self.assertTrue(res["kept_existing_kernel"])
        self.assertEqual((cranos / "pkgbuilder.img").read_bytes(), _old_builder.read_bytes())
        self.assertEqual((esp / "CRANOSBL.CPO").read_bytes(), old_app.read_bytes())
        self.assertEqual((esp / "STORAGE.CPO").read_bytes(), old_st.read_bytes())
        self.assertEqual((esp / "LINUX.CFG").read_text(encoding="utf-8"), app_cfg + media_builder.BUILDER_CATALOG_ROW)

    def test_a_new_builder_without_the_venus_driver_warns(self) -> None:
        with_venus, kernel, app_initrd, storage_initrd = self._assets(name="with-venus")
        files = {name: b"1\n" for name in media_builder.REQUIRED_MARKERS}
        without, *_ = self._assets(name="without-venus", builder_files={"cran-krel-v1": b"6.18.65-1-lts\n", **files})
        for installed, new, replace, warns in (
            (with_venus, without, True, True),
            (with_venus, without, False, False),  # The old builder stays.
            (with_venus, with_venus, True, False),
            (without, without, True, False),
            (None, without, True, False),
        ):
            with self.subTest(installed=installed, new=new, replace=replace):
                cranos = Path(tempfile.mkdtemp(dir=self.tmp))
                if installed:
                    shutil.copy2(installed, cranos / "pkgbuilder.img")
                command = [
                    sys.executable, HERE / "media_builder.py", "preflight", "--pkgbuilder", new,
                    "--guest-kernel", kernel, "--app-initrd", app_initrd, "--storage-initrd", storage_initrd,
                    "--cranos-dir", cranos, *(["--replace-builder"] if replace else []),
                ]
                done = subprocess.run(command, capture_output=True, text=True, check=True)
                self.assertEqual("get no graphics card" in done.stderr, warns, done.stderr)

    def test_install_samarch_preflights_builder_before_writing_efi(self) -> None:
        text = (SCRIPTS / "install-samarch-uefi.sh").read_text(encoding="utf-8")
        preflight_pos = text.index("media_builder.py\" preflight")
        efi_install_pos = text.index('install -m 0644 "$EFI_SRC" "$EFI_DST"')
        self.assertLess(preflight_pos, efi_install_pos)

    def test_make_iso_rejects_mismatched_krel_and_missing_initrds(self) -> None:
        builder, _kernel, app_initrd, storage_initrd = self._assets(kernel_krel="6.18.65-1-lts", name="iso")
        wrong_kernel = make_synthetic_bzimage(self.tmp / "wrong-vmlinuz", "6.19.0-1-lts")
        fake_efi = self.tmp / "cranos.efi"
        fake_efi.write_bytes(b"MZ" + b"\x00" * 1024)
        out_iso = self.tmp / "out.iso"

        # 1. Missing --guest-kernel fails before xorriso.
        r1 = subprocess.run(
            [sys.executable, str(SCRIPTS / "make_iso.py"), str(fake_efi), str(out_iso),
             "--pkgbuilder", str(builder), "--esp-file", str(app_initrd), "--esp-file", str(storage_initrd)],
            capture_output=True, text=True, check=False,
        )
        self.assertNotEqual(r1.returncode, 0)
        self.assertIn("--guest-kernel", r1.stderr)

        # 2. Missing STORAGE.CPO fails before xorriso.
        r2 = subprocess.run(
            [sys.executable, str(SCRIPTS / "make_iso.py"), str(fake_efi), str(out_iso),
             "--pkgbuilder", str(builder), "--guest-kernel", str(wrong_kernel),
             "--esp-file", str(app_initrd)],
            capture_output=True, text=True, check=False,
        )
        self.assertNotEqual(r2.returncode, 0)
        self.assertIn("STORAGE.CPO", r2.stderr)

        # 3. Mismatched kernel release fails before xorriso.
        r3 = subprocess.run(
            [sys.executable, str(SCRIPTS / "make_iso.py"), str(fake_efi), str(out_iso),
             "--pkgbuilder", str(builder), "--guest-kernel", str(wrong_kernel),
             "--esp-file", str(app_initrd), "--esp-file", str(storage_initrd)],
            capture_output=True, text=True, check=False,
        )
        self.assertNotEqual(r3.returncode, 0)
        self.assertIn("does not match guest kernel", r3.stderr)

    def test_make_iso_keeps_live_esp_catalog_clean_and_validates_install_bundle(self) -> None:
        builder, kernel, app_initrd, storage_initrd = self._assets(kernel_krel="6.18.65-1-lts", name="iso-pos")
        custom_cfg = self.tmp / "LINUX.CFG"
        custom_cfg.write_text("desktop chrome+web Chrome\n", encoding="utf-8")
        extra_esp = [
            ("CRANOSBL.CPO", str(app_initrd)),
            ("STORAGE.CPO", str(storage_initrd)),
            ("LINUX.CFG", str(custom_cfg)),
        ]
        esp_by_name = {n: Path(p) for n, p in extra_esp}

        # Live ISO boot partition keeps LINUX.CFG free of dangling pkgbuilder rows because
        # ISO-carried /cranos/pkgbuilder.img is an install-media bundle for ext4 targets.
        no_builder_entries = make_iso.prepare_esp_entries(extra_esp, esp_by_name, None, self.tmp / "t1")
        self.assertEqual(
            Path(dict(no_builder_entries)["LINUX.CFG"]).read_text(encoding="utf-8"),
            "desktop chrome+web Chrome\n",
        )
        report = make_iso.resolve_iso_builder(builder, kernel, esp_by_name)
        self.assertIsNotNone(report)
        self.assertEqual(report.kernel_release, "6.18.65-1-lts")
        t2 = self.tmp / "t2"
        t2.mkdir()
        with_builder_entries = make_iso.prepare_esp_entries(extra_esp, esp_by_name, report, t2)
        self.assertEqual(
            Path(dict(with_builder_entries)["LINUX.CFG"]).read_text(encoding="utf-8"),
            "desktop chrome+web Chrome\n",
        )


if __name__ == "__main__":
    unittest.main()
