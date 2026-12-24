#!/usr/bin/env python3
"""Verify v2 base-template CoW-fork restore for mounted containers and shared zygote groups.

Exercises on real nested AMD SVM (`--cpus 4`) + real `storage-service` + real ext4:
1. Cold-start control (`GroupA1` before warming `base:btst`): records presented time and
   visible app-pixel time (`#20d060` painted on `/screen.bmp?scale=4`) with no base restore.
2. Warms `base:btst` (v2 cookie, 2048 B) via `POST /vm/warm_base`.
3. Restores two distinct fresh shared groups from ONE `base:btst` with different saved homes
   and different mount aliases:
   - `group_a` (`home=dir:/vol0/homes/ga`, `mount=alpha=/vol0/alpha:ro`) + warm sibling `GroupA2`
   - `group_b` (`home=dir:/vol0/homes/gb`, `mount=beta=/vol0/beta:rw`, verifies real ext4 write)
   Verifies `restored from 'base:btst'`, exact `fork_us`, visible app-pixel time, `~/Host/<alias>`
   symlinks + GTK/Qt bookmarks, `CRANOS_SHARE_GROUP`, and zero cross-group leakage.
4. Restores a dedicated mounted container (`DedMounted`, `mount=alpha=/vol0/alpha:ro`) from
   `base:btst` and verifies visible app-pixel time + mount/bookmark visibility.
5. Cancels a fresh mounted shared-group launch (`group_c`) mid-flight, waits for RAM release,
   and retries cleanly from `base:btst`.
6. Older v1 image (`btst_v1`, 1024 B v1 cookie):
   - Unmounted, unshared `V1Plain` still restores from `base:btst_v1` (backwards compatibility).
   - Mounted `V1Mount` and shared-group `V1Group` fail closed to cold boot (no `base:btst_v1`
     restore) while still delivering `/host/alpha/a.txt` and `CRANOS_SHARE_GROUP=gv1`.
"""
from __future__ import annotations

import argparse
import os
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import time
import uuid
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(SCRIPTS / "linux_app"))

from cranos_ctl import CranosClient
from linux_guest import live_bytes, start_entry, surfaces
from make_usb_image import build_image
from test_ext4_boot import SECTOR, build_minimal_ntfs_partition
from test_pooled_vfs_boot import (
    NET_CFG,
    build_initrd,
    build_storage_initrd,
    start_qemu,
    vfs,
    wait_app_released,
    wait_storage_ready,
)
from test_rust_app import Desktop
import build as linux_build

COLOR_GA = (0x20, 0xD0, 0x60)
COLOR_GA2 = (0x20, 0xE0, 0xE0)
COLOR_GB = (0x20, 0x90, 0xF0)
COLOR_DED = (0xF0, 0xA0, 0x20)
COLOR_GC = (0xE0, 0x40, 0xC0)
COLOR_V1 = (0xD0, 0xE0, 0x40)


def compile_v1_snap_wait(out_bin: Path, tmp: Path) -> None:
    """Compile a legacy 1024-byte v1 `cranos_snap_wait` helper for fail-closed control."""
    src = (SCRIPTS / "linux_app/cranos_snap_wait.c").read_text(encoding="utf-8")
    src_v1 = src.replace(
        "#define SNAPSHOT_COOKIE_VERSION 2U",
        "#define SNAPSHOT_COOKIE_VERSION 1U",
        1,
    )
    src_v1 = src_v1.replace(
        "    char     launch_mounts[SNAPSHOT_COOKIE_MOUNTS_LEN];     /* offsets 1024..1536 (v2) */\n"
        "    char     launch_share_group[SNAPSHOT_COOKIE_SHORT_LEN]; /* offsets 1536..1600 (v2) */\n"
        "    uint8_t  reserved[SNAPSHOT_COOKIE_RESERVED_LEN];        /* offsets 1600..2048 (v2) */\n",
        "",
        1,
    )
    src_v1 = src_v1.replace(
        '_Static_assert(offsetof(struct cranos_snap_cookie, launch_mounts) == 1024, "v1 prefix must stay 1024B");\n'
        '_Static_assert(offsetof(struct cranos_snap_cookie, launch_share_group) == 1536, "share_group offset mismatch");\n'
        '_Static_assert(sizeof(struct cranos_snap_cookie) == 2048, "cookie v2 layout must match Rust");',
        '_Static_assert(sizeof(struct cranos_snap_cookie) == 1024, "legacy v1 cookie must be 1024B");',
        1,
    )
    src_v1 = src_v1.replace(
        '    if (c->version >= 2U) {\n'
        '        if (c->launch_mounts[0] != \'\\0\') {\n'
        '            setenv("CRANOS_MOUNTS", c->launch_mounts, 1);\n'
        '        }\n'
        '        if (c->launch_share_group[0] != \'\\0\') {\n'
        '            setenv("CRANOS_SHARE_GROUP", c->launch_share_group, 1);\n'
        '        }\n'
        '    }',
        "",
        1,
    )
    src_v1 = src_v1.replace(
        '             (cookie->version >= 2U && cookie->launch_mounts[0]) ? cookie->launch_mounts : "-",\n'
        '             (cookie->version >= 2U && cookie->launch_share_group[0]) ? cookie->launch_share_group : "-",',
        '             "-", "-",',
        1,
    )
    src_v1 = src_v1.replace(
        '/* Image.base() writes etc/cran-wait-socket-v1 only when this marker is present in the binary. */\n'
        '__attribute__((used)) static const char WAIT_SOCKET_MARKER[] = "cran-wait-socket-v1";',
        "",
        1,
    )
    src_v1 = src_v1.replace(
        '        } else if (strcmp(argv[cmd_idx], "--wait-socket") == 0) {\n'
        '            wait_socket = 1;\n'
        '            cmd_idx++;\n'
        '            break;\n',
        "",
        1,
    )
    src_v1 = src_v1.replace(
        "    if (wait_socket) {\n"
        "        return run_wait_socket(argc, argv, cmd_idx);\n"
        "    }\n",
        "    (void)wait_socket; (void)run_wait_socket;\n",
        1,
    )
    src_v1 = src_v1.replace(
        '    if (access("/mnt/cranos_init", X_OK) == 0 && access("/mnt/etc/cran-init-v1", F_OK) == 0) {\n'
        '        execl("/mnt/cranos_init", "/mnt/cranos_init", prog, (char *)NULL);\n'
        '        perror("cranos_snap_wait base exec /mnt/cranos_init");\n'
        '    }\n',
        "",
        1,
    )
    assert "launch_mounts" not in src_v1 and "launch_share_group" not in src_v1, (
        "failed to strip v2 cookie fields for legacy v1 control"
    )
    assert "cran-wait-socket-v1" not in src_v1 and "--wait-socket" not in src_v1, (
        "failed to strip --wait-socket for legacy v1 control"
    )
    assert 'access("/mnt/cranos_init"' not in src_v1, (
        "failed to strip cranos_init exec for legacy v1 control"
    )
    c_path = tmp / "cranos_snap_wait_v1.c"
    c_path.write_text(src_v1, encoding="utf-8")
    subprocess.run(
        ["cc", "-O2", "-Wall", "-Wextra", "-Werror", "-I", str(SCRIPTS / "linux_app"), str(c_path), "-o", str(out_bin)],
        check=True,
    )


def compile_legacy_vfs_ro(out_bin: Path, tmp: Path) -> None:
    """Compile a legacy `vfs_ro` lacking `--daemon` to verify marker-gated fallback."""
    src = (SCRIPTS / "linux_app/vfs_ro.c").read_text(encoding="utf-8")
    src_old = src.replace(
        '/* Image.vfs_ro() writes etc/cran-vfs-daemon-v1 only when this marker is present in the binary. */\n'
        '__attribute__((used)) static const char VFS_DAEMON_MARKER[] = "cran-vfs-daemon-v1";',
        "",
        1,
    )
    src_old = src_old.replace(
        '        } else if (strcmp(argv[i], "--daemon") == 0) {\n'
        '            daemon_mode = 1;\n',
        "",
        1,
    )
    assert "cran-vfs-daemon-v1" not in src_old and 'strcmp(argv[i], "--daemon")' not in src_old, (
        "failed to strip --daemon for legacy vfs_ro control"
    )
    c_path = tmp / "vfs_ro_legacy.c"
    c_path.write_text(src_old, encoding="utf-8")
    subprocess.run(
        ["cc", "-O2", "-Wall", "-Wextra", "-Werror", "-I", str(SCRIPTS / "linux_app"), str(c_path), "-o", str(out_bin)],
        check=True,
    )


def write_xcalc_app(tree: Path, name: str, color_hex: str, geom: str, body: str) -> None:
    script = (
        "#!/bin/bash\nset -euo pipefail\n"
        f"{body}\n"
        f"exec /usr/bin/xcalc -bg '{color_hex}' -xrm '*background: {color_hex}' -geometry {geom}\n"
    )
    path = tree / f"apps/{name}.sh"
    path.write_text(script, encoding="utf-8")
    path.chmod(0o755)
    shutil.copyfile(tree / "apps/calc.x11", tree / f"apps/{name}.x11")


def build_image_variant(out_img: Path, *, legacy_v1: bool) -> None:
    out_img.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="cranos-btst-img-", dir=out_img.parent) as td:
        temp = Path(td)
        tree = temp / "tree"
        img = linux_build.Image(tree)
        img.base(temp)
        img.calculator()

        vfs_bin = temp / "vfs_ro"
        if legacy_v1:
            compile_legacy_vfs_ro(vfs_bin, temp)
        else:
            subprocess.run(
                [
                    "cc", "-O2", "-Wall", "-Wextra", "-Werror",
                    str(SCRIPTS / "linux_app/vfs_ro.c"), "-o", str(vfs_bin),
                ],
                check=True,
            )
        img.binary(vfs_bin, "vfs_ro")
        img.write("etc/cran-vfs-ro-v1", "1\n")
        if not legacy_v1:
            img.write("etc/cran-vfs-daemon-v1", "1\n")
            net_bin = temp / "net"
            subprocess.run(
                [
                    "cc", "-O2", "-Wall", "-Wextra", "-Werror",
                    str(SCRIPTS / "linux_app/net.c"), "-o", str(net_bin),
                ],
                check=True,
            )
            img.binary(net_bin, "net")

        if legacy_v1:
            v1_bin = temp / "cranos_snap_wait_v1"
            compile_v1_snap_wait(v1_bin, temp)
            img.put(v1_bin, "cranos_snap_wait", overwrite=True)
            # The guest must not replace these older programs with the tools of the EFI.
            img.write("etc/cran-own-tools", "1\n")
            for marker in ("etc/cran-wait-socket-v1", "etc/cran-init-v1", "cranos_init"):
                mp = tree / marker
                if mp.exists():
                    mp.unlink()
            xkb_real = tree / "usr/bin/xkbcomp.real"
            if xkb_real.is_file():
                shutil.move(str(xkb_real), str(tree / "usr/bin/xkbcomp"))
            xkb_cache_dir = tree / "etc/xkb-cache"
            if xkb_cache_dir.is_dir():
                shutil.rmtree(xkb_cache_dir)

            write_xcalc_app(
                tree, "app_v1_plain", "#d0e040", "540x580+10+60",
                "true",
            )
            write_xcalc_app(
                tree, "app_v1_mount", "#f0a020", "540x580+10+60",
                'body=$(\n'
                '  printf "alpha=%s\\n" "$(cat /host/alpha/a.txt 2>/dev/null || echo MISSING)"\n'
                '  printf "group=%s\\n" "${CRANOS_SHARE_GROUP:-}"\n'
                '  printf "zone=%(%Z%z)T\\n" -1\n'
                '  printf "init_mode=%s\\n" "$(cat /tmp/cranos-init.mode 2>/dev/null || echo shell)"\n'
                '  printf "done=1\\n"\n'
                ')\n'
                'printf "%s\\n" "$body" > "$HOME/report_v1m.txt"',
            )
            write_xcalc_app(
                tree, "app_v1_group", "#2090f0", "540x580+10+60",
                'body=$(\n'
                '  printf "group=%s\\n" "${CRANOS_SHARE_GROUP:-}"\n'
                '  printf "zone=%(%Z%z)T\\n" -1\n'
                '  printf "init_mode=%s\\n" "$(cat /tmp/cranos-init.mode 2>/dev/null || echo shell)"\n'
                '  printf "done=1\\n"\n'
                ')\n'
                'printf "%s\\n" "$body" > "$HOME/report_v1g.txt"',
            )
            write_xcalc_app(
                tree, "app_v1_group2", "#2090f0", "540x580+560+60",
                'true',
            )
        else:
            # Wrap xkbcomp.real in test image only so live KVM tests prove Xvfb hit xkbcomp_cache
            # (0 real calls) and a changed keymap triggers exactly 1 real fallback call.
            xkb_real = tree / "usr/bin/xkbcomp.real"
            xkb_orig = tree / "usr/bin/xkbcomp.orig"
            assert xkb_real.is_file(), "Image.base() must install usr/bin/xkbcomp.real"
            shutil.move(str(xkb_real), str(xkb_orig))
            xkb_real.write_text(
                "#!/usr/bin/bash\nprintf 'REAL\\n' >> /tmp/xkb-real.log\nexec /usr/bin/xkbcomp.orig \"$@\"\n",
                encoding="utf-8",
            )
            xkb_real.chmod(0o755)
            write_xcalc_app(
                tree, "app_ga1", "#20d060", "540x580+10+60",
                'xkb_real=0\n'
                'if [[ -f /tmp/xkb-real.log ]]; then while read -r _; do xkb_real=$((xkb_real+1)); done < /tmp/xkb-real.log; fi\n'
                'body=$(\n'
                '  printf "group=%s\\n" "${CRANOS_SHARE_GROUP:-}"\n'
                '  printf "zone=%(%Z%z)T\\n" -1\n'
                '  printf "alpha=%s\\n" "$(cat /host/alpha/a.txt 2>/dev/null || echo MISSING)"\n'
                '  printf "beta=%s\\n" "$(test -e /host/beta && echo PRESENT || echo ABSENT)"\n'
                '  printf "link=%s\\n" "$(test -L "$HOME/Host/alpha" && cat "$HOME/Host/alpha/a.txt" || echo NONE)"\n'
                '  gtk_txt=$(cat "$HOME/.config/gtk-3.0/bookmarks" 2>/dev/null || true)\n'
                '  qt_txt=$(cat "$HOME/.config/QtProject.conf" 2>/dev/null || true)\n'
                '  printf "gtk=%s\\n" "$([[ $gtk_txt == *file:///host/alpha* ]] && echo 1 || echo 0)"\n'
                '  printf "qt=%s\\n" "$([[ $qt_txt == *file:///host/alpha* ]] && echo 1 || echo 0)"\n'
                '  printf "init_mode=%s\\n" "$(cat /tmp/cranos-init.mode 2>/dev/null || echo shell)"\n'
                '  printf "init_ms=%s\\n" "$(cat /tmp/cranos-init.ms 2>/dev/null || echo -)"\n'
                '  printf "xkb_real=%d\\n" "$xkb_real"\n'
                '  printf "done=1\\n"\n'
                ')\n'
                'printf "%s\\n" "$body" > "$HOME/report_ga1.txt"',
            )
            write_xcalc_app(
                tree, "app_ga2", "#20e0e0", "540x580+560+60",
                'body=$(\n'
                '  printf "group=%s\\n" "${CRANOS_SHARE_GROUP:-}"\n'
                '  printf "alpha=%s\\n" "$(cat /host/alpha/a.txt 2>/dev/null || echo MISSING)"\n'
                '  printf "done=1\\n"\n'
                ')\n'
                'printf "%s\\n" "$body" > "$HOME/report_ga2.txt"',
            )
            write_xcalc_app(
                tree, "app_gb1", "#2090f0", "540x580+10+60",
                'printf "written-by-group-b" > /host/beta/b_written.txt\n'
                'xkb_real_before=0\n'
                'if [[ -f /tmp/xkb-real.log ]]; then while read -r _; do xkb_real_before=$((xkb_real_before+1)); done < /tmp/xkb-real.log; fi\n'
                'printf \'xkb_keymap "default" {\\n    xkb_keycodes { include "evdev+aliases(qwerty)" };\\n    xkb_types { include "complete" };\\n    xkb_compatibility { include "complete" };\\n    xkb_symbols { include "pc+de+inet(evdev)" };\\n    xkb_geometry { include "pc(pc105)" };\\n};\\n\' | /usr/bin/xkbcomp -w 1 -R/usr/share/X11/xkb -xkm - /tmp/custom_de.xkm\n'
                'xkb_real_after=0\n'
                'if [[ -f /tmp/xkb-real.log ]]; then while read -r _; do xkb_real_after=$((xkb_real_after+1)); done < /tmp/xkb-real.log; fi\n'
                'cran0_up=0; cran0_def=0; cran0_sub=0; cran0_ip=0\n'
                'if [[ -r /sys/class/net/cran0/flags ]]; then\n'
                '  read -r cflags < /sys/class/net/cran0/flags\n'
                '  (( (cflags & 1) != 0 )) && cran0_up=1\n'
                'fi\n'
                'if [[ -r /proc/net/route ]]; then\n'
                '  while read -r rdev rdst _ _ _ _ _ rmask _; do\n'
                '    [[ $rdev == cran0 && $rdst == 00000000 && $rmask == 00000000 ]] && cran0_def=1\n'
                '    [[ $rdev == cran0 && $rdst == 00004D0A && $rmask == FCFFFFFF ]] && cran0_sub=1\n'
                '  done < /proc/net/route\n'
                'fi\n'
                'fib_txt=$(cat /proc/net/fib_trie 2>/dev/null || true)\n'
                '[[ $fib_txt == *10.77.0.2* ]] && cran0_ip=1\n'
                'body=$(\n'
                '  printf "group=%s\\n" "${CRANOS_SHARE_GROUP:-}"\n'
                '  printf "zone=%(%Z%z)T\\n" -1\n'
                '  printf "beta=%s\\n" "$(cat /host/beta/b.txt 2>/dev/null || echo MISSING)"\n'
                '  printf "alpha=%s\\n" "$(test -e /host/alpha && echo PRESENT || echo ABSENT)"\n'
                '  printf "link=%s\\n" "$(test -L "$HOME/Host/beta" && cat "$HOME/Host/beta/b.txt" || echo NONE)"\n'
                '  gtk_txt=$(cat "$HOME/.config/gtk-3.0/bookmarks" 2>/dev/null || true)\n'
                '  qt_txt=$(cat "$HOME/.config/QtProject.conf" 2>/dev/null || true)\n'
                '  printf "gtk=%s\\n" "$([[ $gtk_txt == *file:///host/beta* ]] && echo 1 || echo 0)"\n'
                '  printf "qt=%s\\n" "$([[ $qt_txt == *file:///host/beta* ]] && echo 1 || echo 0)"\n'
                '  printf "init_mode=%s\\n" "$(cat /tmp/cranos-init.mode 2>/dev/null || echo shell)"\n'
                '  printf "init_ms=%s\\n" "$(cat /tmp/cranos-init.ms 2>/dev/null || echo -)"\n'
                '  printf "xkb_real_before=%d\\n" "$xkb_real_before"\n'
                '  printf "xkb_real_after=%d\\n" "$xkb_real_after"\n'
                '  printf "xkb_custom_ok=%s\\n" "$([[ -s /tmp/custom_de.xkm ]] && echo 1 || echo 0)"\n'
                '  printf "cran0_up=%d\\n" "$cran0_up"\n'
                '  printf "cran0_def=%d\\n" "$cran0_def"\n'
                '  printf "cran0_sub=%d\\n" "$cran0_sub"\n'
                '  printf "cran0_ip=%d\\n" "$cran0_ip"\n'
                '  printf "done=1\\n"\n'
                ')\n'
                'printf "%s\\n" "$body" > "$HOME/report_gb1.txt"',
            )
            write_xcalc_app(
                tree, "app_gb2", "#2090f0", "540x580+560+60",
                'body=$(\n'
                '  printf "group=%s\\n" "${CRANOS_SHARE_GROUP:-}"\n'
                '  printf "beta=%s\\n" "$(cat /host/beta/b.txt 2>/dev/null || echo MISSING)"\n'
                '  printf "done=1\\n"\n'
                ')\n'
                'printf "%s\\n" "$body" > "$HOME/report_gb2.txt"',
            )
            write_xcalc_app(
                tree, "app_ded", "#f0a020", "540x580+10+60",
                'if test -w /host/beta; then\n'
                '  printf "written-by-ded-beta" > /host/beta/ded_written.txt\n'
                'fi\n'
                'xkb_real=0\n'
                'if [[ -f /tmp/xkb-real.log ]]; then while read -r _; do xkb_real=$((xkb_real+1)); done < /tmp/xkb-real.log; fi\n'
                'body=$(\n'
                '  printf "group=%s\\n" "${CRANOS_SHARE_GROUP:-}"\n'
                '  printf "alpha=%s\\n" "$(cat /host/alpha/a.txt 2>/dev/null || echo ABSENT)"\n'
                '  printf "beta=%s\\n" "$(cat /host/beta/b.txt 2>/dev/null || echo ABSENT)"\n'
                '  printf "link_alpha=%s\\n" "$(test -L "$HOME/Host/alpha" && cat "$HOME/Host/alpha/a.txt" || echo NONE)"\n'
                '  printf "link_beta=%s\\n" "$(test -L "$HOME/Host/beta" && cat "$HOME/Host/beta/b.txt" || echo NONE)"\n'
                '  printf "init_mode=%s\\n" "$(cat /tmp/cranos-init.mode 2>/dev/null || echo shell)"\n'
                '  printf "init_ms=%s\\n" "$(cat /tmp/cranos-init.ms 2>/dev/null || echo -)"\n'
                '  printf "xkb_real=%d\\n" "$xkb_real"\n'
                '  printf "done=1\\n"\n'
                ')\n'
                'printf "%s\\n" "$body" > "$HOME/report_ded.txt"',
            )
            write_xcalc_app(
                tree, "app_gc1", "#e040c0", "540x580+10+60",
                'body=$(\n'
                '  printf "group=%s\\n" "${CRANOS_SHARE_GROUP:-}"\n'
                '  printf "alpha=%s\\n" "$(cat /host/alpha/a.txt 2>/dev/null || echo MISSING)"\n'
                '  printf "init_mode=%s\\n" "$(cat /tmp/cranos-init.mode 2>/dev/null || echo shell)"\n'
                '  printf "done=1\\n"\n'
                ')\n'
                'printf "%s\\n" "$body" > "$HOME/report_gc1.txt"',
            )
            write_xcalc_app(
                tree, "app_gc2", "#e040c0", "540x580+560+60",
                'true',
            )

        files = sum(p.stat().st_size for p in tree.rglob("*") if p.is_file())
        size = files + max(128 << 20, files // 4)
        size = (size + (1 << 20) - 1) // (1 << 20) * (1 << 20)
        with out_img.open("xb") as f:
            f.truncate(size)
        subprocess.run(["mkfs.ext4", "-q", "-F", "-d", str(tree), str(out_img)], check=True)


def build_multi_image_disk(
    app_imgs: list[Path],
    out_disk: Path,
    stage_root: Path,
    app_kernel: Path,
    storage_kernel: Path,
) -> None:
    if stage_root.exists():
        shutil.rmtree(stage_root)
    (stage_root / "cranos").mkdir(parents=True)
    (stage_root / "boot").mkdir(parents=True)
    shutil.copyfile(app_kernel, stage_root / "cranos/vmlinuz-cranos-app")
    shutil.copyfile(storage_kernel, stage_root / "cranos/vmlinuz-cranos-storage")
    shutil.copyfile(storage_kernel, stage_root / "boot/vmlinuz-linux-lts")
    for app_img in app_imgs:
        dst_img = stage_root / "cranos" / app_img.name
        try:
            os.link(app_img, dst_img)
        except OSError:
            shutil.copyfile(app_img, dst_img)

    part_img = Path(str(out_disk) + ".part")
    for p in (part_img, out_disk):
        if p.exists():
            p.unlink()

    total_bytes = sum(p.stat().st_size for p in stage_root.rglob("*") if p.is_file())
    file_mb = (total_bytes + (1 << 20) - 1) >> 20
    model_mb = file_mb + max(128, (file_mb // 10) + 128)
    subprocess.check_call(["truncate", "-s", f"{model_mb}M", str(part_img)])
    subprocess.check_call(["mkfs.ext4", "-q", "-F", "-m", "0", "-d", str(stage_root), str(part_img)])

    ntfs_blob = build_minimal_ntfs_partition()
    ntfs_sectors = len(ntfs_blob) // SECTOR
    part_sectors = (model_mb * 1024 * 1024) // SECTOR
    start_lba = 2048
    end_lba = start_lba + part_sectors - 1
    ntfs_start_lba = end_lba + 1
    ntfs_end_lba = ntfs_start_lba + ntfs_sectors - 1
    total_lbas = ntfs_end_lba + 2048

    mbr = bytearray(SECTOR)
    struct.pack_into(
        "<BBBBBBBBII", mbr, 446,
        0x00, 0x00, 0x02, 0x00, 0xEE, 0xFF, 0xFF, 0xFF, 1, min(total_lbas - 1, 0xFFFFFFFF),
    )
    mbr[510:512] = b"\x55\xAA"

    entries = bytearray(128 * 128)
    linux_fs_guid = uuid.UUID("0FC63DAF-8483-4772-8E79-3D69D8477DE4").bytes_le
    ms_basic_guid = uuid.UUID("EBD0A0A2-B9E5-4433-87C0-68B6B72699C7").bytes_le
    struct.pack_into(
        "<16s16sQQQ72s", entries, 0,
        linux_fs_guid, uuid.uuid4().bytes_le, start_lba, end_lba, 0,
        "cranos-data".encode("utf-16le"),
    )
    struct.pack_into(
        "<16s16sQQQ72s", entries, 128,
        ms_basic_guid, uuid.uuid4().bytes_le, ntfs_start_lba, ntfs_end_lba, 0,
        "win-rescue".encode("utf-16le"),
    )
    entries_crc = zlib.crc32(entries) & 0xFFFFFFFF

    def gpt_header(my_lba: int, alt_lba: int, entries_lba: int) -> bytes:
        h = bytearray(SECTOR)
        struct.pack_into(
            "<8sIIIIQQQQ16sQIII", h, 0,
            b"EFI PART", 0x00010000, 92, 0, 0,
            my_lba, alt_lba, 34, total_lbas - 34,
            uuid.uuid4().bytes_le, entries_lba, 128, 128, entries_crc,
        )
        crc = zlib.crc32(h[:92]) & 0xFFFFFFFF
        struct.pack_into("<I", h, 16, crc)
        return bytes(h)

    with out_disk.open("wb") as f:
        f.truncate(total_lbas * SECTOR)
        f.seek(0)
        f.write(mbr)
        f.seek(SECTOR)
        f.write(gpt_header(1, total_lbas - 1, 2))
        f.seek(2 * SECTOR)
        f.write(entries)
        f.seek(start_lba * SECTOR)
        with part_img.open("rb") as pf:
            shutil.copyfileobj(pf, f, length=4 * 1024 * 1024)
        f.seek(ntfs_start_lba * SECTOR)
        f.write(ntfs_blob)
        f.seek((total_lbas - 33) * SECTOR)
        f.write(entries)
        f.seek((total_lbas - 1) * SECTOR)
        f.write(gpt_header(total_lbas - 1, 1, total_lbas - 33))
    part_img.unlink()


def count_color_pixels(bmp: bytes, target_rgb: tuple[int, int, int], tol: int = 36) -> int:
    off, _, width, height = struct.unpack_from("<IIii", bmp, 10)
    h = abs(height)
    pitch = (width * 3 + 3) & ~3
    tr, tg, tb = target_rgb
    hits = 0
    for y in range(h):
        row = bmp[off + y * pitch : off + y * pitch + width * 3]
        for i in range(0, len(row), 3):
            b, g, r = row[i], row[i + 1], row[i + 2]
            if abs(r - tr) <= tol and abs(g - tg) <= tol and abs(b - tb) <= tol:
                hits += 1
    return hits


def wait_visible_app(
    d: Desktop,
    surface_id: int,
    target_rgb: tuple[int, int, int],
    label: str,
    *,
    t0: float,
    max_rtt_ms: float,
    min_pixels: int = 80,
    timeout_s: float = 25.0,
) -> tuple[float, float, float, int]:
    """Wait for BOTH `/vm/window` presented AND actual app-painted RGB pixels on `/screen.bmp`."""
    deadline = t0 + timeout_s
    presented_ms: float | None = None
    worst_rtt = 0.0
    worst_tick_us = 0
    while time.monotonic() < deadline:
        ts = time.monotonic()
        w = d.get("/vm/window")
        rtt = (time.monotonic() - ts) * 1000.0
        worst_rtt = max(worst_rtt, rtt)
        tick_us = w.get("max_tick_us")
        if isinstance(tick_us, int) and tick_us > 0:
            worst_tick_us = max(worst_tick_us, tick_us)
        assert rtt < max_rtt_ms, f"BSP stall during {label}: rtt={rtt:.1f}ms win={w}"
        if surface_id not in surfaces(w) and (time.monotonic() - t0) > 1.0:
            raise AssertionError(f"surface {surface_id} ({label}) exited before visible app frame: {w}")
        if w.get("surface_id") == surface_id and w.get("presented"):
            if presented_ms is None:
                presented_ms = (time.monotonic() - t0) * 1000.0
            bmp = d.screen(label, scale=4, settle=0)
            hits = count_color_pixels(bmp, target_rgb)
            if hits >= min_pixels:
                visible_ms = (time.monotonic() - t0) * 1000.0
                return presented_ms, visible_ms, worst_rtt, worst_tick_us
        time.sleep(0.03)
    d.screen(f"{label}-timeout", scale=2, settle=0)
    raise AssertionError(f"{label} timed out waiting for visible pixels {target_rgb}: {d.get('/vm/window')}")


def parse_kv(text: str) -> dict[str, str]:
    out: dict[str, str] = {}
    for line in text.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def wait_vfs_report(d: Desktop, path: str, timeout_s: float = 10.0) -> dict[str, str]:
    deadline = time.monotonic() + timeout_s
    last = None
    while time.monotonic() < deadline:
        res = vfs(d, "read", path)
        last = res
        if res.get("ok") is True and res.get("text"):
            kv = parse_kv(res["text"])
            if kv.get("done") == "1":
                return kv
        time.sleep(0.05)
    raise AssertionError(f"report {path} never appeared: {last}")


def warm_base(d: Desktop, log: Path, image: str, timeout_s: float = 40.0) -> float:
    off = len(log.read_text(errors="replace"))
    t0 = time.monotonic()
    rep = d.post("/vm/warm_base", {"image": image})
    assert rep.get("ok") is True, rep
    marker = f"[warm-pool] base:{image} warm template ready"
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        text = log.read_text(errors="replace")[off:]
        if marker in text:
            snaps = [s["name"] for s in d.get("/vm/snapshots").get("snapshots", [])]
            assert f"base:{image}" in snaps, f"base:{image} missing from /vm/snapshots: {snaps}"
            return (time.monotonic() - t0) * 1000.0
        if f"[warm-pool] base:{image} capture skipped" in text:
            raise AssertionError(f"base:{image} warm capture failed:\n{text}")
        time.sleep(0.05)
    raise AssertionError(f"base:{image} did not become ready:\n{log.read_text(errors='replace')[off:]}")


def zygote_ready_marker(group: str, image: str) -> str:
    return f"[zygote] group='{group}' image='{image}' ready ("


def assert_not_zygote_ready(delta: str, group: str, image: str) -> None:
    marker = zygote_ready_marker(group, image)
    assert marker not in delta, f"{group} already reached ready before cancel ({marker}):\n{delta}"


def wait_fork_us(
    log: Path,
    off: int,
    snap_name: str,
    *,
    expected_cookie_v: int,
    timeout_s: float = 2.0,
) -> tuple[int, str]:
    pattern = re.compile(
        rf"\[vm-snapshot\] forked '{re.escape(snap_name)}' \(\d+ vcpus, cookie_v=(\d+)\) in (\d+) us"
    )
    deadline = time.monotonic() + timeout_s
    delta = ""
    while time.monotonic() < deadline:
        delta = log.read_text(errors="replace")[off:]
        m = pattern.search(delta)
        if m is not None:
            got_v = int(m.group(1))
            assert got_v == expected_cookie_v, (
                f"expected cookie_v={expected_cookie_v} for '{snap_name}', got {got_v}:\n{delta}"
            )
            return int(m.group(2)), delta
        time.sleep(0.02)
    raise AssertionError(f"missing fork line for '{snap_name}' in serial delta:\n{delta}")


def exercise(d: Desktop, log: Path, *, max_stall_ms: float) -> None:
    d.post("/desktop", {"action": "workspace", "id": 2})
    st = wait_storage_ready(d)
    assert any(p["vol"] == "vol0" and p["rw"] for p in st.get("partitions", [])), st
    baseline = live_bytes(d)
    print(f"[setup] storage-service ready gen={st['generation']} baseline={baseline >> 20}MiB", flush=True)

    # Seed host ext4 mount directories and fixture files.
    for path in ("/vol0/alpha", "/vol0/beta"):
        assert vfs(d, "mkdir", path).get("ok") is True
    assert vfs(d, "write", "/vol0/alpha/a.txt", "alpha-secret-a").get("ok") is True
    assert vfs(d, "write", "/vol0/beta/b.txt", "beta-secret-b").get("ok") is True

    # A guest that starts cold gets the time zone of the desktop, also from an old image.
    d.post("/config", {"time_zone": "Asia/Kolkata"})
    worst_tick_us = 0

    # 1. Cold-start control (before warming base:btst).
    off = len(log.read_text(errors="replace"))
    t0 = time.monotonic()
    sid = start_entry(d, 0, saved=True)
    cold_pres_ms, cold_vis_ms, rtt, tick_us = wait_visible_app(
        d, sid, COLOR_GA, "cold-ga1", t0=t0, max_rtt_ms=max_stall_ms
    )
    worst_tick_us = max(worst_tick_us, tick_us)
    rep = wait_vfs_report(d, "/vol0/homes/ga/report_ga1.txt")
    assert rep["group"] == "group_a" and rep["alpha"] == "alpha-secret-a" and rep["beta"] == "ABSENT", rep
    assert rep["init_mode"] == "shell" and rep["zone"] == "IST+0530", rep
    d.post("/desktop", {"action": "close", "app": "guest", "surface_id": sid})
    wait_app_released(d, baseline, drop_snapshots=True)
    delta = log.read_text(errors="replace")[off:]
    assert "[vm-snapshot] forked 'base:btst'" not in delta, delta
    assert vfs(d, "unlink", "/vol0/homes/ga/report_ga1.txt").get("ok") is True
    print(
        f"PASS [1/6] cold control group_a: presented={cold_pres_ms:.1f}ms "
        f"visible_app={cold_vis_ms:.1f}ms max_rtt={rtt:.1f}ms",
        flush=True,
    )

    # 2. Warm base:btst (v2 cookie).
    warm_base_ms = warm_base(d, log, "btst")
    print(f"PASS [2/6] base:btst (v2) warm template captured in {warm_base_ms:.1f}ms", flush=True)
    # CranOS makes its file for saved memories now. The storage service keeps a part of it in its memory.
    deadline = time.monotonic() + 60
    while "[vm-snapshot-store] mounted" not in log.read_text(errors="replace"):
        assert time.monotonic() < deadline, "no file for saved memories"
        time.sleep(0.2)
    baseline = live_bytes(d)
    # The programs that start from the template get the zone of today, not the zone of the template.
    d.post("/config", {"time_zone": "Asia/Tokyo"})

    # 3a. Group A from base:btst (+ warm sibling GroupA2 inside live group_a).
    off = len(log.read_text(errors="replace"))
    t0 = time.monotonic()
    sid_a = start_entry(d, 0, saved=True)
    ga_pres_ms, ga_vis_ms, rtt_a, tick_us = wait_visible_app(
        d, sid_a, COLOR_GA, "base-ga1", t0=t0, max_rtt_ms=max_stall_ms
    )
    worst_tick_us = max(worst_tick_us, tick_us)
    rep_a = wait_vfs_report(d, "/vol0/homes/ga/report_ga1.txt")
    assert rep_a["group"] == "group_a" and rep_a["zone"] == "JST+0900", rep_a
    assert rep_a["alpha"] == "alpha-secret-a", rep_a
    assert rep_a["beta"] == "ABSENT", rep_a
    assert rep_a["link"] == "alpha-secret-a", rep_a
    assert int(rep_a["gtk"]) >= 1 and int(rep_a["qt"]) >= 1, rep_a
    assert rep_a["init_mode"] == "zygote", rep_a
    assert rep_a["xkb_real"] == "0", f"expected Xvfb xkbcomp cache hit (0 real calls): {rep_a}"

    # Spawn sibling GroupA2 inside live group_a; measure BOTH script report and distinct #20e0e0 pixels.
    t2 = time.monotonic()
    d.post("/vr/desktop/grant", {})
    try:
        r2 = d.post("/vr/menu/request", {"action": "run", "id": "cranos.open", "subject": "linux:1"})
        assert r2.get("notice") == "Starting GroupA2 (Saved)", r2
    finally:
        d.post("/vr/desktop/revoke", {})
    rep_a2 = wait_vfs_report(d, "/vol0/homes/ga/report_ga2.txt")
    ga2_rep_ms = (time.monotonic() - t2) * 1000.0
    assert rep_a2["group"] == "group_a" and rep_a2["alpha"] == "alpha-secret-a", rep_a2
    sib_deadline = t2 + 15.0
    while True:
        bmp = d.screen("base-ga2", scale=4, settle=0)
        if count_color_pixels(bmp, COLOR_GA2) >= 80:
            ga2_vis_ms = (time.monotonic() - t2) * 1000.0
            break
        assert time.monotonic() < sib_deadline, "GroupA2 cyan pixels never rendered"
        time.sleep(0.03)

    d.post("/desktop", {"action": "close", "app": "guest", "surface_id": sid_a})
    wait_app_released(d, baseline, drop_snapshots=False)
    fork_a_us, delta_a = wait_fork_us(log, off, "base:btst", expected_cookie_v=2)
    assert zygote_ready_marker("group_a", "btst") in delta_a, delta_a
    assert "Wrong magic value 0x00000000" not in delta_a, f"unexpected unbound virtio-mmio probe:\n{delta_a}"
    snaps_after_a = [s["name"] for s in d.get("/vm/snapshots").get("snapshots", [])]
    assert not any(n.startswith("app:") for n in snaps_after_a), f"zygote must not save app snap: {snaps_after_a}"

    # 3b. Group B from the SAME base:btst with DIFFERENT home and DIFFERENT RW mount.
    off = len(log.read_text(errors="replace"))
    t0 = time.monotonic()
    sid_b = start_entry(d, 2, saved=True)
    gb_pres_ms, gb_vis_ms, rtt_b, tick_us = wait_visible_app(
        d, sid_b, COLOR_GB, "base-gb1", t0=t0, max_rtt_ms=max_stall_ms
    )
    worst_tick_us = max(worst_tick_us, tick_us)
    rep_b = wait_vfs_report(d, "/vol0/homes/gb/report_gb1.txt")
    assert rep_b["group"] == "group_b" and rep_b["zone"] == "JST+0900", rep_b
    assert rep_b["beta"] == "beta-secret-b", rep_b
    assert rep_b["alpha"] == "ABSENT", rep_b
    assert rep_b["link"] == "beta-secret-b", rep_b
    assert int(rep_b["gtk"]) >= 1 and int(rep_b["qt"]) >= 1, rep_b
    assert rep_b["init_mode"] == "zygote", rep_b
    assert rep_b["xkb_real_before"] == "0", f"expected Xvfb xkbcomp cache hit in group_b: {rep_b}"
    assert rep_b["xkb_real_after"] == "1" and rep_b["xkb_custom_ok"] == "1", (
        f"expected changed keymap to fall back once to xkbcomp.real: {rep_b}"
    )
    assert rep_b["cran0_up"] == "1" and rep_b["cran0_def"] == "1" and rep_b["cran0_sub"] == "1" and rep_b["cran0_ip"] == "1", (
        f"expected native cranos_init ioctl cran0 setup (10.77.0.2/30 UP + default route): {rep_b}"
    )
    b_written = vfs(d, "read", "/vol0/beta/b_written.txt")
    assert b_written.get("ok") is True and b_written.get("text") == "written-by-group-b", b_written
    # Zero cross-group home leakage.
    assert vfs(d, "read", "/vol0/homes/ga/report_gb1.txt").get("ok") is False
    assert vfs(d, "read", "/vol0/homes/gb/report_ga1.txt").get("ok") is False

    d.post("/desktop", {"action": "close", "app": "guest", "surface_id": sid_b})
    wait_app_released(d, baseline, drop_snapshots=False)
    fork_b_us, delta_b = wait_fork_us(log, off, "base:btst", expected_cookie_v=2)
    assert zygote_ready_marker("group_b", "btst") in delta_b, delta_b
    assert "Wrong magic value 0x00000000" not in delta_b, f"unexpected unbound virtio-mmio probe:\n{delta_b}"
    snaps_after_b = [s["name"] for s in d.get("/vm/snapshots").get("snapshots", [])]
    assert not any(n.startswith("app:") for n in snaps_after_b), f"zygote must not save app snap: {snaps_after_b}"
    print(
        f"PASS [3/6] two shared groups from ONE base:btst: "
        f"group_a(fork={fork_a_us}us init={rep_a['init_mode']}:{rep_a['init_ms']}ms pres={ga_pres_ms:.1f}ms vis={ga_vis_ms:.1f}ms "
        f"sib_rep={ga2_rep_ms:.1f}ms sib_vis={ga2_vis_ms:.1f}ms) "
        f"group_b(fork={fork_b_us}us init={rep_b['init_mode']}:{rep_b['init_ms']}ms pres={gb_pres_ms:.1f}ms vis={gb_vis_ms:.1f}ms)",
        flush=True,
    )

    # 4. Dedicated container mount transitions edited IN PLACE on ONE catalog row (index 4,
    #    container_key `btst/app_ded`): no-mounts -> add alpha:ro -> change to beta:rw -> remove mounts.
    # 4a. Unmounted launch captures `app:btst/app_ded~<its folder home>`.
    off = len(log.read_text(errors="replace"))
    t0 = time.monotonic()
    sid_d0 = start_entry(d, 4, saved=True)
    _, d0_vis_ms, _, tick_us = wait_visible_app(
        d, sid_d0, COLOR_DED, "base-ded-nomount1", t0=t0, max_rtt_ms=max_stall_ms
    )
    worst_tick_us = max(worst_tick_us, tick_us)
    rep_d0 = wait_vfs_report(d, "/vol0/homes/dm/report_ded.txt")
    assert rep_d0["alpha"] == "ABSENT" and rep_d0["beta"] == "ABSENT", rep_d0
    assert rep_d0["init_mode"] == "x11", rep_d0
    d.post("/desktop", {"action": "close", "app": "guest", "surface_id": sid_d0})
    wait_app_released(d, baseline, drop_snapshots=False)
    wait_fork_us(log, off, "base:btst", expected_cookie_v=2)
    snaps_d0 = [s["name"] for s in d.get("/vm/snapshots").get("snapshots", [])]
    assert any(name.startswith("app:btst/app_ded~") for name in snaps_d0), f"expected unmounted app snapshot, got {snaps_d0}"
    assert vfs(d, "unlink", "/vol0/homes/dm/report_ded.txt").get("ok") is True

    # 4b. Edit index 4 in place to add mount alpha:ro: must skip & drop app:btst/app_ded,
    #     restore fresh from base:btst, and leave no app: snapshot behind.
    upd = d.post("/config/containers", {
        "action": "upsert",
        "index": 4,
        "mounts": [{"alias": "alpha", "host_path": "/vol0/alpha", "mode": "ro"}],
    })
    assert upd["catalog"][4]["mounts"] == [{"alias": "alpha", "host_path": "/vol0/alpha", "mode": "ro"}], upd
    off = len(log.read_text(errors="replace"))
    t0 = time.monotonic()
    sid_d = start_entry(d, 4, saved=True)
    ded_pres_ms, ded_vis_ms, rtt_d, tick_us = wait_visible_app(
        d, sid_d, COLOR_DED, "base-ded-alpha", t0=t0, max_rtt_ms=max_stall_ms
    )
    worst_tick_us = max(worst_tick_us, tick_us)
    rep_d = wait_vfs_report(d, "/vol0/homes/dm/report_ded.txt")
    assert rep_d["group"] == "" and rep_d["alpha"] == "alpha-secret-a" and rep_d["beta"] == "ABSENT", rep_d
    assert rep_d["link_alpha"] == "alpha-secret-a", rep_d
    assert rep_d["init_mode"] == "x11", rep_d
    assert rep_d["xkb_real"] == "0", f"expected Xvfb xkbcomp cache hit in DedMounted: {rep_d}"
    d.post("/desktop", {"action": "close", "app": "guest", "surface_id": sid_d})
    wait_app_released(d, baseline, drop_snapshots=False)
    fork_d_us, delta_d = wait_fork_us(log, off, "base:btst", expected_cookie_v=2)
    assert "Wrong magic value 0x00000000" not in delta_d, f"unexpected unbound virtio-mmio probe:\n{delta_d}"
    snaps_d1 = [s["name"] for s in d.get("/vm/snapshots").get("snapshots", [])]
    assert not any(name.startswith("app:btst/app_ded") for name in snaps_d1), f"mounted launch must drop/skip app snap: {snaps_d1}"
    assert vfs(d, "unlink", "/vol0/homes/dm/report_ded.txt").get("ok") is True

    # 4c. Edit index 4 in place to replace alpha:ro with beta:rw: must restore fresh from base:btst.
    upd = d.post("/config/containers", {
        "action": "upsert",
        "index": 4,
        "mounts": [{"alias": "beta", "host_path": "/vol0/beta", "mode": "rw"}],
    })
    assert upd["catalog"][4]["mounts"] == [{"alias": "beta", "host_path": "/vol0/beta", "mode": "rw"}], upd
    off = len(log.read_text(errors="replace"))
    t0 = time.monotonic()
    sid_db = start_entry(d, 4, saved=True)
    _, db_vis_ms, _, tick_us = wait_visible_app(
        d, sid_db, COLOR_DED, "base-ded-beta", t0=t0, max_rtt_ms=max_stall_ms
    )
    worst_tick_us = max(worst_tick_us, tick_us)
    rep_db = wait_vfs_report(d, "/vol0/homes/dm/report_ded.txt")
    assert rep_db["group"] == "" and rep_db["alpha"] == "ABSENT" and rep_db["beta"] == "beta-secret-b", rep_db
    assert rep_db["link_beta"] == "beta-secret-b", rep_db
    assert rep_db["init_mode"] == "x11", rep_db
    ded_w = vfs(d, "read", "/vol0/beta/ded_written.txt")
    assert ded_w.get("ok") is True and ded_w.get("text") == "written-by-ded-beta", ded_w
    d.post("/desktop", {"action": "close", "app": "guest", "surface_id": sid_db})
    wait_app_released(d, baseline, drop_snapshots=False)
    fork_db_us, _ = wait_fork_us(log, off, "base:btst", expected_cookie_v=2)
    assert vfs(d, "unlink", "/vol0/homes/dm/report_ded.txt").get("ok") is True

    # 4d. Edit index 4 in place to remove all mounts: must restore fresh from base:btst, not stale app:.
    upd = d.post("/config/containers", {
        "action": "upsert",
        "index": 4,
        "mounts": [],
    })
    assert upd["catalog"][4]["mounts"] == [], upd
    off = len(log.read_text(errors="replace"))
    t0 = time.monotonic()
    sid_d2 = start_entry(d, 4, saved=True)
    _, d2_vis_ms, _, tick_us = wait_visible_app(
        d, sid_d2, COLOR_DED, "base-ded-nomount2", t0=t0, max_rtt_ms=max_stall_ms
    )
    worst_tick_us = max(worst_tick_us, tick_us)
    rep_d2 = wait_vfs_report(d, "/vol0/homes/dm/report_ded.txt")
    assert rep_d2["alpha"] == "ABSENT" and rep_d2["beta"] == "ABSENT", rep_d2
    assert rep_d2["init_mode"] == "x11", rep_d2
    d.post("/desktop", {"action": "close", "app": "guest", "surface_id": sid_d2})
    wait_app_released(d, baseline, drop_snapshots=False)
    wait_fork_us(log, off, "base:btst", expected_cookie_v=2)
    print(
        f"PASS [4/6] dedicated in-place mount edits (index 4) from base:btst: "
        f"nomount1={d0_vis_ms:.1f}ms({rep_d0['init_mode']}) "
        f"alpha(fork={fork_d_us}us init={rep_d['init_mode']}:{rep_d['init_ms']}ms vis={ded_vis_ms:.1f}ms) "
        f"beta_rw(fork={fork_db_us}us init={rep_db['init_mode']}:{rep_db['init_ms']}ms vis={db_vis_ms:.1f}ms) "
        f"nomount2={d2_vis_ms:.1f}ms({rep_d2['init_mode']}) max_rtt={rtt_d:.1f}ms",
        flush=True,
    )

    # 5. Strict mid-restore cancel of shared zygote group_c + clean retry (catalog index 5).
    off_cancel = len(log.read_text(errors="replace"))
    sid_cancel = start_entry(d, 5, saved=True)
    # Require the restore marker BEFORE closing, and verify group_c has NOT reached ready yet.
    cancel_deadline = time.monotonic() + 3.0
    saw_restore = False
    while time.monotonic() < cancel_deadline:
        delta_pre = log.read_text(errors="replace")[off_cancel:]
        if "restoring 'base:btst'" in delta_pre:
            saw_restore = True
            break
        time.sleep(0.005)
    assert saw_restore, f"never observed base:btst restore marker before cancel:\n{log.read_text(errors='replace')[off_cancel:]}"
    delta_pre = log.read_text(errors="replace")[off_cancel:]
    assert_not_zygote_ready(delta_pre, "group_c", "btst")
    d.post("/desktop", {"action": "close", "app": "guest", "surface_id": sid_cancel})
    wait_app_released(d, baseline, drop_snapshots=False)
    # Prove the cancelled run left no stale report that could satisfy the retry.
    assert vfs(d, "read", "/vol0/homes/gc/report_gc1.txt").get("ok") is False, (
        "cancelled mid-restore run must not leave a stale report_gc1.txt"
    )

    off = len(log.read_text(errors="replace"))
    t0 = time.monotonic()
    sid_c = start_entry(d, 5, saved=True)
    gc_pres_ms, gc_vis_ms, rtt_c, tick_us = wait_visible_app(
        d, sid_c, COLOR_GC, "base-gc1", t0=t0, max_rtt_ms=max_stall_ms
    )
    worst_tick_us = max(worst_tick_us, tick_us)
    rep_c = wait_vfs_report(d, "/vol0/homes/gc/report_gc1.txt")
    assert rep_c["group"] == "group_c" and rep_c["alpha"] == "alpha-secret-a", rep_c
    assert rep_c["init_mode"] == "zygote", rep_c
    d.post("/desktop", {"action": "close", "app": "guest", "surface_id": sid_c})
    wait_app_released(d, baseline, drop_snapshots=False)
    fork_c_us, delta_c = wait_fork_us(log, off, "base:btst", expected_cookie_v=2)
    assert zygote_ready_marker("group_c", "btst") in delta_c, delta_c
    print(
        f"PASS [5/6] mid-restore cancel + clean retry from base:btst: "
        f"fork={fork_c_us}us pres={gc_pres_ms:.1f}ms vis={gc_vis_ms:.1f}ms max_rtt={rtt_c:.1f}ms",
        flush=True,
    )

    # 6. Legacy v1 image control: plain restores from base:btst_v1; mounted & shared-group fail closed.
    warm_base(d, log, "btst_v1")

    # 6a. Plain unmounted/unshared app MUST restore from base:btst_v1 (catalog index 7).
    off = len(log.read_text(errors="replace"))
    t0 = time.monotonic()
    sid_v1p = start_entry(d, 7, saved=False)
    v1p_pres_ms, v1p_vis_ms, _, tick_us = wait_visible_app(
        d, sid_v1p, COLOR_V1, "v1-plain", t0=t0, max_rtt_ms=max_stall_ms
    )
    worst_tick_us = max(worst_tick_us, tick_us)
    d.post("/desktop", {"action": "close", "app": "guest", "surface_id": sid_v1p})
    wait_app_released(d, baseline, drop_snapshots=False)
    fork_v1p_us, _ = wait_fork_us(log, off, "base:btst_v1", expected_cookie_v=1)

    # 6b. Mounted container MUST fail closed to cold boot on v1 base template (catalog index 8).
    off = len(log.read_text(errors="replace"))
    t0 = time.monotonic()
    sid_v1m = start_entry(d, 8, saved=True)
    v1m_pres_ms, v1m_vis_ms, _, tick_us = wait_visible_app(
        d, sid_v1m, COLOR_DED, "v1-mount-cold", t0=t0, max_rtt_ms=max_stall_ms
    )
    worst_tick_us = max(worst_tick_us, tick_us)
    rep_v1m = wait_vfs_report(d, "/vol0/homes/v1m/report_v1m.txt")
    assert rep_v1m["alpha"] == "alpha-secret-a" and rep_v1m["init_mode"] == "shell" and rep_v1m["zone"] == "JST+0900", rep_v1m
    d.post("/desktop", {"action": "close", "app": "guest", "surface_id": sid_v1m})
    wait_app_released(d, baseline, drop_snapshots=False)
    delta_v1m = log.read_text(errors="replace")[off:]
    assert "[vm-snapshot] forked 'base:btst_v1'" not in delta_v1m, f"v1 mounted must fail closed:\n{delta_v1m}"

    # 6c. Shared-group container MUST fail closed to cold boot on v1 base template (catalog index 9).
    off = len(log.read_text(errors="replace"))
    t0 = time.monotonic()
    sid_v1g = start_entry(d, 9, saved=True)
    v1g_pres_ms, v1g_vis_ms, _, tick_us = wait_visible_app(
        d, sid_v1g, COLOR_GB, "v1-group-cold", t0=t0, max_rtt_ms=max_stall_ms
    )
    worst_tick_us = max(worst_tick_us, tick_us)
    rep_v1g = wait_vfs_report(d, "/vol0/homes/v1g/report_v1g.txt")
    assert rep_v1g["group"] == "gv1" and rep_v1g["init_mode"] == "shell" and rep_v1g["zone"] == "JST+0900", rep_v1g
    d.post("/desktop", {"action": "close", "app": "guest", "surface_id": sid_v1g})
    wait_app_released(d, baseline, drop_snapshots=True)
    delta_v1g = log.read_text(errors="replace")[off:]
    assert zygote_ready_marker("gv1", "btst_v1") in delta_v1g, delta_v1g
    assert "[vm-snapshot] forked 'base:btst_v1'" not in delta_v1g, f"v1 shared-group must fail closed:\n{delta_v1g}"

    print(
        f"PASS [6/6] v1 compatibility + fail-closed: "
        f"v1_plain(fork={fork_v1p_us}us vis={v1p_vis_ms:.1f}ms) "
        f"v1_mount_cold(vis={v1m_vis_ms:.1f}ms) v1_group_cold(vis={v1g_vis_ms:.1f}ms)",
        flush=True,
    )

    assert 0 < worst_tick_us < 2_000_000, f"invalid or stalled max_tick_us={worst_tick_us}"
    assert ga_vis_ms < cold_vis_ms, f"expected v2 base restore faster than cold ({ga_vis_ms:.1f}ms vs {cold_vis_ms:.1f}ms)"
    print(
        f"BASE_TEMPLATE_BOOT_PASS native_init=zygote+x11 warm_base_ms={warm_base_ms:.1f} cold_vis_ms={cold_vis_ms:.1f} "
        f"ga_vis_ms={ga_vis_ms:.1f} gb_vis_ms={gb_vis_ms:.1f} ded_vis_ms={ded_vis_ms:.1f} "
        f"gc_retry_vis_ms={gc_vis_ms:.1f} fork_us=[{fork_a_us},{fork_b_us},{fork_d_us},{fork_c_us}] "
        f"worst_tick_us={worst_tick_us}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--efi", type=Path, required=True)
    parser.add_argument("--app-kernel", type=Path, required=True)
    parser.add_argument("--storage-kernel", type=Path, required=True)
    parser.add_argument("--cpus", type=int, default=4)
    parser.add_argument("--max-stall-ms", type=float, default=1500.0)
    parser.add_argument("--capture", type=Path, default=None)
    args = parser.parse_args()

    if args.capture is not None:
        args.capture.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="cranos-btst-boot-") as td:
        tmp = Path(td)
        initrd = tmp / "CRANOSBL.CPO"
        scpo = tmp / "STORAGE.CPO"
        img_v2 = tmp / "btst.img"
        img_v1 = tmp / "btst_v1.img"
        build_initrd(initrd)
        build_storage_initrd(scpo)
        build_image_variant(img_v2, legacy_v1=False)
        build_image_variant(img_v1, legacy_v1=True)

        catalog = tmp / "LINUX.CFG"
        catalog.write_text(
            "btst app_ga1+share=group_a+home=dir:/vol0/homes/ga+mount=alpha=/vol0/alpha:ro GroupA1\n"
            "btst app_ga2+share=group_a+home=dir:/vol0/homes/ga+mount=alpha=/vol0/alpha:ro GroupA2\n"
            "btst app_gb1+web+share=group_b+home=dir:/vol0/homes/gb+mount=beta=/vol0/beta:rw GroupB1\n"
            "btst app_gb2+web+share=group_b+home=dir:/vol0/homes/gb+mount=beta=/vol0/beta:rw GroupB2\n"
            "btst app_ded+home=dir:/vol0/homes/dm DedMounted\n"
            "btst app_gc1+share=group_c+home=dir:/vol0/homes/gc+mount=alpha=/vol0/alpha:ro GroupC1\n"
            "btst app_gc2+share=group_c+home=dir:/vol0/homes/gc+mount=alpha=/vol0/alpha:ro GroupC2\n"
            "btst_v1 app_v1_plain V1Plain\n"
            "btst_v1 app_v1_mount+home=dir:/vol0/homes/v1m+mount=alpha=/vol0/alpha:ro V1Mount\n"
            "btst_v1 app_v1_group+share=gv1+home=dir:/vol0/homes/v1g V1Group\n"
            "btst_v1 app_v1_group2+share=gv1+home=dir:/vol0/homes/v1g V1Group2\n",
            encoding="utf-8",
        )
        esp = tmp / "esp.img"
        build_image(
            str(args.efi),
            str(esp),
            None,
            extra_esp_files=[
                ("LINUX.CFG", str(catalog)),
                ("CRANOSBL.CPO", str(initrd)),
                ("STORAGE.CPO", str(scpo)),
            ],
            net_cfg=NET_CFG,
        )
        disk = tmp / "data.img"
        build_multi_image_disk([img_v2, img_v1], disk, tmp / "root", args.app_kernel, args.storage_kernel)
        proc, port, log = start_qemu(tmp, esp, disk, cpus=args.cpus)
        try:
            d = Desktop(CranosClient("127.0.0.1", port), args.capture or tmp)
            exercise(d, log, max_stall_ms=args.max_stall_ms)
        except Exception:
            if log.exists():
                print("=== CRANOS SERIAL TAIL ===", file=sys.stderr, flush=True)
                print("\n".join(log.read_text(errors="replace").splitlines()[-50:]), file=sys.stderr, flush=True)
            raise
        finally:
            if args.capture is not None and log.exists():
                shutil.copyfile(log, args.capture / "serial.log")
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()


if __name__ == "__main__":
    main()
