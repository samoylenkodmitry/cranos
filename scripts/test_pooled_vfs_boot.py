#!/usr/bin/env python3
"""Verify non-blocking pooled HC_VFS_RO + StorageRpcBroker under 4-CPU AP-pool saturation.

At `--cpus 4` (`pool_cap = 3`), `storage-service` (2 vCPUs) shares the AP worker pool with a
3-vCPU pooled Linux container. Blocking an AP in `BspVmProxy::call` and BSP in synchronous
`execute_vfs2_rpc` deadlocks for the 15 s RPC timeout (`max_tick_us >= 15_000_000`) and fails
saved-home launches with `EIO`.

This regression test verifies on real nested AMD SVM + real `storage-service` + real ext4:
1. Dedicated saved-home launches (cold, snapshot restore, repeated cold launches) succeed
   with zero `EIO`, durable ext4 `launches.log` updates, and no BSP stall (`max_http_rtt_ms < 1500`,
   `0 < max_tick_us < 2_000_000` sampled from `/vm/window` across every live session).
2. Parallel guest VFS + VirtIO-blk churn (exercising sibling vCPU `BusyYield` + `waiters_mask`)
   coexists cleanly with concurrent synchronous host `POST /storage/vfs` writes/reads.
3. Forced window close mid-VFS cancels cleanly (`BspPendingVfs` + `PooledVmGuard` drop),
   releases guest RAM back to baseline, and immediately reuses the slot for a fresh launch.
4. Shared-group saved-home (`+share=pvfs+home=dir:/vol0/homes/pvfs`) runs app1 + warm app2
   side-by-side, keeps the group alive after closing app2, and releases cleanly after app1.
"""
from __future__ import annotations

import argparse
import json
import os
import secrets
import shutil
import socket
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
from linux_guest import live_bytes, new_surface, start_entry, surfaces
from make_usb_image import build_image
from test_ext4_boot import SECTOR, build_minimal_ntfs_partition
from test_rust_app import Desktop
from test_task_boot import ovmf_paths
import build as linux_build

NET_CFG = "ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3"
STORAGE_BUILD = SCRIPTS / "storage_service" / "build_storage_initrd.sh"


def build_initrd(out_cpo: Path) -> None:
    with tempfile.TemporaryDirectory(prefix="cranos-initrd-") as td:
        tmp = Path(td)
        init_bin = tmp / "init"
        subprocess.run(
            [
                "cc", "-Os", "-ffreestanding", "-fno-stack-protector",
                "-static", "-nostdlib", "-mstackrealign",
                str(SCRIPTS / "cranos_builder_init.c"),
                "-o", str(init_bin),
            ],
            check=True,
        )
        proc = subprocess.run(
            ["cpio", "-o", "-H", "newc"],
            cwd=tmp,
            input=b"init\n",
            capture_output=True,
            check=True,
        )
        out_cpo.write_bytes(proc.stdout)


def build_storage_initrd(out_cpo: Path, *flags: str) -> None:
    subprocess.run(["bash", str(STORAGE_BUILD), str(out_cpo), *flags], check=True, stdout=subprocess.DEVNULL)


def build_test_image(out_img: Path) -> None:
    out_img.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="cranos-pvfs-img-", dir=out_img.parent) as td:
        temp = Path(td)
        tree = temp / "tree"
        img = linux_build.Image(tree)
        img.base(temp)
        img.calculator()
        vfs_bin = temp / "vfs_ro"
        subprocess.run(
            ["cc", "-O2", "-Wall", "-Wextra", "-Werror", str(SCRIPTS / "linux_app/vfs_ro.c"), "-o", str(vfs_bin)],
            check=True,
        )
        img.binary(vfs_bin, "vfs_ro")
        img.binary("/usr/bin/mv")
        img.write("etc/cran-vfs-ro-v1", "1\n")
        img.write("etc/cran-vfs-daemon-v1", "1\n")

        (tree / "apps/calc_persist.sh").write_text(
            '#!/bin/bash\nset -euo pipefail\n'
            'printf "calc_persist\\n" >> "$HOME/launches.log"\n'
            'exec /usr/bin/xcalc -geometry 540x580+10+60\n',
            encoding="utf-8",
        )
        (tree / "apps/calc_persist.sh").chmod(0o755)
        shutil.copyfile(tree / "apps/calc.x11", tree / "apps/calc_persist.x11")

        (tree / "apps/calc_shared1.sh").write_text(
            '#!/bin/bash\nset -euo pipefail\n'
            'printf "calc_shared1\\n" >> "$HOME/launches.log"\n'
            'exec /usr/bin/xcalc -geometry 540x580+10+60\n',
            encoding="utf-8",
        )
        (tree / "apps/calc_shared1.sh").chmod(0o755)
        shutil.copyfile(tree / "apps/calc.x11", tree / "apps/calc_shared1.x11")

        (tree / "apps/calc_shared2.sh").write_text(
            '#!/bin/bash\nset -euo pipefail\n'
            'printf "calc_shared2\\n" >> "$HOME/launches.log"\n'
            'exec /usr/bin/xcalc -geometry 540x580+560+60\n',
            encoding="utf-8",
        )
        (tree / "apps/calc_shared2.sh").chmod(0o755)
        shutil.copyfile(tree / "apps/calc.x11", tree / "apps/calc_shared2.x11")

        # Saves a file of another program like an editor: a new file takes the old name.
        (tree / "apps/calc_replace.sh").write_text(
            '#!/bin/bash\nset -euo pipefail\n'
            'cat /host/one/launches.log > /host/one/new\n'
            'mv /host/one/new /host/one/launches.log\n'
            'exec /usr/bin/xcalc -geometry 540x580+10+60\n',
            encoding="utf-8",
        )
        (tree / "apps/calc_replace.sh").chmod(0o755)
        shutil.copyfile(tree / "apps/calc.x11", tree / "apps/calc_replace.x11")

        # Multi-worker VFS + block-read churn app to force concurrent HC_VFS_RO across sibling vCPUs
        # while VirtIO-blk root reads run simultaneously.
        (tree / "apps/vfs_churn.sh").write_text(
            '#!/bin/bash\nset -euo pipefail\n'
            'for w in 1 2 3; do\n'
            '  (\n'
            '    i=0\n'
            '    while true; do\n'
            '      i=$((i + 1))\n'
            '      printf "w%d-%d\\n" "$w" "$i" > "$HOME/churn_${w}.txt"\n'
            '      cat "$HOME/churn_${w}.txt" > /dev/null\n'
            '      head -c 65536 /usr/bin/xcalc > /dev/null\n'
            '    done\n'
            '  ) &\n'
            'done\n'
            'printf "vfs_churn\\n" >> "$HOME/launches.log"\n'
            'exec /usr/bin/xcalc -geometry 540x580+10+60\n',
            encoding="utf-8",
        )
        (tree / "apps/vfs_churn.sh").chmod(0o755)
        shutil.copyfile(tree / "apps/calc.x11", tree / "apps/vfs_churn.x11")

        files = sum(p.stat().st_size for p in tree.rglob("*") if p.is_file())
        size = files + max(128 << 20, files // 4)
        size = (size + (1 << 20) - 1) // (1 << 20) * (1 << 20)
        with out_img.open("xb") as f:
            f.truncate(size)
        subprocess.run(["mkfs.ext4", "-q", "-F", "-d", str(tree), str(out_img)], check=True)


def build_data_disk(
    app_img: Path,
    out_disk: Path,
    stage_root: Path,
    app_kernel: Path,
    storage_kernel: Path,
    extra: Path | None = None,
    store: Path | None = None,
) -> None:
    """`extra` is a folder with more files for the ext4 partition.

    `store` becomes the file with the memory of closed programs. Its zero blocks would be holes.
    """
    if stage_root.exists():
        shutil.rmtree(stage_root)
    if extra:
        extra.rename(stage_root)
    (stage_root / "cranos").mkdir(parents=True, exist_ok=True)
    (stage_root / "boot").mkdir(parents=True)
    shutil.copyfile(app_kernel, stage_root / "cranos/vmlinuz-cranos-app")
    shutil.copyfile(storage_kernel, stage_root / "cranos/vmlinuz-cranos-storage")
    shutil.copyfile(storage_kernel, stage_root / "boot/vmlinuz-linux-lts")
    links = [(app_img, app_img.name)] + ([(store, "snapshots.img")] if store else [])
    for source, name in links:
        try:
            os.link(source, stage_root / "cranos" / name)
        except OSError:
            shutil.copyfile(source, stage_root / "cranos" / name)

    part_img = Path(str(out_disk) + ".part")
    for p in (part_img, out_disk):
        if p.exists():
            p.unlink()

    total_bytes = sum(p.stat().st_size for p in stage_root.rglob("*") if p.is_file())
    file_mb = (total_bytes + (1 << 20) - 1) >> 20
    model_mb = file_mb + max(128, (file_mb // 10) + 128)
    subprocess.check_call(["truncate", "-s", f"{model_mb}M", str(part_img)])
    subprocess.check_call(["mkfs.ext4", "-q", "-F", "-b", "4096", "-m", "0", "-d", str(stage_root), str(part_img)])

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


def start_qemu(tmp: Path, esp: Path, disk: Path | str, *, cpus: int, memory_mib: int = 8192, volumes=(), more=(),
               variables: Path | None = None, network: bool = False, volume_device: str = "nvme"):
    code, template = ovmf_paths()
    vars_fd = tmp / "vars.fd"
    shutil.copyfile(variables or template, vars_fd)
    log = tmp / "serial.log"
    log.write_text("", encoding="utf-8")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    cmd = [
        "qemu-system-x86_64",
        "-machine", "q35",
        "-enable-kvm", "-cpu", "host,+svm",
        "-m", str(memory_mib),
        "-smp", str(cpus),
        "-drive", f"if=pflash,format=raw,readonly=on,file={code}",
        "-drive", f"if=pflash,format=raw,file={vars_fd}",
        "-drive", f"id=esp,if=none,format=raw,file={esp}",
        "-device", "nvme,drive=esp,serial=PVFSESP",
        "-drive", f"id=data,if=none,format=raw,file={disk}",
        "-device", "nvme,id=disk,drive=data,serial=PVFSDATA",
        "-netdev", f"user,id=n,restrict={'off' if network else 'on'},hostfwd=tcp:127.0.0.1:{port}-:8080",
        "-device", "e1000,netdev=n,id=ethernet,bus=pcie.0",
        "-vga", "std",
        "-display", "none",
        "-serial", f"file:{log}",
        "-monitor", "none",
        "-no-reboot",
        *more,
    ]
    for i, volume in enumerate(volumes):
        cmd += ["-drive", f"id=volume{i},if=none,format=raw,file={volume}",
                "-device", f"{volume_device},drive=volume{i},serial=PVFSVOL{i}"]
    proc = subprocess.Popen(cmd)
    client = CranosClient("127.0.0.1", port)
    deadline = time.monotonic() + 30.0
    while time.monotonic() < deadline and proc.poll() is None:
        try:
            body, _ = client.get("/health", timeout=2)
            if json.loads(body).get("status") == "ok":
                return proc, port, log
        except Exception:
            time.sleep(0.1)
    proc.terminate()
    raise RuntimeError(f"CranOS failed to boot:\n{log.read_text(errors='replace')[-2000:]}")


def vfs(d: Desktop, action: str, path: str, text: str = "") -> dict:
    return d.post("/storage/vfs", {"action": action, "path": path, "text": text})


def wait_storage_ready(d: Desktop) -> dict:
    d.post("/storage/service/start", {})
    deadline = time.monotonic() + 45.0
    while time.monotonic() < deadline:
        st = d.get("/storage/service")
        if st.get("state") == "ready":
            return st
        time.sleep(0.15)
    raise AssertionError(f"storage-service did not become ready: {d.get('/storage/service')}")


def wait_app_released(d: Desktop, storage_baseline: int, *, drop_snapshots: bool = False) -> None:
    deadline = time.monotonic() + 20.0
    while time.monotonic() < deadline:
        info = d.get("/vm/window")
        if not info.get("active") and live_bytes(d) <= storage_baseline + (8 << 20):
            break
        time.sleep(0.05)
    else:
        raise AssertionError((d.get("/vm/window"), live_bytes(d), storage_baseline, d.get("/vm/snapshots")))
    if drop_snapshots:
        d.client.delete("/vm/snapshots")


def wait_present(d: Desktop, surface_id: int, *, max_rtt_ms: float, timeout_s: float = 25.0) -> tuple[float, float, int]:
    t0 = time.monotonic()
    deadline = t0 + timeout_s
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
        assert rtt < max_rtt_ms, f"BSP stall detected: http_rtt={rtt:.1f}ms win={w} status={d.get('/vm/status')}"
        if surface_id not in surfaces(w) and (time.monotonic() - t0) > 1.0:
            raise AssertionError(f"surface {surface_id} exited before present: {w}")
        if w.get("surface_id") == surface_id and w.get("presented"):
            return (time.monotonic() - t0) * 1000.0, worst_rtt, worst_tick_us
        time.sleep(0.05)
    raise AssertionError(f"surface {surface_id} timed out waiting for present: {d.get('/vm/window')}")


def read_launches(d: Desktop, subdir: str) -> list[str]:
    res = vfs(d, "read", f"/vol0/homes/{subdir}/launches.log")
    assert res.get("ok") is True, res
    return [line.strip() for line in res.get("text", "").splitlines() if line.strip()]


def exercise(d: Desktop, *, max_stall_ms: float) -> None:
    d.post("/desktop", {"action": "workspace", "id": 2})
    st = wait_storage_ready(d)
    assert any(p["vol"] == "vol0" and p["rw"] for p in st.get("partitions", [])), st
    baseline = live_bytes(d)
    print(f"[1/4] storage-service ready gen={st['generation']} baseline={baseline >> 20}MiB", flush=True)

    worst_tick_us = 0

    def sample_tick_us() -> None:
        nonlocal worst_tick_us
        w = d.get("/vm/window")
        tick_us = w.get("max_tick_us")
        if isinstance(tick_us, int) and tick_us > 0:
            worst_tick_us = max(worst_tick_us, tick_us)

    # Phase 1: Dedicated saved-home — cold launch, warm snapshot restore, and 3 more cold launches.
    for i in range(1, 6):
        sid = start_entry(d, 0, saved=True)
        ms, rtt, tick_us = wait_present(d, sid, max_rtt_ms=max_stall_ms)
        worst_tick_us = max(worst_tick_us, tick_us)
        if i == 1:
            # Keep snapshot for launch 2 so snapshot capture + restore under 4 CPUs is verified. CranOS keeps no memory
            # of a program without a window, and it learns of the window a moment after the first picture.
            time.sleep(0.5)
            d.post("/desktop", {"action": "close", "app": "guest", "surface_id": sid})
            wait_app_released(d, baseline, drop_snapshots=False)
            snaps = [s["name"] for s in d.get("/vm/snapshots").get("snapshots", [])]
            assert any("calc_persist" in name for name in snaps), f"expected saved snapshot, got {snaps}"
        else:
            d.post("/desktop", {"action": "close", "app": "guest", "surface_id": sid})
            wait_app_released(d, baseline, drop_snapshots=True)
        print(f"  dedicated #{i}: present={ms:.1f}ms max_rtt={rtt:.1f}ms tick_us={tick_us}", flush=True)

    lines = read_launches(d, "pvfs_ded")
    # Launch #1 cold (1), #2 restored post-script (still 1), #3..#5 cold (+3 => 4).
    assert len(lines) == 4 and all(x == "calc_persist" for x in lines), lines
    print(f"PASS [1/4] 5 dedicated saved-home launches (cold + snapshot restore) persists={len(lines)}", flush=True)

    # Phase 2: Parallel multi-vCPU guest VFS + VirtIO-blk churn alongside sync host /storage/vfs RPCs.
    churn_sid = start_entry(d, 1, saved=True)
    ms, rtt, tick_us = wait_present(d, churn_sid, max_rtt_ms=max_stall_ms)
    worst_tick_us = max(worst_tick_us, tick_us)
    print(f"[2/4] churn app live in {ms:.1f}ms (max_rtt={rtt:.1f}ms); running 20 concurrent host /storage/vfs ops", flush=True)
    worst_host_vfs = 0.0
    for k in range(20):
        payload = f"host-sync-{k}"
        path = f"/vol0/homes/pvfs_churn/host_sync_{k % 4}.txt"
        ts = time.monotonic()
        w_res = vfs(d, "write", path, payload)
        r_res = vfs(d, "read", path)
        dt_ms = (time.monotonic() - ts) * 1000.0
        worst_host_vfs = max(worst_host_vfs, dt_ms)
        assert w_res.get("ok") is True and r_res.get("ok") is True and r_res.get("text") == payload, (k, w_res, r_res)
        assert dt_ms < max_stall_ms * 2.0, f"host /storage/vfs stalled: {dt_ms:.1f}ms"
    # Verify guest workers actually wrote to ext4 concurrently.
    guest_churn = vfs(d, "read", "/vol0/homes/pvfs_churn/churn_1.txt")
    assert guest_churn.get("ok") is True and guest_churn.get("text", "").startswith("w1-"), guest_churn
    sample_tick_us()
    print(f"PASS [2/4] 20 sync host /storage/vfs round-trips during live VFS+blk churn (worst={worst_host_vfs:.1f}ms)", flush=True)

    # Phase 3: Forced cancel mid-churn + immediate slot reuse.
    d.post("/desktop", {"action": "close", "app": "guest", "surface_id": churn_sid})
    wait_app_released(d, baseline, drop_snapshots=True)
    reuse_sid = start_entry(d, 0, saved=True)
    ms, rtt, tick_us = wait_present(d, reuse_sid, max_rtt_ms=max_stall_ms)
    worst_tick_us = max(worst_tick_us, tick_us)
    d.post("/desktop", {"action": "close", "app": "guest", "surface_id": reuse_sid})
    wait_app_released(d, baseline, drop_snapshots=True)
    assert read_launches(d, "pvfs_churn") == ["vfs_churn"]
    ded_lines = read_launches(d, "pvfs_ded")
    assert len(ded_lines) == 5 and all(x == "calc_persist" for x in ded_lines), ded_lines
    print(f"PASS [3/4] forced cancel mid-VFS + immediate slot reuse (present={ms:.1f}ms max_rtt={rtt:.1f}ms)", flush=True)

    # Phase 4: Shared-group saved-home at 4 CPUs (cold app1 -> warm app2 -> kill app2 -> kill app1).
    g1 = start_entry(d, 2, saved=True)
    ms1, rtt1, tick_us1 = wait_present(d, g1, max_rtt_ms=max_stall_ms)
    worst_tick_us = max(worst_tick_us, tick_us1)
    # App 2 joins the live shared group (`surface=g1`), so trigger via /vr/menu/request and
    # verify app_id=2 via /zygote/status rather than expecting a new host surface_id.
    t2 = time.monotonic()
    d.post("/vr/desktop/grant", {})
    try:
        rep2 = d.post("/vr/menu/request", {"action": "run", "id": "cranos.open", "subject": "linux:3"})
        assert rep2.get("notice") == "Starting CalcShared2 (Saved)", rep2
    finally:
        d.post("/vr/desktop/revoke", {})
    deadline = time.monotonic() + 15.0
    rtt2 = 0.0
    while time.monotonic() < deadline:
        ts = time.monotonic()
        zst = d.get("/zygote/status")
        rtt2 = max(rtt2, (time.monotonic() - ts) * 1000.0)
        assert rtt2 < max_stall_ms, f"BSP stall during shared app2: {rtt2:.1f}ms {zst}"
        grp = next((g for g in zst.get("groups", []) if g.get("group") == "pvfs"), None)
        apps = (grp or {}).get("apps", [])
        if any(a.get("app_id") == 2 and a.get("state") == "running" for a in apps):
            break
        time.sleep(0.05)
    else:
        raise AssertionError(f"shared app2 did not appear in /zygote/status: {d.get('/zygote/status')}")
    ms2 = (time.monotonic() - t2) * 1000.0
    # Wait briefly for app2's shell script to flush its line to launches.log, then kill app2 and
    # verify the shared group stays alive until app1 is closed.
    deadline = time.monotonic() + 10.0
    while read_launches(d, "pvfs_shared") != ["calc_shared1", "calc_shared2"]:
        assert time.monotonic() < deadline, read_launches(d, "pvfs_shared")
        time.sleep(0.05)
    sample_tick_us()
    d.post("/zygote/kill", {"group": "pvfs", "app_id": 2})
    deadline = time.monotonic() + 10.0
    while True:
        zst = d.get("/zygote/status")
        grp = next((g for g in zst.get("groups", []) if g.get("group") == "pvfs"), None)
        running_ids = sorted(a["app_id"] for a in (grp or {}).get("apps", []) if a.get("state") == "running")
        if running_ids == [1]:
            break
        assert time.monotonic() < deadline, zst
        time.sleep(0.05)
    assert g1 in surfaces(d.get("/vm/window")), d.get("/vm/window")
    sample_tick_us()
    d.post("/desktop", {"action": "close", "app": "guest", "surface_id": g1})
    wait_app_released(d, baseline, drop_snapshots=True)
    sh_lines = read_launches(d, "pvfs_shared")
    assert sh_lines == ["calc_shared1", "calc_shared2"], sh_lines
    print(f"PASS [4/4] shared-group saved-home at 4 CPUs (app1={ms1:.1f}ms/{rtt1:.1f}ms, app2={ms2:.1f}ms/{rtt2:.1f}ms)", flush=True)

    # 15 s stall on main hits >= 15_000_000 us; require a positive measurement well below 2 s.
    assert 0 < worst_tick_us < 2_000_000, f"invalid or stalled max_tick_us={worst_tick_us}"
    print(f"POOLED_VFS_BOOT_PASS worst_tick_us={worst_tick_us}", flush=True)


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

    with tempfile.TemporaryDirectory(prefix="cranos-pvfs-boot-") as td:
        tmp = Path(td)
        initrd = tmp / "CRANOSBL.CPO"
        scpo = tmp / "STORAGE.CPO"
        app_img = tmp / "pvfs.img"
        build_initrd(initrd)
        build_storage_initrd(scpo)
        build_test_image(app_img)

        catalog = tmp / "LINUX.CFG"
        catalog.write_text(
            "pvfs calc_persist+home=dir:/vol0/homes/pvfs_ded CalcDedicated\n"
            "pvfs vfs_churn+home=dir:/vol0/homes/pvfs_churn VfsChurn\n"
            "pvfs calc_shared1+share=pvfs+home=dir:/vol0/homes/pvfs_shared CalcShared1\n"
            "pvfs calc_shared2+share=pvfs+home=dir:/vol0/homes/pvfs_shared CalcShared2\n",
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
        build_data_disk(app_img, disk, tmp / "root", args.app_kernel, args.storage_kernel)
        proc, port, log = start_qemu(tmp, esp, disk, cpus=args.cpus)
        try:
            d = Desktop(CranosClient("127.0.0.1", port), args.capture or tmp)
            exercise(d, max_stall_ms=args.max_stall_ms)
        except Exception:
            if log.exists():
                print("=== CRANOS SERIAL TAIL ===", file=sys.stderr, flush=True)
                print("\n".join(log.read_text(errors="replace").splitlines()[-40:]), file=sys.stderr, flush=True)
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
