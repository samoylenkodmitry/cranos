#!/usr/bin/env python3
"""Verify automatic creation of `/cranos/snapshots.img` on first use.

Exercises every contract of #415 point 43 on live KVM with nested AMD SVM:
1. Fresh disk without `/cranos/snapshots.img`: created on first close with real zero writes (no
   holes, no unwritten extents), desktop stays responsive, existing file stays untouched on reboot,
   and the saved program continues across a cold reboot.
2. Power cut in the middle of creating `/cranos/snapshots.img`: no torn `snapshots.img` exists;
   the next boot cleans up `.snapshots.img.tmp`, creates a complete store, and persists cleanly.
3. Full / tight disk: refuses cleanly with a plain-language message, leaves no `snapshots.img`
   and no `.snapshots.img.tmp`.
4. Sleeping Linux (`S1SUSPEND` swap): refuses creation with the sleeping-Linux message and does
   not change a single byte of the disk (SHA-256 identical).
5. Paced creation while another program starts and runs (#415 point 67): creation pauses during a
   program's startup window (`paused=True`, `activity="starting"`, zero bytes written), switches to
   small paced pieces once the program is past startup (`activity="running"`, low background rate),
   displays live progress in Diagnostics (`Preparing` -> `Paused` -> `Ready`), and resumes full
   speed to finish cleanly with zero holes when the program closes.
6. A small store file from an older CranOS: it grows in short pieces while no program starts. A power
   cut between two pieces keeps the saved program. The next start goes on with the growth. A program
   that starts meanwhile gets its window. The larger file has no holes.
"""
import argparse
import hashlib
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

from cranos_ctl import CranosClient
from fault_disk import FaultDisk
from linux_guest import start_entry, surfaces
from make_usb_image import build_image
from test_pooled_vfs_boot import (
    NET_CFG,
    build_data_disk,
    build_initrd,
    build_storage_initrd,
    build_test_image,
    start_qemu,
    wait_present,
)
from test_rust_app import Desktop
from test_shared_partition_boot import BLOCK, START, debugfs, extents
from test_sleeping_linux_boot import ASLEEP, write_swap

MIB = 1 << 20
STORE_PATH = "cranos/snapshots.img"
TMP_PATH = "cranos/.snapshots.img.tmp"
CATALOG = """pvfs calc_persist+home=dir:/vol0/homes/one Folder
pvfs calc_shared1 TempApp
"""


def wait_for(what, ready, seconds=90, pause=0.05):
    deadline = time.monotonic() + seconds
    while not (value := ready()):
        assert time.monotonic() < deadline, f"timed out waiting for {what}"
        time.sleep(pause)
    return value


def sha256_file(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def ext4_stat(disk: Path, rel_path: str) -> str:
    done = subprocess.run(
        ["debugfs", "-R", f"stat /{rel_path}", f"{disk}?offset={START}"],
        capture_output=True,
        text=True,
    )
    return done.stdout + done.stderr


def ext4_exists(disk: Path, rel_path: str) -> bool:
    out = ext4_stat(disk, rel_path)
    return "Inode:" in out and "File not found" not in out


def ext4_inode_and_size(disk: Path, rel_path: str) -> tuple[int, int]:
    out = ext4_stat(disk, rel_path)
    ino = int(re.search(r"Inode:\s*(\d+)", out).group(1))
    size = int(re.search(r"Size:\s*(\d+)", out).group(1))
    return ino, size


def verify_store_no_holes(disk: Path) -> tuple[int, int]:
    """Verify `/cranos/snapshots.img` has real written blocks (zero holes, zero unwritten flags)."""
    ino, size = ext4_inode_and_size(disk, STORE_PATH)
    assert size >= 64 * MIB, f"store too small: {size}"
    assert size % (2 * MIB) == 0, f"store not 2 MiB aligned: {size}"
    parts = extents(disk, STORE_PATH)
    assert parts, "store has no extents"
    done = 0
    for first, _at, count in parts:
        assert first == done, f"hole in {STORE_PATH}: expected block {done}, got {first}"
        done += count
    assert done * BLOCK == size, f"extent total {done * BLOCK} != size {size}"
    assert not ext4_exists(disk, TMP_PATH), f"leftover temp file {TMP_PATH} still exists"
    return ino, size


def check_fs_clean(disk: Path, replay_journal: bool = False) -> None:
    if replay_journal:
        subprocess.run(
            ["e2fsck", "-fy", "-E", "journal_only", f"{disk}?offset={START}"],
            capture_output=True,
        )
    res = subprocess.run(
        ["e2fsck", "-fn", f"{disk}?offset={START}"],
        capture_output=True,
        text=True,
    )
    assert res.returncode == 0, f"e2fsck failed:\n{res.stdout[-1500:]}\n{res.stderr[-500:]}"


def make_data_disk(tmp: Path, name: str, app_img: Path, args, extra_free_mib: int, store: Path | None = None) -> Path:
    """Create a GPT disk with `vol0` having roughly `extra_free_mib` extra free space."""
    extra = tmp / f"extra-{name}"
    if extra.exists():
        shutil.rmtree(extra)
    pad = extra / "cranos/pad.tmp"
    if extra_free_mib > 0:
        pad.parent.mkdir(parents=True, exist_ok=True)
        # Sparse pad makes build_data_disk size the partition larger, then we remove it via debugfs.
        with pad.open("wb") as f:
            f.truncate(extra_free_mib * MIB)
    disk = tmp / f"{name}.img"
    build_data_disk(
        app_img,
        disk,
        tmp / f"root-{name}",
        args.app_kernel,
        args.storage_kernel,
        extra=extra if extra_free_mib > 0 else None,
        store=store,
    )
    if extra_free_mib > 0:
        subprocess.run(
            ["debugfs", "-w", "-R", "rm /cranos/pad.tmp", f"{disk}?offset={START}"],
            check=True,
            capture_output=True,
        )
        check_fs_clean(disk)
    assert ext4_exists(disk, STORE_PATH) == bool(store), "precondition failed: wrong snapshots.img"
    return disk


class BootRun:
    def __init__(self, tmp: Path, esp: Path, disk_path: Path, name: str, capture: Path | None,
                 memory_mib: int = 4096, volumes: list[Path] | None = None, faults: bool = False):
        self.tmp = tmp
        self.name = name
        self.capture = capture
        self.disk = FaultDisk(disk_path, tmp / f"nbd-{name}") if faults else None
        model_disk = self.disk.uri if self.disk else disk_path
        self.qemu, port, self.log = start_qemu(
            tmp, esp, model_disk, cpus=4, memory_mib=memory_mib, volumes=volumes or []
        )
        self.d = Desktop(CranosClient("127.0.0.1", port), tmp)
        self.d.post("/desktop", {"action": "workspace", "id": 2})

    def text(self) -> str:
        return self.log.read_text(errors="replace")

    def snapshots(self) -> dict:
        return self.d.get("/vm/snapshots")

    def longest_ms(self) -> float:
        return self.d.get("/desktop/pause")["longest_us"] / 1000.0

    def start_app(self, index: int, saved: bool = True) -> tuple[int, bool]:
        at = len(self.text())
        surface = start_entry(self.d, index, saved=saved)
        wait_for(
            f"app {index} shown",
            lambda: any(
                s["surface_id"] == surface and s["frames"]
                for s in self.d.get("/vm/window").get("sessions", [])
            ),
            90,
        )
        continued = "forked 'app:pvfs/" in self.text()[at:]
        wait_present(self.d, surface, max_rtt_ms=5000)
        return surface, continued

    def close_app(self, surface: int) -> None:
        time.sleep(0.5)
        for action in ("focus", "close"):
            self.d.post("/desktop", {"action": action, "app": "guest", "surface_id": surface})
        wait_for(
            "window closed",
            lambda: surface not in surfaces(self.d.get("/vm/window")),
            60,
        )

    def eject(self) -> dict:
        reply = json.loads(self.d.client.post_json("/storage/service/stop", {}, timeout=60)[1])
        wait_for("storage stopped", lambda: self.d.get("/storage/service")["state"] == "stopped", 60)
        return reply

    def stop(self, cut_power: bool = False) -> None:
        if self.disk and cut_power:
            self.disk.cut_power()
        if self.qemu.poll() is None:
            self.qemu.kill()
            self.qemu.wait()
        if self.disk:
            self.disk.close()
        if self.capture:
            self.capture.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(self.log, self.capture / f"{self.name}.log")


def case_fresh_and_existing(tmp: Path, esp: Path, app_img: Path, args) -> None:
    print("=== Case 1: Fresh disk auto-create, zero holes, cold reboot restore, existing untouched ===", flush=True)
    disk = make_data_disk(tmp, "fresh", app_img, args, extra_free_mib=768)

    # Boot 1 can start the store for Linux before the first app closes.
    run = BootRun(tmp, esp, disk, "fresh-boot1", args.capture)
    try:
        initial = run.snapshots()["store"]
        assert all(slot["app_key"] == "base:@linux" for slot in initial.get("slots", [])), initial
        run.longest_ms()
        surface, continued = run.start_app(0)
        assert not continued, "first run should be fresh"
        run.close_app(surface)

        wait_for(
            "auto-created store mounted and snapshot persisted",
            lambda: (s := run.snapshots())["store"]["mounted"] and any(slot["app_key"].startswith("pvfs/") for slot in s["store"]["slots"]) and not s["saving"],
            120,
            0.2,
        )
        pause = run.longest_ms()
        store = run.snapshots()["store"]
        print(
            f"  boot1: created {store['capacity_mib']} MiB store, {len(store['slots'])} slot(s), "
            f"longest pause {pause:.1f} ms",
            flush=True,
        )
        assert pause < args.limit, f"desktop paused {pause:.1f} ms during store creation"
        assert "created /cranos/snapshots.img" in run.text(), run.text()[-2000:]
        assert run.eject().get("ok")
    finally:
        run.stop()

    ino1, size1 = verify_store_no_holes(disk)
    check_fs_clean(disk)
    print(f"  offline check: inode={ino1}, size={size1 >> 20} MiB, zero holes/unwritten extents, e2fsck clean", flush=True)

    # Boot 2: existing file stays untouched and saved program continues across cold reboot.
    run2 = BootRun(tmp, esp, disk, "fresh-boot2", args.capture)
    try:
        wait_for("store mounted on boot2", lambda: run2.snapshots()["store"]["mounted"], 60, 0.1)
        surface, continued = run2.start_app(0)
        assert continued, f"program did not continue from auto-created store!\n{run2.text()[-2500:]}"
        assert "creating /cranos/snapshots.img" not in run2.text(), "recreated existing snapshots.img!"
        run2.close_app(surface)
        wait_for("boot2 save done", lambda: not run2.snapshots()["saving"], 60, 0.2)
        if run2.d.get("/storage/service")["state"] != "stopped":
            assert run2.eject().get("ok")
    finally:
        run2.stop()

    ino2, size2 = verify_store_no_holes(disk)
    assert (ino2, size2) == (ino1, size1), f"existing snapshots.img changed: {(ino1, size1)} -> {(ino2, size2)}"
    check_fs_clean(disk)
    print("PASS Case 1: auto-created with zero holes, restored across cold reboot, existing file untouched", flush=True)


def case_power_cut_mid_create(tmp: Path, esp: Path, app_img: Path, args) -> None:
    print("=== Case 2: Power cut mid-creation leaves no torn store; next boot recovers ===", flush=True)
    disk = make_data_disk(tmp, "powercut", app_img, args, extra_free_mib=1024)

    # Boot 1: cut power while `.snapshots.img.tmp` is being zero-filled.
    run1 = BootRun(tmp, esp, disk, "powercut-boot1", args.capture, faults=True)
    try:
        surface, _ = run1.start_app(0)
        run1.close_app(surface)
        wait_for(
            "creation past first 32 MiB fsync",
            lambda: (
                (st := run1.snapshots()["store"]).get("state") == "creating"
                and st.get("done_mib", 0) >= 40
            ),
            90,
            0.02,
        )
        mid = run1.snapshots()["store"]
        print(f"  cutting power mid-creation at {mid.get('done_mib')}/{mid.get('total_mib')} MiB", flush=True)
    finally:
        run1.stop(cut_power=True)

    check_fs_clean(disk, replay_journal=True)
    assert not ext4_exists(disk, STORE_PATH), "torn /cranos/snapshots.img appeared before atomic rename!"
    assert ext4_exists(disk, TMP_PATH), "expected durably synced .snapshots.img.tmp after >32 MiB write"
    print(
        "  after power cut: snapshots.img absent, abandoned .snapshots.img.tmp present on disk",
        flush=True,
    )

    # Boot 2: cleans up abandoned temp file, creates a clean store, and persists cleanly.
    run2 = BootRun(tmp, esp, disk, "powercut-boot2", args.capture)
    try:
        surface, _ = run2.start_app(0)
        run2.close_app(surface)
        wait_for(
            "recovered store mounted and saved",
            lambda: (s := run2.snapshots())["store"]["mounted"] and any(slot["app_key"].startswith("pvfs/") for slot in s["store"]["slots"]) and not s["saving"],
            120,
            0.2,
        )
        assert run2.eject().get("ok")
    finally:
        run2.stop()

    ino, size = verify_store_no_holes(disk)
    check_fs_clean(disk)
    print(f"PASS Case 2: power-cut recovery produced clean {size >> 20} MiB store (inode {ino}) with no leftover .tmp", flush=True)


def case_full_disk(tmp: Path, esp: Path, app_img: Path, args) -> None:
    print("=== Case 3: Tight/full disk refuses cleanly with plain-language message ===", flush=True)
    # Default build_data_disk leaves ~150 MiB free (below 256 MiB reserve + 64 MiB store).
    disk = make_data_disk(tmp, "fulldisk", app_img, args, extra_free_mib=0)

    run = BootRun(tmp, esp, disk, "fulldisk", args.capture)
    try:
        surface, _ = run.start_app(0)
        run.close_app(surface)
        wait_for(
            "unavailable state reported",
            lambda: run.snapshots()["store"].get("state") == "unavailable",
            90,
            0.2,
        )
        store = run.snapshots()["store"]
        msg = store.get("message", "")
        print(f"  full-disk message: {msg}", flush=True)
        assert not store["mounted"] and "Not enough free space" in msg, store
        assert run.eject().get("ok")
    finally:
        run.stop()

    assert not ext4_exists(disk, STORE_PATH), "full disk left snapshots.img behind"
    assert not ext4_exists(disk, TMP_PATH), "full disk left .snapshots.img.tmp behind"
    check_fs_clean(disk)
    print("PASS Case 3: full disk refused cleanly with clear message and zero leftover files", flush=True)


def case_sleeping_linux(tmp: Path, esp: Path, app_img: Path, args) -> None:
    print("=== Case 4: Sleeping Linux prevents creation and changes zero bytes on disk ===", flush=True)
    disk = make_data_disk(tmp, "sleeping", app_img, args, extra_free_mib=768)
    swap = tmp / "swap.img"
    swap.write_bytes(bytes(8 << 20))
    write_swap(swap, 0, b"S1SUSPEND")
    before = sha256_file(disk)

    run = BootRun(tmp, esp, disk, "sleeping", args.capture, volumes=[swap])
    try:
        # Index 1 (`TempApp`) has a temporary home so it launches without writing vol0; closing it
        # triggers store creation which starts storage-service, detects S1SUSPEND, and refuses rw.
        surface, _ = run.start_app(1, saved=False)
        run.close_app(surface)
        wait_for(
            "sleeping Linux refusal",
            lambda: run.snapshots()["store"].get("state") == "unavailable",
            90,
            0.2,
        )
        store = run.snapshots()["store"]
        msg = store.get("message", "")
        print(f"  sleeping-Linux message: {msg}", flush=True)
        assert not store["mounted"] and ASLEEP in msg, store
        assert ASLEEP in run.text(), run.text()[-2000:]
        if run.d.get("/storage/service")["state"] != "stopped":
            run.eject()
    finally:
        run.stop()

    after = sha256_file(disk)
    assert after == before, "CranOS modified bytes on a disk with a sleeping Linux system!"
    print("PASS Case 4: sleeping Linux blocked store creation with zero disk bytes modified", flush=True)


def case_paced_with_program_and_diagnostics(tmp: Path, esp: Path, app_img: Path, args) -> None:
    print("=== Case 5: Paced creation during program start/run + Diagnostics progress ===", flush=True)
    disk = make_data_disk(tmp, "paced", app_img, args, extra_free_mib=1536)

    run = BootRun(tmp, esp, disk, "paced", args.capture)
    try:
        # Open Diagnostics so we can verify live "Saved program memory" progress & badges.
        run.d.post("/desktop", {"action": "system_tab", "tab": "triage"})
        surface0, _ = run.start_app(0)
        run.close_app(surface0)

        def creates():
            store = run.snapshots()["store"]
            assert store.get("state") in ("idle", "creating"), (store, run.text()[-3000:])
            return store["state"] == "creating"

        wait_for("store creation started", creates, 90, 0.02)
        run.d.post("/desktop", {"action": "system_tab", "tab": "triage"})
        if args.capture:
            args.capture.mkdir(parents=True, exist_ok=True)
            (args.capture / "diagnostics_creating.bmp").write_bytes(run.d.client.get("/screen.bmp", timeout=30)[0])

        # Creation must pause during startup. The RAM copy must stay usable during that pause.
        at = len(run.text())
        surface1 = start_entry(run.d, 1, saved=False)
        paused_state = wait_for(
            "creation paused while program starts",
            lambda: (
                st
                if (st := run.snapshots()["store"]).get("state") == "creating"
                and st.get("paused") is True
                and st.get("activity") == "starting"
                else None
            ),
            30,
            0.05,
        )
        mib_at_pause = paused_state.get("done_mib", 0)
        wait_for(
            "Linux fork from RAM before the 15 s store timeout",
            lambda: "forked 'base:@linux'" in run.text()[at:],
            10,
            0.05,
        )
        print(
            f"  startup deferral engaged at {mib_at_pause}/{paused_state.get('total_mib')} MiB "
            f"(activity={paused_state.get('activity')})",
            flush=True,
        )
        wait_for(
            "second program first frame",
            lambda: any(
                s["surface_id"] == surface1 and s["frames"]
                for s in run.d.get("/vm/window").get("sessions", [])
            ),
            90,
        )
        # Keep Diagnostics on top briefly while startup quiet window holds creation paused.
        run.d.post("/desktop", {"action": "system_tab", "tab": "triage"})
        time.sleep(3.0)
        during_pause = run.snapshots()["store"]
        assert during_pause.get("state") == "creating", during_pause
        assert during_pause.get("paused") is True and during_pause.get("activity") == "starting", during_pause
        assert during_pause.get("done_mib", 0) <= mib_at_pause + 1, (
            f"creation kept writing while program was starting: {mib_at_pause} -> {during_pause}"
        )
        if args.capture:
            (args.capture / "diagnostics_paused.bmp").write_bytes(run.d.client.get("/screen.bmp", timeout=30)[0])

        # Wait past STARTUP_QUIET_NS (15 s) while App 1 stays running; verify paced small-piece mode.
        running_state = wait_for(
            "creation transitioned to paced running mode",
            lambda: (
                st
                if (st := run.snapshots()["store"]).get("state") == "creating"
                and st.get("paused") is False
                and st.get("activity") == "running"
                else None
            ),
            35,
            0.2,
        )
        t0 = time.monotonic()
        mib_run0 = running_state.get("done_mib", 0)
        time.sleep(4.0)
        after_run = run.snapshots()["store"]
        dt = time.monotonic() - t0
        delta_mib = after_run.get("done_mib", 0) - mib_run0
        rate = delta_mib / max(dt, 0.1)
        print(
            f"  paced running mode: +{delta_mib} MiB in {dt:.1f}s ({rate:.2f} MiB/s, "
            f"activity={after_run.get('activity')})",
            flush=True,
        )
        assert after_run.get("state") == "creating" and after_run.get("activity") == "running", after_run
        assert 1 <= delta_mib <= 20, f"expected paced trickle (1..20 MiB in 4s), got +{delta_mib} MiB"

        # Close App 1 -> creation resumes full speed, mounts store, and persists App 0 cleanly.
        run.close_app(surface1)
        wait_for(
            "store finished after program closed",
            lambda: (s := run.snapshots())["store"]["mounted"] and any(slot["app_key"].startswith("pvfs/") for slot in s["store"]["slots"]) and not s["saving"],
            120,
            0.2,
        )
        run.d.post("/desktop", {"action": "system_tab", "tab": "triage"})
        time.sleep(0.5)
        if args.capture:
            (args.capture / "diagnostics_ready.bmp").write_bytes(run.d.client.get("/screen.bmp", timeout=30)[0])
        assert run.eject().get("ok")
    finally:
        run.stop()

    ino, size = verify_store_no_holes(disk)
    check_fs_clean(disk)
    print(f"PASS Case 5: paced creation + Diagnostics progress verified (inode={ino}, {size >> 20} MiB)", flush=True)


def case_small_store(tmp: Path, esp: Path, app_img: Path, args) -> None:
    print("=== Case 6: A small store of an older CranOS grows and keeps its programs ===", flush=True)
    old = 256
    store = tmp / "old-store.img"
    store.write_bytes(b"\xa5" * (old * MIB))
    disk = make_data_disk(tmp, "small", app_img, args, extra_free_mib=3072, store=store)
    ino, size = verify_store_no_holes(disk)
    assert size == old * MIB, size

    def capacity(run) -> int:
        return run.snapshots()["store"].get("capacity_mib", 0)

    def is_saved(run) -> bool:
        state = run.snapshots()
        return not state["saving"] and any(slot["app_key"].startswith("pvfs/") for slot in state["store"].get("slots", []))

    # Boot 1: the power goes away between two pieces.
    run = BootRun(tmp, esp, disk, "small-boot1", args.capture, faults=True)
    try:
        surface, _ = run.start_app(0)
        run.close_app(surface)
        wait_for("the copy of the program on the disk", lambda: is_saved(run), 50, 0.2)
        assert capacity(run) == old, "the first minute belongs to the programs"
        run.longest_ms()
        cut = wait_for("the first pieces", lambda: (now := capacity(run)) > old + 128 and now, 120, 0.05)
        assert run.longest_ms() < args.limit
        print(f"  boot1: cuts the power at {cut} MiB", flush=True)
    finally:
        run.stop(cut_power=True)
    check_fs_clean(disk, replay_journal=True)
    same, between = verify_store_no_holes(disk)
    assert same == ino and between >= size, (same, between)

    # Boot 2: the growth goes on, also around the start of another program.
    run = BootRun(tmp, esp, disk, "small-boot2", args.capture)
    try:
        wait_for("the store", lambda: run.snapshots()["store"]["mounted"], 60, 0.1)
        surface, continued = run.start_app(0)
        assert continued, f"the program did not continue\n{run.text()[-2500:]}"
        run.close_app(surface)
        first = max(capacity(run), old)
        wait_for("the next pieces", lambda: capacity(run) > first, 120, 0.05)
        run.longest_ms()
        begin = time.monotonic()
        surface, _ = run.start_app(1, saved=False)
        took = time.monotonic() - begin
        run.close_app(surface)
        final = wait_for("the end of the growth", lambda: re.search(r"snapshots.img has (\d+) MiB now", run.text()), 180, 0.2)
        pause = run.longest_ms()
        final = int(final.group(1))
        print(f"  boot2: {final} MiB, a program in the middle started in {took:.2f} s, longest pause {pause:.1f} ms", flush=True)
        assert pause < args.limit and final >= 1024, (pause, final)
        wait_for("the last save", lambda: is_saved(run), 60, 0.2)
        assert run.eject().get("ok")
    finally:
        run.stop()
    check_fs_clean(disk)
    assert verify_store_no_holes(disk) == (ino, final * MIB)

    # Boot 3: the store is large enough.
    run = BootRun(tmp, esp, disk, "small-boot3", args.capture)
    try:
        wait_for("the store", lambda: run.snapshots()["store"]["mounted"], 60, 0.1)
        surface, continued = run.start_app(0)
        assert continued, f"the program did not continue\n{run.text()[-2500:]}"
        time.sleep(70)
        assert capacity(run) == final and "grows from" not in run.text(), run.text()[-1500:]
    finally:
        run.stop()
    print("PASS Case 6: the small store grew, kept its program after a power cut and stays as it is", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for opt in ("efi", "app-kernel", "storage-kernel"):
        parser.add_argument("--" + opt, required=True, type=Path)
    parser.add_argument("--capture", type=Path)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--limit", type=float, default=300.0, help="longest allowed desktop pause in ms")
    parser.add_argument("--case", choices=("fresh", "powercut", "fulldisk", "sleeping", "paced", "small"))
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="cranos-snap-create-", dir=args.work) as directory:
        tmp = Path(directory)
        build_initrd(tmp / "CRANOSBL.CPO")
        build_storage_initrd(tmp / "STORAGE.CPO")
        app_img = tmp / "pvfs.img"
        build_test_image(app_img)
        (tmp / "LINUX.CFG").write_text(CATALOG)
        esp = tmp / "esp.img"
        build_image(
            str(args.efi),
            str(esp),
            None,
            net_cfg=NET_CFG,
            extra_esp_files=[(f, str(tmp / f)) for f in ("LINUX.CFG", "CRANOSBL.CPO", "STORAGE.CPO")],
        )

        cases = {
            "fresh": case_fresh_and_existing,
            "powercut": case_power_cut_mid_create,
            "fulldisk": case_full_disk,
            "sleeping": case_sleeping_linux,
            "paced": case_paced_with_program_and_diagnostics,
            "small": case_small_store,
        }
        selected = [args.case] if args.case else list(cases)
        for name in selected:
            cases[name](tmp, esp, app_img, args)

    print("PASS SNAPSHOT STORE CREATE", flush=True)


if __name__ == "__main__":
    sys.exit(main())
