#!/usr/bin/env python3
"""End-to-end real 64-bit Linux VM snapshot capture, CoW fork restore, and CRANDSK2 disk test.

Boots CranOS inside QEMU with AMD SVM (`-cpu EPYC,+svm` under TCG or `-enable-kvm -cpu host,+svm`
on AMD hosts), boots a real 64-bit Linux kernel + static `cranos_snap_wait` `/init` inside AMD SVM,
captures a full `CRANSNP2` live snapshot via `VMMCALL(HC_SNAPSHOT_READY)`, then verifies:
1. Clone 1 restores via hardware 2 MiB AMD NPT CoW fork, receives its injected `CRNSCKY1`
   cookie (`gen=1`, fresh UTC clock, RNG, `open_url`, `open_file`), mutates scratch memory,
   and shuts down cleanly without modifying the immutable snapshot.
2. Clone 2 restores from the same snapshot, receives a distinct `gen=2` cookie + distinct RNG,
   and observes the pre-capture scratch value (`0x55aa55aa12345678`) — proving complete memory
   isolation from Clone 1.
3. Clone 3 serializes the live snapshot to `CRANDSK2`, verifies/reloads every 2 MiB chunk from
   the container bytes, restores with `gen=3`, and succeeds identically.
4. Deleting the snapshot returns every 2 MiB physical frame to `FramePool` (`sparse_guest_ram_bytes == 0`).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from make_usb_image import build_image
from test_task_boot import ovmf_paths

NET_CFG = "ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3"


def build_newc_cpio(entries: list[tuple[str, int, bytes]]) -> bytes:
    """Packs `(name, mode, data)` entries into an uncompressed Linux `newc` initramfs archive."""
    out = bytearray()
    ino = 1
    for name, mode, data in entries:
        name_b = name.encode("ascii") + b"\x00"
        hdr = (
            "070701"
            f"{ino:08x}"
            f"{mode:08x}"
            f"{0:08x}"
            f"{0:08x}"
            f"{1:08x}"
            f"{0:08x}"
            f"{len(data):08x}"
            f"{0:08x}"
            f"{0:08x}"
            f"{0:08x}"
            f"{0:08x}"
            f"{len(name_b):08x}"
            f"{0:08x}"
        ).encode("ascii")
        out.extend(hdr)
        out.extend(name_b)
        while len(out) % 4 != 0:
            out.append(0)
        out.extend(data)
        while len(out) % 4 != 0:
            out.append(0)
        ino += 1
    trailer = b"TRAILER!!!\x00"
    hdr = (
        "070701"
        + "00000000" * 11
        + f"{len(trailer):08x}"
        + "00000000"
    ).encode("ascii")
    out.extend(hdr)
    out.extend(trailer)
    while len(out) % 4 != 0:
        out.append(0)
    return bytes(out)


def compile_snap_init(src: Path, out_bin: Path) -> None:
    compiler = shutil.which("gcc") or shutil.which("clang")
    if not compiler:
        raise RuntimeError("neither gcc nor clang found to build static cranos_snap_wait init")
    subprocess.run(
        [compiler, "-O2", "-static", "-Wall", "-Wextra", str(src), "-o", str(out_bin)],
        check=True,
    )


RANDOM = re.compile(r" random=([0-9a-f]+)")


def without_random(serial: str) -> str:
    return RANDOM.sub("", serial)


def find_linux_kernel(explicit: Path | None) -> Path:
    if explicit is not None:
        if not explicit.is_file():
            raise FileNotFoundError(f"kernel not found: {explicit}")
        return explicit
    for candidate in (
        Path("/boot/vmlinuz-linux-lts"),
        Path("/boot/vmlinuz-linux"),
        Path("/boot/vmlinuz"),
    ):
        if candidate.is_file():
            return candidate
    raise FileNotFoundError("no host Linux bzImage found; pass --kernel <path>")


def make_requester(port: int):
    def request(path: str, payload=None, *, method: str | None = None, timeout: float = 180.0):
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        headers = {} if data is None else {"Content-Type": "application/json"}
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}{path}",
            data=data,
            headers=headers,
            method=method or ("GET" if data is None else "POST"),
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    return request


def host_has_amd_svm() -> bool:
    if not os.access("/dev/kvm", os.R_OK | os.W_OK):
        return False
    try:
        cpuinfo = Path("/proc/cpuinfo").read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return False
    return "AuthenticAMD" in cpuinfo and " svm " in f" {cpuinfo} "


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--efi", required=True, type=Path)
    parser.add_argument("--kernel", type=Path, default=None, help="64-bit Linux bzImage path")
    parser.add_argument("--snap-src", type=Path, default=ROOT / "scripts/linux_app/cranos_snap_wait.c")
    parser.add_argument("--tcg", action="store_true", help="force QEMU TCG AMD EPYC,+svm emulation")
    args = parser.parse_args()

    bzimage = find_linux_kernel(args.kernel)
    use_kvm = (not args.tcg) and host_has_amd_svm()

    with tempfile.TemporaryDirectory(prefix="cranos-linux-snap-") as folder:
        tmp = Path(folder)
        init_bin = tmp / "init"
        compile_snap_init(args.snap_src, init_bin)
        initrd = tmp / "SNAPINIT.CPO"
        initrd.write_bytes(build_newc_cpio([("init", 0o100755, init_bin.read_bytes())]))

        esp = tmp / "esp.img"
        build_image(
            str(args.efi),
            str(esp),
            None,
            self_test=False,
            net_cfg=NET_CFG,
            extra_esp_files=[
                ("VMLINUZ", str(bzimage)),
                ("SNAPINIT.CPO", str(initrd)),
            ],
        )

        code, template = ovmf_paths()
        variables = tmp / "vars.fd"
        shutil.copyfile(template, variables)
        log = tmp / "serial.log"
        log.write_text("")

        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            port = sock.getsockname()[1]

        accel = (
            ["-enable-kvm", "-cpu", "host,+svm"]
            if use_kvm
            else ["-accel", "tcg,thread=multi", "-cpu", "EPYC,+svm"]
        )
        cmd = [
            "qemu-system-x86_64",
            "-machine", "q35",
            *accel,
            "-m", "4096",
            "-smp", "2",
            "-drive", f"if=pflash,format=raw,readonly=on,file={code}",
            "-drive", f"if=pflash,format=raw,file={variables}",
            "-drive", f"id=esp,if=none,format=raw,file={esp}",
            "-device", "nvme,drive=esp,serial=SNAPTEST",
            "-netdev", f"user,id=n,restrict=on,hostfwd=tcp:127.0.0.1:{port}-:8080",
            "-device", "e1000,netdev=n,id=ethernet,bus=pcie.0",
            "-vga", "std",
            "-display", "none",
            "-serial", f"file:{log}",
            "-monitor", "none",
            "-no-reboot",
        ]
        proc = subprocess.Popen(cmd)
        try:
            request = make_requester(port)
            # Wait for HTTP /health
            deadline = time.monotonic() + (90.0 if not use_kvm else 20.0)
            healthy = False
            while time.monotonic() < deadline and proc.poll() is None:
                try:
                    h = request("/health", timeout=2.0)
                    if h.get("status") == "ok":
                        healthy = True
                        break
                except Exception:
                    time.sleep(0.25)
            if not healthy:
                serial_tail = log.read_text(errors="replace")[-2000:]
                raise RuntimeError(f"CranOS HTTP did not become ready:\n{serial_tail}")

            vm = request("/vm/status", timeout=5.0)
            assert vm.get("ready_for_vmrun") is True, f"AMD SVM unavailable in QEMU: {vm}"
            print(f"[svm] ready vendor={vm['vendor']} nasid={vm['nasid']} kvm={use_kvm}", flush=True)

            # 0. Sanity-check hardware 2 MiB CoW snapshot bench first.
            bench = request("/vm/snapshot/bench", {"keep": False}, timeout=30.0)
            assert bench.get("ok") is True, f"CoW bench failed: {bench}"
            pcow = bench.get("parallel_cow") or {}
            assert pcow.get("ok") is True and pcow.get("workers") == 2 and pcow.get("barrier_timeouts") == 0, f"Parallel CoW race check failed: {pcow}"
            assert pcow.get("same_cow_exact_frame") is True and pcow.get("span_detected") is True, pcow
            assert pcow.get("span_cleared") is True and pcow.get("span_private_kept") is True, pcow
            assert pcow.get("same_demand_exact_frame") is True, pcow
            print(
                f"[bench] ok capture_us={bench['capture_us']} "
                f"c1_fork_us={bench['clones'][0]['fork_us']} "
                f"c2_fork_us={bench['clones'][1]['fork_us']} "
                f"parallel_cow=workers:{pcow.get('workers')},timeouts:{pcow.get('barrier_timeouts')},ok:{pcow.get('ok')}",
                flush=True,
            )

            # 1. Capture a real 64-bit Linux userspace snapshot via HC_SNAPSHOT_READY.
            cap_timeout = 30000 if use_kvm else 60000
            cap = request(
                "/vm/snapshot/capture",
                {
                    "name": "linux-test",
                    "kernel": "/EFI/cranos/VMLINUZ",
                    "initrd": "/EFI/cranos/SNAPINIT.CPO",
                    "mem_mib": 256,
                    "timeout_ms": cap_timeout,
                },
                timeout=180.0,
            )
            assert cap.get("ok") is True, f"capture failed: {cap}"
            assert cap["chunks"] > 0, cap
            assert cap["cookie_gpa"] != "0x0", cap
            print(
                f"[capture] ok total_ms={cap['total_ms']} capture_us={cap['capture_us']} "
                f"chunks={cap['chunks']} ({cap['footprint_mib']} MiB) cookie_gpa={cap['cookie_gpa']} "
                f"rip={cap['vcpu_rip']}",
                flush=True,
            )

            listing = request("/vm/snapshots", timeout=5.0)
            snap_entry = next(
                (s for s in listing.get("snapshots", []) if s["name"] == "linux-test"),
                None,
            )
            assert snap_entry is not None, listing
            assert snap_entry["version"] == 2 and snap_entry["has_platform"] is True, snap_entry
            assert listing["snapshot_bytes"] == snap_entry["footprint_mib"] << 20, listing

            # 2. Restore Clone 1 with Google URL + first file grant.
            rst_timeout = 15000 if use_kvm else 60000
            c1 = request(
                "/vm/snapshot/restore",
                {
                    "name": "linux-test",
                    "open_url": "https://www.google.com",
                    "open_file": "/grants/first.pdf",
                    "timeout_ms": rst_timeout,
                },
                timeout=90.0,
            )
            assert c1.get("ok") is True, f"clone 1 failed: {c1}"
            assert c1["snapshot_intact"] is True and c1["shutdown"] == 0, c1
            assert "SNAP_CLONE_OK gen=1 " in c1["serial"], c1
            assert "url=https://www.google.com " in c1["serial"], c1
            assert "file=/grants/first.pdf " in c1["serial"], c1
            # The saved memory has TZ from its own start. The desktop has UTC. A program with TZ of its
            # own keeps this zone, because nobody can change the environment of a running program.
            assert " zone=UTC+0000 kept=UTC+0000 kept_tz=OLD-0300 " in without_random(c1["serial"]), c1
            assert "before=55aa55aa12345678 after=cafe000000000001" in c1["serial"], c1
            print(
                f"[clone1] ok fork_us={c1['fork_us']} total_us={c1['total_us']} "
                f"cow_faults={c1['cow_faults']} exits={c1['exits']}",
                flush=True,
            )

            # The person chose another city after the save. Each wake gets the zone of today.
            request("/config", {"time_zone": "Asia/Tokyo"})

            # 3. Restore Clone 2 — must NOT observe Clone 1's scratch mutation, and must get fresh RNG.
            c2 = request(
                "/vm/snapshot/restore",
                {
                    "name": "linux-test",
                    "open_url": "https://example.org",
                    "open_file": "/grants/second.txt",
                    "timeout_ms": rst_timeout,
                },
                timeout=90.0,
            )
            assert c2.get("ok") is True, f"clone 2 failed: {c2}"
            assert c2["snapshot_intact"] is True and c2["shutdown"] == 0, c2
            assert c2["rng0"] != c1["rng0"], (c1["rng0"], c2["rng0"])
            assert "SNAP_CLONE_OK gen=2 " in c2["serial"], c2
            assert "url=https://example.org " in c2["serial"], c2
            assert "file=/grants/second.txt " in c2["serial"], c2
            assert " zone=JST+0900 kept=JST+0900 kept_tz=OLD-0300 " in without_random(c2["serial"]), c2
            assert "before=55aa55aa12345678 after=cafe000000000002" in c2["serial"], c2
            print(
                f"[clone2] ok fork_us={c2['fork_us']} total_us={c2['total_us']} "
                f"cow_faults={c2['cow_faults']} exits={c2['exits']} isolated=true",
                flush=True,
            )

            # 4. Restore Clone 3 via full CRANDSK2 persistent disk container round-trip!
            c3 = request(
                "/vm/snapshot/restore",
                {
                    "name": "linux-test",
                    "open_url": "https://www.google.com/search?q=cranos",
                    "open_file": "/grants/cold.bin",
                    "disk_roundtrip": True,
                    "timeout_ms": rst_timeout,
                },
                timeout=90.0,
            )
            assert c3.get("ok") is True, f"clone 3 disk roundtrip failed: {c3}"
            assert c3["disk_roundtrip"] is True and c3["disk_bytes"] > 0, c3
            assert c3["snapshot_intact"] is True and c3["shutdown"] == 0, c3
            assert "SNAP_CLONE_OK gen=3 " in c3["serial"], c3
            assert "url=https://www.google.com/search?q=cranos " in c3["serial"], c3
            assert "file=/grants/cold.bin " in c3["serial"], c3
            assert " zone=JST+0900 kept=JST+0900 kept_tz=OLD-0300 " in without_random(c3["serial"]), c3
            assert "before=55aa55aa12345678 after=cafe000000000003" in c3["serial"], c3
            print(
                f"[clone3-disk] ok fork_us={c3['fork_us']} total_us={c3['total_us']} "
                f"disk_bytes={c3['disk_bytes']} encode_us={c3['disk_encode_us']} "
                f"decode_us={c3['disk_decode_us']}",
                flush=True,
            )

            # Each clone asked Linux for random bytes right after its wake. So did two programs that
            # already ran at the save. Equal bytes would give equal keys for TLS.
            drawn = [RANDOM.findall(c["serial"]) for c in (c1, c2, c3)]
            print(f"[random] {drawn}", flush=True)
            assert [len(own) for own in drawn] == [3, 3, 3], drawn
            assert len({number for own in drawn for number in own}) == 9, f"clones share random bytes: {drawn}"

            # 5. Delete snapshot and assert 100% FramePool reclamation (zero leaks).
            deleted = request("/vm/snapshots", {"name": "linux-test"}, method="DELETE", timeout=10.0)
            assert deleted.get("removed") == 1, deleted
            assert deleted["snapshots"]["sparse_guest_ram_bytes"] == 0, deleted
            assert deleted["snapshots"]["snapshot_bytes"] == 0, deleted
            print("LINUX_SNAPSHOT_BOOT_PASS", flush=True)
        except Exception:
            if log.exists():
                print("=== CRANOS SERIAL LOG ===", file=sys.stderr, flush=True)
                print(log.read_text(errors="replace")[-4000:], file=sys.stderr, flush=True)
            raise
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()


if __name__ == "__main__":
    main()
