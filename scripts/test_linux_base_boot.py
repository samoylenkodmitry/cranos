#!/usr/bin/env python3
"""Start two unrelated images from one empty Linux checkpoint under nested AMD SVM.

The first boot runs no application. The second has no RAM from the first. Each
disk contains only one of the two launch scripts. Both write the same private
path, so a shared writable guest or a stale mounted root fails this test. The second boot also runs
check_running.py, the check of a CranOS that runs on real hardware. Its other parts need a stored Windows and a
graphics card.

With --service the first program uses the graphics card. CranOS then starts the graphics service of
gpu_service/build_software.py. The service takes two of the seven cores for guests. The stored Linux keeps its
seven processors. Both programs keep the processors of their settings.
"""
import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

from cranos_ctl import CranosClient
from linux_guest import start_entry, surfaces
from make_usb_image import build_image
from test_base_template_boot import build_multi_image_disk, wait_visible_app, write_xcalc_app
from test_close_copy_boot import wait_for
from test_pooled_vfs_boot import NET_CFG, build_initrd, build_storage_initrd, start_qemu, wait_present, wait_storage_ready
from test_rust_app import Desktop
from test_work_day_boot import container_source

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "linux_app"))
from build import Image

KEY = "base:@linux"
NAMES = ("first", "second", "wine")
COLORS = ((255, 0, 135), (0, 224, 118))
RECORD = re.compile(r"\[start\] first picture after (\d+) ms: guest runs (\d+), first read (\d+), "
                    r"window [-\d]+, (\d+) reads with (\d+) KiB took (\d+) ms, processors worked (\d+) ms, "
                    r"(\d+) runs of the guest (\d+) ms, (\d+) copies of 2 MiB (\d+) ms, (\d+) empty 2 MiB (\d+) ms, "
                    r"(\d+) short waits (\d+) ms, (\d+) reads waited for the desktop core (\d+) ms")


class GuestImage(Image):
    def module(self, release, name):
        # The managed kernel has overlayfs built in. Never copy a host module.
        assert name == "overlay"



def make_program(tmp, name):
    root = tmp / name
    image = GuestImage(root)
    image.base(tmp)
    if name == "wine":
        image.wine(None, None, [], [], None)
        image.write("apps/wine.x11", "")
        script = root / "apps/wine.sh"
        script.write_text("export CRANOS_WINE_EXE=/usr/lib/wine/x86_64-windows/notepad.exe\n"
                          "export CRANOS_WINE_X11=1\n" + script.read_text())
    else:
        image.calculator()
        color = "#%02x%02x%02x" % COLORS[NAMES.index(name)]
        last_cpu = 5 if name == "first" else 1
        mem_max = "max" if name == "first" else str(1024 << 20)
        write_xcalc_app(root, name, color, "540x580+285+60",
                        f"[[ $(</proc/self/status) =~ Cpus_allowed_list:[[:space:]]+0-{last_cpu}[[:space:]] ]]\n"
                        f"[[ $(</sys/fs/cgroup/container/memory.max) == {mem_max} ]]\n"
                        "[[ $(</sys/kernel/rcu_expedited) == 1 ]]\n"
                        f"test ! -e /tmp/clone-owner\necho {name} >/tmp/clone-owner")
    if name == "second":
        subprocess.run(["cc", "-O2", "-Wall", "-Wextra", "-Werror", HERE / "test_unsaved.c", "-lX11",
                        "-o", tmp / "test_unsaved"], check=True)
        image.binary(tmp / "test_unsaved", "usr/bin/test_unsaved")
        image.write("apps/asks.sh", "cd /tmp\nexec /usr/bin/test_unsaved asks\n")
        image.write("apps/asks.x11", "")
    path = tmp / f"{name}.img"
    with path.open("wb") as out:
        out.truncate((3072 if name == "wine" else 512) << 20)
    subprocess.run(["mkfs.ext4", "-q", "-F", "-d", root, path], check=True)
    shutil.rmtree(root)
    return path


def checkpoint(desktop):
    state = desktop.get("/vm/snapshots")
    return next((s for s in state["store"].get("slots", []) if s["app_key"] == KEY), None)


def launch(desktop, log, index, control=False):
    offset = log.stat().st_size
    start = time.monotonic()
    surface = start_entry(desktop, index)
    if index < len(COLORS):
        _, visible_ms, _, _ = wait_visible_app(desktop, surface, COLORS[index], NAMES[index],
                                              t0=start, max_rtt_ms=3000, timeout_s=60)
        elapsed = visible_ms / 1000
    else:
        wait_present(desktop, surface, max_rtt_ms=3000, timeout_s=90)
        elapsed = time.monotonic() - start
    lines = log.read_bytes()[offset:].decode(errors="replace")
    source = container_source(lines, NAMES[index])
    if control:
        assert source == "cold", lines[-2000:]
        assert "forked '" not in lines and "launching" in lines, lines[-2000:]
        print(f"CONTROL {NAMES[index]} booted Linux, first frame after {elapsed:.3f} s", flush=True)
    else:
        assert source == "stored container", lines[-2000:]
        assert f"forked '{KEY}'" in lines, lines[-2000:]
        apps = [line for line in lines.splitlines() if "[guest-smp]" in line]
        assert apps and not any("launching " in line for line in apps), lines[-2000:]
        assert "[guest-boot-ms] role=app" not in lines, lines[-2000:]
        print(f"PASS {NAMES[index]} used {KEY}, first frame after {elapsed:.3f} s", flush=True)
        check_record(log, offset, elapsed * 1000)
    return surface


def check_record(log, offset, elapsed_ms):
    """CranOS writes the steps of the start after the first picture. Their order and their sizes must fit."""
    wait_for("record of the start", lambda: RECORD.search(log.read_bytes()[offset:].decode(errors="replace")), 5)
    line = RECORD.search(log.read_bytes()[offset:].decode(errors="replace"))
    picture, runs, read, reads, kib, waited, worked, entries, inside, copies, copied, _, emptied, _, idle, taken, queued = map(
        int, line.groups())
    assert runs <= read <= picture <= elapsed_ms + 50, line[0]
    assert reads and kib and worked and waited <= picture, line[0]
    assert 0 < taken <= reads and queued <= waited, line[0]
    # The work of a processor counts at the end of its turn, and its parts count at once.
    assert entries and copies and 0 < inside + idle <= worked + 50 and copied + emptied <= worked + waited, line[0]
    print(line[0], flush=True)


def check_cores(log):
    """The first program has started the graphics service, so the pool lost two cores."""
    trace = log.read_text(errors="replace")
    service, pool = trace.index("[gpu-service] launching 2-vCPU"), "7-vCPU Linux guest on shared AP pool (pool_cap="
    assert service < trace.index(f"forked '{KEY}'"), trace[-3000:]
    assert trace[service:].count(f"restoring {pool}5)") == 2, trace[-3000:]
    print("PASS a service with two cores changes no start", flush=True)


def check_rest(desktop, log):
    """The first processor of the graphics service has work only during a request. It sleeps for up to 100 ms at a time."""
    first = int(re.search(r"\[gpu-service\] launching 2-vCPU .*vcpu0_apic=(\d+)", log.read_text(errors="replace"))[1])

    def wakes():
        return next(core["sleep_returns"] for core in desktop.get("/vm/status")["core_idle"] if core["apic"] == first)

    def rests():
        before, began = wakes(), time.monotonic()
        time.sleep(4)
        rates.append(round((wakes() - before) / (time.monotonic() - began)))
        return rates[-1] <= 30

    rates = []
    try:
        wait_for("rest of the graphics service", rests, 60)
    finally:
        print(f"wakes per second of the graphics service at rest: {rates}", flush=True)
    print("PASS the first processor of the graphics service sleeps at rest", flush=True)


def check_running(port, tmp, *words):
    """Run the check of a running CranOS. Return its exit code and its output."""
    done = subprocess.run([sys.executable, Path(__file__).with_name("check_running.py"), "--host", "127.0.0.1",
                           "--port", str(port), "--folder", tmp / "running", "--linux",
                           "Calculator second", "--starts", "1", "--version", "emulator", *words], text=True, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, timeout=300, env={**os.environ, "CRANOS_TOKEN": ""})
    print(done.stdout, flush=True)
    return done.returncode, done.stdout


def exercise(tmp, args, stored):
    proc, port, log = start_qemu(tmp, tmp / "esp.img", tmp / "data.img", cpus=8,
                                 # CranOS prepares a program only with 4 GiB of free memory.
                                 memory_mib=16384)
    try:
        desktop = Desktop(CranosClient("127.0.0.1", port), args.capture)
        wait_storage_ready(desktop)
        if args.control:
            assert not checkpoint(desktop)
            launch(desktop, log, 0, control=True)
            return
        if stored is None:
            slot = wait_for("diskless Linux on NVMe", lambda: checkpoint(desktop), 90)
            assert slot["home_write_seq"] == 0
            print(f"PASS stored {slot['mib']} MiB before any app ran", flush=True)
            return slot
        first = launch(desktop, log, 0)
        second = launch(desktop, log, 1)
        if args.service:
            check_cores(log)
            check_rest(desktop, log)
        assert first != second and {first, second} <= surfaces(desktop.get("/vm/window"))
        desktop.post("/desktop", dict(action="focus", app="guest", surface_id=first))
        wait_visible_app(desktop, first, COLORS[0], "refocus", t0=time.monotonic(), max_rtt_ms=3000)
        desktop.post("/desktop", dict(action="close", app="guest", surface_id=first))
        wait_for("first exit", lambda: first not in surfaces(desktop.get("/vm/window")))
        assert second in surfaces(desktop.get("/vm/window"))
        wait_visible_app(desktop, second, COLORS[1], "survivor", t0=time.monotonic(), max_rtt_ms=3000)
        if args.wine:
            launch(desktop, log, 2)
        assert checkpoint(desktop) == stored
        trace = log.read_text(errors="replace")
        assert "[linux-base] preparing" not in trace and "[linux-base] ready from storage" in trace, trace[-2000:]
        assert trace.count(f"forked '{KEY}'") == 2 + int(args.wine)
        for surface in surfaces(desktop.get("/vm/window")):
            desktop.post("/desktop", dict(action="close", app="guest", surface_id=surface))
        wait_for("end of the programs", lambda: not surfaces(desktop.get("/vm/window")))
        # The close kept the memory of the program. The check must not continue it, because its end deletes it.
        code, text = check_running(port, tmp, "--need", "linux")
        assert code == 1 and "for a person" in text, "the check used the kept memory of a person"
        name = "app:second/second"
        assert name in {copy["name"] for copy in desktop.get("/vm/snapshots")["snapshots"]}, "the memory is gone"
        desktop.client.delete("/vm/snapshots", {"name": name})
        code, text = check_running(port, tmp, "--need", "linux")
        assert code == 0, "the check of a running CranOS failed"
        # Each new process of a guest asks for the abilities of the processor about 46 times. A start with
        # 85 processes had 3959 of these questions.
        questions = [int(count) for count in re.findall(r"stops of the guest: .*?cpuid (\d+)", text)]
        assert questions and max(questions) < 1500, f"a start of a program runs many processes: {questions}"
        # This program keeps its window while it has a text. The check must press the button of CranOS.
        code, text = check_running(port, tmp, "--linux", "Program with a question", "--need", "linux")
        assert code == 0, "the check did not end a program that asks about its text"
        # The entry of a person can have a home. The check must use an own entry and remove it again.
        index = next(i for i, e in enumerate(desktop.get("/config")["catalog"]) if e["label"] == "Calculator second")
        desktop.post("/config/containers", dict(action="upsert", index=index, home_dir="/vol0/homes/second", render="venus"))
        before = desktop.get("/config")["catalog"]
        code, text = check_running(port, tmp, "--linux", "Program with a question",
                                   "--prepare", "Calculator second", "--need", "linux,prepare")
        assert code == 0 and "prepared Linux program, click" in text, "the check of a prepared program failed"
        assert desktop.get("/config")["catalog"] == before, "the check changed the launcher"
        assert name not in {f"app:{slot['app_key']}" for slot in desktop.get("/vm/snapshots")["store"]["slots"]}
        print("PASS check_running.py, also with a prepared program, beside a kept program and with a program that asks",
              flush=True)
        at = log.stat().st_size
        desktop.client.delete("/vm/snapshots", {})
        wait_for("a new stored Linux without a restart",
                 lambda: b"persisted '" + KEY.encode() + b"'" in log.read_bytes()[at:] and checkpoint(desktop))
        print("PASS CranOS makes a new stored Linux after a person deleted all saved memory", flush=True)
        print("PASS independent containers after power-off, zero new Linux boots", flush=True)
    finally:
        proc.terminate()
        proc.wait(timeout=20)
        shutil.copyfile(log, args.capture / ("cold.log" if stored else "prepare.log"))
        if (tmp / "running").exists():
            shutil.copytree(tmp / "running", args.capture / "running", dirs_exist_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wine", action="store_true", help="also run Wine Notepad from a third app disk")
    parser.add_argument("--control", action="store_true", help="verify that an older EFI starts Linux at the click")
    parser.add_argument("--service", type=Path, help="graphics service image that draws with the processor")
    parser.add_argument("--initrd", type=Path, help="the start image with the graphics modules, for --service")
    for flag in ("efi", "app-kernel", "storage-kernel", "capture"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    args.capture.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="cranos-linux-base-") as directory:
        tmp = Path(directory)
        if args.initrd:
            shutil.copyfile(args.initrd, tmp / "CRANOSBL.CPO")
        else:
            build_initrd(tmp / "CRANOSBL.CPO")
        build_storage_initrd(tmp / "STORAGE.CPO")
        names = NAMES if args.wine else NAMES[:2]
        images = [make_program(tmp, name) for name in names]

        def install(catalog):
            card = "+render=venus" if args.service else ""
            rows = [f"first first+vcpus=6{card} Calculator first", "second second+ram=1024+vcpus=2 Calculator second",
                    "wine wine Wine Notepad"]
            rows = rows[:len(catalog)] + ["second asks Program with a question"] * (len(catalog) > 1)
            (tmp / "LINUX.CFG").write_text("".join(row + "\n" for row in rows))
            build_image(str(args.efi), str(tmp / "esp.img"), None, net_cfg=NET_CFG, extra_esp_files=[
                (name, str(tmp / name)) for name in ("LINUX.CFG", "CRANOSBL.CPO", "STORAGE.CPO")])

        install(names[:1])
        store = tmp / "snapshots.img"
        with store.open("wb") as out:
            for _ in range(1024):
                out.write(b"\1" * (1 << 20))
        service = tmp / "software-gpu-service.img"
        if args.service:
            shutil.copyfile(args.service, service)
        files = images + [store] + [service] * bool(args.service)
        build_multi_image_disk(files, tmp / "data.img", tmp / "root", args.app_kernel, args.storage_kernel)
        stored = exercise(tmp, args, None)
        if not args.control:
            # Publish the other apps only after a full power-off. The NVMe stays intact.
            install(names)
            exercise(tmp, args, stored)


if __name__ == "__main__":
    main()
