#!/usr/bin/env python3
"""A stored guest gets its disks after the wake, its timers go on, and it rests when nothing runs.

CranOS stores one booted Linux without a disk and gives each copy the disks of its program. QEMU does
the same here: it stores a guest without disks and loads its memory into two machines with disks.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import selectors
import socket
import subprocess
import tempfile
import time

HERE = Path(__file__).resolve().parent
# The first two devices of a QEMU microvm.
DEVICES = "virtio_mmio.device=512@0xfeb00000:5 virtio_mmio.device=512@0xfeb00200:6"


RATE = """
#include <stdio.h>
#include <time.h>
#include <x86intrin.h>
int main(void) {
    struct timespec a, b, wait = {.tv_nsec = 200000000};
    clock_gettime(CLOCK_MONOTONIC_RAW, &a);
    unsigned long long from = __rdtsc();
    nanosleep(&wait, NULL);
    clock_gettime(CLOCK_MONOTONIC_RAW, &b);
    unsigned long long cycles = __rdtsc() - from;
    printf("%llu", cycles * 1000000 / ((b.tv_sec - a.tv_sec) * 1000000000ULL + b.tv_nsec - a.tv_nsec));
}
"""


def tsc_khz(tmp):
    """CranOS gives this rate to each guest."""
    subprocess.run(["cc", "-O2", "-x", "c", "-", "-o", tmp / "rate"], input=RATE, text=True, check=True)
    return int(subprocess.run([tmp / "rate"], capture_output=True, text=True, check=True).stdout)


def start_disk(tmp, program="late.c"):
    root = tmp / "root"
    for name in ("dev", "image", "proc", "sys", "work"):
        (root / name).mkdir(parents=True)
    subprocess.run(["cc", "-static", "-O2", "-Wall", "-Wextra", "-Werror", HERE / program, "-o", root / "init"], check=True)
    names = "\n".join([".", *sorted(str(path.relative_to(root)) for path in root.rglob("*"))]) + "\n"
    archive = tmp / "start.cpio"
    with archive.open("wb") as out:
        subprocess.run(["cpio", "--quiet", "--owner=0:0", "--format=newc", "-o"], input=names.encode(), cwd=root, stdout=out, check=True)
    return archive


def disk(path, name, *options):
    tree = path.with_name(path.name + ".tree")
    tree.mkdir()
    (tree / "name").write_text(name)
    with path.open("wb") as out:
        out.truncate(16 << 20)
    subprocess.run(["mkfs.ext4", "-q", "-F", *options, "-d", tree, path], check=True)
    return path


class Machine:
    def __init__(self, args, rate, cpus, tmp, archive, *more):
        self.monitor = tmp / "monitor"
        self.monitor.unlink(missing_ok=True)
        self.log = ""
        self.vm = subprocess.Popen(
            ["qemu-system-x86_64", "-nodefaults", "-no-user-config",
             "-machine", "microvm,acpi=off,pic=on,pit=on,rtc=on,auto-kernel-cmdline=off",
             "-global", "virtio-mmio.force-legacy=false", "-accel", args.accel, "-cpu", args.cpu, "-smp", str(cpus), "-m", "256",
             "-display", "none", "-no-reboot", "-serial", "stdio", "-monitor", f"unix:{self.monitor},server,nowait",
             "-kernel", args.kernel, "-initrd", archive,
             "-append", f"console=ttyS0,115200 acpi=off pci=off quiet panic=1 tsc=reliable tsc_early_khz={rate} rdinit=/init {DEVICES}", *more],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.vm.kill()
        self.vm.wait()

    def until(self, mark, say=b"", seconds=90):
        """Waits for a line of the guest. It repeats `say`, because QEMU loses input while it loads a guest."""
        end = time.monotonic() + seconds
        with selectors.DefaultSelector() as selector:
            selector.register(self.vm.stdout, selectors.EVENT_READ)
            while time.monotonic() < end and "LATE-FAIL" not in self.log:
                self.vm.stdin.write(say)
                self.vm.stdin.flush()
                if selector.select(timeout=.25):
                    data = self.vm.stdout.read1(4096)
                    if not data:
                        break
                    self.log += data.decode(errors="replace")
                if found := re.search(mark + r"\r?\n", self.log):
                    return found
        raise RuntimeError(f"no {mark} from the guest\n{self.log[-3000:]}")

    def store(self, file):
        with socket.socket(socket.AF_UNIX) as line:
            line.connect(str(self.monitor))
            line.settimeout(60)
            line.sendall(f'migrate "exec:cat > {file}"\nquit\n'.encode())
            while line.recv(4096):
                pass
        self.vm.wait(timeout=60)


def _run_copy(args, khz, cpus, archive, stored, work_dir, name):
    run_dir = work_dir / name
    run_dir.mkdir()
    # The orphan file has 256 blocks here. An image of a few GiB has so many.
    image = disk(run_dir / f"{name}-{cpus}.image", name, "-b", "4096", "-O", "orphan_file", "-E", "orphan_file_size=1M")
    work = disk(run_dir / f"{name}-{cpus}.work", "")
    with Machine(args, khz, cpus, run_dir, archive, "-incoming", f"exec:cat {stored}",
                 "-drive", f"file={image},id=image,if=none,format=raw,readonly=on",
                 "-device", "virtio-blk-device,drive=image,bus=virtio-mmio-bus.0",
                 "-drive", f"file={work},id=work,if=none,format=raw",
                 "-device", "virtio-blk-device,drive=work,bus=virtio-mmio-bus.1") as machine:
        took, clock, rate, reads = machine.until(r"LATE-DONE (\d+) (\S+) (\d+) (\d+)", b"w\n").groups()
    copy = subprocess.run(["debugfs", "-R", "cat /copy", work], capture_output=True, text=True, check=True).stdout
    assert copy == name, (copy, name)
    # The tick of a busy processor is 250 times in a second.
    assert clock == "tsc" and int(rate) < 50, (clock, rate)
    assert int(reads) < 64, f"the mount of the image needed {reads} reads"
    return [
        f"PASS the {name} copy read its own image and wrote its own disk, {int(took) / 1000:.1f} ms for both disks, "
        f"{reads} reads for the mount of the image",
        f"     a sleep from before the wake ended, {rate} ticks in a second for each idle processor, clock {clock}",
    ]


def _run_cpus(args, khz, archive, tmp, cpus):
    work_dir = tmp / f"cpus-{cpus}"
    work_dir.mkdir()
    stored = work_dir / "stored"
    with Machine(args, khz, cpus, work_dir, archive) as machine:
        machine.until("LATE-STORE")
        machine.store(stored)
    lines = [f"PASS a guest without disks and {cpus} processors was stored, {stored.stat().st_size >> 20} MiB"]
    names = ("first", "second") if cpus == 2 else ("first",)
    if len(names) == 1:
        lines.extend(_run_copy(args, khz, cpus, archive, stored, work_dir, names[0]))
    else:
        with ThreadPoolExecutor(max_workers=len(names)) as pool:
            for part in pool.map(lambda n: _run_copy(args, khz, cpus, archive, stored, work_dir, n), names):
                lines.extend(part)
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernel", type=Path, required=True)
    parser.add_argument("--accel", default="kvm")
    parser.add_argument("--cpu", default="host")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        archive, khz = start_disk(tmp), tsc_khz(tmp)
        with ThreadPoolExecutor(max_workers=3) as pool:
            for lines in pool.map(lambda c: _run_cpus(args, khz, archive, tmp, c), (1, 2, 3)):
                for line in lines:
                    print(line, flush=True)


if __name__ == "__main__":
    main()
