#!/usr/bin/env python3
"""Check Linux guest drivers in QEMU/KVM with an optional Chrome paint and stereo tests."""
import argparse
import json
import os
from pathlib import Path
import re
import selectors
import statistics
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from linux_app.build import Image

CC = ["cc", "-Wall", "-Wextra", "-Werror", "-O2"]
DRIVERS = ("virtio_mmio", "virtio_blk", "virtio_console", "virtio_gpu",
           "ext4", "overlay", "tun", "fuse", "snd-aloop")


def initrd(work, release, modules_root, audio=False):
    work.mkdir()
    root = work / "initramfs"
    root.mkdir()
    for name in ("dev", "mnt", "proc", "sys", "tmp"):
        (root / name).mkdir()
    subprocess.run([*CC, "-static", HERE / "probe.c", "-o", root / "init"], check=True)
    if audio:
        subprocess.run([*CC, "-DPROBE_AUDIO", HERE / "pixels.c", "-lX11", "-lXtst",
                        "-o", root / "pixels"], check=True)
        subprocess.run([*CC, HERE / "audio.c", "-lasound", "-o", root / "listen"], check=True)
        (root / "pixels").chmod(0o755)
        (root / "listen").chmod(0o755)
        (root / "audio.html").write_bytes((HERE / "page.html").read_bytes())
        (root / "audio.html").chmod(0o644)
    # A stock comparison kernel can require modules. Only copy the matching
    # installed files into the private VM. Never load a module on the host.
    if release:
        tree = (modules_root / "lib/modules" / release).resolve()
        modules = []
        for driver in DRIVERS:
            if audio and driver == "snd-aloop":
                continue  # launch.sh must load it from the image itself
            report = subprocess.check_output(
                ["modprobe", "--show-depends", "-C", "/dev/null", "-d", modules_root,
                 "-S", release, driver], text=True)
            for line in report.splitlines():
                if not line.startswith("insmod "):
                    continue
                path = Path(line.removeprefix("insmod ").strip()).resolve()
                if not path.is_relative_to(tree):
                    raise ValueError("module outside comparison tree")
                name = path.name.removesuffix(".zst")
                if not name.endswith(".ko"):
                    raise ValueError(f"unexpected module compression {path}")
                if name in modules:
                    continue
                modules.append(name)
                if path.suffix == ".zst":
                    subprocess.run(["zstd", "-dq", path, "-o", root / name], check=True)
                else:
                    (root / name).write_bytes(path.read_bytes())
        (root / "load").write_text("".join(f"/{name}\n" for name in modules))
    for directory in [root, *root.iterdir()]:
        if directory.is_dir():
            directory.chmod(0o755)
    archive = work / "probe.cpio"
    entries = [".", *sorted(str(p.relative_to(root)) for p in root.rglob("*"))]
    with archive.open("wb") as out:
        subprocess.run(["cpio", "--quiet", "--owner=0:0", "--format=newc", "-o"],
                       input=("\n".join(entries) + "\n").encode(), cwd=root, stdout=out, check=True)
    return archive


def disk_image(work, chrome, invalid):
    root = work / "tree"
    root.mkdir()
    image = Image(root)
    if chrome:
        image.base(work)
        image.browser(None, None)
        image.put("/usr/lib/ld-linux-x86-64.so.2")
        # Keep the shipped launch, session and Chrome scripts. Only replace
        # the VMMCALL consumer because QEMU does not implement CranOS calls.
        watcher = work / "pixels"
        subprocess.run([*CC, HERE / "pixels.c", "-lX11", "-o", watcher], check=True)
        (root / "x11").unlink()
        image.binary(watcher, "x11")
        image.put(HERE / "page.html", "page.html")
    elif not invalid:
        image.write("etc/cran-guest", "1\n")
    # The host can have a restrictive umask. UID 1000 must traverse the
    # image and read the page. The surrounding temporary directory stays private.
    for directory, _, _ in os.walk(root):
        Path(directory).chmod(0o755)
    if chrome:
        (root / "page.html").chmod(0o644)
    disk = work / "app.ext4"
    with disk.open("wb") as out:
        out.truncate((896 if chrome else 32) << 20)
    subprocess.run(["mkfs.ext4", "-q", "-F", "-d", root, disk], check=True)
    return disk


class Probe:
    """Require complete, ordered serial records, even across short reads."""

    def __init__(self, chrome, invalid, audio=False):
        self.pending = b""
        self.invalid = invalid
        self.expected = [b"INIT", b"READY"]
        if chrome or audio:
            self.expected.extend([b"PAINT", b"CHANGED"])
        if audio:
            self.expected.append(b"AUDIO")
        self.times = {}

    def feed(self, chunk, ms):
        *lines, self.pending = (self.pending + chunk).split(b"\n")
        for line in lines:
            line = line.rstrip(b"\r")
            if b"Kernel panic" in line:
                raise ValueError("kernel panic")
            if not line.startswith(b"PROBE-"):
                continue
            if (self.invalid and self.expected == [b"READY"]
                    and line.startswith(b"PROBE-FAIL missing app marker (")):
                return {"rejected_ms": ms}
            event = self.expected[0]
            suffix = rb" [0-9]+" if event in (b"INIT", b"READY") else b""
            if (self.invalid and event == b"READY") or not re.fullmatch(b"PROBE-" + event + suffix, line):
                raise ValueError("unexpected probe record")
            self.times[event.decode().lower() + "_ms"] = ms
            self.expected.pop(0)
            if not self.expected:
                return self.times


def boot(kernel, archive, disk, chrome, invalid, audio=False):
    cmd = ["qemu-system-x86_64", "-nodefaults", "-machine",
           "microvm,acpi=off,pic=on,pit=on,rtc=on,auto-kernel-cmdline=on",
           "-global", "virtio-mmio.force-legacy=false",
           "-accel", "kvm", "-cpu", "host", "-smp", "2", "-m", "2048",
           "-display", "none", "-no-reboot", "-net", "none", "-serial", "stdio",
           "-kernel", kernel, "-initrd", archive,
           "-append", "console=ttyS0,115200 acpi=off pci=off quiet panic=1 rdinit=/init",
           "-drive", f"file={str(disk).replace(',', ',,')},id=app,if=none,format=raw,readonly=on",
           "-device", "virtio-blk-device,drive=app", "-device", "virtio-gpu-device",
           "-device", "virtio-serial-device,id=first", "-chardev", "null,id=firstport",
           "-device", "virtconsole,bus=first.0,chardev=firstport",
           "-device", "virtio-serial-device,id=second", "-chardev", "null,id=secondport",
           "-device", "virtconsole,bus=second.0,chardev=secondport"]
    probe = Probe(chrome, invalid, audio)
    log = bytearray()
    start = time.monotonic()
    with subprocess.Popen(cmd, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT) as vm:
        try:
            with selectors.DefaultSelector() as selector:
                selector.register(vm.stdout, selectors.EVENT_READ)
                while time.monotonic() - start < 40:
                    if not selector.select(timeout=.25):
                        continue
                    data = os.read(vm.stdout.fileno(), 8192)
                    if not data:
                        break
                    log.extend(data)
                    del log[:-4096]
                    ms = round((time.monotonic() - start) * 1000)
                    try:
                        result = probe.feed(data, ms)
                    except ValueError:
                        break
                    if result:
                        return result
        finally:
            if vm.poll() is None:
                vm.terminate()
                try:
                    vm.wait(timeout=4)
                except subprocess.TimeoutExpired:
                    vm.kill()
                    vm.wait()
    raise RuntimeError("guest did not reach expected state\n" + log[-2200:].decode(errors="replace"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernel", required=True, type=Path, help="Linux x86-64 bzImage")
    parser.add_argument("--release", help="load matching installed modules for a stock comparison")
    parser.add_argument("--compare-kernel", type=Path, help="alternate two guest kernels")
    parser.add_argument("--compare-chrome-audio", type=Path, metavar="IMAGE",
                        help="matching --audio image for the comparison kernel")
    parser.add_argument("--compare-release", help="matching installed modules for the other kernel")
    parser.add_argument("--modules-root", type=Path, default=Path("/"),
                        help="root with lib/modules/<release> for stock kernel(s)")
    parser.add_argument("--runs", type=int, default=1)
    variant = parser.add_mutually_exclusive_group()
    variant.add_argument("--chrome", action="store_true", help="exercise the installed Chrome package")
    variant.add_argument("--chrome-audio", type=Path, metavar="IMAGE",
                         help="test stereo Web Audio in a trusted read-only app image with --audio")
    variant.add_argument("--invalid", action="store_true", help="expect rejection of a missing app marker")
    args = parser.parse_args()
    if args.compare_release and not args.compare_kernel:
        parser.error("--compare-release requires --compare-kernel")
    if args.compare_chrome_audio and not (args.compare_kernel and args.chrome_audio):
        parser.error("--compare-chrome-audio requires --compare-kernel and --chrome-audio")
    if args.chrome_audio and args.compare_kernel and not args.compare_chrome_audio:
        parser.error("--chrome-audio needs a matching --compare-chrome-audio for each kernel comparison")
    kernels = {"candidate": (args.kernel, args.release)}
    if args.compare_kernel:
        kernels["comparison"] = (args.compare_kernel, args.compare_release)
    if args.runs < 1 or any(rel is not None and not re.fullmatch(r"[0-9][a-zA-Z0-9._+-]*", rel)
                            for _, rel in kernels.values()):
        parser.error("expected a positive count and a kernel release name")
    with tempfile.TemporaryDirectory() as temp:
        work = Path(temp)
        audio = args.chrome_audio is not None
        archives = {label: initrd(work / label, rel, args.modules_root.resolve(), audio)
                    for label, (_, rel) in kernels.items()}
        if audio:
            disks = {"candidate": args.chrome_audio.resolve(strict=True)}
            if args.compare_chrome_audio:
                disks["comparison"] = args.compare_chrome_audio.resolve(strict=True)
        else:
            disks = dict.fromkeys(kernels, disk_image(work, args.chrome, args.invalid))
        results = {label: [] for label in kernels}
        for i in range(args.runs):
            for label in (reversed(kernels) if i % 2 else kernels):
                result = boot(kernels[label][0], archives[label], disks[label],
                              args.chrome, args.invalid, audio)
                print(label, json.dumps(result), flush=True)
                results[label].append(result)
        for label, samples in results.items():
            print("PASS QEMU/KVM medians", label, json.dumps({
                key: statistics.median(r[key] for r in samples) for key in samples[0]
            }))


if __name__ == "__main__":
    main()
