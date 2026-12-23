#!/usr/bin/env python3
"""Exercise Terminal, native compilation and persisted execution without any NIC.

Both boots use the release EFI in a disposable air-gapped ESP. QEMU exposes
neither nested virtualization nor a Linux disk. Only the first boot can see
the compiler volume. COM1 supplies keyboard events to the actual desktop.
"""
import argparse
from contextlib import contextmanager
import hashlib
import json
import mmap
import os
from pathlib import Path
import re
import select
import shutil
import struct
import subprocess
import tempfile
import time

from make_usb_image import build_image
from test_task_boot import ovmf_paths


class Console:
    def __init__(self, proc):
        self.proc = proc
        self.log = b""
        self.pos = 0

    def expect(self, pattern, timeout=30):
        stop = time.monotonic() + timeout
        while True:
            if b"BdsDxe: No bootable option" in self.log:
                raise AssertionError("OVMF could not start the EFI loader")
            hit = re.search(pattern, self.log[self.pos:])
            if hit:
                self.pos += hit.end()
                return hit
            remaining = stop - time.monotonic()
            if remaining <= 0 or not select.select([self.proc.stdout], [], [], remaining)[0]:
                raise AssertionError(f"no serial response matching {pattern!r}")
            data = os.read(self.proc.stdout.fileno(), 8192)
            if not data:
                raise AssertionError("QEMU stopped before the test completed")
            self.log += data

    def command(self, command, reply, timeout=30):
        # Ctrl+T opens Terminal. Wait for its first visible frame before typing.
        # An already focused window produces no new desktop summary.
        self.proc.stdin.write(b"\x14")
        if b'"Terminal"@(' in self.log:
            time.sleep(0.2)
        else:
            self.expect(rb'\[cranpose-host\] desktop active=Window\([^\r\n]*"Terminal"@\([^\r\n)]*,v=1\)', timeout)
        # Pace the input to fit the 16550 receive FIFO.
        for byte in command.encode("ascii") + b"\r":
            self.proc.stdin.write(bytes([byte]))
            time.sleep(0.008)
        return self.expect(reply, timeout)

    def scan(self, pin, expected):
        start = self.command("toolchain verify " + pin, rb"\[terminal\] toolchain (\d+) running")
        ident = start[1].decode()
        stop = time.monotonic() + 180
        while time.monotonic() < stop:
            scan = self.command(
                f"toolchain status {ident}",
                rb"\[terminal\] toolchain " + start[1] + rb" (\w+)\r?\n",
            )
            if scan[1] != b"running":
                assert scan[1] == expected, scan[1]
                return
        raise AssertionError("scan timed out")

    def app(self, action, *, success=True, **args):
        text = json.dumps(dict(action=action, name="OfflineCount", **args), separators=(",", ":"))
        end = self.command("rust_app " + text, rb"\[terminal\] rust_app (ok|error)", 90)
        assert end[1] == (b"ok" if success else b"error"), (action, end[1])


@contextmanager
def boot(tmp, esp, compiler=None):
    code, template = ovmf_paths()
    variables = tmp / "vars.fd"
    shutil.copyfile(template, variables)
    cmd = [
        # OVMF intermittently stalls during NVMe discovery on this NIC-free
        # machine with the default in-kernel interrupt controller. Keep KVM
        # and both vCPUs, but let QEMU handle the I/O APIC and legacy PIC.
        "qemu-system-x86_64", "-machine", "q35,kernel-irqchip=split",
        "-enable-kvm", "-cpu", "host,-svm,-vmx",
        "-m", "4096", "-smp", "2", "-nic", "none",
        "-display", "none", "-vga", "std",
        "-serial", "stdio", "-monitor", "none", "-no-reboot",
        "-drive", f"if=pflash,format=raw,readonly=on,file={code}",
        "-drive", f"if=pflash,format=raw,file={variables}",
        "-drive", f"id=esp,if=none,format=raw,cache=writethrough,file={esp}",
        "-device", "nvme,drive=esp,serial=CRANESP",
    ]
    if compiler:
        cmd.extend(["-drive", f"id=compiler,if=none,format=raw,readonly=on,file={compiler}",
                    "-device", "nvme,drive=compiler,serial=CRANCOMPILER"])
    with subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          stderr=subprocess.STDOUT, bufsize=0) as proc:
        terminal = Console(proc)
        try:
            terminal.expect(rb"\[CRANOS_READY\].*model_loaded=false", 120)
            assert b"[net] AIR-GAP MODE active" in terminal.log
            yield terminal
        except Exception:
            print(terminal.log[-2500:].decode(errors="replace"), flush=True)
            raise
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()


def checkpoint(esp):
    # A clock's CRDAT002 commit is shorter than one cluster. Ignore the
    # loader's embedded magic strings and any incomplete or torn records.
    snapshots = []
    with esp.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as disk:
        record = struct.Struct("<8sQB32sQQQQ")
        for match in re.finditer(b"CRDAT002", disk):
            start = match.start()
            end = start + record.size
            if hashlib.sha256(disk[start:end]).digest() == disk[end:end + 32]:
                _, seq, _, digest, build, schema, ms, count = record.unpack(disk[start:end])
                assert schema == 1 and ms == 0
                snapshots.append((seq, digest, build, count))
    assert snapshots, "missing valid app commit"
    return max(snapshots)


def run(tmp, args):
    esp = tmp / "esp.img"
    build_image(str(args.efi), str(esp), None, airgap=True)
    with boot(tmp, esp, args.volume.resolve()) as term:
        wrong = ("1" if args.pin[0] == "0" else "0") + args.pin[1:]
        term.scan(wrong, b"failed")
        term.scan(args.pin, b"verified")
        term.command('vm_exec {"action":"backends"}', rb"\[terminal\] vm_exec ok")
        print("PASS wrong pin rejected, trusted manifest verified without a NIC", flush=True)
        if args.scan_only:
            return
        term.app("build", backend="native_process", source="Add: count+=7;")
        queued = re.search(rb"\[tool\] rust_app\(native_process\) -> queued build_id=(\d+)", term.log)
        assert queued
        build = int(queued[1])
        assert f"[rust_app] verified build={build} ".encode() in term.log
        assert b"Add: count+=7;" not in term.log
        term.app("press", button="Add")
        term.app("save")
        term.app("append", backend="native_process", source="Bad: missing_symbol();", success=False)
        assert b"[rust_app] rejected build=" in term.log and b"E0425" in term.log
        assert b"worker_allocated_after=0 arena_bytes_after=0" in term.log
    seq, digest, saved, count = checkpoint(esp)
    assert saved == build and count == 7
    print(f"PASS native build {build}, count={count}, failed upgrade preserved the commit", flush=True)

    with boot(tmp, esp) as term:
        assert f"[rust_app] restored OfflineCount build={build} ".encode() in term.log
        term.app("open")
        term.app("press", button="Add")
    assert checkpoint(esp) == (seq + 1, digest, build, 14)
    print("PASS no NIC, no compiler disk, same code, persisted count 7 -> 14", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--efi", required=True, type=Path)
    parser.add_argument("--volume", required=True, type=Path)
    parser.add_argument("--pin", required=True)
    parser.add_argument("--scan-only", action="store_true",
                        help="check Terminal with a sysroot-only volume, skip compilation and reboot")
    args = parser.parse_args()
    if not re.fullmatch("[0-9a-f]{64}", args.pin):
        parser.error("expected a SHA-256 digest")
    with tempfile.TemporaryDirectory() as directory:
        run(Path(directory), args)
