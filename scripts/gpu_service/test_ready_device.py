#!/usr/bin/env python3
"""A waiting process makes the device of the last start before the program asks for it.

The renderer keeps the parameters of a device in the folder of the container, see virgl-ready-device.patch. A thread
with the name `virgl-ready` holds the finished device until the program takes it or wants another one.

    python3 test_ready_device.py SERVICE [--driver-files ICD.json]
"""
import argparse
import os
from pathlib import Path
import struct
import tempfile

import test_parked_card
from test_gpu_service import OP_CTX_CREATE
from test_ready_instance import children, wait_for
from test_ready_worker import DELAY, Host, end
from test_shader_store import FIRST_USER, Container, files, give, packed, take
from test_worker_users import become_root, library

RECORD = "virgl-device-0"


def ahead(worker):
    """The waiting processes of a worker with a finished device."""
    found = set()
    for server in children(worker):
        for process in children(server):
            try:
                names = [task.read_text().strip() for task in Path(f"/proc/{process}/task").glob("*/comm")]
            except (FileNotFoundError, ProcessLookupError):
                continue
            if "virgl-ready" in names:
                found.add(process)
    return found


class Program(Container):
    """A program that looks at its worker before its first context."""

    def __init__(self, service, number, container, before=lambda worker: None):
        self.before = before
        super().__init__(service, number, container)

    def ask(self, op, data=b"", *more, **named):
        if op == OP_CTX_CREATE and self.before:
            before, self.before = self.before, None
            self.seen = before(self.worker)
        return super().ask(op, data, *more, **named)

    def folder(self, store):
        return store / str(self.user() - FIRST_USER)


def ready(worker):
    (one,) = wait_for("device before the program", lambda: ahead(worker))
    return one


def other_priority():
    """The same device with another priority of its queue."""
    real = struct.pack

    class Pack:
        def __getattr__(self, name):
            return getattr(struct, name)

        @staticmethod
        def pack(form, *values):
            return real(form, 0.5) if (form, values) == ("<f", (1,)) else real(form, *values)
    return Pack()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("service")
    parser.add_argument("--driver-files")
    args = parser.parse_args()
    if os.geteuid() != 0:
        become_root(os.environ)
    env = {name: value for name, value in os.environ.items() if name not in ("HOME", "XDG_CACHE_HOME")}
    if args.driver_files:
        env["VK_DRIVER_FILES"] = args.driver_files
    with tempfile.TemporaryDirectory() as folder:
        if int(Path("/proc/self/uid_map").read_text().split()[2]) != 2**32 - 1:
            env["LD_PRELOAD"] = library(folder)
        Path(folder).chmod(0o711)
        for number, options in enumerate(([], ["--ready-worker", str(DELAY)])):
            store = Path(folder, str(number))
            store.mkdir()
            store.chmod(0o711)
            run(args.service, env, store, options)
            print(f"PASS all cases {'with' if options else 'without'} a ready worker")


def run(exe, env, store, options):
    service = Host(exe, env, "--shader-folder", str(store), *options)
    wait = service.ready if options else lambda: None

    def record(program):
        return (program.folder(store) / RECORD).read_bytes()

    wait()
    first = Program(service, 1, 7, ahead)
    assert not first.seen, "a process makes a device for an unknown program"
    first.compile()
    kept = record(first)
    end(first)

    wait()
    again = Program(service, 2, 7, ready).compile()
    assert not ahead(again.worker) and record(again) == kept
    again.draw(4, 1 << 20, 5)
    end(again)
    saved = take(service, 7)
    print("PASS the second start of a container takes the device that was ready before it")

    wait()
    stranger = Program(service, 3, 8, ahead)
    assert not stranger.seen, "another container got the device"
    end(stranger.compile())

    wait()
    test_parked_card.struct = other_priority()
    try:
        other = Program(service, 4, 7, ready).compile()
    finally:
        test_parked_card.struct = struct
    other.draw(4, 1 << 20, 6)
    wait_for("end of the unused device", lambda: not ahead(other.worker))
    assert len(record(other)) == len(kept) and record(other) != kept
    end(other)
    wait()
    end(Program(service, 5, 7, ready).compile())
    print("PASS a program that wants another device gets it, and the next start has the new one ready")

    wait()
    idle = Program(service, 6, 7, ready)
    folder = idle.folder(store)
    end(idle)
    wait_for("end of the parameters", lambda: not (folder / RECORD).exists())
    print("PASS a start without a device makes the next start prepare none")
    service.close()

    store = Path(f"{store}-after")
    store.mkdir()
    store.chmod(0o711)
    service = Host(exe, env, "--shader-folder", str(store), *options)
    wait = service.ready if options else lambda: None
    wait()
    give(service, 7, saved)
    end(Program(service, 1, 7, ready).compile())
    print("PASS the first start after a power-off has its device ready")

    head = struct.calcsize("<5I")
    damaged = [b"", kept[:head], kept[:-1], kept + b"\0", kept[:head] + os.urandom(len(kept) - head),
               kept[:4] + struct.pack("<I", 99) + kept[8:], kept[:head] + b"\xff" * (len(kept) - head)]
    for number, data in enumerate(damaged):
        wait()
        give(service, 20 + number, packed((RECORD.encode(), data)))
        program = Program(service, 10 + number, 20 + number).compile()
        program.draw(4, 1 << 20, number)
        assert record(program) == kept
        end(program)
    print("PASS damaged parameters do no harm")
    service.close()


if __name__ == "__main__":
    main()
