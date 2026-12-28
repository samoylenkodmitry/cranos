#!/usr/bin/env python3
"""Each connection of a large program finds its process and its device ready.

A large program opens the card several times at its start. The renderer prepares the connections in the order of the
last start, see virgl-ready-contexts.patch. The ones that the program does not use end after its start.

    python3 test_ready_contexts.py SERVICE [--driver-files ICD.json]
"""
import argparse
import os
from pathlib import Path
import signal
import struct
import tempfile

from test_gpu_service import OP_CREATE_FENCE, OP_CTX_CREATE, OP_CTX_DESTROY, OP_SUBMIT_CMD
from test_parked_card import CAPSET_VENUS, DEVICE, GPU, INSTANCE, OP_POLL_FENCES, create, info, u32, u64
from test_ready_device import Program, ahead
from test_ready_instance import alive, children, wait_for
from test_ready_worker import DELAY, READY, Host, end
from test_worker_users import become_root, library


class Large(Program):
    """A program with several connections. The first one belongs to its window server."""

    def processes(self):
        return {process for server in children(self.worker) for process in children(server) if alive(process)}

    def device(self, number):
        """Each connection makes its own instance and its own device."""
        if number == 1:
            return self.compile()
        def submit(*commands):
            data = b"".join(commands)
            self.ask(OP_SUBMIT_CMD, u32(number, len(data) // 4) + data)
        self.ask(OP_CTX_CREATE, u32(number, CAPSET_VENUS, 5, 0) + b"probe")
        application = info(0, u64(0) + u32(0) + u64(0) + u32(0, 1 << 22 | 1 << 12))
        submit(create(0, b"", info(1, u32(0) + application + u32(0) + u64(0) + u32(0) + u64(0)), INSTANCE),
               u32(2, 0) + u64(INSTANCE, 1) + u32(1) + u64(1, GPU))
        queues = u32(2) + u64(0) + u32(0, 0, 1) + u64(1) + struct.pack("<f", 1)
        submit(create(11, u64(GPU), info(3, u32(0, 1) + u64(1) + queues + u32(0) + u64(0) + u32(0) + u64(0, 0)),
                      DEVICE))
        wanted = u32(number, 0) + u64(1)
        seen = [self.ask(OP_CREATE_FENCE, u32(number, 0, 0, 0) + u64(1))]
        wait_for("answer of the device", lambda: wanted in seen[0] or seen.append(seen.pop() + self.ask(OP_POLL_FENCES)))

    def open(self, count):
        for number in range(1, count + 1):
            self.device(number)
        return self


def kill(process):
    os.kill(process, signal.SIGKILL)
    wait_for("end of a killed process", lambda: not alive(process))


def devices(count):
    def look(worker):
        return wait_for(f"{count} devices before the program", lambda: len(found := ahead(worker)) == count and found)
    return look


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

    def records(program):
        return {path.name for path in program.folder(store).glob("virgl-device-*")}

    def names(count):
        return {f"virgl-device-{number}" for number in range(count)}

    wait()
    first = Large(service, 1, 7, ahead).open(READY)
    assert not first.seen, "a process makes a device for an unknown program"
    assert records(first) == names(READY)
    end(first)

    wait()
    again = Large(service, 2, 7, devices(READY))
    prepared = again.processes()
    assert len(prepared) == READY and again.seen <= prepared
    for number in range(1, READY + 1):
        again.device(number)
        left = ahead(again.worker)
        assert len(left) == READY - number, f"connection {number} leaves {len(left)} devices"
        assert prepared <= again.processes(), "a process ended during the start"
        if number < READY:
            assert again.processes() == prepared, f"connection {number} started a process"
    assert records(again) == names(READY)
    end(again)
    print(f"PASS each of {READY} connections takes its own process and its own device")

    wait()
    small = Large(service, 3, 7, devices(READY)).open(2)
    used = small.processes()
    wait_for("end of the unused processes", lambda: len(small.processes()) == 3)
    assert small.processes() < used and records(small) == names(2)
    small.ask(OP_CTX_DESTROY, u32(2))
    wait_for("end of the second connection", lambda: len(small.processes()) == 2)
    # A connection after the start works, and the next start does not prepare it.
    for number in (3, 4):
        small.device(number)
    assert records(small) == names(2)
    small.draw(4, 1 << 20, 3)
    end(small)
    wait()
    end(Large(service, 4, 7, devices(2)).open(READY))
    print("PASS the processes that a program does not use end, and the next start prepares only two devices")

    wait()

    end(Large(service, 5, 7, lambda worker: kill(min(devices(READY)(worker)))).open(READY))
    print("PASS a start works after the end of a ready process")

    wait()

    def kill_first(worker):
        """The next process waits for this one. It must go on."""
        def look():
            waiting = [process for server in children(worker) for process in children(server)]
            return len(waiting) == READY and waiting
        kill(min(wait_for("ready processes", look)))
        return devices(READY - 1)(worker)
    end(Large(service, 6, 7, kill_first).open(READY))
    print("PASS the other processes make their devices after the end of the first one")

    wait()
    end(Large(service, 7, 7).open(READY))
    print("PASS a program that comes before its devices gets them")
    service.close()


if __name__ == "__main__":
    main()
