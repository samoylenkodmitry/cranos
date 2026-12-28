#!/usr/bin/env python3
"""A new context takes a process that has an instance of the driver already.

The first instance of a process takes long on a card, see virgl-ready-instance.patch. The test looks at the
processes of the renderer. A process with a loaded driver has made its instance or makes it now. The ready worker of
the service also loads the files of the driver at its start.

    python3 test_ready_instance.py SERVICE [--driver-files ICD.json]
"""
import argparse
import ctypes
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import tempfile
import time

from test_gpu_service import CAPSET_VENUS, OK, OP_CLIENT_CLOSE, OP_CTX_CREATE, OP_CTX_DESTROY
from test_parked_card import Program, Service, u32

DRIVER = re.compile(r"/lib(vulkan_\w+|GLX_nvidia)\.so")
SIZE = 4 << 20


def children(pid):
    try:
        return set(map(int, Path(f"/proc/{pid}/task/{pid}/children").read_text().split()))
    except (FileNotFoundError, ProcessLookupError):
        return set()


def alive(pid):
    """A killed process closes its files when its last thread ends. The render server can take it until then."""
    try:
        state = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()[0]
        return state != "Z" or len(os.listdir(f"/proc/{pid}/task")) > 1
    except (FileNotFoundError, ProcessLookupError):
        return False


def has_driver(pid):
    try:
        return bool(DRIVER.search(Path(f"/proc/{pid}/maps").read_text()))
    except (FileNotFoundError, ProcessLookupError):
        return False


def wait_for(what, check, seconds=20):
    end = time.monotonic() + seconds
    while not (seen := check()):
        assert time.monotonic() < end, f"no {what} after {seconds} s"
        time.sleep(0.005)
    return seen


def pages_in_memory(path):
    cachestat, whole_file, pages = 451, (ctypes.c_uint64 * 2)(), (ctypes.c_uint64 * 5)()
    with path.open("rb") as file:
        assert ctypes.CDLL(None, use_errno=True).syscall(cachestat, file.fileno(), whole_file, pages, 0) == 0
    return pages[0]


def check_files(exe, env, driver_files):
    icd = json.loads(Path(driver_files).read_text())
    name = icd["ICD"]["library_path"]
    if "/" not in name:
        known = subprocess.run(["ldconfig", "-p"], text=True, stdout=subprocess.PIPE, check=True).stdout
        name = re.search(rf"{re.escape(name)} .*x86-64.* => (.*)", known)[1]
    with tempfile.TemporaryDirectory(prefix="cranos-driver-") as folder:
        # Linux shows the pages of a file only to its owner, so the test has its own driver.
        driver = Path(folder, Path(name).name)
        shutil.copyfile(name, driver)
        icd["ICD"]["library_path"] = str(driver)
        files = Path(folder, "driver.json")
        files.write_text(json.dumps(icd))
        for path, mode in (Path(folder), 0o755), (driver, 0o755), (files, 0o644):
            path.chmod(mode)
        with driver.open("rb") as file:
            os.fsync(file.fileno())
            os.posix_fadvise(file.fileno(), 0, 0, os.POSIX_FADV_DONTNEED)
        if pages_in_memory(driver):
            print("SKIP the load of the driver at the start: the folder for temporary files is not on a disk")
            return
        shaders = Path(folder, "shaders")
        shaders.mkdir()
        service = Service(exe, dict(env, VK_DRIVER_FILES=str(files)), "--shader-folder", str(shaders), "--ready-worker", "0")
        try:
            wait_for("driver in memory", lambda: pages_in_memory(driver))
        finally:
            service.close()
    print("PASS the service loads the driver at its start")


class Guest(Program):
    """A program that can wait before its first context."""

    def __init__(self, service, number, before=lambda guest: None):
        self.before = before
        super().__init__(service, number)

    def ask(self, op, data=b"", expected=OK):
        if op == OP_CTX_CREATE and self.before:
            before, self.before = self.before, None
            (self.renderer,) = wait_for("render server", lambda: children(self.worker))
            before(self)
        return super().ask(op, data, expected)

    def processes(self):
        return {pid for pid in children(self.renderer) if alive(pid)}

    def ready(self, count):
        def look():
            seen = self.processes()
            return seen if len(seen) == count and all(map(has_driver, seen)) else None
        return wait_for(f"{count} processes with a driver", look)

    def context(self, number):
        self.ask(OP_CTX_CREATE, u32(number, CAPSET_VENUS, 4, 0) + b"next")

    def work(self, value):
        self.start(SIZE)
        self.draw(4, SIZE, value)
        self.check(4, SIZE, value)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("service")
    parser.add_argument("--driver-files")
    args = parser.parse_args()
    env = {name: text for name, text in os.environ.items() if name != "VIRGL_RENDER_SPARES"}
    if args.driver_files:
        env["VK_DRIVER_FILES"] = args.driver_files

    software = sorted(Path("/usr/share/vulkan/icd.d").glob("lvp_icd*.json"))
    check_files(args.service, env, env.get("VK_DRIVER_FILES") or software[0])
    service = Service(args.service, env)
    try:
        first = Guest(service, 1, lambda guest: guest.ready(2))
        both = first.processes()
        assert len(both) == 2, f"the first context has started a process: {both}"
        first.work(1)
        assert first.processes() == both, "a process has changed during the work"
        first.context(2)
        three = first.ready(3)
        assert both < three, f"the second context has not taken the ready process: {both}, {three}"
        (spare,) = three - both
        print("PASS two contexts take the two ready processes, and one new process waits")

        first.ask(OP_CTX_DESTROY, u32(2))
        wait_for("end of the second context", lambda: len(first.processes()) == 2)
        assert spare in first.processes(), "the end of a context has ended the waiting process"
        first.draw(4, SIZE, 9)
        first.check(4, SIZE, 9)
        print("PASS the end of a context leaves the other processes")

        def kill(guest):
            for pid in guest.ready(2):
                os.kill(pid, signal.SIGKILL)
            wait_for("end of the ready processes", lambda: not guest.processes())
        second = Guest(service, 2, kill)
        second.work(2)
        print("PASS a context starts its own process when the ready ones are dead")

        waiting = first.processes() | second.processes() | {first.renderer, second.renderer}
        service.ask(OP_CLIENT_CLOSE, 1)
        service.ask(OP_CLIENT_CLOSE, 2)
        wait_for("end of the processes after the programs", lambda: not any(map(alive, waiting)))

        third = Guest(service, 3)
        waiting = third.ready(2)
        os.kill(third.renderer, signal.SIGKILL)
        # The process of the context belongs to the worker now. The other one has lost its server.
        wait_for("end of the waiting process", lambda: sum(map(alive, waiting)) <= 1)
        service.ask(OP_CLIENT_CLOSE, 3)
        wait_for("end of the processes without their server", lambda: not any(map(alive, waiting)))
        print("PASS no process stays after its program or after a killed render server")
    finally:
        service.close()

    service = Service(args.service, dict(env, VIRGL_RENDER_SPARES="0"))
    try:
        alone = Guest(service, 1)
        alone.work(3)
        time.sleep(0.5)
        assert len(alone.processes()) == 1, "a process waits without the request of the service"
        service.ask(OP_CLIENT_CLOSE, 1)
        print("PASS the renderer without this request starts a process for each context")
    finally:
        service.close()


if __name__ == "__main__":
    main()
