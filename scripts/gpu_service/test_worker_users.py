#!/usr/bin/env python3
"""Each worker of the graphics service has its own user without rights.

The service is root in its guest. Here it is root in a namespace of users, or through sudo. Two programs draw
at the same time. Then the user of the first worker tries to read and to stop the second worker and the
service. The kernel must refuse each try.

    python3 test_worker_users.py SERVICE [--driver-files ICD.json] [--megabytes 64]
"""
import argparse
import os
from pathlib import Path
import select
import subprocess
import sys
import tempfile

from test_gpu_service import OP_CLIENT_CLOSE
from test_parked_card import HOST, Program, Service

ROOT = (["unshare", "--map-root-user", "--map-auto"], ["sudo", "-n"])
# The service as root ends a request when it cannot read the page numbers of its memory. Linux hides them in a
# namespace of users, so this library gives numbers there. This test never uses them.
PAGES = """
#define _GNU_SOURCE
#include <dlfcn.h>
#include <stdint.h>
#include <unistd.h>
ssize_t pread(int fd, void *data, size_t size, off_t at) {
    static ssize_t (*real)(int, void *, size_t, off_t);
    if (!real) real = (ssize_t (*)(int, void *, size_t, off_t))dlsym(RTLD_NEXT, "pread");
    ssize_t got = real(fd, data, size, at);
    uint64_t *entry = data;
    if (got == 8 && *entry >> 63 && !(*entry << 9)) *entry |= (uint64_t)at / 8;
    return got;
}
"""


class Guest(Program):
    def map(self, resource):
        # The service needs a kernel module for the pages of this one, see cranos_pfnmap.c.
        if resource != HOST:
            super().map(resource)


def become_root(env):
    # Ubuntu gives a namespace of users without the right to change the user in it.
    change = ["setpriv", "--reuid=1001", "--regid=1001", "--clear-groups", "true"]
    for way in ROOT:
        if subprocess.run([*way, *change], stderr=subprocess.DEVNULL).returncode == 0:
            kept = [f"{name}={env[name]}" for name in ("LD_LIBRARY_PATH", "RENDER_SERVER_EXEC_PATH") if name in env]
            os.execvp(way[0], [*way, "env", *kept, sys.executable, "-B", *sys.argv])
    raise SystemExit("this test needs a namespace of users or sudo without a password")


def library(folder):
    source, target = Path(folder, "pages.c"), Path(folder, "pages.so")
    source.write_text(PAGES)
    subprocess.run(["cc", "-shared", "-fPIC", source, "-o", target], check=True)
    os.chmod(folder, 0o755)
    return str(target)


def status(pid):
    lines = Path(f"/proc/{pid}/status").read_text().splitlines()
    return dict(line.split(":\t", 1) for line in lines if ":\t" in line)


def family(pid):
    """A worker with the processes of its renderer."""
    children = Path(f"/proc/{pid}/task/{pid}/children").read_text().split()
    return [pid] + [one for child in children for one in family(int(child))]


def attempts(pid):
    """What a user can do with a process: read its memory, look at its files, stop it."""
    done = []
    for name, act in (("read", lambda: open(f"/proc/{pid}/mem", "rb").close()),
                      ("look", lambda: os.listdir(f"/proc/{pid}/fd")),
                      ("stop", lambda: os.kill(pid, 0))):
        try:
            act()
            done.append(name)
        except PermissionError:
            pass
    return done


def attempts_as(user, pid):
    reader, writer = os.pipe()
    child = os.fork()
    if child == 0:
        os.setgroups([])
        os.setresgid(user, user, user)
        os.setresuid(user, user, user)
        os.write(writer, " ".join(attempts(pid)).encode())
        os._exit(0)
    os.close(writer)
    with os.fdopen(reader) as text:
        done = text.read().split()
    assert os.waitpid(child, 0)[1] == 0
    return done


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("service")
    parser.add_argument("--driver-files")
    parser.add_argument("--megabytes", type=int, default=64)
    args = parser.parse_args()
    if os.geteuid() != 0:
        become_root(os.environ)
    env = dict(os.environ)
    if args.driver_files:
        env["VK_DRIVER_FILES"] = args.driver_files
    with tempfile.TemporaryDirectory() as folder:
        if int(Path("/proc/self/uid_map").read_text().split()[2]) != 2**32 - 1:
            env["LD_PRELOAD"] = library(folder)
        run(args, env)


def run(args, env):
    size = args.megabytes << 20
    service = Service(args.service, env)
    programs = [Guest(service, 1), Guest(service, 2)]
    for program in programs:
        program.start(size)
    for program in programs:
        program.draw(4, size, program.number)

    users = []
    for program in programs:
        processes = family(program.worker)
        seen = {status(pid)["Uid"] for pid in processes}
        assert len(seen) == 1, f"the processes of one worker have the users {seen}"
        ids = set(map(int, seen.pop().split()))
        assert len(ids) == 1 and 0 not in ids, f"a worker has the user {ids}"
        for pid in processes:
            now = status(pid)
            assert len(set(now["Gid"].split())) == 1 and "0" not in now["Gid"].split(), now["Gid"]
            assert not now["Groups"].strip(), now["Groups"]
            assert int(now["CapPrm"], 16) == int(now["CapEff"], 16) == 0 and now["NoNewPrivs"] == "1", now
        users.append(ids.pop())
        print(f"program {program.number}: user {users[-1]}, {len(processes)} processes")
    assert users[0] != users[1]

    for name, pid in (("the other worker", programs[1].worker), ("the service", service.proc.pid)):
        # Root can do all three, so a refusal comes from the user and not from the test.
        assert attempts(pid) == ["read", "look", "stop"], name
        done = attempts_as(users[0], pid)
        assert not done, f"a worker can {done} {name}"
    print("PASS a worker cannot read, look at or stop another worker or the service")

    service.ask(OP_CLIENT_CLOSE, 1)
    programs[1].draw(4, size, 3)
    # The worker can disappear between two reads of /proc. Keep its identity across exit.
    worker = os.pidfd_open(programs[1].worker)
    try:
        poll = select.poll()
        poll.register(worker, select.POLLIN)
        service.proc.kill()
        service.proc.wait(timeout=20)
        events = poll.poll(5000)
        assert events and events[0][1] & select.POLLIN, "a worker goes on without its service"
    finally:
        os.close(worker)
    print("PASS a worker ends with its service")


if __name__ == "__main__":
    main()
