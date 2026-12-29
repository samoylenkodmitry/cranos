#!/usr/bin/env python3
"""A program takes a worker that has started before it.

The renderer of this worker has processes with an instance of the driver already. The worker has the user of an
empty folder for compiled shaders, and the folder gets the files of the container. The renderer needs
virgl-ready-instance.patch.

    python3 test_ready_worker.py SERVICE [--driver-files ICD.json]
"""
import argparse
import os
from pathlib import Path
import signal
import struct
import tempfile
import time

from test_gpu_service import (HDR_FMT, HDR_SIZE, MAGIC, OK, OP_CLIENT_OPEN, OP_CTX_CREATE, OP_RENDERER_DRAIN, VERSION,
                              recv_exact)
from test_parked_card import CAPSET_VENUS, OP_POLL_FENCES, Service, u32
from test_ready_instance import alive, children, has_driver, wait_for
from test_shader_store import FIRST_USER, Container, files, give, take
from test_worker_users import become_root, library, status

OP_FENCE_READY = 27
WITH_EVENTS = 2
# Milliseconds from a start to the next ready worker.
DELAY = 400
# The processes of a ready worker.
READY = 6


class Host(Service):
    """CranOS takes the ends of commands as events."""

    def __init__(self, exe, env, *options):
        self.events = b""
        super().__init__(exe, env, *options)

    def ask(self, op, owner, data=b"", expected=OK):
        self.seq += 1
        flags = WITH_EVENTS if op == OP_CLIENT_OPEN else 0
        self.sock.sendall(struct.pack(HDR_FMT, MAGIC, VERSION, op, flags, len(data), owner, 0, self.seq) + data)
        while True:
            _, _, answered, result, size, _, _, seq = struct.unpack(HDR_FMT, recv_exact(self.sock, HDR_SIZE))
            answer = recv_exact(self.sock, size) if size else b""
            if answered != OP_FENCE_READY:
                break
            self.events += answer
        assert (answered, seq) == (op, self.seq)
        assert result == expected, f"operation {op} of program {owner} gives status {result}"
        if op == OP_POLL_FENCES:
            answer, self.events = answer + self.events, b""
        return answer

    def ready(self, *known):
        """The worker without a program, as soon as each process of its renderer has a driver."""
        def look():
            for worker in children(self.proc.pid) - set(known):
                for server in children(worker):
                    if len(waiting := children(server)) == READY and all(map(has_driver, waiting)):
                        return worker, server, waiting
            return None
        return wait_for("ready worker", look)


def end(program):
    """The service can end only after each page went back."""
    program.leave()
    program.close()


def is_empty(folder):
    """The files can go during the look."""
    return not any(path.is_file() for path in folder.rglob("*"))


def delay_of_next(service, known, do):
    """Milliseconds from a step of a program to the start of the next worker."""
    begin = time.monotonic()
    do()
    wait_for("next worker", lambda: children(service.proc.pid) - known)
    return (time.monotonic() - begin) * 1000


def user(pid):
    return int(status(pid)["Uid"].split()[0])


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
        store = Path(folder, "shaders")
        store.mkdir(mode=0o711)
        store.chmod(0o711)
        run(args.service, env, store)


def run(exe, env, store):
    service = Host(exe, env, "--shader-folder", str(store), "--ready-worker", str(DELAY))
    worker, server, waiting = service.ready()
    assert user(worker) == FIRST_USER and not files(store)
    first = Container(service, 1, 7)
    assert first.worker == worker, "the program got another worker"
    assert waiting == children(server), "the context started a process"
    first.compile()
    kept = files(store / "0")
    assert kept, "the driver does not know the folder"
    print("PASS the first program takes the ready worker, and the driver keeps its shaders")

    second_worker, _, _ = service.ready(worker)
    users = {user(first.worker), user(second_worker)}
    assert len(users) == 2 and min(users) >= FIRST_USER, users
    # The container runs already, so its second program gets no folder that stays.
    guest = Container(service, 2, 7).compile(2)
    assert guest.worker == second_worker and files(store / "0") == kept
    place = str(guest.user() - FIRST_USER)
    assert files(store / place)
    end(guest)
    wait_for("end of the files without a container", lambda: is_empty(store / place))
    end(first)
    saved = take(service, 7)
    assert saved
    print("PASS each ready worker has its own user, and a second program of a container leaves nothing")

    third_worker, _, _ = service.ready()
    again = Container(service, 3, 7)
    assert again.worker == third_worker
    mine = store / str(again.user() - FIRST_USER)
    # The renderer takes the parameters of the last device away until the program makes one.
    shaders = {name: data for name, data in kept.items() if "virgl-device" not in str(name)}
    assert shaders and shaders.items() <= files(mine).items(), "the files of the container did not come"
    again.compile()
    assert files(mine) == kept, "the next start compiled the same shader again"
    assert mine != store / "0"
    wait_for("end of the files in the old folder", lambda: is_empty(store / "0"))
    end(again)
    assert take(service, 7) == saved
    print("PASS the next start of the container finds its shaders in the folder of its new worker")

    nameless_worker, _, _ = service.ready()
    nameless = Container(service, 4, 0).compile(3)
    assert nameless.worker == nameless_worker
    place = store / str(nameless.user() - FIRST_USER)
    assert files(place)
    # The next worker is ready before the end of this program.
    service.ready(nameless.worker)
    end(nameless)
    wait_for("end of the files of a temporary program", lambda: is_empty(place))
    assert take(service, 7) == saved
    print("PASS a program without a container takes the ready worker and leaves nothing")

    for number, part in enumerate(("worker", "render server")):
        dead, server, waiting = service.ready()
        os.kill(server if number else dead, signal.SIGKILL)
        wait_for("end of its renderer", lambda: not any(map(alive, {server} | waiting)))
        fresh = Container(service, 5 + number, 7).compile()
        assert fresh.worker != dead, f"the program has a worker with a dead {part}"
        assert files(store / str(fresh.user() - FIRST_USER)) == kept
        end(fresh)
    print("PASS a program starts its own worker after the end of the ready one or of its renderer")

    service.ready()
    known = children(service.proc.pid)
    short = Container(service, 7, 7)
    time.sleep(DELAY / 2000)
    delay = delay_of_next(service, known, lambda: end(short))
    assert delay < DELAY * 0.9, f"the end of a program costs the next one {delay} ms"
    service.ready()
    known = children(service.proc.pid)
    slow = Container(service, 8, 7)
    time.sleep(DELAY / 2000)
    context = u32(2, CAPSET_VENUS, 5, 0) + b"probe"
    delay = delay_of_next(service, known, lambda: slow.ask(OP_CTX_CREATE, context))
    assert delay >= DELAY, f"a setup comes {delay} ms after a new context"
    end(slow)
    print("PASS the next worker starts after the last context of a start, and the end of a program does not move it")

    # The service ends without a program, although a worker waits.
    last, server, waiting = service.ready()
    service.ask(OP_RENDERER_DRAIN, 0)
    assert service.proc.wait(timeout=20) == 0
    wait_for("end of the ready worker", lambda: not any(map(alive, {last, server} | waiting)))
    service.sock.close()
    print("PASS the ready worker ends with the service")

    after = store.parent / "after"
    after.mkdir()
    after.chmod(0o711)
    service = Host(exe, env, "--shader-folder", str(after), "--ready-worker", str(DELAY))
    worker, _, _ = service.ready()
    give(service, 7, saved)
    other = Container(service, 1, 8)
    assert other.worker == worker and not files(after), "another container got the files"
    worker, _, _ = service.ready(worker)
    first = Container(service, 2, 7).compile()
    assert first.worker == worker
    end(first)
    assert take(service, 7) == saved, "the first start compiled the same shader again"
    print("PASS the first start after a power-off gives the stored shaders to the ready worker")

    worker, _, _ = service.ready(other.worker)
    kept = next(found for path in after.iterdir() if (found := files(path)))
    give(service, 0, saved)
    temporary = Container(service, 3, 0).compile()
    assert temporary.worker == worker
    place = after / str(temporary.user() - FIRST_USER)
    assert files(place) == kept, "the start compiled the same shader again"
    worker, _, _ = service.ready(other.worker, worker)
    second = Container(service, 4, 0)
    assert second.worker == worker and is_empty(after / str(second.user() - FIRST_USER)), "a second start got files"
    end(second)
    end(temporary)
    wait_for("end of the files of a temporary program", lambda: is_empty(place))
    service.close()
    print("PASS a temporary start gets the files of a clean start in the ready worker and leaves nothing")


if __name__ == "__main__":
    main()
