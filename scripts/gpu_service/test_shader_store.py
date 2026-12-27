#!/usr/bin/env python3
"""The compiled shaders of a container stay for its next start, and no other container sees them.

Each program makes a pipeline, so the driver compiles a shader. The service is root in a namespace of users, or
through sudo, as in its guest.

    python3 test_shader_store.py SERVICE [--driver-files ICD.json]
"""
import argparse
import os
from pathlib import Path
import struct
import tempfile

from test_gpu_service import OP_CLIENT_CLOSE
from test_parked_card import DEVICE, Service, create, info, u32, u64
from test_worker_users import Guest, become_root, library, status

STORES, FIRST_USER = 32, 51000
SHADER, LAYOUT, PIPELINE = 901, 902, 903


def compute_shader(size):
    """An empty compute shader. Another size of its group makes it another shader."""
    def op(code, *words):
        return u32((len(words) + 1) << 16 | code, *words)
    main = struct.unpack("<2I", b"main\0\0\0\0")
    return (u32(0x07230203, 0x10000, 0, 5, 0) + op(17, 1) + op(14, 0, 1) + op(15, 5, 1, *main) + op(16, 1, 17, size, 1, 1)
            + op(19, 2) + op(33, 3, 2) + op(54, 2, 1, 0, 3) + op(248, 4) + op(253) + op(56))


class Container(Guest):
    def __init__(self, service, number, container):
        super().__init__(service, number, b"" if container is None else u64(container))

    def compile(self, size=1):
        self.start(1 << 20)
        code = compute_shader(size)
        stage = u32(18) + u64(0) + u32(0, 32) + u64(SHADER, 5) + b"main\0\0\0\0" + u64(0)
        self.submit(create(59, u64(DEVICE), info(16, u32(0) + u64(len(code), len(code) // 4) + code), SHADER),
                    create(68, u64(DEVICE), info(30, u32(0, 0) + u64(0) + u32(0) + u64(0)), LAYOUT),
                    u32(66, 0) + u64(DEVICE, 0) + u32(1) + u64(1) + u32(29) + u64(0) + u32(0) + stage
                    + u64(LAYOUT, 0) + u32(0) + u64(0, 1, PIPELINE))
        self.wait(0)
        return self

    def user(self):
        return int(status(self.worker)["Uid"].split()[0])

    def close(self):
        self.service.ask(OP_CLIENT_CLOSE, self.number)


def files(folder):
    return {str(path.relative_to(folder)): path.stat().st_size for path in folder.rglob("*") if path.is_file()}


def as_user(user, act):
    """What `act` gives for another user, or None when Linux refuses it."""
    child = os.fork()
    if child == 0:
        os.setgroups([])
        os.setresgid(user, user, user)
        os.setresuid(user, user, user)
        try:
            act()
        except PermissionError:
            os._exit(1)
        os._exit(0)
    return os.waitpid(child, 0)[1] == 0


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
        store = Path(folder, "shaders")
        store.mkdir(mode=0o711)
        store.chmod(0o711)
        run(args.service, env, store)


def run(exe, env, store):
    service = Service(exe, env, "--shader-folder", str(store))
    numbers = iter(range(1, 1000))

    first = Container(service, next(numbers), 7).compile()
    assert first.user() == FIRST_USER
    first.close()
    kept = files(store / "0")
    assert kept and sum(kept.values()), "the driver kept no shader"
    print(f"PASS the shaders of a container stay after its end: {len(kept)} files with {sum(kept.values()) >> 10} KiB")

    second = Container(service, next(numbers), 7).compile()
    assert second.user() == FIRST_USER
    guest = Container(service, next(numbers), 7).compile(2)
    assert guest.user() < 31000, "two workers share one folder"
    second.close()
    assert files(store / "0") == kept, "the next start compiled the same shader again"
    print("PASS the next start of the container takes them, and a second worker at the same time gets no folder")

    other = Container(service, next(numbers), 8).compile(3)
    assert other.user() == FIRST_USER + 1 and files(store / "1")
    mine, name = store / "0", next(iter(kept))
    assert as_user(FIRST_USER, lambda: (mine / name).read_bytes()), "the container cannot read its own files"
    for act in (lambda: os.listdir(mine), lambda: (mine / name).read_bytes(), lambda: (mine / "new").write_bytes(b"x"),
                lambda: os.listdir(store)):
        assert not as_user(other.user(), act), "a container reaches the files of another one"
    print("PASS another container cannot list, read or change them")

    for container in (None, 0):
        nameless = Container(service, next(numbers), container).compile(4)
        assert nameless.user() < 31000
        nameless.close()
    assert files(store / "0") == kept and sorted(os.listdir(store)) == ["0", "1"]
    print("PASS a start without a number leaves nothing")

    # A worker that a program took over leaves a link to files of the service and a folder in a folder.
    outside = store.parent / "outside"
    outside.write_text("stays")
    outside.chmod(0o666)
    (mine / "deep/er").mkdir(parents=True)
    (mine / "deep/link").symlink_to(outside.parent)
    for path in (mine / "deep/er", mine / "deep/link", mine / "deep"):
        os.chown(path, FIRST_USER, FIRST_USER, follow_symlinks=False)
    guest.close()
    for container in range(100, 100 + STORES - 2):
        Container(service, next(numbers), container).close()
    assert files(store / "0"), "a folder went although there was place"
    last = Container(service, next(numbers), 500)
    assert last.user() == FIRST_USER and not os.listdir(mine) and outside.read_text() == "stays"
    assert files(store / "1"), "the folder of a running container went"
    print("PASS a new container takes the place of the one that waited longest")
    last.close()
    other.close()
    service.close()


if __name__ == "__main__":
    main()
