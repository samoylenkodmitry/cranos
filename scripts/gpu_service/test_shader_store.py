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

from test_gpu_service import ERR_INVALID, OP_CLIENT_CLOSE
from test_parked_card import DEVICE, Service, create, info, u32, u64
from test_worker_users import Guest, become_root, library, status

OP_SHADERS_GIVE, OP_SHADERS_TAKE = 41, 42
MESSAGE = 1 << 20
STORES, FIRST_USER = 32, 51000
SHADER, LAYOUT, PIPELINE = 901, 902, 903
DRIVER, HEAD, MOST_CLEAN = "nvidia/GLCache/a/b/", bytes(range(32)), 16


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


def take(service, container):
    """The files of a container as CranOS stores them."""
    data, size = b"", 1
    while len(data) < size:
        answer = service.ask(OP_SHADERS_TAKE, 0, u64(container, len(data)))
        size = struct.unpack_from("<Q", answer)[0]
        data += answer[8:]
        if not size:
            return b""
    return data


def give(service, container, data):
    for at in range(0, len(data), MESSAGE - 16):
        service.ask(OP_SHADERS_GIVE, 0, u64(container, at) + data[at:at + MESSAGE - 16])


def packed(*named):
    return b"".join(struct.pack("<IH", len(data), len(name)) + name + data for name, data in named)


def holds(worker, name):
    """A process has a file with this name open or in its memory."""
    links = [os.readlink(link) for link in Path(f"/proc/{worker}/fd").iterdir()]
    return any(name in one for one in links + [Path(f"/proc/{worker}/maps").read_text()])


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
        # The users of the containers have to reach their folders.
        Path(folder).chmod(0o711)
        store = Path(folder, "shaders")
        store.mkdir(mode=0o711)
        store.chmod(0o711)
        saved = run(args.service, env, store)
        store = Path(folder, "after")
        store.mkdir()
        store.chmod(0o711)
        after_power_off(args.service, env, store, saved)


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

    guest.close()
    saved = take(service, 7)
    assert len(saved) > sum(kept.values()) and take(service, 7) == saved
    assert not take(service, 99)
    print(f"PASS CranOS gets the files after the end of the container: {len(saved) >> 10} KiB")

    other = Container(service, next(numbers), 8).compile(3)
    assert not take(service, 8), "the service read the files while the driver could write them"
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
    assert not take(service, 7), "a link is no file of the driver"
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
    return saved


def after_power_off(exe, env, store, saved):
    """A new service gets the files from CranOS before the container starts."""
    service = Service(exe, env, "--shader-folder", str(store))
    give(service, 3, saved)
    other = Container(service, 1, 4)
    assert not holds(other.worker, "memfd:shaders") and not os.listdir(store / "0"), "another container got the files"
    first = Container(service, 2, 3).compile()
    before = {path: path.stat().st_mtime_ns for path in (store / "1").rglob("*") if path.is_file()}
    assert before and not holds(first.worker, "memfd:shaders")
    first.close()
    assert take(service, 3) == saved, "the first start compiled the same shader again"
    print("PASS the first start after a power-off takes them, and no other container does")

    # The files of this service are newer than the stored ones.
    give(service, 3, packed((b"old", b"x")))
    Container(service, 3, 3).close()
    assert take(service, 3) == saved
    # Wrong data writes nothing outside of the folder and stops nothing.
    give(service, 5, packed((b"../out", b"x"), (b"/out", b"x"), (b"a/../../out", b"x"), (b"a//b", b"x"), (b"a\0b", b"x"),
                            (b"", b"x"), (b"good/one", b"yes")) + b"\xff" * 9)
    Container(service, 4, 5).close()
    assert files(store) == {**files(store), "2/good/one": 3} and len(files(store / "2")) == 1
    assert not list(store.parent.rglob("out"))
    service.ask(OP_SHADERS_GIVE, 0, u64(5, 4) + b"late", expected=ERR_INVALID)
    service.ask(OP_SHADERS_TAKE, 0, u64(5), expected=ERR_INVALID)
    print("PASS wrong data stays inside the folder")

    # CranOS has files from a clean start of a program. A temporary start gets them and leaves nothing.
    number = iter(range(5, 1000))
    give(service, 0, saved)
    named = Container(service, next(number), 6)
    assert not files(store / "3"), "a container with a number got the files of a temporary start"
    named.close()
    temporary = Container(service, next(number), None).compile()
    assert temporary.user() == FIRST_USER + 4
    assert files(store / "4") == files(store / "1"), "the start compiled the same shader again"
    assert not holds(temporary.worker, "memfd:shaders")
    second = Container(service, next(number), None)
    assert second.user() < 31000, "a second temporary start got files"
    second.close()
    temporary.close()
    after = Container(service, next(number), 9)
    assert after.user() == FIRST_USER + 4 and not files(store / "4"), "a temporary start left files"
    service.ask(OP_SHADERS_TAKE, 0, u64(0, 0), expected=ERR_INVALID)
    after.close()
    print("PASS a temporary start gets the files of a clean start and leaves nothing")
    several_programs(service, store, number)
    other.close()
    service.close()


def pair(name, data):
    """Two files of the NVIDIA driver. A pair without a shader has only its first 32 bytes."""
    return ((f"{DRIVER}{name}.bin".encode(), HEAD + data), (f"{DRIVER}{name}.toc".encode(), HEAD + data))


def several_programs(service, store, number):
    """The container gets the sets from the clean starts of all its programs beside its own files."""
    end, device = packed((b"", b"")), (b"virgl-device-0",)
    first = end + packed(*pair("container0", b"one"), *pair("container1", b""), (*device, b"first"))
    second = end + packed(*pair("2c2dd5bd0998eb73", b"two"), (*device, b"second"), (b"other/file", b"x"))

    def of_driver(folder):
        return {path.name: path.read_bytes()[len(HEAD):] for path in (folder / DRIVER).iterdir()}

    def start(container, *sets):
        give(service, container, b"".join(sets))
        worker = Container(service, next(number), container)
        folder = store / str(worker.user() - FIRST_USER)
        return worker, folder

    def both(name, data):
        return {name + ".bin": data, name + ".toc": data}

    worker, folder = start(40, first, second)
    assert of_driver(folder) == both("clean0", b"one") | both("clean1", b"two"), of_driver(folder)
    assert (folder / "virgl-device-0").read_bytes() == b"first" and (folder / "other/file").exists()
    # The driver writes the pair of the container and leaves the other ones alone.
    for name, data in pair("container0", b"own"):
        path = folder / name.decode()
        path.write_bytes(data)
        os.chown(path, worker.user(), worker.user())
    worker.close()
    own = take(service, 40)
    assert HEAD + b"own" in own and b"clean0" not in own and HEAD + b"one" not in own, own
    print("PASS a container gets the files from the clean starts of all its programs and returns only its own")

    worker, folder = start(40, second)
    assert of_driver(folder) == both("container0", b"own") | both("clean0", b"two"), of_driver(folder)
    worker.close()
    assert take(service, 40) == own
    print("PASS another set of programs replaces them, and the files of the container stay")

    # After a power-off all of them come from CranOS. An older service gave its pairs other names.
    old = packed(*pair("2c2dd5bd0998eb73", b"old"), (*device, b"own"))
    worker, folder = start(41, old, first)
    assert of_driver(folder) == both("clean0", b"one") and (folder / "virgl-device-0").read_bytes() == b"own"
    worker.close()
    many = [end + packed(*pair("container0", b"%d" % at)) for at in range(MOST_CLEAN + 3)]
    worker, folder = start(42, own, *many)
    names = [f"clean{at}" for at in range(MOST_CLEAN)] + ["container0"]
    assert sorted(of_driver(folder)) == sorted(name + part for name in names for part in (".bin", ".toc"))
    worker.close()
    worker, folder = start(43)
    assert not (folder / DRIVER).exists(), "a container without a set got one"
    worker.close()
    print("PASS the own files come first, and the list of sets has an end")


if __name__ == "__main__":
    main()
