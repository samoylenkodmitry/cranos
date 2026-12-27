#!/usr/bin/env python3
"""Start the display server of the Linux guest with a graphics card that answers late.

A program must connect and show a picture before the card is ready. A request that needs the card must
wait for it. The test runs the real server on this computer with a small graphics driver of its own, so
it needs no card and no CranOS. It needs a C compiler and wayland-scanner.
"""
import argparse
import array
import mmap
import os
from pathlib import Path
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "linux_app"))
from build import build_compositor  # noqa: E402

WIDTH, HEIGHT = 640, 480
FLAGS = ("-O2", "-Wall", "-Wextra", "-Werror")


def text(value):
    data = value.encode() + b"\0"
    return struct.pack("<I", len(data)) + data + bytes(-len(data) % 4)


class Program:
    """A program that speaks the Wayland protocol itself, so each step of the start is visible."""

    def __init__(self, path):
        self.socket = socket.socket(socket.AF_UNIX)
        self.socket.connect(str(path))
        self.socket.settimeout(10)
        self.data, self.next, self.globals, self.fds = b"", 2, {}, []
        self.registry = self.new(1, 1)
        self.wait()
        self.globals = {name.rstrip(b"\0").decode(): (number, version) for number, name, version in self.globals_seen}

    def send(self, target, opcode, body=b"", fds=()):
        message = struct.pack("<IHH", target, opcode, 8 + len(body)) + body
        self.socket.sendmsg([message], [(socket.SOL_SOCKET, socket.SCM_RIGHTS, array.array("i", fds))] if fds else [])

    def new(self, target, opcode, before=b"", after=b"", fds=()):
        """Sends a request that makes an object. Returns its number."""
        number, self.next = self.next, self.next + 1
        self.send(target, opcode, before + struct.pack("<I", number) + after, fds)
        return number

    def bind(self, name, version):
        number, offered = self.globals[name]
        assert offered >= version, (name, offered)
        return self.new(self.registry, 0, struct.pack("<I", number) + text(name) + struct.pack("<I", version))

    def events(self):
        """The next events of the server."""
        while True:
            while len(self.data) >= 8:
                target, opcode, size = struct.unpack_from("<IHH", self.data)
                if len(self.data) < size:
                    break
                body, self.data = self.data[8:size], self.data[size:]
                yield target, opcode, body
            data, control, _, _ = self.socket.recvmsg(65536, 1024)
            if not data:
                raise EOFError
            for _, _, fds in control:
                self.fds += array.array("i", fds)
            self.data += data

    def wait(self, wanted=None):
        """Reads events until the server answered every request, or until the wanted event."""
        self.globals_seen = getattr(self, "globals_seen", [])
        done = None if wanted else self.new(1, 0)
        for target, opcode, body in self.events():
            assert (target, opcode) != (1, 0), body
            if target == self.registry and opcode == 0:
                number, size = struct.unpack_from("<II", body)
                self.globals_seen.append((number, body[8:8 + size], struct.unpack_from("<I", body, len(body) - 4)[0]))
            if target == done or (target, opcode) == wanted:
                return body

    def show(self, color):
        """Opens a window and shows a picture from ordinary memory."""
        compositor, shm = self.bind("wl_compositor", 4), self.bind("wl_shm", 1)
        base = self.bind("xdg_wm_base", 1)
        surface = self.new(compositor, 0)
        window = self.new(base, 2, after=struct.pack("<I", surface))
        self.new(window, 1)
        self.send(surface, 6)
        serial = self.wait((window, 0))
        self.send(window, 4, serial)
        size = WIDTH * HEIGHT * 4
        fd = os.memfd_create("picture")
        os.truncate(fd, size)
        with mmap.mmap(fd, size) as memory:
            memory[:] = struct.pack("<I", color) * (WIDTH * HEIGHT)
        pool = self.new(shm, 0, after=struct.pack("<i", size), fds=(fd,))
        os.close(fd)
        buffer = self.new(pool, 0, after=struct.pack("<iiiiI", 0, WIDTH, HEIGHT, WIDTH * 4, 1))
        self.send(surface, 1, struct.pack("<Iii", buffer, 0, 0))
        self.send(surface, 2, struct.pack("<iiii", 0, 0, WIDTH, HEIGHT))
        self.send(surface, 6)
        self.wait()

    def ask_formats(self):
        """Asks for the picture formats of the card. The answer needs the card."""
        return self.new(self.bind("zwp_linux_dmabuf_v1", 4), 2)

    def formats(self, feedback):
        """The formats in the answer."""
        size, = struct.unpack("<I", self.wait((feedback, 1)))
        with os.fdopen(self.fds.pop(0), "rb") as table:
            return list(struct.iter_unpack("<IIQ", os.pread(table.fileno(), size, 0)))

    def waits(self):
        """True if the server does not answer now."""
        self.socket.settimeout(0.3)
        try:
            self.wait()
        except TimeoutError:
            return True
        finally:
            self.socket.settimeout(10)
        return False


class Server:
    def __init__(self, tmp, binary, driver, name, **env):
        self.folder = tmp / name
        self.folder.mkdir()
        self.gate, self.shares, self.dump = (self.folder / part for part in ("gate", "shares", "dump.ppm"))
        self.path = self.folder / "display-0"
        self.process = subprocess.Popen(
            [binary, "--drm", "/dev/null", "--width", str(WIDTH), "--height", str(HEIGHT), "--socket", "display-0",
             "--dump", self.dump],
            env=os.environ | {"XDG_RUNTIME_DIR": str(self.folder), "LD_PRELOAD": str(driver), "CARD_GATE": str(self.gate),
                              "CRANOS_WL_OPAQUE_FD_FILE": str(self.shares), **env})
        self.later = Path(f"{self.shares}.later")

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.process.kill()
        self.process.wait()

    def until(self, done, what):
        end = time.monotonic() + 10
        while not done():
            assert self.process.poll() is None, f"the server ended with status {self.process.returncode}"
            assert time.monotonic() < end, what
            time.sleep(0.005)

    def connect(self):
        self.until(self.path.exists, "the server waits for the card before it opens its socket")
        return Program(self.path)


def check(tmp, binary, driver):
    with Server(tmp, binary, driver, "late") as server:
        program = server.connect()
        assert server.later.exists() and not server.shares.exists()
        program.show(0x336699)
        server.until(server.dump.exists, "no picture before the card is ready")
        assert server.dump.read_bytes().endswith(bytes((0x33, 0x66, 0x99)))
        print("PASS a program shows its picture before the card is ready")
        # The event loop takes this signal while the thread of the card runs.
        server.process.send_signal(signal.SIGHUP)
        program.wait()
        assert server.process.poll() is None
        print("PASS the thread of the card takes no signal")
        second = server.connect()
        feedback = second.ask_formats()
        assert second.waits(), "the server answered without the card"
        server.gate.touch()
        formats = second.formats(feedback)
        assert {modifier for _, _, modifier in formats} == {0, 77} and len(formats) == 8, formats
        assert server.shares.exists() and not server.later.exists()
        program.wait()
        print("PASS a request for the formats of the card waits for the card")
        server.process.terminate()
        assert server.process.wait(10) == 0
    with Server(tmp, binary, driver, "fails", CARD_FAILS="1") as server:
        program = server.connect()
        server.gate.touch()
        assert server.process.wait(10) == 1
        assert not server.later.exists() and not server.shares.exists()
        print("PASS the server ends with status 1 if the card fails after the start of a program")
    with Server(tmp, binary, driver, "ends") as server:
        server.connect()
        server.process.terminate()
        time.sleep(0.1)
        server.gate.touch()
        assert server.process.wait(10) == 0
        print("PASS the server ends in order while the card starts")
    # The question has no room for its second file. The server answers before it opens its socket.
    with Server(tmp, binary, driver, "early", CRANOS_WL_OPAQUE_FD_FILE=str(tmp / "missing/shares")) as server:
        time.sleep(0.5)
        assert not server.path.exists() and server.process.poll() is None
        server.gate.touch()
        server.connect()
        print("PASS a server without a place for the question answers before it opens its socket")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--server", type=Path, help="a ready wl_headless")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="cranos-card-") as directory:
        tmp = Path(directory)
        binary = args.server.resolve() if args.server else build_compositor(tmp)
        driver = tmp / "slow_card.so"
        subprocess.run(["cc", *FLAGS, "-shared", "-fPIC", HERE / "venus_test/slow_card.c", "-o", driver], check=True)
        check(tmp, binary, driver)


if __name__ == "__main__":
    main()
