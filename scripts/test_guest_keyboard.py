#!/usr/bin/env python3
"""Type with the keyboard layouts of the desktop in a Wayland program and in an X11 program.

The test runs the display server of the Linux guest on this computer, without CranOS. It writes the
same events as the desktop and reads the text of two small programs. It needs a C compiler,
wayland-scanner and Xwayland.
"""
import argparse
import os
from pathlib import Path
import queue
import struct
import subprocess
import sys
import tempfile
import threading
import time

from test_guest_windows_boot import HERE, build_client

sys.path.insert(0, str(HERE / "linux_app"))
from build import build_compositor  # noqa: E402

KEY, KEYBOARD = 3, 11
CTRL, SHIFT, ALT_GR = 29, 42, 100
A, C, E, Q, CIRCUMFLEX, KEYPAD_7 = 30, 46, 18, 16, 41, 71


def layout_words(names, active, caps=False):
    """The two words of the event, as Layouts::words builds them."""
    codes = [(ord(name[0]) & 31) << 5 | ord(name[1]) & 31 for name in names.split(",")] + [0] * 3
    state = names.split(",").index(active) | caps << 2
    return codes[0] | codes[1] << 10 | state << 20, codes[2] | codes[3] << 10


class Typist:
    """One program with its window and the events for it."""

    def __init__(self, events, command, env):
        self.events = events
        self.program = subprocess.Popen(command, env=env, stdout=subprocess.PIPE, text=True)
        self.lines = queue.Queue()
        threading.Thread(target=self.read, daemon=True).start()

    def read(self):
        for line in self.program.stdout:
            self.lines.put(line.rstrip("\n"))

    def send(self, kind, a, b):
        self.events.write(struct.pack("<Q", kind << 48 | a << 24 | b))

    def layouts(self, names, active, caps=False):
        self.send(KEYBOARD, *layout_words(names, active, caps))

    def tap(self, *keys):
        for key in keys:
            self.send(KEY, key, 1)
        for key in reversed(keys):
            self.send(KEY, key, 0)

    def expect(self, *texts):
        for text in texts:
            line = self.lines.get(timeout=20)
            assert line == text, (line, text)

    def close(self):
        self.program.terminate()
        self.program.wait(10)


def type_everything(typist):
    # An older desktop never sends the layouts.
    typist.tap(A)
    typist.expect("a")
    typist.layouts("us,ru", "ru")
    typist.tap(A)
    typist.tap(SHIFT, A)
    typist.expect("aф", "aфФ")
    # A shortcut comes with the Latin layout, and the next letter with the own one.
    typist.layouts("us,ru", "us")
    typist.tap(CTRL, C)
    typist.layouts("us,ru", "ru")
    typist.tap(C)
    typist.expect("aфФ^c", "aфФ^cс")
    typist.tap(1)
    typist.expect("")
    typist.layouts("us,ru", "ru", caps=True)
    typist.tap(A)
    typist.expect("Ф")
    # A person with only the Russian layout: the desktop adds the US layout for the shortcuts.
    # Xlib reads a waiting key with the newest list, so the list changes after the letter.
    typist.layouts("ru,us", "ru")
    typist.tap(A)
    typist.expect("Фф")
    for _ in range(12):
        typist.layouts("ru,us", "us")
        typist.tap(CTRL, C)
        typist.layouts("ru,us", "ru")
        typist.tap(C)
        typist.expect("Фф^c", "Фф^cс")
        typist.tap(1)
        typist.expect("")
        typist.tap(SHIFT, A)
        typist.tap(A)
        typist.expect("Ф", "Фф")
    typist.layouts("de,us", "de")
    typist.tap(ALT_GR, Q)
    typist.tap(KEYPAD_7)
    typist.expect("Фф@", "Фф@7")


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    with tempfile.TemporaryDirectory(prefix="cranos-keyboard-") as directory:
        tmp = Path(directory)
        server, client = build_compositor(tmp), build_client(tmp)
        x11 = tmp / "typing_x11"
        subprocess.run(["cc", "-O2", "-Wall", "-Wextra", "-Werror", HERE / "guest_windows/typing_x11.c",
                        "-o", x11, "-lX11"], check=True)
        fifo = tmp / "events"
        os.mkfifo(fifo)
        env = os.environ | {"XDG_RUNTIME_DIR": directory, "WAYLAND_DISPLAY": "keyboard-0"}
        display = subprocess.Popen([server, "--no-vulkan", "--drm", "/dev/null", "--width", "640", "--height", "480",
                                    "--socket", "keyboard-0", "--event-fifo", fifo], env=env)
        try:
            end = time.monotonic() + 20
            while not (tmp / "keyboard-0").exists():
                assert display.poll() is None and time.monotonic() < end, "the display server does not start"
                time.sleep(0.05)
            with open(fifo, "wb", buffering=0) as events:
                typist = Typist(events, [client, "typing"], env)
                typist.expect("ready")
                type_everything(typist)
                # The dead key goes to the program. The desktop does not join it with the letter.
                typist.tap(CIRCUMFLEX)
                typist.tap(E)
                typist.expect("Фф@7[dead_circumflex]", "Фф@7[dead_circumflex]e")
                typist.close()
                print("PASS a Wayland program gets the letters of each layout", flush=True)

                number = next(n for n in range(70, 200) if not Path(f"/tmp/.X11-unix/X{n}").exists())
                server = subprocess.Popen(["Xwayland", f":{number}", "-shm", "-geometry", "640x480", "-nolisten",
                                           "tcp", "-noreset"], env=env)
                try:
                    while not Path(f"/tmp/.X11-unix/X{number}").exists():
                        assert server.poll() is None and time.monotonic() < end + 20, "Xwayland does not start"
                        time.sleep(0.05)
                    typist = Typist(events, [x11], env | {"DISPLAY": f":{number}"})
                    typist.expect("ready")
                    time.sleep(0.5)
                    type_everything(typist)
                    print("PASS an X11 program gets the letters of each layout", flush=True)
                    # The desktop sends no repeats to a Linux program, because the X server makes them.
                    typist.tap(1)
                    typist.expect("")
                    typist.send(KEY, A, 1)
                    typist.expect("a", "aa", "aaa")
                    typist.send(KEY, A, 0)
                    typist.close()
                    print("PASS an X11 program gets the repeats of a held key", flush=True)
                finally:
                    server.terminate()
                    server.wait(10)
        finally:
            display.terminate()
            display.wait(10)


if __name__ == "__main__":
    main()
