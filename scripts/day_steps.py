"""Run the steps of a long desktop test, keep the evidence and go on after a failed step.

A step ends as passed, failed or not run. A failed step keeps a picture, the controls on the screen
and the end of the kernel log. The module also reads work_day_page.html from the screen.
"""
from http.client import HTTPException
import json
from pathlib import Path
import struct
import subprocess
import time
import traceback
import zlib

from cranos_ctl import CranosClient
from test_rust_app import Desktop

NO_ANSWER = (OSError, HTTPException, ValueError)


def folder_support(tmp):
    """Return the debugfs commands that give an image the program for homes and mounts in folders."""
    subprocess.run(["cc", "-O2", "-Wall", "-Wextra", "-Werror", Path(__file__).parent / "linux_app/vfs_ro.c",
                    "-o", tmp / "vfs_ro"], check=True)
    (tmp / "one").write_text("1\n")
    return ["rm /vfs_ro", "write vfs_ro /vfs_ro", "sif /vfs_ro mode 0100755",
            "rm /etc/cran-vfs-ro-v1", "write one /etc/cran-vfs-ro-v1",
            "rm /etc/cran-vfs-daemon-v1", "write one /etc/cran-vfs-daemon-v1"]


class NotRun(Exception):
    """The step cannot run on this machine or without an earlier step."""


class Steps:
    """Use an instance as `with steps("name", needs=["an earlier step"]):`."""

    def __init__(self, desktop, folder, log=None):
        self.desktop, self.folder, self.log = desktop, folder, log
        self.rows, self.faults, self.numbers, self.gaps = [], [], {}, []
        folder.mkdir(parents=True, exist_ok=True)

    def __call__(self, name, needs=()):
        self.name, self.needs = name, needs
        return self

    def __enter__(self):
        print(f"--- {self.name}", flush=True)
        self.began, self.notes = time.monotonic(), []
        self.missing = [name for name in self.needs if self.state(name) != "pass"]
        return self

    def state(self, name):
        return next((row["state"] for row in reversed(self.rows) if row["name"] == name), "not run")

    def ready(self):
        """Stop the step here when an earlier step is missing. Call it first in the block."""
        if self.missing:
            raise NotRun(f"needs: {', '.join(self.missing)}")

    def note(self, text):
        print(f"    {text}", flush=True)
        self.notes.append(str(text))

    def number(self, name, value, unit=""):
        self.numbers[name] = value
        self.note(f"{name}: {value}{' ' + unit if unit else ''}")

    def fault(self, text):
        """Record what a person would complain about. The step goes on."""
        self.faults.append({"step": self.name, "text": text, "picture": self.picture("fault")})
        self.note(f"FAULT {text}")

    def not_tested(self, text):
        """Name something that this run leaves out. The table shows it, so that nobody reads a pass for it."""
        if text not in self.gaps:
            self.gaps.append(text)
            self.write()

    def picture(self, label):
        name = f"{len(self.rows) + 1:02}-{slug(self.name)}-{slug(label)}.png"
        try:
            bmp = self.desktop.client.get("/screen.bmp?scale=1", timeout=45)[0]
            (self.folder / name).write_bytes(png(bmp))
        except NO_ANSWER as error:
            return f"no picture: {error}"
        return name

    def __exit__(self, kind, error, trace):
        if kind and not issubclass(kind, Exception):
            return False
        state = "not run" if kind is NotRun else "fail" if kind else "pass"
        row = {"name": self.name, "state": state, "seconds": round(time.monotonic() - self.began, 1),
               "notes": self.notes}
        if error:
            row["reason"] = f"{kind.__name__}: {error}"[:600] if state == "fail" else str(error)
        if state == "fail":
            where = traceback.extract_tb(trace)[-1]
            row["at"] = f"{where.name}, line {where.lineno}"
            self.evidence()
        self.rows.append(row)
        print(f"{state.upper()} {self.name} {row.get('reason', '')}", flush=True)
        self.write()
        return True

    def evidence(self):
        stem = f"{len(self.rows) + 1:02}-{slug(self.name)}"
        self.picture("failed")
        for path, name in (("/desktop/controls", "controls.json"), ("/vm/window", "guests.json")):
            try:
                (self.folder / f"{stem}-{name}").write_bytes(self.desktop.client.get(path, timeout=20)[0])
            except NO_ANSWER as error:
                self.note(f"no {name}: {error}")
        text = self.log_text()
        if text:
            (self.folder / f"{stem}-log.txt").write_text(text[-20000:])

    def log_text(self):
        try:
            if self.log:
                return self.log.read_text(errors="replace")
            return self.desktop.client.get("/logs", timeout=20)[0].decode(errors="replace")
        except NO_ANSWER:
            return ""

    def write(self):
        result = {"steps": self.rows, "faults": self.faults, "numbers": self.numbers, "not tested": self.gaps}
        (self.folder / "result.json").write_text(json.dumps(result, indent=1) + "\n")

    def table(self):
        width = max((len(row["name"]) for row in self.rows), default=0)
        lines = [f"{row['name']:<{width}}  {row['state']:<7}  {row['seconds']:>6} s  {row.get('reason', '')}"
                 for row in self.rows]
        lines += [f"fault: {fault['step']}: {fault['text']} ({fault['picture']})" for fault in self.faults]
        lines += [f"not tested: {gap}" for gap in self.gaps]
        return "\n".join(lines)

    def failed(self):
        return [row["name"] for row in self.rows if row["state"] == "fail"]


def slug(text):
    return "".join(c if c.isalnum() else "-" for c in text.lower()).strip("-")[:40]


def wait_for(what, ready, seconds=30, pause=0.1):
    """Return the first true value. No answer and a missing field count as not ready."""
    end = time.monotonic() + seconds
    last = None
    while True:
        try:
            if value := ready():
                return value
            last = value
        except (*NO_ANSWER, LookupError) as error:
            last = f"{type(error).__name__} {error}"
        assert time.monotonic() < end, f"no {what} after {seconds} s, last: {str(last)[:300]}"
        time.sleep(pause)


def connect(port, capture=None, host="127.0.0.1", token=None):
    return Desktop(CranosClient(host, port, token), capture)


class Picture:
    """Rows of 24-bit pixels from a BMP file of the screen."""

    def __init__(self, bmp):
        self.start, _, self.width, self.height = struct.unpack_from("<IIii", bmp, 10)
        self.data, self.pitch = bmp, (self.width * 3 + 3) & ~3
        assert self.height > 0 and bmp[28:30] == b"\x18\x00"

    def row(self, y, x=0, width=None):
        """Return the pixels of a part of one row in the order blue, green, red."""
        at = self.start + (self.height - 1 - y) * self.pitch + 3 * x
        return self.data[at:at + 3 * (self.width - x if width is None else width)]

    def pixel(self, x, y):
        blue, green, red = self.row(y, x, 1)
        return red, green, blue

    def blocks(self, y, x, width, colour):
        """Count the separate parts of one row that have a colour."""
        row, found, inside = self.row(y, x, width), 0, False
        wanted = colour[::-1]
        for at in range(0, len(row), 3):
            now = all(abs(a - b) < 48 for a, b in zip(row[at:at + 3], wanted))
            found += now and not inside
            inside = now
        return found


def png(bmp):
    picture = Picture(bmp)
    lines = bytearray()
    for y in range(picture.height):
        row = bytearray(picture.row(y))
        row[0::3], row[2::3] = row[2::3], row[0::3]
        lines += b"\0" + row

    def chunk(kind, data):
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    head = struct.pack(">IIBBBBB", picture.width, picture.height, 8, 2, 0, 0, 0)
    data = chunk(b"IDAT", zlib.compress(bytes(lines), 6))
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", head) + data + chunk(b"IEND", b"")


FRAME_W, FRAME_H, EDGE, CELL, ACROSS, DOWN = 400, 216, 8, 4, 96, 50


def read_page(bmp):
    """Return the state of work_day_page.html on the screen, or None.

    The page can have another size on the screen. `at` converts a place of the page.
    """
    picture, mark = Picture(bmp), b"\xff\x00\xff" * (FRAME_W // 2)
    y = 0
    while y < picture.height:
        row = picture.row(y)
        at = row.find(mark)
        if at < 0 or at % 3:
            y += 1
            continue
        left = right = at // 3
        while right < picture.width and row[3 * right:3 * right + 3] == b"\xff\x00\xff":
            right += 1
        middle, bottom = left + 1, y
        while bottom < picture.height and picture.pixel(middle, bottom) == (255, 0, 255):
            bottom += 1
        if found := decode(picture, left, y, right - left, bottom - y):
            return found
        y = bottom
    return None


def decode(picture, left, top, width, height):
    across, down = width / FRAME_W, height / FRAME_H
    if not (0.5 < across < 4 and 0.5 < down < 4):
        return None
    bits = []
    for j in range(DOWN):
        y = top + int((EDGE + (j + 0.5) * CELL) * down)
        if y >= picture.height:
            return None
        row = picture.row(y)
        for i in range(ACROSS):
            bits.append(row[3 * (left + int((EDGE + (i + 0.5) * CELL) * across)) + 1] > 127)
    data = bytes(sum(bit << 7 - k for k, bit in enumerate(bits[at:at + 8])) for at in range(0, len(bits), 8))
    size, crc = struct.unpack_from(">HI", data)
    body = data[6:6 + size]
    if len(body) != size or zlib.crc32(body) != crc:
        return None
    state = json.loads(body)
    state["at"] = lambda x, y: (round(left + x * across), round(top + y * down))
    return state


BLUE, GREEN, YELLOW = (0x20, 0x60, 0xC0), (0x20, 0x80, 0x40), (0xE0, 0xC0, 0x20)


def program_blocks(desktop):
    """Read the window of test_unsaved.c: typed characters, saved files, and 1 if it reads its keys."""
    found = desktop.controls(tag="guest:view")
    if not found:
        raise LookupError("no guest picture on the desktop")
    x, y, width, height = (round(found[0][key]) for key in ("x", "y", "w", "h"))
    picture = Picture(desktop.client.get("/screen.bmp?scale=1", timeout=45)[0])
    return tuple(picture.blocks(y + round(row * height / 700), x, width, color)
                 for row, color in ((68, BLUE), (116, GREEN), (176, YELLOW)))


class Page:
    """The test page in a browser window that is on the screen."""

    def __init__(self, desktop):
        self.desktop = desktop

    def look(self):
        return read_page(self.desktop.client.get("/screen.bmp?scale=1", timeout=45)[0])

    def wait(self, what, ready=lambda state: True, seconds=30):
        last = None

        def check():
            nonlocal last
            last = self.look()
            return last if last and ready(last) else None
        try:
            return wait_for(what, check, seconds, 0.3)
        except AssertionError as error:
            raise AssertionError(f"{error}; the page shows {last}") from None

    def click(self, name, check=True):
        """Click in the page. A browser can open a bar of its own between the look and the click, and the page moves
        down. Then the click missed, so a person clicks again at the new place."""
        state = self.wait("test page")
        point = state["at"](*state["place"][name])
        self.desktop.click(point)
        if check:
            time.sleep(0.3)
            state = self.look()
            now = state["at"](*state["place"][name]) if state else point
            if now != point:
                print(f"    the page moved from {point} to {now}, one more click", flush=True)
                self.desktop.click(now)
