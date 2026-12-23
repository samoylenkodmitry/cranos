"""Pictures of programs for the dock and the launcher of CranOS.

An image can hold the file `apps/<program>.icon`: the word CRANICO1, the width and the height as
little-endian numbers of 32 bits, and the pixels, the top row first. A pixel has one byte each for
red, green, blue and alpha. CranOS shows the first letter of the name for a program without this file.

A picture belongs to a package, so it is data from other people. Only `rsvg-convert` reads it. It gets
the picture through a pipe and opens no other file then. A picture that does not work gives no icon.
"""
import base64
import os
from pathlib import Path
import re
import resource
import struct
import subprocess
import sys
import zlib

MAGIC = b"CRANICO1"
SIZE = 128
CONVERT = "/usr/bin/rsvg-convert"
SECONDS = 10
MEMORY = 1 << 30
MAX_SOURCE = 4 << 20
MAX_PNG_SIDE = 4096
PNG = b"\x89PNG\r\n\x1a\n"


def inside(path: str, root: Path) -> Path | None:
    """Return the file behind `path` of the package root. A link of a package can name a full path."""
    for _ in range(16):
        if not path.startswith(("/usr/", "/opt/")):
            return None
        here = root / path.lstrip("/")
        if not here.is_symlink():
            real = here.resolve()
            return real if here.is_file() and real.is_relative_to(root.resolve()) else None
        path = os.path.normpath(os.path.join(os.path.dirname(path), os.readlink(here)))
    return None


def candidates(name: str, root: Path) -> list[str]:
    """Paths for the value of `Icon=`, the best one first: a PNG of the right size, a larger PNG,
    an SVG, a smaller PNG."""
    if name.startswith("/"):
        return [os.path.normpath(name)]
    name = re.sub(r"\.(png|svg|xpm)$", "", name)
    if not re.fullmatch(r"\w[\w.+@ -]{0,127}", name):
        return []
    theme = "/usr/share/icons/hicolor"
    sizes = {}
    folder = root / theme.lstrip("/")
    for entry in folder.iterdir() if folder.is_dir() else ():
        if found := re.fullmatch(r"(\d+)x\1(?:@(\d))?", entry.name):
            sizes[entry.name] = int(found[1]) * int(found[2] or 1)
    large = sorted((size, folder) for folder, size in sizes.items() if size >= SIZE)
    small = sorted(((size, folder) for folder, size in sizes.items() if size < SIZE), reverse=True)
    png = "{}/{}/apps/{}.png".format
    return [
        *(png(theme, folder, name) for _, folder in large),
        f"{theme}/scalable/apps/{name}.svg",
        f"{theme}/scalable/apps/{name}.png",
        f"/usr/share/pixmaps/{name}.svg",
        *(png(theme, folder, name) for _, folder in small),
        f"/usr/share/pixmaps/{name}.png",
    ]


def limit_memory() -> None:
    resource.setrlimit(resource.RLIMIT_AS, (MEMORY, MEMORY))


def convert(source: bytes) -> bytes:
    """Return a PNG of rsvg-convert that fits into the icon and keeps the shape of the picture."""
    side = SIZE
    if source.startswith(PNG):
        width, height = struct.unpack(">II", source[16:24])
        if not (0 < width <= MAX_PNG_SIDE and 0 < height <= MAX_PNG_SIDE):
            raise ValueError(f"a picture of {width} x {height}")
        # A small picture keeps its size, because a larger copy looks blurred.
        side = min(SIZE, max(width, height))
        data = base64.b64encode(source).decode()
        source = (
            f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}">'
            f'<image width="{width}" height="{height}" href="data:image/png;base64,{data}"/></svg>'
        ).encode()
    done = subprocess.run(
        [CONVERT, "--keep-aspect-ratio", "--width", str(side), "--height", str(side)],
        input=source, capture_output=True, timeout=SECONDS, check=True,
        # A thread for each processor would need more memory than the limit allows.
        env={"PATH": "/usr/bin:/bin", "LC_ALL": "C", "RAYON_NUM_THREADS": "1"},
        # macOS, where only the tests run, has no such limit.
        preexec_fn=limit_memory if sys.platform == "linux" else None,
    )
    return done.stdout


def pixels(png: bytes) -> tuple[int, int, list[bytes]]:
    """Return the width, the height and the rows of a PNG in the two forms that rsvg-convert writes.
    An opaque picture has no alpha."""
    width, height, *form = struct.unpack(">IIBBBBB", png[16:29])
    channels = {6: 4, 2: 3}.get(form[1])
    if not png.startswith(PNG) or form != [8, form[1], 0, 0, 0] or not channels or max(width, height) > SIZE:
        raise ValueError("another kind of PNG")
    data, at = b"", len(PNG)
    while at < len(png):
        (length,), kind = struct.unpack(">I", png[at:at + 4]), png[at + 4:at + 8]
        if kind == b"IDAT":
            data += png[at + 8:at + 8 + length]
        at += length + 12
    stride = width * channels
    lines = zlib.decompressobj().decompress(data, (stride + 1) * height)
    if len(lines) != (stride + 1) * height:
        raise ValueError("a short PNG")
    rows, above = [], bytes(stride)
    for start in range(0, len(lines), stride + 1):
        kind, row = lines[start], bytearray(lines[start + 1:start + 1 + stride])
        if kind > 4:
            raise ValueError("an unknown PNG filter")
        for i in range(stride):
            left, up = row[i - channels] if i >= channels else 0, above[i]
            if kind == 1:
                row[i] = (row[i] + left) & 255
            elif kind == 2:
                row[i] = (row[i] + up) & 255
            elif kind == 3:
                row[i] = (row[i] + (left + up) // 2) & 255
            elif kind == 4:
                corner = above[i - channels] if i >= channels else 0
                guess = left + up - corner
                near = min((left, up, corner), key=lambda value: abs(guess - value))
                row[i] = (row[i] + near) & 255
        above = bytes(row)
        if channels == 3:
            row = b"".join(above[at:at + 3] + b"\xff" for at in range(0, stride, 3))
        rows.append(bytes(row))
    return width, height, rows


def centered(width: int, height: int, rows: list[bytes]) -> bytes:
    """Return the content of an icon file. The space around a flat or a small picture is clear."""
    left, top = (SIZE - width) // 2, (SIZE - height) // 2
    clear = bytes(SIZE * 4)
    body = [clear] * top
    body += [bytes(left * 4) + row + bytes((SIZE - width - left) * 4) for row in rows]
    body += [clear] * (SIZE - height - top)
    return MAGIC + struct.pack("<II", SIZE, SIZE) + b"".join(body)


def picture(name: str, root: Path = Path("/")) -> bytes | None:
    """Return the icon file for the value of `Icon=` in a desktop entry, or None without a picture."""
    for path in candidates(name, root):
        file = inside(path, root)
        if file is None:
            continue
        try:
            if file.stat().st_size > MAX_SOURCE:
                raise ValueError("the file is too large")
            width, height, rows = pixels(convert(file.read_bytes()))
            if not any(any(row[3::4]) for row in rows):
                raise ValueError("nothing is visible")
            return centered(width, height, rows)
        except (OSError, ValueError, struct.error, zlib.error, subprocess.SubprocessError) as error:
            print(f"no icon from {path}: {error}", file=sys.stderr)
    return None
