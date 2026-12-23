#!/usr/bin/env python3
"""Tests for program_icon.py. The last ones need rsvg-convert and are left out without it."""
import base64
import contextlib
import io
from pathlib import Path
import struct
import sys
import tempfile
import zlib

sys.path.insert(0, str(Path(__file__).resolve().parent))

import program_icon

RED, LIME, CLEAR = (255, 0, 0, 255), (0, 255, 0, 255), (0, 0, 0, 0)


def png(width, height, color, *, filters=(0,), form=(8, 6, 0, 0, 0), extra=b""):
    """A PNG with the pixels color(x, y). Each row uses the next one of the filters."""
    channels = {6: 4, 2: 3}.get(form[1], 1)
    lines, above = b"", bytes(width * channels)
    for y in range(height):
        row = b"".join(bytes(color(x, y)) for x in range(width))
        kind, line = filters[y % len(filters)], bytearray(row)
        for i in range(len(row)):
            left, up = row[i - channels] if i >= channels else 0, above[i]
            corner = above[i - channels] if i >= channels else 0
            guess = left + up - corner
            near = min((left, up, corner), key=lambda value: abs(guess - value))
            line[i] = (row[i] - (0, left, up, (left + up) // 2, near)[kind]) & 255
        lines += bytes([kind]) + line
        above = row
    body = b""
    for kind, data in ((b"IHDR", struct.pack(">IIBBBBB", width, height, *form)),
                       *((b"PLTE", extra) for _ in extra[:1]), (b"IDAT", zlib.compress(lines)), (b"IEND", b"")):
        body += struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))
    return program_icon.PNG + body


def pixel(icon, x, y):
    assert icon[:16] == b"CRANICO1" + struct.pack("<II", 128, 128) and len(icon) == 16 + 128 * 128 * 4
    at = 16 + (y * 128 + x) * 4
    return tuple(icon[at:at + 4])


def place(root, path, data=b"x"):
    file = root / path.lstrip("/")
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_bytes(data)


def quiet(name, root):
    """The icon and the messages about files that give none."""
    with contextlib.redirect_stderr(io.StringIO()) as said:
        return program_icon.picture(name, root), said.getvalue()


@contextlib.contextmanager
def converter(root, script):
    """Use a shell script in place of rsvg-convert."""
    program = root / "convert"
    program.write_text("#!/bin/sh\n" + script + "\n")
    program.chmod(0o755)
    saved, program_icon.CONVERT = program_icon.CONVERT, str(program)
    try:
        yield
    finally:
        program_icon.CONVERT = saved


def test_the_best_picture_comes_first(root):
    for folder in ("16x16", "48x48", "64x64", "64x64@2", "128x128", "256x256", "512x512", "symbolic", "22x24"):
        place(root, f"/usr/share/icons/hicolor/{folder}/apps/editor.png")
    order = [path.removeprefix("/usr/share/") for path in program_icon.candidates("editor", root)]
    hicolor = "icons/hicolor/{}/apps/editor.{}".format
    assert sorted(order[:2]) == [hicolor("128x128", "png"), hicolor("64x64@2", "png")], order
    assert order[2:] == [
        hicolor("256x256", "png"), hicolor("512x512", "png"), hicolor("scalable", "svg"),
        hicolor("scalable", "png"), "pixmaps/editor.svg",
        hicolor("64x64", "png"), hicolor("48x48", "png"), hicolor("16x16", "png"), "pixmaps/editor.png"], order
    # Some entries name a file, and some give the name with its ending.
    assert program_icon.candidates("/opt/editor/logo.png", root) == ["/opt/editor/logo.png"]
    assert program_icon.candidates("editor.png", root) == program_icon.candidates("editor", root)
    assert program_icon.candidates("org.example.Editor-2", root)
    for name in ("", "../../etc/passwd", "a/b", ".hidden", "x" * 200, "a\nb"):
        assert program_icon.candidates(name, root) == [], name


def test_a_link_stays_in_the_package_root(root):
    place(root, "/usr/share/pixmaps/real.png")
    place(root, "/etc/secret.png")
    place(root.parent, "outside.png")
    folder = root / "usr/share/pixmaps"
    for name, target in (("near", "real.png"), ("full", "/usr/share/pixmaps/real.png"), ("chain", "full.png"),
                         ("etc", "/etc/secret.png"), ("up", "../../../etc/secret.png"), ("loop", "loop.png"),
                         ("missing", "none.png")):
        (folder / f"{name}.png").symlink_to(target)
    (root / "usr/share/away").symlink_to(root.parent)
    for name in ("real", "near", "full", "chain"):
        assert program_icon.inside(f"/usr/share/pixmaps/{name}.png", root) == (folder / "real.png").resolve(), name
    for path in ("/usr/share/pixmaps/etc.png", "/usr/share/pixmaps/up.png", "/usr/share/pixmaps/loop.png",
                 "/usr/share/pixmaps/missing.png", "/usr/share/away/outside.png", "/etc/secret.png",
                 "/home/user/x.png", "/usr/share/pixmaps"):
        assert program_icon.inside(path, root) is None, path


def test_each_filter_of_a_png(root):
    def color(x, y):
        return (x * 37 & 255, y * 91 & 255, x * y & 255, 255 - x)

    for filters in ((0,), (1,), (2,), (3,), (4,), (4, 3, 2, 1, 0)):
        width, height, rows = program_icon.pixels(png(31, 17, color, filters=filters))
        assert (width, height) == (31, 17), filters
        assert rows == [b"".join(bytes(color(x, y)) for x in range(31)) for y in range(17)], filters
        opaque = png(31, 17, lambda x, y: color(x, y)[:3], filters=filters, form=(8, 2, 0, 0, 0))
        rows = program_icon.pixels(opaque)[2]
        assert rows == [b"".join(bytes([*color(x, y)[:3], 255]) for x in range(31)) for y in range(17)], filters


def test_a_flat_picture_keeps_its_shape(root):
    (root / "made.png").write_bytes(png(128, 40, lambda x, y: RED if x < 64 else LIME, filters=(1, 4)))
    place(root, "/usr/share/icons/hicolor/scalable/apps/flat.svg", b"<svg/>")
    with converter(root, f"cat '{root}/made.png'"):
        icon, said = quiet("flat", root)
    assert not said, said
    assert [pixel(icon, 64, y) for y in (0, 43, 44, 83, 84, 127)] == [CLEAR, CLEAR, LIME, LIME, CLEAR, CLEAR]
    assert (pixel(icon, 0, 60), pixel(icon, 127, 60)) == (RED, LIME)


def test_a_bad_picture_gives_no_icon(root):
    place(root, "/usr/share/icons/hicolor/scalable/apps/bad.svg", b"<svg/>")
    (root / "clear.png").write_bytes(png(128, 128, lambda x, y: CLEAR))
    (root / "large.png").write_bytes(png(129, 4, lambda x, y: RED))
    (root / "gray.png").write_bytes(png(4, 4, lambda x, y: (x,), form=(8, 0, 0, 0, 0)))
    (root / "short.png").write_bytes(png(4, 4, lambda x, y: RED)[:50])
    saved, program_icon.SECONDS = program_icon.SECONDS, 0.5
    try:
        for script in ("exit 1", "exit 0", "sleep 30", "echo no picture",
                       *(f"cat '{root}/{name}.png'" for name in ("clear", "large", "gray", "short"))):
            with converter(root, script):
                icon, said = quiet("bad", root)
            assert icon is None and "no icon from /usr/share/icons" in said, (script, said)
    finally:
        program_icon.SECONDS = saved
    saved, program_icon.CONVERT = program_icon.CONVERT, str(root / "none")
    try:
        assert quiet("bad", root)[0] is None
    finally:
        program_icon.CONVERT = saved
    assert quiet("unknown", root) == (None, "")
    # The next picture of the list takes the place of a broken one.
    place(root, "/usr/share/icons/hicolor/128x128/apps/bad.png", b"broken")
    (root / "made.png").write_bytes(png(128, 128, lambda x, y: RED))
    with converter(root, f"read -r line; case $line in '<svg/>') cat '{root}/made.png';; *) exit 1;; esac"):
        place(root, "/usr/share/icons/hicolor/scalable/apps/bad.svg", b"<svg/>\n")
        icon, said = quiet("bad", root)
    assert "128x128" in said and pixel(icon, 5, 5) == RED, said
    # A file that is too large does not reach the tool.
    saved, program_icon.MAX_SOURCE = program_icon.MAX_SOURCE, 3
    try:
        assert "too large" in quiet("bad", root)[1]
    finally:
        program_icon.MAX_SOURCE = saved


def test_pictures_of_the_tool(root):
    icons = "/usr/share/icons/hicolor"
    place(root, f"{icons}/256x256/apps/large.png", png(256, 256, lambda x, y: RED if y < 128 else LIME))
    icon, said = quiet("large", root)
    assert not said and (pixel(icon, 0, 0), pixel(icon, 127, 127)) == (RED, LIME), said
    # A small picture is in the middle and keeps its size.
    place(root, f"{icons}/16x16/apps/small.png", png(16, 16, lambda x, y: RED))
    icon, said = quiet("small", root)
    assert not said and sum(pixel(icon, x, y) == RED for x in range(128) for y in range(128)) == 256, said
    assert (pixel(icon, 56, 56), pixel(icon, 71, 71), pixel(icon, 55, 60)) == (RED, RED, CLEAR)
    # Old programs have pictures with a palette.
    colors = png(128, 128, lambda x, y: (x // 64,), form=(8, 3, 0, 0, 0), extra=bytes(RED[:3] + LIME[:3]))
    place(root, "/opt/old/logo.png", colors)
    icon, said = quiet("/opt/old/logo.png", root)
    assert not said and (pixel(icon, 10, 10), pixel(icon, 100, 10)) == (RED, LIME), said

    def drawing(body, size='width="40" height="20"'):
        head = f'<svg xmlns="http://www.w3.org/2000/svg" xmlns:xlink="http://www.w3.org/1999/xlink" {size}>'
        return (head + body + "</svg>").encode()

    place(root, f"{icons}/scalable/apps/flat.svg", drawing('<rect width="40" height="20" fill="lime"/>'))
    icon, said = quiet("flat", root)
    assert not said and [pixel(icon, 64, y) for y in (10, 31, 33, 94, 97)] == [CLEAR, CLEAR, LIME, LIME, CLEAR], said
    # The tool opens no other file, with a full path and with a path next to the picture.
    place(root, f"{icons}/scalable/apps/other.svg", drawing('<rect width="40" height="20" fill="red"/>'))
    other = (root / icons.lstrip("/") / "scalable/apps/other.svg").resolve()
    images = "".join(f'<image x="10" width="30" height="20" {name}="{path}"/>' for name in ("href", "xlink:href")
                     for path in ("other.svg", other, f"file://{other}", "file:///proc/self/cwd/other.svg"))
    entity = f'<!DOCTYPE svg [<!ENTITY e SYSTEM "file://{other}">]>'.encode()
    place(root, f"{icons}/scalable/apps/refer.svg",
          entity + drawing('<rect width="10" height="20" fill="lime"/>' + images + "&e;"))
    icon, said = quiet("refer", root)
    if icon is not None:
        seen = {pixel(icon, x, y) for x in range(128) for y in range(128)}
        assert RED not in seen and LIME in seen, said
    # The same link with the picture inside the file works. So the test above looks at the right place.
    inside = base64.b64encode(other.read_bytes()).decode()
    place(root, f"{icons}/scalable/apps/refer.svg",
          drawing(f'<image x="10" width="30" height="20" href="data:image/svg+xml;base64,{inside}"/>'))
    icon, said = quiet("refer", root)
    assert not said and pixel(icon, 80, 64) == RED, said
    # A drawing with too many parts fails or ends in time.
    parts = '<g id="a0"><rect width="1" height="1"/></g>' + "".join(
        f'<g id="a{n}">' + f'<use href="#a{n - 1}"/>' * 10 + "</g>" for n in range(1, 12))
    place(root, f"{icons}/scalable/apps/bomb.svg", drawing(parts))
    saved, program_icon.SECONDS = program_icon.SECONDS, 1
    try:
        assert quiet("bomb", root)[0] is None
    finally:
        program_icon.SECONDS = saved


def main():
    tests = [value for name, value in globals().items() if name.startswith("test_")]
    for test in tests:
        if test is test_pictures_of_the_tool and not Path(program_icon.CONVERT).exists():
            print(f"SKIP {test.__name__}: no {program_icon.CONVERT}")
            continue
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve() / "root"
            root.mkdir()
            test(root)
        print(f"PASS {test.__name__}")


if __name__ == "__main__":
    main()
