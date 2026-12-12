#!/usr/bin/env python3
"""Run the installed Linux app catalog on disposable CranOS boot media.

The fixture uses the ArchWiki 2026-10 Steam page and the optional XCalc
entry. The host has KVM and nested AMD SVM. No desktop on the host is used.
"""
import argparse
from pathlib import Path
import re
import secrets
import shutil
import struct
import subprocess
import tempfile
import time

from cranos_ctl import CranosClient
from make_usb_image import build_image
from test_ext4_boot import build_gpt_ext4_disk
from test_rust_app import Desktop
from test_task_boot import probe


def region(bmp, x, y, w, h):
    start, _, width, height = struct.unpack_from("<IIii", bmp, 10)
    pitch = (width * 3 + 3) & ~3
    assert 0 <= x < x + w <= width and 0 <= y < y + h <= height
    rows = [start + (height - 1 - j) * pitch + 3 * x for j in range(y, y + h)]
    return b"".join(bmp[i:i + 3 * w] for i in rows)


def check(client, capture, browse_seconds=0, web=False, wine=False, d3d11=False,
          expect_import=None, expect_render=None):
    desktop = Desktop(client, capture)

    def job(action, **args):
        request = dict(name="vm_exec", args=dict(action=action, **args))
        return desktop.post("/tool", request)["result"]

    def state():
        return desktop.get("/vm/window")

    def released():
        assert desktop.get("/vm/status")["vm_arena_used_bytes"] == 0
        assert not state()["active"] and not state()["frame_bytes"]

    def start(index):
        layout = desktop.post("/desktop", dict(action="open", app="guest", surface_id=0,
                                              x=264, y=72, w=1120, h=735))
        win = next(w for w in layout["windows"] if w["app"] == "guest")
        assert (win["x"], win["w"], win["h"]) == (264, 1120, 735)
        menu = desktop.screen(f"launcher-{index}")
        # Each button has a solid left edge. Look for separate rows even
        # when text breaks the horizontal runs of the fill color.
        x = win["x"] + 31
        column = region(menu, x, 0, 1, 600)
        bands = []
        for y in range(len(column) // 3):
            if column[3*y:3*y+3] == bytes((149, 88, 33)):
                if not bands or y > bands[-1][1] + 2:
                    bands.append([y, y])
                bands[-1][1] = y
        assert (len(bands) in (3, 4) if wine else len(bands) == 2), ("Linux menu", bands)
        desktop.click((x + 20, sum(bands[index]) // 2))
        launched = time.monotonic()
        deadline = launched + 90
        while time.monotonic() < deadline:
            info = state()
            assert info["active"], info
            if info["presented"]:
                assert (info["width"], info["height"]) == (1120, 700)
                assert desktop.get("/vm/status")["vm_arena_used_bytes"] > 0
                print(f"Application {index} first frame in {time.monotonic()-launched:.2f}s", flush=True)
                if expect_render:
                    stats = info["render"]
                    if index in (0, 1):
                        assert stats and stats["backend"] == expect_render, info
                        assert stats["clears"] == stats["readbacks"] == 2, info
                        assert stats["fences"] >= 4 and not stats["errors"], info
                        print("PASS Linux DRM client before application", index, stats, flush=True)
                    else:
                        assert stats is None, info
                return info["surface_id"]
            time.sleep(0.1)
        raise AssertionError("missing first application frame")

    def wait_for(label, predicate):
        deadline = time.monotonic() + 25
        while time.monotonic() < deadline:
            assert state()["active"]
            bmp = desktop.screen(label)
            if predicate(bmp):
                return bmp
        raise AssertionError(label)

    def settled(label, predicate):
        # Chrome animates scrolling. Keep the next command out of a pending
        # animation by requiring the same page content on consecutive samples.
        last = None

        def stopped(bmp):
            nonlocal last
            page = region(bmp, 275, 252, 1000, 525)
            matched = predicate(bmp) and page == last
            last = page
            return matched

        return wait_for(label, stopped)

    def wheel(delta):
        desktop.post("/input", dict(type="mouse", action="wheel", x=845, y=593, delta=delta))

    def close(surface):
        status = state()
        assert status["surface_id"] == surface and not status["rejected"]
        print("Closing", status, flush=True)
        if expect_import:
            gpu = status["gpu_imports"]
            cpu = status["cpu_imports"]
            assert gpu + cpu == status["frames"] > 0, status
            if expect_import == "gpu":
                assert gpu > 0, status
            else:
                assert cpu > 0 and not gpu, status
        desktop.post("/desktop", dict(action="close", app="guest", surface_id=surface))
        released()

    def wine_settings():
        third = start(2)
        assert state()["web"] is None
        # Wine 11 opens its Applications tab with a large white list box.
        def pane(bmp):
            return region(bmp, 306, 320, 302, 155)

        # The Graphics tab adds a black font sample where the list was empty.
        def sample(bmp):
            return region(bmp, 305, 414, 280, 26).count(b"\x00\x00\x00")

        wait_for("wine", lambda b: pane(b).count(b"\xff\xff\xff") > 33000 and sample(b) < 50)
        desktop.click((480, 207))
        wait_for("graphics", lambda b: sample(b) > 300)
        assert state()["input_frames"] > 0
        close(third)
        print("PASS Wine responded to input and released guest memory")

    released()
    if d3d11:
        result = job("run", blk="vol0:/cranos/desktop.img", inputs="", mem_mib=1344,
                     max_exits=16000000, cmd="CRANOS_TEST_D3D=1 bash /mnt/launch.sh wine")
        assert "exit_status=0 " in result and "PASS D3D11 clear and readback" in result, result
        print(result)
        released()
    # Keep a completed compiler receipt. The same read-only disk contains
    # bash, so the fixture does not require a second image with a toolchain.
    previous = job("run", blk="vol0:/cranos/desktop.img", inputs="", cmd="echo previous-job")
    assert "exit_status=0" in previous and "previous-job" in previous, previous
    build = int(re.search(r"build_id=(\d+)", previous)[1])
    assert job("status", build_id=build) == previous
    released()
    desktop.post("/desktop", dict(action="workspace", id=2))
    first = start(0)
    if web:
        # A DNS response or a browser error page cannot satisfy this check.
        def chromium(bmp):
            header = region(bmp, 268, 232, 400, 60)
            return header.count(bytes.fromhex("cc6600")) > 1200 and header.count(bytes.fromhex("f7f7f7")) > 12000

        wait_for("chromium", chromium)

        # The heading stays in view on this short page. Track the leading
        # edge of the scrollbar thumb below the up arrow.
        def thumb(bmp):
            line = region(bmp, 1374, 248, 1, 300)
            return next((i for i in range(300) if max(line[3*i:3*i+3]) < 170), None)

        top = thumb(wait_for("scrollbar", lambda b: thumb(b) is not None))
        wheel(-5)
        wait_for("wheel-down", lambda b: thumb(b) is not None and thumb(b) >= top + 3)
        time.sleep(.4)
        wheel(6)
        wait_for("wheel-up", lambda b: thumb(b) == top and chromium(b))
        print("PASS mouse wheel moved the scrollbar and restored its position")
        print("Last wheel input to presentation (us)", state()["input_to_present_us"])
        traffic = state()["web"]
        assert traffic["sent"] > 5 and traffic["received"] > 5, traffic
        print("PASS public Chromium page", traffic)
        # Ctrl+L and the colon exercise both a shortcut and shifted text.
        # Save the real status page for review. A live GPU process alone
        # does not show that Chrome accelerated any drawing.
        desktop.post("/input", dict(type="key", code="l", ctrl=True))
        # Let the browser focus the address field before sending text.
        time.sleep(.8)
        desktop.post("/input", dict(type="text", text="chrome://gpu"))
        time.sleep(.4)
        desktop.post("/input", dict(type="key", code="Enter"))
        # Wait for the bold Graphics Feature Status heading.
        def ready(bmp):
            heading = region(bmp, 280, 298, 230, 22)
            # The skeleton displays the same heading before filling in the
            # feature list. Require the left column of bullet markers too.
            rows = [region(bmp, 303, 326 + i*19, 9, 7) for i in range(12)]
            return heading.count(bytes(3)) > 600 and all(row.count(bytes(3)) >= 6 for row in rows)

        wait_for("chrome-gpu", ready)
        close(first)
        second = start(1)
        assert first != second and state()["web"] is None
        wait_for("calculator", lambda b: b.count(b"\xff\xff\xff") > 200000)
        close(second)
        print("PASS network lease absent on next application")
        if wine:
            wine_settings()
        return
    assert state()["web"] is None
    # The blue notes and green tip are actual rendered ArchWiki content.
    # Neither an empty browser frame nor a successful guest boot satisfies these checks.
    blue = bytes((255, 240, 223))
    green = bytes((221, 255, 221))
    original = wait_for("article", lambda b: b.count(blue) > 120000)
    assert original.count(green) < 5000
    assert job("status", build_id=build) == previous, "launch displaced the compiler receipt"
    assert job("start", inputs="", cmd="true").startswith("error: Linux guest busy")
    job("cancel", build_id=state()["instance"])
    assert state()["surface_id"] == first and state()["active"]
    wheel(-8)
    settled("wheel-down", lambda b: b.count(blue) < 60000)
    wheel(10)
    settled("wheel-up", lambda b: b.count(blue) > 120000)
    print("PASS mouse wheel scrolled the article and returned to the top")
    if browse_seconds:
        started = time.monotonic()
        i = 0
        while time.monotonic() - started < browse_seconds:
            info = state()
            assert info["active"] and info["surface_id"] == first, info
            if i % 50 == 0:
                print("BROWSE", round(time.monotonic() - started, 2), i, info["input_frames"], flush=True)
            desktop.post("/input", dict(type="key", code="PageDown" if i % 2 == 0 else "Home"))
            i += 1
            time.sleep(.21)
        desktop.post("/input", dict(type="key", code="Home"))
        wait_for("return", lambda b: b.count(blue) > 120000)

    desktop.post("/input", dict(type="key", code="PageDown"))
    settled("scrolled", lambda b: b.count(green) > 50000)
    desktop.post("/input", dict(type="key", code="Home"))
    wait_for("top", lambda b: b.count(blue) > 120000)
    desktop.click((632, 207))
    desktop.post("/input", dict(type="text", text="cranos"))
    # Check both the white edit field and the dark glyphs in its first 54 pixels.
    def typed(bmp):
        field = region(bmp, 432, 195, 54, 24)
        ink = sum(max(field[i:i+3]) < 130 for i in range(0, len(field), 3))
        return field.count(b"\xff\xff\xff") > 900 and ink > 90

    wait_for("typed", typed)
    assert state()["input_frames"] >= 2
    close(first)
    print("PASS Chrome loaded the offline article and responded to navigation")

    second = start(1)
    assert first != second
    code, _ = client.post_json("/desktop", dict(action="close", app="guest", surface_id=first))
    assert code == 409 and state()["surface_id"] == second
    initial = wait_for("calculator", lambda b: b.count(b"\xff\xff\xff") > 200000)
    desktop.click((789, 531))

    def digits(bmp):
        return region(bmp, 1015, 213, 56, 29)

    desktop.post("/input", dict(type="text", text="77"))
    wait_for("digits", lambda b: digits(b) != digits(initial))
    close(second)
    assert job("status", build_id=build) == previous
    if wine:
        wine_settings()
    print("PASS compiler receipt survived both application sessions")
    print("PASS second X11 client, stale close rejection and guest memory release")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("efi", "kernel", "initrd", "bundle", "capture"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--browse-seconds", type=int, default=0, help="alternate Page Down and Home")
    parser.add_argument("--web", action="store_true", help="enable QEMU internet and test the public Chromium site")
    parser.add_argument("--wine", action="store_true", help="exercise Wine after Chrome and XCalc")
    parser.add_argument("--d3d11", type=Path, help="add the compiled Direct3D test to a temporary initramfs")
    parser.add_argument("--expect-render", choices=("cpu", "gpu"),
                        help="check two DRM clears before each of the first two applications")
    parser.add_argument("--expect-import", choices=("gpu", "cpu"),
                        help="require the requested XRGB conversion path for every client")
    args = parser.parse_args()
    if args.d3d11 and not args.wine:
        parser.error("--d3d11 requires --wine")
    if args.web and args.browse_seconds:
        parser.error("--browse-seconds is for the offline test")
    args.capture.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        initrd = args.initrd
        if args.d3d11:
            initrd = tmp / "test.cpo"
            shutil.copyfile(args.initrd, initrd)
            shutil.copyfile(args.d3d11, tmp / "d3dcheck.exe")
            subprocess.run(["cpio", "-o", "-H", "newc", "-A", "-F", initrd],
                           input=b"d3dcheck.exe\n", cwd=tmp, check=True)
        disk = tmp / "data.img"
        boot = tmp / "esp.img"
        build_gpt_ext4_disk(str(args.bundle / "desktop.img"), str(disk), str(tmp / "root"),
                            kernel=str(args.kernel))
        token = secrets.token_hex(32)
        build_image(str(args.efi), str(boot), None, token=token,
                    extra_esp_files=[("CRANOSBL.CPO", str(initrd)),
                                     ("LINUX.CFG", str(args.bundle / "LINUX.CFG"))],
                    net_cfg="ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3")
        probe(tmp, boot, model_disk=disk, allow_web=args.web, console_token=token,
              exercise=lambda port: check(CranosClient("127.0.0.1", port, token=token), args.capture,
                                          args.browse_seconds, args.web, args.wine, bool(args.d3d11),
                                          args.expect_import, args.expect_render))


if __name__ == "__main__":
    main()
