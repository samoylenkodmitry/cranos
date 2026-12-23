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
from linux_guest import live_bytes, start_entry, surfaces, wait_released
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


def picker(desktop, state):
    """Open the start screen over the running guest with the title bar button."""
    desktop.press(tag="guest:apps")
    assert state()["menu"], state()
    return desktop.screen("apps-menu")


def check(client, capture, browse_seconds=0, web=False, wine=False, d3d11=False,
          expect_import=None, expect_render=None, parallel=False, shared=False):
    desktop = Desktop(client, capture)

    def job(action, **args):
        request = dict(name="vm_exec", args=dict(action=action, **args))
        return desktop.post("/tool", request)["result"]

    def state():
        return desktop.get("/vm/window")

    def live():
        return live_bytes(desktop)

    # The places in this test belong to a guest picture of 1120x700 at (264, 145).
    view_x, view_y, view_h = 264, 145, 700

    def locate():
        """Ask the desktop where the front guest picture is now."""
        nonlocal view_x, view_y, view_h
        found = desktop.controls(tag="guest:view")
        assert found, "no guest picture on the desktop"
        view_x, view_y, view_h = (round(found[0][key]) for key in ("x", "y", "h"))

    def place(x, y):
        """Convert a place of this test to a place on the screen."""
        locate()
        return x - 264 + view_x, y - 145 + view_y

    def area(bmp, x, y, w, h):
        return region(bmp, x - 264 + view_x, y - 145 + view_y, w, h)

    def view_row(y):
        # A second session or window adds a tab strip above the guest view.
        # The desktop then scales the 700 guest rows into the remaining height.
        return view_y + round((y - 145) * view_h / 700)

    def view(bmp, x, y, w, h):
        first = view_row(y)
        return region(bmp, x - 264 + view_x, first, w, view_row(y + h) - first)

    def display(bmp, y=216):
        return view(bmp, 1015, y, 56, 22)

    def digits(bmp, y=216):
        # The tab strip changes the height. Use ink columns for the initial
        # input check and compare full display pixels at matching heights.
        pixels = display(bmp, y)
        return tuple(min(pixels[3*x::3*56]) < 128 for x in range(56))

    def released():
        wait_released(desktop)

    def start(index):
        if not surfaces(state()):
            layout = desktop.post("/desktop", dict(action="open", app="guest", surface_id=0,
                                                  x=264, y=72, w=1120, h=735))
            win = next(w for w in layout["windows"] if w["app"] == "guest")
            assert (win["x"], win["w"], win["h"]) == (264, 1120, 735)
        return first_frame(index, start_entry(desktop, index))

    def first_frame(index, surface):
        launched = time.monotonic()
        deadline = launched + 90
        while time.monotonic() < deadline:
            info = state()
            assert info["active"] and info["surface_id"] == surface, info
            if info["presented"]:
                assert (info["width"], info["height"]) == (1120, 700)
                assert live() > 0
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
                return surface
            time.sleep(0.1)
        raise AssertionError("missing first application frame")

    def wait_for(label, predicate, timeout=25):
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            assert state()["active"]
            bmp = desktop.screen(label)
            locate()
            if predicate(bmp):
                return bmp
        raise AssertionError(label)

    def settled(label, predicate):
        # Chrome animates scrolling. Keep the next command out of a pending
        # animation by requiring the same page content on consecutive samples.
        last = None

        def stopped(bmp):
            nonlocal last
            page = area(bmp, 275, 252, 1000, 525)
            matched = predicate(bmp) and page == last
            last = page
            return matched

        return wait_for(label, stopped)

    def wheel(delta):
        x, y = place(845, 593)
        desktop.post("/input", dict(type="mouse", action="wheel", x=x, y=y, delta=delta))

    def close(surface, survivor=None):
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
        if survivor is None:
            released()
            return
        deadline = time.monotonic() + 15
        while True:
            info = state()
            ids = [s["surface_id"] for s in info.get("sessions", [])]
            assert survivor in ids, info
            if ids == [survivor] and info["surface_id"] == survivor and info["focused"]:
                return
            assert time.monotonic() < deadline, info
            time.sleep(.05)

    def resume(expected):
        picker(desktop, state)
        rows = [c for c in desktop.controls(clickable=True) if c["tag"].startswith("guest:resume:")]
        assert len(rows) == 2, rows
        desktop.press(tag=f"guest:resume:{expected}")
        info = state()
        assert info["surface_id"] == expected and info["focused"] and not info["menu"], info

    def together(first):
        # Guests take memory on first use. Idle guests changed by 4 MiB at most.
        slack = 32 << 20
        one = live()
        second = start(1)
        info = state()
        both = live()
        print("Two sessions", info, one, both, flush=True)
        assert first != second and both > one and info["web"] is None
        assert [s["surface_id"] for s in info["sessions"]] == [first, second]
        assert [s["focused"] for s in info["sessions"]] == [False, True]
        assert job("status", build_id=build) == previous
        code, _ = client.post_json("/desktop", dict(action="close", app="guest", surface_id=first))
        assert code == 409 and state()["surface_id"] == second
        for surface in (first, second):
            code, _ = client.post_json("/desktop", dict(action="focus", app="guest", surface_id=surface))
            assert code == 200 and state()["surface_id"] == surface
        code, _ = client.post_json("/desktop", dict(action="focus", app="guest", surface_id=second + 1000))
        assert code == 409 and state()["surface_id"] == second
        initial = wait_for("calculator", lambda b: b.count(b"\xff\xff\xff") > 200000)
        locate()
        desktop.click((789 - 264 + view_x, view_row(531)))
        desktop.post("/input", dict(type="text", text="77"))
        blank = digits(initial)
        filled = wait_for("digits", lambda b: digits(b) != blank)
        entered = digits(filled)
        with_strip = display(filled)
        # The live window still owns this catalog slot. A new program must
        # never inherit its focus or inbox through the old index.
        edit = dict(action="upsert", index=1)
        for change in (dict(program="notes"), dict(web=True), dict(share_group="work")):
            code, body = client.post_json("/config/containers", {**edit, **change})
            assert code == 400 and "Stop the running container" in body, (change, code, body)
        assert desktop.get("/config")["catalog"] == catalog
        renamed = desktop.post("/config/containers", dict(edit, label="Live Calculator"))
        assert renamed["catalog"][1] == dict(catalog[1], label="Live Calculator")
        assert state()["surface_id"] == second
        both = live()
        # This third VM is headless. Cancelling its receipt must leave both
        # interactive guests untouched, even if build and app IDs coincide.
        params = dict(blk="vol0:/cranos/desktop.img", inputs="", mem_mib=384)
        queued = job("start", cmd="while :; do :; done", **params)
        ticket = int(re.search(r"build_id=(\d+)", queued)[1])
        deadline = time.monotonic() + 20
        while live() < both + (64 << 20) and time.monotonic() < deadline:
            time.sleep(.1)
        three = live()
        assert both + (64 << 20) <= three <= both + (384 << 20) + slack, (
            three, both, job("status", build_id=ticket))
        result = job("cancel", build_id=ticket)
        assert "cancelled" in result and abs(live() - both) < slack, (live(), both, result)
        result = job("run", cmd="echo three-live", **params)
        assert "exit_status=0" in result and "three-live" in result, result
        assert abs(live() - both) < slack, (live(), both, result)
        print("Memory with one, two, three and two guests (MiB)",
              [size >> 20 for size in (one, both, three, live())], flush=True)
        print("PASS two interactive guests survived cancellation and reuse of a third guest", flush=True)
        resume(first)
        if web:
            assert state()["web"]["received"] > 5
        resume(second)
        wait_for("resumed", lambda b: digits(b) == entered)
        resume(first)
        desktop.post("/desktop", dict(action="close", app="guest", surface_id=first))
        deadline = time.monotonic() + 15
        while len(state()["sessions"]) > 1 or live() > both - one + slack:
            assert time.monotonic() < deadline, (state(), live(), both, one)
            time.sleep(.05)
        info = state()
        assert info["surface_id"] == second and info["web"] is None, info
        print("Memory after Chrome closed (MiB)", live() >> 20, flush=True)
        survivor = wait_for("survivor", lambda b: digits(b) == entered)
        without_strip = display(survivor)
        if shared:
            # Keep the dedicated XCalc alive while the same program runs in the group.
            shared_desktop((second, with_strip))
            wait_for("dedicated-survivor", lambda b: display(b) == without_strip)
        desktop.post("/input", dict(type="text", text="1"))
        wait_for("survivor-input", lambda b: display(b) != without_strip)
        close(second)
        changed = desktop.post("/config/containers", dict(edit, program="notes"))
        assert changed["catalog"][1]["program"] == "notes"
        print("PASS live rename, rejected changes to a running guest and replacement after close")
        print("PASS independent input, focus, network grants and out-of-order memory release")

    def shared_desktop(dedicated=None):
        session = start(2)
        expected = 1 if dedicated is None else 2
        assert len(state()["sessions"]) == expected

        def web_page(bmp):
            return view(bmp, 270, 241, 270, 55).count(bytes.fromhex("cc6600")) > 800

        def calculator(bmp):
            return view(bmp, 535, 233, 570, 75).count(bytes(3)) > 6500

        def number(bmp):
            # The title bar of the guest window manager moves XCalc down.
            return digits(bmp, 242)

        def switch():
            desktop.post("/input", dict(type="key", code="Tab", alt=True))

        page = wait_for("group-loaded", web_page, 90)
        if not calculator(page):
            switch()
        blank = number(wait_for("group-overlap", lambda b: web_page(b) and calculator(b)))
        desktop.post("/input", dict(type="text", text="44"))
        typed = number(wait_for("group-digits", lambda b: calculator(b) and number(b) != blank))
        switch()
        wait_for("group-chrome", lambda b: web_page(b) and not calculator(b))
        desktop.post("/input", dict(type="key", code="w", ctrl=True))
        wait_for("group-survivor", lambda b: calculator(b) and not web_page(b) and number(b) == typed)
        desktop.post("/input", dict(type="text", text="1"))
        updated = wait_for("group-input", lambda b: calculator(b) and number(b) != typed)
        info = state()
        assert len(info["sessions"]) == expected and info["web"]["received"] > 5, info
        if dedicated is None:
            close(session)
        else:
            other, saved = dedicated
            group_value = display(updated, 242)
            assert session != other and group_value != saved
            resume(other)
            assert state()["web"] is None
            wait_for("dedicated-resumed", lambda b: display(b) == saved)
            resume(session)
            assert state()["web"]["received"] > 5
            wait_for("group-resumed", lambda b: calculator(b) and display(b, 242) == group_value)
            close(session, survivor=other)
            assert state()["web"] is None
            print("PASS dedicated and shared XCalc retained separate values and network grants")
        print("PASS one shared Linux guest with both clients, focus changes and independent client exit")

    def wine_settings():
        third = start(2)
        assert state()["web"] is None
        # Wine 11 opens its Applications tab with a large white list box.
        def pane(bmp):
            return area(bmp, 306, 320, 302, 155)

        # The Graphics tab adds a black font sample where the list was empty.
        def sample(bmp):
            return area(bmp, 305, 414, 280, 26).count(b"\x00\x00\x00")

        wait_for("wine", lambda b: pane(b).count(b"\xff\xff\xff") > 33000 and sample(b) < 50)
        desktop.click(place(480, 207))
        wait_for("graphics", lambda b: sample(b) > 300)
        assert state()["input_frames"] > 0
        close(third)
        print("PASS Wine responded to input and released guest memory")

    catalog = desktop.get("/config")["catalog"]
    programs = [row["key"].partition("+")[0] for row in catalog]
    expected = ["desktop/chrome", "desktop/calc"]
    expected += ["desktop/wine"] * wine + ["desktop/shared"] * shared
    assert programs[:len(expected)] == expected, catalog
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
    if shared and not parallel:
        shared_desktop()
        return
    first = start(0)
    if web:
        # A DNS response or a browser error page cannot satisfy this check.
        def chromium(bmp):
            header = area(bmp, 268, 232, 400, 60)
            return header.count(bytes.fromhex("cc6600")) > 1200 and header.count(bytes.fromhex("f7f7f7")) > 12000

        wait_for("chromium", chromium)

        # The heading stays in view on this short page. Track the leading
        # edge of the scrollbar thumb below the up arrow.
        def thumb(bmp):
            line = area(bmp, 1374, 248, 1, 300)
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
            heading = area(bmp, 280, 298, 230, 22)
            # The skeleton displays the same heading before filling in the
            # feature list. Require the left column of bullet markers too.
            rows = [area(bmp, 303, 326 + i*19, 9, 7) for i in range(12)]
            # The live font can render each bullet as a 2x2 core. Require
            # adjacent text on every row as well as the bullet itself.
            return heading.count(bytes(3)) > 600 and all(
                row.count(bytes(3)) >= 4 and area(bmp, 318, 321 + i*19, 365, 16).count(bytes(3)) >= 16
                for i, row in enumerate(rows))

        wait_for("chrome-gpu", ready)
        if parallel:
            together(first)
            return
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
    if parallel:
        together(first)
        return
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
    desktop.click(place(632, 207))
    desktop.post("/input", dict(type="text", text="cranos"))
    # Check both the white edit field and the dark glyphs in its first 54 pixels.
    def typed(bmp):
        field = area(bmp, 432, 195, 54, 24)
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
    desktop.click(place(789, 531))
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
    parser.add_argument("--shared", action="store_true", help="test a third catalog entry from --share chrome,calc --share-web")
    parser.add_argument("--parallel", action="store_true", help="run Chrome, XCalc and a workspace at once")
    parser.add_argument("--web", action="store_true", help="enable QEMU internet and test the public Chromium site")
    parser.add_argument("--wine", action="store_true", help="exercise Wine after Chrome and XCalc")
    parser.add_argument("--d3d11", type=Path, help="add the compiled Direct3D test to a temporary initramfs")
    parser.add_argument("--expect-render", choices=("cpu", "gpu", "venus"),
                        help="check two DRM clears before each of the first two applications")
    parser.add_argument("--expect-import", choices=("gpu", "cpu"),
                        help="require the requested XRGB conversion path for every client")
    args = parser.parse_args()
    if args.shared and (not args.web or args.wine):
        parser.error("--shared needs the Chrome and XCalc --web fixture without Wine")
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
        probe(tmp, boot, model_disk=disk, memory_mib=8192 if args.parallel or args.shared else 4096, allow_web=args.web, console_token=token,
              exercise=lambda port: check(CranosClient("127.0.0.1", port, token=token), args.capture,
                                          args.browse_seconds, args.web, args.wine, bool(args.d3d11),
                                          args.expect_import, args.expect_render, args.parallel, args.shared))


if __name__ == "__main__":
    main()
