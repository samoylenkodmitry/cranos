#!/usr/bin/env python3
"""Use programs of the X11 display beside a program with windows of its own.

All programs of the X11 display share one window of the desktop. It shows the last used one of them.
Another program does not close this window and does not take its keys. The test looks at the colour of
the X11 program and at the title of the other one. Both change with each key. It needs the same tools
as test_guest_windows_boot.py."""
import time

from linux_guest import start_entry, surfaces, wait_released
from test_dock_boot import Dock, pixel, wait
from test_guest_windows_boot import run, wait_windows, windows
from test_rust_app import Desktop

COMMON = "desktop:guest"
RED, GREEN, BLUE, YELLOW, CYAN = (255, 0, 0), (0, 255, 0), (0, 0, 255), (255, 255, 0), (0, 255, 255)


def exercise(client, _, capture):
    d = Desktop(client, capture)
    dock = Dock(d)

    def key(code="a"):
        d.post("/input", {"type": "key", "code": code})

    def common():
        return next(w for w in d.get("/desktop")["windows"] if w["app"] == "guest")

    def views():
        return d.controls(tag="guest:view", owner=COMMON)

    def colour(label="colour"):
        """The colour in the lower left corner of the X11 display. No other window lies there."""
        [view] = views()
        return pixel(d.screen(label, settle=0), round(view["x"]) + 8, round(view["y"] + view["h"]) - 8)

    def shows(want, label="colour"):
        wait(lambda: views() and colour(label) == want, lambda: (want, views() and colour(), common()), timeout=60)

    def edge(want):
        """The line around the window lies on the picture of the program and not on an older one."""
        [view] = views()
        got = pixel(d.screen("edge", settle=0), round(view["x"]) + 200, round(view["y"] + view["h"]) - 1)
        assert all(part > 200 if full else part < 60 for part, full in zip(got, want)), (want, got)

    def twin(host, keys, focused=True):
        wait_windows(d, f"{keys} keys", lambda ws: ws[host]["title"].startswith(f"Twin keys {keys} ")
                     and ws[host]["focused"] == focused)

    def front(host):
        d.click(d.center(d.control(tag="window:title", window_id=host)))

    def click_paint():
        """Click beside the place of `colour`. The pointer would cover it."""
        [view] = views()
        d.click((round(view["x"]) + 60, round(view["y"] + view["h"]) - 60))

    def drag(control, x, y):
        points = d.center(control), (x, y)
        for action, point in (("down", points[0]), ("move", points[1]), ("up", points[1])):
            d.post("/input", {"type": "mouse", "action": action, "x": point[0], "y": point[1]})
            time.sleep(0.1)

    def start_paint():
        """Start the red program in the upper left part of the desktop."""
        surface = start_entry(d, 0)
        shows(RED)
        win = common()
        d.post("/desktop", dict(action="focus", app="guest", surface_id=surface, x=20, y=20, w=win["w"], h=win["h"]))
        return surface

    # A program of the X11 display. A key goes to it.
    paint = start_paint()
    short = d.get("/vm/window")["fast_blits"]
    key()
    shows(GREEN)
    assert d.get("/vm/window")["fast_blits"] > short, "the new picture did not take the short way"
    edge(GREEN)
    print("PASS a new picture of the short way changed the edge of the window too", flush=True)

    # The program with windows of its own starts above it. The window of the first one stays.
    twins = start_entry(d, 1)
    hosts = sorted(wait_windows(d, "three windows", lambda ws: len(ws) == 3 and ws))
    # The last one lies partly on the X11 program. Its title stays free for a click.
    for host, x, y in zip(hosts, (1500, 1500, 1180), (150, 500, 300)):
        drag(d.control(window_id=host, tag="window:title"), x, y)
    last = hosts[-1]
    front(last)
    shows(GREEN, "side-by-side")
    assert common()["open"], common()
    assert not d.controls(tag=f"guest:session:{paint}"), "one program needs no strip"
    icon = f"dock:guest:{paint}"
    assert icon in [c["tag"] for c in dock.icons()], dock.icons()

    # The keys follow a click in both directions.
    key()
    twin(last, 1)
    assert colour() == GREEN
    click_paint()
    key()
    shows(BLUE)
    twin(last, 1, focused=False)
    front(last)
    key()
    twin(last, 2)
    assert colour() == BLUE
    print("PASS a click gave the keys to a program of the X11 display and back", flush=True)

    # The icon in the dock brings it to the front, puts it away and brings it back.
    d.press(tag=icon)
    key()
    shows(YELLOW)
    d.press(tag=icon)
    wait(lambda: common()["minimized"] and not views(), common)
    front(last)
    key()
    twin(last, 3)
    d.press(tag=f"dock:minimized:guest:{paint}")
    key()
    shows(CYAN)
    twin(last, 3, focused=False)
    print("PASS the dock used the window of an X11 program beside other programs", flush=True)

    # The page with all containers takes the place of the X11 program. The other program goes on.
    d.press(tag="guest:apps", owner=COMMON)
    wait(lambda: not views() and d.controls(tag=f"guest:resume:{paint}"), "no page")
    front(last)
    key()
    twin(last, 4)
    assert d.controls(tag=f"guest:resume:{paint}"), "the page went away"
    d.press(tag=icon)
    shows(CYAN)

    # Two programs of the X11 display share the window with a strip. The end of the front one shows
    # the other one. No key goes to a third program.
    blue = start_entry(d, 2)
    shows(BLUE)
    d.press(tag=f"guest:session:{paint}")
    shows(CYAN)
    d.press(tag=f"guest:session:{blue}")
    key()
    shows(YELLOW, "strip")
    shared = common()
    assert (shared["x"], shared["y"]) == (20, 20), f"the start of a second program moved the window: {shared}"
    dock.menu(f"dock:guest:{blue}")
    dock.choose("item:quit")
    shows(CYAN)
    key()
    shows((255, 0, 255))
    twin(last, 4, focused=False)
    wait(lambda: blue not in surfaces(d.get("/vm/window")), lambda: d.get("/vm/window"), timeout=30)
    print("PASS two programs of the X11 display used one window", flush=True)

    # The end of the program behind a guest window takes no keys and closes the common window.
    front(last)
    dock.menu(icon)
    dock.choose("item:quit")
    wait(lambda: not common()["open"], common)
    twin(last, 4)
    key()
    twin(last, 5)
    wait(lambda: surfaces(d.get("/vm/window")) == {twins}, lambda: d.get("/vm/window"), timeout=30)
    twin(last, 5)
    assert not common()["open"], common()

    # The page with all containers opens while only this program runs. Its icon hides it.
    d.press(tag="dock:launcher")
    d.press(tag="launcher:containers")
    d.control(tag=f"guest:resume:{twins}")
    d.screen("page")
    d.press(tag="dock:guest")
    wait(lambda: common()["minimized"], common)
    front(last)
    d.press(tag="dock:minimized:guest")
    d.press(tag="window:close", owner=COMMON)
    wait(lambda: not common()["open"], common)
    key()
    twin(last, 6)
    print("PASS the page with all containers opened beside a program with own windows", flush=True)

    # The end of the front program leaves the keys to the X11 program.
    paint = start_paint()
    front(last)
    d.post("/desktop", dict(action="close", app="guest", surface_id=twins))
    wait(lambda: surfaces(d.get("/vm/window")) == {paint}, lambda: d.get("/vm/window"), timeout=30)
    assert common()["open"], common()
    key()
    shows(GREEN)
    d.press(tag="window:close", owner=COMMON)
    wait_released(d)
    assert not common()["open"], common()

    # The cost of a moving picture behind another window.
    moving = start_entry(d, 3)
    time.sleep(5)

    def cost(label):
        before = d.get("/gpu/compositor")
        d.get("/desktop/pause")
        time.sleep(5)
        after, pause = d.get("/gpu/compositor"), d.get("/desktop/pause")["longest_us"]
        frames = after["ui_frames"] - before["ui_frames"]
        each = (after["ui_total_us"] - before["ui_total_us"]) / max(frames, 1) / 1000
        print(f"{label}: {frames / 5:.1f} pictures of {each:.1f} ms each second, longest pass {pause / 1000:.1f} ms",
              flush=True)

    cost("moving X11 program in front")
    start_entry(d, 1)
    wait_windows(d, "three windows", lambda ws: len(ws) == 3 and any(w["focused"] for w in ws.values()))
    assert common()["open"], (moving, common())
    cost("moving X11 program behind an own window")
    d.post("/desktop", {"action": "minimize", "app": "guest", "surface_id": moving})
    wait(lambda: common()["minimized"], common)
    cost("moving X11 program in the dock")


def main():
    paint = "guest_windows/paint.c"
    run(__doc__, [("paint", "Paint"), ("twins", "Twins"), ("blue", "Blue"), ("columns", "Columns")], exercise,
        x11_programs={"paint": (paint, "0"), "blue": (paint, "2"), "columns": ("test_x11_window.c",)}, cpus=4, memory_mib=6144)


if __name__ == "__main__":
    main()
