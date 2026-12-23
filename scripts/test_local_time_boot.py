#!/usr/bin/env python3
"""Read the clock of the desktop, choose a city, use the calendar and keep the choice over a restart.

The emulator starts its hardware clock at the evening of July 1, 2027 in UTC. The local date then
differs between the cities.
"""
import argparse
from pathlib import Path
import re
import subprocess
import tempfile
import time

from cranos_ctl import CranosClient
from make_usb_image import build_image
from test_rust_app import Desktop
from test_settings_boot import wait
from test_task_boot import probe

RTC = ("-rtc", "base=2027-07-01T21:30:00")


class Clock(Desktop):
    def state(self):
        return self.get("/desktop")

    def shows(self, pattern):
        """Wait for a text of the clock. The hour changes when a run is slow."""
        wait(lambda: re.fullmatch(pattern, self.state()["clock"]), lambda: (pattern, self.state()["clock"]))

    def choices(self):
        return [c for c in self.controls(clickable=True) if c["tag"].startswith("choice:")]

    def choose(self, label):
        """Click a line of the open menu. A long menu scrolls."""
        for _ in range(60):
            rows = self.choices()
            found = [c for c in rows if c["label"] == label and c["reachable"]]
            if found:
                self.press(tag=found[0]["tag"])
                return
            shown = [c for c in rows if c["reachable"]]
            if shown:
                x, y = self.center(shown[len(shown) // 2])
                self.post("/input", dict(type="mouse", action="wheel", x=x, y=y, delta=-2))
            time.sleep(0.2)
        raise AssertionError((label, [c["label"] for c in self.choices()]))

    def to(self, tag):
        """Scroll the page of the settings down to a control."""
        row = self.control(tag="settings:general")
        at = dict(type="mouse", action="wheel", x=round(row["x"] + row["w"] + 100), y=round(row["y"] + 200))
        for _ in range(30):
            if any(c["reachable"] and c["h"] >= 16 for c in self.controls(tag=tag)):
                return
            self.post("/input", dict(at, delta=-2))
            time.sleep(0.2)
        raise AssertionError((tag, self.controls()))


def without_a_zone(port, capture):
    d = Clock(CranosClient("127.0.0.1", port), capture)
    d.shows(r"Thu Jul 1   2[123]:\d\d UTC")
    assert d.get("/config")["time"] == {"zone": None, "found": None, "clock": "24h"}
    print("PASS A computer without a Linux system shows UTC and says so", flush=True)


def choose_a_city(port, capture):
    d = Clock(CranosClient("127.0.0.1", port), capture)
    # The disk has the old name of the zone, as many installations do.
    d.shows(r"Fri Jul 2   0[012]:\d\d")
    assert d.get("/config")["time"] == {"zone": None, "found": "Europe/Kyiv", "clock": "24h"}
    print("PASS The clock follows the Linux system on the disk", flush=True)

    # The calendar turns its pages. Escape closes it. It opens again at the present month.
    d.press(tag="bar:clock")
    wait(lambda: d.state()["calendar"] == "July 2027", d.state)
    assert [c["label"] for c in d.controls(window="__calendar") if c["label"] == "Friday, July 2"], d.controls()
    d.screen("calendar")
    d.press(tag="calendar:previous")
    wait(lambda: d.state()["calendar"] == "June 2027", d.state)
    assert not d.controls(tag="calendar:today"), "June marks a day"
    d.post("/input", dict(type="key", code="Escape"))
    wait(lambda: d.state()["calendar"] == "", d.state)
    d.press(tag="bar:clock")
    wait(lambda: d.state()["calendar"] == "July 2027", d.state)
    d.press(tag="bar:clock")
    wait(lambda: d.state()["calendar"] == "", d.state)
    print("PASS The calendar opens, turns a page and closes", flush=True)

    # The calendar leads to the settings. Escape in the menu of the cities changes nothing.
    d.press(tag="bar:clock")
    d.press(tag="calendar:settings")
    d.to("time:24h")
    d.press(tag="time:zone")
    wait(d.choices, "no regions")
    d.choose("Asia…")
    wait(lambda: any(c["label"] == "Aden" for c in d.choices()), lambda: d.choices())
    d.screen("cities")
    d.post("/input", dict(type="key", code="Escape"))
    wait(lambda: not d.choices(), "the menu stays open")
    assert d.get("/config")["time"]["zone"] is None
    d.press(tag="time:zone")
    d.choose("Asia…")
    d.choose("Kolkata")
    d.shows(r"Fri Jul 2   0[345]:\d\d")
    assert d.get("/config")["time"]["zone"] == "Asia/Kolkata"
    d.press(tag="time:24h")
    d.shows(r"Fri Jul 2   [345]:\d\d AM")
    d.screen("settings")
    print("PASS A city and the 12-hour clock come from the settings", flush=True)

    # A name that no table has leaves the choice alone.
    for bad in ("Mars/Base", "", 7):
        status, text = d.client.post_json("/config", {"time_zone": bad})
        assert status >= 400, (bad, status, text)
    assert d.get("/config")["time"]["zone"] == "Asia/Kolkata"

    name = d.post("/vr/captures/screenshot", {})["name"]
    assert re.search(r"-2027-07-02-0[345]\d{4}-", name), name
    print("PASS A screenshot has the local date in its name", flush=True)


def after_a_restart(port, capture):
    d = Clock(CranosClient("127.0.0.1", port), capture)
    d.shows(r"Fri Jul 2   [345]:\d\d AM")
    d.post("/config", {"time_zone": "America/New_York", "clock": "24h"})
    d.shows(r"Thu Jul 1   1[789]:\d\d")
    d.post("/config", {"time_zone": None})
    d.shows(r"Thu Jul 1   2[123]:\d\d UTC")
    print("PASS The choice stays after a restart without the Linux disk", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--efi", type=Path, required=True)
    parser.add_argument("--capture", type=Path)
    args = parser.parse_args()
    if args.capture:
        args.capture.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        root, linux, esp = tmp / "root", tmp / "linux.img", tmp / "esp.img"
        (root / "etc").mkdir(parents=True)
        (root / "etc/localtime").symlink_to("../usr/share/zoneinfo/Europe/Kiev")
        with linux.open("wb") as disk:
            disk.truncate(64 << 20)
        subprocess.run(["mkfs.ext4", "-q", "-F", "-d", root, linux], check=True)
        build_image(str(args.efi), str(esp), None, net_cfg="ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3")
        for step, volumes in ((without_a_zone, ()), (choose_a_city, (linux,)), (after_a_restart, ())):
            probe(tmp, esp, volumes=volumes, extra_devices=RTC, exercise=lambda port: step(port, args.capture))


if __name__ == "__main__":
    main()
