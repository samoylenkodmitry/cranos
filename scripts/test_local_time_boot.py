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

    def question(self):
        """The banner that asks for the city."""
        return self.banner("Choose your city")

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
    assert d.get("/config")["time"] == {"zone": None, "found": None, "clock": "24h", "network": True}
    print("PASS A computer without a Linux system shows UTC and says so", flush=True)

    # A click on the question opens the settings and the regions.
    wait(d.question, "nothing asks for the city")
    d.screen("question")
    time.sleep(0.6)  # The banner takes no click at once.
    d.press(tag=d.question()[0])
    wait(d.choices, "no regions")
    assert any(c["label"] == "Not set, the clock shows UTC" for c in d.choices()), d.choices()
    assert d.controls(tag="settings:general"), "the settings are closed"
    d.screen("regions")
    d.choose("Asia…")
    d.choose("Tokyo")
    d.shows(r"Fri Jul 2   0[678]:\d\d")
    wait(lambda: not d.question(), "the question stays after the answer")
    print("PASS The desktop asks for the city and a click leads to the choice", flush=True)

    # This computer has no installed program. The other message leads to the page that installs one.
    d.press(tag="bar:notices")
    hint = next(c for c in d.controls(window="__notices") if "Choose your first program" in c["label"])
    assert not any("Choose your city" in c["label"] for c in d.controls(window="__notices"))
    d.screen("first-program")
    d.click(d.center(hint))
    wait(lambda: d.controls(tag="installer:search"), "the App Installer is closed")
    d.press(tag="bar:notices")
    d.control(window="__notices", label="No Messages")
    d.press(tag="bar:notices")
    print("PASS A computer without programs names the way to the first one, until the person is there", flush=True)

    # A new look at the disks does not bring the message back.
    d.press(tag="settings:apps")
    d.press(tag="apps:rescan")
    time.sleep(10)
    d.press(tag="bar:notices")
    assert not any("Choose your first program" in c["label"] for c in d.controls(window="__notices"))
    d.press(tag="bar:notices")
    d.press(tag="settings:general")
    print("PASS The message comes once after a start", flush=True)

    # The question comes once at each start.
    d.post("/config", {"time_zone": None})
    d.shows(r"Thu Jul 1   2[123]:\d\d UTC")
    d.to("time:24h")
    value = d.control(tag="time:zone")["label"]
    assert "Not set, the clock shows UTC" in value, value
    time.sleep(3)
    assert not d.question()
    d.screen("not-set")


def ask_again(port, capture):
    d = Clock(CranosClient("127.0.0.1", port), capture)
    wait(d.question, "the second start asks nothing")
    # A person who wants UTC says so.
    d.post("/config", {"time_zone": "UTC"})
    wait(lambda: not d.question(), "the question stays")
    d.shows(r"Thu Jul 1   2[123]:\d\d UTC")
    d.post("/config", {"time_zone": None})
    print("PASS The next start asks again until a city is chosen", flush=True)


def choose_a_city(port, capture):
    d = Clock(CranosClient("127.0.0.1", port), capture)
    # The disk has the old name of the zone, as many installations do.
    d.shows(r"Fri Jul 2   0[345]:\d\d")
    wait(lambda: d.get("/config")["time"] == {"zone": "Asia/Kolkata", "found": "Asia/Kolkata", "clock": "24h", "network": True},
         lambda: d.get("/config")["time"])
    time.sleep(2)
    assert not d.question(), "the desktop asks for a city that it knows"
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
    assert d.get("/config")["time"]["zone"] == "Asia/Kolkata"
    d.press(tag="time:zone")
    d.choose("Asia…")
    d.choose("Tokyo")
    d.shows(r"Fri Jul 2   0[678]:\d\d")
    assert d.get("/config")["time"]["zone"] == "Asia/Tokyo"
    d.press(tag="time:24h")
    d.shows(r"Fri Jul 2   [678]:\d\d AM")
    d.screen("settings")
    print("PASS A city and the 12-hour clock come from the settings", flush=True)

    # A name that no table has leaves the choice alone.
    for bad in ("Mars/Base", "", 7):
        status, text = d.client.post_json("/config", {"time_zone": bad})
        assert status >= 400, (bad, status, text)
    assert d.get("/config")["time"]["zone"] == "Asia/Tokyo"

    name = d.post("/vr/captures/screenshot", {})["name"]
    assert re.search(r"-2027-07-02-0[678]\d{4}-", name), name
    print("PASS A screenshot has the local date in its name", flush=True)


def after_a_restart(port, capture):
    d = Clock(CranosClient("127.0.0.1", port), capture)
    d.shows(r"Fri Jul 2   [678]:\d\d AM")
    time.sleep(2)
    assert not d.question(), "the desktop asks for a city that the person chose"
    d.post("/config", {"time_zone": "America/New_York", "clock": "24h"})
    d.shows(r"Thu Jul 1   1[789]:\d\d")
    d.post("/config", {"time_zone": None})
    d.shows(r"Thu Jul 1   2[123]:\d\d UTC")
    print("PASS The choice stays after a restart without the Linux disk", flush=True)


def two_systems(port, capture):
    d = Clock(CranosClient("127.0.0.1", port), capture)
    d.shows(r"Thu Jul 1   2[123]:\d\d UTC")
    assert d.get("/config")["time"] == {"zone": None, "found": None, "clock": "24h", "network": True}
    wait(d.question, "nothing asks for the city")
    print("PASS Two Linux systems with different zones give none and the desktop asks", flush=True)


def linux_disk(tmp, zone):
    """An ext4 disk of a Linux system."""
    root, disk = tmp / zone.split("/")[1], tmp / f"{zone.split('/')[1]}.img"
    (root / "etc").mkdir(parents=True)
    (root / "etc/localtime").symlink_to(f"../usr/share/zoneinfo/{zone}")
    with disk.open("wb") as file:
        file.truncate(64 << 20)
    subprocess.run(["mkfs.ext4", "-q", "-F", "-d", root, disk], check=True)
    return disk


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--efi", type=Path, required=True)
    parser.add_argument("--capture", type=Path)
    args = parser.parse_args()
    if args.capture:
        args.capture.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        esp = tmp / "esp.img"
        linux, other = linux_disk(tmp, "Asia/Calcutta"), linux_disk(tmp, "Europe/Paris")
        build_image(str(args.efi), str(esp), None, net_cfg="ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3")
        for step, volumes in ((without_a_zone, ()), (ask_again, ()), (two_systems, (linux, other)),
                              (choose_a_city, (linux,)), (after_a_restart, ())):
            probe(tmp, esp, volumes=volumes, extra_devices=RTC, exercise=lambda port: step(port, args.capture))


if __name__ == "__main__":
    main()
