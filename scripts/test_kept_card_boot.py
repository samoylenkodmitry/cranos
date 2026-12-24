#!/usr/bin/env python3
"""Close programs that hold the graphics card and start them again.

The card of a closed program stays in the graphics service with its memory. The program goes on at the next
start. The service of this test draws with the processor (gpu_service/build_software.py), so the test says
nothing about the driver or the speed of a card.

The host needs KVM with nested AMD SVM, the Vulkan headers and the kernel of the guests.
"""
import argparse
from pathlib import Path
import re
import shutil
import tempfile
import time

from cranos_ctl import CranosClient
from linux_guest import start_entry, surfaces
from make_usb_image import build_image
from test_close_copy_boot import wait_for
from test_ext4_boot import build_gpt_ext4_disk
from test_guest_windows_boot import add_files, build_client
from test_rust_app import Desktop
from test_task_boot import probe

HERE = Path(__file__).resolve().parent
# More programs than places on the card.
PROGRAMS = {f"cube{n}": f"Cube {n}" for n in range(1, 10)}
# The program with the window and the other one have a card connection each.
START = """#!/bin/bash
/mnt/card_memory &
exec vkcube --wsi wayland
"""


class Session:
    def __init__(self, port, log, capture):
        self.desktop = Desktop(CranosClient("127.0.0.1", port), capture)
        self.log = log

    def text(self):
        return self.log.read_text(errors="replace")

    def service(self):
        return self.desktop.get("/gpu/service/status")

    def kept(self):
        return [card["program"] for card in self.service().get("kept", [])]

    def check(self):
        """The run and the round of the memory check of the open program."""
        titles = [w["title"] for w in self.desktop.get("/vm/window").get("v2_windows", [])]
        found = re.findall(r"run=(\w+) round=(\d+) bad=(\d+) foreign=(\d+)", " ".join(titles))
        assert all(bad == foreign == "0" for _, _, bad, foreign in found), titles
        return (found[0][0], int(found[0][1])) if found else None

    def start(self, name, seconds=120):
        """Start the program. Return its surface, its run and the time to its first picture."""
        began = time.monotonic()
        surface = start_entry(self.desktop, list(PROGRAMS).index(name))

        def shown():
            state = self.desktop.get("/vm/window")
            assert surface in surfaces(state), f"the program ended: {self.text()[-3000:]}"
            return any(window["title"] == "vkcube" and window["commit_seq"] for window in state["v2_windows"])

        wait_for("first picture", shown, seconds)
        shown_after = time.monotonic() - began
        run, first = wait_for("check of the memory", self.check, 60)
        wait_for("next check of the memory", lambda: self.check()[1] > first + 1, 30)
        print(f"  {name}: a picture after {shown_after:.2f} s, run {run}, round {first}", flush=True)
        return surface, run, shown_after

    def close(self, surface):
        began = time.monotonic()
        self.desktop.post("/desktop", {"action": "close", "app": "guest", "surface_id": surface})
        wait_for("end of the program", lambda: surface not in surfaces(self.desktop.get("/vm/window")), 30)
        print(f"  closed after {time.monotonic() - began:.2f} s, kept: {self.kept()}", flush=True)


def go_on(session):
    surface, run, _ = session.start("cube1")
    time.sleep(3)
    for turn in range(3):
        session.close(surface)
        assert len(session.kept()) == 1, session.service()
        again, same, seconds = session.start("cube1", 20)
        assert same == run, f"a new run {same} after {run}"
        session.desktop.screen(f"again-{turn}")
        surface = again
    session.close(surface)
    print("PASS a program goes on with its card three times", flush=True)
    return run


def run_all(session):
    try:
        go_on(session)
    finally:
        capture = session.desktop.capture
        (capture / "log.txt").write_bytes(session.desktop.client.get("/logs")[0])
        (capture / "windows.json").write_text(str(session.desktop.get("/vm/window")))
        (capture / "service.json").write_text(str(session.service()))
        session.desktop.screen("end")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for option in ("efi", "kernel", "initrd", "image", "service", "capture"):
        parser.add_argument("--" + option, required=True, type=Path)
    parser.add_argument("--work", type=Path, help="folder for the temporary disks")
    args = parser.parse_args()
    args.capture.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="cranos-card-", dir=args.work) as directory:
        tmp = Path(directory)
        checker = build_client(tmp, HERE / "test_card_memory.c", ("-lvulkan",))
        script = tmp / "start.sh"
        script.write_text(START)
        image = tmp / "cards.img"
        shutil.copyfile(args.image, image)
        add_files(image, {"/card_memory": checker, **{f"/apps/{name}.sh": script for name in PROGRAMS}})
        (tmp / "LINUX.CFG").write_text("".join(
            f"cards {name}+render=venus {label}\n" for name, label in PROGRAMS.items()))
        build_image(str(args.efi), str(tmp / "esp.img"), None, extra_esp_files=[
            ("CRANOSBL.CPO", str(args.initrd)), ("LINUX.CFG", str(tmp / "LINUX.CFG"))])
        build_gpt_ext4_disk(str(image), str(tmp / "disk.img"), str(tmp / "root"), kernel=str(args.kernel),
                            others={"cranos/software-gpu-service.img": args.service})
        try:
            probe(tmp, tmp / "esp.img", model_disk=tmp / "disk.img", memory_mib=16384, cpus=8,
                  exercise=lambda port: run_all(Session(port, tmp / "serial.log", args.capture)))
        finally:
            shutil.copyfile(tmp / "serial.log", args.capture / "serial.log")
    print("PASS KEPT CARD")


if __name__ == "__main__":
    main()
