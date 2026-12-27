#!/usr/bin/env python3
"""Start CranOS on a computer that loses a bit in two words of its memory.

QEMU keeps the memory of the computer in a file. A process outside clears the bit again and again, so
CranOS holds no part of the test. The second start must not write into the two pages."""
import argparse
import hashlib
import mmap
from pathlib import Path
import re
import shutil
import struct
import subprocess
import sys
import tempfile
import threading
import time

from cranos_ctl import CranosClient
from make_usb_image import build_image
from test_rust_app import Desktop
from test_settings_boot import wait
from test_task_boot import probe

PAGE = 4096
MEMORY_MIB = 3072
# With 2816 MiB or more, the q35 machine puts 2 GiB below the hole for its devices. The rest starts
# at 4 GiB.
LOW = 2 << 30
BIT = 37
# One word in the memory of the desktop, one in the memory of the guests.
WORDS = [0x5012_3748, 0x1_2453_3E08]

SPOIL = """
import mmap, sys
with open(sys.argv[1], "r+b") as file:
    ram = mmap.mmap(file.fileno(), 0)
places = [int(place) for place in sys.argv[3:]]
mask = 0xff ^ int(sys.argv[2])
while True:
    for place in places:
        ram[place] &= mask
"""


def is_spoiled(wrote, read):
    """The process outside reads a byte, clears the bit and writes the byte. CranOS can write between
    these steps. Then the whole byte is old, and the bit is 0 in any case."""
    byte = 0xff << BIT // 8 * 8
    return wrote != read and (wrote ^ read) & ~byte == 0 and read & 1 << BIT == 0


def place(address):
    return address if address < LOW else address - (4 << 30) + LOW


def address(place):
    return place if place < LOW else place - LOW + (4 << 30)


def qemu_memory(ram):
    return ("-object", f"memory-backend-file,id=ram,size={MEMORY_MIB}M,mem-path={ram},share=on",
            "-machine", "memory-backend=ram")


class Computer(Desktop):
    def check(self):
        return self.get("/health")["memory_check"]

    def checked(self):
        """Wait for the end of the round. The desktop works all the time."""
        wait(lambda: self.check()["checked_mib"] > 0, "the check did not start", 60)
        turn = 0
        while self.check()["state"] == "runs":
            # Each picture takes new memory and gives it back, so it takes blocks from the check.
            self.client.get("/screen.bmp", timeout=45)
            time.sleep(0.5)
            turn += 1
            assert turn < 400, self.check()
        return self.check()


def list_file(modules, pages):
    """The file of the loader. It has at most 64 ranges and 4096 pages."""
    ranges = []
    for page in sorted(set(pages)):
        if ranges and ranges[-1][0] + ranges[-1][1] == page:
            ranges[-1][1] += 1
        else:
            ranges.append([page, 1])
    assert len(ranges) <= 64 and sum(count for _, count in ranges) <= 4096, len(ranges)
    raw = b"CRNMEM01" + modules + struct.pack("<Q", len(ranges))
    raw += b"".join(struct.pack("<QQ", *entry) for entry in ranges)
    return raw + hashlib.sha256(raw).digest()


def change_list(image, old, new):
    """Give the list in an image of CranOS another content. Both fit into one cluster of the disk."""
    assert len(new) <= 4096, len(new)
    with image.open("r+b") as file, mmap.mmap(file.fileno(), 0) as disk:
        entry = disk.find(b"CRANMEM DAT")
        content = disk.find(old)
        assert entry % 32 == 0 and content % 512 == 0, (entry, content)
        places = 0
        size_bytes = struct.pack("<I", len(new))
        while entry >= 0:
            disk[entry + 28:entry + 32] = size_bytes
            entry = disk.find(b"CRANMEM DAT", entry + 32)
        while content >= 0:
            disk[content:content + len(new)] = new
            places += 1
            content = disk.find(old, content + 4096)
        disk.flush()
    print("list changed in", places, "places", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--efi", required=True, type=Path)
    parser.add_argument("--capture", type=Path)
    args = parser.parse_args()
    if args.capture:
        args.capture.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="cranos-bad-memory-") as folder:
        tmp = Path(folder)
        shared = Path("/dev/shm")
        fits = shared.is_dir() and shutil.disk_usage(shared).free > (MEMORY_MIB + 512) << 20
        with tempfile.NamedTemporaryFile(dir=shared if fits else tmp, prefix="cranos-ram-") as ram:
            ram.truncate(MEMORY_MIB << 20)
            run(args, tmp, ram)


def run(args, tmp, ram):
    pages = [word // PAGE * PAGE for word in WORDS]
    names = [f"{page:#x}" for page in pages]
    image = tmp / "esp.img"
    build_image(str(args.efi), str(image), None, self_test=False)
    state = {}

    def log():
        return (tmp / "serial.log").read_text(errors="replace")

    def arena_mib():
        match = re.search(r"Arena: (\d+) MiB", log())
        assert match, "missing guest arena size in the boot log"
        return int(match.group(1))

    def boot(exercise, image=image):
        def body(port):
            exercise(Computer(CranosClient("127.0.0.1", port), args.capture))
        probe(tmp, image, exercise=body, memory_mib=MEMORY_MIB, extra_devices=qemu_memory(ram.name))

    def finds(d):
        noticed = threading.Event()

        def look():
            while not noticed.is_set() and d.check()["state"] == "runs":
                if any("memory of this computer is faulty" in c["label"] for c in d.controls()):
                    d.screen("bad-memory-notice")
                    noticed.set()
                time.sleep(0.5)

        watch = threading.Thread(target=look)
        watch.start()
        result = d.checked()
        watch.join()
        print("first start", result, flush=True)
        assert result["bad"] == names and result["bad_pages"] == 2 and result["in_use"] == 0, result
        assert MEMORY_MIB * 0.8 < result["total_mib"] <= MEMORY_MIB, result
        assert result["checked_mib"] > result["total_mib"] * 0.8, result
        text = log()
        for word in WORDS:
            wrote, read = re.search(rf"wrong word at {word:#x}: wrote (\w+), read (\w+)", text).groups()
            assert is_spoiled(int(wrote, 16), int(read, 16)), (wrote, read)
        found = re.findall(r"page \w+ is bad, .*", text)
        print(found, flush=True)
        assert len(found) == 2, found
        assert noticed.is_set(), "no notice"
        d.post("/desktop", dict(action="open", app="triage"))
        d.press(tag="settings:triage")
        d.control(tag="diagnostics:memory")
        d.screen("bad-memory-page")
        d.press(tag="diagnostics:memory")
        wait(lambda: d.check()["checked_mib"] < result["checked_mib"], "no new round")
        again = d.checked()
        assert again["bad"] == names and again["checked_mib"] > result["total_mib"] * 0.8, again
        state.update(total=result["total_mib"], arena=arena_mib(),
                     file=d.client.get("/esp/read?path=/esp/CRANMEM.DAT")[0])

    spoiler = subprocess.Popen([sys.executable, "-c", SPOIL, ram.name, str(1 << BIT % 8),
                                *(str(place(word) + BIT // 8) for word in WORDS)])
    try:
        boot(finds)
        assert spoiler.poll() is None
    finally:
        spoiler.kill()
        spoiler.wait()
    print("PASS the check finds both words and tells the person", flush=True)

    # The bit works again, so only CranOS can change the two pages now.
    view = mmap.mmap(ram.fileno(), 0)
    mark = bytes(range(256)) * (PAGE // 256)
    for page in pages:
        view[place(page):place(page) + PAGE] = mark

    def avoids(d):
        result = d.checked()
        print("second start", result, flush=True)
        assert "2 bad pages on the list, 2 held by the loader, 0 taken out now" in log(), log()[-3000:]
        assert result["bad"] == names and result["bad_pages"] == 2 and result["in_use"] == 0, result
        # Each boot aligns the end of the guest arena down to 2 MiB. The
        # checked regions can grow slightly even with the same amount of RAM.
        ram = d.get("/health")["ram_mib"]
        assert state["total"] - 8 <= result["total_mib"] <= ram <= MEMORY_MIB, (result, state["total"], ram)
        # A bad page must not split the guest arena into two smaller regions.
        arena = arena_mib()
        assert state["arena"] > 0 and state["arena"] - 8 <= arena <= ram, (state["arena"], arena, ram)
        assert result["checked_mib"] > result["total_mib"] * 0.8, result

    boot(avoids)
    for page in pages:
        assert view[place(page):place(page) + PAGE] == mark, f"something wrote into {page:#x}"
    print("PASS the second start leaves both pages alone", flush=True)

    # A list with pages that the loader and the kernel use. Their texts tell the pages. The memory map
    # of the firmware reserves the page with the entry of the ACPI tables, so the list overlaps the map.
    used, tables = set(), set()
    for text, places in ((b"[cranos-boot] FATAL GOP", 25), (b"[CRANOS_READY]", 25), (b"RSD PTR ", 10)):
        at = view.find(text)
        assert at >= 0, text
        while at >= 0 and places:
            first = address(at) // PAGE
            if text != b"RSD PTR ":
                used.update(range(first, first + 8))
                places -= 1
            elif view[at + 9:at + 15] == b"BOCHS ":
                used.add(first)
                tables.add(first * PAGE)
                places -= 1
            at = view.find(text, at + 1)
    assert tables, "no ACPI tables"
    lists = {
        "used": list_file(state["file"][8:16], used),
        "damaged": state["file"][:-1] + bytes([state["file"][-1] ^ 1]),
        "long": (state["file"] * 60)[:4096],
    }

    def in_use_text(d, in_use):
        d.post("/desktop", dict(action="open", app="triage"))
        d.press(tag="settings:triage")
        still = f"The firmware or CranOS still uses {len(in_use)} of these pages."
        wait(lambda: any(still in c["label"] for c in d.controls()), still)

    def starts(name):
        def body(d):
            wait(lambda: d.check()["checked_mib"] > 0, "the check did not start", 60)
            text = log()
            if name == "used":
                found = re.search(r"(\d+) bad pages on the list, (\d+) held by the loader", text)
                listed, held = map(int, found.groups())
                print("pages in use", found.group(), flush=True)
                assert listed == len(used) and 0 < held < listed, (listed, held)
                in_use = {int(page, 16) for page in re.findall(r"bad page (\w+) from the list is in use", text)}
                firmware = {int(page, 16) for page in re.findall(r"bad page (\w+) from the list belongs to the firmware", text)}
                assert in_use and firmware & tables and not in_use & tables, (in_use, firmware, tables)
                assert d.check()["in_use"] == len(in_use), (d.check(), in_use)
                # CranOS must not say that nobody uses these pages.
                wait(lambda: any("still uses this part" in c["label"] for c in d.controls()), "no notice")
                d.screen("bad-memory-in-use")
                time.sleep(0.6)  # The banner takes no click at once.
                d.press(tag=d.banner("still uses this part")[0])
                still = f"The firmware or CranOS still uses {len(in_use)} of these pages."
                wait(lambda: any(still in c["label"] for c in d.controls()), "the click does not open Diagnostics")
                state["in_use"] = in_use
            else:
                assert "the list of bad pages is damaged or belongs to other modules" in text, text[-3000:]
                assert d.check()["bad_pages"] == 0, d.check()
            if name == "damaged":
                # Without the list the check writes into both pages, so the second start had to know it.
                d.checked()
                for page in pages:
                    assert view[place(page):place(page) + PAGE] != mark, f"nothing wrote into {page:#x}"
        return body

    def says_nothing_new(d):
        wait(lambda: d.check()["in_use"] > 0, "the list is not in use", 60)
        end = time.monotonic() + 8
        while time.monotonic() < end:
            shown = [c["label"] for c in d.controls() if "memory of this computer is faulty" in c["label"]]
            assert not shown, shown
            time.sleep(0.5)
        in_use = {int(page, 16) for page in re.findall(r"bad page (\w+) from the list is in use", log())}
        # The places of the pages can change a little between two starts. The notice is only for a new page.
        assert in_use <= state["in_use"], (in_use, state["in_use"])
        in_use_text(d, in_use)

    for name, content in lists.items():
        other = tmp / f"{name}.img"
        shutil.copyfile(image, other)
        change_list(other, state["file"], content)
        for page in pages:
            view[place(page):place(page) + PAGE] = mark
        boot(starts(name), other)
        print(f"PASS CranOS starts with a list of this kind: {name}", flush=True)
        if name == "used":
            boot(says_nothing_new, other)
            print("PASS the next start says nothing new, and Diagnostics shows the state", flush=True)


if __name__ == "__main__":
    main()
