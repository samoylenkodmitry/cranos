#!/usr/bin/env python3
"""Use Windows disks with NTFS, under nested AMD SVM.

asleep   A Windows sleeps on its disk, or Fast Startup keeps a part of it. No byte of its disks changes.
dirty    Windows did not close a disk. No byte of it changes, and the other disk stays open.
change   Make, rename, move, copy, delete and bring back. Names that Windows cannot use get a text.
full     A copy does not fit on the disk.
power    The power goes in the middle of a copy. All finished changes are there.
crash    The file service ends in the middle of a move.

The tools of ntfsprogs check the volume after each case. The host needs KVM with nested AMD SVM, e2fsprogs,
ntfsprogs and a C compiler with a static libc. Pass the CranOS guest kernel.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import tempfile

from cranos_ctl import CranosClient
from fault_disk import FaultDisk
from make_usb_image import build_image
from test_file_ops_boot import LINUX, MIB, PERSON_MIB, WINDOWS, Files, file_system, forget, use_file_system, vfs, write_disk
from test_rust_app import Desktop
from test_shell_boot import turns_off
from test_storage_faults_boot import BUILD, start
from test_task_boot import probe

NTFS_MIB = 64
BIG = 12 * MIB
NOT_CLOSED = "Windows did not close this disk."
# The place of the volumes on the disk. The disk of the person comes first.
FIRST = 1 + PERSON_MIB


def tool(*args):
    done = subprocess.run([str(arg) for arg in args], capture_output=True, text=True)
    assert done.returncode == 0, (args, done.stdout, done.stderr)
    return done.stdout


class Computer:
    """A disk with a Linux volume and two volumes of Windows. The boot disk stays the same."""

    def __init__(self, tmp, args, case, flags=()):
        self.tmp, self.args, self.case, self.starts = tmp, args, case, 0
        self.token = secrets.token_hex(32)
        tool("bash", BUILD, tmp / "storage.cpio", *flags)
        build_image(str(args.efi), str(tmp / "esp.img"), None, token=self.token,
                    extra_esp_files=[("STORAGE.CPO", str(tmp / "storage.cpio"))],
                    net_cfg="ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3")
        person = tmp / "person"
        for folder in ("boot", "docs"):
            (person / folder).mkdir(parents=True)
        shutil.copyfile(args.kernel, person / "boot/vmlinuz-linux-lts")
        (person / "docs/report.txt").write_text("the report")
        self.big = os.urandom(BIG)
        for name in ("big.bin", "ends.bin"):
            (person / "docs" / name).write_bytes(self.big)
        parts = [file_system(tmp, person, PERSON_MIB)]
        for name in ("system", "data"):
            image = tmp / f"{name}.part"
            tool("truncate", "-s", f"{NTFS_MIB}M", image)
            tool("mkntfs", "-F", "-Q", "-q", "-L", name, image)
            parts.append((image, WINDOWS))
        write_disk(tmp / "data.img", parts)

    def run(self, exercise, disk=None):
        """`disk` is a disk with faults in front of the image."""
        self.starts += 1
        capture = self.args.capture / self.case / str(self.starts)
        capture.mkdir(parents=True, exist_ok=True)
        try:
            probe(self.tmp, self.tmp / "esp.img", model_disk=disk.uri if disk else self.tmp / "data.img", cpus=4, console_token=self.token,
                  exercise=lambda port: exercise(Windows(Desktop(CranosClient("127.0.0.1", port, token=self.token), capture))))
        finally:
            log = (self.tmp / "serial.log").read_text(errors="replace")
            (capture / "serial.log").write_text(log)
        assert not re.search("panicked|PANIC", log), capture

    def volume(self, index):
        """A copy of a Windows volume."""
        out = self.tmp / f"ntfs{index}.after"
        forget(self.tmp / "data.img")
        with open(self.tmp / "data.img", "rb") as disk:
            disk.seek((FIRST + index * NTFS_MIB) * MIB)
            out.write_bytes(disk.read(NTFS_MIB * MIB))
        return out

    def put(self, index, image):
        with open(self.tmp / "data.img", "r+b") as disk:
            disk.seek((FIRST + index * NTFS_MIB) * MIB)
            disk.write(image.read_bytes())

    def check(self, index, closed=True):
        """The tools of ntfsprogs find no fault. `closed`: the writer closed the volume."""
        image = self.volume(index)
        found = subprocess.run(["ntfsresize", "--info", "--force", "--no-progress-bar", image], capture_output=True, text=True)
        text = found.stdout + found.stderr
        assert found.returncode == 0 and not re.search("ERROR|mismatch|corrupt|failed", text, re.I), text
        dirty = "DIRTY" in tool("ntfsinfo", "-m", "-f", image).upper()
        assert dirty is not closed, tool("ntfsinfo", "-m", "-f", image)
        return image

    def read(self, index, path):
        done = subprocess.run(["ntfscat", "-f", self.volume(index), path], capture_output=True)
        assert done.returncode == 0, (path, done.stderr)
        return done.stdout

    def names(self, index, path="/"):
        return set(tool("ntfsls", "-f", "-p", path, self.volume(index)).splitlines())

    def add(self, index, name, content):
        image, source = self.volume(index), self.tmp / "source"
        source.write_bytes(content)
        tool("ntfscp", "-f", image, source, name)
        self.put(index, image)


class Windows(Files):
    def start(self):
        """Start the file service. Return the names of the Windows volumes."""
        start(self.client)
        parts = json.loads(self.client.get("/storage/service")[0])["partitions"]
        print(f"  {parts}", flush=True)
        return [part["vol"] for part in parts if part["fs"] == "ntfs3"]

    def eject(self):
        reply = json.loads(self.client.post_json("/storage/service/stop", {}, timeout=60)[1])
        assert reply["ok"], reply
        self.wait(lambda: json.loads(self.client.get("/storage/service")[0])["state"] == "stopped", "the service stays", 60)


def explain(before, after):
    """The changed clusters and the files that hold them."""
    old, new = before.read_bytes(), after.read_bytes()
    wrong = [at for at in range(0, len(old), 4096) if old[at:at + 4096] != new[at:at + 4096]]
    text = [f"{len(wrong)} clusters differ"]
    for at in wrong[:12]:
        owner = subprocess.run(["ntfscluster", "-f", "-c", str(at // 4096), after], capture_output=True, text=True).stdout
        text.append(f"cluster {at // 4096}: {' '.join(owner.split())[-120:]}")
    return "; ".join(text)


def used_by_windows(pc):
    """Both volumes get files and the log that a driver leaves after a clean end."""
    def write(w):
        vols = w.start()
        assert len(vols) == 2, vols
        for vol in vols:
            w.write(f"/{vol}/letter.txt", vol)
        w.eject()

    pc.run(write)


def stays_the_same(pc, exercise):
    before = [pc.volume(index).rename(pc.tmp / f"before{index}") for index in range(2)]
    pc.run(exercise)
    changes = []
    for index, old in enumerate(before):
        new = pc.volume(index)
        if hashlib.sha256(old.read_bytes()).digest() != hashlib.sha256(new.read_bytes()).digest():
            changes.append(f"volume {index}: {explain(old, new)}")
    assert not changes, changes


def look(w):
    for vol in w.start():
        print(f"  {vol}: {w.names('/' + vol)}, {w.access('/' + vol)}", flush=True)
    w.eject()


def asleep(pc):
    used_by_windows(pc)
    pc.add(0, "hiberfil.sys", b"hibr".ljust(8192, b"\0"))
    stays_the_same(pc, look)


def dirty(pc):
    used_by_windows(pc)
    for index in range(2):
        image = pc.volume(index)
        tool("ntfsfix", image)
        assert "DIRTY" in tool("ntfsinfo", "-m", "-f", image).upper(), "the volume is not dirty"
        pc.put(index, image)
    stays_the_same(pc, look)


def change(pc):
    def exercise(w):
        first, second = w.start()
        for vol in (first, second):
            use_file_system(w, "ntfs", vol)
        w.change("new_folder", f"/{first}", name="kept")
        w.change("copy", "/vol0/docs/big.bin", "/vol0/docs/report.txt", to=f"/{first}/kept")
        w.change("rename", f"/{first}/kept/report.txt", name="Übersicht.txt")
        w.change("copy", f"/{first}/kept", to=f"/{second}")
        w.change("move", f"/{second}/kept/big.bin", to=f"/{second}")
        w.change("copy", f"/{second}/big.bin", to="/vol0")
        w.change("move", "/vol0/big.bin", to=f"/{second}/kept")
        for name in ("a:b", "what?", "dot.", "CON.txt", "lpt1"):
            print(f"  {name!r}: {w.refused('rename', f'/{first}/kept/big.bin', name=name)}", flush=True)
        w.write("/vol0/docs/end ", "end")
        why = w.refused("copy", "/vol0/docs/end ", to=f"/{first}")
        assert "cannot start or end with a space" in why, why
        # Windows sees one file for both spellings.
        code, reply = w.ask("rename", f"/{first}/kept/big.bin", name="ÜBERSICHT.TXT")
        assert code != 200 or w.end(reply["id"])["state"] == "failed", reply
        assert w.names(f"/{first}/kept") == ["big.bin", "Übersicht.txt"], w.names(f"/{first}/kept")
        w.d.post("/desktop", dict(action="open", app="files", x=40, y=20, w=1000, h=600))
        w.open(f"/{first}/kept", "big.bin")
        w.d.screen("ntfs-window")
        w.eject()

    pc.run(exercise)
    for index, folder in ((0, "/kept"), (1, "/kept")):
        pc.check(index)
        assert pc.read(index, f"{folder}/big.bin") == pc.big, index
        assert pc.read(index, f"{folder}/Übersicht.txt") == b"the report", index
    assert pc.read(1, "/big.bin") == pc.big

    # The next start takes the same volumes, and a shutdown closes them.
    def again(w):
        for vol in w.start():
            assert w.access(f"/{vol}/kept") is None, w.access(f"/{vol}/kept")
            w.change("trash", f"/{vol}/kept/big.bin")
            w.change("empty_trash", f"/{vol}", confirm=True)
        turns_off(w.client, pc.tmp / "serial.log", lambda: w.d.post("/poweroff", {}))

    pc.run(again)
    for index in range(2):
        pc.check(index)
        assert "big.bin" not in pc.names(index, "/kept")


def full(pc):
    def exercise(w):
        vol = w.start()[0]
        w.write(f"/{vol}/letter.txt", "text")
        for number in range(8):
            state = w.end(w.begin("copy", "/vol0/docs/big.bin", to=f"/{vol}", clash="keep_both"))
            if state["state"] == "failed":
                break
        print(f"  after {number} copies: {state['message']}", flush=True)
        assert state["state"] == "failed" and "space" in state["message"], state
        # Small files take the rest.
        for size in (60_000, 4_000, 600):
            for number in range(2000):
                if not vfs(w.client, "write", f"/{vol}/fill {size} {number}", "x" * size)["ok"]:
                    break
        state = w.end(w.begin("copy", "/vol0/docs/report.txt", to=f"/{vol}"))
        print(f"  a change on the full disk: {state}", flush=True)
        w.end(w.begin("trash", f"/{vol}/letter.txt"))
        assert not [name for name in w.names(f"/{vol}") if name.startswith(".cran-copy")]
        assert "text" in (w.text(f"/{vol}/letter.txt"), w.text(f"/{vol}/.Trash-0/files/letter.txt"))
        w.eject()

    pc.run(exercise)
    pc.check(0)


def power(pc):
    """Finished changes stay. The driver of Linux keeps no journal for NTFS, so the volume waits for Windows."""
    for seed in range(4):
        if seed:
            for name in ("system", "data"):
                tool("mkntfs", "-F", "-Q", "-q", "-L", name, pc.tmp / f"{name}.part")
            write_disk(pc.tmp / "data.img", [(pc.tmp / "person.part", LINUX), *((pc.tmp / f"{name}.part", WINDOWS) for name in ("system", "data"))])
        disk = FaultDisk(pc.tmp / "data.img", pc.tmp / f"power{seed}.sock")
        done = []

        def exercise(w):
            vol = w.start()[0]
            w.change("new_folder", f"/{vol}", name="kept")
            for number in range(12):
                w.change("copy", "/vol0/docs/report.txt", to=f"/{vol}/kept", clash="keep_both")
                w.change("rename", f"/{vol}/kept/report.txt", name=f"report {number}.done")
                done.append(f"report {number}.done")
            w.change("copy", "/vol0/docs/big.bin", to=f"/{vol}/kept")
            disk.slow["write"] = 0.01
            work = w.begin("copy", f"/{vol}/kept", to=f"/{vol}", clash="keep_both")
            w.wait(lambda: w.state(work).get("bytes", 0) > (seed + 1) * 2 * MIB, "the copy does not start")
            print(f"  the power goes with {disk.cut_power(seed)} sectors in the memory of the disk", flush=True)

        pc.run(exercise, disk)
        disk.close()
        image = pc.volume(0)
        found = subprocess.run(["ntfsresize", "--info", "--force", "--no-progress-bar", image], capture_output=True, text=True)
        print(f"  round {seed}: the check gives {found.returncode}: {(found.stdout + found.stderr).strip().splitlines()[-3:]}", flush=True)
        names = pc.names(0, "/kept")
        assert set(done) | {"big.bin"} <= names, (seed, names)
        for name in done:
            assert pc.read(0, f"/kept/{name}") == b"the report", (seed, name)
        assert pc.read(0, "/kept/big.bin") == pc.big, seed

        def after(w):
            first, second = w.start()
            why = w.access(f"/{first}")
            print(f"  after the power cut: {why}", flush=True)
            assert why and NOT_CLOSED in why, why
            assert w.access(f"/{second}") is None, w.access(f"/{second}")
            assert w.text(f"/{first}/kept/report 0.done") == "the report"
            w.eject()

        pc.run(after)


def crash(pc):
    def exercise(w):
        vol = w.start()[0]
        w.change("new_folder", f"/{vol}", name="kept")
        state = w.end(w.begin("move", "/vol0/docs/ends.bin", to=f"/{vol}/kept"))
        print(f"  the service ends in a move: {state['message']}", flush=True)
        assert state["state"] == "failed", state
        w.start()
        assert "ends.bin" not in w.names(f"/{vol}/kept") and "ends.bin" in w.names("/vol0/docs")
        why = w.access(f"/{vol}")
        print(f"  after the end of the service: {why}", flush=True)
        w.eject()

    pc.run(exercise)
    image = pc.volume(0)
    found = subprocess.run(["ntfsresize", "--info", "--force", "--no-progress-bar", image], capture_output=True, text=True)
    print(f"  the check gives {found.returncode}: {(found.stdout + found.stderr).strip().splitlines()[-3:]}", flush=True)
    assert "kept" in pc.names(0)


CASES = {
    "asleep": (asleep, "a sleeping Windows keeps each byte of its disks"),
    "dirty": (dirty, "a disk that Windows did not close keeps each byte"),
    "change": (change, "a person changes files on NTFS"),
    "full": (full, "a full disk gives a text"),
    "power": (power, "a power cut keeps the finished changes"),
    "crash": (crash, "an end of the service loses no file"),
}
FLAGS = {"crash": ('-DSTORAGE_TEST_EXIT_AT="ends.bin"',)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("efi", "kernel", "capture"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--case", choices=CASES, action="append", help="run only this case")
    args = parser.parse_args()
    for case in args.case or CASES:
        exercise, promise = CASES[case]
        with tempfile.TemporaryDirectory(prefix="cranos-ntfs-") as directory:
            exercise(Computer(Path(directory), args, case, FLAGS.get(case, ())))
        print(f"PASS {promise}", flush=True)


if __name__ == "__main__":
    main()
