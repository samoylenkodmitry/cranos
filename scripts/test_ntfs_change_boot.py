#!/usr/bin/env python3
"""Change files on Windows disks with NTFS, under nested AMD SVM.

change   Make, rename, move, copy, delete and bring back. Names that Windows cannot use get a text.
full     A copy does not fit on the disk.
power    The power goes in the middle of a copy. All finished changes are there.
crash    The file service ends in the middle of a move.

`test_ntfs_boot.py` covers the disks that stay closed. The tools of ntfsprogs check the volume after each
case. The host needs KVM with nested AMD SVM, e2fsprogs, ntfsprogs and a C compiler with a static libc.
"""
import argparse
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

from fault_disk import FaultDisk
from test_file_ops_boot import MIB, use_file_system, vfs
from test_ntfs_boot import Computer, tool
from test_shell_boot import turns_off

CUT_OFF = "CranOS or Linux stopped while it changed this disk."


def look_for_faults(image):
    """The check of ntfsprogs compares the map of the free space with the files."""
    found = subprocess.run(["ntfsresize", "--info", "--force", "--no-progress-bar", image], capture_output=True, text=True)
    text = found.stdout + found.stderr
    return text if found.returncode or re.search("ERROR|mismatch|corrupt|failed", text, re.I) else ""


def is_marked(image):
    return "DIRTY" in tool("ntfsinfo", "-m", "-f", image).upper()


class Changes(Computer):
    def check(self, index):
        """The volume has no fault, and the writer closed it."""
        image = self.volume(index)
        assert not look_for_faults(image), look_for_faults(image)
        assert not is_marked(image), tool("ntfsinfo", "-m", "-f", image)

    def read(self, index, path):
        done = subprocess.run(["ntfscat", "-f", self.volume(index), path], capture_output=True)
        assert done.returncode == 0, (path, done.stderr)
        return done.stdout

    def names(self, index, path="/"):
        return set(tool("ntfsls", "-f", "-p", path, self.volume(index)).splitlines())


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
    """Finished changes stay. The driver of Linux keeps no journal for NTFS, so a volume with a fault
    must wait for Windows."""
    shutil.copyfile(pc.tmp / "data.img", pc.tmp / "fresh.img")
    for seed in range(4):
        shutil.copyfile(pc.tmp / "fresh.img", pc.tmp / "data.img")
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
        faults, marked = look_for_faults(image), is_marked(image)
        print(f"  round {seed}: marked as unclean: {marked}, faults: {faults.strip().splitlines()[-3:]}", flush=True)
        names = pc.names(0, "/kept")
        assert set(done) | {"big.bin"} <= names, (seed, names)
        for name in done:
            assert pc.read(0, f"/kept/{name}") == b"the report", (seed, name)
        assert pc.read(0, "/kept/big.bin") == pc.big, seed

        def after(w):
            first, second = w.start()
            why = w.access(f"/{first}")
            print(f"  after the power cut: {why}", flush=True)
            # A write to a volume with a wrong map of the free space can hit a file.
            assert (CUT_OFF in why) if why else not faults, (why, faults)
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
        pc.why = w.access(f"/{vol}")
        print(f"  after the end of the service: {pc.why}", flush=True)
        w.eject()

    pc.run(exercise)
    faults = look_for_faults(pc.volume(0))
    print(f"  faults after the end of the service: {faults.strip().splitlines()[-3:]}", flush=True)
    assert pc.why and CUT_OFF in pc.why or not faults, (pc.why, faults)
    assert "kept" in pc.names(0)


CASES = {
    "change": (change, "a person changes files on NTFS"),
    "full": (full, "a full disk gives a text"),
    "power": (power, "a power cut keeps the finished changes"),
    "crash": (crash, "an end of the service loses no file"),
}
FLAGS = {"crash": ('-DSTORAGE_TEST_EXIT_AT="ends.bin"',)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for key in ("efi", "kernel", "capture"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--case", choices=CASES, action="append", help="run only this case")
    args = parser.parse_args()
    for case in args.case or CASES:
        exercise, promise = CASES[case]
        with tempfile.TemporaryDirectory(prefix="cranos-ntfs-") as directory:
            computer = Changes(Path(directory), args, case, FLAGS.get(case, ()))
            # Windows used both volumes and was shut down completely.
            for index in range(2):
                computer.windows_closes(index)
            exercise(computer)
        print(f"PASS {promise}", flush=True)


if __name__ == "__main__":
    main()
