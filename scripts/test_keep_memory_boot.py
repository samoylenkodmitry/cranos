#!/usr/bin/env python3
"""A program with the switch "Keep programs after a close" off leaves no memory on a disk.

Two programs hold a known text in their memory. The test searches the raw disks for the texts.

1. The switch is on for both programs, because nobody changed it. The disk then has both texts, also
   after the safe took its copy back. Without this result the other searches would prove nothing.
2. The next start keeps both texts. A person switches the memory of the safe off on the page of its
   container. The text goes away. The other program goes on with its memory. The safe runs and closes. A
   copy of the other program follows, because it can get the same RAM.
3. The person switches the memory on and off again. The copy comes and goes. Then the person does it
   while the safe runs. The next close is a Quit, so a program could ask about unsaved work.
4. The computer restarts while the safe runs.
5. The next start finds nothing. The safe starts new, and its switch is still off. The computer has more
   memory in this start. The other program still goes on.

The host needs KVM with nested AMD SVM, the libX11 headers and the two guest kernels.
"""
import argparse
import mmap
from pathlib import Path
import shutil
import tempfile
import time

from linux_guest import surfaces
from make_usb_image import build_image
from test_close_copy_boot import Session as CloseSession, build_program_image, same, wait_for
from test_guest_notices_boot import press_setting
from test_pooled_vfs_boot import NET_CFG, build_data_disk, build_initrd, build_storage_initrd
from test_task_boot import probe
from test_uefi_vm_boot import build_ext4_with_files

SAFE, NOTES = "safe", "notes"
PROGRAMS = {SAFE: "Safe", NOTES: "Notes"}
# CranOS packs the memory with LZ4. No four letters come twice, so the packed form has each text as it is.
TEXTS = {SAFE: "k3vq8wm1xr5tb7hd2nfy6pgs4", NOTES: "u5ejc8ya2qmv7hk4wd1rxp3ln"}
LIMIT = 200
QUIT = '[close] Safe: CranOS keeps no memory, because its switch "Keep programs after a close" is off'


class Session(CloseSession):
    programs = PROGRAMS

    def __init__(self, port, log, capture, disks):
        super().__init__(port, log, capture)
        self.disks = disks

    def expect_texts(self, when, **found):
        """Search the disks for the memory of each program."""
        for program, right in found.items():
            count = sum(count_text(disk, TEXTS[program]) for disk in self.disks)
            print(f"  {when}: the text of {PROGRAMS[program]} is {count} times on the disks", flush=True)
            assert (count > 0) == right, f"{when}: {program} {count}, expected {right}"

    def wait_wiped(self):
        """Wait until the disk has no old memory. A CranOS without the switch never cleans its disk."""
        def is_done():
            store = self.memory()["store"]
            return store["mounted"] and not store.get("wipes")

        wait_for("end of the wipe", is_done, 120)

    def copies(self, program):
        memory = self.memory()
        names = [s["name"] for s in memory["snapshots"]] + [s["app_key"] for s in memory["store"]["slots"]]
        return [name for name in names if program in name] + memory["saving"]

    def container(self, program):
        return next(row for row in self.desktop.get("/config")["catalog"] if row["program"] == program)

    def use(self, program, saved=True):
        """Start the program, check its memory and close it."""
        surface, report = self.start(program)
        self.close(program, surface, LIMIT)
        if saved:
            self.wait_saved(LIMIT)
        return report

    def switch(self, program):
        """Change the switch like a person."""
        d = self.desktop
        d.post("/desktop", {"action": "open", "app": "triage"})
        d.press(tag="settings:storage")
        time.sleep(0.5)
        press_setting(d, f"container:edit:{list(PROGRAMS).index(program)}")
        press_setting(d, "container:keep-memory")
        d.screen(f"switch-{'on' if not self.container(program)['keep_memory'] else 'off'}")
        press_setting(d, "container:save")
        d.post("/desktop", {"action": "close", "app": "triage"})


def count_text(disk, text):
    """Count the text, also across the end of a page."""
    with disk.open("rb") as file, mmap.mmap(file.fileno(), 0, access=mmap.ACCESS_READ) as data:
        count, at = 0, data.find(text.encode())
        while at >= 0 and count < 1000:
            count, at = count + 1, data.find(text.encode(), at + 1)
        return count


def switch_on(session):
    safe = session.use(SAFE)
    notes = session.use(NOTES)
    safe = same(session.use(SAFE), safe)
    session.start(SAFE)
    slots = [slot["app_key"] for slot in session.memory()["store"]["slots"]]
    assert not any(SAFE in slot for slot in slots) and any(NOTES in slot for slot in slots), slots
    session.expect_texts("with the switch on", safe=True, notes=True)
    print("PASS the disk keeps the memory also after the program took it back", flush=True)
    return notes


def switch_off(session, notes):
    session.wait_wiped()
    session.expect_texts("after the next start", safe=True, notes=True)
    assert session.container(SAFE)["keep_memory"] and session.container(NOTES)["keep_memory"]
    print("PASS each program keeps its memory until a person says no", flush=True)
    session.switch(SAFE)
    wait_for("switch", lambda: not session.container(SAFE)["keep_memory"], 10)
    session.longest_ms()
    began = time.monotonic()
    session.wait_wiped()
    print(f"  the wipe ended {time.monotonic() - began:.1f} s after the click, "
          f"longest pause {session.longest_ms():.1f} ms", flush=True)
    session.expect_texts("after the click", safe=False, notes=True)
    assert session.container(NOTES)["keep_memory"]
    print("PASS the click overwrites the old memory of this program", flush=True)
    surface, again = session.start(NOTES)
    notes = same(again, notes)
    print("PASS the other program goes on", flush=True)

    safe = session.use(SAFE, saved=False)
    assert not session.copies(SAFE), session.memory()
    # The copy of the other program can have RAM of the safe.
    session.close(NOTES, surface, LIMIT)
    session.wait_saved(LIMIT)
    session.expect_texts("after a close", safe=False, notes=True)
    print("PASS a close keeps nothing", flush=True)

    session.switch(SAFE)
    wait_for("switch", lambda: session.container(SAFE)["keep_memory"], 10)
    again = session.use(SAFE)
    assert again["run"] != safe["run"], (again, safe)
    session.expect_texts("with the switch on", safe=True)
    session.switch(SAFE)
    wait_for("switch", lambda: not session.container(SAFE)["keep_memory"], 10)
    wait_for("end of the copy", lambda: not session.copies(SAFE), 10)
    session.wait_wiped()
    session.expect_texts("after the switch went off", safe=False, notes=True)
    print("PASS the switch brings the copy and takes it away", flush=True)

    session.switch(SAFE)
    wait_for("switch", lambda: session.container(SAFE)["keep_memory"], 10)
    surface, running = session.start(SAFE)
    session.switch(SAFE)
    wait_for("switch", lambda: not session.container(SAFE)["keep_memory"], 10)
    quits = session.text().count(QUIT)
    session.close(SAFE, surface, LIMIT)
    assert session.text().count(QUIT) == quits + 1, "the close did not follow the switch"
    session.wait_wiped()
    session.expect_texts("after the switch of a running program", safe=False, notes=True)
    print("PASS the switch also counts for a program that runs", flush=True)

    surface, safe = session.start(SAFE)
    assert safe["run"] not in (again["run"], running["run"]), (safe, again, running)
    session.ask_restart()
    session.desktop.press(tag="restart:confirm")
    wait_for("restart", lambda: "[reboot] DMA quiesced" in session.text(), 90)
    return notes, safe


def after_restart(session, notes, safe):
    session.wait_wiped()
    session.expect_texts("after the restart", safe=False, notes=True)
    assert not session.copies(SAFE), session.memory()
    assert not session.container(SAFE)["keep_memory"]
    surface, again = session.start(SAFE)
    assert again["run"] != safe["run"] and surface in surfaces(session.desktop.get("/vm/window")), (again, safe)
    surface, again = session.start(NOTES)
    text = session.text()
    # The programs have a chosen size. A clone of the common Linux has the automatic one.
    assert "ignoring stale 'base:@linux' (mem_mib" in text, "the automatic memory size is the same as before"
    same(again, notes)
    print("PASS a program with a chosen memory size goes on after a change of the automatic size", flush=True)
    assert "started fresh" not in text, "a program without a copy has nothing to tell"
    print("PASS a restart keeps nothing", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for option in ("efi", "app-kernel", "storage-kernel", "capture"):
        parser.add_argument("--" + option, required=True, type=Path)
    parser.add_argument("--work", type=Path, help="folder for the temporary disks")
    args = parser.parse_args()
    args.capture.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="cranos-keep-", dir=args.work) as directory:
        tmp = Path(directory)
        build_initrd(tmp / "CRANOSBL.CPO")
        build_storage_initrd(tmp / "STORAGE.CPO")
        build_program_image(tmp / "programs.img", 64, PROGRAMS, TEXTS)
        with (tmp / "snapshots.img").open("wb") as file:
            for _ in range(2048):
                file.write(b"\1" * (1 << 20))
        build_data_disk(tmp / "programs.img", tmp / "data.img", tmp / "root", args.app_kernel, args.storage_kernel,
                        store=tmp / "snapshots.img")
        shutil.rmtree(tmp / "root")
        (tmp / "snapshots.img").unlink()
        (tmp / "empty").touch()
        build_ext4_with_files(tmp / "homes.img", {"cranos_root/empty": tmp / "empty"})
        disks = [tmp / "data.img", tmp / "homes.img", tmp / "esp.img"]
        for disk in disks[:2]:
            for text in TEXTS.values():
                assert not count_text(disk, text), f"{disk.name} has a text before the test"

        rows = [f"programs {name}+ram=576+home=dir:/vol1/{name} {label}\n" for name, label in PROGRAMS.items()]
        (tmp / "LINUX.CFG").write_text("".join(rows))
        build_image(str(args.efi), str(tmp / "esp.img"), None, net_cfg=NET_CFG, extra_esp_files=[
            (file, str(tmp / file)) for file in ("LINUX.CFG", "CRANOSBL.CPO", "STORAGE.CPO")])

        def boot(name, case, *more, memory_mib=8192):
            print(f"--- {name}", flush=True)
            try:
                return probe(tmp, tmp / "esp.img", model_disk=tmp / "data.img", volumes=[tmp / "homes.img"],
                             memory_mib=memory_mib, cpus=8,
                             exercise=lambda port: case(
                                 Session(port, tmp / "serial.log", args.capture, disks), *more))
            finally:
                shutil.copyfile(tmp / "serial.log", args.capture / f"{name}.log")

        notes = boot("switch-on", switch_on)
        reports = boot("switch-off", switch_off, notes)
        # The computer has more memory now, so the common Linux gets another size.
        boot("after-restart", after_restart, *reports, memory_mib=8448)
    print("PASS KEEP MEMORY")


if __name__ == "__main__":
    main()
