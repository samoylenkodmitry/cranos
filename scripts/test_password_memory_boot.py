#!/usr/bin/env python3
"""A password closes the memory of closed programs on the disk (#415 point 110).

Two programs hold a known text in their memory. The test searches the raw disks for the texts. QEMU
presses the keys for the password, because the lock screen takes no key from the network.

1. A computer without a password. The text of the closed safe is on the disk. Without this result the
   other searches would prove nothing. The person sets a password. CranOS also closes the copy of the safe
   from before, without a start of the safe. Then the notes close. No text is on the disk.
2. The computer starts locked. No program can start with its memory. The notes start by themselves after the
   password, and they go on. The safe goes on too. Then the person changes the password.
3. The old password opens nothing. With the new one both programs go on. The person removes the password.
   Both programs go on, and a new copy lies open again.
4. The computer starts without a question, and both programs go on. The person sets a password again. The
   open copies go away without a start of a program.
5. The files with the keys are gone. CranOS asks before it starts a program without its memory. No answer
   changes nothing, also after the next start of the computer. Then the person lets the notes start new, and a
   second question comes before that. Their files are there. The memory of the safe stays on the disk.
6. The files are back. The safe goes on.
7. Somebody removed the password with another system. CranOS asks for the password from before. A wrong one
   changes nothing. With the right one the notes start by themselves, and both programs go on. The person sets
   another password.
8. The same again. The person lets the notes start new. The password from before still opens the safe.
9. The same again, but the person deletes the memory of both programs, and they start new.

The host needs KVM with nested AMD SVM, the libX11 headers and the two guest kernels.
"""
import argparse
import json
from pathlib import Path
import re
import secrets
import shutil
import tempfile
import time

import boot_partition
from cranos_ctl import CranosClient
from linux_guest import start_entry, surfaces
from make_usb_image import build_image
from test_close_copy_boot import build_program_image, same, wait_for
from test_keep_memory_boot import LIMIT, NOTES, PROGRAMS, SAFE, TEXTS, Session as KeepSession, count_text
from test_lock_boot import PASSWORD, Person, change_password, set_password
from test_pooled_vfs_boot import NET_CFG, build_data_disk, build_initrd, build_storage_initrd
from test_task_boot import probe
from test_uefi_vm_boot import build_ext4_with_files

NEW_PASSWORD = "tomorrow 2"
KEY_FILES = "STORE.KEY", "STORE.BAK"
CLOSED = "CranOS cannot open the saved memory of "


class Session(KeepSession):
    def __init__(self, person, log, disks):
        self.desktop, self.log, self.disks = person, log, disks

    def service(self):
        self.desktop.post("/storage/service/start", {})
        wait_for("storage service", lambda: self.desktop.get("/storage/service")["state"] == "ready")

    def on_disk(self):
        return {slot["app_key"]: slot for slot in self.programs_on_disk()}

    def unlock(self, password):
        """Type the password. Return the programs that start by themselves."""
        self.longest_ms()
        self.desktop.type(password + "\n")
        self.desktop.opened()
        wait_for("key from the password", lambda: "the password gave a key after" in self.text(), 30)
        print(f"  {re.findall('the password gave a key after [0-9]+ ms', self.text())[-1]}, "
              f"longest pause {self.longest_ms():.1f} ms", flush=True)

    def wait_closed(self):
        """Wait until CranOS closed the copies from before the password and overwrote their places."""
        def copies():
            return {key: slot["generation"] for key, slot in self.on_disk().items()}

        before = copies()
        self.longest_ms()
        began = time.monotonic()
        wait_for("end of the open copies", lambda: self.memory()["store"]["open_copies"] == 0, 120)
        closed = time.monotonic() - began
        self.wait_wiped()
        assert copies() == before, (before, copies())
        print(f"  {len(before)} copies closed after {closed:.1f} s, zeros after {time.monotonic() - began:.1f} s, "
              f"longest pause {self.longest_ms():.1f} ms", flush=True)

    def by_itself(self, program, seconds=30):
        """The program starts by itself after an answer or the password."""
        def first():
            return next(iter(surfaces(self.desktop.get("/vm/window"))), None)

        return self.start(program, begin=lambda: wait_for(f"window of {program}", first, seconds))

    def loads(self):
        return re.findall(r"(?:prefetched|loaded) '[^']+' \(\d+ MiB, [^)]*\) in \d+ ms", self.text())

    def restart(self):
        print(f"  {self.loads()}", flush=True)
        self.ask_restart()
        self.desktop.press(tag="restart:confirm")
        wait_for("restart", lambda: "[reboot] DMA quiesced" in self.text(), 90)


def without_password(session, reports):
    session.service()
    reports[SAFE] = session.use(SAFE)
    session.expect_texts("without a password", safe=True)
    reports[NOTES] = session.use(NOTES)
    session.expect_texts("without a password", notes=True)
    # This text goes away with the switch, so the next search looks only at new memory.
    session.switch(NOTES)
    wait_for("switch", lambda: not session.copies(NOTES), 10)
    session.wait_wiped()
    session.expect_texts("after the switch", safe=True, notes=False)
    session.switch(NOTES)
    wait_for("switch", lambda: session.container(NOTES)["keep_memory"], 10)
    set_password(session.desktop)
    session.wait_closed()
    session.expect_texts("after the first password", safe=False, notes=False)
    print("PASS a password also closes the memory from before", flush=True)
    began = time.monotonic()
    reports[NOTES] = session.use(NOTES)
    print(f"  the notes ran and closed in {time.monotonic() - began:.1f} s", flush=True)
    session.expect_texts("with a password", safe=False, notes=False)
    print("PASS the memory of a program is not readable on the disk with a password", flush=True)
    session.desktop.post("/config", {"boot_app": f"container:programs/{NOTES}", "boot_on_start": True})
    assert session.container(NOTES)["boot_on_start"], session.container(NOTES)
    session.restart()


def starts_locked(session, reports):
    session.service()
    session.desktop.shows_only_the_lock()
    before = session.on_disk()
    assert len(before) == 2, before
    session.desktop.type("guess\n")
    session.desktop.says("lock:message", "Wrong password.")
    time.sleep(5)
    session.desktop.shows_only_the_lock()
    assert not surfaces(session.desktop.get("/vm/window")), "a program started behind the lock"
    assert not session.loads(), session.loads()
    assert session.on_disk() == before
    print("PASS no program starts before the password, and its memory stays on the disk", flush=True)
    session.unlock(PASSWORD)
    surface, again = session.by_itself(NOTES)
    reports[NOTES] = same(again, reports[NOTES])
    print("PASS the program goes on by itself after the password", flush=True)
    session.close(NOTES, surface, LIMIT)
    session.wait_saved(LIMIT)
    session.expect_texts("after the next close", notes=False)
    surface, again = session.start(SAFE)
    reports[SAFE] = same(again, reports[SAFE])
    print("PASS a program goes on with memory from before the password", flush=True)
    session.close(SAFE, surface, LIMIT)
    session.wait_saved(LIMIT)
    change_password(session.desktop, PASSWORD, NEW_PASSWORD)
    session.restart()


def new_password(session, reports):
    session.service()
    session.desktop.type(PASSWORD + "\n")
    session.desktop.says("lock:message", "Wrong password.")
    session.unlock(NEW_PASSWORD)
    surface, again = session.by_itself(NOTES)
    reports[NOTES] = same(again, reports[NOTES])
    session.close(NOTES, surface, LIMIT)
    session.wait_saved(LIMIT)
    print("PASS the memory stays after a change of the password", flush=True)
    session.expect_texts("before the removal", notes=False)
    change_password(session.desktop, NEW_PASSWORD, "")
    surface, again = session.start(NOTES)
    reports[NOTES] = same(again, reports[NOTES])
    session.close(NOTES, surface, LIMIT)
    session.wait_saved(LIMIT)
    session.expect_texts("after the removal", notes=True)
    print("PASS without a password a new copy lies open", flush=True)
    session.restart()


def password_removed(session, reports):
    session.service()
    session.desktop.opened()
    surface, again = session.by_itself(NOTES)
    reports[NOTES] = same(again, reports[NOTES])
    session.close(NOTES, surface, LIMIT)
    session.wait_saved(LIMIT)
    reports[SAFE] = same(session.use(SAFE), reports[SAFE])
    print("PASS both programs go on after the removal of the password", flush=True)
    session.expect_texts("without a password again", safe=True, notes=True)
    set_password(session.desktop)
    session.wait_closed()
    session.expect_texts("after the next password", safe=False, notes=False)
    print("PASS the next password closes the open copies too", flush=True)
    for program in SAFE, NOTES:
        reports[program] = same(session.use(program), reports[program])
    session.restart()


def question(session, *names, second=False):
    """Wait for the question about these programs. Return its text."""
    wait_for("question", lambda: session.desktop.controls(tag="old-memory:title"), 30)
    title = session.desktop.control(tag="old-memory:title")["label"]
    begin = "Delete the saved memory of " if second else CLOSED
    assert title.startswith(begin) and all(name in title for name in names), title
    assert title.count(" and ") == len(names) - 1, title
    # The answers come one second later, so a click for something else gives none.
    time.sleep(1.5)
    return session.desktop.control(tag="old-memory:text")["label"]


def begin_program(session, program):
    """Click on a program that cannot open its memory."""
    def asked():
        wait_for("question", lambda: session.desktop.controls(tag="old-memory:title"), 30)

    start_entry(session.desktop, list(PROGRAMS).index(program), saved=True, wait=asked)


def no_program_runs(session, seconds=5):
    time.sleep(seconds)
    assert not surfaces(session.desktop.get("/vm/window")), "a program started without its memory"


def without_keys(session, reports):
    session.service()
    session.unlock(PASSWORD)
    before = session.on_disk()
    assert "No password opens this memory" in question(session, "Notes", "Safe")
    assert not session.desktop.controls(tag="old-memory:password")
    no_program_runs(session)
    session.desktop.screen("no-key")
    session.desktop.press(tag="old-memory:later")
    no_program_runs(session)
    assert not session.desktop.controls(tag="old-memory:title"), "the question comes again by itself"
    assert session.on_disk() == before
    print("PASS a program without its key waits for the person, and the desktop goes on", flush=True)
    session.restart()


def starts_new(session, reports):
    session.service()
    session.unlock(PASSWORD)
    question(session, "Notes", "Safe")
    session.desktop.press(tag="old-memory:later")
    before = session.on_disk()
    begin_program(session, NOTES)
    question(session, "Notes")
    session.desktop.press(tag="old-memory:delete")
    question(session, "Notes", second=True)
    session.desktop.screen("start-new")
    session.desktop.press(tag="old-memory:later")
    no_program_runs(session)
    assert session.on_disk() == before
    begin_program(session, NOTES)
    question(session, "Notes")
    session.desktop.press(tag="old-memory:delete")
    question(session, "Notes", second=True)
    session.desktop.press(tag="old-memory:sure")
    surface, again = session.by_itself(NOTES)
    assert again["run"] != reports[NOTES]["run"], again
    reports[NOTES] = again
    print("PASS a program starts new only after two answers", flush=True)
    # The files of the program are there: this run found the report of the last one.
    assert session.report(NOTES), "the home is empty"
    session.close(NOTES, surface, LIMIT)
    session.wait_saved(LIMIT)
    found = session.on_disk()
    assert any(SAFE in key for key in found) and any(NOTES in key for key in found), found
    print("PASS the memory of the other program stays on the disk without its key", flush=True)
    session.restart()


def with_keys(session, reports):
    """The notes have a new copy with a new key, and the old file does not have it."""
    session.service()
    session.unlock(PASSWORD)
    question(session, "Notes")
    session.desktop.press(tag="old-memory:delete")
    question(session, "Notes", second=True)
    session.desktop.press(tag="old-memory:sure")
    surface, reports[NOTES] = session.by_itself(NOTES)
    session.close(NOTES, surface, LIMIT)
    session.wait_saved(LIMIT)
    reports[SAFE] = same(session.use(SAFE), reports[SAFE])
    print("PASS the memory goes on when the files with the keys come back", flush=True)
    session.restart()


def password_from_before(session, reports):
    session.service()
    session.desktop.opened()
    assert "It needs the password that this computer had before" in question(session, "Notes", "Safe")
    no_program_runs(session)
    session.desktop.screen("old-password")
    session.desktop.press(tag="old-memory:password")
    session.desktop.says("lock:title", "Enter the password from before")
    session.desktop.shows_only_the_lock()
    before = session.on_disk()
    session.desktop.type("guess\n")
    session.desktop.says("lock:message", "This password opens no saved memory.")
    assert session.on_disk() == before
    session.desktop.type(PASSWORD + "\n")
    session.desktop.opened()
    surface, again = session.by_itself(NOTES)
    reports[NOTES] = same(again, reports[NOTES])
    print("PASS the program goes on by itself after the password from before", flush=True)
    session.close(NOTES, surface, LIMIT)
    session.wait_saved(LIMIT)
    reports[SAFE] = same(session.use(SAFE), reports[SAFE])
    print("PASS the other program goes on too", flush=True)
    set_password(session.desktop)
    session.wait_closed()
    session.expect_texts("after the next password", safe=False, notes=False)
    session.restart()


def one_starts_new(session, reports):
    session.service()
    session.desktop.opened()
    question(session, "Notes", "Safe")
    session.desktop.press(tag="old-memory:later")
    begin_program(session, NOTES)
    question(session, "Notes")
    session.desktop.press(tag="old-memory:delete")
    question(session, "Notes", second=True)
    session.desktop.press(tag="old-memory:sure")
    surface, again = session.by_itself(NOTES)
    assert again["run"] != reports[NOTES]["run"], again
    reports[NOTES] = again
    session.close(NOTES, surface, LIMIT)
    session.wait_saved(LIMIT)
    begin_program(session, SAFE)
    question(session, "Safe")
    session.desktop.press(tag="old-memory:password")
    session.desktop.type(PASSWORD + "\n")
    session.desktop.opened()
    surface, again = session.by_itself(SAFE)
    reports[SAFE] = same(again, reports[SAFE])
    print("PASS one program starts new, and the password from before still opens the other one", flush=True)
    session.close(SAFE, surface, LIMIT)
    session.wait_saved(LIMIT)
    set_password(session.desktop)
    session.wait_closed()
    session.restart()


def deletes_memory(session, reports):
    session.service()
    session.desktop.opened()
    question(session, "Notes", "Safe")
    session.desktop.press(tag="old-memory:delete")
    text = question(session, "Notes", "Safe", second=True)
    assert "Nobody can bring this memory back" in text and "Their files stay" in text, text
    session.desktop.press(tag="old-memory:sure")
    surface, again = session.by_itself(NOTES)
    assert again["run"] != reports[NOTES]["run"], again
    # The files of the program are there: this run found the report of the last one.
    assert session.report(NOTES), "the home is empty"
    session.close(NOTES, surface, LIMIT)
    session.wait_saved(LIMIT)
    assert session.use(SAFE)["run"] != reports[SAFE]["run"]
    assert not session.desktop.controls(tag="old-memory:title")
    print("PASS a deletion takes the memory away, and both programs start new", flush=True)
    session.restart()


def after_the_deletion(session, reports):
    session.service()
    session.desktop.opened()
    session.by_itself(NOTES)
    assert not session.desktop.controls(tag="old-memory:title")
    print("PASS the question does not come again", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for option in ("efi", "app-kernel", "storage-kernel", "capture"):
        parser.add_argument("--" + option, required=True, type=Path)
    parser.add_argument("--work", type=Path, help="folder for the temporary disks")
    parser.add_argument("--memory", type=int, default=64, help="MiB that a program uses")
    args = parser.parse_args()
    args.capture.mkdir(parents=True, exist_ok=True)
    token = secrets.token_hex(16)
    with tempfile.TemporaryDirectory(prefix="cranos-password-", dir=args.work) as directory:
        tmp = Path(directory)
        build_initrd(tmp / "CRANOSBL.CPO")
        build_storage_initrd(tmp / "STORAGE.CPO")
        build_program_image(tmp / "programs.img", args.memory, PROGRAMS, TEXTS)
        with (tmp / "snapshots.img").open("wb") as file:
            for _ in range(2048 + 8 * args.memory):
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
        rows = [f"programs {name}+ram={512 + args.memory}+home=dir:/vol1/{name} {label}\n"
                for name, label in PROGRAMS.items()]
        (tmp / "LINUX.CFG").write_text("".join(rows))
        image = tmp / "esp.img"
        build_image(str(args.efi), str(image), None, net_cfg=NET_CFG, token=token, extra_esp_files=[
            (file, str(tmp / file)) for file in ("LINUX.CFG", "CRANOSBL.CPO", "STORAGE.CPO")])
        reports = {}

        def boot(name, case):
            print(f"--- {name}", flush=True)
            qmp = tmp / f"{secrets.token_hex(4)}.qmp"

            def exercise(port):
                person = Person(CranosClient("127.0.0.1", port, token=token), args.capture, qmp)
                try:
                    case(Session(person, tmp / "serial.log", disks), reports)
                except BaseException:
                    shown = [c["label"] for c in person.controls()]
                    print(json.dumps(shown)[:2000], flush=True)
                    raise

            try:
                probe(tmp, image, model_disk=tmp / "data.img", volumes=[tmp / "homes.img"], memory_mib=8192, cpus=8,
                      keep_variables=True, exercise=exercise,
                      extra_devices=("-qmp", f"unix:{qmp},server=on,wait=off"))
            finally:
                shutil.copyfile(tmp / "serial.log", args.capture / f"{name}.log")

        boot("without-password", without_password)
        keys = boot_partition.files(image, *KEY_FILES)
        assert all(keys) and keys[0] == keys[1], "the two files with the keys are not equal"
        boot("starts-locked", starts_locked)
        boot("new-password", new_password)
        boot("password-removed", password_removed)
        boot_partition.rename(image, {name: "X" + name[1:] for name in KEY_FILES})
        boot("without-keys", without_keys)
        boot("starts-new", starts_new)
        boot_partition.rename(image, {name: "Y" + name[1:] for name in KEY_FILES})
        boot_partition.rename(image, {"X" + name[1:]: name for name in KEY_FILES})
        boot("with-keys", with_keys)
        boot_partition.rename(image, {"LOCK.KEY": "XOCK.KEY"})
        boot("password-from-before", password_from_before)
        boot_partition.rename(image, {"LOCK.KEY": "YOCK.KEY"})
        boot("one-starts-new", one_starts_new)
        boot_partition.rename(image, {"LOCK.KEY": "ZOCK.KEY"})
        boot("deletes-memory", deletes_memory)
        boot("after-the-deletion", after_the_deletion)
    print("PASS PASSWORD MEMORY")


if __name__ == "__main__":
    main()
