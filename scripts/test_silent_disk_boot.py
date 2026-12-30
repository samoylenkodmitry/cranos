#!/usr/bin/env python3
"""A second disk gives no answer. The programs and files of the first disk must work, and nobody waits.

known: the disk answers at the power-on and is silent before the storage service starts. The service must
start without it. The disk answers again after ten seconds, then its volume opens under the running programs.
start: the disk is silent from the power-on and answers after ten seconds. A Linux can sleep there, so
CranOS changes nothing and tells why. After the answer it can write without a click, and an open program
goes on.
order: the same with the silent disk in front of the disk with the programs. Volume names stay bound
to disk identity in /EFI/cranos/VOLUMES.MAP, so when the silent disk answers, CranOS opens its volume
and transitions both disks to read-write without restarting, and a second boot keeps the same names.
never: the disk is silent from the power-on and stays so. Default safety keeps all disks read-only;
explicitly allowing writes unlocks healthy disks while keeping the silent disk inaccessible, and eject works.
setup: the controller of the second disk refuses the queues of CranOS, so the disk does not start. A Linux
sleeps there. CranOS cannot see it, so it changes nothing on all disks and names the place of the disk.
sectors: the same with a disk whose sectors are too large for CranOS.

QEMU stands still when CranOS resets the controller of a silent disk. This comes about 30 s after the
first lost command, so each case ends its silence or its checks before. The host needs KVM with nested
AMD SVM.
"""
import argparse
from pathlib import Path
import re
import sys
import tempfile
import threading
import time

from fault_disk import FaultDisk
from linux_guest import start_entry, surfaces
from test_pooled_vfs_boot import wait_present
from test_shared_partition_boot import FOLDER, LABELS, VOLUME, Test, build
from test_sleeping_linux_boot import write_swap
from test_uefi_vm_boot import build_ext4_with_files

SILENCE = 10
# The start of the service with working disks takes about one second. The look at a silent disk takes two.
READY = 8
# The desktop waits for no disk after the power-on. Other work of the emulator needs some of this time.
PAUSE_MS = 500
LAUNCH = "[storage-service] launching"
UNKNOWN = "gave no answer yet, and a Linux can sleep there. CranOS only reads the disks until it answers."
NOT_STARTED = (r"The disk at PCI [0-9a-f]{2}:[0-9a-f]{2}\.\d did not start, and a Linux can sleep there\. "
               r"CranOS only reads the disks\. Restart the computer or remove the disk\.")


class Silent(Test):
    def silence(self, disk):
        self.second, self.since = disk, time.monotonic()
        disk.open.clear()

    def answer(self):
        """The disk works again, ten seconds after its last answer or later."""
        time.sleep(max(0, self.since + SILENCE - time.monotonic()))
        self.second.open.set()
        print(f"  the disk answers after {time.monotonic() - self.since:.1f} s", flush=True)
        return time.monotonic()

    def took(self, what, limit, work):
        began = time.monotonic()
        found = work()
        spent = time.monotonic() - began
        print(f"  {what}: {spent:.1f} s", flush=True)
        self.check(spent < limit, f"{what} took {spent:.1f} s")
        return found

    def state(self):
        return self.d.get("/storage/service")["state"]

    def pause(self, when):
        reply = self.d.get("/desktop/pause")
        print(f"  longest pause {when}: {reply['longest_us'] / 1000:.0f} ms", flush=True)
        self.check(reply["longest_us"] < PAUSE_MS * 1000, f"the desktop stood still {when}: {reply}")

    def second_volume(self, action):
        return self.d.post("/storage/vfs", {"action": action, "path": "/vol1/other/note", "text": "x"})

    def service(self):
        """Start the service and ask for the settings in this time, as a test or a tool does."""
        self.d.get("/desktop/pause")
        self.d.post("/storage/service/start", {})
        time.sleep(1)
        self.took("the settings of a computer with a silent disk", 4, lambda: self.d.get("/config"))
        self.took("the start of the service", READY,
                  lambda: self.wait("service", 60, lambda: self.state() == "ready"))
        self.pause("at the start of the service")


def known(test, disk):
    test.stores = True
    test.boot(volumes=[disk.uri])
    if test.state() != "stopped":
        test.eject()
    starts = test.text().count(LAUNCH)
    test.silence(disk)
    test.service()
    test.check(test.vfs("write", "note").get("ok"), "the first disk is not writable")
    test.check("error" in test.took("a write to the silent disk", 1, lambda: test.second_volume("write")),
               "a write to the silent disk works")
    folder = test.start(FOLDER)
    test.check("gives no answer. Its volumes open as soon as it answers." in test.text(), "no message")
    at = test.answer()
    if test.old_storage:
        time.sleep(5)
        test.check("error" in test.second_volume("write"), "an older service opened the late volume")
        return test.close(folder)
    test.wait("late volume", 20, lambda: "vol1 is open, its disk answers again" in test.text())
    print(f"  its volume opens {time.monotonic() - at:.1f} s later", flush=True)
    for action in ("write", "read"):
        reply = test.second_volume(action)
        test.check(reply.get("ok"), f"{action} on the late volume: {reply}")
    test.pause("in the rest of the silence")
    test.check(test.text().count(LAUNCH) == starts + 1, "the service started again under a program")
    test.close(folder)
    test.use(FOLDER, continues=True)


def from_start(test, disk=None):
    """Without `disk` the silent disk is the one in front of the programs."""
    test.stores = False
    log = test.tmp / "serial.log"
    log.unlink(missing_ok=True)

    def wait_for_loader():
        # The firmware reads each disk before.
        while not log.exists() or "[cranos-boot]" not in log.read_text(errors="replace"):
            time.sleep(0.005)
        test.silence(disk or test.disk)

    threading.Thread(target=wait_for_loader, daemon=True).start()
    test.boot(volumes=[disk.uri if disk else test.tmp / "second.img"])
    print(f"  the network answers {time.monotonic() - test.since:.1f} s after the last answer of the disk", flush=True)
    test.service()
    test.check(UNKNOWN in test.text(), "no message")
    test.check("Linux is asleep" not in test.text(), "CranOS says that a Linux sleeps")
    test.check("error" in test.vfs("write", "note"), "CranOS writes, and a Linux can sleep on the silent disk")
    test.check(test.vfs("stat", "cranos").get("ok"), "the first disk is not readable")


def start(test, disk):
    from_start(test, disk)
    test.start(FOLDER, works=False)
    # A temporary program has no home on the disk, but it reads its image there.
    open_program = start_entry(test.d, LABELS.index(FOLDER))
    wait_present(test.d, open_program, max_rtt_ms=5000)
    at = test.answer()
    test.wait("writable disk", 30, lambda: test.state() == "ready" and test.vfs("write", "note").get("ok"))
    print(f"  CranOS writes {time.monotonic() - at:.1f} s later", flush=True)
    test.wait("late volume", 10, lambda: test.second_volume("write").get("ok"))
    test.check(open_program in surfaces(test.d.get("/vm/window")), "the open program ended")
    wait_present(test.d, open_program, max_rtt_ms=5000)
    for label in (FOLDER, VOLUME):
        test.use(label)
    test.pause("until the end")


def order(test, _):
    from_start(test)
    at = test.answer()
    test.wait(
        "writable disks after late disk 0",
        30,
        lambda: test.state() == "ready"
        and test.d.post("/storage/vfs", {"action": "write", "path": "/vol0/note", "text": "x"}).get("ok")
        and test.d.post("/storage/vfs", {"action": "write", "path": "/vol1/other/note", "text": "y"}).get("ok"),
    )
    print(f"  both disks writable without restart {time.monotonic() - at:.1f} s after disk 0 answered", flush=True)
    test.check("answered too late, so CranOS only reads the disks" not in test.text(),
               "late disk 0 still triggered Closed::Renamed despite disk-identity naming")
    # Verify across a clean second boot (both disks answering immediately) that disk identity
    # preserves exact volume names without shifting vol0/vol1.
    test.check(test.eject().get("ok"), "no eject before reboot")
    test.lose_power()
    test.stores = False
    test.boot(volumes=[test.tmp / "second.img"])
    test.service()
    test.check(test.d.post("/storage/vfs", {"action": "read", "path": "/vol0/note"}).get("text") == "x",
               "vol0 shifted across reboot")
    test.check(test.d.post("/storage/vfs", {"action": "read", "path": "/vol1/other/note"}).get("text") == "y",
               "vol1 shifted across reboot")


def never(test, disk):
    from_start(test, disk)
    svc = test.d.get("/storage/service")
    test.check(svc.get("can_allow_writes") is True, f"expected can_allow_writes=true: {svc}")
    allow = test.d.post("/storage/service/allow-writes", {})
    test.check(allow.get("ok") is True, f"allow-writes failed: {allow}")
    test.wait("healthy disk writable after user confirmation", 30,
              lambda: test.state() == "ready" and test.vfs("write", "note").get("ok"))
    test.check("error" in test.second_volume("write"), "silent disk unexpectedly writable")
    test.check(test.took("the eject", 5, test.eject).get("ok"), "no eject with a silent disk")


def not_started(device):
    def case(test, disk):
        write_swap(test.tmp / "second.img", 0, b"S1SUSPEND")
        test.stores = False
        test.boot(volumes=[disk.uri], volume_device=device)
        test.service()
        test.check(re.search(NOT_STARTED, test.text()), "no message")
        test.check("Linux is asleep" not in test.text(), "CranOS says that a Linux sleeps")
        test.check("error" in test.vfs("write", "note"), "CranOS writes, and a Linux sleeps on the other disk")
        test.check(test.vfs("stat", "cranos").get("ok"), "the first disk is not readable")
        test.start(FOLDER, works=False)
        test.check(re.search(rf"'{FOLDER}' failed: .*did not start", test.text()), "the program names no reason")
    return case


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for option in ("efi", "app-kernel", "storage-kernel"):
        parser.add_argument("--" + option, required=True, type=Path)
    cases = {"known": known, "start": start, "order": order, "never": never,
             "setup": not_started("nvme,mqes=1"), "sectors": not_started("nvme,logical_block_size=8192,physical_block_size=8192")}
    parser.add_argument("--case", choices=cases, help="run only one case")
    parser.add_argument("--old-storage", type=Path, help="an earlier STORAGE.CPO. It opens no volume after its start")
    parser.add_argument("--capture", type=Path)
    parser.add_argument("--work", type=Path, help="folder for the temporary disks")
    args = parser.parse_args()
    args.without_store = False
    faults = []
    for name in [args.case] if args.case else cases:
        print(f"case {name}", flush=True)
        with tempfile.TemporaryDirectory(prefix="cranos-silent-disk-", dir=args.work) as directory:
            tmp = Path(directory)
            build(tmp, args)
            build_ext4_with_files(tmp / "second.img", {"cranos_root/other/file": tmp / "LINUX.CFG"})
            if name == "order":
                (tmp / "data.img").rename(tmp / "programs.img")
                (tmp / "second.img").rename(tmp / "data.img")
                (tmp / "programs.img").rename(tmp / "second.img")
            disk = FaultDisk(tmp / "second.img", tmp / "second")
            test = Silent(tmp, args.capture and args.capture / name, True, False)
            test.old_storage = args.old_storage
            try:
                cases[name](test, disk)
                if name != "never":
                    reply = test.eject()
                    test.check(reply.get("ok"), f"no eject: {reply}")
            except AssertionError as fault:
                test.check(False, f"{fault}"[:1500])
            finally:
                disk.open.set()
                test.disk.open.set()
                if test.qemu.poll() is None:
                    test.lose_power()
                disk.close()
            faults += [f"{name}: {fault}" for fault in test.faults]
    assert not faults, "\n" + "\n".join(faults)
    print("PASS a silent disk stops neither the desktop nor the other disks")


if __name__ == "__main__":
    sys.exit(main())
