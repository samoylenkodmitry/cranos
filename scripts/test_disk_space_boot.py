#!/usr/bin/env python3
"""Fill a disk from a Linux program and look at the messages of the desktop.

The program saves into a folder home. The disk is small, so it is almost full below 5 % of free space.

1. Between 5 % and 10 % there is no message.
2. Below 5 % there is one message. Its button opens Files at this disk.
3. The space goes above 5 % and below it again. There is no second message.
4. The space goes above 10 % and below 5 %. There is a second message.
5. Two saves of the program do not fit. There is one message with the name of the program.
6. A copy in Files does not fit. Files tells it, and there is no other message.

The test needs KVM with nested AMD SVM, Arch Linux packages for the guest image and guest kernels.
"""
import argparse
from pathlib import Path
import shutil
import tempfile
import time

from linux_guest import start_entry
from test_home_files_boot import build_guest, must, text, wait
from test_pooled_vfs_boot import (
    NET_CFG, CranosClient, Desktop, build_data_disk, build_image, build_initrd, build_storage_initrd,
    start_qemu, vfs, wait_present, wait_storage_ready,
)

HOME = "/vol0/homes/writer"
# The last word shows that the whole request is there. A failed save leaves its disk space free, so the
# program can write its answer.
WRITER = """#!/bin/bash
cd "$HOME"
{ while sleep .2; do
    read -r name size go 2>/tmp/said <ask && [[ $go == go ]] || continue
    rm ask
    dd if=/dev/zero of="$name" bs=1M count="$size" status=none 2>/tmp/said || rm -f "$name"
    { cat /tmp/said; echo end; } >"$name.end"
done; } &
exec /usr/bin/xcalc -geometry 540x580+10+60
"""
LOW, FAILED = "A disk is almost full", "Writer could not save"


class Disk:
    def __init__(self, desktop):
        self.d = desktop
        self.files = 0

    def space(self):
        reply = must(vfs(self.d, "statfs", "/vol0/"))
        return reply["free_mib"], reply["total_mib"]

    def save(self, size):
        """The program saves a file of `size` MiB. Returns its path and the words of dd."""
        self.files += 1
        path = f"{HOME}/file{self.files}"
        must(vfs(self.d, "write", f"{HOME}/ask", f"file{self.files} {size} go\n"))
        said = wait("answer of the program", 60, lambda: (text(self.d, path + ".end") or "").endswith("end\n")
                    and text(self.d, path + ".end"))
        return path, said.removesuffix("end\n")

    def leave(self, part):
        """The program saves until this part of the disk is free. Returns the path."""
        free, total = self.space()
        path, said = self.save(free - int(total * part))
        assert not said, said
        print(f"  {self.space()[0]} of {total} MiB are free", flush=True)
        return path

    def delete(self, path):
        must(vfs(self.d, "unlink", path))

    def messages(self):
        """The titles in the list of the messages."""
        self.d.press(tag="bar:notices")
        time.sleep(0.5)
        titles = [c["label"] for c in self.d.controls(window="__notices") if c["label"] in (LOW, FAILED)]
        self.d.press(tag="bar:notices")
        return sorted(titles)

    def banner(self):
        return [c for c in self.d.controls() if c["window"].startswith("__notice_") and c["label"]]

    def tells(self, name, want):
        """Waits for the messages. No other one may come."""
        wait(f"message: {name}", 20, self.banner)
        self.d.screen(name)
        self.stays(name, want)

    def stays(self, name, want):
        time.sleep(12)
        found = self.messages()
        assert found == sorted(want), (name, found, want)
        print(f"PASS {name}", flush=True)


def exercise(d):
    disk = Disk(d)
    surface = start_entry(d, 0, saved=True)
    wait_present(d, surface, max_rtt_ms=5000)
    free, total = disk.space()
    assert free > total * 0.12, (free, total)

    disk.leave(0.075)
    disk.stays("no message with 7.5 % of free space", [])

    path = disk.leave(0.03)
    disk.tells("one message with 3 %", [LOW])
    # The banner is gone now. The list has the same button.
    d.press(tag="bar:notices")
    [button] = wait("button of the message", 5, lambda: [
        c for c in d.controls(window="__notices", clickable=True) if c["tag"].startswith("notice:files:")])
    d.screen("list")
    d.click(d.center(button))
    wait("folder of the disk in Files", 10, lambda: d.controls(window="Files & Search", tag="files:place:vol0"))
    wait("no list", 5, lambda: not d.controls(window="__notices"))
    d.screen("files")
    assert any("vol0:/" in c["label"] for c in d.controls(window="Files & Search")), d.controls(window="Files & Search")
    print("PASS the button opens Files at the disk", flush=True)

    disk.delete(path)
    path = disk.leave(0.03)
    disk.stays("no second message before 10 % were free", [LOW])

    disk.delete(path)
    disk.delete(f"{HOME}/file1")
    disk.leave(0.15)
    disk.stays("no message with 15 % of free space", [LOW])
    disk.leave(0.03)
    disk.tells("a second message after 15 % were free", [LOW, LOW])

    for _ in range(2):
        _, said = disk.save(disk.space()[0] + 20)
        assert "No space left on device" in said, said
    disk.tells("one message for two saves that did not fit", [LOW, LOW, FAILED])

    big = "/vol0/cranos/guest.img"
    change = d.post("/desktop", {"action": "files_change", "op": "copy", "paths": [big], "to": "/vol0/homes"})
    ask = {"action": "files_change", "op": "status", "id": change["id"]}
    end = wait("end of the copy", 60, lambda: (now := d.post("/desktop", ask))["state"] in ("done", "failed") and now)
    print(f"  Files: {end}", flush=True)
    assert end["state"] == "failed" and ("full" in str(end) or "space" in str(end)), end
    d.screen("copy")
    disk.stays("a copy in Files gives no other message", [LOW, LOW, FAILED])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for option in ("efi", "app-kernel", "storage-kernel", "capture"):
        parser.add_argument("--" + option, required=True, type=Path)
    args = parser.parse_args()
    args.capture.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="cranos-space-boot-") as directory:
        tmp = Path(directory)
        build_initrd(tmp / "CRANOSBL.CPO")
        build_storage_initrd(tmp / "STORAGE.CPO")
        build_guest(tmp / "guest.img", {"writer": WRITER}, ("cat", "dd", "rm", "sleep"))
        (tmp / "LINUX.CFG").write_text(f"guest writer+home=dir:{HOME} Writer\n")
        build_image(str(args.efi), str(tmp / "esp.img"), None, net_cfg=NET_CFG, extra_esp_files=[
            (name, str(tmp / name)) for name in ("LINUX.CFG", "CRANOSBL.CPO", "STORAGE.CPO")])
        build_data_disk(tmp / "guest.img", tmp / "data.img", tmp / "root", args.app_kernel, args.storage_kernel)
        process, port, log = start_qemu(tmp, tmp / "esp.img", tmp / "data.img", cpus=4)
        try:
            desktop = Desktop(CranosClient("127.0.0.1", port), args.capture)
            wait_storage_ready(desktop)
            exercise(desktop)
        except BaseException:
            desktop.screen("failed")
            raise
        finally:
            shutil.copyfile(log, args.capture / "serial.log")
            process.terminate()
            process.wait()
    print("PASS the desktop tells when a disk is full")


if __name__ == "__main__":
    main()
