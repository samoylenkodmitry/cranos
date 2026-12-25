#!/usr/bin/env python3
"""Use USB sticks in the Files window, under nested AMD SVM.

A first boot fills a FAT32 and an exFAT volume through CranOS. The test makes sticks from them, and it
makes sticks with ext4. No boot of this test may change a byte of a stick.

files   Open sticks in the window, look at a file, copy files to the computer, and eject.
start   The same with sticks that are in the computer before CranOS starts.
pull    Pull a stick during a copy and during the look at a file. Put the sticks back in another order.
many    Four sticks are open. The fifth one gets a text.
crash   The file service of a stick ends by itself. The files of the computer stay open.
slow    A stick answers after 0.4 s. The desktop does not wait for it.
program Two Linux programs run on four processors. One of them has a file of the stick open at the pull.

The host needs KVM with nested AMD SVM, e2fsprogs, dosfstools, the tools for exFAT, Arch Linux packages for the
image of the programs and a C compiler with a static libc. Pass the CranOS guest kernel for storage. The
case program also needs the one for programs. A stick is a file on the host, so the test does not replace
a run on hardware.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import secrets
import shutil
import socket
import subprocess
import tempfile
import time

from cranos_ctl import CranosClient
from fault_disk import FaultDisk
from linux_guest import live_bytes
from make_usb_image import build_image
from test_file_ops_boot import LINUX, MIB, WINDOWS, Files, file_system, forget, write_disk
from test_pooled_vfs_boot import SCRIPTS, build_initrd, linux_build
from test_rust_app import Desktop
from test_shell_boot import turns_off
from test_storage_faults_boot import BUILD, start, vfs
from test_task_boot import probe
from test_usb_stick_boot import Sticks

VOLUME_MIB = 64
PERSON_MIB = 192
BIG = 20 * MIB
TEXT = "Bread, milk and a new lamp for the hall."
GONE = "The USB stick is not there any more."
# The kernel log shows the error output of a program after its end.
READER = r"""#!/bin/bash
f=$CRANOS_OPEN_FILE; exec 3< "$f"; n=0
while dd if="$f" of=/tmp/part bs=64k skip=$n count=1 2>/tmp/e && [[ -s /tmp/part ]]; do n=$((n + 1)); sleep .2; done
cat <&3 >/dev/null 2>/tmp/held; held=$?
echo "REPORT parts=$n held=$held $(tail -n 1 /tmp/held)" >&2; exit 3
"""
WORKER = r"""#!/bin/bash
n=0; while :; do n=$((n + 1)); echo "$n" > /host/work/alive; sleep .5; done
"""
CATALOG = "programs reader Reader\nprograms worker+mount=work=/vol0/photos:rw Worker\n"


class Person(Files):
    """The Files window of a computer with USB ports."""

    def __init__(self, desktop, machine, log):
        super().__init__(desktop)
        self.machine, self.log = machine, log

    def sticks(self):
        return {stick["title"]: stick for stick in self.d.get("/storage/sticks")["sticks"]}

    def appears(self, title, timeout=15):
        """The name of the volume with this title, when its row is in the sidebar."""
        def found():
            stick = self.sticks().get(title)
            return stick and f"files:place:{stick['vol']}" in self.shown() and stick["vol"]
        return self.wait(found, f"no row for {title}: {self.sticks()}", timeout)

    def places(self):
        """The rows of the disks from top to bottom."""
        return [tag for tag in self.shown() if re.fullmatch("files:(place:[a-z0-9]+|trash)", tag)]

    def plug(self, title, image, port, **options):
        self.machine.plug(title, image, port, **options)
        return self.appears(title)

    def look_into(self, vol, row):
        self.d.press(tag=f"files:place:{vol}")
        # The folders of the computer have one of these files.
        here = {"report.txt", "keep.txt"}
        self.wait(lambda: row in self.rows() and not here & set(self.rows()), f"{vol} does not open", 40)

    def serves(self, vol):
        """Opens the stick without the window."""
        code, reply = self.client.post_json("/storage/sticks", {"op": "open", "vol": vol})
        assert code == 200 and json.loads(reply)["ok"], reply
        self.wait(lambda: self.stick(vol)["ready"], f"{vol} does not open: {self.stick(vol)}", 40)

    def stick(self, vol):
        return next((stick for stick in self.sticks().values() if stick["vol"] == vol), {"ready": False, "gone": True})

    def told(self, text, timeout=20):
        self.wait(lambda: text in self.log.read_text(errors="replace"), f"CranOS does not say: {text}", timeout)

    def eject(self, vol, title):
        self.d.press(tag=f"files:place:{vol}:eject")
        self.told(f"You can pull out {title} now.")
        self.wait(lambda: f"files:place:{vol}" not in self.shown(), "the row stays after the eject")

    def answers(self, limit=0.5):
        begin = time.monotonic()
        self.client.get("/health")
        took = time.monotonic() - begin
        assert took < limit, f"the desktop answered after {took:.2f} s"

    def copies(self, source, target):
        """Copies a file of a stick to the computer and compares its text there."""
        self.change("copy", source, to=target)
        assert self.text(f"{target}/{source.rsplit('/', 1)[1]}") == TEXT, source


def digest(path):
    whole = hashlib.sha256()
    with open(path, "rb") as image:
        while piece := image.read(4 * MIB):
            whole.update(piece)
    return whole.hexdigest()


def boot(tmp, args, disk, exercise, *, name, sticks=(), flags=(), files=(), memory_mib=4096):
    """Runs CranOS with one disk inside. `sticks` are images at the ports 1, 2 and so on. `files` go to
    the boot disk."""
    subprocess.run(["bash", BUILD, tmp / "storage.cpio", *flags], check=True, stdout=subprocess.DEVNULL)
    token = secrets.token_hex(32)
    build_image(str(args.efi), str(tmp / "esp.img"), None, token=token,
                extra_esp_files=[("STORAGE.CPO", str(tmp / "storage.cpio")), *files],
                net_cfg="ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3")
    endpoint = tmp / "usb.qmp"
    endpoint.unlink(missing_ok=True)
    capture = args.capture / name
    capture.mkdir(parents=True, exist_ok=True)
    devices = ["-qmp", f"unix:{endpoint},server=on,wait=off", "-device", "qemu-xhci,id=usb,p2=8,p3=8",
               "-device", "qemu-xhci,id=slow,p2=4,p3=0"]
    for port, (title, image) in enumerate(sticks, 1):
        devices += ["-drive", f"id={title}-image,if=none,format=raw,file={image}",
                    "-device", f"usb-storage,id={title},bus=usb.0,port={port},drive={title}-image"]

    def run(port):
        sock = socket.socket(socket.AF_UNIX)
        sock.connect(str(endpoint))
        desktop = Desktop(CranosClient("127.0.0.1", port, token=token), capture)
        exercise(Person(desktop, Sticks(sock, sock.makefile("r")), tmp / "serial.log"))

    try:
        probe(tmp, tmp / "esp.img", model_disk=disk, cpus=4, console_token=token, exercise=run, extra_devices=devices,
              memory_mib=memory_mib)
    finally:
        log = (tmp / "serial.log").read_bytes()
        (args.capture / f"{name}.log").write_bytes(log)
    assert not re.search(rb"panicked|PANIC", log), name


def open_files(p):
    p.d.post("/desktop", dict(action="open", app="files", x=40, y=20, w=1000, h=600))
    p.open("vol0:/docs", "report.txt")


def part_image(tmp, disk, index, name):
    """Copies a partition of `write_disk` into a file."""
    with open(disk, "rb") as source, open(tmp / name, "wb") as out:
        source.seek((1 + index * VOLUME_MIB) * MIB)
        left = VOLUME_MIB * MIB
        while left:
            piece = source.read(min(left, 4 * MIB))
            out.write(piece)
            left -= len(piece)
    return tmp / name


def make_sticks(tmp, args):
    """Makes the images of the sticks. CranOS writes the FAT32 and the exFAT files."""
    source = tmp / "source"
    (source / "pictures").mkdir(parents=True)
    (source / "shopping list.txt").write_text(TEXT)
    (source / "pictures/lamp.bin").write_bytes(os.urandom(BIG))
    ext4, _ = file_system(tmp, source, VOLUME_MIB)
    fat, exfat = tmp / "fat.part", tmp / "exfat.part"
    for image, tool in ((fat, ["mkfs.fat", "-F", "32", "-n", "PHOTOS"]), (exfat, ["mkfs.exfat"])):
        subprocess.run(["truncate", "-s", f"{VOLUME_MIB}M", image], check=True)
        subprocess.run([*tool, image], check=True, stdout=subprocess.DEVNULL)
    subprocess.run(["exfatlabel", exfat, "Camera"], check=True, stdout=subprocess.DEVNULL)
    # The file service of CranOS takes its Linux kernel from the first ext4 volume.
    kernel = tmp / "kernels"
    (kernel / "boot").mkdir(parents=True)
    shutil.copyfile(args.kernel, kernel / "boot/vmlinuz-linux-lts")
    kernels = file_system(tmp, kernel, VOLUME_MIB)
    write_disk(tmp / "fill.img", [(fat, WINDOWS), (exfat, WINDOWS), kernels, (ext4, LINUX)])

    def fill(p):
        start(p.client)
        parts = json.loads(p.client.get("/storage/service")[0])["partitions"]
        vols = {part["part"]: part["vol"] for part in parts if not part["esp"]}
        for target in (1, 2):
            for item in ("shopping list.txt", "pictures"):
                p.change("copy", f"/{vols[4]}/{item}", to=f"/{vols[target]}")
        turns_off(p.client, p.log, lambda: p.d.post("/poweroff", {}))

    boot(tmp, args, tmp / "fill.img", fill, name="fill")
    images = {"PHOTOS": part_image(tmp, tmp / "fill.img", 0, "photos.img"),
              "Camera": part_image(tmp, tmp / "fill.img", 1, "camera.img")}
    subprocess.run(["fsck.fat", "-n", images["PHOTOS"]], check=True, stdout=subprocess.DEVNULL)
    subprocess.run(["fsck.exfat", "-n", images["Camera"]], check=True, stdout=subprocess.DEVNULL)
    # Somebody pulled this stick out of another computer before the end of a write.
    with open(images["PHOTOS"], "r+b") as image:
        image.seek(0x41)
        image.write(b"\x01")
    shutil.copyfile(ext4, tmp / "linux.img")
    subprocess.run(["e2label", tmp / "linux.img", "backup"], check=True)
    subprocess.run(["debugfs", "-w", "-R", "feature +needs_recovery", tmp / "linux.img"], check=True, capture_output=True)
    images["backup"] = tmp / "linux.img"
    # A stick with two volumes and a table.
    two = tmp / "two.fat", tmp / "two.exfat"
    for image, label, copy in ((two[0], ["fatlabel"], images["PHOTOS"]), (two[1], ["exfatlabel"], images["Camera"])):
        shutil.copyfile(copy, image)
        subprocess.run([*label, image, "LEFT" if image == two[0] else "Right"], check=True, stdout=subprocess.DEVNULL)
    write_disk(tmp / "two.img", [(two[0], WINDOWS), (two[1], WINDOWS)])
    images["two"] = tmp / "two.img"
    return images


def person_disk(tmp, files=None, size=PERSON_MIB):
    """The disk in the computer. Each case gets a new one. `files` are more files on it."""
    person = tmp / "person"
    shutil.rmtree(person, ignore_errors=True)
    for folder in ("boot", "docs", "photos"):
        (person / folder).mkdir(parents=True)
    shutil.copyfile(tmp / "kernel", person / "boot/vmlinuz-linux-lts")
    (person / "docs/report.txt").write_text("the report")
    for name, source in (files or {}).items():
        (person / name).parent.mkdir(exist_ok=True)
        shutil.copyfile(source, person / name)
    write_disk(tmp / "data.img", [file_system(tmp, person, size)])
    return tmp / "data.img"


def same_big_file(tmp, *paths):
    """Compares copies on the disk of the person with the source, after the end of the emulator."""
    for path in paths:
        out = tmp / "copy.bin"
        subprocess.run(["debugfs", "-R", f'dump "{path}" {out}', f"{tmp / 'data.img'}?offset={MIB}"],
                       check=True, capture_output=True)
        assert digest(out) == digest(tmp / "source/pictures/lamp.bin"), path


def use_stick(p, vol, target):
    """What a person does with a stick."""
    p.look_into(vol, "shopping list.txt")
    assert set(p.rows()) - {"lost+found"} == {"pictures", "shopping list.txt"}, p.rows()
    p.click("shopping list.txt")
    p.wait(lambda: p.says(TEXT), "the window does not show the text of the file")
    # The clipboard takes a file to another disk.
    p.key("c", ctrl=True)
    p.open(f"vol0:/{target}", "report.txt" if target == "docs" else "keep.txt")
    p.key("v", ctrl=True)
    p.wait(lambda: "shopping list.txt" in p.rows(), "the copy does not arrive")
    assert p.text(f"/vol0/{target}/shopping list.txt") == TEXT
    p.change("copy", f"/{vol}/pictures", to=f"/vol0/{target}")


def files_case(tmp, args, images):
    def exercise(p):
        open_files(p)
        assert not p.sticks(), p.sticks()
        assert p.places()[-1] == "files:trash", p.places()
        vol = p.plug("PHOTOS", images["PHOTOS"], 1)
        stick = p.stick(vol)
        assert stick["fs"] == "vfat" and not stick["open"], stick
        p.d.screen("files-row")
        begin = time.monotonic()
        p.look_into(vol, "pictures")
        print(f"  the stick opened after {time.monotonic() - begin:.1f} s", flush=True)
        p.d.screen("files-stick")
        assert p.places() == ["files:place:vol0", "files:place:esp0", f"files:place:{vol}", "files:place:ram", "files:trash"], p.places()
        use_stick(p, vol, "docs")
        row = f"/{vol}/shopping list.txt"
        for op, path, more in (("trash", row, {}), ("rename", row, {"name": "other.txt"}), ("new_folder", f"/{vol}", {"name": "mine"}),
                               ("copy", "/vol0/docs/report.txt", {"to": f"/{vol}"})):
            why = p.refused(op, path, **more)
            assert why == "CranOS cannot change files on PHOTOS yet. You can copy files from it.", (op, why)
        for folder in (f"/{vol}/pictures", f"{vol}:/pictures"):
            p.open("vol0:/docs", "report.txt")
            assert p.says("Linux Disk/docs"), "the title bar does not name the disk"
            p.open(folder, "lamp.bin")
            assert p.says("PHOTOS/pictures"), f"the title bar does not name the stick of {folder}"
        p.d.screen("files-folder")
        p.eject(vol, "PHOTOS")
        p.wait(lambda: p.rows() and "lamp.bin" not in p.rows(), "the window stays in the stick")
        p.d.screen("files-ejected")
        assert p.text(f"/{vol}/shopping list.txt") is None
        p.machine.pull("PHOTOS")
        print("PASS A person opens a stick, looks at a file, copies files and ejects the stick", flush=True)

        for title, name, bus in (("Camera", "camera", "slow.0"), ("backup", "backup", "usb.0")):
            p.change("new_folder", "/vol0", name=name)
            p.write(f"/vol0/{name}/keep.txt", "keep")
            vol = p.plug(title, images[title], 1, bus=bus)
            use_stick(p, vol, name)
            if title == "Camera":
                # A stick without an eject.
                p.machine.pull(title)
                p.wait(lambda: f"files:place:{vol}" not in p.shown(), "the row stays without its stick")
            else:
                p.eject(vol, title)
                p.machine.pull(title)
            print(f"PASS {title} opens and copies its files", flush=True)

        p.machine.plug("two", images["two"], 3)
        left, right = p.appears("LEFT"), p.appears("Right")
        for vol in (left, right):
            p.look_into(vol, "shopping list.txt")
        # Two volumes of one stick have one file service.
        assert p.stick(left)["ready"] and p.stick(right)["ready"]
        p.eject(right, "LEFT and Right")
        assert f"files:place:{left}" not in p.shown(), "the other volume of the stick stays"
        p.machine.pull("two")
        print("PASS Both volumes of one stick open and leave together", flush=True)
        # The disk has all changes only after a shutdown.
        turns_off(p.client, p.log, lambda: p.d.post("/poweroff", {}))

    boot(tmp, args, person_disk(tmp), exercise, name="files")
    same_big_file(tmp, *(f"/{name}/pictures/lamp.bin" for name in ("docs", "camera", "backup")))


def start_case(tmp, args, images):
    def exercise(p):
        open_files(p)
        for title in ("PHOTOS", "Camera", "backup"):
            vol = p.appears(title)
            use_stick_twice = f"/vol0/{title}"
            p.change("new_folder", "/vol0", name=title)
            p.look_into(vol, "shopping list.txt")
            p.copies(f"/{vol}/shopping list.txt", use_stick_twice)
        text = p.log.read_text(errors="replace")
        assert "has no volume" not in text and "cannot read the USB" not in text, text[-3000:]

    sticks = [(title, images[title]) for title in ("PHOTOS", "Camera", "backup")]
    boot(tmp, args, person_disk(tmp), exercise, name="start", sticks=sticks)


def pull_case(tmp, args, images):
    faulty = FaultDisk(images["PHOTOS"], tmp / "stick.sock")

    def exercise(p):
        open_files(p)
        vol = p.plug("PHOTOS", faulty, 1)
        p.serves(vol)
        faulty.delay = 0.05
        copy = p.begin("copy", f"/{vol}/pictures", to="/vol0/photos")
        p.wait(lambda: p.state(copy).get("bytes", 0) > MIB, "the copy does not start", 60)
        assert p.state(copy)["state"] == "runs", p.state(copy)
        p.machine.call("device_del", id="PHOTOS")
        begin = time.monotonic()
        p.answers()
        state = p.end(copy, 20)
        print(f"  after {time.monotonic() - begin:.1f} s: {state['message']}", flush=True)
        assert state["state"] == "failed" and GONE in state["message"], state
        p.wait(lambda: f"files:place:{vol}" not in p.shown(), "the row stays without its stick")
        left = p.names("/vol0/photos")
        assert not [name for name in left if name.startswith(".")], left
        faulty.delay = 0
        p.d.screen("files-pulled")
        print("PASS A copy fails with a text when the stick is pulled", flush=True)

        camera = p.plug("Camera", images["Camera"], 1)
        p.look_into(camera, "shopping list.txt")
        p.copies(f"/{camera}/shopping list.txt", "/vol0/photos")
        assert p.text(f"/{vol}/shopping list.txt") is None, "the old name reaches the new stick"
        backup = p.plug("backup", images["backup"], 2)
        p.serves(backup)
        for title in ("Camera", "backup"):
            p.machine.pull(title)
        # The sticks change their ports and their order.
        again = p.plug("backup", images["backup"], 1), p.plug("Camera", images["Camera"], 2)
        assert not {camera, backup, vol} & set(again), (camera, backup, again)
        for name in again:
            p.serves(name)
        assert "lost+found" in p.names(f"/{again[0]}") and "lost+found" not in p.names(f"/{again[1]}")
        for old in (camera, backup, vol):
            assert p.text(f"/{old}/shopping list.txt") is None, "an old name reaches another stick"
        print("PASS Each stick keeps its own files after two sticks changed their places", flush=True)

        # The window reads the file when the stick goes away.
        for title in ("Camera", "backup"):
            p.machine.pull(title)
        slow = FaultDisk(images["Camera"], tmp / "second.sock")
        camera = p.plug("Camera", slow, 1)
        p.look_into(camera, "shopping list.txt")
        # QEMU stops the whole computer at a pull until the disk answers its last request.
        slow.hold["read"] = 2
        p.click("shopping list.txt")
        time.sleep(0.5)
        p.answers()
        p.machine.call("device_del", id="Camera")
        p.wait(lambda: f"files:place:{camera}" not in p.shown(), "the row stays without its stick")
        p.wait(lambda: p.rows() and "shopping list.txt" not in p.rows(), "the window stays in the stick")
        p.answers()
        backup = p.plug("backup", images["backup"], 3)
        p.look_into(backup, "shopping list.txt")
        print("PASS The window leaves a stick that is gone, and the next one works", flush=True)

    boot(tmp, args, person_disk(tmp), exercise, name="pull")


def many_case(tmp, args, images):
    copies = [tmp / f"many{number}.img" for number in range(5)]
    for image in copies:
        shutil.copyfile(images["PHOTOS"], image)
    subprocess.run(["fatlabel", "-r", copies[4]], check=True, stdout=subprocess.DEVNULL)

    def exercise(p):
        open_files(p)
        for number, image in enumerate(copies, 1):
            p.machine.plug(f"many{number}", image, number)
        sticks = p.wait(lambda: len(p.sticks()) == 5 and p.sticks(), f"five sticks do not appear: {p.sticks()}")
        vols = sorted(stick["vol"] for stick in sticks.values())
        assert vols == [f"usb{n}" for n in range(1, 6)], sticks
        assert set(sticks) == {"PHOTOS", "PHOTOS (2)", "PHOTOS (3)", "PHOTOS (4)", "USB Stick 67 MB"}, sticks
        p.d.screen("files-many")
        for vol in vols[:4]:
            p.serves(vol)
        p.d.press(tag=f"files:place:{vols[4]}")
        p.wait(lambda: p.says("Four USB sticks are open already."), "the fifth stick gives no text")
        p.d.screen("files-fifth")
        for vol in vols[:4]:
            assert p.text(f"/{vol}/shopping list.txt") == TEXT, vol
        # The service of the disks inside the computer has its place beside four sticks.
        start(p.client)
        reply = vfs(p.client, "read", "/vol0/docs/report.txt")
        assert reply["ok"] and reply["text"] == "the report", reply
        title = next(title for title, stick in sticks.items() if stick["vol"] == vols[1])
        p.eject(vols[1], title)
        p.look_into(vols[4], "shopping list.txt")
        print("PASS Four sticks are open, the fifth gets a text and opens after an eject", flush=True)

    boot(tmp, args, person_disk(tmp), exercise, name="many")


def crash_case(tmp, args, images):
    def exercise(p):
        open_files(p)
        generation = start(p.client)
        vol = p.plug("Camera", images["Camera"], 1)

        def until_end(text):
            p.serves(vol)
            for _ in range(80):
                if not p.stick(vol)["ready"]:
                    break
                vfs(p.client, "readdir", f"/{vol}")
            p.told(text)

        until_end("Open the stick again to try once more.")
        p.d.screen("files-crash")
        until_end("ended two times.")
        assert "ended two times" in p.stick(vol)["why"], p.stick(vol)
        # The service of the disks inside the computer did not end.
        state = json.loads(p.client.get("/storage/service")[0])
        assert state["state"] == "ready" and state["generation"] == generation, state
        assert p.text("/vol0/docs/report.txt") == "the report"
        time.sleep(3)
        assert not p.stick(vol)["open"], "the service starts again by itself"
        p.machine.pull("Camera")
        vol = p.plug("Camera", images["Camera"], 1)
        p.look_into(vol, "shopping list.txt")

    boot(tmp, args, person_disk(tmp), exercise, name="crash", flags=("-DSTORAGE_TEST_EXIT_AFTER=61",))


def slow_case(tmp, args, images):
    faulty = FaultDisk(images["Camera"], tmp / "slow.sock")

    def exercise(p):
        open_files(p)
        p.d.get("/desktop/pause")
        # The emulator itself reads the disk at the plug, and it stops all processors for this time.
        p.machine.plug("Camera", faulty, 1)
        faulty.delay = 0.4
        print(f"  requests of the emulator at the plug: {faulty.count}", flush=True)
        vol = p.appears("Camera", 60)
        p.d.press(tag=f"files:place:{vol}")
        p.wait(lambda: "shopping list.txt" in p.rows(), "the slow stick does not open", 90)
        p.click("shopping list.txt")
        p.wait(lambda: p.says(TEXT), "the window does not show the text of the file", 60)
        pause = p.d.get("/desktop/pause")
        print(f"  {faulty.delayed} slow reads, longest pause of the desktop: {pause['longest_us'] / 1000:.0f} ms", flush=True)
        assert faulty.delayed > 5
        assert pause["longest_us"] < 200_000, pause

    boot(tmp, args, person_disk(tmp), exercise, name="slow")


def build_programs(tmp):
    """An image with two programs that have no window."""
    tree = tmp / "programs"
    image = linux_build.Image(tree)
    image.base(tmp)
    subprocess.run(["cc", "-O2", SCRIPTS / "linux_app/vfs_ro.c", "-o", tmp / "vfs_ro"], check=True)
    image.binary(tmp / "vfs_ro", "vfs_ro")
    for marker in ("cran-vfs-ro-v1", "cran-vfs-daemon-v1"):
        image.write(f"etc/{marker}", "1\n")
    for command in ("dd", "sleep", "tail"):
        image.binary(f"/usr/bin/{command}")
    for name, text in (("reader", READER), ("worker", WORKER)):
        image.write(f"apps/{name}.sh", text)
        (tree / f"apps/{name}.sh").chmod(0o755)
    size = sum(path.stat().st_size for path in tree.rglob("*") if path.is_file() and not path.is_symlink())
    out = tmp / "programs.img"
    with out.open("wb") as file:
        file.truncate((size // MIB + 128) * MIB)
    subprocess.run(["mkfs.ext4", "-q", "-F", "-d", tree, out], check=True)
    return out


def processor_seconds():
    """The time that the emulator used on the processors of this computer."""
    pid = subprocess.check_output(["pgrep", "-P", str(os.getpid()), "qemu"], text=True).split()[0]
    fields = Path(f"/proc/{pid}/stat").read_text().rpartition(")")[2].split()
    return (int(fields[11]) + int(fields[12])) / os.sysconf("SC_CLK_TCK")


def load(seconds=10):
    before = processor_seconds()
    time.sleep(seconds)
    return (processor_seconds() - before) / seconds


def program_case(tmp, args, images):
    program = build_programs(tmp)
    build_initrd(tmp / "CRANOSBL.CPO")
    (tmp / "LINUX.CFG").write_text(CATALOG)
    disk = person_disk(tmp, {"cranos/programs.img": program, "cranos/vmlinuz-cranos-app": args.app_kernel,
                             "cranos/vmlinuz-cranos-storage": tmp / "kernel"}, 192 + (program.stat().st_size >> 20))
    counted = FaultDisk(images["PHOTOS"], tmp / "program.sock")

    def exercise(p):
        def opens(path, program):
            reply = p.d.post("/files/open", {"path": path, "target": f"container:programs/{program}"})
            assert reply["ok"], reply

        def works():
            old = p.text("/vol0/photos/alive")
            p.wait(lambda: p.text("/vol0/photos/alive") not in (old, None, ""), "the other program stands", 30)

        open_files(p)
        start(p.client)
        opens("/vol0/docs/report.txt", "worker")
        p.wait(lambda: p.text("/vol0/photos/alive"), "the first program does not start", 60)
        vol = p.plug("PHOTOS", counted, 1)
        memory = live_bytes(p.d)
        p.look_into(vol, "shopping list.txt")
        print(f"  the service of a stick: {(live_bytes(p.d) - memory) >> 20} MiB", flush=True)
        opens(f"/{vol}/pictures/lamp.bin", "reader")
        for _ in range(2):
            reads = counted.count["read"]
            p.wait(lambda: counted.count["read"] > reads, "the program does not read the stick", 60)
        works()
        p.d.screen("files-program")
        p.machine.call("device_del", id="PHOTOS")
        p.answers()
        report = p.wait(lambda: re.search(r"REPORT (parts=\d+ held=\d+.*)", p.log.read_text(errors="replace")), "the program waits for the stick", 40)[1]
        print(f"  the program: {report}", flush=True)
        assert re.match(r"parts=[1-9]\d* held=1 .*error", report), report
        p.wait(lambda: f"files:place:{vol}" not in p.shown(), "the row stays without its stick")
        works()
        again = p.plug("Camera", images["Camera"], 2)
        p.look_into(again, "shopping list.txt")
        works()
        # The window shows the same folder in both measurements.
        p.d.press(tag="files:place:vol0")
        p.wait(lambda: "files:item:docs" in p.shown(), "the disk of the person does not open")
        with_it = load(20)
        p.eject(again, "Camera")
        print(f"  a service without work takes {with_it - load(20):.2f} processors in the emulator", flush=True)

    # Each program holds a reserve, so 4 GiB are not enough for two of them.
    boot(tmp, args, disk, exercise, name="program", memory_mib=8192,
         files=[(name, str(tmp / name)) for name in ("LINUX.CFG", "CRANOSBL.CPO")])


CASES = {
    "files": (files_case, "sticks open, copy to the computer and eject"),
    "start": (start_case, "sticks from the start of CranOS open"),
    "pull": (pull_case, "a pulled stick stops only the work on it"),
    "many": (many_case, "at most four sticks are open"),
    "crash": (crash_case, "a file service that ends takes only its own stick away"),
    "slow": (slow_case, "the desktop does not wait for a slow stick"),
    "program": (program_case, "a program gets an error for a pulled stick, and the other program goes on"),
}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for key in ("efi", "kernel", "capture"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--app-kernel", type=Path, help="the kernel for programs, for the case program")
    parser.add_argument("--case", choices=CASES, action="append", help="run only this case")
    args = parser.parse_args()
    cases = args.case or [case for case in CASES if case != "program" or args.app_kernel]
    if "program" in cases and not args.app_kernel:
        parser.error("the case program needs --app-kernel")
    args.capture.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="cranos-sticks-") as directory:
        tmp = Path(directory)
        shutil.copyfile(args.kernel, tmp / "kernel")
        images = make_sticks(tmp, args)
        before = {title: digest(image) for title, image in images.items()}
        for case in cases:
            exercise, promise = CASES[case]
            exercise(tmp, args, images)
            for title, image in images.items():
                forget(image)
                assert digest(image) == before[title], f"CranOS changed the stick {title}"
            print(f"PASS {promise}, and no byte of a stick changed", flush=True)


if __name__ == "__main__":
    main()
