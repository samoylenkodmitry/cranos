#!/usr/bin/env python3
"""Reset the NVMe controller below a Linux guest with a saved home.

own   The home is a volume on its own disk. The guest writes past its page cache and sends no flush.
      Then the controller reports a fatal status and the disk loses its write cache. The fsync of the
      guest must fail.
boot  One disk holds the EFI system partition, the guest image and a folder home. The guest saves
      files. The controller reports a fatal status between a write and its flush. The disk loses its
      write cache. The guest must get an error for its file. It must still read its image.

After the reset a new guest must read the old file and each confirmed file. It must save a new file.
The test needs KVM with nested AMD SVM, Arch Linux packages for the guest image and guest kernels. It
does not replace a run on hardware.
"""
import argparse
import json
from pathlib import Path
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import time
from urllib.error import HTTPError

sys.path.insert(0, str(Path(__file__).with_name("linux_app")))

import build as linux_build
from cranos_ctl import CranosClient
from fault_disk import FaultDisk
from make_guest_volume import create
from make_usb_image import build_image
from test_disk_faults_boot import Machine, Watch
from test_pooled_vfs_boot import NET_CFG, build_data_disk, build_initrd, build_storage_initrd
from test_task_boot import probe

MIB = 1 << 20
SECTOR = 512
FOLDER = "/vol0/homes/work"
HEADER = r"""#!/bin/bash
report() { echo "REPORT $*" | tr "\n\047" "  " >&2; exit 3; }
cd "$HOME" || report "no home"
"""
# One home belongs to one program. The program finds its step from the files in the home. It writes
# one line to its error output. The kernel log shows this line after the exit.
PROGRAM = HEADER + r"""
if [ ! -e old ]; then
  yes old | head -c 100000 > old && head -c 1048576 /dev/zero > new && sync old new
  report "prepared sync=$?"
elif [ -e tried ]; then
  yes old | head -c 100000 | cmp -s - old && old=same
  n=0; while yes "$n" | head -c 100000 | cmp -s - "save$n"; do n=$((n+1)); done
  echo again > again && sync again; report "checked old=$old found=$n save=$?"
fi
echo > tried && sync tried || report "no marker"
%s
"""
FAULTS = {
    # The first sync also writes the metadata, so the disk is quiet. The file keeps its place on the
    # disk, so the direct write needs no flush. The kernel shows no report of a guest with a lost
    # write. The guest ends early only after an error.
    "own": """sync; sleep 7
yes new | dd of=new bs=1M count=1 iflag=fullblock oflag=direct conv=notrunc status=none || report "no write"
sleep 7; sync new && sleep 100; exit 3""",
    # The image is on the same disk. The loop reads it without the page cache. The guest did not start
    # `cmp` before the error.
    "boot": """while dd if=/usr/bin/bash of=/dev/null bs=64k iflag=direct; do :; done 2>/dev/null &
n=0
while [ $n -lt 200 ] && error=$({ yes "$n" | head -c 100000 > "save$n" && sync "save$n"; } 2>&1); do
  n=$((n+1)); sleep 0.1; done
{ cmp /dev/null /dev/null && start=ok; sleep 1; kill $! && image=ok; } 2>/dev/null
report "saved=$n start=$start image=$image $error\"""",
}


def build_app_image(out, programs, commands):
    with tempfile.TemporaryDirectory(prefix="cranos-home-", dir=out.parent) as directory:
        temp = Path(directory)
        tree = temp / "tree"
        image = linux_build.Image(tree)
        image.base(temp)
        source = Path(__file__).with_name("linux_app") / "vfs_ro.c"
        subprocess.run(["cc", "-O2", str(source), "-o", temp / "vfs_ro"], check=True)
        image.binary(temp / "vfs_ro", "vfs_ro")
        image.write("etc/cran-vfs-ro-v1", "1\n")
        for command in commands:
            image.binary(f"/usr/bin/{command}")
        for name, program in programs.items():
            image.write(f"apps/{name}.sh", program)
            (tree / f"apps/{name}.sh").chmod(0o755)
        files = sum(path.stat().st_size for path in tree.rglob("*") if path.is_file())
        with out.open("xb") as file:
            file.truncate((files + max(128 * MIB, files // 4)) // MIB * MIB + MIB)
        subprocess.run(["mkfs.ext4", "-q", "-F", "-d", tree, out], check=True)


def partition(image):
    table = json.loads(subprocess.check_output(["sfdisk", "-J", image], text=True))
    first = table["partitiontable"]["partitions"][0]
    return first["start"] * SECTOR, first["size"] * SECTOR


def join(out, *images):
    """Puts the first partition of each image on one disk."""
    kinds = ("C12A7328-F81F-11D2-BA4B-00A0C93EC93B", "0FC63DAF-8483-4772-8E79-3D69D8477DE4")
    at, table = MIB, "label: gpt\n"
    for image, kind in zip(images, kinds):
        start, size = partition(image)
        table += f"start={at // SECTOR}, size={size // SECTOR}, type={kind}\n"
        subprocess.run(["dd", f"if={image}", f"of={out}", "bs=1M", "conv=sparse,notrunc", "status=none",
                        "iflag=skip_bytes,count_bytes", "oflag=seek_bytes",
                        f"skip={start}", f"count={size}", f"seek={at}"], check=True)
        at += (size + MIB - 1) // MIB * MIB
    with out.open("r+b") as file:
        file.truncate(at + MIB)
    subprocess.run(["sfdisk", "-q", out], input=table, text=True, check=True)


def check_system_partition(image, files):
    start, size = partition(image)
    with image.open("rb") as file:
        file.seek(start)
        data = file.read(size)
    for path in files:
        assert path.read_bytes() in data, f"{path.name} changed on the EFI system partition"
    copy = image.with_suffix(".fat")
    copy.write_bytes(data)
    report = subprocess.run(["fsck.vfat", "-n", copy], capture_output=True, text=True).stdout
    # CranOS does not keep the free cluster count when it creates a file.
    known = r"fsck.fat |Free cluster summary wrong|  Auto-correcting|Leaving filesystem unchanged|$"
    faults = [line for line in report.splitlines()[:-1] if not re.match(known, line)]
    assert " files, " in report and not faults, report


class Test:
    def __init__(self, client, machine, log, home):
        self.client, self.machine, self.log, self.home = client, machine, log, home

    def get(self, path):
        return json.loads(self.client.get(path, timeout=60)[0])

    def post(self, path, body):
        return json.loads(self.client.post_json(path, body, timeout=60)[1])

    def wait(self, what, seconds, condition):
        end = time.monotonic() + seconds
        while not (found := condition()):
            assert time.monotonic() < end, f"no {what}"
            time.sleep(0.05)
        return found

    def reports(self):
        # The message for the person has only the report. The log of the guest can have more lines before it.
        return re.findall(r"exited with status \d+: REPORT (.*?) \w+ ended with", self.log.read_text(errors="replace"))

    def start(self, index=0):
        self.known = len(self.reports())
        # Only the first program has a saved home.
        action = "cranos.open_temp" if index else "cranos.open"
        reply = self.post("/vr/menu/request", dict(action="run", id=action, subject=f"linux:{index}"))
        assert "Starting" in reply["notice"], reply

    def report(self):
        line = self.wait("report of the guest", 60, lambda: self.reports()[self.known:])[0].strip()
        self.known += 1
        print("  guest:", line, flush=True)
        return line

    def finish(self):
        line = self.report()
        self.wait("end of the guest", 20, lambda: not self.get("/vm/window")["active"])
        return line

    def run(self):
        self.start()
        return self.finish()

    def written(self):
        devices = self.machine.call("query-blockstats")
        return next(d["stats"]["wr_bytes"] for d in devices if d["qdev"] and "disk" in d["qdev"].split("/"))

    def break_controller(self):
        disk = self.machine.devices()["disk"]
        with self.machine.paused():
            command = self.machine.config(disk, 4) & 0xFFFF
            self.machine.config(disk, 4, command & ~4)

    def recovered(self):
        self.wait("reset", 20, lambda: "ready after a reset" in self.log.read_text(errors="replace"))
        print("  driver: ready after a reset", flush=True)

    def storage(self, action):
        self.client.post_json(f"/storage/service/{action}", {}, timeout=60)
        state = "ready" if action == "start" else "stopped"
        self.wait(f"{state} storage service", 60, lambda: self.get("/storage/service")["state"] == state)


class NotTested(Exception):
    """The state for the fault did not come up. The run says nothing about the system."""


def own(test):
    test.start()
    test.wait("write without a flush", 60, lambda: len(test.home.cache) * SECTOR >= MIB)
    # The program ends its write before the fault. Linux commits the journal 5 s after the write.
    time.sleep(1)
    # The disk refuses the flush that QEMU sends when the machine stands still.
    lost = test.home.cut_power() * SECTOR
    test.break_controller()
    test.home.powered = True
    # This read meets the broken controller before the guest. A failed write of the guest would hide a
    # driver that forgets the lost write.
    try:
        test.client.get("/disk/raw?disk=1&count=1", timeout=20)
        raise AssertionError("the controller still works")
    except HTTPError as error:
        assert error.code == 400, error
    print(f"  disk: {lost // 1024} KiB without a flush are lost", flush=True)
    if lost < MIB:
        raise NotTested("a flush came before the fault")
    test.recovered()
    line = "'Files' failed: Linux home write failed"
    test.wait("error in the guest", 20, lambda: line in test.log.read_text(errors="replace"))
    test.wait("end of the guest", 20, lambda: not test.get("/vm/window")["active"])
    print("  guest: sync failed", flush=True)


def boot(test):
    test.start()
    first = test.written()
    test.wait("saved files", 30, lambda: test.written() >= first + MIB)
    # A fault between two saves loses nothing, so the guest rightly sees no error.
    end = time.monotonic() + 30
    while not (lost := test.home.lose_cache()):
        assert time.monotonic() < end, "no write before a flush"
        time.sleep(0.001)
    test.break_controller()
    test.home.writable = True
    print(f"  disk: {lost * SECTOR // 1024} KiB without a flush are lost", flush=True)
    test.recovered()
    report = test.finish()
    saved = int(re.search(r"saved=(\d+)", report)[1])
    assert 0 < saved < 200 and "rror" in report, report
    assert "start=ok image=ok" in report, "the guest cannot read its image"
    # The storage guest keeps its volume read-only after the error. A restart mounts it again.
    test.storage("stop")
    test.storage("start")
    return saved


def build_disks(args, tmp, program, commands, own, **others):
    """Builds the boot disk, the disk with the guest image and the optional disk of the home.

    The other programs have no home.
    """
    build_initrd(tmp / "CRANOSBL.CPO")
    build_storage_initrd(tmp / "STORAGE.CPO")
    build_app_image(tmp / "homes.img", {"files": program, **others}, commands)
    build_data_disk(tmp / "homes.img", tmp / "data.img", tmp / "root", args.app_kernel, args.storage_kernel)
    home = create(tmp / "home.img", 128) if own else f"dir:{FOLDER}"
    rows = [f"files+home={home} Files", *(f"{name} {name.title()}" for name in others)]
    (tmp / "LINUX.CFG").write_text("".join(f"homes {row}\n" for row in rows))
    files = {name: tmp / name for name in ("LINUX.CFG", "CRANOSBL.CPO", "STORAGE.CPO")}
    build_image(str(args.efi), str(tmp / "esp.img"), None, net_cfg=NET_CFG,
                extra_esp_files=[(name, str(path)) for name, path in files.items()])
    return [args.efi, *files.values()]


def run(case, args, tmp):
    commands = ("cmp", "dd", "head", "sleep", "sync", "tr", "yes")
    files = build_disks(args, tmp, PROGRAM % FAULTS[case], commands, case == "own")
    endpoint = tmp / "monitor"
    devices = ["-qmp", f"unix:{endpoint},server=on,wait=off"]
    if case == "own":
        disk = FaultDisk(tmp / "home.img", tmp / "home")
        image, model, device = tmp / "esp.img", tmp / "data.img", "nvme"
        devices += ["-drive", f"id=home,if=none,format=raw,file={disk.uri}",
                    "-device", "nvme,id=disk,drive=home,serial=HOME"]
    else:
        image, model, device = tmp / "all.img", None, "nvme,id=disk"
        join(image, tmp / "esp.img", tmp / "data.img")
        disk = FaultDisk(image, tmp / "home")

    def exercise(port):
        client = CranosClient("127.0.0.1", port)
        with socket.socket(socket.AF_UNIX) as sock:
            sock.settimeout(60)
            sock.connect(str(endpoint))
            with sock.makefile("rb") as stream:
                test = Test(client, Machine(sock, stream), tmp / "serial.log", disk)
                test.post("/vr/desktop/grant", {})
                if case == "boot":
                    test.storage("start")
                assert test.run() == "prepared sync=0"
                watch = Watch(port)
                saved = own(test) if case == "own" else boot(test)
                report = test.run()
                watch.active = False
                assert "old=same" in report and "save=0" in report, report
                assert int(re.search(r"found=(\d+)", report)[1]) >= (saved or 0), "a confirmed file is lost"
                catalog = client.get("/esp/read?path=/EFI/CRANOS/LINUX.CFG", timeout=20)[0]
                assert (tmp / "LINUX.CFG").read_text() in catalog.decode(), catalog
                print(f"  the desktop answered within {watch.longest:.2f} s", flush=True)
                assert watch.error is None and watch.longest < 1, (watch.error, watch.longest)

    try:
        probe(tmp, image if case == "own" else disk.uri, model_disk=model, extra_devices=devices,
              esp_device=device, exercise=exercise, memory_mib=8192, cpus=8)
    finally:
        shutil.copyfile(tmp / "serial.log", args.capture / f"{case}.log")
    check_system_partition(image, files)


CASES = {"own": own, "boot": boot}

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for option in ("efi", "app-kernel", "storage-kernel", "capture"):
        parser.add_argument("--" + option, required=True, type=Path)
    parser.add_argument("--case", choices=CASES, action="append", help="run only this case")
    args = parser.parse_args()
    args.capture.mkdir(parents=True, exist_ok=True)
    for case in args.case or CASES:
        print("case", case, flush=True)
        for again in reversed(range(4)):
            try:
                with tempfile.TemporaryDirectory(prefix="cranos-home-") as directory:
                    run(case, args, Path(directory))
                break
            except NotTested as reason:
                print("  not tested:", reason, flush=True)
                if not again:
                    raise
        print("PASS", case, flush=True)
