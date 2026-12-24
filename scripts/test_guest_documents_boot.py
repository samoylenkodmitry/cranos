#!/usr/bin/env python3
"""Let programs in guests save the document that the person opened, and take the right back.

The name of the document tells the program how to save it: in place, through a new file and a rename,
or with a backup file. Other documents meet a full volume, a second program, a volume that is
read-only, a guest with an older file bridge, two programs with one home and a power cut in the middle of a save. The disk loses its
write cache at the power cut, so a document counts only when it reached the disk. A second boot opens
the interrupted document again. A document keeps its address in the guests after this start.

Both images come from an earlier builder. One takes the file bridge of the EFI, the other one keeps its
own. So the EFI needs the guest tools that only a build on Linux has.

The host needs KVM with nested AMD SVM, debugfs and the Arch Linux packages for the guest image. Pass
the CranOS guest kernels. With --storage-source the test takes another source for the storage service
and expects an older service that cannot replace a document.
"""
import argparse
import json
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
from urllib.error import HTTPError

sys.path.insert(0, str(Path(__file__).with_name("linux_app")))

import build as linux_build
from cranos_ctl import CranosClient
from fault_disk import FaultDisk
from make_usb_image import build_image
from test_ext4_boot import build_gpt_ext4_disk
from test_pooled_vfs_boot import NET_CFG, build_data_disk, build_initrd
from test_rust_app import Desktop
from test_storage_faults_boot import debugfs, owner, read_ext4, vfs
from test_task_boot import probe

HERE = Path(__file__).resolve().parent
MIB = 1 << 20
FOLDER = "/vol0/letters"
OLD, NEW = "the old text", "the new text"
# The program writes one line to its error output. The kernel log shows this line after the exit.
PROGRAM = r"""#!/bin/bash
f=$CRANOS_OPEN_FILE d=${f%/*} name=${f##*/} new='the new text'
report() { echo "REPORT $name $*" | tr "\n\047" "  " >&2; exit 3; }
# The first program already adds text to the held document when the second one opens it.
[[ $name == hold* || $name == pair* || $(< "$f") == "the old text" ]] || report "wrong text"
case $name in
address*) report "path=$f" ;;
in-place*) { printf '%s' "$new" > "$f"; } 2>/tmp/e; report "code=$? $(< /tmp/e)" ;;
rename*)
    t=$(mktemp "$d/.saveXXXXXX") && printf '%s' "$new" > "$t" && sync "$t" && mv "$t" "$f"
    report "code=$? files=$(ls -A "$d" | wc -l)" ;;
backup*)
    mv "$f" "$f~" && printf '%s' "$new" > "$f" && old=$(< "$f~") && rm "$f~"
    report "code=$? old=$old files=$(ls -A "$d" | wc -l)" ;;
full*)
    head -c 8G /dev/zero > "$d/t" 2>/tmp/e; code=$?
    rm "$d/t"; still=$(< "$f"); printf '%s' "$new" > "$d/t" && mv "$d/t" "$f"
    report "full=$code still=$still code=$? $(< /tmp/e)" ;;
pair*) printf '%s' "${0##*/}" >> "$f"; exec sleep 1000 ;;
half*) mv "$f" "$f~"; { printf 'the new'; exec sleep 1000; } > "$f" ;;
other*)
    touch "$d/neighbour" "$d/../2" 2>/tmp/e; printf 'x' > "$d/neighbour"; cat "$d/neighbour" >/dev/null
    report "names=$(ls -A "$d" | tr '\n' ' ')" ;;
hold*)
    if { printf '' >> "$f"; } 2>/dev/null; then
        # Three processes work at the same time, on more than one processor.
        while { printf 'y' >> "$f"; } 2>/dev/null; do :; done &
        while { printf 'z' > "$d/new"; } 2>/dev/null; do rm -f "$d/new"; done &
        while { printf 'x' >> "$f"; } 2>/tmp/e; do :; done; wait; report "stopped $(< /tmp/e)"
    fi
    report "refused" ;;
esac
"""
CATALOG = """docs editor Editor
docs second Second
older editor Older editor
docs left+share=left+home=dir:/vol0/homes/pair Left
#group-home
docs right+share=left Right
"""


def build_app_image(out, *, own_tools, programs=("editor", "second", "left", "right"), text=PROGRAM):
    """An image from an earlier builder. Its file bridge cannot save a document."""
    with tempfile.TemporaryDirectory(prefix="cranos-documents-", dir=out.parent) as directory:
        temp = Path(directory)
        tree = temp / "tree"
        image = linux_build.Image(tree)
        image.base(temp)
        source = HERE / "linux_app/vfs_ro.c"
        subprocess.run(["cc", "-O2", "-DVFS_STAT_CAN_SAVE=0", source, "-o", temp / "vfs_ro"], check=True)
        image.binary(temp / "vfs_ro", "vfs_ro")
        image.write("etc/cran-vfs-ro-v1", "1\n")
        if own_tools:
            image.write("etc/cran-own-tools", "1\n")
        for command in ("head", "ls", "mktemp", "mv", "sleep", "sync", "touch", "tr", "wc"):
            image.binary(f"/usr/bin/{command}")
        for name in programs:
            image.write(f"apps/{name}.sh", text)
            (tree / f"apps/{name}.sh").chmod(0o755)
        files = sum(path.stat().st_size for path in tree.rglob("*") if path.is_file())
        with out.open("xb") as file:
            file.truncate((files + max(128 * MIB, files // 4)) // MIB * MIB + MIB)
        subprocess.run(["mkfs.ext4", "-q", "-F", "-d", tree, out], check=True)


def build_disk(tmp, args, documents):
    """The documents belong to another user than root. Half of them have the mode 0600."""
    build_app_image(tmp / "docs.img", own_tools=False)
    build_app_image(tmp / "older.img", own_tools=True)
    disk = tmp / "data.img"
    root = tmp / "root"
    build_data_disk(tmp / "docs.img", disk, root, args.app_kernel, args.storage_kernel)
    text = tmp / "text"
    text.write_text(OLD)
    commands = ["mkdir /letters", "mkdir /homes", f"write {tmp / 'older.img'} /cranos/older.img"]
    for index, name in enumerate(documents):
        path = f"/letters/{name}"
        commands += [f"write {text} {path}", f"set_inode_field {path} uid 1234", f"set_inode_field {path} gid 567",
                     f"set_inode_field {path} mode {'0100600' if index % 2 else '0100644'}"]
    script = tmp / "debugfs"
    script.write_text("\n".join(commands) + "\n")
    subprocess.run(["debugfs", "-w", "-f", script, f"{disk}?offset=1048576"], check=True, capture_output=True)
    # Linux mounts this volume only for reading.
    fixed = tmp / "fixed.img"
    (tmp / "in-place-fixed.txt").write_text(OLD)
    build_gpt_ext4_disk(str(tmp / "in-place-fixed.txt"), str(fixed), str(tmp / "root2"))
    subprocess.run(["tune2fs", "-O", "read-only", f"{fixed}?offset=1048576"], check=True, capture_output=True)
    return disk, fixed


def mode(image, path):
    return re.search(r"Mode:\s*(\d+)", debugfs(image, f"stat {path}", "-c"))[1]


def replay_journal(data):
    """`debugfs` reads the volume without its journal, so `e2fsck` writes the journal to its place first.
    It cannot finish on a volume inside a disk, so it gets a copy of the volume."""
    volume = data.with_suffix(".volume")
    copy = ["dd", "bs=1M", "status=none"]
    subprocess.run([*copy, f"if={data}", f"of={volume}", "skip=1", "conv=sparse"], check=True)
    done = subprocess.run(["e2fsck", "-fp", volume], capture_output=True, text=True)
    assert done.returncode in (0, 1), done.stdout + done.stderr
    subprocess.run([*copy, f"if={volume}", f"of={data}", "seek=1", "conv=notrunc"], check=True)
    volume.unlink()


def names(image):
    return {line.split("/")[5] for line in debugfs(image, "ls -p /letters", "-c").splitlines() if "/" in line} - {".", ".."}


class Test:
    def __init__(self, client, log, capture):
        self.d, self.log = Desktop(client, capture), log

    def wait(self, what, ready, seconds=60):
        end = time.monotonic() + seconds
        while not (found := ready()):
            assert time.monotonic() < end, (f"no {what}", self.log.read_text(errors="replace")[-3000:])
            time.sleep(0.1)
        return found

    def open(self, name, program="docs/editor", folder=FOLDER):
        """Open a document in a program. Return the text for the person."""
        reply = self.d.post("/files/open", {"path": f"{folder}/{name}", "target": f"container:{program}"})
        assert reply["ok"], reply
        return reply["detail"]

    def report(self, name, seconds=60):
        found = lambda: re.findall(rf"REPORT {re.escape(name)} (.*?) ?\w+ ended with", self.log.read_text(errors="replace"))
        text = self.wait(f"report of {name}", found, seconds)[-1].strip()
        print(f"  {name}: {text}", flush=True)
        self.wait("end of the guest", lambda: not self.d.get("/vm/window")["active"], 30)
        return text

    def save(self, name, *args, **place):
        text = self.open(name, *args, **place)
        return text, self.report(name)

    def address(self, name):
        """The address of the document in a program that starts for it."""
        reports = lambda: re.findall(rf"REPORT {name} path=(\S+)", self.log.read_text(errors="replace"))
        before = len(reports())
        self.open(name)
        path = self.wait(f"the address of {name}", lambda: reports()[before:])[0]
        self.wait("end of the guest", lambda: not self.d.get("/vm/window")["active"], 30)
        return path

    def start_service(self):
        self.d.client.post_json("/storage/service/start", {})
        self.wait("storage service", lambda: self.d.get("/storage/service")["state"] == "ready")

    def labels(self):
        return [c["label"] for c in self.d.controls()]

    def hidden(self):
        listing = vfs(self.d.client, "readdir", FOLDER)
        return [e["name"] for e in listing["entries"] if e["name"].startswith(".cran-save-")]


def first_boot(t, disk, addresses):
    can = "It can change this file until its session ends."
    # The storage service does not run yet. The document waits for it.
    assert "as soon as the storage service runs" in t.open("in-place.txt")
    assert t.report("in-place.txt").startswith("code=0"), "a save in place failed"
    text, report = t.save("rename.txt")
    assert can in text and report == "code=0 files=1", (text, report)
    text, report = t.save("backup.txt")
    assert can in text and report == f"code=0 old={OLD} files=1", (text, report)
    text, report = t.save("other.txt")
    assert report == "names=neighbour other.txt", report
    print("PASS programs saved the document in three ways and saw no other file", flush=True)

    first, other = t.address("address.txt"), t.address("address-2.txt")
    assert t.address("address.txt") == first and first.rsplit("/", 1)[0] != other.rsplit("/", 1)[0], (first, other)
    addresses.update({"address.txt": first, "address-2.txt": other})
    print(f"PASS a program finds a file at the same address each time: {first}", flush=True)

    t.open("full.txt")
    # The program writes until the volume has no space.
    report = t.report("full.txt", 400)
    assert re.match(rf"full=[1-9]\d* still={OLD} code=0", report), report
    assert "No space left" in report, report
    t.wait("empty folder", lambda: not t.hidden())
    print("PASS a full volume left the old document, and the next save worked", flush=True)

    # The desktop learns from the first request that this guest has an older file bridge.
    t.open("in-place-old.txt", "older/editor")
    t.wait("the correction", lambda: any("older CranOS tools" in label for label in t.labels()))
    t.d.screen("older-tools")
    assert not t.report("in-place-old.txt").startswith("code=0"), "an older bridge saved the document"
    text, report = t.save("in-place-fixed.txt", folder="/vol1/cranos")
    assert "The volume is read-only." in text and not report.startswith("code=0"), (text, report)
    print("PASS an older file bridge and a read-only volume give a read-only document", flush=True)

    # One program at a time can change a document. The person can end that.
    assert can in t.open("hold.txt")
    t.wait("text from the first program", lambda: len(vfs(t.d.client, "read", f"{FOLDER}/hold.txt")["text"]) > len(OLD))
    text = t.open("hold.txt", "docs/second")
    assert "Editor can change it now." in text, text
    t.wait("the refusal in the second program",
           lambda: "REPORT hold.txt refused" in t.log.read_text(errors="replace"))
    t.d.post("/desktop", {"action": "open", "app": "triage"})
    t.d.press(tag="settings:apps")
    t.wait("list of the open files", lambda: any("Editor can change this file" in label for label in t.labels()))
    t.d.screen("open-files")
    [stop] = [c for c in t.d.controls(clickable=True) if c["tag"].startswith("file:stop:")]
    answered = t.d.get("/storage/service")["file_requests"]["answered"]
    t.d.press(tag=stop["tag"])
    # A write that runs ends before the answer to the person.
    t.wait("the answer", lambda: sum("Editor can only read this file" in label for label in t.labels()) == 1)
    size = vfs(t.d.client, "stat", f"{FOLDER}/hold.txt")
    time.sleep(1)
    assert vfs(t.d.client, "stat", f"{FOLDER}/hold.txt") == size, "a write came after the answer to the person"
    assert answered > 100, t.d.get("/storage/service")
    t.wait("the end of the writes of the first program",
           lambda: "REPORT hold.txt stopped" in t.log.read_text(errors="replace"))
    t.wait("no hidden file", lambda: not t.hidden())
    print(f"PASS the second program could only read, and the person stopped the first one at {size}", flush=True)

    # Two programs with one home run in one guest, so both can change the document.
    for program, wanted in (("left", f"{OLD}left.sh"), ("right", f"{OLD}left.shright.sh")):
        text = t.open("pair.txt", f"docs/{program}")
        assert can in text, text
        t.wait(f"the text of {program}", lambda: vfs(t.d.client, "read", f"{FOLDER}/pair.txt")["text"] == wanted)
    [session] = t.d.get("/vm/window")["sessions"]
    t.d.post("/desktop", {"action": "close", "app": "guest", "surface_id": session["surface_id"]})
    t.wait("the end of both programs", lambda: not t.d.get("/vm/window")["active"])
    print("PASS two programs with one home changed the same document", flush=True)

    # The power goes away while the program writes the new document.
    assert can in t.open("half.txt")
    t.wait("half of the new text", lambda: any(
        vfs(t.d.client, "read", f"{FOLDER}/{name}")["text"] == "the new" for name in t.hidden()))
    assert vfs(t.d.client, "read", f"{FOLDER}/half.txt")["text"] == OLD, "the unfinished text is the document"
    time.sleep(8)
    print(f"  the disk lost {disk.cut_power()} sectors", flush=True)


def second_boot(t, addresses):
    t.start_service()
    found = {name: t.address(name) for name in addresses}
    assert found == addresses, (found, addresses)
    try:
        t.d.client.get("/esp/read?path=/EFI/cranos/OPENED.KEY")
        raise AssertionError("the secret for the addresses is public")
    except HTTPError as error:
        assert error.code == 403, error
    print("PASS the addresses are the same after a new start of the computer", flush=True)
    before = set(t.hidden())
    assert before, "the power cut left no hidden file, so this test shows nothing"
    t.open("half.txt")
    t.wait("the end of the old hidden files", lambda: (now := set(t.hidden())) and not now & before)
    [session] = t.d.get("/vm/window")["sessions"]
    t.d.post("/desktop", {"action": "close", "app": "guest", "surface_id": session["surface_id"]})
    t.wait("an empty folder", lambda: not t.hidden())
    # Linux writes a delete to its journal after five seconds.
    time.sleep(8)
    print("PASS the next open removed the files of the interrupted save", flush=True)


def old_service(t):
    t.start_service()
    text, report = t.save("in-place.txt")
    assert "STORAGE.CPO is older" in text and not report.startswith("code=0"), (text, report)
    print("PASS an old storage service gives a read-only document", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for option in ("efi", "app-kernel", "storage-kernel", "capture"):
        parser.add_argument("--" + option, required=True, type=Path)
    parser.add_argument("--storage-source", type=Path)
    args = parser.parse_args()
    args.capture.mkdir(parents=True, exist_ok=True)
    saved = ["in-place.txt", "rename.txt", "backup.txt", "full.txt"]
    kept = ["half.txt", "other.txt", "in-place-old.txt", "address.txt", "address-2.txt"]
    with tempfile.TemporaryDirectory(prefix="cranos-documents-") as directory:
        tmp = Path(directory)
        service = tmp / "service"
        shutil.copytree(HERE / "storage_service", service)
        if args.storage_source:
            shutil.copyfile(args.storage_source, service / "storage_svc.c")
        subprocess.run(["bash", service / "build_storage_initrd.sh", tmp / "STORAGE.CPO"], check=True,
                       stdout=subprocess.DEVNULL)
        build_initrd(tmp / "CRANOSBL.CPO")
        (tmp / "LINUX.CFG").write_text(CATALOG)
        files = [(name, str(tmp / name)) for name in ("LINUX.CFG", "CRANOSBL.CPO", "STORAGE.CPO")]
        data, fixed = build_disk(tmp, args, [*saved, *kept, "hold.txt", "pair.txt"])

        # Both starts use one boot volume, because it holds the secret for the addresses.
        esp, addresses = tmp / "esp.img", {}
        build_image(str(args.efi), str(esp), None, net_cfg=NET_CFG, extra_esp_files=files)

        def boot(name, exercise, disk):
            try:
                probe(tmp, esp, model_disk=disk, volumes=[fixed], memory_mib=8192, cpus=8,
                      exercise=lambda port: exercise(Test(CranosClient("127.0.0.1", port), tmp / "serial.log",
                                                          args.capture)))
            finally:
                shutil.copyfile(tmp / "serial.log", args.capture / f"{name}.log")

        if args.storage_source:
            boot("old-service", old_service, data)
            assert read_ext4(data, "/letters/in-place.txt") == OLD
            return
        disk = FaultDisk(data, tmp / "disk")
        boot("first", lambda t: first_boot(t, disk, addresses), disk.uri)
        disk.close()
        replay_journal(data)
        for index, name in enumerate([*saved, *kept]):
            path = f"/letters/{name}"
            assert read_ext4(data, path) == (NEW if name in saved else OLD), (name, read_ext4(data, path))
            assert owner(data, path) == ("1234", "567"), (name, owner(data, path))
            assert mode(data, path) == ("0600" if index % 2 else "0644"), (name, mode(data, path))
        print("PASS each document is on the disk after the power cut, with its owner and its mode", flush=True)
        boot("second", lambda t: second_boot(t, addresses), data)
        replay_journal(data)
        left = names(data) - {*saved, *kept, "hold.txt", "pair.txt"}
        assert not left, left
        assert not {name for name in names(data) if "neighbour" in name}


if __name__ == "__main__":
    main()
