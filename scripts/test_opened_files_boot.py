#!/usr/bin/env python3
"""Let a program find the files that the person opened in it before its last end.

With a file, the program notes the address of the file and ends. Without a file, it reads all the
addresses that it knows again and again, and tries to change each file. So the test sees what a program
gets from an address of an earlier session:

- a file, for reading only, also after the program saved it and after a restart of the computer;
- a file that another program with the same home saved;
- nothing in another program and in a temporary session;
- nothing for a new file with the old name, for a file in the Trash and after the button Forget;
- nothing while the disk is missing. The disk comes back, and the program gets the file again.

One program holds a large file open while the person closes it. It comes back from its saved memory and
reads the rest of the file.

The host needs KVM with nested AMD SVM, debugfs, the libX11 headers and the Arch Linux packages for the
guest image. Pass the CranOS guest kernels.
"""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

from cranos_ctl import CranosClient
from linux_guest import start_entry
from make_usb_image import build_image
from test_ext4_boot import build_gpt_ext4_disk
from test_guest_documents_boot import FOLDER, OLD, Test, build_app_image
from test_guest_notices_boot import press_setting
from test_pooled_vfs_boot import NET_CFG, build_data_disk, build_initrd
from test_storage_faults_boot import vfs
from test_task_boot import probe

HERE = Path(__file__).resolve().parent
# Both programs keep their list in a mounted folder, so a temporary session has the list too.
PROGRAM = r"""#!/bin/bash
if [[ $0 == */player.sh ]]; then
    cd "$HOME"
    (
        exec 8< "$CRANOS_OPEN_FILE"
        asked=0 full=0
        while :; do
            (( asked += 1, $(head -c 65536 <&8 | wc -c) == 65536 && (full += 1) ))
            echo "$asked $full" > reads.new; mv reads.new reads; sleep .1
        done
    ) &
    exec /mnt/close_memory 16
fi
known=/host/notes/known seen=/host/notes/seen f=${CRANOS_OPEN_FILE:-}
if [[ -n $f ]]; then
    if [[ $f == */saved.txt || $f == */pair.txt && $0 == */left.sh ]]; then
        t=$(mktemp "${f%/*}/.newXXXXXX") && printf 'saved' > "$t" && mv "$t" "$f" || exit 4
    fi
    # The guest ends with a program that fails. It stays for a program that only started another one.
    echo "$f" >> "$known"
    [[ $f == */pair.txt ]] && exec sleep 1000
    exit 3
fi
while :; do
    while read -r f; do
        text=none right=read
        [[ -r $f ]] && text=$(< "$f")
        { printf '' >> "$f"; } 2>/dev/null && right=write
        echo "${f##*/} $right $text"
    done < "$known" > "$seen.new"
    mv "$seen.new" "$seen"; sleep .3
done
"""
PROGRAMS = ("reader", "other", "left", "right", "player")
CATALOG = "".join(
    f"docs {name}+home=dir:/vol0/homes/{name}+mount=notes=/vol0/notes/{name}:rw {name.title()}\n"
    for name in ("reader", "other"))
CATALOG += """docs left+share=left+home=dir:/vol0/homes/pair+mount=notes=/vol0/notes/pair:rw Left
#group-home
docs right+share=left+mount=notes=/vol0/notes/pair:rw Right
docs player+home=dir:/vol0/homes/player Player
"""
FILES = ("kept.txt", "saved.txt", "replaced.txt", "trashed.txt", "forgotten.txt")
KEPT = {"kept.txt": f"read {OLD}", "saved.txt": "read saved"}


class Person(Test):
    def known(self, program="reader"):
        reply = vfs(self.d.client, "read", f"/vol0/notes/{program}/known")
        return reply["text"].splitlines() if reply["ok"] else []

    def give(self, name, folder=FOLDER):
        """The person opens a file in a program that does not run. The program notes the address and ends."""
        before = len(self.known())
        self.open(name, "docs/reader", folder)
        self.wait(f"the address of {name}", lambda: self.known()[before:])
        self.ended()

    def ended(self):
        self.wait("end of the guest", lambda: not self.d.get("/vm/window")["active"], 30)

    def sees(self, program="reader"):
        """What the running program gets from its addresses now."""
        path = f"/vol0/notes/{program}/seen"
        vfs(self.d.client, "write", path, "")
        text = self.wait("the look of the program", lambda: vfs(self.d.client, "read", path)["text"])
        return dict(line.split(" ", 1) for line in text.splitlines())

    def start(self, program="reader", saved=True):
        return start_entry(self.d, PROGRAMS.index(program), saved=saved)

    def close(self, surface):
        self.d.post("/desktop", {"action": "close", "app": "guest", "surface_id": surface})
        self.ended()

    def files_of_reader(self):
        """Settings shows the files that the program finds again."""
        self.d.post("/desktop", {"action": "open", "app": "triage"})
        self.d.press(tag="settings:apps")
        press_setting(self.d, "files:show:docs/reader")


def first_boot(t, addresses):
    client = t.d.client
    t.start_service()
    for name in FILES:
        t.give(name)
    t.give("in-place-fixed.txt", "/vol1/cranos")
    addresses += t.known()
    assert len(set(addresses)) == len(FILES) + 1, addresses
    surface = t.start()
    seen = t.sees()
    wanted = {**{name: f"read {OLD}" for name in FILES}, **KEPT, "in-place-fixed.txt": f"read {OLD}"}
    assert seen == wanted, (seen, wanted)
    print("PASS a program finds its files after a new start, and cannot change them", flush=True)

    t.files_of_reader()
    t.wait("the files of the program", lambda: "/vol0/letters/forgotten.txt" in t.labels())
    t.d.screen("files")
    number = next(path for path in t.known() if path.endswith("/forgotten.txt")).split("/")[2]
    press_setting(t.d, f"file:forget:{number}")
    t.wait("the end of the file", lambda: t.sees()["forgotten.txt"] == "read none", 15)
    assert t.sees()["kept.txt"] == wanted["kept.txt"]
    print("PASS Forget takes a file from the running program", flush=True)
    t.close(surface)

    assert vfs(client, "unlink", f"{FOLDER}/replaced.txt")["ok"]
    assert vfs(client, "write", f"{FOLDER}/replaced.txt", "a new file")["ok"]
    t.d.post("/desktop", {"action": "files_change", "op": "trash", "path": f"{FOLDER}/trashed.txt"})
    t.wait("the file in the Trash", lambda: not vfs(client, "stat", f"{FOLDER}/trashed.txt")["ok"])
    surface = t.start()
    seen = t.sees()
    gone = dict.fromkeys(("replaced.txt", "trashed.txt", "forgotten.txt"), "read none")
    assert seen == {**wanted, **gone}, seen
    t.close(surface)
    print("PASS a new file with the old name, a file in the Trash and a forgotten one stay away", flush=True)

    assert vfs(client, "write", "/vol0/notes/other/known", "\n".join(t.known()) + "\n")["ok"]
    for program, saved in (("other", True), ("reader", False)):
        surface = t.start(program, saved)
        seen = t.sees(program)
        assert set(seen.values()) == {"read none"}, (program, saved, seen)
        t.close(surface)
    print("PASS another program and a temporary session get no file", flush=True)

    # Both programs run in one guest. The second one saves the document through a new file.
    for count, program in enumerate(("right", "left"), 1):
        t.open("pair.txt", f"docs/{program}")
        t.wait(f"the address in {program}", lambda: len(t.known("pair")) == count)
    [session] = t.d.get("/vm/window")["sessions"]
    t.close(session["surface_id"])
    surface = t.start("right")
    assert t.sees("pair") == {"pair.txt": "read saved"}, t.known("pair")
    t.close(surface)
    print("PASS a program finds the document that another program with the same home saved", flush=True)


def kept_program(t):
    """The program has no mounted folder, so CranOS keeps its memory after the close."""
    def reads():
        reply = vfs(t.d.client, "read", "/vol0/homes/player/reads")
        return [int(count) for count in reply["text"].split()] if reply["ok"] and reply["text"] else [0, 0]

    t.open("film.bin", "docs/player")
    t.wait("the first reads", lambda: reads()[1] > 5)
    [session] = t.d.get("/vm/window")["sessions"]
    t.close(session["surface_id"])
    before = reads()
    surface = t.start("player")
    # Linux read a part of the file ahead before the close.
    t.wait("the next reads", lambda: reads()[0] > before[0] + 60)
    assert "forked 'app:docs/player" in t.log.read_text(errors="replace"), "the program started new"
    asked, full = reads()
    assert asked == full, f"{asked - full} of {asked} reads failed, {before} before the close"
    t.close(surface)
    print(f"PASS a program from its saved memory reads the rest of its open file: {full} parts", flush=True)


def old_service(t):
    """An older storage service tells no mark of a file."""
    t.start_service()
    t.give("kept.txt")
    surface = t.start()
    assert t.sees() == {"kept.txt": "read none"}
    t.close(surface)
    print("PASS with an older storage service the program gets no file of an earlier session", flush=True)


def next_boot(t, addresses, missing):
    t.start_service()
    # The end of the emulator is a power cut, so the list of the program can be shorter now.
    assert vfs(t.d.client, "write", "/vol0/notes/reader/known", "\n".join(addresses) + "\n")["ok"]
    surface = t.start()
    seen = t.sees()
    text = "none" if missing else OLD
    wanted = {**KEPT, "in-place-fixed.txt": f"read {text}"}
    assert {name: seen[name] for name in wanted} == wanted, seen
    t.files_of_reader()
    place = "/cranos/in-place-fixed.txt" if missing else "/vol1/cranos/in-place-fixed.txt"
    t.wait("the file in the settings", lambda: place in t.labels())
    t.close(surface)
    what = "without the second disk its file is not there, and it stays in the list" if missing else \
        "with the second disk its file is there again"
    print(f"PASS after a restart of the computer the program finds its files: {what}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for option in ("efi", "app-kernel", "storage-kernel", "capture"):
        parser.add_argument("--" + option, required=True, type=Path)
    parser.add_argument("--storage-source", type=Path, help="check an older storage_svc.c only")
    args = parser.parse_args()
    args.capture.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="cranos-opened-") as directory:
        tmp = Path(directory)
        service = tmp / "service"
        shutil.copytree(HERE / "storage_service", service)
        (tmp / "linux_app").symlink_to(HERE / "linux_app")  # The service uses a header from there.
        if args.storage_source:
            shutil.copyfile(args.storage_source, service / "storage_svc.c")
        subprocess.run(["bash", service / "build_storage_initrd.sh", tmp / "STORAGE.CPO"], check=True,
                       stdout=subprocess.DEVNULL)
        build_initrd(tmp / "CRANOSBL.CPO")
        (tmp / "LINUX.CFG").write_text(CATALOG)
        subprocess.run(["cc", "-O2", HERE / "test_close_memory.c", "-o", tmp / "close_memory", "-lX11"], check=True)
        build_app_image(tmp / "docs.img", own_tools=False, programs=PROGRAMS, text=PROGRAM,
                        binaries=[tmp / "close_memory"])
        disk = tmp / "data.img"
        build_data_disk(tmp / "docs.img", disk, tmp / "root", args.app_kernel, args.storage_kernel)
        (tmp / "text").write_text(OLD)
        folders = ["letters", "homes", "notes", *(f"notes/{name}" for name in ("reader", "other", "pair"))]
        commands = [f"mkdir /{folder}" for folder in folders]
        commands += [f"write {tmp / 'text'} /letters/{name}" for name in (*FILES, "pair.txt")]
        (tmp / "film.bin").write_bytes(os.urandom(24 << 20))
        commands.append(f"write {tmp / 'film.bin'} /letters/film.bin")
        (tmp / "debugfs").write_text("\n".join(commands) + "\n")
        subprocess.run(["debugfs", "-w", "-f", tmp / "debugfs", f"{disk}?offset=1048576"], check=True,
                       capture_output=True)
        second = tmp / "second.img"
        (tmp / "in-place-fixed.txt").write_text(OLD)
        build_gpt_ext4_disk(str(tmp / "in-place-fixed.txt"), str(second), str(tmp / "root2"))
        esp = tmp / "esp.img"
        files = [(name, str(tmp / name)) for name in ("LINUX.CFG", "CRANOSBL.CPO", "STORAGE.CPO")]
        build_image(str(args.efi), str(esp), None, net_cfg=NET_CFG, extra_esp_files=files)

        def boot(name, exercise, volumes):
            try:
                probe(tmp, esp, model_disk=disk, volumes=volumes, memory_mib=8192, cpus=8,
                      exercise=lambda port: exercise(Person(CranosClient("127.0.0.1", port), tmp / "serial.log",
                                                            args.capture)))
            finally:
                shutil.copyfile(tmp / "serial.log", args.capture / f"{name}.log")

        if args.storage_source:
            return boot("old-service", old_service, [second])
        addresses = []
        boot("first", lambda t: (first_boot(t, addresses), kept_program(t)), [second])
        boot("missing", lambda t: next_boot(t, addresses, True), [])
        boot("again", lambda t: next_boot(t, addresses, False), [second])


if __name__ == "__main__":
    main()
