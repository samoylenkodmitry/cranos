#!/usr/bin/env python3
"""Compare the kinds of a home for a program, and read the speed of the stored containers from the log.

image     adds the measuring program to a copy of an installed image of Firefox.
prepare   runs on Linux. It makes the homes, the rows for LINUX.CFG, stage.sh and undo.sh in one folder.
          CranOS makes no home in an image file, and it accepts no such file with a hole.
run       CranOS runs with these files. It starts each program once and reads the numbers. About a minute.
log       only reads the log. The kernel keeps only the end of its log, so do this soon after a start.
emulator  makes the used profile and then does prepare and run on a test disk. The numbers of an emulator
          compare the kinds. They say nothing about a real drive.

A kind is a name and the options of its row, such as folder, image or gather=+option. The kind "image" has its
home in a file with an own ext4. Each other kind has its home in a folder. A later run with one more kind adds
its column to the same table. With --rounds the kinds take turns, and the table shows the middle of the rounds.
All homes are new and belong to this script.
"""
import argparse
import json
from pathlib import Path
import re
import secrets
import shutil
import statistics
import subprocess
import sys
import tempfile
import time

from day_steps import wait_for
from make_guest_volume import HEADER, create

HERE = Path(__file__).resolve().parent
NAME = "measure"
KINDS = ["folder", "image"]
# More names in the image, so a later kind needs no new image.
SPARE = ["folder", "image", "gather", "other"]
TESTS = {"files": 900, "page": 500, "rest": 64}  # The size of the home in MiB
LINES = {
    "small-make": "2000 files of 4 KiB, make", "small-make-saved": "2000 files of 4 KiB, make and save",
    "small-read": "2000 files of 4 KiB, read", "small-delete": "2000 files of 4 KiB, delete",
    "sqlite-delete": "SQLite, 500 transactions, journal", "sqlite-wal": "SQLite, 500 transactions, write-ahead log",
    "large-4k": "256 MiB in pieces of 4 KiB, saved", "large-32k": "256 MiB in pieces of 32 KiB, saved",
    "large-1m": "256 MiB in pieces of 1 MiB, saved",
    "page-asked": "Firefox asks for the first page", "page-shown": "Firefox shows the first page",
    "page-click": "from the click to the first page",
    "rest-service": "a minute at rest, file service, ms", "rest-sleeps": "a minute at rest, sleeps of the service",
    "rest-exits": "at rest, exits of the guest in a second",
    "tick-service": "a line each second, file service, ms", "tick-sleeps": "a line each second, sleeps",
    "tick-exits": "a line each second, exits in a second",
}


def commands(image, lines, tmp):
    """Change the files of an ext4 image."""
    said = subprocess.run(["debugfs", "-w", "-f", "-", image], input="\n".join(lines) + "\n", text=True, cwd=tmp,
                          capture_output=True, check=True)
    return said.stdout + said.stderr


def make_image(source, out, browser):
    with tempfile.TemporaryDirectory(dir=out.parent) as directory:
        tmp = Path(directory)
        subprocess.run(["cc", "-O2", "-Wall", "-Wextra", "-Werror", HERE / "home_speed.c", "-o", tmp / "home_speed"],
                       check=True)
        subprocess.run(["cp", "--sparse=always", source, out], check=True)
        lines = ["write home_speed /home_speed", "sif /home_speed mode 0100755"]
        for kind in SPARE:
            for test in TESTS:
                script = f"{test}-{kind}.sh"
                work = f"page /host/results/{test}-{kind}.txt {browser}" if test == "page" else \
                    f"{test} /host/results/{test}-{kind}.txt"
                (tmp / script).write_text(f'#!/bin/bash\ncd "$HOME"\nexec /mnt/home_speed {work}\n')
                lines += [f"write {script} /apps/{script}", f"sif /apps/{script} mode 0100755"]
        commands(out, lines, tmp)
        found = commands(out, [f"stat /apps/page-{SPARE[-1]}.sh", "stat /home_speed"], tmp)
        assert found.count("Type: regular") == 2, found


def kinds(words):
    """Return the options of the row for each kind."""
    found = {}
    for word in words or KINDS:
        name, _, options = word.partition("=")
        if name not in SPARE or options and not options.startswith("+"):
            sys.exit(f"A kind is one of {', '.join(SPARE)}, with row options such as other=+option")
        found[name] = options
    return found


def fill_profile(folder, profile):
    folder.mkdir(parents=True)
    if profile:
        subprocess.run(["tar", "-xf", profile, "-C", folder], check=True)


def make_homes(out, profile, chosen, data):
    """Make the homes and the rows. `data` is the folder /cranos of the volume in CranOS."""
    rows, homes = [], out / "homes"
    homes.mkdir(parents=True)
    for kind, options in chosen.items():
        for test, size in TESTS.items():
            name = f"{NAME}-{test}-{kind}"
            used = profile if test == "page" else None
            if kind == "image":
                home = volume(homes / f"{name}.img", size, used)
            else:
                fill_profile(homes / name, used)
                home = f"dir:{data}/homes/{name}"
            # Each round starts the program again, not its kept memory.
            rows.append(f"#keep-memory=off\n{NAME} {test}-{kind}+home={home}+mount=results={data}/{NAME}:rw{options} "
                        f"Measure {test} {kind}\n")
    (out / "rows.txt").write_text("".join(rows))
    return "".join(rows)


def volume(path, mib, profile):
    """Make a home in a file without a hole. Its folder "files" becomes the home of the program."""
    if not profile:
        return create(path, mib, allocate=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as directory:
        tmp = Path(directory)
        draft, tree = tmp / "draft.img", tmp / "tree"
        identifier = create(draft, mib)
        fill_profile(tree / "files", profile)
        subprocess.run(["mkfs.ext4", "-q", "-F", "-b", "4096", "-m", "0", "-d", tree, "-E",
                        f"offset={HEADER},lazy_itable_init=0,lazy_journal_init=0,nodiscard", draft,
                        str((mib << 20) // 4096)], check=True)
        subprocess.run(["cp", "--sparse=never", draft, path], check=True)
        path.chmod(0o600)
    return identifier


STAGE = """#!/bin/bash
# Run it as root under Linux. DATA is the folder /cranos of the volume, CONFIG is LINUX.CFG on the boot partition.
set -euo pipefail
cd "$(dirname "$0")"
data=${1:?folder /cranos of the volume} config=${2:?path of LINUX.CFG}
[[ ! -e LINUX.CFG.before ]] || { echo "stage.sh ran before. Run undo.sh first." >&2; exit 1; }
for name in homes/* measure.img; do
    [[ ! -e $data/$name ]] || { echo "$data/$name is there" >&2; exit 1; }
done
[[ ! -e $data/measure ]] || { echo "$data/measure is there" >&2; exit 1; }
cp "$config" LINUX.CFG.before
mkdir -p "$data/homes" "$data/measure"
cp -a --sparse=never homes/. "$data/homes/"
cp --sparse=never measure.img "$data/measure.img"
chown 1000:1000 "$data/measure"
cat LINUX.CFG.before rows.txt >"$config"
sync
"""
UNDO = """#!/bin/bash
# Run it as root under Linux. It takes away only what stage.sh made.
set -euo pipefail
cd "$(dirname "$0")"
data=${1:?folder /cranos of the volume} config=${2:?path of LINUX.CFG}
[[ -e LINUX.CFG.before ]] || { echo "stage.sh did not run" >&2; exit 1; }
# CranOS can have changed other rows since then.
awk '/^#keep-memory=off$/ {held = $0 "\\n"; next} !/^measure / {printf "%s", held; print} {held = ""}' \\
    "$config" >LINUX.CFG.after
cp LINUX.CFG.after "$config"
mkdir removed
for name in homes/*; do mv "$data/$name" removed/; done
mv "$data/measure.img" removed/
mv "$data/measure" removed/results
mv LINUX.CFG.before LINUX.CFG.old
sync
echo "The test homes are in $PWD/removed."
"""


def prepare(args):
    args.out.mkdir(parents=True)
    make_homes(args.out, args.profile, kinds(args.kind), args.data)
    shutil.copyfile(args.image, args.out / f"{NAME}.img")
    for name, text in (("stage.sh", STAGE), ("undo.sh", UNDO)):
        (args.out / name).write_text(text)
    print(f"{args.out} has the files. A person runs stage.sh as root, and undo.sh after the measurement.")


def speeds(text):
    """Return a row for each memory that CranOS read from the disk or saved."""
    found = []
    for line in text.splitlines():
        match = re.search(r"\[vm-snapshot-store\] (prefetched|persisted|loaded) '([^']+)' \((\d+) MiB.* in (\d+) (ms|us)",
                          line)
        if match:
            what, name, size, spent, unit = match.groups()
            ms = int(spent) / (1 if unit == "ms" else 1000)
            found.append({"what": what, "name": name.split("~")[0], "MiB": int(size), "ms": round(ms),
                          "MiB/s": round(int(size) * 1000 / ms) if ms else None})
    return found


def show_speeds(rows):
    for row in rows:
        print(f"  {row['what']:<10} {row['MiB']:>5} MiB in {row['ms']:>6} ms, {row['MiB/s']} MiB/s  {row['name']}")
    if not rows:
        print("  not run: the log has no line about a stored container. The kernel keeps only the end of its log.")


def measure(person, test, kind, data):
    """Start one program and return its numbers. It writes them into a mounted folder."""
    d, name = person.d, f"{test}-{kind}"
    entry = next((e for e in person.catalog() if (e["image"], e["program"]) == (NAME, name)), None)
    assert entry, f"LINUX.CFG has no row for {name}"
    known, place = person.sessions(), f"{data}/{NAME}/{name}.txt"
    d.post("/storage/vfs", {"action": "unlink", "path": place})
    before = requests(d)
    person.launcher(entry["label"], f"launcher:container:{person.index(entry)}")
    clicked = time.monotonic()

    last, exits = {}, {}

    def ended():
        last.update(d.post("/storage/vfs", {"action": "read", "path": place}))
        for word in ("rest-begin", "rest-sleeps", "tick-begin", "tick-sleeps"):
            if last["ok"] and f"\n{word} " in last["text"] and word not in exits:
                exits[word] = time.monotonic(), guest_exits(d)
        return last["text"] if last["ok"] and "\nend " in last["text"] else None

    try:
        try:
            text = wait_for("result of the program", ended, 240, 0.1)
        except AssertionError:
            person.steps.note(f"the result so far: {last}")
            person.steps.picture(f"{name} after 240 s")
            raise
        spent = time.monotonic() - clicked
        # A request of this script itself is in the numbers too. It reads the result ten times in a second.
        made = {op: count - before.get(op, 0) for op, count in requests(d).items() if count > before.get(op, 0)}
        person.steps.note(f"requests: {made}")
        rows = [line.split(" ", 1) for line in text.splitlines()]
        for word, rest in rows:
            if word == "note":
                person.steps.note(rest)
        assert ["end", "ok"] in rows, text
        if test == "page":
            person.steps.picture(name)
    finally:
        for surface in person.sessions() - known:
            d.post("/desktop", {"action": "close", "app": "guest", "surface_id": surface})
        wait_for("end of the program", lambda: person.sessions() <= known, 60)
    numbers = {word: float(rest) for word, rest in rows if word in LINES}
    for part in ("rest", "tick") if test == "rest" else ():
        (begin, first), (end, final) = exits[f"{part}-begin"], exits[f"{part}-sleeps"]
        numbers[f"{part}-exits"] = round((final - first) / (end - begin))
    return numbers | ({"page-click": round(spent, 2)} if test == "page" else {})


def guest_exits(d):
    """Return how often the guests gave their processors to CranOS so far. The storage service has its own count."""
    others = "halt_poll_hit", "ipi_skipped", "halt_wake"
    return sum(count for name, count in d.get("/vm/status")["smp_exits"].items() if name not in others)


def requests(d):
    """Return the number of file requests to the storage service so far, or nothing for an older CranOS."""
    return d.get("/storage/service").get("file_requests") or {}


def table(results):
    names = list(results["kinds"])
    lines = [f"{'seconds':<44}" + "".join(f"{name:>10}" for name in names)]
    for key, label in LINES.items():
        rounds = [results["kinds"][name].get(key) for name in names]
        cells = [None if found is None else round(statistics.median(found), 3) for found in rounds]
        if any(cell is not None for cell in cells):
            lines.append(f"{label:<44}" + "".join(f"{'-' if cell is None else cell:>10}" for cell in cells))
    lines += [f"not tested: a home of the kind {name}" for name in SPARE[:3] if name not in names]
    return "\n".join(lines)


def run(person, args, chosen, data):
    saved = args.folder / "homes.json"
    results = json.loads(saved.read_text()) if saved.exists() else {"kinds": {}}
    results["stores"] = speeds(person.steps.log_text())  # The log loses its first lines later.
    for test in args.test or ("files", "page"):
        for turn in range(args.rounds):
            for kind in chosen:
                with person.steps(f"{test}-{kind}-{turn + 1}"):
                    numbers = measure(person, test, kind, data)
                    person.steps.note(numbers)
                    for key, number in numbers.items():
                        results["kinds"].setdefault(kind, {}).setdefault(key, []).append(number)
    results["stores"] += [row for row in speeds(person.steps.log_text()) if row not in results["stores"]]
    saved.write_text(json.dumps(results, indent=1) + "\n")
    print(table(results))
    show_speeds(results["stores"])
    return person.steps


def connect(args):
    from check_hardware_day import SafeClient
    from test_work_day_boot import Person
    person = Person(args.port, args, args.folder, None, args.token)
    person.d.client = SafeClient(args.host, args.port, args.token)
    return person


def test_disk(tmp, args, homes):
    """Return a test disk with the image and the homes."""
    from test_pooled_vfs_boot import build_data_disk
    from test_shared_partition_boot import fill
    extra = tmp / "extra/cranos"
    (extra / "homes").mkdir(parents=True)
    (extra / NAME).mkdir()
    volumes = []
    for home in homes.iterdir():
        if home.is_dir():
            subprocess.run(["cp", "-a", home, extra / "homes"], check=True)
            continue
        volumes.append(home)
        # mkfs.ext4 makes a hole for each block of zeros. CranOS accepts no home with a hole.
        with (extra / "homes" / home.name).open("wb") as file:
            for _ in range(home.stat().st_size // HEADER):
                file.write(b"\xff" * HEADER)
    disk = tmp / "data.img"
    build_data_disk(args.image, disk, tmp / "root", args.app_kernel, args.storage_kernel, tmp / "extra")
    for home in volumes:
        fill(disk, f"cranos/homes/{home.name}", home)
    return disk


def boot(tmp, args, disk, rows, exercise):
    from make_usb_image import build_image
    from test_pooled_vfs_boot import NET_CFG
    from test_task_boot import probe
    from test_work_day_boot import Person
    (tmp / "LINUX.CFG").write_text(rows)
    token = secrets.token_hex(32)
    build_image(str(args.efi), str(tmp / "esp.img"), None, token=token, no_vnc=True, net_cfg=NET_CFG, extra_esp_files=[
        ("LINUX.CFG", str(tmp / "LINUX.CFG")), ("CRANOSBL.CPO", str(args.initrd)),
        ("STORAGE.CPO", str(args.storage_initrd))])

    def work(port):
        person = Person(port, args, args.folder, tmp / "serial.log", token)
        person.d.client.post_json("/storage/service/start", {}, timeout=60)
        wait_for("storage service", lambda: person.d.get("/storage/service")["state"] == "ready", 90)
        return exercise(person)

    try:
        return probe(tmp, tmp / "esp.img", model_disk=disk, memory_mib=args.memory, cpus=8, console_token=token,
                     no_vnc=True, exercise=work)
    finally:
        shutil.copyfile(tmp / "serial.log", args.folder / "serial.log")


def used_profile(args, out):
    """Start the browser once with a new home, use it for a moment and keep its home."""
    from test_shared_partition_boot import START
    with tempfile.TemporaryDirectory(prefix="cranos-profile-", dir=args.work) as directory:
        tmp = Path(directory)
        (tmp / "homes" / f"{NAME}-page-folder").mkdir(parents=True)
        disk = test_disk(tmp, args, tmp / "homes")
        rows = (f"{NAME} page-folder+home=dir:/vol0/cranos/homes/{NAME}-page-folder"
                f"+mount=results=/vol0/cranos/{NAME}:rw First\n")

        def first(person):
            with person.steps("first start of the browser"):
                measure(person, "page", "folder", "/vol0/cranos")
            assert not person.steps.failed(), "the browser made no profile"
            # The end of the emulator is a power cut for the disk.
            person.d.client.post_json("/storage/service/stop", {}, timeout=60)
            wait_for("end of the storage service", lambda: person.d.get("/storage/service")["state"] == "stopped", 60)

        boot(tmp, args, disk, rows, first)
        subprocess.run(["debugfs", "-R", f"rdump /cranos/homes/{NAME}-page-folder {tmp}", f"{disk}?offset={START}"],
                       check=True, capture_output=True)
        home = tmp / f"{NAME}-page-folder"
        assert any(home.rglob("places.sqlite")), "the first start left no profile"
        # Links to the mounted folder and locks of the first start stay out.
        shutil.rmtree(home / "Host", ignore_errors=True)
        for lock in [*home.rglob("lock"), *home.rglob(".parentlock")]:
            lock.unlink()
        subprocess.run(["tar", "--owner=1000", "--group=1000", "-cf", out, "-C", home, "."], check=True)


def emulator(args):
    chosen = kinds(args.kind)
    profile = args.profile or args.folder / "profile.tar"
    if not profile.exists():
        used_profile(args, profile)
    with tempfile.TemporaryDirectory(prefix="cranos-homes-", dir=args.work) as directory:
        tmp = Path(directory)
        rows = make_homes(tmp / "set", profile, chosen, "/vol0/cranos")
        disk = test_disk(tmp, args, tmp / "set/homes")
        return boot(tmp, args, disk, rows, lambda person: run(person, args, chosen, "/vol0/cranos"))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parts = parser.add_subparsers(dest="part", required=True)
    image = parts.add_parser("image")
    image.add_argument("source", type=Path)
    image.add_argument("out", type=Path)
    image.add_argument("--browser", default="/usr/lib/firefox/firefox")
    linux = parts.add_parser("prepare")
    linux.add_argument("--out", type=Path, required=True, help="a new folder")
    linux.add_argument("--data", default="/vol0/cranos", help="folder of CranOS on the volume, as CranOS names it")
    machine, only_log, qemu = parts.add_parser("run"), parts.add_parser("log"), parts.add_parser("emulator")
    for part in (machine, only_log):
        part.add_argument("--host", required=True)
        part.add_argument("--port", type=int, default=8080)
        part.add_argument("--token")
    machine.add_argument("--data", default="/vol0/cranos")
    for option in ("efi", "app-kernel", "storage-kernel", "initrd", "storage-initrd", "work"):
        qemu.add_argument("--" + option, type=Path, required=True)
    for part in (linux, qemu):
        part.add_argument("--image", type=Path, required=True, help="measure.img from the part image")
        part.add_argument("--profile", type=Path, required=part is linux, help="the used home from the part emulator")
    for part in (linux, machine, qemu):
        part.add_argument("--kind", action="append", metavar="NAME[=OPTIONS]", help="the default is folder and image")
        part.add_argument("--test", action="append", choices=tuple(TESTS), help="the default is files and page")
        part.add_argument("--rounds", type=int, default=1, help="the kinds take turns so many times")
    qemu.add_argument("--memory", type=int, default=16384, help="MiB")
    for part in (machine, only_log, qemu):
        part.add_argument("--folder", type=Path, required=True, help="for the numbers and the pictures")
    args = parser.parse_args()
    if args.part == "image":
        return make_image(args.source.resolve(strict=True), args.out.resolve(), args.browser)
    if args.part == "prepare":
        return prepare(args)
    args.folder.mkdir(parents=True, exist_ok=True)
    if args.part == "log":
        return show_speeds(speeds(connect(args).steps.log_text()))
    steps = emulator(args) if args.part == "emulator" else run(connect(args), args, kinds(args.kind), args.data)
    sys.exit(bool(steps.failed()))


if __name__ == "__main__":
    main()
