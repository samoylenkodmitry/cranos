#!/usr/bin/env python3
"""Check one start of CranOS on a real machine. The script never restarts the machine.

prepare        The machine runs Linux. The script looks for foreign work, copies the new files into its own
               folder and writes stage.sh and restore.sh there. A person runs stage.sh with sudo. It saves
               each old file before it replaces it.
check          A person started CranOS. The script installs its test programs, uses them and measures.
               A container from the kept memory of an older CranOS holds its older tools. Before a check of
               the keyboard or of a click in a shared container a person quits each program of it once.
after-restart  A person restarted CranOS, or turned the computer off and on. The script starts the programs
               again and names the source of each container.
restore        The machine runs Linux again. The script adds the created containers to restore.sh. A person
               runs it. It puts the old files back and moves the test containers into the backup folder.

The script creates only containers that did not exist. It opens a program of the owner only when an
--installed names it, and types nothing into it. All pictures, numbers and names go into --folder.
Keep this folder out of the repository. The token comes from the variable CRANOS_TOKEN.
"""
import argparse
import json
import math
import os
from pathlib import Path
import re
import shlex
import subprocess
import sys
import time

from cranos_ctl import CranosClient
from day_steps import NO_ANSWER, NotRun, Picture, wait_for
from test_work_day_boot import Person, container_source, waiting

HERE = Path(__file__).resolve().parent
FRESH = 12 * 3600
# The page of the sound test. A person can type it into the address field of any browser.
TONE = ("data:text/html,<title>Tone</title><body style=background:teal onpointerdown=\"a=new AudioContext;"
        "g=new GainNode(a,{gain:.05});o=new OscillatorNode(a,{frequency:%d});o.connect(g).connect(a.destination);"
        "o.start();document.body.style.background='green'\">")
# The size of a piece and the number of pieces.
PIECES = [("4K", 65536), ("32K", 8192), ("1M", 256)]
SAVES = ("cd; export LC_ALL=C; rm -f speed.txt; " + " ".join(
    f"dd if=/dev/zero of=large bs={size} count={count} 2>>speed.txt;" for size, count in PIECES)
    + " rm large; echo end >>speed.txt")
# The title of the window repeats the text, so the script can read it after a new start.
FIELD = ("data:text/html,<title>empty</title><textarea autofocus style=width:90%25;height:90%25 "
         "oninput=\"document.title=this.value\">")
WORDS = "text that nobody saved"
BY_HAND = [
    "Sound in the speakers, in the headset and in both. Change the output during a sound.",
    "A gap or a click in the sound of two programs while a file is saved.",
    "Touchpad: move, tap, tap with two fingers, scroll with two fingers, drag.",
    "USB mouse: wheel in Files and in a browser, and the wheel after a restart.",
    "Fan noise during the sound test and in a quiet desktop.",
    "The lid, the brightness keys and the volume keys.",
]

# Runs on the Linux side. It only reads.
LOOK = r"""
import hashlib, json, os, re, shutil, sys, time
want = json.loads(sys.argv[1])
def cpu():
    return [int(v) for v in open("/proc/stat").readline().split()[1:9]]
def tasks():
    found = {}
    for pid in filter(str.isdigit, os.listdir("/proc")):
        try:
            text = open(f"/proc/{pid}/stat").read()
            line = open(f"/proc/{pid}/cmdline", "rb").read().replace(b"\0", b" ").decode(errors="replace")
        except OSError:
            continue
        tail = text.rpartition(")")[2].split()
        found[pid] = (int(tail[11]) + int(tail[12]), text[text.find("(") + 1:text.rfind(")")], line)
    return found
first, before, at = cpu(), tasks(), time.monotonic()
time.sleep(want["seconds"])
second, after, spent = cpu(), tasks(), time.monotonic() - at
total = sum(second) - sum(first)
idle = second[3] + second[4] - first[3] - first[4]
tick = os.sysconf("SC_CLK_TCK")
own = {str(os.getpid()), str(os.getppid())}
busy = sorted(((round(100 * (now[0] - before[pid][0]) / tick / spent), now[1]) for pid, now in after.items()
               if pid in before and pid not in own), reverse=True)
matches = [now[1] for pid, now in after.items() if pid not in own
           for pattern in want["patterns"] if re.search(pattern, now[2] or now[1], re.I)]
def digest(path):
    try:
        with open(path, "rb") as file:
            return hashlib.file_digest(file, "sha256").hexdigest()
    except OSError as error:
        return type(error).__name__
print(json.dumps({
    "used_percent": round(100 * (total - idle) / max(1, total)),
    "busy": [item for item in busy if item[0] >= 50][:8], "matches": sorted(set(matches)),
    "digests": {path: digest(path) for path in want["files"]},
    "sizes": {path: os.path.getsize(path) for path in want["files"] if os.path.exists(path)},
    "free_mib": {path: shutil.disk_usage(path).free >> 20 for path in want["folders"] if os.path.isdir(path)},
    "home": os.path.expanduser("~")}))
"""

# The first half saves the old files. WORK_DAY_ROOT is only for the test of the script.
STAGE = r"""#!/bin/bash
# Saves each old file, checks each new one and then replaces it. Run it with sudo.
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
root=${WORK_DAY_ROOT:-}
backup=$root@BACKUP@
if (($(date +%s) > @UNTIL@)); then
    echo "The check of the machine is older than one hour. Run prepare again." >&2
    exit 1
fi
mkdir -p "$backup"
chmod 700 "$backup"
keep() {
    [[ ! -e $root$2 || -e $backup/$1 ]] || cp -p "$root$2" "$backup/$1"
}
put() {
    local new=$here/$1 target=$root$2 hash=$3 saved=$backup/$1
    echo "$hash  $new" | sha256sum -c --quiet
    # A second run must not save the new file as the old one.
    if [[ ! -e $saved && ! -e $saved.absent ]]; then
        if [[ -e $target ]]; then
            cp -p "$target" "$saved.part"
            cmp "$target" "$saved.part"
            mv "$saved.part" "$saved"
        else
            : >"$saved.absent"
        fi
        sync
    fi
    if (($(df -Pk "$(dirname "$target")" | awk 'NR == 2 { print $4 }') < $(wc -c <"$new") / 1024 + 16384)); then
        echo "no space for $2" >&2
        return 1
    fi
    cp "$new" "$target.work-day"
    echo "$hash  $target.work-day" | sha256sum -c --quiet
    # A FAT partition refuses both calls. The files there all have the same owner.
    [[ ! -e $target ]] || chown --reference="$target" "$target.work-day" 2>/dev/null || true
    [[ ! -e $target ]] || chmod --reference="$target" "$target.work-day" 2>/dev/null || true
    mv "$target.work-day" "$target"
    sync
    echo "installed $2"
}
"""
RESTORE = r"""#!/bin/bash
# Puts the old files back. Moves the containers of the test into the backup folder. Run it with sudo.
set -euo pipefail
root=${WORK_DAY_ROOT:-}
backup=$root@BACKUP@
back() {
    local saved=$backup/$1 target=$root$2
    if [[ -e $saved ]]; then
        cp "$saved" "$target.work-day"
        cmp "$saved" "$target.work-day"
        chown --reference="$saved" "$target.work-day" 2>/dev/null || true
        chmod --reference="$saved" "$target.work-day" 2>/dev/null || true
        mv "$target.work-day" "$target"
        sync
        echo "restored $2"
    elif [[ -e $saved.absent && -e $target ]]; then
        mv "$target" "$backup/$1.used"
        echo "moved $2 into the backup folder"
    fi
}
# Removes the rows of one image from the catalog. Every other row stays as it is. The line
# #group-home belongs to the row after it. Alone it would make the catalog invalid.
row() {
    local catalog=$root$1
    [[ -e $backup/LINUX.CFG.after ]] || cp -p "$catalog" "$backup/LINUX.CFG.after"
    awk -v image="$2" '
        $1 == "#group-home" { held = held $0 "\n"; next }
        $1 != image { printf "%s%s\n", held, $0 }
        { held = "" }' "$catalog" >"$backup/LINUX.CFG.new"
    [[ -s $backup/LINUX.CFG.new ]] || { echo "the new catalog is empty" >&2; return 1; }
    cp "$backup/LINUX.CFG.new" "$catalog.work-day"
    mv "$catalog.work-day" "$catalog"
    echo "removed the rows of $2"
}
aside() {
    local target=$root$1
    [[ -e $target ]] || return 0
    [[ ! -e $backup/$2 ]] || { echo "$backup/$2 exists" >&2; return 1; }
    mv "$target" "$backup/$2"
    echo "moved $1 into the backup folder"
}
"""
TARGETS = {"efi": "cranos.efi", "storage": "STORAGE.CPO", "initrd": "CRANOSBL.CPO"}
IMAGES = {"builder": "pkgbuilder.img"}


class State:
    """What the phases know about each other. The file stays on the machine that runs the script."""

    def __init__(self, folder):
        self.path = folder / "state.json"
        self.data = json.loads(self.path.read_text()) if self.path.exists() else {}

    def __getitem__(self, key):
        return self.data.get(key)

    def save(self, **values):
        self.data.update(values)
        self.path.write_text(json.dumps(self.data, indent=1) + "\n")


class SafeClient(CranosClient):
    """Sends only the requests that this script needs. None of them restarts the machine."""

    ALLOWED = ("/input", "/desktop", "/audio", "/storage/vfs", "/storage/service/start")

    def post_json(self, path, obj, timeout=30):
        if path not in self.ALLOWED or obj.get("type") == "reboot":
            raise AssertionError(f"this script must not send {path}")
        return super().post_json(path, obj, timeout)

    def delete(self, path, timeout=20):
        raise AssertionError(f"this script must not delete {path}")


def ssh(host, command, text=None):
    done = subprocess.run(["ssh", "-o", "BatchMode=yes", host, command], input=text, text=True, capture_output=True)
    if done.returncode:
        sys.exit(f"{host}: {done.stderr.strip()[:400]}")
    return done.stdout


def size_of(host, source):
    if ":" in str(source):
        return int(ssh(host, quoted("stat", "-c", "%s", str(source).partition(":")[2])))
    return Path(source).stat().st_size


def quoted(*words):
    return " ".join(shlex.quote(str(word)) for word in words)


def prepare(args, state):
    if not args.confirmed_by:
        sys.exit("Nobody confirmed this start. Ask the owner, then name the person with --confirmed-by.")
    if not args.busy and not args.no_jobs:
        sys.exit("Name each program that this start must not stop with --busy. A program that waits or uses the "
                 "graphics card shows no load. When the owner has none, add --no-jobs.")
    new = {}
    for names, base in ((TARGETS, args.esp), (IMAGES, args.data)):
        new |= {name: (getattr(args, kind), f"{base}/{name}") for kind, name in names.items() if getattr(args, kind)}
    want = {"seconds": 5, "patterns": args.busy, "files": [target for _, target in new.values()],
            "folders": [args.data, args.esp]}
    seen = json.loads(ssh(args.ssh, f"python3 -I - {shlex.quote(json.dumps(want))}", LOOK))
    print(f"the machine uses {seen['used_percent']} % of its processors, free MiB: {seen['free_mib']}")
    if seen["matches"]:
        sys.exit(f"Stop: a program that you named runs: {', '.join(seen['matches'])}. Ask the owner.")
    if seen["busy"] or seen["used_percent"] > 10:
        sys.exit(f"Stop: foreign work uses {seen['used_percent']} % of the machine. "
                 f"The largest programs (percent of one processor, name): {seen['busy']}. Ask the owner.")
    for base in (args.data, args.esp):
        # A partition holds the new file beside the old one for a moment.
        sizes = [size_of(args.ssh, source) for source, target in new.values() if target.startswith(base + "/")]
        wanted = 64 + (max(sizes, default=0) + (sum(seen["sizes"].values()) if base == args.data else 0) >> 20)
        # Only root can read some boot partitions. stage.sh checks the space again.
        if seen["free_mib"].get(base, wanted) < wanted:
            sys.exit(f"Stop: {base} needs {wanted} MiB of free space.")
    folder = f"{seen['home']}/{args.remote}"
    ssh(args.ssh, quoted("mkdir", "-p", folder))
    # Each run has its own backup. An older one can hold files that are not the last ones any more.
    backup = f"{args.backup}/{time.strftime('%Y%m%d-%H%M%S')}"
    stage = STAGE.replace("@BACKUP@", backup).replace("@UNTIL@", str(int(time.time()) + 3600))
    stage += quoted("keep", "LINUX.CFG", f"{args.esp}/LINUX.CFG") + "\n"
    restore = RESTORE.replace("@BACKUP@", backup)
    for name, (source, target) in new.items():
        if ":" in str(source):
            # The file is on the machine already.
            ssh(args.ssh, quoted("cp", str(source).partition(":")[2], f"{folder}/{name}"))
        else:
            subprocess.run(["scp", "-q", source, f"{args.ssh}:{folder}/{name}"], check=True)
        digest = ssh(args.ssh, quoted("sha256sum", f"{folder}/{name}")).split()[0]
        stage += quoted("put", name, target, digest) + "\n"
        restore += quoted("back", name, target) + "\n"
        print(f"{name}: {digest[:16]}, before: {seen['digests'][target][:16]}")
    for name, text in (("stage.sh", stage), ("restore.sh", restore)):
        ssh(args.ssh, f"cat > {shlex.quote(f'{folder}/{name}')}", text)
    state.save(prepared=time.time(), confirmed_by=args.confirmed_by, folder=folder, restore=restore, host=args.ssh,
               created=[], proof=None, backup=backup)
    print(f"\nNow a person runs on {args.ssh}:\n  sudo bash {folder}/stage.sh\n"
          "and starts CranOS after the usual checks. "
          "Then: check_hardware_day.py check")


def restore(args, state):
    if not state["folder"]:
        sys.exit("There is no result of prepare in this folder.")
    text = state["restore"]
    roots = dict(pair.split("=", 1) for pair in args.volume)
    for item in state["created"]:
        image = item["image"]
        text += quoted("row", f"{args.esp}/LINUX.CFG", image) + "\n"
        for number, home in enumerate(sorted({home for home in item["homes"] if home})):
            volume, _, below = home.strip("/").partition("/")
            if volume not in roots:
                sys.exit(f"Name the Linux folder of {volume} with --volume {volume}=/folder")
            base = roots[volume].rstrip("/")
            text += quoted("aside", f"{base}/{below}", f"{image}.home{number}") + "\n"
            text += quoted("aside", f"{base}/cranos/images/{image}.img", f"{image}.img") + "\n"
    ssh(state["host"], f"cat > {shlex.quote(state['folder'] + '/restore.sh')}", text)
    print(f"Now a person runs on {state['host']}:\n  sudo bash {state['folder']}/restore.sh\n"
          f"The backup folder is {state['backup']}. The script deletes nothing.")


class Machine(Person):
    """A person at the real machine. Windows of Linux programs are windows of the desktop there."""

    def __init__(self, args, state, phase):
        super().__init__(args.port, args, args.folder / phase, None, args.token)
        self.d.client = SafeClient(args.host, args.port, args.token)
        self.state = state
        self.mine = set()

    def restart(self):
        raise AssertionError("only a person restarts this machine")

    def windows(self):
        return {w["host_id"]: w for w in self.d.get("/vm/window").get("v2_windows", [])}

    def open(self, entry, temporary=False):
        """Start a program. Return its surface and its first window. The window can be None."""
        mark, known, began = self.steps.log_text()[-300:], set(self.windows()), time.monotonic()
        if temporary:
            sessions = self.sessions()
            self.d.press(tag="dock:launcher")
            self.d.control(tag="launcher:search")
            self.text(entry["label"])
            row = self.d.control(tag=f"launcher:container:{self.index(entry)}", clickable=True)
            x, y = self.d.center(row)
            self.d.post("/input", dict(type="mouse", action="click", button=1, x=x, y=y))
            self.d.press(tag="item:temporary")
            surface = wait_for("second session", lambda: next(iter(self.sessions() - sessions), None), 30)
            wait_for("its window", lambda: set(self.windows()) - known, 90)
            time.sleep(6)
        else:
            sessions = self.sessions()
            self.said = []
            self.launcher(entry["label"], f"launcher:container:{self.index(entry)}")

            def drawn():
                self.message()
                fresh = self.sessions() - sessions
                shown = [w for host, w in self.windows().items() if host not in known and w["commit_seq"]]
                state = self.d.get("/vm/window")
                return next(iter(fresh)) if fresh and (shown or state["presented"]) else None

            surface = wait_for(f"picture of {entry['label']}", drawn, 120, 0.2)
            self.start_log = self.log_after(mark)  # From the click to the first picture.
            self.steps.number(f"start of {entry['label']}", round(time.monotonic() - began, 1), "s")
            time.sleep(6)
            self.steps.picture(entry["label"])
        self.mine.add(surface)
        fresh = sorted(set(self.windows()) - known)
        self.steps.note(f"{len(fresh)} windows after {time.monotonic() - began:.1f} s")
        return surface, fresh[0] if fresh else None

    def add(self, package):
        """Install another package into the container of this test."""
        made = self.state["created"][-1]
        entry = self.install(package, into=made["label"])
        assert entry["image"] == made["image"], entry
        made = {**made, "programs": [*made["programs"], entry["program"]], "homes": [*made["homes"], entry["home_dir"]]}
        self.state.save(created=[*self.state["created"][:-1], made])
        return entry

    def finish(self, surface):
        if surface in self.sessions():
            self.d.post("/desktop", {"action": "close", "app": "guest", "surface_id": surface})
            wait_for("end of the program", lambda: surface not in self.sessions(), 60)
        self.mine.discard(surface)

    def finish_all(self):
        for surface in list(self.mine):
            try:
                self.finish(surface)
            except (AssertionError, *NO_ANSWER) as error:
                print(f"    a test program stays open: {error}", flush=True)

    def view(self, host):
        return self.d.control(window_id=host, tag="guest:view", reachable=True)

    def front(self, host):
        if not self.windows()[host]["focused"]:
            self.d.press(tag=f"dock:window:{host}")
            wait_for("window in front", lambda: self.windows()[host]["focused"], 10)

    def address(self, host, text):
        """Type into the address field of a browser."""
        self.front(host)
        self.key("l", ctrl=True)
        time.sleep(0.5)
        self.text(text)
        self.key("Enter")
        time.sleep(3)

    def log_after(self, mark):
        """Return the log after `mark`, the end of an earlier log. The kernel forgets its first lines."""
        return self.steps.log_text().rpartition(mark)[2]

    def close_container(self, surface):
        """Close the container from the menu bar. Return the log of the close."""
        mark = self.steps.log_text()[-300:]
        self.d.post("/desktop", dict(action="focus", app="guest", surface_id=surface))
        self.d.press(tag="bar:app")
        self.d.press(tag="menu:close-container")
        try:
            wait_for("end of the program", lambda: surface not in self.sessions(), 30)
            self.mine.discard(surface)
            time.sleep(5)  # The line about the memory comes after the end of the window.
        except AssertionError:
            self.steps.note("the program is still open 30 s after Close Container")
        text = self.log_after(mark)
        for line in text.splitlines():
            if "[snap-abort]" in line:
                self.steps.note(line)
        return text

    def kept(self, entry):
        name = f"app:{entry['image']}/{entry['program']}"
        return any(s["name"].partition("~")[0] == name for s in self.d.get("/vm/snapshots")["snapshots"])

    def entry(self, image, program):
        return next(e for e in self.catalog() if (e["image"], e["program"]) == (image, program))


def health(m):
    value = m.d.get("/health")
    return {key: value.get(key) for key in ("cpu_c", "gpu_c", "cpu_mhz", "cpu_w", "fan_cpu_pct", "fan_gpu_pct", "thermal_tier")}


def start_of_day(m):
    steps, d = m.steps, m.d
    with steps("version and age of this start"):
        state = d.get("/health")
        slots = d.get("/boot/slots")
        steps.note(f"{state['os']}, up for {state['uptime_s']} s, slot {slots.get('active_slot')}")
        steps.note(f"kernel: {slots}")
        steps.number("uptime", state["uptime_s"], "s")
    with steps("start time"):
        found = re.findall(r"\[BOOT_US\] (.*)", steps.log_text())
        if not found:
            raise NotRun("the kernel keeps only the end of its log. Run the check soon after the start")
        times = {key: int(value) for key, value in re.findall(r"(\w+)=(\d+)", found[-1])}
        for name in ("frame", "usb", "network", "ready"):
            if name in times:
                steps.number(f"start until {name}", round(times[name] / 1000), "ms")
    with steps("clock"):
        state = d.get("/health")
        if "clock" not in state:
            raise NotRun("this version gives no numbers of its clock")
        if state["uptime_s"] < 6:
            time.sleep(6 - state["uptime_s"])
            state = d.get("/health")
        clock = state["clock"]
        steps.note(", ".join(f"{key} {clock[key]}" for key in ("state", "source", "first_hz", "hz", "first_error_ppm")))

        def both():
            # The answer that took the shortest time gives the best pair of the two clocks.
            pairs = []
            for _ in range(10):
                start = time.monotonic()
                there = d.get("/health")["clock"]["now_ns"] / 1e9
                pairs.append((time.monotonic() - start, start, there))
            wait, start, there = min(pairs)
            return start + wait / 2, there, wait
        here, there, wait = both()
        time.sleep(20)
        later, then, last = both()
        error = ((then - there) / (later - here) - 1) * 1e6
        steps.number("error against the clock of this computer", round(error), "ppm")
        steps.note(f"the error of this measurement is at most {(wait + last) / 2 / (later - here) * 1e6:.0f} ppm")
        assert clock["state"] == "corrected", f"the state of the clock is {clock['state']}"
    with steps("temperature and fans at rest"):
        steps.numbers["rest"] = health(m)
        steps.note(steps.numbers["rest"])
        assert steps.numbers["rest"]["cpu_c"] and steps.numbers["rest"]["cpu_c"] < 95
    with steps("Wi-Fi"):
        state = d.get("/wifi/status")
        # The names of the networks are private. They stay out of the notes.
        shown = ("state", "connected", "rssi_dbm", "channel", "last_error")
        steps.note({key: state[key] for key in shown if key in state})
        waits = []
        for _ in range(100):
            at = time.monotonic()
            d.client.get("/health", timeout=20)
            waits.append((time.monotonic() - at) * 1000)
        waits.sort()
        steps.number("answer time, middle", round(waits[50], 1), "ms")
        steps.number("answer time, slowest of 100", round(waits[-1], 1), "ms")
        at = time.monotonic()
        size = len(d.client.get("/bench.bin?mb=8", timeout=60)[0])
        steps.number("network speed", round(size * 8 / 1e6 / (time.monotonic() - at), 1), "Mbit/s")
    with steps("touchpad is ready"):
        lines = [line for line in steps.log_text().splitlines() if "[i2c-hid]" in line]
        if not lines:
            raise NotRun("the kernel keeps only the end of its log. Run the check soon after the start")
        steps.note("; ".join(lines[-4:]))
        assert any("ready" in line or "usable input" in line for line in lines), "the touchpad did not start"
    with steps("shadow of a window"):
        shadow(m)


def shadow(m):
    """Compare the wallpaper beside a window with the same place without the window."""
    d = m.d
    layout = d.get("/desktop")
    if any(w["app"] == "files" and w["open"] for w in layout["windows"]):
        raise NotRun("Files is open. The step moves only its own window")
    bare = Picture(d.client.get("/screen.bmp?scale=1", timeout=45)[0])
    d.post("/desktop", dict(action="open", app="files", x=300, y=160, w=900, h=520))
    time.sleep(1.5)
    title = d.control(tag="window:title", owner="desktop:files")
    m.steps.picture("window")
    with_window = Picture(d.client.get("/screen.bmp?scale=1", timeout=45)[0])
    d.post("/desktop", dict(action="close", app="files"))
    left = min(round(c["x"]) for c in d.controls(owner="desktop:files")) if d.controls(owner="desktop:files") else 300
    y = round(title["y"]) + 260
    # The shadow gets weaker with the distance. Take the mean of a part of the edge.
    def darker(gap):
        pairs = [(sum(bare.pixel(left - gap, y + i)), sum(with_window.pixel(left - gap, y + i))) for i in range(40)]
        return sum(a - b for a, b in pairs) / 120
    values = {gap: round(darker(gap), 1) for gap in (4, 10, 20, 60)}
    m.steps.note(f"the wallpaper is darker by (distance: value) {values}")
    assert values[4] > 2 or values[10] > 2, "there is no shadow"


def programs(m, args):
    steps, d = m.steps, m.d
    taken = {e["image"] for e in m.catalog()}
    with steps("install a package from the AUR"):
        image = f"pkg_{args.aur}"
        if image in taken:
            raise NotRun(f"the owner has the container {image}. Name another package with --aur")
        d.client.post_json("/storage/service/start", {}, timeout=60)
        wait_for("storage service", lambda: d.get("/storage/service")["state"] == "ready", 90)
        entry = m.install(args.aur, aur=True)
        assert entry["image"] == image, entry
        m.state.save(created=[*m.state["created"], {"image": image, "homes": [entry["home_dir"]],
                                                    "label": entry["label"], "programs": [entry["program"]]}])
    with steps("install a normal package into the same container", needs=["install a package from the AUR"]):
        steps.ready()
        m.add(args.package)
    use_programs(m, args)


def first_starts(m, args):
    """Start each program once after a start of the computer. A click must never wait for the start of Linux."""
    steps, sources, keeps = m.steps, {}, {}
    made = [m.entry(item["image"], program) for item in m.state["created"] for program in item["programs"]]
    named = [next((e for e in m.catalog() if e["label"] == label), label) for label in args.installed]
    for entry in made + named:
        label = entry if isinstance(entry, str) else entry["label"]
        with steps(f"first start of {label} after the start of the computer"):
            assert entry != label, f"there is no {label}"
            surface, _ = m.open(entry)
            source = container_source(m.start_log, entry["image"])
            sources[label] = f"{source}, {steps.numbers[f'start of {label}']} s"
            m.close_container(surface)
            keeps[label] = m.kept(entry)
            steps.note(f"{label}: {sources[label]}, kept after the close: {keeps[label]}")
            assert source, "the log does not name the source of the container"
            assert source != "cold", "Linux started for this click"
    steps.numbers["source of each first start"], steps.numbers["kept after the close"] = sources, keeps


def text_stays(m, args):
    """Type into a program and close its container. The program must be kept, or it must ask.

    The last program has the graphics card in its container and draws without it, so it must be kept."""
    steps = m.steps
    for name in (args.aur, args.gtk4, args.plain):
        with steps(f"text that nobody saved in {name} stays after Close Container"):
            made = next((item for item in m.state["created"] if item["image"] == f"pkg_{name}"), None)
            if not made:
                if any(e["image"] == f"pkg_{name}" for e in m.catalog()):
                    raise NotRun(f"the owner has the container pkg_{name}. Name another package with --gtk4 or --plain")
                entry = m.install(name)
                made = {"image": entry["image"], "homes": [entry["home_dir"]], "label": entry["label"],
                        "programs": [entry["program"]]}
                # The last one in the list is the container with two programs.
                m.state.save(created=[made, *m.state["created"]])
            entry = m.entry(made["image"], made["programs"][0])
            surface, host = m.open(entry)
            assert host, "the program has no window of its own"
            browser = name == args.aur
            if browser:
                m.address(host, FIELD)
                view = m.view(host)
                m.d.click((round(view["x"] + view["w"] / 2), round(view["y"] + view["h"] * 0.6)))
            m.text(WORDS)
            time.sleep(2)
            steps.picture("before the close")
            before = sorted(w["title"] for w in m.windows().values())
            log = m.close_container(surface)
            if name == args.plain:
                assert "[snap-abort]" not in log and surface not in m.sessions(), "the program uses no graphics card"
            if surface in m.sessions():
                steps.picture("the program asks")
                assert not browser or any(WORDS in w["title"] for w in m.windows().values()), "the text is gone"
                steps.note("the program is still open. The picture must show its question")
                m.finish(surface)
                continue
            assert m.kept(entry), "the program ended without a question, and CranOS did not keep it"
            surface, _ = m.open(entry)
            steps.picture("after the new start")
            titles = [w["title"] for w in m.windows().values()]
            assert not browser or any(WORDS in title for title in titles), f"the text is gone: {titles}"
            assert name != args.plain or sorted(titles) == before, f"another state: {before}, then {titles}"
            m.finish(surface)


def use_programs(m, args):
    """Start the test programs. The phase after the restart runs the same steps."""
    steps, d = m.steps, m.d
    made = (m.state["created"] or [None])[-1]
    if made and len(made["programs"]) > 1:
        first, second = (m.entry(made["image"], program) for program in made["programs"][:2])
    else:
        first = second = None
    host = None
    with steps("start both programs of the container"):
        if not first:
            raise NotRun("needs both installs")
        m.open(second)
        _, host = m.open(first)
        steps.numbers["with two programs"] = health(m)
    with steps("the program keeps its files over a restart"):
        if not first:
            raise NotRun("needs both installs")
        path = f"/{first['home_dir'].strip('/')}/work-day.txt"
        if m.state["proof"]:
            assert m.vfs("read", path)["text"] == m.state["proof"], "the file changed"
            steps.note("the file from before the restart is the same")
        else:
            proof = f"work day {time.time():.0f}\n" * 400
            m.vfs("write", path, text=proof)
            assert m.vfs("read", path)["text"] == proof
            m.state.save(proof=proof, proof_path=path)
            steps.note("a file is saved. The phase after-restart reads it")
    with steps("window buttons of a Linux program"):
        if host is None:
            raise NotRun("the program has no window of its own")
        buttons(m, host)
    with steps("sound of two programs during file saves"):
        if not first:
            raise NotRun("needs both installs")
        sound(m, args, first, host)
    m.finish_all()
    with steps("speed of a save in a Linux program"):
        if not first:
            raise NotRun("needs both installs")
        saves(m)
    text_stays(m, args)


def buttons(m, host):
    """Press minimize and maximize in the title bar. Stay away from the close button."""
    d, steps = m.d, m.steps

    def window():
        return m.windows()[host]

    m.front(host)
    if not window()["csd"]:
        steps.note("the desktop draws the title bar of this window")
        d.press(tag="window:minimize", window_id=host)
        wait_for("minimized window", lambda: window()["minimized"], 10)
        d.press(tag=f"dock:minimized:window:{host}")
        wait_for("window", lambda: not window()["minimized"], 10)
        return
    steps.picture("title bar")
    done = {}
    # The program draws its three buttons at the left end: close, minimize, maximize. The search
    # starts behind the last one and stops before the first one.
    for x in range(116, 34, -6):
        view = m.view(host)
        d.click((round(view["x"]) + x, round(view["y"]) + 18))
        time.sleep(0.7)
        state = window()
        if state["maximized"] and "maximize" not in done:
            done["maximize"] = x
            steps.picture("maximized")
            view = m.view(host)
            d.click((round(view["x"]) + x, round(view["y"]) + 18))
            wait_for("old size", lambda: not window()["maximized"], 10)
        elif state["minimized"]:
            done["minimize"] = x
            d.press(tag=f"dock:minimized:window:{host}")
            wait_for("window", lambda: not window()["minimized"] and window()["focused"], 10)
            break
    steps.note(f"buttons found at (distance from the left edge): {done}")
    assert set(done) == {"maximize", "minimize"}, f"found only {done or 'nothing'}"


def saves(m):
    """Save 256 MiB with pieces of three sizes in a terminal. A browser saves a download in pieces of 32 KiB."""
    names = [program for program in m.state["created"][-1]["programs"] if "xterm" in program.lower()]
    entry = m.entry(m.state["created"][-1]["image"], names[0]) if names else m.add("xterm")
    home = f"/{entry['home_dir'].strip('/')}"
    surface, _ = m.open(entry)
    m.text(SAVES)
    m.key("Enter")
    wait_for("end of the saves", lambda: "speed.txt" in m.folder(home) and
             "end" in m.vfs("read", f"{home}/speed.txt")["text"], 300, 2)
    lines = [line for line in m.vfs("read", f"{home}/speed.txt")["text"].splitlines() if "copied" in line]
    m.finish(surface)
    assert len(lines) == len(PIECES), lines
    for (size, count), line in zip(PIECES, lines):
        seconds = float(re.search(r", ([0-9.e-]+) s,", line)[1])
        m.steps.number(f"one save of {size}", round(seconds / count * 1000, 3), "ms")


def sound(m, args, entry, host):
    """Two sessions of one browser play two tones. The volume is low and returns to its old value."""
    d, steps = m.d, m.steps
    if host is None:
        raise NotRun("the browser has no window of its own")
    old = d.get("/config")["audio"]
    began = d.get("/audio")
    if not began["hda_ready"]:
        raise NotRun("there is no sound card")
    try:
        d.post("/audio", {"volume_pct": min(old["volume_pct"], args.volume), "muted": False})
        _, other = m.open(entry, temporary=True)
        for window, tone in ((host, 480), (other, 720)):
            m.address(window, TONE % tone)
            view = m.view(window)
            d.click((round(view["x"] + view["w"] / 2), round(view["y"] + view["h"] * 0.6)))
            time.sleep(1)
        streams = wait_for("two sounds", lambda: (s := d.get("/audio")["active_streams"]) and len(s) >= 2 and s, 30)
        before = d.get("/audio")
        steps.note(f"streams: {[(s['kind'], s['id']) for s in streams]}")
        home = "/" + entry["home_dir"].strip("/")
        saves, longest, end = 0, 0, time.monotonic() + args.sound
        while time.monotonic() < end:
            at = time.monotonic()
            m.vfs("write", f"{home}/save.txt", text=chr(65 + saves % 26) * 50000)
            longest = max(longest, time.monotonic() - at)
            saves += 1
            time.sleep(0.2)
        after = d.get("/audio")
        steps.numbers["after the sound"] = health(m)
        steps.note(f"{saves} saves, the longest took {longest * 1000:.0f} ms, now {health(m)}")
        for key in ("underruns", "dropped_frames", "output_restarts"):
            steps.number(key, after[key] - before[key])
        causes = {s["id"]: s["causes"] for s in after["active_streams"] if "causes" in s}
        steps.note(f"causes of the gaps: {causes}" if causes else "this CranOS counts no causes of gaps")
        assert after["output_restarts"] == before["output_restarts"], "the output started again during the test"
        assert len(after["active_streams"]) >= 2, "a sound stopped"
    finally:
        d.post("/audio", {"volume_pct": old["volume_pct"], "muted": old["muted"]})


def later(m, args):
    """Steps for changes that this CranOS can miss."""
    steps, d = m.steps, m.d
    with steps("eject the disks and use them again"):
        if "eject" not in args.expect:
            raise NotRun("add --expect eject for a CranOS with the result of an eject")
        if m.sessions():
            raise NotRun("a program runs")
        m.launcher("containers", "launcher:settings:containers & storage")
        m.said = []
        d.press(tag="storage:stop")
        state = wait_for("end of the storage service",
                         lambda: (s := d.get("/storage/service"))["state"] != "ready" and s, 60)
        time.sleep(1)
        m.message()
        steps.picture("ejected")
        steps.note(f"state: {state['state']}, messages: {m.said}")
        d.press(tag="storage:start")
        wait_for("storage service", lambda: d.get("/storage/service")["state"] == "ready", 90)
        assert m.said, "the person gets no result of the eject"
        if m.state["proof"]:
            assert m.vfs("read", m.state["proof_path"])["text"] == m.state["proof"], "the eject lost a saved file"
    with steps("a small window of a Linux program"):
        if "small-windows" not in args.expect:
            raise NotRun("add --expect small-windows for a CranOS that gives a window the size of its picture")
        if not m.state["created"]:
            raise NotRun("needs the first install")
        entry = m.add(args.small)
        surface, host = m.open(entry)
        window = m.windows()[host]
        m.finish(surface)
        steps.note(f"the window has {window['w']:.0f}x{window['h']:.0f} points")
        assert window["w"] < 460 or window["h"] < 300, "the window has the old smallest size"

def cost_of_waiting(m):
    """Nobody uses the open programs. Load, temperature and fans must stay near the values without a program."""
    steps = m.steps
    entries = [m.entry(made["image"], program) for made in m.state["created"] for program in made["programs"]]
    m.finish_all()
    for number in 0, 1, 3:
        with steps(f"cost of {number} waiting programs"):
            if number > len(entries):
                raise NotRun(f"only {len(entries)} programs are installed")
            while len(m.mine) < number:
                m.open(entries[len(m.mine)])
            waiting(m, number, 180)  # The temperature needs minutes to follow the load.
            steps.numbers[f"{number} waiting programs"] = health(m)
            steps.note(steps.numbers[f"{number} waiting programs"])
    m.finish_all()


def clear(m):
    """The later phases must not find a program of this test on the screen."""
    m.finish_all()
    print("\n" + m.steps.table())
    print("\nA person has to check:\n" + "\n".join(f"  - {line}" for line in BY_HAND))


def on_machine(args, state, phase):
    if not state["prepared"] or time.time() - state["prepared"] > FRESH:
        sys.exit("Run prepare first. Its result is missing or older than 12 hours.")
    if not args.host:
        sys.exit("Name the address of CranOS with --host.")
    m = Machine(args, state, phase)
    try:
        health(m)
    except NO_ANSWER as error:
        sys.exit(f"CranOS does not answer: {error}")
    try:
        start_of_day(m)
        first_starts(m, args)
        if phase == "check":
            programs(m, args)
            later(m, args)
            cost_of_waiting(m)
        else:
            use_programs(m, args)
    finally:
        clear(m)
    if phase == "check":
        print("\nNow a person turns the computer off from the menu of CranOS and on again. When the desktop is "
              "quiet: check_hardware_day.py after-restart")
    return m.steps.failed()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("phase", choices=("prepare", "check", "after-restart", "restore"))
    parser.add_argument("--folder", type=Path, required=True, help="folder for the state, the pictures and the numbers")
    linux = parser.add_argument_group("prepare and restore")
    linux.add_argument("--ssh", help="name of the machine for ssh")
    linux.add_argument("--confirmed-by", help="who allowed this start of CranOS")
    linux.add_argument("--busy", action="append", default=[], metavar="PATTERN",
                       help="stop when the command line of a process matches. Repeat it for each program")
    linux.add_argument("--no-jobs", action="store_true", help="the owner has no program that must go on")
    for kind, name in {**TARGETS, **IMAGES}.items():
        linux.add_argument(f"--{kind}", help=f"new {name}. The form :/path names a file on the machine")
    linux.add_argument("--esp", default="/boot/efi/EFI/cranos", help="folder of CranOS on the boot partition")
    linux.add_argument("--data", default="/cranos", help="folder of CranOS on the data partition")
    linux.add_argument("--backup", default="/cranos/work-day-backup", help="folder for the old files")
    linux.add_argument("--remote", default="cranos-work-day", help="folder of this script below the home folder")
    linux.add_argument("--volume", action="append", default=["vol0=/"], metavar="NAME=FOLDER",
                       help="the Linux folder of a volume of CranOS")
    desk = parser.add_argument_group("check and after-restart")
    desk.add_argument("--host", help="address of CranOS")
    desk.add_argument("--port", type=int, default=8080)
    desk.add_argument("--aur", default="google-chrome", help="browser from the AUR")
    desk.add_argument("--package", default="keepassxc", help="package from Arch")
    desk.add_argument("--installed", action="append", default=[], metavar="LABEL",
                      help="a program that the owner has. The script only starts and closes it. Repeat it for each one")
    desk.add_argument("--gtk4", default="gnome-text-editor", help="package of an editor with GTK 4")
    desk.add_argument("--plain", default="mousepad", help="package of an editor that draws without the graphics card")
    desk.add_argument("--sound", type=int, default=75, help="seconds of sound")
    desk.add_argument("--volume-percent", dest="volume", type=int, default=15)
    desk.add_argument("--timeout", type=int, default=1500, help="seconds for one install")
    desk.add_argument("--expect", action="append", default=[], choices=("eject", "small-windows"),
                      help="a later change that is in this CranOS")
    desk.add_argument("--small", default="galculator", help="package with a small window")
    args = parser.parse_args()
    args.token, args.gpu = os.environ.get("CRANOS_TOKEN"), True
    if HERE.parent in args.folder.resolve().parents:
        parser.error("--folder must be outside the repository. It holds private pictures")
    args.folder.mkdir(parents=True, exist_ok=True)
    state = State(args.folder)
    if args.phase == "prepare":
        if not args.ssh:
            parser.error("prepare needs --ssh")
        prepare(args, state)
    elif args.phase == "restore":
        restore(args, state)
    elif failed := on_machine(args, state, args.phase):
        sys.exit(f"FAIL {', '.join(failed)}")


if __name__ == "__main__":
    main()
