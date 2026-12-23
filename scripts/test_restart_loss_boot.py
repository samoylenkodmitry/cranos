#!/usr/bin/env python3
"""Restart CranOS, or close a window, while Linux programs hold unsaved work. Show what is lost.

Two programs with a saved home run at the same time. One keeps typed text in memory and saved three
files without fsync 30, 5 and 1 s before the end. The other one is Chrome with a login cookie that is
5 s old. The end comes from the Restart command of the menu or from the close button of the window.
Both programs save on SIGTERM or when their window gets a close request. After the next start both
must have everything. A program that never ends must stop the restart, and Cancel must keep it.

A close keeps the memory of a program for its next start. The cases close-memory and close-mount use
a program with much memory and a program with a mounted folder. CranOS can lack the memory copy for
the second one. The case close-changed changes a file of the closed program on the desktop. The
program must show the new file after its next start and must not write its old text over it.

The cases files and browser check only the home. One keeps files open that lose their name. The other
one waits a minute to see if Chrome lives.

--expect-loss turns the result of close-changed, close-mount and restart around. Use it on a CranOS
that ends the programs without a request.
The host needs KVM with nested AMD SVM and the libX11 headers. The image comes from
scripts/linux_app/build.py on a machine with Chrome.
"""
import argparse
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

from day_steps import NO_ANSWER, Page, Picture, Steps, connect, folder_support, wait_for
from linux_guest import start_entry, surfaces
from make_guest_volume import create
from make_usb_image import build_image
from test_pooled_vfs_boot import NET_CFG, build_data_disk, build_initrd, build_storage_initrd
from test_task_boot import probe

HERE = Path(__file__).resolve().parent
# Each program: the options of its catalog entry and its label.
PROGRAMS = {
    "unsaved": ("", "Unsaved"),
    "chrome": ("", "Browser"),
    "refuses": ("", "Refuses"),
    "heavy": ("+ram=8192", "Much Memory"),
    "mounted": ("+mount=docs=/vol0/docs:ro", "Mounted"),
    "files": ("", "Open Files"),
}
WORK = "It's 5 o'clock: \"A+B\" ~50% (done)?!"
CHANGED = "Changed on the desktop after the close"
BLUE, GREEN, YELLOW = (0x20, 0x60, 0xC0), (0x20, 0x80, 0x40), (0xE0, 0xC0, 0x20)
READY = "[CRANOS_READY]"
KEPT = {"save30": "kept", "save5": "kept", "save1": "kept", "work": WORK}


def edit_image(tmp, source, memory):
    # Never edit the original installation.
    image = tmp / "desktop.img"
    subprocess.run(["cp", "--sparse=always", source, image], check=True)
    subprocess.run(["cc", "-O2", "-Wall", "-Wextra", "-Werror", HERE / "test_unsaved.c", "-lX11",
                    "-o", tmp / "unsaved"], check=True)
    subprocess.run(["cc", "-O2", "-Wall", "-Wextra", "-Werror", HERE / "test_home_files.c", "-o", tmp / "home_files"],
                   check=True)
    subprocess.run(["cc", "-static", "-Os", "-Wall", "-Wextra", "-Werror", HERE / "test_home_origin.c",
                    "-o", tmp / "origin"], check=True)
    shutil.copyfile(HERE / "work_day_page.html", tmp / "storage.html")
    shutil.copyfile(shutil.which("df"), tmp / "df")
    subprocess.run(["debugfs", "-R", f"dump /apps/chrome.sh {tmp / 'launcher'}", image], check=True,
                   capture_output=True)
    assert "chrome" in (tmp / "launcher").read_text(), "the image has no Chrome"
    # CranOS keeps the empty window of an ended program. End the display too, so the log has the reason.
    (tmp / "browser.sh").write_text("""\
/mnt/origin &
export CRANOS_OPEN_URL=http://127.0.0.1:8123/
/usr/bin/bash /mnt/chrome.sh &
script=$!
while [[ -d /proc/$script ]]; do
    for one in /proc/[0-9]*; do
        read -r name <"$one/comm" && [[ $name == chrome ]] || continue
        cat "$one/maps" >/tmp/maps.new && [[ -s /tmp/maps.new ]] && cp /tmp/maps.new /tmp/maps
        break
    done 2>/dev/null
    sleep 1
done
wait $script
echo "REPORT Chrome ended with status $?"
/mnt/df -k "$HOME" /tmp
while read -r line; do [[ $line != *"$HOME"* ]] || echo "$line"; done </tmp/maps
kill "$(cat /tmp/cranos-x11.pid)"
""")
    (tmp / "unsaved.sh").write_text("exec /mnt/unsaved\n")
    (tmp / "refuses.sh").write_text("exec /mnt/unsaved refuse\n")
    (tmp / "heavy.sh").write_text(f"exec /mnt/unsaved memory {memory}\n")
    (tmp / "mounted.sh").write_text("exec /mnt/unsaved\n")
    (tmp / "files.sh").write_text("exec /mnt/home_files\n")
    commands = ["rm /apps/chrome.sh", *folder_support(tmp)]
    for name, path, mode in (("unsaved", "/unsaved", "0755"), ("origin", "/origin", "0755"), ("df", "/df", "0755"),
                             ("home_files", "/home_files", "0755"), ("files.sh", "/apps/files.sh", "0644"),
                             ("storage.html", "/storage.html", "0644"), ("launcher", "/chrome.sh", "0644"),
                             ("browser.sh", "/apps/chrome.sh", "0644"), ("unsaved.sh", "/apps/unsaved.sh", "0644"),
                             ("refuses.sh", "/apps/refuses.sh", "0644"), ("heavy.sh", "/apps/heavy.sh", "0644"),
                             ("mounted.sh", "/apps/mounted.sh", "0644")):
        commands += [f"write {name} {path}", f"sif {path} mode 010{mode}"]
    subprocess.run(["debugfs", "-w", "-f", "-", image], cwd=tmp, input="\n".join(commands) + "\n",
                   text=True, check=True, stdout=subprocess.DEVNULL)
    # The hole at the end takes no blocks. It leaves room for the folder homes on the data disk.
    subprocess.run(["truncate", "-s", "+4G", image], check=True)
    return image


class Session:
    def __init__(self, port, log, folder, programs, home):
        self.desktop, self.log = connect(port, folder), log
        self.page = Page(self.desktop)
        self.programs, self.home = programs, home

    def text(self):
        return self.log.read_text(errors="replace")

    def sessions(self):
        return surfaces(self.desktop.get("/vm/window"))

    def vfs(self, action, path, **more):
        """Use the file interface of the storage service. It reports an error with the status 200."""
        reply = self.desktop.post("/storage/vfs", {"action": action, "path": path, **more})
        if not reply["ok"]:
            raise LookupError(f"{action} {path}: {reply['error']}")
        return reply

    def storage(self):
        """The service of the folder homes starts on demand. A test must not race with it."""
        self.desktop.client.post_json("/storage/service/start", {}, timeout=60)
        wait_for("storage service", lambda: self.desktop.get("/storage/service")["state"] == "ready", 60)

    def start(self, program):
        surface = start_entry(self.desktop, self.programs.index(program), saved=True)
        self.show(surface)
        return surface

    def show(self, surface):
        d = self.desktop
        if d.get("/vm/window").get("surface_id") != surface:
            d.post("/desktop", dict(action="focus", app="guest", surface_id=surface))
        wait_for("session in front", lambda: d.get("/vm/window")["surface_id"] == surface)
        d.post("/desktop", dict(action="open", app="guest", surface_id=surface, x=264, y=72, w=1120, h=735))

    def view(self):
        found = self.desktop.controls(tag="guest:view")
        if not found:
            raise LookupError("no guest picture on the desktop")
        return tuple(round(found[0][key]) for key in ("x", "y", "w", "h"))

    def blocks(self):
        """Count the typed characters and the saved files, and see if the program reads its keys."""
        x, y, width, height = self.view()
        picture = Picture(self.desktop.client.get("/screen.bmp?scale=1", timeout=45)[0])
        return (picture.blocks(y + round(68 * height / 700), x, width, BLUE),
                picture.blocks(y + round(116 * height / 700), x, width, GREEN),
                picture.blocks(y + round(176 * height / 700), x, width, YELLOW))

    def type(self, text):
        before = self.blocks()[0]
        self.desktop.post("/input", dict(type="text", text=text))
        wait_for("typed text", lambda: self.blocks()[0] == before + len(text))

    def reads_keys(self):
        wait_for("program that reads its keys", lambda: self.blocks() == (0, 0, 1), 180)

    def write(self, program):
        """Type into a program and start its three file saves. Return its surface and the time."""
        surface = self.start(program)
        self.reads_keys()
        self.type(WORK)
        self.desktop.post("/input", dict(type="key", code="F2"))
        began = time.monotonic()
        wait_for("first saved file", lambda: self.blocks()[1] == 1, 10)
        return surface, began

    def work(self, steps):
        """Use both programs. Return their surfaces, the login and the time of the first saved file."""
        browser = self.start("chrome")
        page = self.page.wait("test page in Chrome", seconds=120)
        assert not page["login"], page
        unsaved, began = self.write("unsaved")
        time.sleep(max(0, began + 20 - time.monotonic()))
        self.show(browser)
        self.page.wait("test page")
        time.sleep(max(0, began + 24.5 - time.monotonic()))
        self.page.click("sign")
        login = self.page.wait("login", lambda state: state["login"], 5)["login"]
        steps.note(f"the login came {time.monotonic() - began:.1f} s after the first saved file")
        return browser, unsaved, login, began

    def close(self, surface, steps):
        """Press the close button of the program. Note the time and the copy of its memory."""
        at = len(self.text())
        self.show(surface)
        self.desktop.press(tag="window:close", owner="desktop:guest")
        began = last = time.monotonic()
        silent = 0

        def ended():
            nonlocal last, silent
            sessions, now = self.sessions(), time.monotonic()
            last, silent = now, max(silent, now - last)
            return surface not in sessions

        wait_for("end of the program", ended, 60)
        steps.note(f"the program ended {time.monotonic() - began:.1f} s after the click. "
                   f"The desktop gave no answer for up to {silent:.1f} s")
        time.sleep(3)
        lines = re.findall(r"\[vm-snapshot[^\n]*(?:captured|capture|persist)[^\n]*", self.text()[at:])
        steps.note(f"copy of the memory: {lines or 'none'}")

    def on_disk(self, program, steps):
        """Note the saved files that the storage service has. A copy of the memory can hide a gap."""
        if self.home != "folder":
            return
        found = self.vfs("readdir", f"/vol0/homes/{program}")["entries"]
        sizes = {e["name"]: e["size"] for e in found if e["name"].startswith("save")}
        steps.note(f"files on the disk between the two starts: {sizes}")

    def again(self, program, steps, use=None):
        """Start the program again. It is a new one or it goes on with its old memory. Return its report.

        A program with its old memory runs `use` between its report and its end."""
        at = len(self.text())
        surface = start_entry(self.desktop, self.programs.index(program), saved=True)

        def line():
            return re.search(r"REPORT (start=.*)", self.text()[at:])

        def back():
            if line() or surface not in self.sessions():
                return line()
            try:
                self.show(surface)
                return self.blocks()[0] == len(WORK)
            except (AssertionError, LookupError):
                return None  # A new program ends after its report.

        wait_for("program after the second start", back, 120)
        if not line():
            steps.picture("again-unsaved")
            self.desktop.post("/input", dict(type="key", code="F3"))
            if use:
                use()
            self.desktop.post("/input", dict(type="key", code="F5"))
        text = wait_for("report of the program", line, 60)[1]
        steps.note(text)
        report = dict(re.findall(r"(\w+)=(\w+)", text.partition(" work=")[0]))
        report["work"], report["file"] = re.search(r" work=\[(.*)\] file=\[(.*)\]", text).groups()
        return report

    def lost_work(self, program, steps):
        self.on_disk(program, steps)
        report = self.again(program, steps)
        return [f"{name}: {report.get(name) or 'lost'}" for name, value in KEPT.items() if report.get(name) != value]

    def found(self, steps, login):
        """Start both programs again. Return the lost things."""
        lost = self.lost_work("unsaved", steps)
        self.start("chrome")
        page = self.page.wait("test page in Chrome", seconds=120)
        steps.picture("again")
        if page["login"] != login:
            lost.append(f"login cookie: {page['login'] or 'lost'}")
        if page["stored"] != login:
            lost.append(f"browser storage: {page['stored'] or 'lost'}")
        return lost

    def ask_restart(self):
        self.desktop.press(tag="bar:system")
        self.desktop.press(tag="menu:restart")
        return self.desktop.center(self.desktop.control(tag="restart:confirm", clickable=True))

    def boots(self):
        return self.text().count(READY)

    def confirm(self, point):
        try:
            self.desktop.client.post_json("/input", dict(type="mouse", action="click", x=point[0], y=point[1]), timeout=5)
        except NO_ANSWER:
            pass  # CranOS can stop before it answers.

    def restarted(self, boots, seconds=150):
        """Wait for the next start. A dialog between the click and the start is fine."""
        wait_for("restart", lambda: self.boots() > boots, seconds, 0.5)
        wait_for("answer after the restart", lambda: self.desktop.get("/health")["status"] == "ok", 90, 0.5)

    def labels(self):
        return [c["label"] for c in self.desktop.controls() if c["label"]]


def restart_case(session, steps):
    browser, unsaved, login, began = session.work(steps)
    point = session.ask_restart()
    steps.picture("question")
    time.sleep(max(0, began + 30 - time.monotonic()))
    boots = session.boots()
    session.confirm(point)
    at = time.monotonic()
    session.restarted(boots)
    steps.note(f"CranOS answered again after {time.monotonic() - at:.1f} s")
    session.storage()
    return session.found(steps, login)


def close_case(session, steps):
    browser, unsaved, login, began = session.work(steps)
    session.show(unsaved)
    time.sleep(max(0, began + 30 - time.monotonic()))
    for surface in (unsaved, browser):
        session.close(surface, steps)
    return session.found(steps, login)


def close_one(session, steps):
    """Close a program that CranOS cannot copy in time or does not copy."""
    program = session.programs[0]
    surface, began = session.write(program)
    time.sleep(max(0, began + 30 - time.monotonic()))
    session.close(surface, steps)
    return session.lost_work(program, steps)


def changed_case(session, steps):
    """Change a file of a closed program. The file belongs to the person, not to the old memory."""
    vfs, path = session.vfs, "/vol0/homes/unsaved/work"
    surface = session.start("unsaved")
    session.reads_keys()
    session.type(WORK)
    session.desktop.post("/input", dict(type="key", code="F4"))
    at = time.monotonic()
    wait_for("saved text on the disk", lambda: vfs("read", path)["text"] == WORK, 60)
    steps.note(f"the text was on the disk {time.monotonic() - at:.1f} s after the save")
    session.close(surface, steps)
    assert vfs("read", path)["text"] == WORK
    vfs("write", path, text=CHANGED)
    assert vfs("read", path)["text"] == CHANGED

    def save():
        """A person sees a program that is open. The next save is an ordinary step."""
        session.desktop.post("/input", dict(type="key", code="F4"))
        time.sleep(10)

    report, lost = session.again("unsaved", steps, save), []
    if report["file"] != CHANGED:
        lost.append(f"the program reads the old file: {report['file']}")
    if report["work"] != CHANGED:
        lost.append(f"the program shows its old text: {report['work']}")
    after = vfs("read", path)["text"]
    steps.note(f"the file on the disk at the end: {after}")
    if after != CHANGED:
        lost.append(f"the change on the desktop: {after}")
    return lost


def files_case(session, steps):
    """A program keeps the content of an open file that lost its name or that another file replaced."""
    at = len(session.text())
    start_entry(session.desktop, 0, saved=True)
    text = wait_for("report of the program", lambda: (r := session.text()[at:]).count("REPORT mapped-growth=") and r, 120)
    results = re.findall(r"REPORT ([a-z-]+)=([^\n]*)", text)
    for name, result in results:
        steps.note(f"{name}: {result}")
    assert results[0] == ("plain", "ok"), results
    return [f"{name}: {result}" for name, result in results if result != "ok"]


def browser_case(session, steps):
    """Chrome maps files of its profile. It must live with its home for a minute."""
    surface, at = session.start("chrome"), len(session.text())
    session.page.wait("test page in Chrome", seconds=120)
    began = time.monotonic()
    while time.monotonic() - began < 60:
        ended = re.search(r"REPORT (Chrome ended[^\n]*)", session.text()[at:])
        assert not ended and surface in session.sessions(), \
            f"{time.monotonic() - began:.0f} s after its first page: {ended and ended[1]}"
        time.sleep(1)
    session.page.wait("test page after a minute")
    return []


def refuse_case(session, steps):
    """The restart must name the program that does not end. Cancel keeps it."""
    surface = session.start("refuses")
    session.reads_keys()
    session.type("Keep me")
    boots = session.boots()
    session.confirm(session.ask_restart())

    def answer():
        if session.boots() > boots:
            return "restart"
        shown = session.labels()
        return shown if "Restart Anyway" in shown and "Cancel" in shown else None

    shown = wait_for("question about the program", answer, 90, 0.5)
    assert shown != "restart", "CranOS restarted and did not ask about a program that did not end"
    steps.picture("refuses")
    assert any("Refuses" in label for label in shown), f"the dialog does not name the program: {shown}"
    session.desktop.press(label="Cancel")
    time.sleep(15)
    assert session.boots() == boots and surface in session.sessions(), "Cancel did not keep the program"
    session.show(surface)
    session.type("!")
    session.confirm(session.ask_restart())
    point = wait_for("second question", lambda: session.desktop.controls(label="Restart Anyway", reachable=True), 90)
    session.confirm(session.desktop.center(point[0]))
    session.restarted(boots)


# Each case: its function, its programs and whether a CranOS without the repair loses something.
CASES = {
    "close": (close_case, ["unsaved", "chrome"], False),
    "close-changed": (changed_case, ["unsaved"], True),
    "close-memory": (close_one, ["heavy"], False),
    "close-mount": (close_one, ["mounted"], True),
    "files": (files_case, ["files"], False),
    "browser": (browser_case, ["chrome"], False),
    "restart": (restart_case, ["unsaved", "chrome"], True),
    "refuse": (refuse_case, ["refuses"], True),
}
# The desktop reaches only a folder home. The dialog does not depend on the home.
FOLDER_ONLY = {"close-changed", "refuse"}
NOTHING = {
    "restart": "nothing is lost, so this CranOS already asks the programs",
    "close-changed": "the program took the new file",
    "close-mount": "nothing is lost, so this CranOS keeps or asks a program with a mount",
}


def run(home, way, args):
    name = f"{home}-{way}"
    case, programs, loses = CASES[way]
    expect = args.expect_loss and loses
    with tempfile.TemporaryDirectory(prefix="cranos-loss-", dir=args.work) as directory:
        tmp = Path(directory)
        build_initrd(tmp / "CRANOSBL.CPO")
        build_storage_initrd(tmp / "STORAGE.CPO")
        image = edit_image(tmp, args.image, args.memory)
        build_data_disk(image, tmp / "data.img", tmp / "root", args.app_kernel, args.storage_kernel)
        volumes, homes = [], {}
        for program in programs:
            if (args.browser_home or home if program == "chrome" else home) == "volume":
                volumes.append(tmp / f"{program}.img")
                homes[program] = create(volumes[-1], 512)
            else:
                homes[program] = f"dir:/vol0/homes/{program}"
        (tmp / "LINUX.CFG").write_text("".join(
            f"desktop {program}{PROGRAMS[program][0]}+home={homes[program]} {PROGRAMS[program][1]}\n"
            for program in programs))
        build_image(str(args.efi), str(tmp / "esp.img"), None, net_cfg=NET_CFG, extra_esp_files=[
            (file, str(tmp / file)) for file in ("LINUX.CFG", "CRANOSBL.CPO", "STORAGE.CPO")])

        def exercise(port):
            log = tmp / "serial.log"
            session = Session(port, log, args.capture / name, programs, home)
            steps = Steps(session.desktop, args.capture / name, log)
            with steps(f"{name}: what is lost"):
                session.storage()
                if way == "close-mount":
                    session.vfs("mkdir", "/vol0/docs")
                if way == "refuse":
                    case(session, steps)
                    return steps
                lost = case(session, steps)
                steps.numbers["lost"] = lost
                steps.note(f"lost: {lost or 'nothing'}")
                if expect:
                    assert lost, NOTHING[way]
                else:
                    assert not lost, f"lost: {lost}"
            return steps

        try:
            return probe(tmp, tmp / "esp.img", model_disk=tmp / "data.img", volumes=volumes,
                         memory_mib=24576 if way == "close-memory" else 12288, cpus=8, allow_reboot=True, exercise=exercise)
        finally:
            shutil.copyfile(tmp / "serial.log", args.capture / f"{name}.log")
            if way == "browser":
                # Chrome writes a report of a crash into its profile.
                subprocess.run(["debugfs", "-R", f'rdump "/homes/chrome/profile/Crash Reports" {args.capture}',
                                f"{tmp / 'data.img'}?offset={1 << 20}"], capture_output=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for option in ("efi", "image", "app-kernel", "storage-kernel", "capture"):
        parser.add_argument("--" + option, required=True, type=Path)
    parser.add_argument("--home", choices=("folder", "volume"), action="append",
                        help="a folder on a disk of CranOS, or an own volume. The default is both")
    parser.add_argument("--browser-home", choices=("folder", "volume"), help="another home for Chrome only")
    parser.add_argument("--case", choices=tuple(CASES), action="append", help="the default is every case")
    parser.add_argument("--memory", type=int, default=6144, help="MiB that the program of close-memory uses")
    parser.add_argument("--expect-loss", action="store_true",
                        help="pass only when close-changed, close-mount and restart lose something")
    parser.add_argument("--work", type=Path, help="folder for the temporary disks")
    args = parser.parse_args()
    args.capture.mkdir(parents=True, exist_ok=True)
    results = []
    for home in args.home or ("folder", "volume"):
        for way in args.case or CASES:
            if way in FOLDER_ONLY and home == "volume" or way == "refuse" and args.expect_loss:
                continue
            results.append(run(home, way, args))
    print("\n".join(steps.table() for steps in results), flush=True)
    failed = [name for steps in results for name in steps.failed()]
    if failed:
        sys.exit(f"FAIL {', '.join(failed)}")
    print("PASS the loss is as expected" if args.expect_loss else "PASS nothing is lost")


if __name__ == "__main__":
    main()
