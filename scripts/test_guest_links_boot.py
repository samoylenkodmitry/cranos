#!/usr/bin/env python3
"""Boot guests that open links and files in each other.

One guest sends an address for each key. Two other guests take addresses: one has the current guest
files, the other one keeps the old bundle and stands for an image from an older builder. A program
writes what it got to its output. The kernel prints this output when the session ends. The test
needs no GPU and no internet. It runs on Linux with KVM, a C compiler, wayland-scanner and debugfs.
The app kernel comes from scripts/guest_kernel. It has the drivers for the network and for FUSE.
With --old-desktop the test expects a desktop that knows no requests of guests."""
import argparse
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time

from cranos_ctl import CranosClient
from linux_guest import start_entry, wait_released
from make_usb_image import build_image
from test_ext4_boot import build_gpt_ext4_disk
from test_guest_windows_boot import add_files, build_client, libraries, windows
from test_rust_app import Desktop
from test_task_boot import probe

HERE = Path(__file__).resolve().parent
GUEST = HERE / "linux_app"
sys.path.insert(0, str(GUEST))
from build import build_compositor  # noqa: E402

SECRET = "x" * 900 + "END"
ADDRESSES = {
    "1": f"https://one.example/path?data={SECRET}",
    "2": "https://two.example/",
    "3": "https://three.example/",
    "4": "https://four.example/",
    "5": "https://late.example/",
    "6": "https://long.example/" + "y" * 3000,
    "7": "https://one.example\\@two.example/",
    "8": "mailto:someone@post.example",
    "9": "https://nine.example/",
}
LATE = "5"
NOTE = "vol0:/cranos/note.txt"
WINDOWS = """#!/bin/bash
set -euo pipefail
export WAYLAND_DISPLAY=links-0
if [[ ! -S $XDG_RUNTIME_DIR/links-0 ]]; then
    /mnt/wl_headless --hypercall --no-vulkan --drm /dev/null --width 1280 --height 720 --socket links-0 &
    # The snapshot helper tells this process that the program came back.
    echo $! >/tmp/cranos-wl.pid
    for ((i = 0; i < 200; i++)); do
        [[ ! -S $XDG_RUNTIME_DIR/links-0 ]] || break
        sleep .05
    done
fi
# The session ends with its display process. The kernel then prints the output of the programs.
finish() { sleep .2; kill "$(< /tmp/cranos-x11.pid)"; }
"""
# The debug output of the Wayland library names each key. The number of the key 1 is 2.
SENDER = WINDOWS + """
declare -A address=({addresses})
while IFS= read -r line; do
    [[ $line =~ wl_keyboard.*key\\([0-9]+,\\ [0-9]+,\\ ([0-9]+),\\ 1\\) ]] || continue
    key=$((BASH_REMATCH[1] - 1))
    [[ -n ${address[$key]:-} ]] || continue
    if [[ $key == {late} ]]; then sleep 7; elif [[ $key == 9 ]]; then sleep 2.5; fi
    code=0
    /usr/bin/xdg-open "${address[$key]}" 2>/tmp/reason || code=$?
    printf 'SENT %s code %s %s\\n' "$key" "$code" "$(< /tmp/reason)"
done < <(WAYLAND_DEBUG=1 /mnt/twins own 2>&1)
finish
"""
RECEIVER = WINDOWS + """
printf 'GOT again=%s link=%s file=%s\\n' "${CRANOS_OPEN_AGAIN:-0}" "${CRANOS_OPEN_URL:-}" "${CRANOS_OPEN_FILE:-}"
if [[ -n ${CRANOS_OPEN_FILE:-} ]]; then
    text=$(< "$CRANOS_OPEN_FILE")
    printf 'TEXT %s\\n' "${text//$'\\n'/ }"
fi
/mnt/twins own
[[ -n ${CRANOS_OPEN_AGAIN:-} ]] || finish
"""


def catalog():
    return "".join((
        "desktop sender Sender\n",
        "desktop reader+web Reader\n",
        "desktop letters Letters\n",
        "older webview+web Older reader\n",
    ))


def images(tmp, bundle):
    server, client = build_compositor(tmp), build_client(tmp)
    flags = ["cc", "-O2", "-Wall", "-Wextra", "-Werror"]
    bridge, link = tmp / "x11", tmp / "xdg-open"
    subprocess.run([*flags, "-Wl,--as-needed", GUEST / "x11.c", "-o", bridge, "-lX11", "-lXtst", "-lXdamage"],
                   check=True)
    subprocess.run([*flags, GUEST / "xdg_open.c", "-o", link], check=True)
    keeper, files, net = (tmp / name for name in ("cranos_snap_wait", "vfs_ro", "net"))
    for program in (keeper, files, net):
        subprocess.run([*flags, "-static", GUEST / f"{program.name}.c", "-o", program], check=True)

    def file(name, text):
        path = tmp / name
        path.write_text(text)
        return path

    known = " ".join(f"[{key}]='{address}'" for key, address in ADDRESSES.items())
    sender = file("sender.sh", SENDER.replace("{addresses}", known).replace("{late}", LATE))
    receiver = file("receiver.sh", RECEIVER)
    web = file("web.open", "x-scheme-handler/http\nx-scheme-handler/https\ntext/html\n")
    text = file("text.open", "text/plain\n")
    one = file("one", "1\n")
    programs = {"/twins": client, "/wl_headless": server, "/net": net,
                **libraries(server, ("libwayland-server.so", "libvulkan.so"))}
    new, old = tmp / "desktop.img", tmp / "older.img"
    for image in (new, old):
        shutil.copyfile(bundle / "desktop.img", image)
    add_files(new, {
        **programs, "/x11": bridge, "/usr/bin/xdg-open": link, "/cranos_snap_wait": keeper, "/cran-open-v1": one,
        "/vfs_ro": files, "/etc/cran-vfs-ro-v1": one, "/etc/cran-vfs-daemon-v1": one,
        **{f"/{name}": GUEST / name for name in ("launch.sh", "session.sh", "open_again.sh")},
        "/apps/sender.sh": sender, "/apps/reader.sh": receiver, "/apps/letters.sh": receiver,
        "/apps/reader.open": web, "/apps/letters.open": text,
    })
    # This image keeps the start scripts and the X11 bridge of the bundle.
    subprocess.run(["debugfs", "-w", "-R", "rm /cran-open-v1", old], check=True, capture_output=True)
    add_files(old, {**programs, "/apps/webview.sh": receiver, "/etc/cran-own-tools": one})
    return new, old


class Links:
    def __init__(self, client, log, capture):
        self.d = Desktop(client, capture)
        self.log = log

    def text(self):
        return self.log.read_text(errors="replace")

    def wait(self, label, ready, timeout=60):
        end = time.monotonic() + timeout
        while not (found := ready()):
            assert time.monotonic() < end, (label, self.d.get("/vm/window"), self.text()[-3000:])
            time.sleep(0.05)
        return found

    def of(self, program):
        """The windows of a program. The desktop gives the name and not the guest."""
        rows = self.d.get("/desktop")["managed_windows"]
        return {w["host_id"]: w for w in rows if w["app_label"] == program}

    def shows(self, program, number):
        return self.wait(f"{number} windows of {program}",
                         lambda: len(found := self.of(program)) == number and found, 90)

    def key(self, code):
        self.d.post("/input", {"type": "key", "code": code})

    def focus(self, host):
        [w] = [w for w in windows(self.d).values() if w["host_id"] == host]
        if not w["focused"]:
            self.d.press(tag=f"dock:window:{host}")
            self.wait("focus", lambda: windows(self.d)[host]["focused"])
        # The button of the title bar is not here. This place belongs to the page of the program.
        self.d.click(self.d.center(self.d.control(window_id=host, tag="guest:view")))

    def question(self):
        return self.d.controls(tag="link:open")

    def answer_early(self, when):
        """Use the pointer at the place of the answer before the first second of the question ends."""
        d = self.d
        [free] = self.wait("the question", self.question)
        assert not free["enabled"], free
        shown, (x, y) = time.monotonic(), d.center(free)
        if when == "click":
            time.sleep(0.1)
            d.click((x, y))
        else:
            # The person presses the button too early and holds it until the answers are free.
            mouse = dict(type="mouse", x=x, y=y)
            d.post("/input", dict(mouse, action="down"))
            self.wait("free answers", lambda: self.question()[0]["enabled"])
            d.post("/input", dict(mouse, action="up"))
            time.sleep(0.15)
        took = time.monotonic() - shown
        assert when != "click" or took < 1, took
        assert self.question(), f"the {when} answered the question"

    def quiet(self, label, seconds=2):
        """Nothing opens and nothing asks."""
        before, end = set(windows(self.d)), time.monotonic() + seconds
        while time.monotonic() < end:
            assert not self.question(), (label, "the desktop asks")
            assert set(windows(self.d)) == before, (label, windows(self.d))
            time.sleep(0.1)

    def quiet_question(self, label, seconds=2):
        """The question stays and nothing opens."""
        before, end = set(windows(self.d)), time.monotonic() + seconds
        while time.monotonic() < end:
            assert self.question(), (label, "the question went away")
            assert set(windows(self.d)) == before, (label, windows(self.d))
            time.sleep(0.1)

    def clipboard(self):
        state = self.d.get("/clipboard")
        return [(e["generation"], e["source"], e["preview"], e["total_bytes"]) for e in state["entries"]]

    def open_file(self, program):
        reply = self.d.post("/files/open", {"path": NOTE, "target": f"container:{program}"})
        assert reply["ok"], reply

    def kept(self, program):
        return any(program in s["name"] for s in self.d.get("/vm/snapshots")["snapshots"])

    def keep(self, program, name, host):
        """End a program and keep its memory."""
        surface = self.of(program)[host]["session_surface"]
        reply = self.d.post("/vm/snapshot/app", {"surface_id": surface, "exit": True})
        assert reply["ok"], reply
        self.wait(f"the end of {program}", lambda: not self.of(program))
        self.wait(f"kept memory of {program}", lambda: self.kept(name))

    def leave(self, program):
        """End each window of a program with the key Q."""
        # The first program of a session ends the other ones.
        while shown := self.of(program):
            host = max(shown)
            self.focus(host)
            self.key("q")
            self.wait(f"the end of a window of {program}", lambda: host not in self.of(program))
            time.sleep(1)


def open_with(run):
    """The menu of a text file. It shows the programs for text first and the others behind a line."""
    d = run.d

    def menu(kind="with"):
        rows = [c for c in d.controls(clickable=True) if c["tag"].startswith(f"files:{kind}:")]
        return [c["label"] for c in sorted(rows, key=lambda c: c["y"])]

    d.post("/desktop", {"action": "open", "app": "files", "x": 40, "y": 20, "w": 940, "h": 560})
    d.press(tag="files:place:vol0")
    x, y = d.center(d.control(tag="files:item:cranos", clickable=True))
    for _ in range(2):
        d.post("/input", {"type": "mouse", "action": "click", "x": x, "y": y})
    d.press(tag="files:item:note.txt")
    d.press(tag="files:open-with")
    run.wait("the menu", menu)
    d.screen("open-with")
    first = menu()
    assert first[-1] == "Other Programs..." and {"Letters", "Reader"} < set(first), first
    assert not {"Sender", "Older reader"} & set(first), first
    assert set(menu("always")) == set(first[:-1]), menu("always")
    d.press(tag="files:with:others")
    run.wait("the second menu", lambda: "Sender" in menu())
    d.screen("open-with-others")
    assert sorted(menu()) == sorted(menu("always")) == ["Older reader", "Sender"], menu()
    run.key("Escape")
    run.wait("no menu", lambda: not menu())
    d.press(tag="files:open-with")
    [letters] = [c for c in d.controls(clickable=True) if c["tag"].startswith("files:with:") and c["label"] == "Letters"]
    d.click(d.center(letters))
    print("PASS Open With shows the programs for this type and then the others", flush=True)


def kept_memory(run, letters):
    """A closed program comes back from its kept memory and has to open a file."""
    d = run.d
    run.keep("Letters", "desktop/letters", list(letters)[0])
    run.open_file("desktop/letters")
    # Its two windows are back. The file has one more.
    letters = run.shows("Letters", 3)
    assert len({w["session_surface"] for w in letters.values()}) == 1, letters
    print("PASS a program from kept memory opened a file", flush=True)

    # The older image has no handler for one more file. The person must read that.
    run.open_file("older/webview")
    old = run.shows("Older reader", 1)
    # The older X11 bridge ends when its memory is kept before it has a display.
    time.sleep(3)
    run.keep("Older reader", "older/webview", list(old)[0])
    run.open_file("older/webview")
    old = run.shows("Older reader", 1)
    shown = run.wait("the message", lambda: d.controls(window="__toast"), 30)
    text = " ".join(c["label"] for c in shown)
    assert "Older reader came back as you left it and cannot open note.txt" in text, shown
    d.screen("kept-older-image")
    run.keep("Older reader", "older/webview", list(old)[0])
    d.client.delete("/vm/snapshots")
    assert not run.kept("older/webview")
    run.open_file("older/webview")
    run.shows("Older reader", 1)
    print("PASS an older program told that it cannot open the file, and started fresh with it", flush=True)


def dialog_first(run, sender):
    """A link of a program does not close a dialog that the person opened."""
    d = run.d
    # The sender waits 2.5 seconds before it sends the address of the key 9.
    for seconds, asks in ((6, True), (35, False)):
        run.focus(sender)
        run.key("9")
        d.press(tag="bar:system")
        d.press(tag="menu:restart")
        d.control(tag="restart:cancel")
        end = time.monotonic() + seconds
        while time.monotonic() < end:
            assert d.controls(tag="restart:cancel") and not run.question(), "the dialog went away"
            time.sleep(0.1)
        d.screen("dialog")
        d.press(tag="restart:cancel")
        if asks:
            run.wait("the question after the dialog", run.question)
            d.press(tag="link:cancel")
            run.wait("no question", lambda: not run.question())
        else:
            run.quiet("a link that waited too long")
    print("PASS a link waited for an open dialog and ended after 30 seconds", flush=True)


def current(run):
    d = run.d
    d.post("/clipboard", {"text": "before the links"})
    before = run.clipboard()
    start_entry(d, 0)
    [sender] = run.shows("Sender", 1)

    # The sender has no network. The question shows the program, the place and the whole address.
    run.focus(sender)
    run.key("1")
    d.control(tag="link:open", timeout=30)
    d.screen("question")
    place = d.controls(tag="link:place")
    address = d.controls(tag="link:address")
    assert [c["label"] for c in place] == ["one.example"], place
    shown = "".join(c["label"] for c in address).replace("\n", "")
    assert shown.startswith("https://one.example/path?data="), address
    assert ADDRESSES["1"].startswith(shown), address
    # No key reaches the program while the question is open.
    run.key("2")
    d.press(tag="link:cancel")
    run.wait("no question", lambda: not run.question())
    run.quiet("a refused link")
    assert not run.of("Reader")
    assert run.clipboard() == before, run.clipboard()
    print("PASS the question showed the address, and Cancel opened nothing", flush=True)

    dialog_first(run, sender)

    # The program does not run yet. It starts with the address.
    # A click in the first second belongs to something else, for example to a double click.
    run.focus(sender)
    run.key("2")
    run.answer_early("click")
    run.quiet_question("a click in the first second")
    d.press(tag="link:cancel")
    run.wait("no question", lambda: not run.question())
    run.focus(sender)
    run.key("2")
    run.answer_early("press")
    run.quiet_question("a press in the first second")
    print("PASS a click from before the question answered nothing", flush=True)
    d.press(tag="link:open", timeout=30)
    [first] = run.shows("Reader", 1)
    # It runs now. It gets the next address in the same session.
    session = windows(d)[first]
    run.focus(sender)
    run.key("3")
    d.press(tag="link:allow", timeout=30)
    both = run.shows("Reader", 2)
    assert len({w["session_surface"] for w in both.values()}) == 1, both
    [second] = both.keys() - {first}
    run.wait("the browser in front", lambda: windows(d)[second]["focused"])
    # The person allowed this pair for the session.
    run.focus(sender)
    run.key("4")
    three = run.shows("Reader", 3)
    assert not run.question()
    assert run.clipboard() == before, run.clipboard()
    d.screen("three-links")
    print("PASS links started the program and then went to the running session", flush=True)

    # Links that the desktop refuses. The first one comes seven seconds after the key.
    for key, label in ((LATE, "a link without a recent key"), ("6", "a long address"), ("7", "an address with an unclear host")):
        run.focus(sender)
        run.key(key)
        run.quiet(label, 9 if key == LATE else 2)
    run.focus(sender)
    run.key("8")
    run.quiet("a mail address without a mail program")
    d.screen("no-mail-program")
    print("PASS the desktop refused the wrong links", flush=True)

    # The person takes another program for web pages. Its image comes from an older builder.
    d.post("/intents/default", {"media": "x-scheme-handler/https", "verb": "view", "target": "container:older/webview"})
    # It gets a page with the address as a copied file. It takes no second file while it runs, and it
    # has no saved home. So the second link starts it a second time.
    for number, key in enumerate(("2", "3"), 1):
        run.focus(sender)
        run.key(key)
        d.press(tag="link:open", timeout=30)
        old = run.shows("Older reader", number)
    assert len({w["session_surface"] for w in old.values()}) == 2, old
    d.screen("older-image")
    print("PASS an older image got a page for each link", flush=True)
    run.leave("Older reader")

    # A file goes to a program that runs. The program has no network and no question.
    run.open_file("desktop/letters")
    run.shows("Letters", 1)
    open_with(run)
    letters = run.shows("Letters", 2)
    d.post("/desktop", {"action": "close", "app": "files"})
    assert len({w["session_surface"] for w in letters.values()}) == 1, letters
    print("PASS a running program got a second file", flush=True)
    kept_memory(run, letters)

    for program in ("Letters", "Older reader", "Reader", "Sender"):
        run.leave(program)
    run.wait("the output of the sender", lambda: "SENT 8 code" in run.text(), 30)
    log = run.text()
    got = re.findall(r"GOT again=(\d) link=(\S*) file=(\S*)", log)
    links = [(again, link) for again, link, _ in got if link]
    assert links == [("0", ADDRESSES["2"]), ("1", ADDRESSES["3"]), ("1", ADDRESSES["4"])], got
    files = [(again, Path(name).name) for again, _, name in got if name.endswith("note.txt")]
    # Letters got three of them in one session. The older program got one in its fresh start.
    assert sorted(files) == [("0", "note.txt")] * 2 + [("1", "note.txt")] * 2, got
    pages = re.findall(r"file=\S*\.html\r?\n.*?TEXT (.*)", log)
    assert len(pages) == 2 and all(any(ADDRESSES[key] in page for page in pages) for key in "23"), (got, pages)
    sent = dict(re.findall(r"SENT (\d) code (\d+)", log))
    assert sent == {"1": "0", "2": "0", "3": "0", "4": "0", "5": "4", "6": "4", "7": "4", "8": "0",
                    "9": "0"}, sent
    assert run.clipboard() == before, run.clipboard()
    wait_released(d)
    print("PASS each program got its own address", flush=True)


def old_desktop(run):
    d = run.d
    d.post("/clipboard", {"text": "before the links"})
    before = run.clipboard()
    start_entry(d, 0)
    [sender] = run.shows("Sender", 1)
    run.focus(sender)
    run.key("2")
    run.quiet("a desktop without links", 3)
    assert run.clipboard() == before, run.clipboard()
    run.leave("Sender")
    run.wait("the output of the sender", lambda: "SENT 2 code 4" in run.text(), 30)
    assert "this desktop cannot open links" in run.text(), run.text()[-3000:]
    print("PASS an old desktop refused the link and kept the guest", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("efi", "kernel", "app-kernel", "initrd", "bundle", "capture"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--old-desktop", action="store_true")
    args = parser.parse_args()
    args.capture.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="cranos-links-") as directory:
        tmp = Path(directory)
        new, old = images(tmp, args.bundle)
        cfg, esp, disk = tmp / "LINUX.CFG", tmp / "esp.img", tmp / "disk.img"
        cfg.write_text(catalog())
        note = tmp / "note.txt"
        note.write_text("a note of the person\n")
        build_image(str(args.efi), str(esp), None,
                    extra_esp_files=[("CRANOSBL.CPO", str(args.initrd)), ("LINUX.CFG", str(cfg))])
        build_gpt_ext4_disk(str(new), str(disk), str(tmp / "root"), kernel=str(args.kernel),
                            others={"cranos/older.img": old, "cranos/vmlinuz-cranos-app": args.app_kernel,
                                    "cranos/note.txt": note})
        exercise = old_desktop if args.old_desktop else current
        try:
            probe(tmp, esp, model_disk=disk, memory_mib=8192, cpus=4,
                  exercise=lambda port: exercise(Links(CranosClient("127.0.0.1", port), tmp / "serial.log",
                                                       args.capture)))
        finally:
            shutil.copyfile(tmp / "serial.log", args.capture / "serial.log")


if __name__ == "__main__":
    main()
