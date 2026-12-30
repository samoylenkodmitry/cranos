#!/usr/bin/env python3
"""Use a program of the App Installer as the first act after a start.

--image is an image from the App Installer with Firefox and KeePassXC in one container. It keeps its
place in cranos/images on a volume. The launcher and the dock show the picture of the program. The
desktop knows the file types of the program. Firefox opens a file and a link before any other program
started the storage service. A web server of this test sees what Firefox opened.
In two cases a volume with btrfs holds the image. Only the storage service reads this volume, so the
file waits for the service. In two cases the ESP has no storage service at all. One case ends Firefox
and starts it again. The new session has to read the page at its old address, as a restored tab does.
The test runs on Linux with KVM and nested SVM, debugfs, mkfs.btrfs and unshare. It needs no GPU."""
import argparse
from collections import Counter
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.parse

from cranos_ctl import CranosClient
from make_usb_image import build_image
from test_dock_boot import pixel
from test_ext4_boot import build_gpt_ext4_disk
import test_guest_links_boot as links
from test_pooled_vfs_boot import build_storage_initrd
from test_task_boot import probe

# A guest reaches only public addresses. This one belongs to the test, because the test runs in its own
# network without a way out.
SERVER = "11.22.33.44"
OWN_NET = "CRANOS_TEST_OWN_NET"
NET = "ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3"
PROGRAMS = ("pkg_firefox/firefox", "pkg_firefox/keepassxc")
FIREFOX = "container:pkg_firefox/firefox"
CATALOG = """pkg_firefox firefox+web+share=firefox+home=dir:/vol0/cranos/homes/pkg_firefox Firefox
#group-home
pkg_firefox keepassxc+web+share=firefox KeePassXC
desktop sender Sender
"""
FOLDER = "vol0:/cranos/docs"


class Web:
    """The web server of the test."""

    def __init__(self):
        web = self
        self.asked = []

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                web.asked.append(self.path)
                self.send_response(200)
                self.send_header("Content-Type", "text/html")
                self.end_headers()
                self.wfile.write(b"<title>Seen</title>seen")

            def log_message(self, *_):
                pass

        self.server = ThreadingHTTPServer((SERVER, 80), Handler)
        self.address = f"http://{SERVER}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def saw(self, start):
        return [path for path in self.asked if path.startswith(start)]


def colors(image, program):
    """The strongest colors in the picture of a program."""
    with tempfile.TemporaryDirectory() as folder:
        icon = Path(folder) / "icon"
        subprocess.run(["debugfs", "-R", f"dump /apps/{program}.icon {icon}", image], check=True, capture_output=True)
        data = icon.read_bytes()[16:]
    points = [tuple(data[at:at + 3]) for at in range(0, len(data), 4) if data[at + 3] == 255]
    strong = Counter(tuple(c // 32 * 32 + 16 for c in p) for p in points if max(p) - min(p) > 100)
    return [color for color, _ in strong.most_common(3)]


class Person(links.Links):
    def __init__(self, port, log, capture, web, image):
        super().__init__(CranosClient("127.0.0.1", port), log, capture)
        self.web, self.image = web, image

    def service(self):
        return self.d.get("/storage/service")["state"]

    def message(self):
        return " ".join(c["label"] for c in self.d.controls(window="__toast"))

    def pictures(self):
        """The launcher and the dock show the pictures before the storage service runs."""
        d = self.d
        self.wait("the pictures", lambda: set(PROGRAMS) <= set(d.get("/desktop")["pictures"]), 40)
        d.post("/config", {"dock": ["builtin:files", FIREFOX]})
        d.press(tag="dock:launcher")
        self.shows_picture("launcher", d.control(tag="launcher:container:0"))
        self.key("Escape")
        self.wait("no launcher", lambda: not d.controls(tag="launcher:search"))
        self.shows_picture("dock", d.control(tag=f"dock:{FIREFOX}"))
        print("PASS the launcher and the dock show the picture of the program", flush=True)

    def shows_picture(self, place, control):
        bmp = self.d.client.get("/screen.bmp?scale=1")[0]
        self.d.screen(place)
        x, y, w, h = (round(control[key]) for key in ("x", "y", "w", "h"))
        wanted = colors(self.image, "firefox")
        found = sum(any(max(abs(a - b) for a, b in zip(pixel(bmp, column, row), color)) < 32 for color in wanted)
                    for row in range(y, y + h) for column in range(x, x + w))
        assert found >= 40, (place, control, wanted, found)

    def types(self):
        """The desktop knows the types from the package. Without the list, Firefox does not fit a text."""
        for name in ("photo.png", "page.html", "note.txt"):
            path = urllib.parse.quote(f"{FOLDER}/{name}", safe="")
            found = [c for c in self.d.get(f"/intents?path={path}")["candidates"] if c["target"].startswith("container:")]
            fits = [c["target"] for c in found if "zero-copy" in c["detail"]]
            assert fits == [FIREFOX] == [found[0]["target"]], (name, found)
        print("PASS the desktop knows the file types of the installed programs", flush=True)

    def open_page(self):
        began = time.monotonic()
        reply = self.d.post("/files/open", {"path": f"{FOLDER}/page.html", "target": FIREFOX})
        assert time.monotonic() - began < 3, (time.monotonic() - began, reply)
        return reply

    def opened(self, start):
        [path] = self.wait(f"{start} in Firefox", lambda: self.web.saw(start), 300)[:1]
        self.d.screen(start.strip("/"))
        return urllib.parse.unquote(path)

    def is_grant(self, path):
        assert "file:///grants/" in path, path
        assert "copy of a file" not in self.text()

    def refuses(self, *words):
        """The person reads why, and nothing starts."""
        self.wait(f"a message with {words}", lambda: all(word in self.message() for word in words), 60)
        print(f"  the message: {self.message()}", flush=True)
        self.d.screen("refused")
        time.sleep(5)
        assert not self.of("Firefox") and not self.web.asked, self.web.asked
        assert "copy of a file" not in self.text(), self.text()[-3000:]


def file_first(run):
    run.pictures()
    run.types()
    assert run.service() == "stopped", run.service()
    reply = run.open_page()
    assert reply["ok"], reply
    run.is_grant(run.opened("/file"))
    print("PASS Firefox opened the file itself as the first act after the start", flush=True)


def page_again(run):
    d = run.d
    assert run.open_page()["ok"]
    path = run.opened("/file")
    run.is_grant(path)
    active = lambda: d.get("/vm/window")["active"]
    # Firefox ends with its last tab, so CranOS keeps no memory of it. The next start is a new session.
    end = time.monotonic() + 120
    while active():
        assert time.monotonic() < end, d.get("/vm/window")
        d.post("/input", {"type": "key", "code": "w", "ctrl": True})
        time.sleep(3)
    links.start_entry(d, 0, saved=True)
    run.wait("the next start of Firefox", active, 120)
    end = time.monotonic() + 180
    # Firefox takes no key while it starts.
    while len(run.web.saw("/file")) < 2:
        assert time.monotonic() < end, run.web.asked
        d.post("/input", {"type": "key", "code": "l", "ctrl": True})
        time.sleep(1)
        d.post("/input", {"type": "text", "text": path.split("from=")[1]})
        time.sleep(1)
        run.key("Enter")
        time.sleep(8)
        d.screen("again")
    assert "forked 'app:pkg_firefox" not in run.text(), "this was no new session"
    assert urllib.parse.unquote(run.web.saw("/file")[1]) == path, run.web.asked
    print("PASS a new session of Firefox reads the page at its old address", flush=True)


def link_first(run):
    links.start_entry(run.d, 2)
    [sender] = run.shows("Sender", 1)
    run.focus(sender)
    assert run.service() == "stopped", run.service()
    run.key("2")
    run.d.press(tag="link:open", timeout=30)
    run.opened("/link")
    print("PASS Firefox opened a link as the first act after the start", flush=True)


def no_service(run):
    run.pictures()
    run.open_page()
    run.refuses("Firefox", "torage")
    print("PASS without the storage service the desktop says why, and makes no copy", flush=True)


def other_volume(run):
    run.d.post("/desktop", {"action": "open", "app": "files"})
    assert run.service() == "stopped", run.service()
    reply = run.open_page()
    assert reply["ok"] and "storage service" in reply["detail"], reply
    waits = "page.html opens in Firefox as soon as the storage service runs."
    run.wait("the text in Files", lambda: any(waits in c["label"] for c in run.d.controls()), 5)
    run.d.screen("waits")
    slowest = 0
    while run.service() != "ready":
        began = time.monotonic()
        run.d.get("/desktop")
        slowest = max(slowest, time.monotonic() - began)
        time.sleep(0.05)
    print(f"  the slowest answer of the desktop: {slowest * 1000:.0f} ms", flush=True)
    assert slowest < 1, slowest
    run.is_grant(run.opened("/file"))
    run.wait("the pictures", lambda: set(PROGRAMS) <= set(run.d.get("/desktop")["pictures"]), 40)
    run.types()
    print("PASS a file waited for the storage service and then opened in Firefox", flush=True)


def other_volume_no_service(run):
    run.open_page()
    run.refuses("Firefox could not open", "torage in Settings")
    print("PASS without the storage service a file on another volume does not open", flush=True)


CASES = {"file": (file_first, False, True), "link": (link_first, False, True), "again": (page_again, False, True),
         "no-service": (no_service, False, False), "volume": (other_volume, True, True),
         "volume-no-service": (other_volume_no_service, True, False)}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for key in ("efi", "kernel", "app-kernel", "storage-kernel", "initrd", "bundle", "image", "capture"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--case", choices=CASES, action="append")
    args = parser.parse_args()
    if OWN_NET not in os.environ:
        commands = f'ip link set lo up && ip address add {SERVER}/32 dev lo && exec "$@"'
        os.execvpe("unshare", ["unshare", "--map-root-user", "--net", "sh", "-c", commands, "sh",
                               sys.executable, "-u", "-B", *sys.argv], {**os.environ, OWN_NET: "1"})
    for name in args.case or CASES:
        exercise, other, service = CASES[name]
        capture = args.capture / name
        capture.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="cranos-installed-") as directory:
            tmp, web = Path(directory), Web()
            links.ADDRESSES["2"] = f"{web.address}/link"
            sender, _ = links.images(tmp, args.bundle)
            page, photo, note = tmp / "page.html", tmp / "photo.png", tmp / "note.txt"
            page.write_text(f"<!DOCTYPE html><title>Page</title><script>location = '{web.address}/file?from='"
                            " + encodeURIComponent(location.href)</script>\n")
            photo.write_bytes(b"\x89PNG\r\n\x1a\n" + bytes(64))
            note.write_text("a note\n")
            files = {"cranos/vmlinuz-cranos-app": args.app_kernel, "cranos/vmlinuz-cranos-storage": args.storage_kernel,
                     **{f"cranos/docs/{file.name}": file for file in (page, photo, note)}}
            volumes = []
            if other:
                tree, volume = tmp / "tree", tmp / "other.img"
                (tree / "cranos/images").mkdir(parents=True)
                shutil.copyfile(args.image, tree / "cranos/images/pkg_firefox.img")
                subprocess.run(["truncate", "-s", f"{args.image.stat().st_size + (1 << 30)}", volume], check=True)
                subprocess.run(["mkfs.btrfs", "-q", "--rootdir", tree, volume], check=True)
                shutil.rmtree(tree)
                volumes.append(volume)
            else:
                files["cranos/images/pkg_firefox.img"] = args.image
            disk, esp, cfg = tmp / "disk.img", tmp / "esp.img", tmp / "LINUX.CFG"
            build_gpt_ext4_disk(str(sender), str(disk), str(tmp / "root"), kernel=str(args.kernel), others=files)
            cfg.write_text(CATALOG)
            extra = [("CRANOSBL.CPO", str(args.initrd)), ("LINUX.CFG", str(cfg))]
            if service:
                build_storage_initrd(tmp / "STORAGE.CPO")
                extra.append(("STORAGE.CPO", str(tmp / "STORAGE.CPO")))
            build_image(str(args.efi), str(esp), None, extra_esp_files=extra, net_cfg=NET)
            print(f"== {name}", flush=True)
            try:
                probe(tmp, esp, model_disk=disk, volumes=volumes, memory_mib=12288, cpus=6, allow_web=True,
                      exercise=lambda port: exercise(Person(port, tmp / "serial.log", capture, web, args.image)))
            finally:
                web.server.shutdown()
                web.server.server_close()
                shutil.copyfile(tmp / "serial.log", capture / "serial.log")


if __name__ == "__main__":
    main()
