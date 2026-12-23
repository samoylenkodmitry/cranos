#!/usr/bin/env python3
"""Drive the trusted desktop controls with disposable NVMe media in KVM."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import struct
import tempfile
import time

from cranos_ctl import CranosClient
from make_data_volume import create
from make_usb_image import build_image
from test_rust_app import Desktop
from test_storage_boot import NEW, RESTORED, SCALE, check, wait_for_result
from test_task_boot import probe

KVM = os.access("/dev/kvm", os.R_OK | os.W_OK)
VALUE = "Новый файл".encode()
# Press the buttons of the file dialog with the real pointer. No API can mint grants.
# Each entry gives the possible starts of a button label.
SWITCH = ("Show current", "Show backup")
COPY = ("Back up", "Restore")
SHARE = ("Allow ",)
REVOKE = ("Revoke ",)
CLOSE = ("Close",)
# The reader paints its state as one solid color.
DENIED = (255, 0, 0)
DELIVERED = (0, 255, 0)
RETIRED = (255, 0, 255)


def painted(bmp, rgb):
    """Look for the state color of the receiver in the part that no other window covers."""
    off, _, w, height = struct.unpack_from("<IIii", bmp, 10)
    pitch = (w * 3 + 3) & ~3
    # Look for 16 desktop pixels of solid color. Each BMP sample averages a
    # SCALE by SCALE block.
    needle = bytes(reversed(rgb)) * (16 // SCALE)
    # The owner also paints green when it reads its own file on the second boot.
    left, top, right, bottom = 360, 200, 400, 320
    for y in range(top // SCALE, min(bottom // SCALE, abs(height))):
        start = off + (height - 1 - y if height > 0 else y) * pitch
        x = bmp.find(needle, start + left // SCALE * 3, start + min(right // SCALE, w) * 3)
        if x >= 0 and (x - start) % 3 == 0:
            return True
    return False


class Session:
    def __init__(self, port, capture):
        self.d = Desktop(CranosClient("127.0.0.1", port), capture)
        self.apps = [a for a in self.app("list") if a["kind"] == "Process"]

    def app(self, action, item=None):
        args = {"action": action}
        if item:
            args.update({key: item[key] for key in ("handle", "run", "surface")})
        result = self.d.post("/tool", {"name": "application", "args": args})["result"]
        assert not result.startswith("error:"), result
        return json.loads(result)

    def wait(self, run, pending=False, after=0):
        end = time.monotonic() + 25
        while True:
            m = self.app("metrics", run)
            if pending:
                if m["waiting_for_io"] and m["io_polls"] > 3:
                    return m
            elif m["presented"] > after and not m["pending"]:
                return m
            assert time.monotonic() < end, m
            time.sleep(0.015)

    def open(self, index):
        run = self.app("open", self.apps[index])
        self.wait(run)
        return run

    def find(self, names, label, timeout=15):
        """Wait for a button of the file dialog."""
        end = time.monotonic() + timeout
        while True:
            found = self.d.controls(window="File access", clickable=True, reachable=True)
            for c in found:
                if c["label"].startswith(names):
                    self.d.screen(label, scale=SCALE, settle=0)
                    return self.d.center(c)
            if time.monotonic() >= end:
                # Keep the dialog's status text legible if a control never appears.
                self.d.screen(label + "-timeout", settle=0)
                raise AssertionError((label, names, "visible controls", [c["label"] for c in found]))
            time.sleep(0.05)

    def receives(self, color, label, timeout=15):
        """Wait for the state color of the receiver."""
        end = time.monotonic() + timeout
        while not painted(self.d.screen(label, scale=SCALE), color):
            if time.monotonic() >= end:
                self.d.screen(label + "-timeout", settle=0)
                raise AssertionError((label, color))

    def click(self, names, label):
        self.d.click(self.find(names, label))

    def files(self, owner):
        """Open the file dialog of one app with the button in its title bar."""
        self.d.press(tag="app:files", owner=f"app:{owner['surface']}")

    def transfer(self, owner, restore):
        label = "restore" if restore else "backup"
        self.files(owner)
        if restore:
            self.click(SWITCH, label + "-current")
        self.click(COPY, label + "-choice")
        # The switch becomes available again after the readback finishes.
        self.find(SWITCH, label + "-done")
        self.click(CLOSE, label + "-close")


def exercise(port, capture, phase):
    s = Session(port, capture)
    owner = s.open(0)
    # A failed private write also presents a frame. Check the reply before
    # opening File access, where an empty directory has no Back up button.
    # Restore starts with the selection-only reader on a blank disk.
    if phase != "restore":
        wait_for_result(s.d, s.app, owner, phase, 0, NEW if phase == "backup" else RESTORED)
    if phase in ("backup", "restore"):
        s.transfer(owner, phase == "restore")
        s.app("stop", owner)
        return

    reader = s.open(1)
    s.receives(DENIED, "before-grant")
    if KVM:
        s.files(owner)
        s.click(SHARE, "grant")
        waiting = s.wait(reader, pending=True)
        s.click(REVOKE, "pending-revoke")
        # The file dialog covers the reader. The compositor can defer a
        # published frame until the reader becomes visible again.
        s.click(CLOSE, "after-revoke")
        done = s.wait(reader, after=waiting["presented"])
        assert done["frames"] >= waiting["frames"] + 2, (waiting, done)
        # This reader would stay purple after ever receiving a successful read.
        s.receives(DENIED, "cancelled")
        print("PASS revoked an in-flight shared read before delivery", flush=True)
    else:
        done = s.wait(reader)
    s.files(owner)
    s.click(SHARE, "allow")
    s.click(CLOSE, "delivery")
    s.wait(reader, after=done["presented"])
    s.receives(DELIVERED, "received")
    s.files(owner)
    s.click(REVOKE, "revoke")
    s.click(CLOSE, "revoked")
    s.receives(RETIRED, "lost-access")
    s.files(owner)
    s.click(SHARE, "again")
    s.click(CLOSE, "granted-again")
    s.receives(DELIVERED, "received-again")
    s.app("stop", reader)
    replacement = s.open(1)
    s.receives(DENIED, "restart")
    s.app("stop", replacement)
    s.app("stop", owner)
    print("PASS only the live receiver can read the selected document", flush=True)


def run(args):
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        live, archive, fresh = [tmp / name for name in ("live.img", "archive.img", "fresh.img")]
        source_id, archive_id, fresh_id = map(create, (live, archive, fresh))
        config = tmp / "DATA.CFG"
        backup = tmp / "BACKUP.ID"
        manifest = tmp / "APPS.TXT"
        backup.write_text(archive_id + "\n")

        def boot(phase, volume, uid, names, extra=(), bps=None):
            files = [("DATA.CFG", str(config)), ("APPS.TXT", str(manifest))]
            if extra:
                files.append(("BACKUP.ID", str(backup)))
            files.extend((name, str(path)) for name, path in names)
            manifest.write_text("".join(f"{name} Files\n" for name, _ in names))
            config.write_text(uid + "\n" + "".join(
                f"{i} {name} {hashlib.sha256(path.read_bytes()).hexdigest()}\n"
                for i, (name, path) in enumerate(names)))
            image = tmp / (phase + ".img")
            build_image(str(args.efi), str(image), None, extra_esp_files=files,
                        net_cfg="ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3")
            def test(port):
                if phase == "reopen":
                    return check(port, args.capture, phase, [RESTORED])
                exercise(port, args.capture, phase)
            # Keep the private and backup disk flushes on the same TCG clock
            # policy as the standalone private storage test.
            probe(tmp, image, model_disk=volume, volumes=extra, disk_bps=bps if KVM else None,
                  virtual_clock=True, fast_forward_idle=False, exercise=test)

        owner = ("ONE.ELF", args.app)
        boot("backup", live, source_id, [owner], [archive])
        saved = archive.read_bytes()
        original = live.read_bytes()
        assert saved.count(VALUE) == original.count(VALUE) == 1
        assert archive_id != source_id and saved != original
        print("PASS backup on independent NVMe", flush=True)
        boot("share", live, source_id, [owner, ("TWO.ELF", args.reader)], bps=65536)
        assert live.read_bytes() == original
        # An updated reader with the same registered filename makes no automatic writes.
        # The original data disk is absent for both the restore and the next boot.
        boot("restore", fresh, fresh_id, [("ONE.ELF", args.reader)], [archive])
        restored = fresh.read_bytes()
        assert restored.count(VALUE) == 1 and archive.read_bytes() == saved
        boot("reopen", fresh, fresh_id, [owner])
        assert fresh.read_bytes() == restored
        print("PASS restored onto blank storage and reopened with no backup attached")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("efi", "app", "reader", "capture"):
        parser.add_argument("--" + field, type=Path, required=True)
    options = parser.parse_args()
    options.capture.mkdir(exist_ok=True)
    run(options)
