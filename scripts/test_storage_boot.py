#!/usr/bin/env python3
"""Verify separate process storage across fresh ESPs and a missing disk."""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import tempfile
import time

from cranos_ctl import CranosClient
from make_data_volume import PAGE, create
from make_usb_image import build_image
from test_rust_app import Desktop
from test_task_boot import probe

# BGR values published by the fixture after receiving a service reply.
NEW = b"\xff\x00\x00"
RESTORED = b"\x00\xff\x00"
DENIED = b"\x00\x00\xff"
MISSING_DISK = b"\x00\xff\xff"
IO_ERROR = b"\xff\x00\xff"
BANK = 17 * PAGE
# Each fixture fills a 256 x 128 surface with one color. Check 20 solid
# samples across its interior with a sixteenth of the bitmap payload.
SCALE = 4


def wait_for_result(d, app, run, phase, i, color):
    end = time.monotonic() + 30
    while True:
        # A stopped run cannot present a frame. Query its run ID before
        # transferring a desktop bitmap, including on a repaint retry.
        metrics = app("metrics", run)
        if not metrics["presented"]:
            assert time.monotonic() < end, (phase, i, metrics)
            time.sleep(0.015)
            continue
        bmp = d.screen(f"{phase}-{i}", scale=SCALE, settle=0)
        off, _, width, height = struct.unpack_from("<IIii", bmp, 10)
        pitch = (width * 3 + 3) & ~3
        x, y = (205 + i * 50) // SCALE, (208 + i * 50) // SCALE
        pos = off + (height - 1 - y if height > 0 else y) * pitch + x * 3
        if bmp[pos:pos + 60] == color * 20:
            break
        assert bmp[pos:pos + 60] != IO_ERROR * 20, (phase, i, "private file I/O error", metrics)
        assert time.monotonic() < end, (phase, i, bmp[pos:pos + 3], color)
        time.sleep(0.015)


def check(port, capture, phase, expected):
    d = Desktop(CranosClient("127.0.0.1", port), capture)

    def app(action, item=None):
        args = {"action": action}
        if item:
            args.update({key: item[key] for key in ("handle", "run", "surface")})
        result = d.post("/tool", {"name": "application", "args": args})["result"]
        assert not result.startswith("error:"), (phase, args, result)
        return json.loads(result)

    assert not d.get("/health")["model"]
    items = [a for a in app("list") if a["kind"] == "Process"]
    assert len(items) == len(expected)
    for i, (item, color) in enumerate(zip(items, expected)):
        run = app("open", item)
        assert run["surface"]
        wait_for_result(d, app, run, phase, i, color)
        assert not app("stop", run)["run"]
    print("PASS", phase, [c.hex() for c in expected], flush=True)


def run(args):
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        data = tmp / "private.img"
        uid = create(data)
        # Slot 3 has one corrupt bank and one blank bank. A read must
        # report an I/O error without treating the slot as a new directory.
        with data.open("r+b") as disk:
            disk.seek(PAGE + 3 * 2 * BANK)
            disk.write(b"X")
        before = data.read_bytes()
        try:
            create(data)
        except FileExistsError:
            assert data.read_bytes() == before
        else:
            raise AssertionError("provisioner replaced an existing volume")
        names = ("ONE.ELF", "TWO.ELF", "THREE.ELF", "FOUR.ELF")
        manifest = tmp / "APPS.TXT"
        cfg = tmp / "DATA.CFG"
        digest = hashlib.sha256(args.app.read_bytes()).hexdigest()
        bad = "0" * 64

        def boot(label, disk, colors, revoke=False):
            apps = names[:len(colors)]
            grants = (bad if revoke else digest, digest, bad, digest)
            manifest.write_text("".join(f"{name} Example\n" for name in apps))
            files = [("APPS.TXT", str(manifest)), ("DATA.CFG", str(cfg))]
            files += [(name, str(args.app)) for name in apps]
            cfg.write_text(uid + "\n" + "".join(
                f"{i} {name} {grants[i]}\n" for i, name in enumerate(apps)))
            image = tmp / (label + ".img")
            build_image(str(args.efi), str(image), None, extra_esp_files=files,
                        net_cfg="ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3")
            # A flush waits on host disk I/O. Fast-forwarding an idle TCG
            # guest can expire its three-second NVMe deadline during that wait.
            probe(tmp, image, model_disk=disk, virtual_clock=True, fast_forward_idle=False,
                  exercise=lambda port: check(port, args.capture, label, colors))

        boot("new", data, [NEW, NEW, DENIED])
        written = data.read_bytes()
        assert written.count("Новый файл".encode()) == 2
        assert written[:PAGE] == before[:PAGE]
        assert written[PAGE + 4 * BANK:] == before[PAGE + 4 * BANK:]
        boot("restore", data, [RESTORED, RESTORED, DENIED])
        assert data.read_bytes() == written
        boot("detached", None, [MISSING_DISK, MISSING_DISK, DENIED])
        boot("reattach", data, [DENIED, RESTORED, DENIED, IO_ERROR], revoke=True)
        assert data.read_bytes() == written
        print("PASS private slots, fresh boot media, detached disk, revoked grant and corrupt bank")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for option in ("efi", "app", "capture"):
        p.add_argument("--" + option, required=True, type=Path)
    args = p.parse_args()
    args.capture.mkdir(exist_ok=True)
    run(args)
