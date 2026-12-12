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
from make_data_volume import create
from make_usb_image import build_image
from test_rust_app import Desktop
from test_task_boot import probe

# BGR values published by the fixture after receiving a service reply.
NEW = b"\xff\x00\x00"
RESTORED = b"\x00\xff\x00"
DENIED = b"\x00\x00\xff"
MISSING_DISK = b"\x00\xff\xff"


def check(port, capture, phase, expected):
    d = Desktop(CranosClient("127.0.0.1", port), capture)

    def app(action, item=None):
        args = {"action": action}
        if item:
            args.update({key: item[key] for key in ("handle", "run", "surface")})
        result = d.post("/tool", {"name": "application", "args": args})["result"]
        assert not result.startswith("error:"), result
        return json.loads(result)

    assert not d.get("/health")["model"]
    items = [a for a in app("list") if a["kind"] == "Process"]
    assert len(items) == len(expected)
    for i, (item, color) in enumerate(zip(items, expected)):
        run = app("open", item)
        assert run["surface"]
        end = time.monotonic() + 30
        while True:
            bmp = d.screen(f"{phase}-{i}")
            off, _, width, height = struct.unpack_from("<IIii", bmp, 10)
            pitch = (width * 3 + 3) & ~3
            x, y = 205 + i * 50, 208 + i * 50
            pos = off + (height - 1 - y if height > 0 else y) * pitch + x * 3
            if bmp[pos:pos + 60] == color * 20:
                break
            assert time.monotonic() < end, (phase, i, bmp[pos:pos + 3], color)
        assert not app("stop", run)["run"]
    print("PASS", phase, [c.hex() for c in expected], flush=True)


def run(args):
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        data = tmp / "private.img"
        uid = create(data)
        before = data.read_bytes()
        try:
            create(data)
        except FileExistsError:
            assert data.read_bytes() == before
        else:
            raise AssertionError("provisioner replaced an existing volume")
        names = ("ONE.ELF", "TWO.ELF", "THREE.ELF")
        manifest = tmp / "APPS.TXT"
        manifest.write_text("".join(f"{name} Example\n" for name in names))
        cfg = tmp / "DATA.CFG"
        digest = hashlib.sha256(args.app.read_bytes()).hexdigest()
        files = [("APPS.TXT", str(manifest)), ("DATA.CFG", str(cfg))]
        files += [(name, str(args.app)) for name in names]
        bad = "0" * 64

        def boot(label, disk, colors, revoke=False):
            cfg.write_text(f"{uid}\n0 ONE.ELF {bad if revoke else digest}\n"
                           f"1 TWO.ELF {digest}\n2 THREE.ELF {bad}\n")
            image = tmp / (label + ".img")
            build_image(str(args.efi), str(image), None, extra_esp_files=files,
                        net_cfg="ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3")
            probe(tmp, image, model_disk=disk, virtual_clock=True,
                  exercise=lambda port: check(port, args.capture, label, colors))

        boot("new", data, [NEW, NEW, DENIED])
        written = data.read_bytes()
        assert written.count("Новый файл".encode()) == 2
        assert written[:4096] == before[:4096]
        assert written[4096 + 4 * 17 * 4096:] == before[4096 + 4 * 17 * 4096:]
        boot("restore", data, [RESTORED, RESTORED, DENIED])
        assert data.read_bytes() == written
        boot("detached", None, [MISSING_DISK, MISSING_DISK, DENIED])
        boot("reattach", data, [DENIED, RESTORED, DENIED], revoke=True)
        assert data.read_bytes() == written
        print("PASS private slots, fresh boot media, detached disk and revoked grant")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for option in ("efi", "app", "capture"):
        p.add_argument("--" + option, required=True, type=Path)
    args = p.parse_args()
    args.capture.mkdir(exist_ok=True)
    run(args)
