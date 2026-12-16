#!/usr/bin/env python3
"""Boot a trial kernel and verify rollback after an incomplete update."""
import argparse
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory

from make_usb_image import build_image
from test_boot_timing import check
from test_task_boot import probe


def run(efi, kernel, app, truncated):
    with TemporaryDirectory() as directory:
        tmp = Path(directory)
        slot = tmp / "trial.elf"
        image = tmp / "boot.img"
        meta = tmp / "SLOTB.MET"
        manifest = tmp / "APPS.TXT"
        manifest.write_text("PACE.ELF Frames\n")
        # Keep the metadata consistent so a partial image reaches the ELF
        # loader. A checksum failure exercises a different rollback path.
        data = kernel.read_bytes()
        if truncated:
            data = data[:256 * 1024]
        slot.write_bytes(data)
        meta.write_text(f"tries=1\npromoted=0\nsize={len(data)}\nsha256={sha256(data).hexdigest()}\n")
        build_image(str(efi), str(image), None, slot_b=str(slot), slot_b_meta=str(meta),
                    extra_esp_files=[("APPS.TXT", str(manifest)), ("PACE.ELF", str(app))],
                    net_cfg="ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3")
        log = tmp / "serial.log"
        probe(tmp, image, virtual_clock=True, exercise=lambda port: check(port, log))
        text = log.read_text(errors="replace")
        assert "Booting verified Slot B" in text
        if truncated:
            assert "Slot B ELF failed" in text and "[boot] Active slot=A" in text
        else:
            assert "[boot] Active slot=B watchdog=120s" in text
        print("PASS", "rollback to A" if truncated else "trial B", "launcher and process")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("--efi", "--kernel", "--app"):
        parser.add_argument(flag, required=True, type=Path)
    args = parser.parse_args()
    for truncated in (False, True):
        run(args.efi, args.kernel, args.app, truncated)
