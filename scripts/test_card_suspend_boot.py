#!/usr/bin/env python3
"""Run the test of `gpu_service/build_suspend_test.py` in CranOS, in the emulator and without a card.

CranOS closes the session, runs the guest and restarts the computer. The text of the guest is on the boot disk
after the restart. The second run has too little time. Another core then restarts the computer in the middle of
the test. The lines up to this moment are on the disk.

The image must have the driver for the processor (`--software`), so this says nothing about a card."""
import argparse
import json
from pathlib import Path
import shutil
import tempfile
import time
import urllib.error

from cranos_ctl import CranosClient
from make_usb_image import build_image
from test_ext4_boot import build_gpt_ext4_disk
from test_task_boot import probe

READY = "[CRANOS_READY]"


def restarted(log, starts):
    end = time.monotonic() + 400
    while log.read_text(errors="replace").count(READY) <= starts:
        assert time.monotonic() < end, log.read_text(errors="replace")[-3000:]
        time.sleep(0.5)


def answer(client):
    end = time.monotonic() + 60
    while True:
        try:
            return client.get("/esp/read?path=/EFI/cranos/CARDTEST.TXT")[0].decode(errors="replace")
        except (OSError, urllib.error.URLError):
            assert time.monotonic() < end
            time.sleep(1)


def run(client, log, query, starts):
    begin = time.monotonic()
    status, text = client.post_json(f"/vm/card_test?{query}", {})
    assert status == 200 and json.loads(text)["ok"], text
    restarted(log, starts)
    print(f"{query}: the next start after {time.monotonic() - begin:.0f} s", flush=True)
    text = answer(client)
    print(text[:6000], flush=True)
    return text


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("efi", "kernel", "initrd", "image"):
        parser.add_argument(f"--{name}", required=True, type=Path)
    parser.add_argument("--work", type=Path, help="folder for the disks of the test")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(dir=args.work) as directory:
        tmp = Path(directory)
        build_image(str(args.efi), str(tmp / "esp.img"), None, extra_esp_files=[("CRANOSBL.CPO", str(args.initrd))])
        shutil.copyfile(args.image, tmp / "suspend-test.img")
        build_gpt_ext4_disk(str(tmp / "suspend-test.img"), str(tmp / "disk.img"), str(tmp / "root"),
                            kernel=str(args.kernel))

        def exercise(port):
            client, log = CranosClient("127.0.0.1", port), tmp / "serial.log"
            full = run(client, log, "seconds=300", 1)
            assert "suspend-test: answer: [suspend, reset=no: ok]" in full and '"exit_code"' in full, full
            assert full.count("programs go on: yes") >= 4, full
            cut = run(client, log, "seconds=300&limit=12", 2)
            assert "suspend-test: before: programs work: yes" in cut, cut
            assert "answer:" not in cut and '"exit_code"' not in cut, cut

        probe(tmp, tmp / "esp.img", model_disk=tmp / "disk.img", memory_mib=8192, cpus=4, exercise=exercise,
              allow_reboot=True)
    print("PASS CARD TEST")


if __name__ == "__main__":
    main()
