#!/usr/bin/env python3
"""Check idle Linux time under CranOS on a host with KVM and nested AMD SVM."""
import argparse
import json
from pathlib import Path
import re
import secrets
import tempfile
import time

from cranos_ctl import CranosClient
from make_usb_image import build_image
from test_ext4_boot import build_gpt_ext4_disk
from test_task_boot import probe


def check(client, image):
    def execute(command):
        args = dict(action="run", blk=f"vol0:/cranos/{image.name}", mem_mib=384, inputs="", cmd=command)
        start = time.monotonic()
        code, data = client.post_json("/tool", dict(name="vm_exec", args=args), timeout=60)
        elapsed = time.monotonic() - start
        assert code == 200, code
        result = json.loads(data)["result"]
        assert "exit_status=0 " in result and "arena_bytes_after=0" in result, result[:512]
        exits = int(re.search(r" exits=(\d+) ", result)[1])
        assert "CLOCK_DONE" in result, result[:512]
        print(f"Linux job took {elapsed:.3f} seconds with {exits} exits", flush=True)
        return elapsed, exits

    # Subtract VM startup. A busy guest could otherwise hide a fast clock.
    execute("echo CLOCK_DONE")
    base, base_exits = execute("echo CLOCK_DONE")
    delayed, exits = execute("sleep 3 && echo CLOCK_DONE")
    elapsed = delayed - base
    print(f"Three second sleep added {elapsed:.3f} seconds and {exits - base_exits} exits", flush=True)
    assert 2.25 < elapsed < 4.5, "guest sleep differs from elapsed host time"
    # A 300 Hz guest needs far fewer than 100 PIT/PIC exits per idle tick.
    assert exits - base_exits < 90_000, "excess VM exits during an idle sleep"
    execute("echo CLOCK_DONE")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for arg in ("efi", "kernel", "initrd", "image"):
        p.add_argument("--" + arg, type=Path, required=True)
    args = p.parse_args()
    with tempfile.TemporaryDirectory() as folder:
        root = Path(folder)
        token = secrets.token_hex(32)
        disk, boot = root / "data.img", root / "esp.img"
        build_gpt_ext4_disk(str(args.image), str(disk), str(root / "root"), kernel=str(args.kernel))
        build_image(str(args.efi), str(boot), None, token=token,
                    extra_esp_files=[("CRANOSBL.CPO", str(args.initrd))],
                    net_cfg="ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3")
        probe(root, boot, model_disk=disk, console_token=token,
              exercise=lambda port: check(CranosClient("127.0.0.1", port, token=token), args.image))


if __name__ == "__main__":
    main()
