#!/usr/bin/env python3
"""Test the build registry to trial handoff with nested SVM and a disposable builder."""
import argparse
from hashlib import sha256
import json
from pathlib import Path
import re
import shutil
import subprocess
from tempfile import TemporaryDirectory

from cranos_ctl import CranosClient
from make_usb_image import build_image
from test_efi_slots import NETWORK, boot, expect, post
from test_ext4_boot import build_gpt_ext4_disk
from test_task_boot import probe


def run(tmp, args):
    # The Linux guest returns a prebuilt kernel as a declared artifact. The
    # trailer distinguishes it from the existing installation without a rebuild.
    kernel = args.kernel.read_bytes()
    original = sha256(kernel).hexdigest()
    candidate = tmp / "candidate.elf"
    candidate.write_bytes(kernel + b"-staging-regression-test")
    digest = sha256(candidate.read_bytes()).hexdigest()
    builder = tmp / "slotb_builder.img"
    shutil.copyfile(args.builder, builder)
    subprocess.run(["debugfs", "-w", "-R", "write candidate.elf /candidate.elf", builder.name],
                   cwd=tmp, check=True)
    disk = tmp / "builder.img"
    build_gpt_ext4_disk(str(builder), str(disk), str(tmp / "tree"), kernel=args.guest_kernel)

    image = tmp / "esp.img"
    meta = tmp / "SLOTB.MET"
    meta.write_text(f"tries=0\npromoted=1\nsize={len(kernel)}\nsha256={original}\n")
    build_image(str(args.efi), str(image), None, slot_b=str(args.kernel), slot_b_meta=str(meta),
                extra_esp_files=[("CRANOSBL.CPO", str(args.initrd))], net_cfg=NETWORK)

    def stage(port):
        client = CranosClient("127.0.0.1", port)
        before = json.loads(client.get("/boot/slots")[0])
        assert before["active_slot"] == "B" and before["promoted"], before

        def tool(name, **params):
            return post(client, "/tool", name=name, args=params)["result"]

        report = tool("vm_exec", action="run", inputs="", disk_mib=32,
                      cmd="cp /mnt/candidate.elf /work/out/candidate.elf",
                      kernel_output="candidate.elf")
        assert "exit_status=0" in report and digest in report, report[-700:]
        build_id = int(re.search(r"build_id=(\d+)", report)[1])
        wrong = tool("boot_slots", action="arm_last", build_id=build_id, artifact="wrong.elf")
        assert wrong.startswith("error:"), wrong
        staged = tool("boot_slots", action="arm_last", build_id=build_id,
                      artifact="candidate.elf", tries=1)
        assert digest in staged, staged
        post(client, "/boot/promote", 422)
        print("PASS build output identity and staging", len(kernel), flush=True)

    probe(tmp, image, model_disk=disk, exercise=stage)
    boot(tmp, image, lambda c, i: expect(i, "B", 2, digest, 0, True))
    boot(tmp, image, lambda c, i: expect(i, "Stable", 1, original))
    print("PASS managed update preserved legacy B after a failed trial")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("--efi", "--kernel", "--builder", "--initrd", "--guest-kernel"):
        parser.add_argument(flag, required=True, type=Path)
    with TemporaryDirectory() as folder:
        run(Path(folder), parser.parse_args())
