#!/usr/bin/env python3
"""Boot CranOS with software-gpu-service.img in KVM and verify the full shared-card compute channel.

Launches a live Venus app alongside the GPU-service micro-VM (`cranos_gpu_service` + `cranos_pfnmap.ko`
+ unprivileged `cranos_compute_worker --software`), then exercises:
  1. `POST /vm/card_smoke` twice in a row (CardOpen, CardQueue, CardTake Card+Shared+Window,
     cross-page GpuSysBuf RW+zero over pinned guest RAM, CRANOS_PFNMAP_IOC_WINDOW dma_buf import,
     CardGive, CardClose, and fresh link reopen).
  2. `POST /gpu/init` cleanly rejecting `software=true` without wedging `CardLink`.
  3. A third `POST /vm/card_smoke` proving the link stays healthy after software rejection.
  4. `POST /gpu/pause` and `POST /gpu/resume` while the Venus app stays alive and responsive.
  5. Clean Venus app close and GPU-service shutdown.
"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

from cranos_ctl import CranosClient
from linux_guest import start_entry, surfaces
from make_usb_image import build_image
from test_base_template_boot import build_multi_image_disk, wait_visible_app, write_xcalc_app
from test_close_copy_boot import wait_for
from test_pooled_vfs_boot import (
    NET_CFG,
    build_storage_initrd,
    start_qemu,
    wait_storage_ready,
)
from test_rust_app import Desktop

sys.path.insert(0, str(Path(__file__).resolve().parent / "linux_app"))
from build import Image

APP_COLOR = (255, 0, 135)


class GuestImage(Image):
    def module(self, release, name):
        assert name == "overlay"


def make_venus_app(tmp: Path) -> Path:
    root = tmp / "venusapp"
    image = GuestImage(root)
    image.base(tmp)
    image.calculator()
    write_xcalc_app(root, "venusapp", "#%02x%02x%02x" % APP_COLOR, "540x580+285+60", "")
    path = tmp / "venusapp.img"
    with path.open("wb") as out:
        out.truncate(512 << 20)
    subprocess.run(["mkfs.ext4", "-q", "-F", "-d", root, path], check=True)
    shutil.rmtree(root)
    return path


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for flag in ("efi", "app-kernel", "storage-kernel", "service", "initrd", "capture"):
        parser.add_argument(f"--{flag}", type=Path, required=True)
    parser.add_argument("--work", type=Path, help="optional directory for temporary disks")
    args = parser.parse_args()
    args.capture.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="cranos-card-worker-", dir=args.work) as directory:
        tmp = Path(directory)
        shutil.copyfile(args.initrd, tmp / "CRANOSBL.CPO")
        build_storage_initrd(tmp / "STORAGE.CPO")
        app_img = make_venus_app(tmp)

        (tmp / "LINUX.CFG").write_text("venusapp venusapp+vcpus=4+render=venus Calculator venusapp\n")
        build_image(
            str(args.efi),
            str(tmp / "esp.img"),
            None,
            net_cfg=NET_CFG,
            extra_esp_files=[(n, str(tmp / n)) for n in ("LINUX.CFG", "CRANOSBL.CPO", "STORAGE.CPO")],
        )

        service = tmp / "software-gpu-service.img"
        shutil.copyfile(args.service, service)
        build_multi_image_disk(
            [app_img, service],
            tmp / "data.img",
            tmp / "root",
            args.app_kernel,
            args.storage_kernel,
        )

        proc, port, log = start_qemu(tmp, tmp / "esp.img", tmp / "data.img", cpus=8, memory_mib=10240)
        try:
            client = CranosClient("127.0.0.1", port)
            desktop = Desktop(client, args.capture)
            wait_storage_ready(desktop)

            # 1. Launch Venus app -> starts software-gpu-service.img with cranos_pfnmap + compute worker.
            t0 = time.monotonic()
            surface = start_entry(desktop, 0)
            _, visible_ms, _, _ = wait_visible_app(
                desktop, surface, APP_COLOR, "venusapp", t0=t0, max_rtt_ms=5000, timeout_s=120
            )
            print(f"PASS Venus app visible in {visible_ms:.0f} ms (surface={surface})", flush=True)

            def ready_bridge():
                b = desktop.get("/gpu/service/status")
                return b if b.get("ready") else None

            bridge = wait_for("gpu service ready", ready_bridge, 30)
            assert not bridge.get("card_open") and not bridge.get("card_lost"), bridge

            # 2. Run POST /vm/card_smoke twice in a row (full CardOpen/Take[VRAM+Shared+Window]/RW/Give/Close).
            for run_idx in (1, 2):
                status, body = client.post_json("/vm/card_smoke", {})
                res = json.loads(body)
                assert status == 200 and res.get("ok") is True, (run_idx, status, res)
                summary = res.get("smoke", "")
                assert "software=true" in summary and "window=" in summary, (run_idx, summary)
                bridge = desktop.get("/gpu/service/status")
                assert not bridge.get("card_open") and not bridge.get("card_lost"), (run_idx, bridge)
                print(f"PASS card_smoke #{run_idx}: {summary}", flush=True)

            # 3. POST /gpu/init must cleanly reject software=true without wedging CardLink.
            status, body = client.post_json("/gpu/init", {})
            init_res = json.loads(body)
            assert status == 500 and init_res.get("ok") is False and init_res.get("mode") == "shared", (status, init_res)
            bridge = desktop.get("/gpu/service/status")
            assert not bridge.get("card_open") and not bridge.get("card_lost"), bridge
            print(f"PASS /gpu/init rejected software worker cleanly: {init_res}", flush=True)

            # 4. A third /vm/card_smoke proves CardLink is clean and reusable after rejection.
            status, body = client.post_json("/vm/card_smoke", {})
            res3 = json.loads(body)
            assert status == 200 and res3.get("ok") is True, (status, res3)
            print(f"PASS card_smoke #3 after /gpu/init rejection: {res3.get('smoke')}", flush=True)

            # 5. /gpu/pause and /gpu/resume succeed without disrupting the live Venus window.
            for ep, expected_paused in (("/gpu/pause", True), ("/gpu/resume", False)):
                status, body = client.post_json(ep, {})
                pr = json.loads(body)
                assert status == 200 and pr.get("ok") is True and pr.get("paused") is expected_paused, (ep, status, pr)
            print("PASS /gpu/pause and /gpu/resume succeeded alongside live Venus window", flush=True)

            # 6. Verify Venus window stayed alive and closes cleanly.
            assert surface in surfaces(desktop.get("/vm/window"))
            wait_visible_app(desktop, surface, APP_COLOR, "venusapp-after", t0=time.monotonic(), max_rtt_ms=5000)
            desktop.post("/desktop", dict(action="close", app="guest", surface_id=surface))
            wait_for("venusapp exit", lambda: surface not in surfaces(desktop.get("/vm/window")), 30)
            print("PASS CARD WORKER BOOT", flush=True)
        finally:
            proc.terminate()
            proc.wait(timeout=20)
            if log.exists():
                shutil.copyfile(log, args.capture / "card_worker_boot.log")


if __name__ == "__main__":
    main()
