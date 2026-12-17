#!/usr/bin/env python3
"""KVM regression test for 0 ms normal-boot scanning and lazy on-demand discovery.

Verifies on an ordinary (non-diagnostics, no MODEL.CFG) CranOS boot with both a GGUF NVMe
volume and a Kiwix ZIM SATA volume attached:
1. Boot completes without running `ext4::discover_models()` or `zim::discover()` on the BSP.
2. Lazy on-demand model discovery and CPU loading (`GET /models`, `POST /models/load`) succeed.
3. Lazy on-demand Kiwix ZIM discovery triggers when Kiwix opens and serves `/zim/list`.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from make_usb_image import build_image
from test_ext4_boot import build_gpt_ext4_disk, build_sata_kiwix_disk
from test_task_boot import fixture_gguf, probe

NET_CFG = "ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3"


def make_requester(port: int):
    def request(path: str, payload=None, *, timeout: float = 15.0):
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        headers = {} if data is None else {"Content-Type": "application/json"}
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}{path}",
            data=data,
            headers=headers,
            method="GET" if data is None else "POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    return request


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--efi", required=True, type=Path)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="cranos-fastboot-lazy-") as folder:
        tmp = Path(folder)
        esp = tmp / "esp.img"
        build_image(str(args.efi), str(esp), None, self_test=False, net_cfg=NET_CFG)

        gguf = tmp / "probe.gguf"
        gguf.write_bytes(fixture_gguf(size_mib=1))
        model_disk = tmp / "models.img"
        build_gpt_ext4_disk(str(gguf), str(model_disk), str(tmp / "model_stage"))

        sata_disk = tmp / "kiwix.img"
        build_sata_kiwix_disk(str(sata_disk), str(tmp / "kiwix_stage"))
        extra = (
            "-device",
            "ich9-ahci,id=ahci",
            "-drive",
            f"id=kiwix,if=none,format=raw,file={sata_disk}",
            "-device",
            "ide-hd,drive=kiwix,bus=ahci.0",
        )

        def exercise(port: int) -> None:
            request = make_requester(port)
            log_path = tmp / "serial.log"
            boot_log = log_path.read_text(errors="replace")
            assert "[CRANOS_READY]" in boot_log, "missing CRANOS_READY marker"
            assert "[ext4] Discovered" not in boot_log, (
                f"normal boot unexpectedly scanned GGUF models:\n{boot_log[-1500:]}"
            )
            assert "[zim] Discovered" not in boot_log, (
                f"normal boot unexpectedly scanned ZIM archives:\n{boot_log[-1500:]}"
            )
            print("PASS normal boot skipped GGUF and ZIM scans (0 ms)", flush=True)

            desk = request("/desktop")
            assert desk["models_scanned"] is False, desk

            # Lazy on-demand model discovery and load still work after 0 ms boot.
            models = request("/models")
            assert len(models["models"]) == 1, models
            loaded = request("/models/load?index=0&backend=cpu", {})
            assert loaded.get("ok") is True, loaded
            desk_after_load = request("/desktop")
            assert desk_after_load["models_scanned"] is True, desk_after_load
            request("/models/unload", {})
            print("PASS lazy on-demand GGUF discovery and CPU load", flush=True)

            # Lazy on-demand Kiwix discovery triggers when Kiwix opens (before /zim/list).
            request("/desktop", {"action": "open", "app": "kiwix"})
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                if "[zim] Discovered 1 Kiwix archive(s)" in log_path.read_text(errors="replace"):
                    break
                time.sleep(0.05)
            else:
                raise AssertionError(
                    f"opening Kiwix did not trigger lazy ZIM discovery:\n{log_path.read_text(errors='replace')[-1500:]}"
                )
            zim_list = request("/zim/list")
            assert zim_list and zim_list.get("ok") and zim_list.get("count") == 1, zim_list
            print("PASS lazy on-demand Kiwix ZIM discovery", flush=True)

        probe(
            tmp,
            esp,
            model_disk=model_disk,
            extra_devices=extra,
            exercise=exercise,
        )
        print("FASTBOOT_LAZY_SCAN_PASS", flush=True)


if __name__ == "__main__":
    main()
