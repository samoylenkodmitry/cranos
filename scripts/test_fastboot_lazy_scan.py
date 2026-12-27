#!/usr/bin/env python3
"""KVM regression test for zero-block ordinary boot and off-UI-thread lazy discovery (#5).

Verifies across 3 live QEMU/KVM boots with both a GGUF NVMe volume and a Kiwix ZIM SATA volume:
1. Boot 1 (Ordinary manual boot):
   - Completes with 0 ms blocking BSP scans (`boot_mode == "ordinary_manual"`,
     `models_scanned_at_boot == False`, `zims_scanned_at_boot == False`, `gsp_eager_init == False`,
     `boot_gguf_scan_us == 0`, `boot_zim_scan_us == 0`, `boot_gsp_init_us == 0`,
     `models_scanned == False`, `zim_scanned == False`, no `[ext4] Discovered` / `[zim] Discovered`).
   - Mouse/pointer input and `/health` are immediately responsive right at boot.
   - `GET /models` runs off the UI thread (`models_off_ui_scans >= 1`, `/health` stays responsive
     concurrently even during lazy discovery), updates `models_scanned == True`, and
     `POST /models/load?index=0&backend=cpu` succeeds.
   - Opening Kiwix triggers off-UI-thread ZIM discovery (`zim_scanned == True`,
     `zim_off_ui_scans >= 1`, `/zim/list` returns `count == 1`).
2. Boot 2 (Ordinary manual boot opening Models window directly):
   - Starts with `models_scanned == False`, `boot_gguf_scan_us == 0`.
   - Opening the Models UI window (`POST /desktop {"action": "open", "app": "models"}`)
     automatically triggers off-UI-thread GGUF discovery (`models_scanned` flips `False -> True`,
     `models_off_ui_scans >= 1`) without clicking Rescan or calling `/models`.
3. Boot 3 (Diagnostic boot with `self_test=True`):
   - Preserves full boot-time GGUF and Kiwix ZIM discovery (`boot_mode == "diagnostic"`,
     `models_scanned_at_boot == True`, `zims_scanned_at_boot == True`,
     `models_scanned == True`, `zim_scanned == True`).
"""

from __future__ import annotations

import argparse
import concurrent.futures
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

        diag_esp = tmp / "esp_diag.img"
        build_image(str(args.efi), str(diag_esp), None, self_test=True, net_cfg=NET_CFG)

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

        # Boot 1: Ordinary manual boot -> 0 ms scans, immediate input responsiveness, off-UI-thread /models + Kiwix.
        def boot1_ordinary_and_off_ui_lazy(port: int) -> None:
            request = make_requester(port)
            log_path = tmp / "serial.log"
            boot_log = log_path.read_text(errors="replace")
            assert "[CRANOS_READY]" in boot_log, "missing CRANOS_READY marker"
            assert "[ext4] Discovered" not in boot_log, (
                f"ordinary boot unexpectedly scanned GGUF models:\n{boot_log[-1500:]}"
            )
            assert "[zim] Discovered" not in boot_log, (
                f"ordinary boot unexpectedly scanned ZIM archives:\n{boot_log[-1500:]}"
            )

            zb = request("/boot/zero_block")
            assert zb["boot_mode"] == "ordinary_manual", zb
            assert zb["drain_startup_before_desktop"] is False, zb
            assert zb["models_scanned_at_boot"] is False, zb
            assert zb["zims_scanned_at_boot"] is False, zb
            assert zb["gsp_eager_init"] is False, zb
            assert zb["boot_gguf_scan_us"] == 0, zb
            assert zb["boot_zim_scan_us"] == 0, zb
            assert zb["boot_gsp_init_us"] == 0, zb
            assert zb["models_scanned"] is False and zb["zim_scanned"] is False, zb
            assert zb["models_discovery_phase"] == "idle" and zb["zim_discovery_phase"] == "idle", zb

            desk = request("/desktop")
            assert desk["models_scanned"] is False, desk

            # Immediate mouse/pointer input + /health responsiveness right at boot (0 ms scan delay).
            t_in = time.monotonic()
            inp = request("/input", {"type": "mouse", "action": "move", "x": 320, "y": 240})
            assert inp.get("ok") is True, inp
            health = request("/health")
            input_ms = (time.monotonic() - t_in) * 1000.0
            assert health["status"] == "ok" and input_ms < 500.0, (health, input_ms)
            print(
                f"PASS Boot 1: 0 ms ordinary boot verified (GGUF=0us ZIM=0us GSP=0us, input+health={input_ms:.1f}ms)",
                flush=True,
            )

            # Lazy on-demand GET /models runs off the UI thread while /health stays responsive concurrently.
            with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
                fut_models = pool.submit(request, "/models")
                fut_health = pool.submit(request, "/health")
                models = fut_models.result(timeout=15.0)
                h_conc = fut_health.result(timeout=15.0)
            assert h_conc["status"] == "ok", h_conc
            assert len(models["models"]) == 1, models

            zb_after_models = request("/boot/zero_block")
            assert zb_after_models["models_scanned"] is True, zb_after_models
            assert zb_after_models["models_discovery_phase"] == "ready", zb_after_models
            assert zb_after_models["models_off_ui_scans"] >= 1, zb_after_models
            assert zb_after_models["zim_scanned"] is False, zb_after_models

            loaded = request("/models/load?index=0&backend=cpu", {})
            assert loaded.get("ok") is True, loaded
            desk_after_load = request("/desktop")
            assert desk_after_load["models_scanned"] is True, desk_after_load
            request("/models/unload", {})
            print("PASS Boot 1: off-UI-thread GET /models discovery and CPU load", flush=True)

            # Lazy on-demand Kiwix discovery triggers off the UI thread when Kiwix opens.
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
            zb_after_zim = request("/boot/zero_block")
            assert zb_after_zim["zim_scanned"] is True and zb_after_zim["zim_off_ui_scans"] >= 1, zb_after_zim
            print("PASS Boot 1: off-UI-thread Kiwix ZIM discovery", flush=True)

        probe(tmp, esp, model_disk=model_disk, extra_devices=extra, exercise=boot1_ordinary_and_off_ui_lazy)

        # Boot 2: Opening the Models UI window directly auto-triggers off-UI-thread GGUF discovery.
        def boot2_open_models_ui_lazy(port: int) -> None:
            request = make_requester(port)
            zb0 = request("/boot/zero_block")
            assert zb0["boot_mode"] == "ordinary_manual" and zb0["models_scanned"] is False, zb0
            request("/desktop", {"action": "open", "app": "models"})
            deadline = time.monotonic() + 5.0
            while time.monotonic() < deadline:
                zb = request("/boot/zero_block")
                if zb["models_scanned"] is True and zb["models_off_ui_scans"] >= 1:
                    break
                time.sleep(0.05)
            else:
                raise AssertionError(f"opening Models UI did not auto-trigger off-UI discovery: {request('/boot/zero_block')}")
            desk = request("/desktop")
            assert desk["models_scanned"] is True, desk
            print("PASS Boot 2: opening Models UI auto-triggered off-UI-thread GGUF discovery", flush=True)

        probe(tmp, esp, model_disk=model_disk, extra_devices=extra, exercise=boot2_open_models_ui_lazy)

        # Boot 3: Diagnostic boot preserves full boot-time GGUF and Kiwix ZIM discovery.
        def boot3_diagnostic_preserves_scans(port: int) -> None:
            request = make_requester(port)
            zb = request("/boot/zero_block")
            assert zb["boot_mode"] == "diagnostic", zb
            assert zb["drain_startup_before_desktop"] is True, zb
            assert zb["models_scanned_at_boot"] is True, zb
            assert zb["zims_scanned_at_boot"] is True, zb
            assert zb["models_scanned"] is True and zb["zim_scanned"] is True, zb
            print(
                f"PASS Boot 3: diagnostic boot preserved boot-time scans "
                f"(gguf={zb['boot_gguf_scan_us']}us zim={zb['boot_zim_scan_us']}us)",
                flush=True,
            )

        probe(tmp, diag_esp, model_disk=model_disk, extra_devices=extra, exercise=boot3_diagnostic_preserves_scans)
        print("FASTBOOT_LAZY_SCAN_PASS", flush=True)


if __name__ == "__main__":
    main()
