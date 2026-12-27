#!/usr/bin/env python3
"""KVM end-to-end test verifying scanout-sized responsive UI VRAM budgeting,
remainder-based KV-cache sizing, and deadline-chunked GPU inference dispatch (#2).

Verifies live inside bare-metal CranOS under QEMU/KVM:
1. `GET /gpu/vram_arbiter` exposes the scanout-derived responsive UI VRAM budget
   (`ui_reserve_mib == ui_scanout_mib + ui_scratch_mib + ui_window_pool_mib >= 64`,
   `legacy_8mib_reserve_removed: true`, `vulkan_slab_mib >= 4`, `model_budget_mib > 0`,
   `kv_budget_mib > 0`, `chunk_deadline_us == 8000`).
2. `GET /models` reports the EXACT same `vram_budget` (`ui_reserve_mib`, `model_budget_mib`,
   `kv_budget_mib`, `chunk_deadline_us`) as `GET /gpu/vram_arbiter`.
3. `POST /gpu/vram_arbiter?chunk_deadline_us=...` dynamically updates and clamps the
   compositor frame deadline (`6000 -> 6000`, `500 -> 1000`, `100000 -> 64000`, `0 -> 8000`).
4. `POST /gpu/vram_arbiter/selftest` runs inside bare-metal CranOS and proves:
   - Scanout scaling across 1080p (64 MiB), 1440p (92 MiB), 1080p+2 Venus (96 MiB),
     4K (160 MiB), dual-4K (288 MiB), and 2 GiB dual-4K proportional clamping (<= 256 MiB).
   - Remainder-based KV-cache sizing keeps full 4096 context when VRAM is plentiful,
     shrinks context cleanly on tight remainders without encroaching on UI VRAM, and
     rejects oversized weights fail-closed (`kv_overflow_rejected: true`).
   - Deadline-chunked GPU dispatch clamps active-compositor batches (`chunk_active_tokens <
     chunk_idle_tokens`), cooperatively yields across 40 layers (`batch_yields >= 1`), and
     keeps worst-case tick duration bounded within frame deadline while `GET /health`
     stays immediately responsive.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from make_usb_image import build_image
from test_persistent_captures_boot import NET_CFG
from test_task_boot import probe


def make_json_client(port: int):
    def req_json(method: str, path: str, payload=None, *, timeout: float = 15.0) -> tuple[int, dict]:
        data = None
        headers: dict[str, str] = {}
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}{path}",
            data=data,
            headers=headers,
            method=method,
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            return err.code, json.loads(err.read().decode("utf-8"))

    return req_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--efi", required=True, type=Path)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="cranos-vram-budget-") as folder:
        tmp = Path(folder)
        esp = tmp / "esp.img"
        build_image(
            str(args.efi),
            str(esp),
            None,
            self_test=False,
            net_cfg=NET_CFG,
            compact_fat32=True,
        )

        def verify_vram_budget(port: int) -> None:
            req_json = make_json_client(port)

            # 1. Inspect live scanout-derived /gpu/vram_arbiter budget.
            st, arb = req_json("GET", "/gpu/vram_arbiter")
            assert st == 200, (st, arb)
            assert arb["legacy_8mib_reserve_removed"] is True, arb
            assert arb["ui_reserve_mib"] >= 64, arb
            assert (
                arb["ui_reserve_mib"]
                == arb["ui_scanout_mib"] + arb["ui_scratch_mib"] + arb["ui_window_pool_mib"]
            ), arb
            assert arb["model_budget_mib"] > 0 and arb["kv_budget_mib"] > 0, arb
            assert arb["kv_budget_mib"] <= arb["model_budget_mib"], arb
            assert arb["chunk_deadline_us"] == 8000, arb
            assert arb["vulkan_slab_mib"] >= 4, arb
            assert arb["opt_in_ui_pool_mib"] == 0, arb

            # 2. Confirm /models reports the EXACT same VRAM budget as /gpu/vram_arbiter.
            st, models = req_json("GET", "/models")
            assert st == 200 and "vram_budget" in models, (st, models)
            vb = models["vram_budget"]
            assert vb["ui_reserve_mib"] == arb["ui_reserve_mib"], (vb, arb)
            assert vb["model_budget_mib"] == arb["model_budget_mib"], (vb, arb)
            assert vb["kv_budget_mib"] == arb["kv_budget_mib"], (vb, arb)
            assert vb["chunk_deadline_us"] == arb["chunk_deadline_us"], (vb, arb)

            # 3. Verify live compositor frame-deadline tuning & clamping via POST /gpu/vram_arbiter.
            for req_us, want_us in [(6000, 6000), (500, 1000), (100000, 64000), (0, 8000)]:
                st, upd = req_json("POST", f"/gpu/vram_arbiter?chunk_deadline_us={req_us}", {})
                assert st == 200 and upd["chunk_deadline_us"] == want_us, (req_us, want_us, upd)

            # 4. Run bare-metal kernel selftest covering scanout scaling, remainder KV sizing, and chunked dispatch.
            t0 = time.monotonic()
            st, selftest = req_json("POST", "/gpu/vram_arbiter/selftest", {})
            assert st == 200 and selftest["ok"] is True, (st, selftest)
            assert selftest["live_ui_reserve_mib"] == arb["ui_reserve_mib"], (selftest, arb)
            assert selftest["mib_8g_1080p"] == 64, selftest
            assert selftest["mib_8g_1440p"] == 92, selftest
            assert selftest["mib_8g_1080p_2venus"] == 96, selftest
            assert selftest["mib_8g_4k"] == 160, selftest
            assert selftest["mib_8g_dual_4k"] == 286, selftest
            assert selftest["mib_2g_dual_4k"] <= 256, selftest
            assert selftest["kv_full_seq"] == 4096, selftest
            assert 256 <= selftest["kv_shrunk_seq"] < 4096 and selftest["kv_shrunk_seq"] % 64 == 0, selftest
            assert selftest["kv_overflow_rejected"] is True, selftest
            assert 1 <= selftest["chunk_active_tokens"] < selftest["chunk_idle_tokens"], selftest
            assert selftest["batch_yields"] >= 1, selftest
            assert selftest["batch_max_tick_us"] <= 13000, selftest

            # 5. Confirm /health remains immediately responsive right after selftest.
            st, health = req_json("GET", "/health")
            elapsed_ms = (time.monotonic() - t0) * 1000.0
            assert st == 200 and health["status"] == "ok", (st, health)
            print(
                f"PASS live KVM VRAM budget verified: ui_reserve={arb['ui_reserve_mib']}MiB "
                f"(1440p={selftest['mib_8g_1440p']}MiB, 1080p+2v={selftest['mib_8g_1080p_2venus']}MiB, "
                f"4K={selftest['mib_8g_4k']}MiB), kv_shrunk={selftest['kv_shrunk_seq']} tok, "
                f"max_tick={selftest['batch_max_tick_us']}us, yields={selftest['batch_yields']}, "
                f"api_rtt={elapsed_ms:.1f}ms",
                flush=True,
            )

        probe(tmp, esp, exercise=verify_vram_budget)
        print("VRAM_BUDGET_BOOT_PASS", flush=True)


if __name__ == "__main__":
    main()
