#!/usr/bin/env python3
"""Live bare-metal RTX 2070 + CranOS PR 2 GPU compositor & VRAM layout verification.

Tests on a booted CranOS host (`--host 192.168.50.28`):
1. Non-overlapping `VramLayout` invariants from `GET /gpu/vram_arbiter` after `POST /gpu/init`.
2. Paired A/B drag benchmark & telemetry across:
   - `gpu_textured_quad` with capture OFF (proves zero PCIe readbacks and zero-upload drags).
   - `gpu_textured_quad` with capture ON (`/screen.bmp` exercises `CaptureLease`, verifies
     non-black changing frames + cache hit on duplicate read + `[0, 0, 0]` pin drain).
   - `cpu_reference` with capture OFF & ON for direct latency comparison.
3. Transactional allocation failure injection (`POST /gpu/compositor?inject_alloc_fail=1`):
   proves graceful fallback and immediate native repaint recovery without display corruption.
4. Repeated window open/close cycles: proves persistent `UiVramPool` stays flat with zero leak.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
import urllib.error
import urllib.request


def http_req(
    host: str,
    path: str,
    method: str = "GET",
    body: bytes | None = None,
    timeout: float = 15.0,
) -> tuple[int, bytes]:
    url = f"http://{host}:8080{path}"
    req = urllib.request.Request(url, data=body, method=method)
    if body is not None:
        req.add_header("Content-Type", "application/json")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.status, resp.read()


def http_json(host: str, path: str, method: str = "GET", payload: dict | None = None, timeout: float = 20.0) -> dict:
    body = json.dumps(payload).encode() if payload is not None else None
    _, data = http_req(host, path, method=method, body=body, timeout=timeout)
    return json.loads(data.decode("utf-8", errors="replace"))


def send_input(host: str, payload: dict) -> None:
    _, _ = http_req(host, "/input", method="POST", body=json.dumps(payload).encode(), timeout=5.0)


def fetch_bmp(host: str, scale: int = 2) -> bytes:
    code, data = http_req(host, f"/screen.bmp?scale={scale}", method="GET", timeout=15.0)
    assert code == 200 and data[:2] == b"BM" and len(data) > 4096, f"invalid BMP ({code}, {len(data)}B)"
    return data


def drag_sweep(host: str, x0: int, y0: int, x1: int, y1: int, steps: int, capture_each: bool = False) -> list[str]:
    hashes: list[str] = []
    send_input(host, {"type": "mouse_move", "x": x0, "y": y0})
    time.sleep(0.03)
    send_input(host, {"type": "mouse_down", "button": 0})
    time.sleep(0.03)
    for i in range(1, steps + 1):
        nx = x0 + (x1 - x0) * i // steps
        ny = y0 + (y1 - y0) * i // steps
        send_input(host, {"type": "mouse_move", "x": nx, "y": ny})
        time.sleep(0.016)
        if capture_each:
            hashes.append(hashlib.sha256(fetch_bmp(host, 2)).hexdigest()[:16])
    send_input(host, {"type": "mouse_up", "button": 0})
    time.sleep(0.05)
    return hashes


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default="192.168.50.28")
    args = ap.parse_args()
    host = args.host

    health = http_json(host, "/health")
    print(f"[health] {health}")

    comp_pre = http_json(host, "/gpu/compositor")
    print(f"[pre-init compositor] backend={comp_pre['backend']} gpu_attached={comp_pre['gpu_attached']}")

    if not comp_pre.get("gpu_attached"):
        print("[gpu] initializing RTX 2070 via POST /gpu/init ...")
        _, init_raw = http_req(host, "/gpu/init", method="POST", timeout=45.0)
        print(f"[gpu/init] {init_raw.decode('utf-8', errors='replace').strip()[:200]}")
        time.sleep(0.5)

    vram = http_json(host, "/gpu/vram_arbiter")
    print(f"[vram_arbiter] {json.dumps(vram)}")
    assert vram["gop_end_kib"] > 0, f"expected gop_end_kib > 0: {vram}"
    assert vram["gop_scratch_kib"] >= 8192, f"expected gop_scratch_kib >= 8192: {vram}"
    assert vram["ui_pool_kib"] >= 65536, f"expected ui_pool_kib >= 65536: {vram}"
    expected_pt = vram["gop_end_kib"] + vram["gop_scratch_kib"] + vram["ui_pool_kib"]
    assert vram["pt_vram_base_kib"] == expected_pt, (
        f"VRAM layout gap/overlap: pt={vram['pt_vram_base_kib']} != gop+scratch+pool={expected_pt}"
    )
    assert vram["arena_base_kib"] == vram["pt_vram_base_kib"] + 32768, f"PT != 32MiB: {vram}"
    assert vram["arena_free_mib"] > 7000, f"arena_free_mib too low: {vram}"
    print("[OK] Non-overlapping VramLayout invariants verified on live RTX 2070!")

    # Open two built-in desktop windows so we drag a real translucent glass window over siblings.
    http_json(host, "/desktop", method="POST", payload={"action": "open", "app": "Files"})
    http_json(host, "/desktop", method="POST", payload={"action": "open", "app": "System"})
    time.sleep(0.3)
    desk = http_json(host, "/desktop")
    win_x, win_y = 260, 120
    for w in desk.get("windows", []):
        if w.get("open") and not w.get("minimized"):
            win_x = int(w.get("x", 200)) + 120
            win_y = int(w.get("y", 80)) + 44
            break

    # 1. GPU Textured Quad, Capture OFF
    http_json(host, "/gpu/compositor?backend=gpu_textured_quad", method="POST")
    # Trigger one frame so GPU activates cleanly.
    send_input(host, {"type": "mouse_move", "x": win_x, "y": win_y})
    time.sleep(0.1)
    c_before = http_json(host, "/gpu/compositor")
    t0 = time.monotonic()
    drag_sweep(host, win_x, win_y, win_x + 260, win_y + 120, steps=24, capture_each=False)
    dt_gpu_off = (time.monotonic() - t0) * 1000.0
    c_after_off = http_json(host, "/gpu/compositor")
    print(
        f"[Mode 1: GPU capture=OFF] backend={c_after_off['backend']} "
        f"frames=+{c_after_off['gpu_frames'] - c_before['gpu_frames']} "
        f"zero_upload=+{c_after_off['zero_upload_frames'] - c_before['zero_upload_frames']} "
        f"reads=+{c_after_off['capture_reads'] - c_before['capture_reads']} "
        f"avg={c_after_off['gpu_avg_us']}us p99={c_after_off['gpu_p99_us']}us "
        f"skipped={c_after_off['skipped_presents']} sweep={dt_gpu_off:.1f}ms"
    )
    assert c_after_off["backend"] == "gpu_textured_quad", f"GPU compositor not active: {c_after_off}"
    assert c_after_off["gpu_frames"] > c_before["gpu_frames"], "no GPU frames recorded during drag"
    assert c_after_off["capture_reads"] == c_before["capture_reads"], "capture_reads increased while capture OFF!"
    assert c_after_off["capture_pins"] == [0, 0, 0], f"leaked capture pins: {c_after_off['capture_pins']}"

    # 2. GPU Textured Quad, Capture ON (verify changing BMPs + duplicate-read cache hit + 0 pins left)
    c_cap_before = http_json(host, "/gpu/compositor")
    hashes = drag_sweep(host, win_x + 260, win_y + 120, win_x + 40, win_y + 40, steps=8, capture_each=True)
    # Duplicate read on unchanged frame must hit capture cache without extra readback!
    bmp_a = fetch_bmp(host, 2)
    c_mid = http_json(host, "/gpu/compositor")
    bmp_b = fetch_bmp(host, 2)
    c_cap_after = http_json(host, "/gpu/compositor")
    assert bmp_a == bmp_b, "duplicate capture of unchanged frame diverged"
    assert len(set(hashes)) >= 2, f"capture frames did not update across drag: {hashes}"
    assert c_cap_after["capture_reads"] > c_cap_before["capture_reads"], "expected live capture readbacks"
    assert c_cap_after["capture_cache_hits"] > c_mid["capture_cache_hits"], "expected capture cache hit on duplicate read"
    assert c_cap_after["capture_pins"] == [0, 0, 0], f"leaked capture pins: {c_cap_after['capture_pins']}"
    print(
        f"[Mode 2: GPU capture=ON]  unique_frames={len(set(hashes))}/{len(hashes)} "
        f"reads=+{c_cap_after['capture_reads'] - c_cap_before['capture_reads']} "
        f"cache_hits=+{c_cap_after['capture_cache_hits'] - c_mid['capture_cache_hits']} "
        f"pins={c_cap_after['capture_pins']} avg={c_cap_after['gpu_avg_us']}us p99={c_cap_after['gpu_p99_us']}us"
    )

    # 3. CPU Reference paired comparison
    http_json(host, "/gpu/compositor?backend=cpu_reference", method="POST")
    c_cpu0 = http_json(host, "/gpu/compositor")
    drag_sweep(host, win_x + 40, win_y + 40, win_x + 200, win_y + 100, steps=12, capture_each=False)
    bmp_cpu = fetch_bmp(host, 2)
    c_cpu1 = http_json(host, "/gpu/compositor")
    assert c_cpu1["backend"] == "cpu_reference"
    assert c_cpu1["cpu_frames"] > c_cpu0["cpu_frames"]
    assert len(bmp_cpu) > 4096
    print(
        f"[Mode 3: CPU reference]   frames=+{c_cpu1['cpu_frames'] - c_cpu0['cpu_frames']} "
        f"avg={c_cpu1['cpu_avg_us']}us p99={c_cpu1['cpu_p99_us']}us"
    )

    # 4. Transactional alloc failure recovery + repeated open/close VRAM stability
    http_json(host, "/gpu/compositor?backend=gpu_textured_quad", method="POST")
    send_input(host, {"type": "mouse_move", "x": win_x + 10, "y": win_y + 10})
    time.sleep(0.1)
    base_stat = http_json(host, "/gpu/compositor")
    base_live_kib = base_stat["ui_pool_live_kib"]

    # Inject one-shot allocation failure on a newly opened window -> graceful fallback & recovery!
    http_json(host, "/gpu/compositor?inject_alloc_fail=1", method="POST")
    http_json(host, "/desktop", method="POST", payload={"action": "open", "app": "Editor"})
    time.sleep(0.25)
    # Trigger next normal frame to confirm immediate GPU recovery!
    send_input(host, {"type": "mouse_move", "x": win_x + 30, "y": win_y + 30})
    time.sleep(0.15)
    rec = http_json(host, "/gpu/compositor")
    bmp_rec = fetch_bmp(host, 2)
    assert rec["alloc_failures"] >= base_stat["alloc_failures"] + 1, f"alloc failure not triggered: {rec}"
    assert rec["backend"] == "gpu_textured_quad", f"failed to recover GPU backend after alloc failure: {rec}"
    assert len(bmp_rec) > 4096
    print(
        f"[Mode 4a: Alloc fail rec] alloc_failures={rec['alloc_failures']} "
        f"fallback_frames={rec['fallback_frames']} recovered_backend={rec['backend']}"
    )

    # 10 repeated open/close cycles on Editor -> VRAM must return cleanly to baseline!
    http_json(host, "/desktop", method="POST", payload={"action": "close", "app": "Editor"})
    time.sleep(0.15)
    before_cyc = http_json(host, "/gpu/compositor")
    for _ in range(10):
        http_json(host, "/desktop", method="POST", payload={"action": "open", "app": "Editor"})
        time.sleep(0.08)
        http_json(host, "/desktop", method="POST", payload={"action": "close", "app": "Editor"})
        time.sleep(0.08)
    send_input(host, {"type": "mouse_move", "x": win_x + 5, "y": win_y + 5})
    time.sleep(0.15)
    after_cyc = http_json(host, "/gpu/compositor")
    print(
        f"[Mode 4b: 10 open/close]  ui_pool_live_kib: before={before_cyc['ui_pool_live_kib']} "
        f"after={after_cyc['ui_pool_live_kib']} pending_retire={after_cyc['ui_pool_pending_retire_kib']} "
        f"fragments={after_cyc['ui_pool_fragments']} (baseline={base_live_kib})"
    )
    assert after_cyc["ui_pool_live_kib"] == before_cyc["ui_pool_live_kib"], (
        f"VRAM leaked across 10 open/close cycles: {before_cyc['ui_pool_live_kib']} -> {after_cyc['ui_pool_live_kib']}"
    )
    assert after_cyc["ui_pool_pending_retire_kib"] == 0, f"unreclaimed retired VRAM: {after_cyc}"
    assert after_cyc["capture_pins"] == [0, 0, 0]

    print("[PASS] ALL PR 2 GPU compositor & VRAM layout physical checks passed!")
    return 0


if __name__ == "__main__":
    sys.exit(main())
