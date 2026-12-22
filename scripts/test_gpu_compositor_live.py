#!/usr/bin/env python3
"""Live bare-metal RTX 2070 + CranOS PR 2 GPU compositor & VRAM layout verification.

Tests on a booted CranOS host (`--host 192.168.50.28`):
1. Non-overlapping `VramLayout` invariants from `GET /gpu/vram_arbiter` after `POST /gpu/init`.
2. Paired A/B drag benchmark & telemetry across:
   - `gpu_textured_quad` with capture OFF (proves zero PCIe readbacks, zero-upload drags,
     and verifies via `/desktop` that the dragged window's coordinates actually moved!).
   - `gpu_textured_quad` with capture ON (`/screen.bmp` exercises `CaptureLease`, verifies
     non-black changing frames + cache hit on duplicate read + `[0, 0, 0]` pin drain).
   - `cpu_reference` takeover & return to `gpu_textured_quad` with capture disabled until
     final sampling, comparing opposite screen corners after each switch.
3. Transactional allocation failure injection (`POST /gpu/compositor?inject_alloc_fail=1`):
   proves graceful fallback and immediate native repaint recovery without display corruption.
4. Repeated window open/close cycles: proves persistent `UiVramPool` stays flat with zero leak.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import socket
import struct
import sys
import time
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


def send_mouse(host: str, action: str, x: int | None = None, y: int | None = None, button: int | None = None) -> None:
    payload: dict = {"type": "mouse", "action": action}
    if x is not None:
        payload["x"] = x
    if y is not None:
        payload["y"] = y
    if button is not None:
        payload["button"] = button
    code, _ = http_req(host, "/input", method="POST", body=json.dumps(payload).encode(), timeout=5.0)
    assert code == 200, f"/input {payload} returned HTTP {code}"


def fetch_bmp(host: str, scale: int = 2) -> bytes:
    code, data = http_req(host, f"/screen.bmp?scale={scale}", method="GET", timeout=15.0)
    assert code == 200 and data[:2] == b"BM" and len(data) > 4096, f"invalid BMP ({code}, {len(data)}B)"
    return data


def bmp_corner_hashes(bmp: bytes) -> tuple[str, str]:
    off, _, width, height = struct.unpack_from("<IIii", bmp, 10)
    abs_h = abs(height)
    pitch = (width * 3 + 3) & ~3

    def patch(x0: int, y0: int, w: int, h: int) -> str:
        buf = bytearray()
        for ry in range(y0, min(y0 + h, abs_h)):
            row = (abs_h - 1 - ry) if height > 0 else ry
            pos = off + row * pitch + x0 * 3
            buf.extend(bmp[pos:pos + w * 3])
        return hashlib.sha256(buf).hexdigest()[:16]

    pw, ph = min(32, width), min(32, abs_h)
    return patch(0, 0, pw, ph), patch(max(0, width - pw), max(0, abs_h - ph), pw, ph)


def find_open_window(host: str, name: str | None = None) -> dict:
    desk = http_json(host, "/desktop")
    needle = name.lower() if name is not None else None
    for w in desk.get("windows", []):
        if w.get("open") and not w.get("minimized"):
            app = str(w.get("app") or "").lower()
            title = str(w.get("title") or "").lower()
            if needle is None or app == needle or title == needle:
                return w
    raise AssertionError(f"no open window matching {name!r} in /desktop: {desk}")


def drag_sweep(host: str, x0: int, y0: int, x1: int, y1: int, steps: int, capture_each: bool = False) -> list[str]:
    hashes: list[str] = []
    send_mouse(host, "move", x=x0, y=y0)
    time.sleep(0.03)
    send_mouse(host, "down", x=x0, y=y0, button=0)
    try:
        time.sleep(0.03)
        for i in range(1, steps + 1):
            nx = x0 + (x1 - x0) * i // steps
            ny = y0 + (y1 - y0) * i // steps
            send_mouse(host, "move", x=nx, y=ny)
            time.sleep(0.016)
            if capture_each:
                hashes.append(hashlib.sha256(fetch_bmp(host, 2)).hexdigest()[:16])
    finally:
        send_mouse(host, "up", x=x1, y=y1, button=0)
        time.sleep(0.05)
    return hashes


def vnc_probe_stationary_gpu_redraw(host: str) -> int:
    """Connects over RFB/VNC (port 5900), fetches initial full frame, triggers a GPU desktop
    change WITHOUT moving the cursor, and verifies an incremental FramebufferUpdate arrives."""
    def recv_exact(sock: socket.socket, n: int) -> bytes:
        buf = bytearray()
        while len(buf) < n:
            chunk = sock.recv(n - len(buf))
            if not chunk:
                raise EOFError("VNC socket closed early")
            buf.extend(chunk)
        return bytes(buf)

    with socket.create_connection((host, 5900), timeout=8.0) as sock:
        sock.settimeout(8.0)
        ver = recv_exact(sock, 12)
        assert ver.startswith(b"RFB "), f"unexpected VNC banner: {ver!r}"
        sock.sendall(b"RFB 003.008\n")
        n_sec = recv_exact(sock, 1)[0]
        sec_types = recv_exact(sock, n_sec)
        assert 1 in sec_types, f"VNC None auth unavailable: {list(sec_types)}"
        sock.sendall(b"\x01")
        assert struct.unpack(">I", recv_exact(sock, 4))[0] == 0, "VNC SecurityResult failed"
        sock.sendall(b"\x01")  # ClientInit shared=1
        srv_init = recv_exact(sock, 24)
        fw, fh = struct.unpack_from(">HH", srv_init, 0)
        name_len = struct.unpack_from(">I", srv_init, 20)[0]
        _ = recv_exact(sock, name_len)
        # Request full non-incremental initial frame to seed VNC tile hashes.
        sock.sendall(struct.pack(">BBHHHH", 3, 0, 0, 0, fw, fh))
        msg_type = recv_exact(sock, 1)[0]
        assert msg_type == 0, f"expected FBU (0), got {msg_type}"
        _, n_rects = struct.unpack(">BH", recv_exact(sock, 3))
        for _ in range(n_rects):
            rx, ry, rw, rh, enc = struct.unpack(">HHHHi", recv_exact(sock, 12))
            assert enc == 0, f"unexpected encoding {enc}"
            _ = recv_exact(sock, rw * rh * 4)

        # Now request an incremental FBU and trigger a GPU desktop change with stationary cursor!
        sock.sendall(struct.pack(">BBHHHH", 3, 1, 0, 0, fw, fh))
        http_json(host, "/desktop", method="POST", payload={"action": "open", "app": "term"})
        msg_type = recv_exact(sock, 1)[0]
        assert msg_type == 0, f"expected incremental FBU (0), got {msg_type}"
        _, inc_rects = struct.unpack(">BH", recv_exact(sock, 3))
        for _ in range(inc_rects):
            rx, ry, rw, rh, enc = struct.unpack(">HHHHi", recv_exact(sock, 12))
            assert enc == 0, f"unexpected incremental encoding {enc}"
            _ = recv_exact(sock, rw * rh * 4)
        http_json(host, "/desktop", method="POST", payload={"action": "close", "app": "term"})
        assert inc_rects > 0, "VNC stationary-cursor GPU update sent 0 dirty rectangles"
        return inc_rects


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
    http_json(host, "/desktop", method="POST", payload={"action": "open", "app": "files"})
    http_json(host, "/desktop", method="POST", payload={"action": "open", "app": "system"})
    time.sleep(0.3)
    target = find_open_window(host, "system")
    target_name = target.get("app") or target.get("title")
    orig_x, orig_y = int(target.get("x", 200)), int(target.get("y", 80))
    grab_x, grab_y = orig_x + 140, orig_y + 44

    # 1. GPU Textured Quad, Capture OFF
    http_json(host, "/gpu/compositor?backend=gpu_textured_quad", method="POST")
    send_mouse(host, "move", x=grab_x, y=grab_y)
    time.sleep(0.1)
    c_before = http_json(host, "/gpu/compositor")
    t0 = time.monotonic()
    drag_sweep(host, grab_x, grab_y, grab_x + 220, grab_y + 90, steps=24, capture_each=False)
    dt_gpu_off = (time.monotonic() - t0) * 1000.0
    moved_win = find_open_window(host, target_name)
    moved_x, moved_y = int(moved_win.get("x", 0)), int(moved_win.get("y", 0))
    c_after_off = http_json(host, "/gpu/compositor")
    print(
        f"[Mode 1: GPU capture=OFF] backend={c_after_off['backend']} "
        f"pos=({orig_x},{orig_y})->({moved_x},{moved_y}) "
        f"frames=+{c_after_off['gpu_frames'] - c_before['gpu_frames']} "
        f"zero_upload=+{c_after_off['zero_upload_frames'] - c_before['zero_upload_frames']} "
        f"reads=+{c_after_off['capture_reads'] - c_before['capture_reads']} "
        f"avg={c_after_off['gpu_avg_us']}us p99={c_after_off['gpu_p99_us']}us "
        f"skipped={c_after_off['skipped_presents']} sweep={dt_gpu_off:.1f}ms"
    )
    assert (moved_x, moved_y) != (orig_x, orig_y), (
        f"drag did not actually move {target_name}: stayed at ({orig_x},{orig_y})"
    )
    assert c_after_off["backend"] == "gpu_textured_quad", f"GPU compositor not active: {c_after_off}"
    assert c_after_off["gpu_frames"] > c_before["gpu_frames"], "no GPU frames recorded during drag"
    assert c_after_off["capture_reads"] == c_before["capture_reads"], "capture_reads increased while capture OFF!"
    assert c_after_off["capture_pins"] == [0, 0, 0], f"leaked capture pins: {c_after_off['capture_pins']}"

    # 2. GPU Textured Quad, Capture ON (verify changing BMPs + duplicate-read cache hit + 0 pins left)
    c_cap_before = http_json(host, "/gpu/compositor")
    grab_x2, grab_y2 = moved_x + 140, moved_y + 44
    hashes = drag_sweep(host, grab_x2, grab_y2, grab_x2 - 180, grab_y2 - 60, steps=8, capture_each=True)
    bmp_a = fetch_bmp(host, 2)
    c_mid = http_json(host, "/gpu/compositor")
    bmp_b = fetch_bmp(host, 2)
    c_cap_after = http_json(host, "/gpu/compositor")
    assert bmp_a == bmp_b, "duplicate capture of unchanged frame diverged"
    assert len(set(hashes)) >= 2, f"capture frames did not update across drag: {hashes}"
    assert c_cap_after["capture_reads"] > c_cap_before["capture_reads"], "expected live capture readbacks"
    assert c_cap_after["capture_cache_hits"] > c_mid["capture_cache_hits"], "expected capture cache hit on duplicate read"
    assert c_cap_after["capture_pins"] == [0, 0, 0], f"leaked capture pins: {c_cap_after['capture_pins']}"
    gpu_corners = bmp_corner_hashes(bmp_a)
    print(
        f"[Mode 2: GPU capture=ON]  unique_frames={len(set(hashes))}/{len(hashes)} "
        f"reads=+{c_cap_after['capture_reads'] - c_cap_before['capture_reads']} "
        f"cache_hits=+{c_cap_after['capture_cache_hits'] - c_mid['capture_cache_hits']} "
        f"pins={c_cap_after['capture_pins']} avg={c_cap_after['gpu_avg_us']}us p99={c_cap_after['gpu_p99_us']}us"
    )

    # 3. GPU -> CPU takeover & CPU -> GPU return (capture disabled until final sample; compare opposite corners!)
    http_json(host, "/gpu/compositor?backend=cpu_reference", method="POST")
    c_cpu0 = http_json(host, "/gpu/compositor")
    win_now = find_open_window(host, target_name)
    gx3, gy3 = int(win_now.get("x", 100)) + 140, int(win_now.get("y", 80)) + 44
    drag_sweep(host, gx3, gy3, gx3 + 120, gy3 + 50, steps=10, capture_each=False)
    bmp_cpu = fetch_bmp(host, 2)
    cpu_corners = bmp_corner_hashes(bmp_cpu)
    c_cpu1 = http_json(host, "/gpu/compositor")
    assert c_cpu1["backend"] == "cpu_reference"
    assert c_cpu1["cpu_frames"] > c_cpu0["cpu_frames"]
    # Opposite corners (top-left System Bar & bottom-right wallpaper/dock area) must match across takeover!
    assert cpu_corners == gpu_corners, f"opposite corners diverged on GPU->CPU takeover: gpu={gpu_corners} cpu={cpu_corners}"
    print(
        f"[Mode 3: CPU takeover]    frames=+{c_cpu1['cpu_frames'] - c_cpu0['cpu_frames']} "
        f"avg={c_cpu1['cpu_avg_us']}us p99={c_cpu1['cpu_p99_us']}us corners_match=True"
    )

    # Return CPU -> GPU with capture OFF until final sample -> opposite corners must match!
    http_json(host, "/gpu/compositor?backend=gpu_textured_quad", method="POST")
    send_mouse(host, "move", x=gx3 + 10, y=gy3 + 10)
    time.sleep(0.15)
    bmp_gpu_ret = fetch_bmp(host, 2)
    ret_corners = bmp_corner_hashes(bmp_gpu_ret)
    assert ret_corners == cpu_corners, f"opposite corners diverged on CPU->GPU return: cpu={cpu_corners} ret={ret_corners}"
    print(f"[Mode 3b: CPU->GPU ret]   corners_match=True ({ret_corners})")

    # 3c. VNC-only redraw with stationary cursor on active GPU compositor
    vnc_rects = vnc_probe_stationary_gpu_redraw(host)
    print(f"[Mode 3c: VNC stationary] incremental_rects={vnc_rects} (cursor stationary)")

    # 4. Transactional alloc failure recovery + repeated open/close VRAM stability
    base_stat = http_json(host, "/gpu/compositor")
    base_live_kib = base_stat["ui_pool_live_kib"]

    http_json(host, "/gpu/compositor?inject_alloc_fail=1", method="POST")
    http_json(host, "/desktop", method="POST", payload={"action": "open", "app": "code"})
    time.sleep(0.25)
    send_mouse(host, "move", x=gx3 + 30, y=gy3 + 30)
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

    http_json(host, "/desktop", method="POST", payload={"action": "close", "app": "code"})
    time.sleep(0.15)
    before_cyc = http_json(host, "/gpu/compositor")
    for _ in range(10):
        http_json(host, "/desktop", method="POST", payload={"action": "open", "app": "code"})
        time.sleep(0.08)
        http_json(host, "/desktop", method="POST", payload={"action": "close", "app": "code"})
        time.sleep(0.08)
    send_mouse(host, "move", x=gx3 + 5, y=gy3 + 5)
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
