#!/usr/bin/env python3
"""Live QEMU/KVM UEFI proof for versioned cranos-abi PAL split, Ring-3 Cranpose Liquid UI,
direct sandbox::exec_loaded_elf_ring3 / exec_with_exchange execution, sandboxed Ring-3
CranScript live UI with per-session custom shader handles, crash containment, and preserved
ExternalApp single-image recovery bring-up.
"""
import argparse
import json
from pathlib import Path
import re
import struct
import tempfile
import time

from cranos_ctl import CranosClient
from make_usb_image import build_image
from test_rust_app import Desktop
from test_task_boot import probe

NETWORK = "ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3"


def post_json(client: CranosClient, route: str, payload: dict, expected: int = 200):
    code, body = client.post_json(route, payload, timeout=60)
    assert code == expected, (route, code, body)
    return json.loads(body)


def get_json(client: CranosClient, route: str):
    body, _headers = client.get(route)
    return json.loads(body)


def wait_worker(client: CranosClient, job_id: int, timeout_s: float = 30.0):
    deadline = time.monotonic() + timeout_s
    while True:
        st = get_json(client, f"/worker/status?id={job_id}")
        if not st.get("running"):
            assert st.get("ok"), st
            return st
        assert st.get("ok"), st
        assert time.monotonic() < deadline, f"worker {job_id} timed out: {st}"
        time.sleep(0.01)


def make_tiny_elf64(code_bytes: bytes, p_flags: int = 5) -> str:
    ehdr = bytearray(64)
    ehdr[0:4] = b"\x7fELF"
    ehdr[4], ehdr[5], ehdr[6] = 2, 1, 1  # ELF64, little-endian, EV_CURRENT
    struct.pack_into("<HHIQQQIHHHHHH", ehdr, 16, 3, 62, 1, 0, 64, 0, 0, 64, 56, 1, 0, 0, 0)
    phdr = struct.pack("<IIQQQQQQ", 1, p_flags, 120, 0, 0, len(code_bytes), len(code_bytes), 16)
    return (bytes(ehdr) + phdr + code_bytes).hex()


def sample_banner(bitmap: bytes, view: tuple[int, int, int, int]) -> bytes:
    off, _, width, height = struct.unpack_from("<IIii", bitmap, 10)
    pitch = (width * 3 + 3) & ~3
    left, top, _, _ = view
    rows = []
    for y in range(top + 28, top + 68):
        row_idx = height - 1 - y if height > 0 else y
        start = off + pitch * row_idx + (left + 32) * 3
        rows.append(bitmap[start : start + 480 * 3])
    return b"".join(rows)


def exercise(port: int, capture: Path):
    client = CranosClient("127.0.0.1", port)
    d = Desktop(client, capture)

    def app(action, item=None):
        args = {"action": action}
        if item:
            args.update({key: item[key] for key in ("handle", "run", "surface")})
        result = d.post("/tool", {"name": "application", "args": args})["result"]
        assert not result.startswith("error:"), result
        return json.loads(result)

    def presented(item):
        end = time.monotonic() + 45
        while not app("metrics", item)["published"]:
            if time.monotonic() > end:
                raise AssertionError(f"no first frame for {item}")
            time.sleep(0.01)

    def wait_banner_change(label: str, before: bytes, item: dict) -> bytes:
        end = time.monotonic() + 45
        while True:
            bmp = d.screen(label)
            cur = sample_banner(bmp, d.view(item["surface"]))
            if cur != before:
                return cur
            if time.monotonic() >= end:
                raise AssertionError(f"banner pixels did not change for {label}")
            time.sleep(0.05)

    # [0/4] Check clean baseline + ExternalApp recovery-only invariant.
    base = get_json(client, "/ring3_ui/status")
    assert base["ok"] and base["pal_version"] == 1 and base["ui_ipc_version"] == 1, base
    assert base["active_sessions"] == 0 and base["live_shader_handles"] == 0, base
    assert base["external_app_recovery_only"] is True, base
    assert base["external_app_exposed_to_ring3"] is False, base
    assert base["external_app_boot_ready"] is True, base
    assert base["allocated_bytes"] == 0, base

    # [1/4] Launch ordinary native Cranpose app with precompiled cranpose-liquid controls
    # as an isolated Ring-3 native ELF process (LIQUID.ELF) and verify live clicks.
    catalog = [a for a in app("list") if a["kind"] == "Process"]
    assert len(catalog) == 1 and catalog[0]["name"] == "LiquidUI", catalog
    liquid = app("open", catalog[0])
    presented(liquid)
    assert liquid["surface"], liquid
    left, top, _, _ = d.view(liquid["surface"])
    before_click = sample_banner(d.screen("liquid-initial"), d.view(liquid["surface"]))
    # Click GlassButton ("Boost") at window-relative (150, 144).
    d.click((left + 150, top + 144))
    after_boost = wait_banner_change("liquid-boosted", before_click, liquid)
    # Click LiquidToggle at window-relative (72, 208).
    d.click((left + 72, top + 208))
    after_toggle = wait_banner_change("liquid-toggled", after_boost, liquid)
    assert after_toggle not in (before_click, after_boost)
    print(
        "[1/4] PASS Ring-3 native Cranpose Liquid UI (GlassButton + LiquidToggle clicks mutated pixels)",
        flush=True,
    )

    # [2/4] Direct sandbox::exec_loaded_elf_ring3 & exec_with_exchange static W^X ELF proof.
    # mov rax, rdi; add rax, rsi; ret
    elf_add_hex = make_tiny_elf64(b"\x48\x89\xf8\x48\x01\xf0\xc3", p_flags=5)
    r_direct = post_json(
        client,
        "/ring3_ui/exec_elf",
        {"hex": elf_add_hex, "pal_version": 1, "exchange": False, "a0": 19, "a1": 23},
    )
    assert r_direct["ok"] and r_direct["mode"] == "exec_loaded_elf_ring3" and r_direct["rax"] == 42, r_direct

    # Static exchange ELF validating StaticSandboxExchangePacket magic + pal_version in Ring 3:
    #   cmp dword [rsi], 0x43525358; jne fail
    #   cmp word [rsi+4], di; jne fail
    #   mov rax, [rsi+16]; add rax, rdx; add rax, rcx
    #   mov [rsi+24], rax; inc word [rsi+6]; ret
    # fail: mov eax, 0xdead; ret
    elf_exch_code = bytes.fromhex(
        "813e58535243"
        "7519"
        "66397e04"
        "7513"
        "488b4610"
        "4801d0"
        "4801c8"
        "48894618"
        "66ff4606"
        "c3"
        "b8adde0000"
        "c3"
    )
    elf_exch_hex = make_tiny_elf64(elf_exch_code, p_flags=5)
    r_exch = post_json(
        client,
        "/ring3_ui/exec_elf",
        {
            "hex": elf_exch_hex,
            "pal_version": 1,
            "exchange": True,
            "op": 5,
            "session_id": 77,
            "arg0": 100,
            "a0": 20,
            "a1": 3,
        },
    )
    assert r_exch["ok"] and r_exch["mode"] == "exec_with_exchange", r_exch
    assert r_exch["rax"] == 123 and r_exch["reply_op"] == 6 and r_exch["reply_session"] == 77, r_exch
    assert r_exch["reply_result"] == 123, r_exch

    # Negative checks: ABI version mismatch, W^X PF_W|PF_X, and hardware Ring-3 #UD fault.
    r_bad_abi = post_json(
        client,
        "/ring3_ui/exec_elf",
        {"hex": elf_add_hex, "pal_version": 99, "exchange": False, "a0": 1, "a1": 2},
        expected=422,
    )
    assert not r_bad_abi["ok"] and r_bad_abi["error"] == "abi_mismatch", r_bad_abi

    elf_wx_hex = make_tiny_elf64(b"\x48\x89\xf8\xc3", p_flags=7)
    r_wx = post_json(
        client,
        "/ring3_ui/exec_elf",
        {"hex": elf_wx_hex, "pal_version": 1, "exchange": False},
        expected=422,
    )
    assert not r_wx["ok"] and "W^X" in r_wx["error"], r_wx

    elf_ud2_hex = make_tiny_elf64(b"\x0f\x0b", p_flags=5)
    r_ud2 = post_json(
        client,
        "/ring3_ui/exec_elf",
        {"hex": elf_ud2_hex, "pal_version": 1, "exchange": False},
        expected=422,
    )
    assert not r_ud2["ok"] and r_ud2["error"] == "ring3_fault" and r_ud2["fault_vector"] == 6, r_ud2
    print(
        "[2/4] PASS sandbox::exec_loaded_elf_ring3 + exec_with_exchange (rax=42, exch=123, ABI/W^X/#UD trapped)",
        flush=True,
    )

    # [3/4] Run sandboxed CranScript live-UI Ring-3 ELF (CSUI.ELF):
    # live evaluation + per-session CRNP v2 shader handles + cross-session/ambient denials.
    s_live = post_json(
        client,
        "/worker/start",
        {"elf": "CSUI.ELF", "args": ["cranscript_ui", "live"]},
    )
    r_live = wait_worker(client, s_live["id"])
    assert r_live["exit_code"] == 0 and r_live["fault_vector"] is None, r_live
    assert "CRANSCRIPT_RING3_UI_OK pal_v=1" in r_live["stdout"], r_live
    assert "ambient_denied=4" in r_live["stdout"], r_live
    st_live = get_json(client, "/ring3_ui/status")
    assert st_live["active_sessions"] == 0 and st_live["live_shader_handles"] == 0, st_live
    assert st_live["cranscript_frames"] >= 2 and st_live["cross_session_denials"] >= 3, st_live
    assert st_live["shader_handles_minted"] >= 2 and st_live["shader_handles_revoked"] >= 2, st_live
    assert st_live["handshakes_rejected"] >= 1 and st_live["malformed_frames"] >= 2, st_live
    print(
        f"[3/4] PASS Ring-3 CranScript live UI + per-session shaders "
        f"(frames={st_live['cranscript_frames']}, denials={st_live['cross_session_denials']})",
        flush=True,
    )

    # [4/4] Crash containment: crash CSUI.ELF via hardware #UD while holding live session +
    # 2 custom shader handles AND while sibling Ring-3 LIQUID.ELF stays open on the desktop.
    s_crash = post_json(
        client,
        "/worker/start",
        {"elf": "CSUI.ELF", "args": ["cranscript_ui", "crash"]},
    )
    r_crash = wait_worker(client, s_crash["id"])
    assert r_crash["fault_vector"] == 6, r_crash
    assert "CRANSCRIPT_CRASH_ARMED" in r_crash["stdout"], r_crash
    st_crash = get_json(client, "/ring3_ui/status")
    assert st_crash["active_sessions"] == 0, st_crash
    assert st_crash["live_shader_packs"] == 0, st_crash
    assert st_crash["live_shader_handles"] == 0, st_crash
    assert st_crash["process_teardowns"] >= 1, st_crash

    # Sibling Ring-3 LiquidUI desktop window must remain 100% responsive after sibling Ring-3 crash!
    d.click((left + 150, top + 144))
    after_survivor_click = wait_banner_change("liquid-survivor", after_toggle, liquid)
    assert after_survivor_click not in (before_click, after_boost, after_toggle)

    # Stop LiquidUI cleanly and verify 100% page + handle + session reclamation.
    stopped = app("stop", liquid)
    assert not stopped["run"], stopped
    st_final = get_json(client, "/ring3_ui/status")
    assert st_final["active_sessions"] == 0 and st_final["live_shader_handles"] == 0, st_final
    assert st_final["live_shader_packs"] == 0 and st_final["allocated_bytes"] == 0, st_final
    assert st_final["sandbox_elf_runs"] >= 1 and st_final["sandbox_elf_exchange_runs"] >= 1, st_final
    assert st_final["sandbox_elf_faults"] >= 1 and st_final["sandbox_abi_rejects"] >= 1, st_final
    assert st_final["external_app_recovery_only"] is True, st_final
    assert st_final["external_app_exposed_to_ring3"] is False, st_final

    logs = client.get("/logs")[0].decode(errors="replace")
    stops = [
        (name, int(released), int(live))
        for name, released, live in re.findall(
            r"\[process\] (\w+\.ELF) stopped released=(\d+) live=(\d+)", logs
        )
    ]
    assert stops and stops[-1][0] == "LIQUID.ELF" and stops[-1][1] > 0 and stops[-1][2] == 0, stops
    assert "[ring3_ui] proc=" in logs and "teardown sessions=1 packs=2 handles=2" in logs, logs
    print(
        f"[4/4] PASS crash containment, sibling LiquidUI survival, 0 leaks "
        f"(released={stops[-1][1]} B, live=0, ExternalApp recovery_only=true)",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--efi", required=True, type=Path)
    parser.add_argument("--liquid-app", required=True, type=Path)
    parser.add_argument("--cranscript-app", required=True, type=Path)
    parser.add_argument("--capture", required=True, type=Path)
    args = parser.parse_args()
    args.capture.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        image = tmp / "esp.img"
        manifest = tmp / "APPS.TXT"
        manifest.write_text("LIQUID.ELF LiquidUI\n")
        extra = [
            ("APPS.TXT", str(manifest)),
            ("LIQUID.ELF", str(args.liquid_app)),
            ("CSUI.ELF", str(args.cranscript_app)),
        ]
        build_image(str(args.efi), str(image), None, extra_esp_files=extra, net_cfg=NETWORK)
        probe(
            tmp,
            image,
            virtual_clock=True,
            exercise=lambda port: exercise(port, args.capture),
        )


if __name__ == "__main__":
    main()
