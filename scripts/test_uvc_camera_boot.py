#!/usr/bin/env python3
"""Verify Issue #2: Mediated Ring-3 USB-UVC camera driver (`UVCCAM.ELF`) behind trusted `xhci.rs`
and `driver_host.rs` using a CRC32-verified `CRNUVC01` recorded-transfer replay harness, mid-stream
USB disconnect injection with zero-leak lease/grant revocation, and automated Ring-0 watchdog
rollback from a stalled/crashing candidate revision back to last-known-good `rev 1` with resumed
verified frame delivery.
"""
import argparse
import hashlib
import json
from pathlib import Path
import struct
import tempfile
import time
import zlib

from cranos_ctl import CranosClient
from make_usb_image import build_image
from test_driver_service_boot import find_service, service_call_and_wait, wait_service_state
from test_iommu_boot import get_json, post_json, wait_driver_job
from test_task_boot import probe

NETWORK = "ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3"
UVC_VID = 0x046D
UVC_PID = 0x0825
UVC_VS_IFACE = 1
UVC_EP_IN = 0x81
UVC_GUID_YUY2 = bytes([
    0x59, 0x55, 0x59, 0x32, 0x00, 0x00, 0x10, 0x00,
    0x80, 0x00, 0x00, 0xAA, 0x00, 0x38, 0x9B, 0x71,
])


def fnv1a64(data: bytes) -> str:
    h = 0xCBF29CE484222325
    for b in data:
        h ^= b
        h = (h * 0x00000100000001B3) & 0xFFFFFFFFFFFFFFFF
    return f"{h:016x}"


def build_uvc11_config_desc() -> bytes:
    """Builds a standards-compliant UVC 1.1 config descriptor (YUY2 32x16 + MJPEG 160x120, Bulk EP 0x81)."""
    out = bytearray()
    out += bytes([9, 0x02, 0, 0, 2, 1, 0, 0x80, 250])  # Config
    out += bytes([8, 0x0B, 0, 2, 0x0E, 0x03, 0x00, 0])  # IAD
    out += bytes([9, 0x04, 0, 0, 0, 0x0E, 0x01, 0x00, 0])  # VC iface 0
    out += bytes([13, 0x24, 0x01, 0x10, 0x01, 13, 0]) + struct.pack("<I", 15_000_000) + bytes([1, UVC_VS_IFACE])
    out += bytes([9, 0x04, UVC_VS_IFACE, 0, 1, 0x0E, 0x02, 0x00, 0])  # VS iface 1 alt 0 (1 bulk EP)

    in_hdr_pos = len(out)
    out += bytes([15, 0x24, 0x01, 2, 0, 0, UVC_EP_IN, 0, 1, 0, 0, 0, 1, 0, 0])  # VS_INPUT_HEADER (2 formats)

    # Format 1: YUY2 uncompressed (32x16 = 1024 B)
    fmt1 = bytearray(27)
    fmt1[0:5] = bytes([27, 0x24, 0x04, 1, 1])
    fmt1[5:21] = UVC_GUID_YUY2
    fmt1[21] = 16
    fmt1[22] = 1
    out += fmt1
    fr1 = bytearray(30)
    fr1[0:4] = bytes([30, 0x24, 0x05, 1])
    struct.pack_into("<HH", fr1, 5, 32, 16)
    struct.pack_into("<II", fr1, 17, 32 * 16 * 2, 333_333)
    fr1[25] = 1
    struct.pack_into("<I", fr1, 26, 333_333)
    out += fr1

    # Format 2: MJPEG (160x120, cap 16 KiB)
    fmt2 = bytes([11, 0x24, 0x06, 2, 1, 0x01, 1, 0, 0, 0, 0])
    out += fmt2
    fr2 = bytearray(30)
    fr2[0:4] = bytes([30, 0x24, 0x07, 1])
    struct.pack_into("<HH", fr2, 5, 160, 120)
    struct.pack_into("<II", fr2, 17, 16 * 1024, 333_333)
    fr2[25] = 1
    struct.pack_into("<I", fr2, 26, 333_333)
    out += fr2

    vs_total = len(out) - in_hdr_pos
    struct.pack_into("<H", out, in_hdr_pos + 4, vs_total)
    out += bytes([7, 0x05, UVC_EP_IN, 0x02]) + struct.pack("<H", 512) + bytes([1])
    struct.pack_into("<H", out, 2, len(out))
    return bytes(out)


def packetize_frame(frame: bytes, *, fid: bool, pts: int, max_pkt: int = 512) -> list[bytes]:
    hdr_len = 6  # len(1) + info(1) + pts(4)
    chunk_cap = max_pkt - hdr_len
    base_info = 0x80 | 0x04 | (0x01 if fid else 0)
    chunks = [frame[i : i + chunk_cap] for i in range(0, len(frame), chunk_cap)]
    pkts = []
    for idx, chunk in enumerate(chunks):
        info = base_info | (0x02 if idx + 1 == len(chunks) else 0)
        pkts.append(struct.pack("<BBI", hdr_len, info, pts) + chunk)
    return pkts


def encode_crnuvc01(cfg: bytes, steps: list[tuple[str, bytes | None]]) -> str:
    body = bytearray()
    body += b"CRNUVC01"
    body += struct.pack("<IHHHHI", 1, UVC_VID, UVC_PID, len(cfg), 0, len(steps))
    body += cfg
    for kind, data in steps:
        if kind == "packet":
            assert data is not None
            body.append(1)
            body += struct.pack("<H", len(data))
            body += data
        elif kind == "disconnect":
            body.append(2)
        elif kind == "stall":
            body.append(3)
        elif kind == "timeout":
            body.append(4)
        elif kind == "control_stall":
            body.append(5)
        else:
            raise ValueError(kind)
    crc = zlib.crc32(body) & 0xFFFFFFFF
    body += struct.pack("<I", crc)
    return body.hex()


def make_yuy2(seed: int) -> bytes:
    return bytes(((seed + (i * 13)) & 0xFF) for i in range(32 * 16 * 2))


def make_mjpeg(seed: int) -> bytes:
    return b"\xff\xd8" + bytes(((seed + i) & 0x7F) for i in range(256)) + b"\xff\xd9"


def exercise(port: int, results: dict) -> None:
    client = CranosClient("127.0.0.1", port)
    cfg = build_uvc11_config_desc()

    # 0. Reject tampered CRNUVC01 recording fail-closed (HTTP 422).
    bad_hex = encode_crnuvc01(cfg, [])
    tampered = bad_hex[:-2] + f"{(int(bad_hex[-2:], 16) ^ 0xFF):02x}"
    rej = post_json(client, "/drivers/camera/replay", {"recording_hex": tampered}, expected=422)
    assert not rej["ok"], rej

    # 1. Attach CRNUVC01 recorded-transfer UVC 1.1 camera behind trusted `xhci.rs`
    #    with 3 multi-packet YUY2 frames + 1 transient Stall (proving DRV_OP_USB_RESET_EP recovery!).
    f1, f2, f3 = make_yuy2(0x10), make_yuy2(0x40), make_yuy2(0x70)
    steps_trial: list[tuple[str, bytes | None]] = []
    for p in packetize_frame(f1, fid=False, pts=100):
        steps_trial.append(("packet", p))
    steps_trial.append(("stall", None))
    for p in packetize_frame(f2, fid=True, pts=200):
        steps_trial.append(("packet", p))
    for p in packetize_frame(f3, fid=False, pts=300):
        steps_trial.append(("packet", p))

    att1 = post_json(
        client,
        "/drivers/camera/replay",
        {"recording_hex": encode_crnuvc01(cfg, steps_trial)},
    )
    assert att1["ok"] and att1["instance_id"] >= 1 and att1["vs_interface"] == UVC_VS_IFACE, att1
    inst1 = att1["instance_id"]

    cam_st = get_json(client, "/drivers/camera/status")
    assert cam_st["ok"] and any(
        c["instance_id"] == inst1 and c["uvc_version"] == "1.1" and len(c["formats"]) == 2
        for c in cam_st["cameras"]
    ), cam_st

    uvc_dev = {"kind": "usb_interface", "vendor_id": UVC_VID, "product_id": UVC_PID, "interface": UVC_VS_IFACE}
    uvc_caps = [
        {
            "kind": "usb_interface",
            "vendor_id": UVC_VID,
            "product_id": UVC_PID,
            "interface": UVC_VS_IFACE,
            "allow_control": True,
            "allow_bulk": True,
        }
    ]

    # 2. Ring-3 `UVCCAM.ELF` one-shot trial with grant isolation audit + 3 YUY2 frames + 1 EP reset.
    tr1_sub = post_json(
        client,
        "/drivers/trial",
        {
            "name": "uvc-camera",
            "revision": 1,
            "launch_mode": "service",
            "elf": "UVCCAM.ELF",
            "device": uvc_dev,
            "capabilities": uvc_caps,
            "args": ["uvc-camera", "trial", "audit", "yuy2"],
        },
    )
    tr1 = wait_driver_job(client, tr1_sub["id"], timeout_s=30.0)
    want_csums = f"{fnv1a64(f1)},{fnv1a64(f2)},{fnv1a64(f3)}"
    assert (
        tr1["ok"]
        and tr1["passed"]
        and tr1["exit_code"] == 0
        and tr1["active_grants_after"] == 0
        and tr1["leaked_bytes"] == 0
        and tr1["unauthorized_attempts"] == 3
        and f"UVC_TRIAL_OK format=yuy2 32x16 frames=3 resets=1 active_leases=0 checksums={want_csums}"
        in tr1["stdout"]
    ), tr1
    inst_v1 = post_json(client, "/drivers/install", {"name": "uvc-camera", "revision": 1})
    assert inst_v1["ok"], inst_v1
    print("PASS [1/4] Ring-3 UVC recorded-transfer replay + 3/3 unauthorized denials + stall reset + 3 YUY2 frames", flush=True)

    # 3. Persistent Ring-3 UVC service: live YUY2 + MJPEG frames + mid-stream disconnect injection
    #    revoking held lease with zero leaks + clean reconnect on fresh monotonic instance_id!
    f_svc1 = make_yuy2(0x21)
    f_svc2 = make_yuy2(0x32)
    steps_svc1 = (
        [("packet", p) for p in packetize_frame(f_svc1, fid=False, pts=1000)]
        + [("packet", p) for p in packetize_frame(f_svc2, fid=True, pts=2000)]
    )
    rec2 = post_json(
        client,
        "/drivers/camera/replay/reconnect",
        {"recording_hex": encode_crnuvc01(cfg, steps_svc1)},
    )
    assert rec2["ok"] and rec2["instance_id"] > inst1, rec2

    st_svc = post_json(
        client,
        "/drivers/service/start",
        {"name": "uvc-camera", "watchdog_ms": 1000, "auto_rollback": False},
    )
    assert st_svc["ok"], st_svc
    wait_service_state(client, "uvc-camera", state="running")

    rep_f1 = service_call_and_wait(client, "uvc-camera", "frame")
    assert f"UVC_FRAME_OK seq=1 fmt=yuy2 w=32 h=16 bytes=1024 fnv1a={fnv1a64(f_svc1)} active_leases=0" in rep_f1["payload"], rep_f1

    # Hold one live FrameLease in Ring-3 FrameLeasePool, then inject mid-stream USB disconnect!
    rep_hold = service_call_and_wait(client, "uvc-camera", "lease_hold")
    assert f"fnv1a={fnv1a64(f_svc2)} active_leases=1" in rep_hold["payload"], rep_hold

    disc = post_json(client, "/drivers/camera/replay/disconnect", {"instance_id": rec2["instance_id"]})
    assert disc["ok"] and disc["disconnected_instance_id"] == rec2["instance_id"], disc

    rep_disc = service_call_and_wait(client, "uvc-camera", "frame")
    assert "UVC_DISCONNECTED revoked_leases=1 active_leases=0" in rep_disc["payload"], rep_disc

    # Wait briefly for Ring-3 process clean teardown after disconnect and verify 0 leaked grants/bytes.
    deadline = time.monotonic() + 5.0
    svc_after_disc = None
    while time.monotonic() < deadline:
        svc_after_disc = find_service(get_json(client, "/drivers"), "uvc-camera")
        if svc_after_disc is not None and not svc_after_disc["running"]:
            break
        time.sleep(0.03)
    assert (
        svc_after_disc is not None
        and not svc_after_disc["running"]
        and svc_after_disc["active_grants"] == 0
        and svc_after_disc["last_leaked_bytes"] == 0
    ), svc_after_disc
    post_json(client, "/drivers/service/stop", {"name": "uvc-camera"})

    # Reconnect camera on fresh monotonic instance_id with MJPEG frame -> verify recovery!
    f_mjpeg = make_mjpeg(0x5A)
    rec3 = post_json(
        client,
        "/drivers/camera/replay/reconnect",
        {
            "recording_hex": encode_crnuvc01(
                cfg, [("packet", p) for p in packetize_frame(f_mjpeg, fid=False, pts=3000)]
            )
        },
    )
    assert rec3["ok"] and rec3["instance_id"] > rec2["instance_id"], rec3
    assert post_json(client, "/drivers/service/start", {"name": "uvc-camera"})["ok"]
    wait_service_state(client, "uvc-camera", state="running")
    rep_mjpeg = service_call_and_wait(client, "uvc-camera", "frame:mjpeg")
    assert f"UVC_FRAME_OK seq=1 fmt=mjpeg w=160 h=120 bytes={len(f_mjpeg)} fnv1a={fnv1a64(f_mjpeg)} active_leases=0" in rep_mjpeg["payload"], rep_mjpeg
    stop_ok = post_json(client, "/drivers/service/stop", {"name": "uvc-camera"})
    assert stop_ok["ok"] and stop_ok["active_grants_after"] == 0 and stop_ok["leaked_bytes"] == 0, stop_ok
    print("PASS [2/4] Mid-stream USB disconnect revoked held lease (0 leaks) + clean reconnect resumed MJPEG", flush=True)

    # 4. Upgrade to candidate rev 2 (UVCCAM2.ELF), trigger Ring-3 hang -> automated Ring-0 watchdog
    #    rollback to last-known-good rev 1 -> resumed verified frame delivery!
    f_cand_trial = make_yuy2(0x88)
    f_post_rb = make_yuy2(0x99)
    rec4 = post_json(
        client,
        "/drivers/camera/replay/reconnect",
        {
            "recording_hex": encode_crnuvc01(
                cfg,
                [("packet", p) for p in packetize_frame(f_cand_trial, fid=False, pts=4000)],
            )
        },
    )
    assert rec4["ok"], rec4
    tr2_sub = post_json(
        client,
        "/drivers/trial",
        {
            "name": "uvc-camera",
            "revision": 2,
            "rollback_revision": 1,
            "launch_mode": "service",
            "elf": "UVCCAM2.ELF",
            "device": uvc_dev,
            "capabilities": uvc_caps,
            "args": ["uvc-camera", "trial", "yuy2"],
        },
    )
    tr2 = wait_driver_job(client, tr2_sub["id"], timeout_s=30.0)
    assert tr2["ok"] and tr2["passed"], tr2
    assert post_json(client, "/drivers/install", {"name": "uvc-camera", "revision": 2})["ok"]

    # Confirm rev 2 is installed, queue post-rollback frame, start rev 2 with watchdog_ms=300 + auto_rollback=true!
    drv_pre_rb = {d["name"]: d for d in get_json(client, "/drivers")["installed"]}
    assert drv_pre_rb["uvc-camera"]["revision"] == 2, drv_pre_rb["uvc-camera"]
    rev1_sha = tr1["elf_sha256"]
    rev2_sha = tr2["elf_sha256"]
    assert rev1_sha != rev2_sha, "rev 1 and rev 2 ELFs must have distinct SHA-256 digests"

    rec5 = post_json(
        client,
        "/drivers/camera/replay/reconnect",
        {
            "recording_hex": encode_crnuvc01(
                cfg,
                [("packet", p) for p in packetize_frame(f_post_rb, fid=False, pts=5000)],
            )
        },
    )
    assert rec5["ok"], rec5

    st_v2 = post_json(
        client,
        "/drivers/service/start",
        {"name": "uvc-camera", "watchdog_ms": 300, "auto_rollback": True},
    )
    assert st_v2["ok"] and st_v2["revision"] == 2, st_v2
    wait_service_state(client, "uvc-camera", state="running")

    # Send "hang" to candidate rev 2 -> DO NOT manually cancel or roll back!
    hang_call = post_json(client, "/drivers/service/call", {"name": "uvc-camera", "payload": "hang"})
    assert hang_call["ok"], hang_call

    # Automated Ring-0 watchdog kills hung rev 2, rolls back to rev 1 in CRNDRV03, and restarts rev 1!
    deadline = time.monotonic() + 10.0
    rolled_svc = None
    while time.monotonic() < deadline:
        st_now = get_json(client, "/drivers")
        inst_now = {d["name"]: d for d in st_now["installed"]}.get("uvc-camera")
        svc_now = find_service(st_now, "uvc-camera")
        if (
            inst_now is not None
            and inst_now["revision"] == 1
            and inst_now["elf_sha256"] == rev1_sha
            and svc_now is not None
            and svc_now["running"]
            and svc_now["revision"] == 1
        ):
            rolled_svc = svc_now
            break
        time.sleep(0.05)
    assert rolled_svc is not None, get_json(client, "/drivers")

    # Verify the hung call was cleanly aborted with "watchdog timeout" AND restored rev 1 streams frames!
    hang_rep = get_json(client, f"/drivers/service/reply?name=uvc-camera&id={hang_call['req_id']}")
    assert not hang_rep.get("ok") and "watchdog timeout" in str(hang_rep), hang_rep

    rep_rb = service_call_and_wait(client, "uvc-camera", "frame")
    assert f"UVC_FRAME_OK seq=1 fmt=yuy2 w=32 h=16 bytes=1024 fnv1a={fnv1a64(f_post_rb)} active_leases=0" in rep_rb["payload"], rep_rb

    # Verify watchdog + watchdog_rollback receipts recorded in DriverRegistry.
    receipts = get_json(client, "/drivers/receipts")["receipts"]
    assert any(r["action"] == "service_watchdog" for r in receipts), receipts[-8:]
    assert any(r["action"] == "service_watchdog_rollback" and r["ok"] for r in receipts), receipts[-8:]
    print("PASS [3/4] Automated Ring-0 watchdog rolled back hung rev 2 -> rev 1 and resumed verified frames", flush=True)

    # 5. Clean teardown: stop service, detach replay device, verify 0 leaked pages/grants.
    stop_final = post_json(client, "/drivers/service/stop", {"name": "uvc-camera"})
    assert stop_final["ok"] and stop_final["active_grants_after"] == 0 and stop_final["leaked_bytes"] == 0, stop_final
    det = post_json(client, "/drivers/camera/replay/detach", {})
    assert det["ok"] and det["detached"] >= 1, det
    drv_final = get_json(client, "/drivers")
    assert drv_final["allocated_bytes"] == 0 and drv_final["services_running"] == 0, drv_final
    print("PASS [4/4] Clean teardown verified (allocated_bytes=0, services_running=0)", flush=True)

    results.update(
        {
            "passed": True,
            "uvc_version": "1.1",
            "formats_verified": ["yuy2", "mjpeg"],
            "unauthorized_probes_blocked": tr1["unauthorized_attempts"],
            "stall_reset_recovered": True,
            "disconnect_revoked_leases": 1,
            "reconnect_resumed_mjpeg": True,
            "watchdog_auto_rollback_rev2_to_rev1": True,
            "resumed_frame_after_rollback": True,
            "leaked_bytes": 0,
            "allocated_bytes_after": drv_final["allocated_bytes"],
        }
    )


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--efi", required=True, type=Path)
    parser.add_argument("--camera", required=True, type=Path, help="Path to dist/uvc-camera.elf")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="cranos-uvc-cam-") as directory:
        tmp = Path(directory)
        # Create a second candidate ELF with a distinct SHA-256 (harmless trailing 8-byte metadata
        # outside PT_LOAD segments so ELF loader loads identically while CRNDRV03 sees a distinct hash).
        cam_bytes = args.camera.read_bytes()
        cam2 = tmp / "uvc-camera-rev2.elf"
        cam2.write_bytes(cam_bytes + b"UVCREV02")
        assert hashlib.sha256(cam_bytes).hexdigest() != hashlib.sha256(cam2.read_bytes()).hexdigest()

        image = tmp / "boot.img"
        build_image(
            str(args.efi),
            str(image),
            None,
            extra_esp_files=[("UVCCAM.ELF", str(args.camera)), ("UVCCAM2.ELF", str(cam2))],
            net_cfg=NETWORK,
        )
        results: dict = {}
        b1 = tmp / "boot1"
        b1.mkdir()
        probe(
            b1,
            image,
            extra_devices=("-device", "qemu-xhci,id=xhci"),
            exercise=lambda port: exercise(port, results),
        )
        assert results.get("passed"), results
        if args.json_out is not None:
            args.json_out.write_text(json.dumps(results, indent=2) + "\n")
        print(json.dumps(results, indent=2), flush=True)


if __name__ == "__main__":
    main()
