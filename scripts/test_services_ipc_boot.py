#!/usr/bin/env python3
"""Live QEMU/KVM UEFI proof for cranpose-services providers over versioned cranos-abi IPC.

Exercises a real isolated Ring-3 binary (`dist/services-probe.elf`) talking strictly over
`INT 0x81 SYS_SERVICE_IPC` against the live kernel broker across all five domains:
  1. Ungranted default worker denial + version mismatch & malformed header rejection.
  2. Full 5-domain round-trip: AudioPlayback into real kernel mixer, CameraLease with
     bounded inflight backpressure & explicit frame release, bounded MicStream,
     capability-scoped TlsHttp (allowlist + read-only + traversal + size caps), and
     ScopedStorage (private binary namespace + opaque handle) + Preferences.
  3. Live mid-stream microphone revocation: verifies active capture indicator (`1 -> 0`),
     pre-revoke PCM delivery, immediate `Revoked` (`EACCES`) on next read, and 0 samples
     leaked post-revoke.
  4. Sudden Ring-3 `#UD` crash while holding live audio, mic, 2 unreturned camera frames,
     and storage handles: verifies 100% atomic reclamation and 0 leaked pages.
"""
import argparse
import json
from pathlib import Path
import tempfile
import time

from cranos_ctl import CranosClient
from make_usb_image import build_image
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


def wait_mic_active(client: CranosClient, timeout_s: float = 10.0):
    deadline = time.monotonic() + timeout_s
    while True:
        st = get_json(client, "/services/ipc/status")
        assert st.get("ok"), st
        if st.get("active_mic_streams", 0) >= 1 and st.get("mic_capture_active"):
            return st
        assert time.monotonic() < deadline, f"mic stream never became active: {st}"
        time.sleep(0.01)


def wait_mic_bytes_read(client: CranosClient, min_bytes: int, timeout_s: float = 10.0):
    deadline = time.monotonic() + timeout_s
    while True:
        st = get_json(client, "/services/ipc/status")
        assert st.get("ok"), st
        if st.get("mic_bytes_read", 0) >= min_bytes:
            return st
        assert time.monotonic() < deadline, f"Ring-3 client did not drain mic PCM: {st}"
        time.sleep(0.01)


def assert_clean_broker(st: dict):
    assert st["ok"], st
    assert st["active_grants"] == 0, st
    assert st["active_audio_streams"] == 0, st
    assert st["mixer_ipc_sources"] == 0, st
    assert st["active_mic_streams"] == 0, st
    assert st["mic_capture_active"] is False, st
    assert st["active_camera_leases"] == 0, st
    assert st["active_camera_frames"] == 0, st
    assert st["active_storage_handles"] == 0, st
    assert st["allocated_bytes"] == 0, st


def exercise(port: int):
    client = CranosClient("127.0.0.1", port)
    base = get_json(client, "/services/ipc/status")
    assert_clean_broker(base)

    # [1/4] Ungranted worker + version mismatch & malformed header fail closed.
    s1 = post_json(
        client,
        "/worker/start",
        {"elf": "SERVICES.ELF", "args": ["services_probe", "ungranted"]},
    )
    r1 = wait_worker(client, s1["id"])
    assert r1["exit_code"] == 0 and r1["fault_vector"] is None, r1
    assert "SERVICES_UNGRANTED_OK denied=6 malformed=2" in r1["stdout"], r1
    st1 = get_json(client, "/services/ipc/status")
    assert_clean_broker(st1)
    assert st1["unauthorized_attempts"] >= 6, st1
    print(
        f"[1/4] PASS ungranted worker & malformed frames denied "
        f"(unauthorized={st1['unauthorized_attempts']})",
        flush=True,
    )

    # [2/4] Full 5-domain round-trip over versioned cranos-abi IPC.
    for pat in (0xA1, 0xA2, 0xA3):
        cf = post_json(
            client,
            "/services/ipc/camera_frame",
            {"device_id": 1, "width": 4, "height": 2, "bytes": 32, "pattern": pat},
        )
        assert cf["ok"] and cf["device_id"] == 1, cf
    for host, prefix in (
        ("api.cranos.org", "/v1/"),
        ("ro.cranos.org", "/v1/"),
    ):
        tf = post_json(
            client,
            "/services/ipc/tls_fixture",
            {
                "host": host,
                "port": 443,
                "path_prefix": prefix,
                "status_code": 200,
                "body": '{"tls_ipc":"ok"}',
            },
        )
        assert tf["ok"], tf

    s2 = post_json(
        client,
        "/worker/start",
        {
            "elf": "SERVICES.ELF",
            "args": ["services_probe", "full"],
            "service_grants": {
                "audio": True,
                "mic": True,
                "mic_capacity": 1024,
                "camera_device": 1,
                "camera_inflight": 2,
                "tls_host": "api.cranos.org",
                "tls_ro_host": "ro.cranos.org",
                "storage_ns": "app.vault",
                "storage_ro_ns": "app.readonly",
                "storage_handle_bytes": 64,
                "prefs_ns": "app.prefs",
            },
        },
    )
    r2 = wait_worker(client, s2["id"])
    assert r2["exit_code"] == 0 and r2["fault_vector"] is None, r2
    assert "SERVICES_FULL_OK audio=1440 cam_frames=3 tls=3 storage_keys=1" in r2["stdout"], r2
    st2 = get_json(client, "/services/ipc/status")
    assert_clean_broker(st2)
    assert st2["audio_bytes_written"] >= 1440, st2
    assert st2["camera_frames_leased"] == 3, st2
    assert st2["camera_frames_released"] == 3, st2
    assert st2["provider_camera_frames_released"] == 3, st2
    assert st2["provider_camera_leases_opened"] == 1, st2
    assert st2["provider_camera_leases_released"] == 1, st2
    assert st2["tls_http_requests"] == 3, st2
    assert st2["storage_namespaces"] >= 1, st2
    print(
        f"[2/4] PASS all 5 cranpose-services domains over cranos-abi IPC "
        f"(audio={st2['audio_bytes_written']}B cam_leased={st2['camera_frames_leased']} "
        f"cam_released={st2['camera_frames_released']} tls={st2['tls_http_requests']})",
        flush=True,
    )

    # [3/4] Live mid-stream microphone revocation while Ring-3 process is actively reading.
    mic_read_before = st2["mic_bytes_read"]
    s3 = post_json(
        client,
        "/worker/start",
        {
            "elf": "SERVICES.ELF",
            "args": ["services_probe", "mic_revoke_wait"],
            "time_budget_ms": 25000,
            "service_grants": {"mic": True, "mic_capacity": 1024},
        },
    )
    live_mic = wait_mic_active(client)
    proc_id = live_mic["active_worker_proc_id"]
    assert proc_id > 0, live_mic
    p1 = post_json(
        client,
        "/services/ipc/mic_pcm",
        {"proc_id": proc_id, "bytes": 64, "pattern": 0x33},
    )
    assert p1["ok"] and p1["streams_fed"] == 1 and p1["mic_capture_active"], p1
    wait_mic_bytes_read(client, mic_read_before + 64)
    p2 = post_json(
        client,
        "/services/ipc/mic_pcm",
        {"proc_id": proc_id, "bytes": 64, "pattern": 0x44},
    )
    assert p2["ok"] and p2["streams_fed"] == 1, p2
    wait_mic_bytes_read(client, mic_read_before + 128)

    rev = post_json(
        client,
        "/services/ipc/revoke",
        {"proc_id": proc_id, "domain": "mic_stream"},
    )
    assert rev["ok"], rev
    assert rev["grants_revoked"] == 1, rev
    assert rev["mic_streams_closed"] == 1, rev
    assert rev["active_mic_streams"] == 0, rev
    assert rev["mic_capture_active"] is False, rev

    post_rev_push = post_json(
        client,
        "/services/ipc/mic_pcm",
        {"proc_id": proc_id, "bytes": 64, "pattern": 0xEE},
    )
    assert post_rev_push["ok"] and post_rev_push["streams_fed"] == 0, post_rev_push

    r3 = wait_worker(client, s3["id"])
    assert r3["exit_code"] == 0 and r3["fault_vector"] is None, r3
    assert "SERVICES_MIC_REVOKED_OK" in r3["stdout"] and "post_leaked=0" in r3["stdout"], r3
    st3 = get_json(client, "/services/ipc/status")
    assert_clean_broker(st3)
    assert st3["mic_bytes_read"] == mic_read_before + 128, st3
    print(
        f"[3/4] PASS live mid-stream mic revocation "
        f"(pre_bytes=128 post_leaked=0 mic_capture_active=false)",
        flush=True,
    )

    # [4/4] Sudden Ring-3 #UD crash while holding live audio, mic, 2 unreturned camera frames, storage.
    for pat in (0xB1, 0xB2):
        cf = post_json(
            client,
            "/services/ipc/camera_frame",
            {"device_id": 1, "width": 4, "height": 2, "bytes": 32, "pattern": pat},
        )
        assert cf["ok"], cf
    s4 = post_json(
        client,
        "/worker/start",
        {
            "elf": "SERVICES.ELF",
            "args": ["services_probe", "crash_leak"],
            "service_grants": {
                "audio": True,
                "mic": True,
                "mic_capacity": 512,
                "camera_device": 1,
                "camera_inflight": 2,
                "storage_handle_bytes": 64,
            },
        },
    )
    r4 = wait_worker(client, s4["id"])
    assert r4["fault_vector"] == 6, r4
    assert "SERVICES_CRASHING_NOW" in r4["stdout"], r4

    cleared = post_json(client, "/services/ipc/tls_fixture", {"clear": True})
    assert cleared["ok"] and cleared["fixtures"] == 0, cleared
    st4 = get_json(client, "/services/ipc/status")
    assert_clean_broker(st4)
    assert st4["camera_frames_leased"] == 5, st4
    assert st4["camera_frames_released"] == 5, st4
    assert st4["provider_camera_frames_released"] == 5, st4
    assert st4["provider_camera_leases_opened"] == 2, st4
    assert st4["provider_camera_leases_released"] == 2, st4
    wstats = get_json(client, "/worker/stats")
    assert not wstats["busy"] and wstats["allocated_bytes"] == 0, wstats
    print(
        f"[4/4] PASS crash zero-leak teardown across all 5 domains "
        f"(reclaimed_cam_frames={st4['camera_frames_released']}/{st4['camera_frames_leased']} "
        f"allocated_bytes=0)",
        flush=True,
    )

    verdict = {
        "passed": True,
        "ungranted_denied": st1["unauthorized_attempts"],
        "audio_bytes_written": st4["audio_bytes_written"],
        "camera_frames_leased": st4["camera_frames_leased"],
        "camera_frames_released": st4["camera_frames_released"],
        "mic_bytes_pre_revoke": 128,
        "mic_post_revoke_leaked": 0,
        "tls_http_requests": st4["tls_http_requests"],
        "crash_fault_vector": r4["fault_vector"],
        "active_grants_after": st4["active_grants"],
        "allocated_bytes_after": st4["allocated_bytes"],
    }
    print("SERVICES_IPC_VERDICT=" + json.dumps(verdict, sort_keys=True), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--efi", required=True, type=Path)
    parser.add_argument("--probe", required=True, type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="cranos-services-ipc-") as directory:
        tmp = Path(directory)
        image = tmp / "services-ipc.img"
        build_image(
            str(args.efi),
            str(image),
            None,
            extra_esp_files=[("SERVICES.ELF", str(args.probe))],
            net_cfg=NETWORK,
        )
        probe(tmp, image, virtual_clock=True, exercise=exercise)
