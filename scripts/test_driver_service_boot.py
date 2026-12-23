#!/usr/bin/env python3
"""Verify Track F Stage 4h: persistent long-lived Ring-3 driver service daemons across SimDevice,
mediated xHCI USB Serial (FTDI 0403:6001), and hardware-IOMMU PCI DMA+MSI (`edu` 1234:11e8 under
both AMD-Vi and Intel VT-d).

Boot 1:
- Proves one-shot trials calling `DRV_OP_SVC_POLL_REQ` / `DRV_OP_SVC_REPLY` fail closed (`EACCES`).
- Proves strict `launch_mode` validation (`service` vs `one_shot`) and rejects starting a `one_shot`
  installed driver as a persistent service.
- Trials and installs `svc-sim`, `svc-ftdi`, and `svc-edu` with `launch_mode="service"`.
- Exercises `svc-sim`:
  - Serves 3 live IPC requests (`ping`, `xor:12345678`, `xor:deadbeef`) on the SAME `instance_id`
    (zero process respawn).
  - Injects Ring-3 `#UD` crash (`crash`), verifies in-flight IPC aborts cleanly, grants are revoked
    with zero leaks, kernel auto-restarts with `instance_id + 1` and `restarts == 1`, and the next
    live `xor:` request succeeds.
  - Exhausts `MAX_SERVICE_RESTARTS = 3` and verifies permanent fail-closed `state == "faulted"`
    with zero active grants and zero leaked pages.
  - Restarts manually (`restarts == 0`), sends `"spin"` (hostile CPU spin), verifies HTTP/desktop
    responsiveness p99 < 50 ms under LAPIC preemption, cancels the in-flight request via
    `POST /drivers/service/cancel_call`, and stops cleanly with `leaked_bytes == 0`.
- Exercises `svc-ftdi`:
  - Verifies a concurrent `trial` targeting FTDI `0403:6001` iface 0 is rejected while `svc-ftdi`
    holds the interface.
  - Serves 2 live `"echo:..."` requests over real xHCI Bulk OUT/IN against the Unix socket echo
    server on the SAME `instance_id`.
  - Injects `"crash"` (`#UD`), verifies xHCI quiesce + grant revocation + clean auto-restart
    (`restarts == 1`, `instance_id + 1`), and serves a 3rd live `"echo:..."` cleanly.
- Exercises `svc-edu` (under AMD-Vi or Intel VT-d):
  - Verifies `iommu_driver_domain_active == true` and concurrent PCI trial on `edu` is rejected.
  - Serves 2 consecutive live `"dma:..."` 64-byte 4 KiB IOMMU DMA + 2 physical MSI roundtrips on
    the SAME `instance_id`.
  - Stops `svc-edu` and `svc-ftdi`, confirming `iommu_driver_domain_active == false`,
    `services_running == 0`, and `allocated_bytes == 0`.

Boot 2 (cold reboot of Boot 1's ESP with NO LLM):
- Proves ALL 3 installed `launch_mode="service"` drivers (`svc-sim`, `svc-ftdi`, `svc-edu`)
  auto-start persistently at boot without LLM and immediately serve live Sim, USB FTDI echo, and
  PCI 4 KiB IOMMU DMA+MSI IPC calls.
- Proves `POST /drivers/uninstall` on running `svc-ftdi` cleanly stops and revokes the active
  daemon BEFORE removing it from the persistent store.
- Proves a hostile persistent PCI driver (`"oob"`: fires out-of-bounds DMA past 4 KiB and refuses
  to exit) is proactively killed by the kernel's hardware AMD-Vi / Intel VT-d fault watcher, its IPC
  call aborted with `"hardware IOMMU fault"`, and permanently transitioned to `state == "quarantined"`
  (blocking both automatic and manual restarts).
"""
import argparse
import json
from pathlib import Path
import tempfile
import time

from cranos_ctl import CranosClient
from make_usb_image import build_image
from test_driver_boot import UsbSerialEchoServer
from test_iommu_boot import amd_iommu_device_arg, get_json, post_json, wait_driver_job
from test_task_boot import probe

NETWORK = "ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3"
PCI_EDU_SLOT = 7


def find_service(status: dict, name: str) -> dict | None:
    for svc in status.get("services", []):
        if svc.get("name") == name:
            return svc
    return None


def wait_service_state(
    client: CranosClient,
    name: str,
    *,
    state: str | None = None,
    min_instance_id: int | None = None,
    timeout_s: float = 15.0,
) -> dict:
    deadline = time.monotonic() + timeout_s
    last = None
    while time.monotonic() < deadline:
        st = get_json(client, "/drivers")
        svc = find_service(st, name)
        last = svc
        if svc is not None:
            state_ok = state is None or svc.get("state") == state
            inst_ok = min_instance_id is None or svc.get("instance_id", 0) >= min_instance_id
            if state_ok and inst_ok:
                return svc
        time.sleep(0.03)
    raise AssertionError(f"service {name!r} did not reach state={state} min_inst={min_instance_id}: {last}")


def wait_inflight(client: CranosClient, name: str, timeout_s: float = 5.0):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        svc = find_service(get_json(client, "/drivers"), name)
        if svc is not None and svc.get("pending_requests", 1) == 0:
            return
        time.sleep(0.005)
    raise AssertionError(f"service {name!r} did not dequeue pending request into in_flight")


def service_call_and_wait(
    client: CranosClient,
    name: str,
    payload: str,
    *,
    expect_ok: bool = True,
    timeout_s: float = 20.0,
) -> dict:
    call = post_json(client, "/drivers/service/call", {"name": name, "payload": payload})
    assert call["ok"] and call["req_id"] > 0, call
    req_id = call["req_id"]
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        rep = get_json(client, f"/drivers/service/reply?name={name}&id={req_id}")
        if not rep.get("pending", False):
            if expect_ok:
                assert rep.get("ok"), (name, payload, rep)
            return rep
        time.sleep(0.02)
    raise AssertionError(f"service_call {name!r} payload={payload!r} req_id={req_id} timed out")


def find_edu_bdf() -> tuple[int, int, int, str]:
    return 0, PCI_EDU_SLOT, 0, f"00:{PCI_EDU_SLOT:02x}.0"


def check_ftdi_echo(client, server: UsbSerialEchoServer, text: str, instance_id: int | None = None):
    # Count each request separately so a timeout shows which side received the bytes.
    before = server.bytes_echoed
    reply = service_call_and_wait(client, "svc-ftdi", f"echo:{text}", expect_ok=False)
    host_rx = server.bytes_echoed - before
    expected = len(text.encode()) + 1  # The driver appends a newline.
    assert reply["ok"] and host_rx == expected, f"{text}: {host_rx=} {expected=} {reply=}"
    assert reply["payload"] == f"USB_ECHO_OK bytes={expected} text={text}", reply
    if instance_id is not None:
        assert reply["instance_id"] == instance_id, reply


def exercise_boot1(port: int, label: str, echo_server: UsbSerialEchoServer):
    client = CranosClient("127.0.0.1", port)
    st0 = get_json(client, "/drivers")
    assert st0["ok"] and st0["iommu_hw_present"] and st0["iommu_pci_isolatable"], st0

    # 1. One-shot trial cannot invoke persistent service IPC syscalls (`EACCES`).
    denied_job = post_json(
        client,
        "/drivers/trial",
        {
            "name": "oneshot-svc-denied",
            "revision": 1,
            "elf": "DRVPROBE.ELF",
            "device": {"kind": "sim", "device_id": 1},
            "capabilities": [{"kind": "sim_device", "device_id": 1, "max_regs": 16, "allow_write": True}],
            "args": ["drvprobe", "service_denied_trial"],
        },
    )
    denied_res = wait_driver_job(client, denied_job["id"])
    assert denied_res["ok"] and denied_res["passed"] and "DRV_SVC_DENIED_OK" in denied_res["stdout"], denied_res
    assert denied_res["unauthorized_attempts"] == 2 and denied_res["leaked_bytes"] == 0, denied_res

    # Install one_shot driver and confirm `service_start` rejects it cleanly.
    post_json(client, "/drivers/install", {"name": "oneshot-svc-denied", "revision": 1})
    bad_start = post_json(client, "/drivers/service/start", {"name": "oneshot-svc-denied"}, expected=422)
    assert not bad_start["ok"] and "launch_mode='service'" in bad_start.get("error", ""), bad_start
    post_json(client, "/drivers/uninstall", {"name": "oneshot-svc-denied"})

    # Reject unsupported launch_mode string.
    bad_mode = post_json(
        client,
        "/drivers/trial",
        {
            "name": "bad-mode",
            "revision": 1,
            "launch_mode": "daemon",
            "elf": "DRVPROBE.ELF",
            "device": {"kind": "sim", "device_id": 1},
            "capabilities": [{"kind": "sim_device", "device_id": 1, "max_regs": 16, "allow_write": True}],
        },
        expected=422,
    )
    assert not bad_mode["ok"] and "launch_mode" in bad_mode.get("error", ""), bad_mode
    print(f"PASS [{label}] one-shot service IPC denied (EACCES) & strict launch_mode policy enforced", flush=True)

    # 2. Trial + install persistent `svc-sim`, `svc-ftdi`, and `svc-edu`.
    bus, dev, func, edu_bdf = find_edu_bdf()

    sim_trial = post_json(
        client,
        "/drivers/trial",
        {
            "name": "svc-sim",
            "revision": 1,
            "launch_mode": "service",
            "elf": "DRVPROBE.ELF",
            "device": {"kind": "sim", "device_id": 1},
            "capabilities": [{"kind": "sim_device", "device_id": 1, "max_regs": 16, "allow_write": True}],
            "args": ["drvprobe", "sim_probe", "1"],
        },
    )
    assert wait_driver_job(client, sim_trial["id"])["passed"]
    post_json(client, "/drivers/install", {"name": "svc-sim", "revision": 1})

    ftdi_trial = post_json(
        client,
        "/drivers/trial",
        {
            "name": "svc-ftdi",
            "revision": 1,
            "launch_mode": "service",
            "elf": "DRVPROBE.ELF",
            "device": {"kind": "usb_interface", "vendor_id": 0x0403, "product_id": 0x6001, "interface": 0},
            "capabilities": [
                {
                    "kind": "usb_interface",
                    "vendor_id": 0x0403,
                    "product_id": 0x6001,
                    "interface": 0,
                    "allow_control": True,
                    "allow_bulk": True,
                }
            ],
            "args": ["drvprobe", "autostart"],
        },
    )
    assert wait_driver_job(client, ftdi_trial["id"])["passed"]
    post_json(client, "/drivers/install", {"name": "svc-ftdi", "revision": 1})

    edu_trial = post_json(
        client,
        "/drivers/trial",
        {
            "name": "svc-edu",
            "revision": 1,
            "launch_mode": "service",
            "elf": "DRVPROBE.ELF",
            "device": {"kind": "pci", "vendor_id": 0x1234, "device_id": 0x11E8},
            "capabilities": [
                {
                    "kind": "pci_mmio",
                    "bus": bus,
                    "dev": dev,
                    "func": func,
                    "bar_index": 0,
                    "max_bytes": 0x10_0000,
                    "allow_write": True,
                },
                {
                    "kind": "pci_dma",
                    "bus": bus,
                    "dev": dev,
                    "func": func,
                    "max_dma_bytes": 4096,
                    "iommu_required": True,
                },
                {"kind": "pci_irq", "bus": bus, "dev": dev, "func": func},
            ],
            "dma_budget_bytes": 4096,
            "args": ["drvprobe", "pci_edu_irq"],
        },
    )
    assert wait_driver_job(client, edu_trial["id"])["passed"]
    post_json(client, "/drivers/install", {"name": "svc-edu", "revision": 1})

    # 3. Persistent `svc-sim`: zero-respawn IPC, crash revocation + bounded restart, spin preemption.
    start_sim = post_json(client, "/drivers/service/start", {"name": "svc-sim"})
    assert start_sim["ok"] and start_sim["active_grants"] == 1, start_sim
    inst1 = start_sim["instance_id"]

    r_ping = service_call_and_wait(client, "svc-sim", "ping")
    assert r_ping["payload"] == "SIM_SVC_PONG" and r_ping["instance_id"] == inst1, r_ping
    r_x1 = service_call_and_wait(client, "svc-sim", "xor:12345678")
    assert "SIM_XOR_OK data0=0xb7910c22 irq=1" in r_x1["payload"] and r_x1["instance_id"] == inst1, r_x1
    r_x2 = service_call_and_wait(client, "svc-sim", "xor:deadbeef")
    assert "SIM_XOR_OK data0=0x7b08e4b5 irq=1" in r_x2["payload"] and r_x2["instance_id"] == inst1, r_x2

    # Cancel a finite delayed in-flight call while a 2nd caller is queued behind it:
    # - 1st caller immediately sees terminal "request cancelled".
    # - Daemon finishes delayed work, late reply is discarded cleanly (Ok(())), zero restarts!
    # - 2nd caller succeeds on the EXACT SAME instance_id, and 1st caller stays "request cancelled".
    delay_call = post_json(client, "/drivers/service/call", {"name": "svc-sim", "payload": "delay:250"})
    wait_inflight(client, "svc-sim")
    queued_call = post_json(client, "/drivers/service/call", {"name": "svc-sim", "payload": "xor:0000beef"})
    cancel_delay = post_json(
        client,
        "/drivers/service/cancel_call",
        {"name": "svc-sim", "id": delay_call["req_id"]},
    )
    assert cancel_delay["ok"] and cancel_delay["cancelled"], cancel_delay
    rep_cancelled = get_json(client, f"/drivers/service/reply?name=svc-sim&id={delay_call['req_id']}")
    assert not rep_cancelled["pending"] and not rep_cancelled["ok"] and rep_cancelled["error"] == "request cancelled", rep_cancelled
    deadline = time.monotonic() + 15.0
    rep_queued = None
    while time.monotonic() < deadline:
        rep_queued = get_json(client, f"/drivers/service/reply?name=svc-sim&id={queued_call['req_id']}")
        if not rep_queued.get("pending", False):
            break
        time.sleep(0.02)
    assert rep_queued and rep_queued["ok"] and "SIM_XOR_OK" in rep_queued["payload"] and rep_queued["instance_id"] == inst1, rep_queued
    svc_no_restart = find_service(get_json(client, "/drivers"), "svc-sim")
    assert svc_no_restart["restarts"] == 0 and svc_no_restart["instance_id"] == inst1, svc_no_restart
    rep_still_cancelled = get_json(client, f"/drivers/service/reply?name=svc-sim&id={delay_call['req_id']}")
    assert not rep_still_cancelled["ok"] and rep_still_cancelled["error"] == "request cancelled", rep_still_cancelled

    # Inject Ring-3 #UD crash -> aborts in-flight call, revokes grants, auto-restarts with inst1 + 1.
    r_crash = service_call_and_wait(client, "svc-sim", "crash", expect_ok=False)
    assert not r_crash["ok"] and "fault vector 6" in (r_crash.get("error") or ""), r_crash
    svc_after_1 = wait_service_state(client, "svc-sim", state="running", min_instance_id=inst1 + 1)
    assert svc_after_1["restarts"] == 1 and svc_after_1["last_leaked_bytes"] == 0 and svc_after_1["last_revoked"] >= 1, svc_after_1
    r_x3 = service_call_and_wait(client, "svc-sim", "xor:0000cafe")
    assert "SIM_XOR_OK" in r_x3["payload"] and r_x3["instance_id"] == svc_after_1["instance_id"], r_x3

    # Exhaust remaining restart budget (restarts 2, 3, then 4th crash -> permanently `faulted`).
    cur_inst = svc_after_1["instance_id"]
    for expected_restarts in (2, 3):
        rep = service_call_and_wait(client, "svc-sim", "crash", expect_ok=False)
        assert not rep["ok"], rep
        svc_next = wait_service_state(client, "svc-sim", state="running", min_instance_id=cur_inst + 1)
        assert svc_next["restarts"] == expected_restarts and svc_next["last_leaked_bytes"] == 0, svc_next
        cur_inst = svc_next["instance_id"]
    rep_final = service_call_and_wait(client, "svc-sim", "crash", expect_ok=False)
    assert not rep_final["ok"], rep_final
    svc_faulted = wait_service_state(client, "svc-sim", state="faulted")
    assert not svc_faulted["running"] and svc_faulted["active_grants"] == 0 and svc_faulted["last_leaked_bytes"] == 0, svc_faulted

    # Manual restart resets budget; spinning daemon stays preempted (< 50 ms p99 HTTP/desktop) and stops cleanly.
    start_spin = post_json(client, "/drivers/service/start", {"name": "svc-sim"})
    assert start_spin["ok"], start_spin
    spin_call = post_json(client, "/drivers/service/call", {"name": "svc-sim", "payload": "spin"})
    assert spin_call["ok"], spin_call
    latencies_ms = []
    for _ in range(15):
        t0 = time.monotonic()
        _ = get_json(client, "/drivers")
        latencies_ms.append((time.monotonic() - t0) * 1000.0)
    latencies_ms.sort()
    p99_ms = latencies_ms[min(len(latencies_ms) - 1, int(len(latencies_ms) * 0.99))]
    assert p99_ms < 50.0, f"spinning Ring-3 driver service stalled desktop/HTTP p99={p99_ms:.2f}ms"
    cancel_req = post_json(
        client,
        "/drivers/service/cancel_call",
        {"name": "svc-sim", "id": spin_call["req_id"]},
    )
    assert cancel_req["ok"] and cancel_req["cancelled"], cancel_req
    stop_sim = post_json(client, "/drivers/service/stop", {"name": "svc-sim"})
    assert (
        stop_sim["ok"]
        and stop_sim["was_running"]
        and stop_sim["exit_code"] == -1
        and stop_sim["active_grants_after"] == 0
        and stop_sim["leaked_bytes"] == 0
    ), stop_sim
    print(
        f"PASS [{label}] svc-sim persistent IPC, delayed-cancel+queued-caller (0 restarts), #UD cap (3/3), spin p99={p99_ms:.2f}ms & abnormal stop",
        flush=True,
    )

    # 4. Persistent `svc-ftdi`: USB exclusivity, live Bulk OUT/IN echo across same instance, crash-recovery.
    start_ftdi = post_json(client, "/drivers/service/start", {"name": "svc-ftdi"})
    assert start_ftdi["ok"] and start_ftdi["active_grants"] == 1, start_ftdi
    ftdi_inst = start_ftdi["instance_id"]

    # Concurrent trial targeting the same USB interface MUST fail closed while `svc-ftdi` holds it.
    conflict_usb = post_json(
        client,
        "/drivers/trial",
        {
            "name": "usb-conflict",
            "revision": 1,
            "elf": "DRVPROBE.ELF",
            "device": {"kind": "usb_interface", "vendor_id": 0x0403, "product_id": 0x6001, "interface": 0},
            "capabilities": [
                {
                    "kind": "usb_interface",
                    "vendor_id": 0x0403,
                    "product_id": 0x6001,
                    "interface": 0,
                    "allow_control": True,
                    "allow_bulk": True,
                }
            ],
            "args": ["drvprobe", "autostart"],
        },
    )
    conflict_usb_res = wait_driver_job(client, conflict_usb["id"])
    assert not conflict_usb_res["passed"] and "already claimed by active driver service 'svc-ftdi'" in (conflict_usb_res.get("error") or ""), conflict_usb_res

    check_ftdi_echo(client, echo_server, "DAEMON-MSG-1", ftdi_inst)
    check_ftdi_echo(client, echo_server, "DAEMON-MSG-22", ftdi_inst)

    # Crash FTDI daemon -> xHCI quiesce + grant revocation + auto-restart -> live echo #3 works!
    ftdi_crash = service_call_and_wait(client, "svc-ftdi", "crash", expect_ok=False)
    assert not ftdi_crash["ok"], ftdi_crash
    ftdi_restarted = wait_service_state(client, "svc-ftdi", state="running", min_instance_id=ftdi_inst + 1)
    assert ftdi_restarted["restarts"] == 1 and ftdi_restarted["last_leaked_bytes"] == 0, ftdi_restarted
    check_ftdi_echo(client, echo_server, "AFTER-CRASH", ftdi_restarted["instance_id"])
    print(
        f"PASS [{label}] svc-ftdi persistent USB Serial daemon (exclusivity + 3 live echoes + #UD auto-restart)",
        flush=True,
    )

    # 5. Persistent `svc-edu` under AMD-Vi / Intel VT-d 4 KiB IOMMU + physical MSI.
    start_edu = post_json(client, "/drivers/service/start", {"name": "svc-edu"})
    assert start_edu["ok"] and start_edu["active_grants"] == 3, start_edu
    edu_inst = start_edu["instance_id"]
    st_edu = get_json(client, "/drivers")
    assert st_edu["iommu_driver_domain_active"], st_edu

    # Concurrent PCI trial on `edu` MUST fail closed while `svc-edu` holds the exclusive lease.
    conflict_pci = post_json(
        client,
        "/drivers/trial",
        {
            "name": "pci-conflict",
            "revision": 1,
            "elf": "DRVPROBE.ELF",
            "device": {"kind": "pci", "vendor_id": 0x1234, "device_id": 0x11E8},
            "capabilities": [
                {
                    "kind": "pci_mmio",
                    "bus": bus,
                    "dev": dev,
                    "func": func,
                    "bar_index": 0,
                    "max_bytes": 0x10_0000,
                    "allow_write": False,
                }
            ],
            "args": ["drvprobe", "pci_edu_ro"],
        },
    )
    conflict_pci_res = wait_driver_job(client, conflict_pci["id"])
    assert not conflict_pci_res["passed"] and "already reserved" in (conflict_pci_res.get("error") or ""), conflict_pci_res

    d1 = service_call_and_wait(client, "svc-edu", "dma:11")
    assert "PCI_DMA_OK" in d1["payload"] and "seed=0x11 bytes=64 irqs=2" in d1["payload"] and d1["instance_id"] == edu_inst, d1
    d2 = service_call_and_wait(client, "svc-edu", "dma:5a")
    assert "PCI_DMA_OK" in d2["payload"] and "seed=0x5a bytes=64 irqs=2" in d2["payload"] and d2["instance_id"] == edu_inst, d2

    stop_edu = post_json(client, "/drivers/service/stop", {"name": "svc-edu"})
    assert stop_edu["ok"] and stop_edu["was_running"] and stop_edu["active_grants_after"] == 0 and stop_edu["leaked_bytes"] == 0 and not stop_edu["iommu_quarantined"], stop_edu
    stop_ftdi = post_json(client, "/drivers/service/stop", {"name": "svc-ftdi"})
    assert stop_ftdi["ok"] and stop_ftdi["was_running"] and stop_ftdi["active_grants_after"] == 0 and stop_ftdi["leaked_bytes"] == 0, stop_ftdi

    st_end = get_json(client, "/drivers")
    assert not st_end["iommu_driver_domain_active"], st_end
    assert st_end["services_running"] == 0 and st_end["allocated_bytes"] == 0, st_end

    # 6. Stopped history entries MUST NOT consume the 4 active service slots (stop A..D, start E).
    for extra_name in ("svc-extra1", "svc-extra2"):
        tr = post_json(
            client,
            "/drivers/trial",
            {
                "name": extra_name,
                "revision": 1,
                "launch_mode": "service",
                "elf": "DRVPROBE.ELF",
                "device": {"kind": "sim", "device_id": 1},
                "capabilities": [{"kind": "sim_device", "device_id": 1, "max_regs": 16, "allow_write": True}],
                "args": ["drvprobe", "sim_probe", "1"],
            },
        )
        assert wait_driver_job(client, tr["id"])["passed"]
        post_json(client, "/drivers/install", {"name": extra_name, "revision": 1})
    # Start & stop 4th distinct service (svc-extra1) so 4 stopped entries exist in history,
    # then verify starting 5th distinct service (svc-extra2) succeeds cleanly!
    post_json(client, "/drivers/service/start", {"name": "svc-extra1"})
    post_json(client, "/drivers/service/stop", {"name": "svc-extra1"})
    st_4_stopped = get_json(client, "/drivers")
    assert st_4_stopped["services_running"] == 0 and len(st_4_stopped["services"]) >= 4, st_4_stopped
    start_5th = post_json(client, "/drivers/service/start", {"name": "svc-extra2"})
    assert start_5th["ok"], start_5th
    r5 = service_call_and_wait(client, "svc-extra2", "ping")
    assert r5["payload"] == "SIM_SVC_PONG", r5
    stop_5th = post_json(client, "/drivers/service/stop", {"name": "svc-extra2"})
    assert stop_5th["ok"] and stop_5th["leaked_bytes"] == 0 and stop_5th["allocated_bytes"] == 0, stop_5th
    post_json(client, "/drivers/uninstall", {"name": "svc-extra1"})
    post_json(client, "/drivers/uninstall", {"name": "svc-extra2"})

    # 7. Install a 4th persistent service backed by a distinct ELF (`BADPROBE.ELF`) that we will
    #    corrupt on disk before Boot 2 to verify boot autostart records an explicit failure receipt.
    bad_trial = post_json(
        client,
        "/drivers/trial",
        {
            "name": "svc-bad-elf",
            "revision": 1,
            "launch_mode": "service",
            "elf": "BADPROBE.ELF",
            "device": {"kind": "sim", "device_id": 1},
            "capabilities": [{"kind": "sim_device", "device_id": 1, "max_regs": 16, "allow_write": True}],
            "args": ["drvprobe", "sim_probe", "1"],
        },
    )
    assert wait_driver_job(client, bad_trial["id"])["passed"]
    post_json(client, "/drivers/install", {"name": "svc-bad-elf", "revision": 1})
    print(
        f"PASS [{label}] svc-edu persistent PCI IOMMU+MSI daemon ({edu_bdf}, 2 DMA+MSI calls, 5th-service start after 4 stops, zero leaks)",
        flush=True,
    )


def exercise_boot2(port: int, label: str, echo_server: UsbSerialEchoServer):
    client = CranosClient("127.0.0.1", port)
    # Wait for all 3 valid persistent services to auto-start and `svc-bad-elf` to fail explicitly.
    for name in ("svc-sim", "svc-ftdi", "svc-edu"):
        wait_service_state(client, name, state="running", timeout_s=20.0)
    bad_svc = wait_service_state(client, "svc-bad-elf", state="faulted", timeout_s=20.0)
    assert "SHA-256 mismatch" in (bad_svc.get("last_error") or ""), bad_svc
    receipts = get_json(client, "/drivers/receipts")["receipts"]
    bad_receipts = [
        r
        for r in receipts
        if r.get("action") == "boot_service_start"
        and r.get("driver") == "svc-bad-elf"
        and not r.get("ok", True)
        and "SHA-256 mismatch" in r.get("detail", "")
    ]
    assert bad_receipts, f"missing boot_service_start failure receipt for svc-bad-elf: {receipts[-8:]}"

    st = get_json(client, "/drivers")
    assert st["service_autostart_pending"] == 0 and st["services_running"] == 3, st
    assert st["iommu_driver_domain_active"], st

    # Serve live IPC requests immediately after boot on all 3 auto-started daemons!
    r_sim = service_call_and_wait(client, "svc-sim", "xor:00001337")
    assert "SIM_XOR_OK" in r_sim["payload"], r_sim

    check_ftdi_echo(client, echo_server, "BOOT2-LIVE-DAEMON")

    r_edu = service_call_and_wait(client, "svc-edu", "dma:a7")
    assert "PCI_DMA_OK" in r_edu["payload"] and "seed=0xa7 bytes=64 irqs=2" in r_edu["payload"], r_edu
    print(
        f"PASS [{label}] Boot 2 cold-reboot autostart: 3 valid services live + corrupt-ELF boot failure receipt recorded",
        flush=True,
    )

    # Uninstalling a running persistent service with an in-flight call MUST tear it down cleanly
    # AND preserve the caller's terminal "driver uninstalled" reply instead of "unknown driver service".
    inflight_uninst = post_json(client, "/drivers/service/call", {"name": "svc-ftdi", "payload": "delay:600"})
    wait_inflight(client, "svc-ftdi")
    uninst = post_json(client, "/drivers/uninstall", {"name": "svc-ftdi"})
    assert uninst["ok"], uninst
    rep_uninst = get_json(client, f"/drivers/service/reply?name=svc-ftdi&id={inflight_uninst['req_id']}")
    assert not rep_uninst["pending"] and not rep_uninst["ok"] and rep_uninst["error"] == "driver uninstalled", rep_uninst
    st_after_uninst = get_json(client, "/drivers")
    assert find_service(st_after_uninst, "svc-ftdi") is None and st_after_uninst["services_running"] == 2, st_after_uninst

    # Clean up `svc-bad-elf` so Boot 3 exercises clean `svc-edu` cancel-before-late-reply teardown.
    post_json(client, "/drivers/uninstall", {"name": "svc-bad-elf"})

    # Hostile persistent PCI service fires 4 KiB OOB DMA and refuses to exit -> kernel proactive
    # hardware IOMMU fault detector kills it, aborts IPC, and permanently quarantines it!
    r_oob = service_call_and_wait(client, "svc-edu", "oob", expect_ok=False, timeout_s=15.0)
    assert not r_oob["ok"] and "hardware IOMMU fault" in (r_oob.get("error") or ""), r_oob
    svc_q = wait_service_state(client, "svc-edu", state="quarantined")
    assert not svc_q["running"] and svc_q["active_grants"] == 0 and svc_q["last_leaked_bytes"] == 0 and svc_q["last_iommu_quarantined"], svc_q
    restart_denied = post_json(client, "/drivers/service/start", {"name": "svc-edu"}, expected=422)
    assert not restart_denied["ok"] and "quarantined" in restart_denied.get("error", ""), restart_denied

    stop_sim = post_json(client, "/drivers/service/stop", {"name": "svc-sim"})
    assert stop_sim["ok"] and stop_sim["leaked_bytes"] == 0, stop_sim
    st_final = get_json(client, "/drivers")
    assert st_final["services_running"] == 0 and st_final["allocated_bytes"] == 0, st_final
    print(
        f"PASS [{label}] Boot 2 live uninstall preserved abort reply + proactive hostile OOB DMA IOMMU quarantine (allocated_bytes=0)",
        flush=True,
    )


def exercise_boot3_cancel_stop_quarantine(port: int, label: str):
    """Boot 3: verify cancelling an active legacy PCI DMA call followed immediately by service_stop
    before the late reply retains physical in-flight ownership and forces abnormal fail-closed
    IOMMU quarantine."""
    client = CranosClient("127.0.0.1", port)
    wait_service_state(client, "svc-edu", state="running", timeout_s=20.0)
    wait_service_state(client, "svc-sim", state="running", timeout_s=20.0)
    dma_call = post_json(client, "/drivers/service/call", {"name": "svc-edu", "payload": "dma:cc"})
    # Confirm Ring-3 dequeued `dma:cc` into physical `in_flight` (QEMU `edu` takes 100 ms per DMA).
    wait_inflight(client, "svc-edu")
    time.sleep(0.015)
    cancel = post_json(
        client,
        "/drivers/service/cancel_call",
        {"name": "svc-edu", "id": dma_call["req_id"]},
    )
    assert cancel["ok"] and cancel["cancelled"], cancel
    stop_edu = post_json(client, "/drivers/service/stop", {"name": "svc-edu"})
    assert (
        stop_edu["ok"]
        and stop_edu["was_running"]
        and stop_edu["exit_code"] == -1
        and stop_edu["iommu_quarantined"]
        and stop_edu["state"] == "quarantined"
        and stop_edu["active_grants_after"] == 0
        and stop_edu["leaked_bytes"] == 0
    ), stop_edu
    # Caller retains single terminal "request cancelled" reply (no duplicate abort overwrite).
    rep = get_json(client, f"/drivers/service/reply?name=svc-edu&id={dma_call['req_id']}")
    assert not rep["pending"] and not rep["ok"] and rep["error"] == "request cancelled", rep
    post_json(client, "/drivers/service/stop", {"name": "svc-sim"})
    assert get_json(client, "/drivers")["allocated_bytes"] == 0
    print(
        f"PASS [{label}] Boot 3 cancel+stop before late reply forced abnormal teardown & legacy PCI IOMMU quarantine",
        flush=True,
    )


def run_backend(tmp: Path, efi: Path, driver: Path, iommu: str):
    label = "amd-vi" if iommu == "amd" else "intel-vtd"
    sub = tmp / label
    sub.mkdir()
    bad_marker = b"CRANOS_BAD_ELF_TEST_MARKER_01\x00"
    corrupt_marker = b"CRANOS_BAD_ELF_CORRUPTED___01\x00"
    bad_elf = sub / "badprobe.elf"
    bad_elf.write_bytes(driver.read_bytes() + bad_marker)
    image = sub / f"{label}.img"
    build_image(
        str(efi),
        str(image),
        None,
        extra_esp_files=[("DRVPROBE.ELF", str(driver)), ("BADPROBE.ELF", str(bad_elf))],
        net_cfg=NETWORK,
    )
    ser_sock = sub / "usbser.sock"
    echo_server = UsbSerialEchoServer(ser_sock)
    try:
        iommu_dev = amd_iommu_device_arg() if iommu == "amd" else "intel-iommu,intremap=off"
        devices = (
            "-device",
            iommu_dev,
            "-device",
            f"edu,addr={PCI_EDU_SLOT:#x},dma_mask=0xffffffffffffffff",
            "-device",
            "qemu-xhci,id=usb,p2=6",
            "-chardev",
            f"socket,id=usbser0,path={ser_sock},server=off",
            "-device",
            "usb-serial,bus=usb.0,chardev=usbser0,always-plugged=on",
        )
        boot1 = sub / "boot1"
        boot1.mkdir()
        probe(
            boot1,
            image,
            extra_devices=devices,
            exercise=lambda port: exercise_boot1(port, label, echo_server),
        )
        # Corrupt the persisted `.DRV` copy of `BADPROBE.ELF` on the ESP before Boot 2.
        raw_img = bytearray(image.read_bytes())
        occurrences = 0
        pos = 0
        while True:
            idx = raw_img.find(bad_marker, pos)
            if idx < 0:
                break
            raw_img[idx : idx + len(bad_marker)] = corrupt_marker
            occurrences += 1
            pos = idx + len(bad_marker)
        assert occurrences >= 2, f"expected BADPROBE.ELF + installed .DRV copy in ESP, found {occurrences}"
        image.write_bytes(raw_img)

        boot2 = sub / "boot2"
        boot2.mkdir()
        probe(
            boot2,
            image,
            extra_devices=devices,
            exercise=lambda port: exercise_boot2(port, label, echo_server),
        )
        boot3 = sub / "boot3"
        boot3.mkdir()
        probe(
            boot3,
            image,
            extra_devices=devices,
            exercise=lambda port: exercise_boot3_cancel_stop_quarantine(port, label),
        )
    finally:
        echo_server.close()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--efi", required=True, type=Path)
    parser.add_argument("--driver", required=True, type=Path)
    parser.add_argument(
        "--iommu",
        choices=("amd", "intel", "both"),
        default="both",
        help="Hardware IOMMU backend(s) to verify (default: both)",
    )
    args = parser.parse_args()
    backends = ("amd", "intel") if args.iommu == "both" else (args.iommu,)
    with tempfile.TemporaryDirectory(prefix="cranos-drv-svc-") as directory:
        tmp = Path(directory)
        for backend in backends:
            run_backend(tmp, args.efi, args.driver, backend)


if __name__ == "__main__":
    main()
