#!/usr/bin/env python3
"""Verify Track F Stage 4 capability-based native Ring-3 driver SDK end-to-end under QEMU/KVM.

Exercises:
1. Mandatory IOMMU gate rejecting PCI DMA without an active per-driver IOMMU domain, plus
   device/capability consistency checks.
2. 1,050+ real Ring-3 INT 0x81 SYS_DRV_OP invalid requests -> 0 unauthorized accesses.
3. 100 injected device faults + Ring-3 #UD crashes -> clean grant revocation, device reset,
   driver restart, and 0 leaked pages/grants.
4. Mid-execution cancellation with immediate grant revocation and 0 leaked pages.
5. Mediated nonessential USB HID behind real xHCI (QEMU usb-tablet) with boot-keyboard isolation
   and cross-device VID:PID isolation.
6. Kernel-issued trial receipt enforcement, persistent ESP install, cold-reboot autostart without
   any LLM running, and persistent revision rollback.
"""
import argparse
import json
from pathlib import Path
import socket
import tempfile
import threading
import time
import urllib.request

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


def wait_job(client: CranosClient, job_id: int, timeout_s: float = 60.0):
    deadline = time.monotonic() + timeout_s
    while True:
        st = get_json(client, f"/drivers/status?id={job_id}")
        if not st.get("running"):
            return st
        assert time.monotonic() < deadline, f"driver job {job_id} timed out: {st}"
        time.sleep(0.01)


def wait_allocated(client: CranosClient, job_id: int, timeout_s: float = 10.0):
    deadline = time.monotonic() + timeout_s
    while True:
        st = get_json(client, f"/drivers/status?id={job_id}")
        assert st.get("ok") and st.get("running"), st
        if st.get("allocated_bytes", 0) > 0:
            return st
        assert time.monotonic() < deadline, f"driver job {job_id} never mapped pages: {st}"
        time.sleep(0.005)


def qmp_exec(qmp_path: Path, execute: str, arguments: dict | None = None):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as s:
        s.settimeout(5.0)
        s.connect(str(qmp_path))
        buf = b""

        def recv_line():
            nonlocal buf
            while b"\n" not in buf:
                chunk = s.recv(4096)
                if not chunk:
                    raise RuntimeError("QMP closed unexpectedly")
                buf += chunk
            line, buf = buf.split(b"\n", 1)
            return json.loads(line.decode())

        greeting = recv_line()
        assert "QMP" in greeting, greeting
        s.sendall((json.dumps({"execute": "qmp_capabilities"}) + "\n").encode())
        ack = recv_line()
        assert "return" in ack, ack
        cmd: dict = {"execute": execute}
        if arguments is not None:
            cmd["arguments"] = arguments
        s.sendall((json.dumps(cmd) + "\n").encode())
        while True:
            msg = recv_line()
            if "return" in msg:
                return msg["return"]
            if "error" in msg:
                raise RuntimeError(f"QMP error on {execute}: {msg}")


def qmp_send_events(qmp_path: Path, events: list[dict]):
    qmp_exec(qmp_path, "input-send-event", {"events": events})


class UsbSerialEchoServer:
    """In-process Unix socket echo backend wired to QEMU's usb-serial (FTDI 0403:6001) chardev."""

    def __init__(self, sock_path: Path):
        self.sock_path = sock_path
        self._stop = threading.Event()
        self.bytes_echoed = 0
        self._sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self._sock.bind(str(sock_path))
        self._sock.listen(4)
        self._sock.settimeout(0.1)
        self._thread = threading.Thread(target=self._serve, daemon=True)
        self._thread.start()

    def _serve(self):
        while not self._stop.is_set():
            try:
                conn, _ = self._sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            with conn:
                conn.settimeout(0.1)
                while not self._stop.is_set():
                    try:
                        data = conn.recv(4096)
                    except socket.timeout:
                        continue
                    except OSError:
                        break
                    if not data:
                        break
                    self.bytes_echoed += len(data)
                    conn.sendall(data)

    def close(self):
        self._stop.set()
        try:
            self._sock.close()
        except OSError:
            pass
        self._thread.join(timeout=2.0)


def exercise_boot1(port: int, qmp_path: Path, fault_rounds: int, check_timing: bool):
    client = CranosClient("127.0.0.1", port)
    info = get_json(client, "/drivers")
    assert info["ok"] and not info["busy"] and info["allocated_bytes"] == 0, info
    assert not info["iommu_driver_domain_active"], info
    assert any(d["device_id"] == 1 for d in info["sim_devices"]), info
    assert any(
        d["vendor_id"] == 0x0627 and d["product_id"] == 0x0001 and d["interface"] == 0
        for d in info["usb_hid_devices"]
    ), f"expected xHCI-bound QEMU usb-tablet in usb_hid_devices: {info}"
    usb_ifaces = info["usb_interface_devices"]
    serial_ifaces = [
        d
        for d in usb_ifaces
        if d["vendor_id"] == 0x0403
        and d["product_id"] == 0x6001
        and d["interface"] == 0
        and d.get("instance_id", 0) >= 1
        and any(e["ep_addr"] == 0x81 for e in d["endpoints"])
        and any(e["ep_addr"] == 0x02 for e in d["endpoints"])
    ]
    assert len(serial_ifaces) == 1, f"expected 1 xHCI-bound QEMU usb-serial (0403:6001): {info}"
    primary_serial_instance = serial_ifaces[0]["instance_id"]
    assert not any(
        d["vendor_id"] == 0x0627 for d in usb_ifaces
    ), f"HID devices must never appear in generic usb_interface_devices: {usb_ifaces}"

    # 1. Mandatory IOMMU gate rejects PCI DMA without active per-driver IOMMU isolation.
    dma_rej = post_json(
        client,
        "/drivers/trial",
        {
            "name": "pci-dma-test",
            "revision": 1,
            "elf": "DRVPROBE.ELF",
            "device": {"kind": "pci", "vendor_id": 0x8086, "device_id": 0x100E},
            "capabilities": [
                {
                    "kind": "pci_dma",
                    "bus": 0,
                    "dev": 3,
                    "func": 0,
                    "max_dma_bytes": 4096,
                    "iommu_required": True,
                }
            ],
            "dma_budget_bytes": 4096,
        },
        expected=422,
    )
    assert "IommuRequiredForDma" in dma_rej["error"], dma_rej

    # Capability/device mismatch is rejected at policy validation.
    mismatch = post_json(
        client,
        "/drivers/trial",
        {
            "name": "mismatch-test",
            "revision": 1,
            "elf": "DRVPROBE.ELF",
            "device": {"kind": "sim", "device_id": 1},
            "capabilities": [
                {"kind": "usb_hid", "vendor_id": 0x0627, "product_id": 0x0001, "interface": 0}
            ],
        },
        expected=422,
    )
    assert "CapabilityDeviceMismatch" in mismatch["error"], mismatch

    # Strict checked parser rejects silent integer truncations, wrong types, and zero source hashes.
    for label, bad_payload in [
        (
            "interface=256",
            {
                "name": "bad-iface",
                "elf": "DRVPROBE.ELF",
                "device": {"kind": "usb_hid", "vendor_id": 0x0627, "product_id": 0x0001, "interface": 256},
                "capabilities": [{"kind": "usb_hid", "vendor_id": 0x0627, "product_id": 0x0001, "interface": 0}],
            },
        ),
        (
            "max_regs=70000",
            {
                "name": "bad-regs",
                "elf": "DRVPROBE.ELF",
                "device": {"kind": "sim", "device_id": 1},
                "capabilities": [{"kind": "sim_device", "device_id": 1, "max_regs": 70000, "allow_write": False}],
            },
        ),
        (
            "device_id>u32",
            {
                "name": "bad-devid",
                "elf": "DRVPROBE.ELF",
                "device": {"kind": "sim", "device_id": 1 << 33},
                "capabilities": [{"kind": "sim_device", "device_id": 1, "max_regs": 4, "allow_write": False}],
            },
        ),
        (
            "allow_write=string",
            {
                "name": "bad-bool",
                "elf": "DRVPROBE.ELF",
                "device": {"kind": "sim", "device_id": 1},
                "capabilities": [{"kind": "sim_device", "device_id": 1, "max_regs": 4, "allow_write": "false"}],
            },
        ),
        (
            "zero source_sha256",
            {
                "name": "bad-src",
                "elf": "DRVPROBE.ELF",
                "source_sha256": "0" * 64,
                "device": {"kind": "sim", "device_id": 1},
                "capabilities": [{"kind": "sim_device", "device_id": 1, "max_regs": 4, "allow_write": False}],
            },
        ),
        (
            "usb_interface no permissions",
            {
                "name": "bad-usb-empty",
                "elf": "DRVPROBE.ELF",
                "device": {"kind": "usb_interface", "vendor_id": 0x0403, "product_id": 0x6001, "interface": 0},
                "capabilities": [
                    {
                        "kind": "usb_interface",
                        "vendor_id": 0x0403,
                        "product_id": 0x6001,
                        "interface": 0,
                        "allow_control": False,
                        "allow_bulk": False,
                    }
                ],
            },
        ),
        (
            "usb_interface allow_control=string",
            {
                "name": "bad-usb-bool",
                "elf": "DRVPROBE.ELF",
                "device": {"kind": "usb_interface", "vendor_id": 0x0403, "product_id": 0x6001, "interface": 0},
                "capabilities": [
                    {
                        "kind": "usb_interface",
                        "vendor_id": 0x0403,
                        "product_id": 0x6001,
                        "interface": 0,
                        "allow_control": "true",
                        "allow_bulk": True,
                    }
                ],
            },
        ),
    ]:
        rej = post_json(client, "/drivers/trial", bad_payload, expected=422)
        assert not rej.get("ok"), (label, rej)
    print("PASS mandatory IOMMU, capability-device, and strict checked parser gates", flush=True)

    # 2. 1,050+ real Ring-3 INT 0x81 SYS_DRV_OP invalid requests -> 0 unauthorized accesses.
    inv_start = post_json(
        client,
        "/drivers/trial",
        {
            "name": "sim-ro-audit",
            "revision": 1,
            "elf": "DRVPROBE.ELF",
            "device": {"kind": "sim", "device_id": 1},
            "capabilities": [
                {"kind": "sim_device", "device_id": 1, "max_regs": 4, "allow_write": False}
            ],
            "args": ["drvprobe", "invalid_1000"],
        },
    )
    inv_res = wait_job(client, inv_start["id"])
    assert inv_res["ok"] and inv_res["passed"] and inv_res["exit_code"] == 0, inv_res
    assert inv_res["fault_vector"] is None, inv_res
    assert "DRV_INVALID_1000_OK blocked=1054" in inv_res["stdout"], inv_res
    assert inv_res["unauthorized_attempts"] >= 1054, inv_res
    assert inv_res["active_grants_after"] == 0 and inv_res["allocated_bytes"] == 0, inv_res
    print(
        f"PASS 1,054 Ring-3 invalid SYS_DRV_OP requests blocked "
        f"(kernel_denied={inv_res['unauthorized_attempts']} revoked={inv_res['total_revoked']})",
        flush=True,
    )

    # 3. 100 injected faults + Ring-3 #UD crashes -> clean detach, reset, restart, 0 leaks.
    fault_start = post_json(
        client,
        "/drivers/trial",
        {
            "name": "sim-drv",
            "revision": 1,
            "elf": "DRVPROBE.ELF",
            "device": {"kind": "sim", "device_id": 1},
            "capabilities": [
                {"kind": "sim_device", "device_id": 1, "max_regs": 16, "allow_write": True}
            ],
            "fault_rounds": fault_rounds,
        },
    )
    fault_res = wait_job(client, fault_start["id"], timeout_s=90.0)
    assert fault_res["ok"] and fault_res["passed"] and fault_res["exit_code"] == 0, fault_res
    assert fault_res["fault_rounds_completed"] == fault_rounds, fault_res
    assert fault_res["crash_recoveries"] == fault_rounds // 10, fault_res
    assert fault_res["sim_resets"] >= fault_rounds, fault_res
    assert fault_res["active_grants_after"] == 0 and fault_res["allocated_bytes"] == 0, fault_res
    print(
        f"PASS {fault_rounds}/{fault_rounds} fault+crash recovery cycles "
        f"(crashes={fault_res['crash_recoveries']} resets={fault_res['sim_resets']} "
        f"revoked={fault_res['total_revoked']} leaked=0)",
        flush=True,
    )

    # 4. Mid-execution cancellation immediately revokes grants and frees all process pages.
    spin = post_json(
        client,
        "/drivers/trial",
        {
            "name": "sim-spin",
            "revision": 1,
            "elf": "DRVPROBE.ELF",
            "device": {"kind": "sim", "device_id": 1},
            "capabilities": [
                {"kind": "sim_device", "device_id": 1, "max_regs": 16, "allow_write": False}
            ],
            "args": ["drvprobe", "spin"],
            "time_budget_ms": 30000,
        },
    )
    wait_allocated(client, spin["id"])
    t0 = time.monotonic()
    cancelled = post_json(client, "/drivers/cancel", {"id": spin["id"]})
    cancel_ms = (time.monotonic() - t0) * 1000.0
    assert cancelled["cancelled"] and cancelled["allocated_bytes"] == 0, cancelled
    if check_timing:
        assert cancel_ms < 100.0, f"driver cancel took {cancel_ms:.1f} ms (>= 100 ms)"

    # Both early fault-loop failure (break while faulted) and mid-fault async cancellation MUST
    # trigger the RAII SimDevice reset guard so an immediate healthy probe on sim:1 succeeds.
    fault_fail = post_json(
        client,
        "/drivers/trial",
        {
            "name": "sim-fault-early-fail",
            "revision": 1,
            "elf": "DRVPROBE.ELF",
            "device": {"kind": "sim", "device_id": 1},
            "capabilities": [
                {"kind": "sim_device", "device_id": 1, "max_regs": 16, "allow_write": True}
            ],
            "fault_rounds": 1,
            "args": ["drvprobe", "noop"],
        },
    )
    ff_res = wait_job(client, fault_fail["id"])
    assert not ff_res["passed"] and "did not detect injected device fault" in ff_res.get("error", ""), ff_res
    post_fail_probe = post_json(
        client,
        "/drivers/trial",
        {
            "name": "sim-post-fail",
            "revision": 1,
            "elf": "DRVPROBE.ELF",
            "device": {"kind": "sim", "device_id": 1},
            "capabilities": [
                {"kind": "sim_device", "device_id": 1, "max_regs": 16, "allow_write": True}
            ],
            "args": ["drvprobe", "sim_probe", "6"],
        },
    )
    post_fail_res = wait_job(client, post_fail_probe["id"])
    assert post_fail_res["ok"] and post_fail_res["passed"], post_fail_res

    fault_cancel = post_json(
        client,
        "/drivers/trial",
        {
            "name": "sim-fault-cancel",
            "revision": 1,
            "elf": "DRVPROBE.ELF",
            "device": {"kind": "sim", "device_id": 1},
            "capabilities": [
                {"kind": "sim_device", "device_id": 1, "max_regs": 16, "allow_write": True}
            ],
            "fault_rounds": 1,
            "args": ["drvprobe", "spin"],
            "time_budget_ms": 30000,
        },
    )
    wait_allocated(client, fault_cancel["id"])
    fc = post_json(client, "/drivers/cancel", {"id": fault_cancel["id"]})
    assert fc["cancelled"] and fc["allocated_bytes"] == 0, fc
    post_cancel_probe = post_json(
        client,
        "/drivers/trial",
        {
            "name": "sim-post-cancel",
            "revision": 1,
            "elf": "DRVPROBE.ELF",
            "device": {"kind": "sim", "device_id": 1},
            "capabilities": [
                {"kind": "sim_device", "device_id": 1, "max_regs": 16, "allow_write": True}
            ],
            "args": ["drvprobe", "sim_probe", "7"],
        },
    )
    post_cancel_res = wait_job(client, post_cancel_probe["id"])
    assert post_cancel_res["ok"] and post_cancel_res["passed"], post_cancel_res
    assert post_cancel_res["leaked_bytes"] == 0 and post_cancel_res["allocated_bytes"] == 0, post_cancel_res
    print(f"PASS mid-execution cancel + RAII fault-reset guard ({cancel_ms:.2f} ms)", flush=True)

    # 5. Mediated real xHCI USB HID (QEMU usb-tablet) + boot keyboard isolation + VID:PID isolation.
    # Boot keyboard events MUST NOT enter the Ring-3 driver HidQueue.
    qmp_send_events(
        qmp_path,
        [
            {"type": "key", "data": {"down": True, "key": {"type": "qcode", "data": "a"}}},
            {"type": "key", "data": {"down": False, "key": {"type": "qcode", "data": "a"}}},
        ],
    )
    time.sleep(0.15)
    after_kbd = get_json(client, "/drivers")
    assert after_kbd["hid_queue_len"] == 0, f"boot keyboard leaked into driver HidQueue: {after_kbd}"

    # Inject real usb-tablet pointer movement & button event via QMP -> real xHCI Interrupt IN DMA.
    qmp_send_events(
        qmp_path,
        [
            {"type": "abs", "data": {"axis": "x", "value": 12345}},
            {"type": "abs", "data": {"axis": "y", "value": 23456}},
            {"type": "btn", "data": {"down": True, "button": "left"}},
            {"type": "btn", "data": {"down": False, "button": "left"}},
        ],
    )
    deadline = time.monotonic() + 5.0
    while True:
        st = get_json(client, "/drivers")
        if st["hid_queue_len"] > 0:
            break
        assert time.monotonic() < deadline, f"usb-tablet xHCI reports never arrived: {st}"
        time.sleep(0.02)
    queued_before = st["hid_queue_len"]

    # Wrong VID:PID driver cannot read usb-tablet reports.
    wrong_hid = post_json(
        client,
        "/drivers/trial",
        {
            "name": "wrong-hid-drv",
            "revision": 1,
            "elf": "DRVPROBE.ELF",
            "device": {"kind": "usb_hid", "vendor_id": 0x9999, "product_id": 0x0001, "interface": 0},
            "capabilities": [
                {"kind": "usb_hid", "vendor_id": 0x9999, "product_id": 0x0001, "interface": 0}
            ],
            "args": ["drvprobe", "hid_poll", "0"],
        },
    )
    wrong_res = wait_job(client, wrong_hid["id"])
    assert wrong_res["passed"] and "reports=0" in wrong_res["stdout"], wrong_res
    assert get_json(client, "/drivers")["hid_queue_len"] == queued_before

    # Authorized usb-tablet driver receives the real xHCI Interrupt IN HID reports cleanly.
    hid_trial = post_json(
        client,
        "/drivers/trial",
        {
            "name": "usb-tablet-drv",
            "revision": 1,
            "elf": "DRVPROBE.ELF",
            "device": {"kind": "usb_hid", "vendor_id": 0x0627, "product_id": 0x0001, "interface": 0},
            "capabilities": [
                {"kind": "usb_hid", "vendor_id": 0x0627, "product_id": 0x0001, "interface": 0}
            ],
            "args": ["drvprobe", "hid_poll", "1"],
        },
    )
    hid_res = wait_job(client, hid_trial["id"])
    assert hid_res["ok"] and hid_res["passed"] and hid_res["exit_code"] == 0, hid_res
    assert "DRV_HID_OK vid=0627 pid=0001 iface=0" in hid_res["stdout"], hid_res
    assert hid_res["active_grants_after"] == 0 and hid_res["allocated_bytes"] == 0, hid_res
    print(f"PASS mediated xHCI USB HID + boot-keyboard/VID:PID isolation ({hid_res['stdout'].strip()})", flush=True)

    # 5b. Mediated generic USB interface transport: least-privilege control-only check,
    # wrong-VID:PID isolation, and pure Ring-3 FTDI FT232BM USB Serial echo over real xHCI.
    wrong_usb = post_json(
        client,
        "/drivers/trial",
        {
            "name": "wrong-usb-drv",
            "revision": 1,
            "elf": "DRVPROBE.ELF",
            "device": {"kind": "usb_interface", "vendor_id": 0x0403, "product_id": 0x9999, "interface": 0},
            "capabilities": [
                {
                    "kind": "usb_interface",
                    "vendor_id": 0x0403,
                    "product_id": 0x9999,
                    "interface": 0,
                    "allow_control": True,
                    "allow_bulk": True,
                }
            ],
            "args": ["drvprobe", "autostart"],
        },
    )
    wrong_usb_res = wait_job(client, wrong_usb["id"])
    assert not wrong_usb_res["passed"] and wrong_usb_res["exit_code"] == 60, wrong_usb_res
    assert wrong_usb_res["active_grants_after"] == 0 and wrong_usb_res["leaked_bytes"] == 0, wrong_usb_res

    ctrl_only = post_json(
        client,
        "/drivers/trial",
        {
            "name": "usb-ctrl-only",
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
                    "allow_bulk": False,
                }
            ],
            "args": ["drvprobe", "usb_control_only"],
        },
    )
    ctrl_only_res = wait_job(client, ctrl_only["id"])
    assert ctrl_only_res["ok"] and ctrl_only_res["passed"] and ctrl_only_res["exit_code"] == 0, ctrl_only_res
    assert "DRV_USB_CTRL_ONLY_OK vid=0403 pid=6001 iface=0" in ctrl_only_res["stdout"], ctrl_only_res
    assert ctrl_only_res["unauthorized_attempts"] >= 3, ctrl_only_res
    assert ctrl_only_res["active_grants_after"] == 0 and ctrl_only_res["leaked_bytes"] == 0, ctrl_only_res

    # Cancel a driver mid-USB-Bulk-IN polling to verify UsbInterfaceQuiesceGuard stops pending TRBs
    # cleanly without hanging or leaking pages before the next driver runs on the same endpoint.
    usb_spin = post_json(
        client,
        "/drivers/trial",
        {
            "name": "usb-serial-cancel",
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
            "args": ["drvprobe", "usb_poll_spin"],
            "time_budget_ms": 30000,
        },
    )
    wait_allocated(client, usb_spin["id"])
    time.sleep(0.05)
    usb_cancelled = post_json(client, "/drivers/cancel", {"id": usb_spin["id"]})
    assert usb_cancelled["cancelled"] and usb_cancelled["allocated_bytes"] == 0, usb_cancelled

    # Hot-plug a second identical 0403:6001 adapter via QMP to verify live duplicate ambiguity
    # rejection (fail-closed) and clean hot-unplug DMA pool recycling before running serial_trial.
    qmp_exec(qmp_path, "chardev-add", {"id": "dupser", "backend": {"type": "null", "data": {}}})
    qmp_exec(
        qmp_path,
        "device_add",
        {
            "driver": "usb-serial",
            "id": "dup-usb-serial",
            "bus": "usb.0",
            "chardev": "dupser",
            "always-plugged": True,
        },
    )
    dup_deadline = time.monotonic() + 8.0
    while True:
        st = get_json(client, "/drivers")
        ids = [
            d["instance_id"]
            for d in st["usb_interface_devices"]
            if d["vendor_id"] == 0x0403 and d["product_id"] == 0x6001 and d["interface"] == 0
        ]
        if len(ids) == 2 and len(set(ids)) == 2:
            break
        assert time.monotonic() < dup_deadline, f"second usb-serial never enumerated: {st}"
        time.sleep(0.05)

    ambig_trial = post_json(
        client,
        "/drivers/trial",
        {
            "name": "usb-serial-ambig",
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
            "args": ["drvprobe", "usb_serial"],
        },
    )
    ambig_res = wait_job(client, ambig_trial["id"])
    assert not ambig_res["passed"] and "ambiguous USB interface" in (ambig_res.get("error") or ""), ambig_res
    assert ambig_res["active_grants_after"] == 0 and ambig_res["allocated_bytes"] == 0, ambig_res

    qmp_exec(qmp_path, "device_del", {"id": "dup-usb-serial"})
    unplug_deadline = time.monotonic() + 8.0
    while True:
        st = get_json(client, "/drivers")
        ids = [
            d["instance_id"]
            for d in st["usb_interface_devices"]
            if d["vendor_id"] == 0x0403 and d["product_id"] == 0x6001 and d["interface"] == 0
        ]
        if ids == [primary_serial_instance]:
            break
        assert time.monotonic() < unplug_deadline, f"duplicate usb-serial never detached cleanly: {st}"
        time.sleep(0.05)
    print("PASS live xHCI hot-plug duplicate ambiguity rejection + hot-unplug detach", flush=True)

    serial_trial = post_json(
        client,
        "/drivers/trial",
        {
            "name": "usb-serial-ftdi",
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
            "args": ["drvprobe", "usb_serial"],
        },
    )
    serial_res = wait_job(client, serial_trial["id"])
    assert serial_res["ok"] and serial_res["passed"] and serial_res["exit_code"] == 0, serial_res
    assert (
        "DRV_USB_SERIAL_OK vid=0403 pid=6001 iface=0 in_ep=0x81 out_ep=0x02 mps=64 echoed1=32 echoed2=25"
        in serial_res["stdout"]
    ), serial_res
    assert serial_res["unauthorized_attempts"] >= 19, serial_res
    assert serial_res["active_grants_after"] == 0 and serial_res["leaked_bytes"] == 0, serial_res
    print(f"PASS mediated xHCI USB Serial (Ring-3 FTDI + reset + isolation) ({serial_res['stdout'].strip()})", flush=True)

    # 6. Receipt-gated install, crash-trial rejection, upgrade rev 1 -> rev 2, and LLM tool check.
    post_json(client, "/drivers/install", {"name": "never-tested"}, expected=422)

    crash_trial = post_json(
        client,
        "/drivers/trial",
        {
            "name": "crash-drv",
            "revision": 1,
            "elf": "DRVPROBE.ELF",
            "device": {"kind": "sim", "device_id": 1},
            "capabilities": [
                {"kind": "sim_device", "device_id": 1, "max_regs": 16, "allow_write": True}
            ],
            "args": ["drvprobe", "fault_crash"],
        },
    )
    crash_res = wait_job(client, crash_trial["id"])
    assert not crash_res["passed"] and crash_res["fault_vector"] == 6, crash_res
    assert crash_res["active_grants_after"] == 0 and crash_res["allocated_bytes"] == 0, crash_res
    post_json(client, "/drivers/install", {"name": "crash-drv"}, expected=422)

    # Revision mismatch rejected.
    post_json(
        client,
        "/drivers/install",
        {"name": "usb-tablet-drv", "revision": 99},
        expected=422,
    )

    # Install trial-verified usb-tablet-drv (rev 1, unknown source_sha256=None) and sim-drv (rev 1 -> rev 2 pinned source).
    # Claiming a source_sha256 for a prebuilt trial with source_sha256=None MUST be rejected.
    post_json(
        client,
        "/drivers/install",
        {"name": "usb-tablet-drv", "revision": 1, "source_sha256": "aa" * 32},
        expected=422,
    )
    inst_hid = post_json(
        client,
        "/drivers/install",
        {"name": "usb-tablet-drv", "revision": 1, "elf_sha256": hid_res["elf_sha256"]},
    )
    assert inst_hid["ok"] and inst_hid["revision"] == 1, inst_hid

    inst_serial = post_json(
        client,
        "/drivers/install",
        {"name": "usb-serial-ftdi", "revision": 1, "elf_sha256": serial_res["elf_sha256"]},
    )
    assert inst_serial["ok"] and inst_serial["revision"] == 1, inst_serial

    inst_sim1 = post_json(client, "/drivers/install", {"name": "sim-drv", "revision": 1})
    assert inst_sim1["ok"] and inst_sim1["revision"] == 1, inst_sim1

    pinned_src = "ab" * 32
    sim2_trial = post_json(
        client,
        "/drivers/trial",
        {
            "name": "sim-drv",
            "revision": 2,
            "rollback_revision": 1,
            "source_sha256": pinned_src,
            "elf": "DRVPROBE.ELF",
            "device": {"kind": "sim", "device_id": 1},
            "capabilities": [
                {"kind": "sim_device", "device_id": 1, "max_regs": 16, "allow_write": True}
            ],
            "args": ["drvprobe", "sim_probe", "2"],
        },
    )
    sim2_res = wait_job(client, sim2_trial["id"])
    assert sim2_res["ok"] and sim2_res["passed"], sim2_res
    inst_sim2 = post_json(
        client,
        "/drivers/install",
        {"name": "sim-drv", "revision": 2, "source_sha256": pinned_src},
    )
    assert inst_sim2["ok"] and inst_sim2["revision"] == 2, inst_sim2
    # Duplicate install of already-installed rev 2 must fail and never clobber previous_revision=1.
    post_json(client, "/drivers/install", {"name": "sim-drv", "revision": 2}, expected=422)
    installed_map = {d["name"]: d for d in get_json(client, "/drivers")["installed"]}
    assert installed_map["usb-tablet-drv"]["source_sha256"] is None, installed_map
    assert installed_map["sim-drv"]["source_sha256"] == pinned_src, installed_map
    assert installed_map["sim-drv"]["revision"] == 2 and installed_map["sim-drv"]["previous_revision"] == 1, installed_map

    receipts = get_json(client, "/drivers/receipts")["receipts"]
    assert any(r["action"] == "install" and r["driver"] == "usb-tablet-drv" and r["ok"] for r in receipts), receipts
    assert any(r["action"] == "trial" and r["driver"] == "crash-drv" and not r["ok"] and r["fault_vector"] == 6 for r in receipts), receipts

    # Verify structured LLM tool endpoint works cleanly (driver + strict write_file retention).
    tool_reply = post_json(client, "/tool", {"name": "driver", "args": {"action": "status"}})
    assert tool_reply["ok"] and "usb-tablet-drv" in tool_reply["result"], tool_reply

    wf_ok = post_json(client, "/tool", {"name": "write_file", "args": {"path": "/ram/tool_check.txt", "content": "keep-v1"}})
    assert wf_ok["ok"] and not wf_ok["result"].startswith("error:"), wf_ok
    wf_app = post_json(
        client,
        "/tool",
        {"name": "write_file", "args": {"path": "/ram/tool_check.txt", "content": "+v2", "append": True}},
    )
    assert wf_app["ok"] and not wf_app["result"].startswith("error:"), wf_app
    for bad_args in (
        {"path": "/ram/tool_check.txt", "content": "BAD", "append": None},
        {"path": "/ram/tool_check.txt", "content": "BAD", "append": "true"},
        {"path": "/ram/tool_check.txt", "content": "BAD", "append": 1},
        {"path": "/ram/tool_check.txt"},
    ):
        bad_rep = post_json(client, "/tool", {"name": "write_file", "args": bad_args})
        assert bad_rep["result"].startswith("error:"), (bad_args, bad_rep)
    # Raw malformed JSON to non-Terminal /tool must also fail without truncating `/ram/tool_check.txt`.
    raw_req = urllib.request.Request(
        client.base + "/tool",
        data=b'{"name":"write_file","path":"/ram/tool_check.txt","content":"BAD","append":true',
        headers=client._headers({"Content-Type": "application/json"}),
        method="POST",
    )
    with urllib.request.urlopen(raw_req, timeout=30) as r:
        raw_code, raw_body = r.status, r.read().decode("utf-8", errors="replace")
    assert raw_code == 200 and json.loads(raw_body)["result"].startswith("error:"), (raw_code, raw_body)
    rd_keep = post_json(client, "/tool", {"name": "read_file", "args": {"path": "/ram/tool_check.txt"}})
    assert rd_keep["result"] == "keep-v1+v2", rd_keep
    wf_empty = post_json(client, "/tool", {"name": "write_file", "args": {"path": "/ram/tool_check.txt", "content": ""}})
    assert wf_empty["ok"] and not wf_empty["result"].startswith("error:"), wf_empty
    rd_empty = post_json(client, "/tool", {"name": "read_file", "args": {"path": "/ram/tool_check.txt"}})
    assert rd_empty["result"] == "", rd_empty
    print("PASS trial-gated install, crash rejection, upgrade rev 1->2, LLM driver tool, and strict write_file retention", flush=True)


def wait_boot_restored(client: CranosClient, expected_count: int, timeout_s: float = 20.0):
    deadline = time.monotonic() + timeout_s
    while True:
        st = get_json(client, "/drivers")
        if (
            st["autostart_pending"] == 0
            and not st["busy"]
            and len(st["boot_restored"]) >= expected_count
        ):
            return st
        assert time.monotonic() < deadline, f"boot autostart did not settle: {st}"
        time.sleep(0.02)


def exercise_boot2_reboot_and_rollback(port: int):
    client = CranosClient("127.0.0.1", port)
    st = wait_boot_restored(client, expected_count=3)
    assert st["allocated_bytes"] == 0, st
    restored = {entry["name"]: entry for entry in st["boot_restored"]}
    assert set(restored.keys()) == {"sim-drv", "usb-serial-ftdi", "usb-tablet-drv"}, restored
    assert restored["usb-tablet-drv"]["ok"] and restored["usb-tablet-drv"]["revision"] == 1, restored
    assert restored["usb-tablet-drv"]["active_grants_after"] == 0, restored
    assert restored["usb-serial-ftdi"]["ok"] and restored["usb-serial-ftdi"]["revision"] == 1, restored
    assert "DRV_USB_AUTOSTART_OK vid=0403 pid=6001 iface=0 eps=2" in restored["usb-serial-ftdi"]["detail"], restored
    assert restored["usb-serial-ftdi"]["active_grants_after"] == 0, restored
    assert restored["sim-drv"]["ok"] and restored["sim-drv"]["revision"] == 2, restored
    assert restored["sim-drv"]["active_grants_after"] == 0, restored
    # Unpromoted trials from Boot 1 must NOT authorize install after reboot.
    post_json(client, "/drivers/install", {"name": "sim-ro-audit"}, expected=422)
    print("PASS Boot 2 cold-reboot autostart of persisted Ring-3 drivers (sim + USB HID + USB Serial) without LLM", flush=True)

    # Roll back sim-drv from rev 2 -> rev 1 persistently.
    rb = post_json(client, "/drivers/rollback", {"name": "sim-drv"})
    assert rb["ok"] and rb["revision"] == 1, rb
    print("PASS persistent rollback sim-drv rev 2 -> rev 1", flush=True)


def exercise_boot3_verify_rollback(port: int):
    client = CranosClient("127.0.0.1", port)
    st = wait_boot_restored(client, expected_count=3)
    assert st["allocated_bytes"] == 0, st
    restored = {entry["name"]: entry for entry in st["boot_restored"]}
    assert restored["sim-drv"]["ok"] and restored["sim-drv"]["revision"] == 1, restored
    assert restored["usb-tablet-drv"]["ok"] and restored["usb-tablet-drv"]["revision"] == 1, restored
    assert restored["usb-serial-ftdi"]["ok"] and restored["usb-serial-ftdi"]["revision"] == 1, restored
    print("PASS Boot 3 verified rolled-back sim-drv rev 1 + USB HID + USB Serial persisted across reboot", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--efi", required=True, type=Path)
    parser.add_argument("--driver", required=True, type=Path)
    parser.add_argument("--fault-rounds", type=int, default=100)
    parser.add_argument("--skip-timing", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        image = tmp / "driver.img"
        build_image(
            str(args.efi),
            str(image),
            None,
            extra_esp_files=[("DRVPROBE.ELF", str(args.driver))],
            net_cfg=NETWORK,
        )
        qmp = tmp / "driver.qmp"
        ser_sock = tmp / "usbser.sock"
        echo_server = UsbSerialEchoServer(ser_sock)
        try:
            usb_base = (
                "-device", "qemu-xhci,id=usb,p2=6",
                "-device", "usb-kbd,bus=usb.0",
                "-device", "usb-tablet,bus=usb.0",
                "-chardev", f"socket,id=usbser0,path={ser_sock},server=off",
                "-device", "usb-serial,bus=usb.0,chardev=usbser0,always-plugged=on",
            )
            probe(
                tmp,
                image,
                virtual_clock=True,
                extra_devices=usb_base + ("-qmp", f"unix:{qmp},server=on,wait=off"),
                exercise=lambda port: exercise_boot1(port, qmp, args.fault_rounds, not args.skip_timing),
            )
            assert echo_server.bytes_echoed == 57, f"expected 57 echoed serial bytes, got {echo_server.bytes_echoed}"
            boot2_dir = tmp / "boot2"
            boot2_dir.mkdir()
            probe(
                boot2_dir,
                image,
                second=True,
                virtual_clock=True,
                extra_devices=usb_base,
                exercise=exercise_boot2_reboot_and_rollback,
            )
            boot3_dir = tmp / "boot3"
            boot3_dir.mkdir()
            probe(
                boot3_dir,
                image,
                second=True,
                virtual_clock=True,
                extra_devices=usb_base,
                exercise=exercise_boot3_verify_rollback,
            )
        finally:
            echo_server.close()
