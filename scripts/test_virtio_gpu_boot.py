#!/usr/bin/env python3
"""Verify Track F Stage 4k: isolated Ring-3 secondary PCIe GPU driver (`virtio-gpu-pci` 1af4:1050)
running as a persistent long-lived Ring-3 service daemon behind 4 KiB hardware AMD-Vi & Intel VT-d
IOMMU with kernel-mediated PCIe MSI-X, strict MSI-X BAR isolation, read-only HPA-masked PCI config
capability discovery, real PCIe FLR recovery, and QMP-verified 2D scanout pixel rendering across
cold reboot, while primary boot VGA/GOP display stays kernel-protected.

Boot 1 (per IOMMU backend: AMD-Vi and Intel VT-d):
- Confirms primary boot VGA/GOP controller (`00:01.0`, 1234:1111) is rejected from Ring-3 takeover.
- Confirms mapping `virtio-gpu-pci`'s MSI-X Table/PBA BAR1 is rejected fail-closed both WITH and
  WITHOUT `pci_irq`.
- Trials `svc-vgpu` (`launch_mode="service"`, `pci 1af4:1050` behind `pcie-root-port` with
  `iommu_platform=on`, BAR4 16 KiB RW, 64 KiB 4 KiB-isolated DMA, physical PCIe MSI-X) with
  `pci_vgpu_probe`, proving BAR/ROM HPA masking, VirtIO 1.0 cap discovery, real 64x64 2D scanout
  render + MSI-X, and hardware PCIe FLR teardown (`iommu_flr_attempted == 1`, `iommu_flr_ok == true`).
- Installs `svc-vgpu` persistently and starts the daemon.
- Serves `"info"` (`640x480`, `scanouts=1`), renders two distinct two-band BGRA8 frames via
  `RESOURCE_CREATE_2D` + `RESOURCE_ATTACH_BACKING` (IOVA-only) + `SET_SCANOUT` +
  `TRANSFER_TO_HOST_2D` + `RESOURCE_FLUSH`, and independently verifies exact RGB pixels on QEMU's
  `vgpu0` head 0 via QMP `screendump`.
- Verifies `"bad_res"` returns VirtIO-GPU `INVALID_RESOURCE_ID` (`0x1203`) recoverably without
  killing the daemon, verifies concurrent PCI trial exclusivity (`already reserved`), and verifies
  kernel `POST /gpu/virtio_probe` refuses to hijack the Ring-3-owned `virtio-gpu-pci` device.
- Injects `#UD` crash (`"crash"`) -> proves real hardware PCIe FLR recovery (`last_flr_attempted ==
  1`, `last_flr_ok == true`, `restarts == 1`, `instance 1->2`) and QMP-verifies a fresh frame.
- Cancels `"spin"` mid-op + `service_stop` -> proves real hardware PCIe FLR clean teardown
  (`flr_attempted == 1`, `flr_ok == true`, `allocated_bytes == 0`) & manual restart.

Boot 2 (cold reboot on same ESP, NO LLM):
- Proves `svc-vgpu` auto-starts persistently without LLM (`state == "running"`, `iommu_active ==
  true`, `boot_service_start` receipt `ok=true`), renders a fresh two-band frame, and independently
  verifies exact RGB pixels on `vgpu0` head 0 via QMP `screendump`.
- Triggers `"oob"` (hostile VirtIO-GPU descriptor targeting `iova_base + 65536`, first unmapped
  4 KiB page) -> proves AMD-Vi / Intel VT-d raises hardware `IO_PAGE_FAULT` / `FRCD`, proactive
  kernel watcher kills + FLR-resets + permanently quarantines `svc-vgpu` (`state == "quarantined"`,
  `allocated_bytes == 0`), manual restart rejected, while primary host display & control plane stay
  100% healthy.
"""
import argparse
import json
from pathlib import Path
import re
import socket
import tempfile
import time

from cranos_ctl import CranosClient
from make_usb_image import build_image
from test_driver_service_boot import (
    find_service,
    service_call_and_wait,
    wait_inflight,
    wait_service_state,
)
from test_igb_nic_boot import find_pci_bdf
from test_iommu_boot import amd_iommu_device_arg, get_json, post_json, wait_driver_job
from test_task_boot import probe

NETWORK = "ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3"
PCI_VGPU_SLOT = 9


class QmpClient:
    """Minimal QMP client over Unix socket for independent external `screendump` verification."""

    def __init__(self, sock_path: Path):
        self.sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        self.sock.settimeout(15.0)
        deadline = time.monotonic() + 15.0
        while True:
            try:
                self.sock.connect(str(sock_path))
                break
            except OSError:
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.05)
        self.file = self.sock.makefile("rwb", buffering=0)
        greeting = self._read_msg()
        assert "QMP" in greeting, greeting
        caps = self.execute("qmp_capabilities")
        assert "return" in caps, caps

    def _read_msg(self) -> dict:
        line = self.file.readline()
        if not line:
            raise RuntimeError("QMP socket closed unexpectedly")
        return json.loads(line.decode("utf-8"))

    def execute(self, cmd: str, **arguments) -> dict:
        payload = {"execute": cmd}
        if arguments:
            payload["arguments"] = arguments
        self.file.write((json.dumps(payload) + "\n").encode("utf-8"))
        while True:
            msg = self._read_msg()
            if "event" in msg:
                continue
            return msg

    def close(self):
        try:
            self.file.close()
        finally:
            self.sock.close()


def parse_ppm(path: Path) -> tuple[int, int, bytes]:
    """Parses a binary P6 PPM image produced by QEMU QMP `screendump`."""
    raw = path.read_bytes()
    idx = 0

    def next_token() -> bytes:
        nonlocal idx
        n = len(raw)
        while idx < n:
            if raw[idx : idx + 1] == b"#":
                while idx < n and raw[idx] != 10:
                    idx += 1
            elif raw[idx] in b" \t\r\n":
                idx += 1
            else:
                break
        start = idx
        while idx < n and raw[idx] not in b" \t\r\n#":
            idx += 1
        return raw[start:idx]

    magic = next_token()
    assert magic == b"P6", f"expected P6 PPM, got {magic!r}"
    w = int(next_token())
    h = int(next_token())
    maxval = int(next_token())
    assert maxval == 255, maxval
    assert idx < len(raw) and raw[idx] in b" \t\r\n"
    idx += 1
    pixels = raw[idx:]
    assert len(pixels) == w * h * 3, (w, h, len(pixels))
    return w, h, pixels


def assert_vgpu_scanout_bands(
    qmp: QmpClient,
    dump_path: Path,
    expected_top: tuple[int, int, int],
    expected_bot: tuple[int, int, int],
    label: str,
):
    if dump_path.exists():
        dump_path.unlink()
    res = qmp.execute(
        "screendump",
        filename=str(dump_path),
        device="vgpu0",
        head=0,
        format="ppm",
    )
    assert "return" in res and "error" not in res, (label, res)
    w, h, pixels = parse_ppm(dump_path)
    assert w >= 64 and h >= 64, (label, w, h)

    def px(x: int, y: int) -> tuple[int, int, int]:
        off = (y * w + x) * 3
        return (pixels[off], pixels[off + 1], pixels[off + 2])

    # Sample multiple interior points inside our 64x64 top (y=0..31) and bottom (y=32..63) bands.
    for x, y in ((4, 4), (32, 16), (60, 28)):
        got = px(x, y)
        assert got == expected_top, f"{label} top pixel ({x},{y}) got={got} expected={expected_top} ({w}x{h})"
    for x, y in ((4, 36), (32, 48), (60, 60)):
        got = px(x, y)
        assert got == expected_bot, f"{label} bot pixel ({x},{y}) got={got} expected={expected_bot} ({w}x{h})"


def vgpu_capabilities(
    bus: int, dev: int, func: int, *, bar_index: int = 4, max_bytes: int = 0x4000
) -> list[dict]:
    return [
        {
            "kind": "pci_mmio",
            "bus": bus,
            "dev": dev,
            "func": func,
            "bar_index": bar_index,
            "max_bytes": max_bytes,
            "allow_write": True,
        },
        {
            "kind": "pci_dma",
            "bus": bus,
            "dev": dev,
            "func": func,
            "max_dma_bytes": 65536,
            "iommu_required": True,
        },
        {"kind": "pci_irq", "bus": bus, "dev": dev, "func": func},
    ]


def exercise_boot1(port: int, qmp_sock: Path, dump_dir: Path, label: str):
    client = CranosClient("127.0.0.1", port)
    qmp = QmpClient(qmp_sock)
    try:
        st0 = get_json(client, "/drivers")
        assert st0["ok"] and st0["iommu_hw_present"] and st0["iommu_pci_isolatable"], st0

        vga_b, vga_d, vga_f, _ = find_pci_bdf(client, "1234:1111")
        vgpu_b, vgpu_d, vgpu_f, vgpu_bdf = find_pci_bdf(client, "1af4:1050")
        assert vgpu_b >= 1 and (vgpu_d, vgpu_f) == (0, 0), f"expected vgpu behind pcie-root-port, got {vgpu_bdf}"
        vgpu_devid = (vgpu_b << 8) | (vgpu_d << 3) | vgpu_f

        # 1. Primary boot VGA / GOP display controller MUST be rejected from Ring-3 takeover.
        vga_hijack = post_json(
            client,
            "/drivers/trial",
            {
                "name": "steal-boot-vga",
                "revision": 1,
                "elf": "DRVPROBE.ELF",
                "device": {"kind": "pci", "vendor_id": 0x1234, "device_id": 0x1111},
                "dma_budget_bytes": 65536,
                "capabilities": vgpu_capabilities(vga_b, vga_d, vga_f, bar_index=0, max_bytes=0x2000),
                "args": ["drvprobe", "pci_vgpu_probe"],
            },
        )
        vga_res = wait_driver_job(client, vga_hijack["id"])
        assert not vga_res["passed"], vga_res
        err_vga = vga_res.get("error") or ""
        assert (
            "already owned by a kernel driver" in err_vga
            or "display/GPU controller" in err_vga
            or "VGA-compatible boot display controller" in err_vga
        ), vga_res

        # 2. Mapping MSI-X Table/PBA BAR1 on virtio-gpu-pci MUST be rejected WITH and WITHOUT pci_irq.
        for steal_name, caps in (
            ("steal-vgpu-msix", vgpu_capabilities(vgpu_b, vgpu_d, vgpu_f, bar_index=1, max_bytes=0x1000)),
            (
                "steal-vgpu-msix-no-irq",
                [
                    {
                        "kind": "pci_mmio",
                        "bus": vgpu_b,
                        "dev": vgpu_d,
                        "func": vgpu_f,
                        "bar_index": 1,
                        "max_bytes": 0x1000,
                        "allow_write": True,
                    }
                ],
            ),
        ):
            steal = post_json(
                client,
                "/drivers/trial",
                {
                    "name": steal_name,
                    "revision": 1,
                    "elf": "DRVPROBE.ELF",
                    "device": {"kind": "pci", "vendor_id": 0x1AF4, "device_id": 0x1050},
                    "dma_budget_bytes": 65536 if steal_name == "steal-vgpu-msix" else 0,
                    "capabilities": caps,
                    "args": ["drvprobe", "pci_vgpu_probe"],
                },
            )
            steal_res = wait_driver_job(client, steal["id"])
            assert not steal_res["passed"], (steal_name, steal_res)
            assert "overlaps kernel-managed MSI-X table/PBA" in (steal_res.get("error") or ""), (
                steal_name,
                steal_res,
            )

        # 3. Trial isolated Ring-3 VirtIO-GPU service driver with pci_vgpu_probe + FLR check.
        trial = post_json(
            client,
            "/drivers/trial",
            {
                "name": "svc-vgpu",
                "revision": 1,
                "launch_mode": "service",
                "elf": "DRVPROBE.ELF",
                "device": {"kind": "pci", "vendor_id": 0x1AF4, "device_id": 0x1050},
                "dma_budget_bytes": 65536,
                "capabilities": vgpu_capabilities(vgpu_b, vgpu_d, vgpu_f),
                "args": ["drvprobe", "pci_vgpu_probe"],
            },
        )
        t_res = wait_driver_job(client, trial["id"], timeout_s=30.0)
        assert (
            t_res["ok"]
            and t_res["passed"]
            and t_res["exit_code"] == 0
            and t_res["active_grants_after"] == 0
            and t_res["leaked_bytes"] == 0
            and t_res.get("iommu_flr_attempted") == 1
            and t_res.get("iommu_flr_ok") is True
            and t_res.get("iommu_ram_reusable") is True
            and "DRV_PCI_VGPU_OK" in t_res["stdout"]
        ), t_res
        print(f"PASS [{label}] Boot 1 Ring-3 virtio-gpu trial + FLR: {t_res['stdout'].strip()}", flush=True)

        # 4. Install persistently and start the Ring-3 GPU service daemon.
        inst = post_json(client, "/drivers/install", {"name": "svc-vgpu", "revision": 1})
        assert inst["ok"], inst
        start = post_json(client, "/drivers/service/start", {"name": "svc-vgpu"})
        assert start["ok"], start
        svc = wait_service_state(client, "svc-vgpu", state="running")
        assert svc["running"] and svc["iommu_active"] is True and svc["instance_id"] == 1, svc

        # 5. Query info & render two distinct BGRA8 frames, externally verified via QMP screendump!
        info_rep = service_call_and_wait(client, "svc-vgpu", "info")
        assert (
            info_rep["ok"]
            and info_rep["status"] == 0
            and f"devid={vgpu_devid:#06x}" in info_rep["payload"]
            and "display=640x480" in info_rep["payload"]
            and "scanouts=1" in info_rep["payload"]
        ), info_rep

        r1 = service_call_and_wait(client, "svc-vgpu", "render 20a0e0 f07828")
        assert r1["ok"] and r1["status"] == 0 and "VGPU_RENDER_OK res=1 frames=1" in r1["payload"], r1
        assert_vgpu_scanout_bands(
            qmp,
            dump_dir / f"{label}_b1_f1.ppm",
            (0x20, 0xA0, 0xE0),
            (0xF0, 0x78, 0x28),
            f"{label} Boot 1 Frame 1",
        )

        r2 = service_call_and_wait(client, "svc-vgpu", "render 10d060 c030b0")
        assert r2["ok"] and r2["status"] == 0 and "VGPU_RENDER_OK res=2 frames=2" in r2["payload"], r2
        assert_vgpu_scanout_bands(
            qmp,
            dump_dir / f"{label}_b1_f2.ppm",
            (0x10, 0xD0, 0x60),
            (0xC0, 0x30, 0xB0),
            f"{label} Boot 1 Frame 2",
        )

        # 6. Recoverable GPU protocol error (`bad_res` -> INVALID_RESOURCE_ID 0x1203) keeps service alive on instance 1.
        bad_r = service_call_and_wait(client, "svc-vgpu", "bad_res")
        assert bad_r["ok"] and bad_r["status"] == 0 and "VGPU_BAD_RES_REJECTED resp=0x1203" in bad_r["payload"], bad_r
        info2 = service_call_and_wait(client, "svc-vgpu", "info")
        m_irq = re.search(r"irqs=(\d+)", info2["payload"])
        assert m_irq and int(m_irq.group(1)) >= 12 and "frames=2" in info2["payload"], info2
        assert find_service(get_json(client, "/drivers"), "svc-vgpu")["instance_id"] == 1
        print(
            f"PASS [{label}] Boot 1 QMP-verified 2D scanout frames + MSI-X ({info2['payload']})",
            flush=True,
        )

        # 7. Concurrent PCI exclusivity AND kernel `/gpu/virtio_probe` refusal while Ring-3 owns vgpu0!
        dup_trial = post_json(
            client,
            "/drivers/trial",
            {
                "name": "svc-vgpu-dup",
                "revision": 1,
                "elf": "DRVPROBE.ELF",
                "device": {"kind": "pci", "vendor_id": 0x1AF4, "device_id": 0x1050},
                "dma_budget_bytes": 65536,
                "capabilities": vgpu_capabilities(vgpu_b, vgpu_d, vgpu_f),
                "args": ["drvprobe", "pci_vgpu_probe"],
            },
        )
        dup_res = wait_driver_job(client, dup_trial["id"])
        assert not dup_res["passed"] and "already reserved" in (dup_res.get("error") or ""), dup_res

        status_probe, body_probe = client.post_json("/gpu/virtio_probe", {})
        assert status_probe != 200 and not json.loads(body_probe).get("ok"), (status_probe, body_probe)

        # 8. Inject #UD crash -> real hardware PCIe FLR recovery + auto-restart + fresh QMP frame!
        crash_call = post_json(client, "/drivers/service/call", {"name": "svc-vgpu", "payload": "crash"})
        assert crash_call["ok"], crash_call
        svc_after_crash = wait_service_state(client, "svc-vgpu", state="running", min_instance_id=2)
        assert (
            svc_after_crash["restarts"] == 1
            and svc_after_crash["faults"] == 1
            and svc_after_crash["last_flr_attempted"] == 1
            and svc_after_crash["last_flr_ok"] is True
            and svc_after_crash["last_iommu_quarantined"] is False
            and svc_after_crash["last_leaked_bytes"] == 0
        ), svc_after_crash
        crash_rep = get_json(client, f"/drivers/service/reply?name=svc-vgpu&id={crash_call['req_id']}")
        assert not crash_rep.get("pending") and not crash_rep.get("ok"), crash_rep
        r3 = service_call_and_wait(client, "svc-vgpu", "render e8e820 2840f8")
        assert r3["ok"] and r3["status"] == 0 and "VGPU_RENDER_OK res=1 frames=1" in r3["payload"], r3
        assert_vgpu_scanout_bands(
            qmp,
            dump_dir / f"{label}_b1_f3_postflr.ppm",
            (0xE8, 0xE8, 0x20),
            (0x28, 0x40, 0xF8),
            f"{label} Boot 1 Post-FLR Frame 3",
        )
        print(
            f"PASS [{label}] Boot 1 #UD crash recovered via PCIe FLR (instance 1->2, QMP Frame 3 verified)",
            flush=True,
        )

        # 9. Mid-op cancel + stop -> clean hardware PCIe FLR teardown & manual restart.
        spin_call = post_json(client, "/drivers/service/call", {"name": "svc-vgpu", "payload": "spin"})
        assert spin_call["ok"], spin_call
        wait_inflight(client, "svc-vgpu")
        cancel = post_json(
            client,
            "/drivers/service/cancel_call",
            {"name": "svc-vgpu", "req_id": spin_call["req_id"]},
        )
        assert cancel["ok"] and cancel["cancelled"] is True, cancel
        stop = post_json(client, "/drivers/service/stop", {"name": "svc-vgpu"})
        assert (
            stop["ok"]
            and stop["was_running"] is True
            and stop["state"] == "stopped"
            and stop.get("flr_attempted") == 1
            and stop.get("flr_ok") is True
            and stop.get("iommu_quarantined") is False
            and stop.get("active_grants_after") == 0
            and stop.get("leaked_bytes") == 0
            and stop.get("allocated_bytes") == 0
        ), stop
        restart = post_json(client, "/drivers/service/start", {"name": "svc-vgpu"})
        assert restart["ok"], restart
        wait_service_state(client, "svc-vgpu", state="running", min_instance_id=3)
        r4 = service_call_and_wait(client, "svc-vgpu", "render 3050f0 d0a010")
        assert r4["ok"] and r4["status"] == 0 and "VGPU_RENDER_OK res=1 frames=1" in r4["payload"], r4
        assert_vgpu_scanout_bands(
            qmp,
            dump_dir / f"{label}_b1_f4_poststop.ppm",
            (0x30, 0x50, 0xF0),
            (0xD0, 0xA0, 0x10),
            f"{label} Boot 1 Post-Stop Frame 4",
        )
        print(f"PASS [{label}] Boot 1 mid-op cancel+stop FLR teardown + restart verified", flush=True)
    finally:
        qmp.close()


def exercise_boot2(port: int, qmp_sock: Path, dump_dir: Path, label: str):
    client = CranosClient("127.0.0.1", port)
    qmp = QmpClient(qmp_sock)
    try:
        # 1. Verify cold-reboot autostart without LLM + QMP-verified scanout render!
        svc = wait_service_state(client, "svc-vgpu", state="running", timeout_s=20.0)
        assert svc["running"] and svc["iommu_active"] is True and svc["instance_id"] == 1, svc
        receipts = get_json(client, "/drivers/receipts")["receipts"]
        assert any(
            r["action"] == "boot_service_start" and r["driver"] == "svc-vgpu" and r["ok"]
            for r in receipts
        ), receipts

        r5 = service_call_and_wait(client, "svc-vgpu", "render 44cc99 aa2255")
        assert r5["ok"] and r5["status"] == 0 and "VGPU_RENDER_OK res=1 frames=1" in r5["payload"], r5
        assert_vgpu_scanout_bands(
            qmp,
            dump_dir / f"{label}_b2_f5_reboot.ppm",
            (0x44, 0xCC, 0x99),
            (0xAA, 0x22, 0x55),
            f"{label} Boot 2 Cold-Reboot Frame 5",
        )
        print(
            f"PASS [{label}] Boot 2 cold-reboot autostart without LLM + QMP Frame 5 verified",
            flush=True,
        )

        # 2. Hostile OOB DMA (iova = iova_base + 65536) -> real hardware IOMMU fault + quarantine!
        oob_call = post_json(client, "/drivers/service/call", {"name": "svc-vgpu", "payload": "oob"})
        assert oob_call["ok"], oob_call
        svc_q = wait_service_state(client, "svc-vgpu", state="quarantined", timeout_s=20.0)
        assert (
            not svc_q["running"]
            and svc_q["iommu_active"] is False
            and svc_q["last_iommu_quarantined"] is True
            and svc_q["last_flr_attempted"] == 1
            and svc_q["last_flr_ok"] is True
            and svc_q["last_leaked_bytes"] == 0
        ), svc_q
        oob_rep = get_json(client, f"/drivers/service/reply?name=svc-vgpu&id={oob_call['req_id']}")
        assert not oob_rep["ok"] and "hardware IOMMU fault" in (oob_rep.get("error") or ""), oob_rep

        st_after = get_json(client, "/drivers")
        assert st_after["ok"] and st_after["services_running"] == 0 and st_after["allocated_bytes"] == 0, st_after
        assert find_service(st_after, "svc-vgpu")["state"] == "quarantined", st_after
        rej_start = post_json(client, "/drivers/service/start", {"name": "svc-vgpu"}, expected=422)
        assert not rej_start["ok"] and "quarantined" in (rej_start.get("error") or ""), rej_start
        q_probe_status, q_probe_body = client.post_json("/gpu/virtio_probe", {})
        assert q_probe_status != 200 and not json.loads(q_probe_body).get("ok"), (
            q_probe_status,
            q_probe_body,
        )

        # Host control plane & health remain 100% intact.
        health = get_json(client, "/health")
        assert health.get("status") == "ok", health
        print(
            f"PASS [{label}] Boot 2 OOB DMA (iova=0x20000) triggered hardware {label} IOMMU quarantine with host healthy",
            flush=True,
        )
    finally:
        qmp.close()


def run_for_iommu(iommu: str, efi: Path, driver: Path):
    label = "AMD-Vi" if iommu == "amd" else "Intel-VT-d"
    with tempfile.TemporaryDirectory(prefix=f"cranos-vgpu-{iommu}-") as directory:
        tmp = Path(directory)
        image = tmp / "boot.img"
        build_image(
            str(efi),
            str(image),
            None,
            extra_esp_files=[("DRVPROBE.ELF", str(driver))],
            net_cfg=NETWORK,
        )

        iommu_args = (
            ["-device", amd_iommu_device_arg()]
            if iommu == "amd"
            else ["-device", "intel-iommu,intremap=off"]
        )
        vgpu_args = [
            "-device",
            f"pcie-root-port,id=rp0,chassis=1,addr={PCI_VGPU_SLOT:#x}",
            "-device",
            "virtio-gpu-pci,id=vgpu0,bus=rp0,iommu_platform=on,xres=640,yres=480",
        ]

        b1 = tmp / "boot1"
        b1.mkdir()
        qmp1 = b1 / "qmp.sock"
        probe(
            b1,
            image,
            extra_devices=tuple(iommu_args + vgpu_args + ["-qmp", f"unix:{qmp1},server,nowait"]),
            exercise=lambda port: exercise_boot1(port, qmp1, b1, label),
        )

        b2 = tmp / "boot2"
        b2.mkdir()
        qmp2 = b2 / "qmp.sock"
        probe(
            b2,
            image,
            extra_devices=tuple(iommu_args + vgpu_args + ["-qmp", f"unix:{qmp2},server,nowait"]),
            exercise=lambda port: exercise_boot2(port, qmp2, b2, label),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--efi", required=True, type=Path)
    parser.add_argument("--driver", required=True, type=Path)
    parser.add_argument("--iommu", choices=("amd", "intel", "both"), default="both")
    args = parser.parse_args()

    backends = ("amd", "intel") if args.iommu == "both" else (args.iommu,)
    for iommu in backends:
        run_for_iommu(iommu, args.efi, args.driver)


if __name__ == "__main__":
    main()
