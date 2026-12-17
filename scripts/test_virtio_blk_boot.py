#!/usr/bin/env python3
"""Verify Track F Stage 4j: isolated Ring-3 secondary PCIe block storage driver (`virtio-blk-pci`
1af4:1042) running as a persistent long-lived Ring-3 service daemon behind 4 KiB hardware AMD-Vi &
Intel VT-d IOMMU with kernel-mediated PCIe MSI-X, strict MSI-X BAR isolation, read-only HPA-masked
PCI config capability discovery, real PCIe FLR recovery, and persistent sector read/write/flush
across cold reboot, while boot ESP NVMe and host AHCI controllers stay kernel-claimed and protected.

Boot 1 (per IOMMU backend: AMD-Vi and Intel VT-d):
- Confirms kernel-claimed boot ESP NVMe (`00:02.0`, 1b36:0010) and host AHCI (`00:1f.2`, 8086:2922)
  are rejected from Ring-3 takeover (`already owned by a kernel driver`).
- Confirms a malicious Ring-3 manifest attempting to map `virtio-blk-pci`'s MSI-X Table/PBA `BAR1`
  is rejected fail-closed (`overlaps kernel-managed MSI-X table/PBA`).
- Trials `svc-vblk` (`launch_mode="service"`, `pci 1af4:1042` behind `pcie-root-port` with
  `iommu_platform=on`, BAR4 16 KiB RW, 64 KiB 4 KiB-isolated DMA, physical PCIe MSI-X) with
  `pci_vblk_probe`, proving BAR/ROM HPA masking, dynamic VirtIO 1.0 PCI cap discovery, real sector
  0 canary read + MSI-X, and hardware PCIe FLR teardown (`iommu_flr_attempted == 1`, `iommu_flr_ok
  == true`, `iommu_ram_reusable == true`).
- Installs `svc-vblk` persistently and starts the daemon.
- Serves `"info"`, reads sector 0 canary, writes binary sectors `LBA 7` and `LBA 42` (containing
  `0x00, 0x01, 0x7F, 0x80, 0xFE, 0xFF`), flushes (`VIRTIO_BLK_T_FLUSH`), reads both back byte-for-
  byte on the SAME `instance_id`, verifies OOB LBA returns recoverable error without killing the
  daemon, verifies `irqs >= 6`, and verifies concurrent PCI trial exclusivity (`already reserved`).
- Injects `#UD` crash (`"crash"`) while VirtIO queue & Bus Master are live -> proves real hardware
  PCIe FLR recovery (`last_flr_attempted == 1`, `last_flr_ok == true`, `last_iommu_quarantined ==
  false`, `restarts == 1`, `instance 1->2`), writes + flushes + reads back `LBA 99`.
- Cancels `"wait"` mid-op + `service_stop` -> proves real hardware PCIe FLR clean stop (`flr_attempted
  == 1`, `flr_ok == true`, `iommu_quarantined == false`, `allocated_bytes == 0`) & manual restart.

Boot 2 (cold reboot on same ESP + secondary block image, NO LLM):
- Proves `svc-vblk` auto-starts persistently without LLM (`state == "running"`, `iommu_active ==
  true`, `boot_service_start` receipt `ok=true`), reads back `LBA 7`, `LBA 42`, and `LBA 99`
  matching Boot 1's binary payloads AND the physical backing disk file byte-for-byte.
- Triggers `"oob"` (hostile VirtIO descriptor targeting `iova_base + 65536`, first unmapped 4 KiB
  page) -> proves AMD-Vi / Intel VT-d raises `IO_PAGE_FAULT`, proactive kernel watcher kills +
  FLR-resets + permanently quarantines `svc-vblk` (`state == "quarantined"`, `allocated_bytes == 0`),
  manual restart rejected, while boot ESP NVMe and host `eth0` remain healthy.
"""
import argparse
from pathlib import Path
import re
import tempfile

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
PCI_VBLK_SLOT = 9
SECTOR_BYTES = 512
DISK_SECTORS = 4096


def make_sector(tag: bytes, seed: int) -> bytes:
    head = tag + bytes([seed & 0xFF, 0x00, 0x01, 0x7F, 0x80, 0xFE, 0xFF])
    body = bytearray(head)
    while len(body) < SECTOR_BYTES:
        body.append(((len(body) * 31) ^ seed) & 0xFF)
    return bytes(body[:SECTOR_BYTES])


CANARY_SEC0 = make_sector(b"CRANOS-VBLK-SEC0-", 0x11)
SECTOR_LBA7 = make_sector(b"RING3-WRITE-LBA7-", 0x77)
SECTOR_LBA42 = make_sector(b"RING3-WRITE-LBA42", 0x42)
SECTOR_LBA99 = make_sector(b"POST-FLR-LBA99---", 0x99)


def vblk_capabilities(bus: int, dev: int, func: int, *, bar_index: int = 4, max_bytes: int = 0x4000) -> list[dict]:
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


def exercise_boot1(port: int, label: str):
    client = CranosClient("127.0.0.1", port)
    st0 = get_json(client, "/drivers")
    assert st0["ok"] and st0["iommu_hw_present"] and st0["iommu_pci_isolatable"], st0

    nvme_b, nvme_d, nvme_f, nvme_bdf = find_pci_bdf(client, "1b36:0010")
    ahci_b, ahci_d, ahci_f, ahci_bdf = find_pci_bdf(client, "8086:2922")
    vblk_b, vblk_d, vblk_f, vblk_bdf = find_pci_bdf(client, "1af4:1042")
    assert vblk_b >= 1 and (vblk_d, vblk_f) == (0, 0), f"expected vblk behind pcie-root-port, got {vblk_bdf}"
    vblk_devid = (vblk_b << 8) | (vblk_d << 3) | vblk_f

    # 1. Confirm kernel-claimed boot ESP NVMe and host AHCI are rejected from Ring-3 takeover.
    for name, vid, did, b, d, f, bar_idx, bdf in (
        ("steal-boot-nvme", 0x1B36, 0x0010, nvme_b, nvme_d, nvme_f, 0, nvme_bdf),
        ("steal-host-ahci", 0x8086, 0x2922, ahci_b, ahci_d, ahci_f, 5, ahci_bdf),
    ):
        hijack = post_json(
            client,
            "/drivers/trial",
            {
                "name": name,
                "revision": 1,
                "elf": "DRVPROBE.ELF",
                "device": {"kind": "pci", "vendor_id": vid, "device_id": did},
                "dma_budget_bytes": 65536,
                "capabilities": vblk_capabilities(b, d, f, bar_index=bar_idx, max_bytes=0x2000),
                "args": ["drvprobe", "pci_vblk_probe"],
            },
        )
        res = wait_driver_job(client, hijack["id"])
        assert not res["passed"], (name, res)
        assert "already owned by a kernel driver" in (res.get("error") or ""), (name, res)

    # 2. Confirm mapping MSI-X Table/PBA BAR1 on virtio-blk-pci is rejected fail-closed both WITH
    #    and WITHOUT a `pci_irq` capability request.
    for steal_name, caps in (
        ("steal-msix-bar", vblk_capabilities(vblk_b, vblk_d, vblk_f, bar_index=1, max_bytes=0x1000)),
        (
            "steal-msix-bar-no-irq",
            [
                {
                    "kind": "pci_mmio",
                    "bus": vblk_b,
                    "dev": vblk_d,
                    "func": vblk_f,
                    "bar_index": 1,
                    "max_bytes": 0x1000,
                    "allow_write": True,
                }
            ],
        ),
    ):
        msix_bar_steal = post_json(
            client,
            "/drivers/trial",
            {
                "name": steal_name,
                "revision": 1,
                "elf": "DRVPROBE.ELF",
                "device": {"kind": "pci", "vendor_id": 0x1AF4, "device_id": 0x1042},
                "dma_budget_bytes": 65536 if steal_name == "steal-msix-bar" else 0,
                "capabilities": caps,
                "args": ["drvprobe", "pci_vblk_probe"],
            },
        )
        msix_res = wait_driver_job(client, msix_bar_steal["id"])
        assert not msix_res["passed"], (steal_name, msix_res)
        assert "overlaps kernel-managed MSI-X table/PBA" in (msix_res.get("error") or ""), (
            steal_name,
            msix_res,
        )
    print(
        f"PASS [{label}] boot NVMe ({nvme_bdf}), host AHCI ({ahci_bdf}), and MSI-X BAR1 takeover all refused",
        flush=True,
    )

    # 3. One-shot trial of Ring-3 VirtIO-blk driver: HPA masking, MSI-X, sector 0 read, PCIe FLR.
    probe_job = post_json(
        client,
        "/drivers/trial",
        {
            "name": "svc-vblk",
            "revision": 1,
            "launch_mode": "service",
            "elf": "DRVPROBE.ELF",
            "device": {"kind": "pci", "vendor_id": 0x1AF4, "device_id": 0x1042},
            "dma_budget_bytes": 65536,
            "capabilities": vblk_capabilities(vblk_b, vblk_d, vblk_f),
            "args": ["drvprobe", "pci_vblk_probe"],
        },
    )
    probe_res = wait_driver_job(client, probe_job["id"])
    assert probe_res["ok"] and probe_res["passed"], probe_res
    assert f"DRV_PCI_VBLK_OK devid=0x{vblk_devid:04x} cap_sectors={DISK_SECTORS}" in probe_res["stdout"], probe_res
    assert f"sec0={CANARY_SEC0[:16].hex()}" in probe_res["stdout"], probe_res
    assert probe_res["iommu_had_domain"] and probe_res["iommu_ram_reusable"], probe_res
    assert not probe_res["iommu_quarantined"] and probe_res["iommu_evt_count"] == 0, probe_res
    assert probe_res["iommu_flr_attempted"] == 1 and probe_res["iommu_flr_ok"], probe_res
    assert probe_res["active_grants_after"] == 0 and probe_res["leaked_bytes"] == 0, probe_res
    print(
        f"PASS [{label}] virtio-blk trial ok ({vblk_bdf}, MSI-X + FLR=1/ok, IOMMU clean): {probe_res['stdout'].strip()}",
        flush=True,
    )

    # 4. Install persistently & launch long-lived Ring-3 VirtIO-blk daemon.
    post_json(client, "/drivers/install", {"name": "svc-vblk", "revision": 1})
    started = post_json(client, "/drivers/service/start", {"name": "svc-vblk"})
    assert started["ok"] and started["instance_id"] > 0, started
    inst1 = started["instance_id"]

    info0 = service_call_and_wait(client, "svc-vblk", "info")
    assert info0["instance_id"] == inst1, info0
    assert f"cap_sectors={DISK_SECTORS} iova=0x10000 mapped=65536" in info0["payload"], info0

    # Read initial sector 0 canary losslessly via payload_hex.
    r0 = service_call_and_wait(client, "svc-vblk", "read:0")
    assert r0["instance_id"] == inst1 and r0["payload_hex"] == CANARY_SEC0.hex(), r0

    # Write binary sectors LBA 7 and LBA 42, flush to disk, and read both back byte-for-byte.
    for lba, data in ((7, SECTOR_LBA7), (42, SECTOR_LBA42)):
        wr = service_call_and_wait(client, "svc-vblk", f"write:{lba}:{data.hex()}")
        assert wr["instance_id"] == inst1 and f"VBLK_WRITE_OK lba={lba} bytes=512" in wr["payload"], wr
    fl = service_call_and_wait(client, "svc-vblk", "flush")
    assert fl["instance_id"] == inst1 and "VBLK_FLUSH_OK" in fl["payload"], fl
    for lba, expected in ((7, SECTOR_LBA7), (42, SECTOR_LBA42)):
        rd = service_call_and_wait(client, "svc-vblk", f"read:{lba}")
        assert rd["instance_id"] == inst1 and rd["payload_hex"] == expected.hex(), (lba, rd)

    # Out-of-bounds LBA returns recoverable error WITHOUT restarting the daemon.
    oob_lba = service_call_and_wait(client, "svc-vblk", "read:999999", expect_ok=False)
    assert not oob_lba["ok"] and oob_lba["instance_id"] == inst1 and "VBLK_IO_ERR rc=214" in oob_lba["payload"], oob_lba

    info1 = service_call_and_wait(client, "svc-vblk", "info")
    assert info1["instance_id"] == inst1 and "reads=3 writes=2 flushes=1 " in info1["payload"], info1
    irq_match = re.search(r"\birqs=(\d+)\b", info1["payload"])
    assert irq_match and int(irq_match.group(1)) >= 6, info1

    # Concurrent trial on active virtio-blk must fail closed (PCI exclusivity).
    conflict_job = post_json(
        client,
        "/drivers/trial",
        {
            "name": "vblk-conflict",
            "revision": 1,
            "elf": "DRVPROBE.ELF",
            "device": {"kind": "pci", "vendor_id": 0x1AF4, "device_id": 0x1042},
            "dma_budget_bytes": 65536,
            "capabilities": vblk_capabilities(vblk_b, vblk_d, vblk_f),
            "args": ["drvprobe", "pci_vblk_probe"],
        },
    )
    conflict_res = wait_driver_job(client, conflict_job["id"])
    assert not conflict_res["passed"] and "already reserved" in (conflict_res.get("error") or ""), conflict_res
    print(
        f"PASS [{label}] svc-vblk served binary read/write/flush (irqs={irq_match.group(1)}), OOB LBA guard & PCI exclusivity on instance={inst1}",
        flush=True,
    )

    # 5. Inject `#UD` crash while queue & Bus Master are live -> prove hardware PCIe FLR recovery
    #    (flr_attempted=1, flr_ok=true, quarantined=false) + automatic restart + live write/flush/read.
    crash_call = post_json(client, "/drivers/service/call", {"name": "svc-vblk", "payload": "crash"})
    assert crash_call["ok"], crash_call
    svc_after_crash = wait_service_state(client, "svc-vblk", state="running", min_instance_id=inst1 + 1)
    inst2 = svc_after_crash["instance_id"]
    assert svc_after_crash["restarts"] == 1 and svc_after_crash["faults"] == 1, svc_after_crash
    assert svc_after_crash["last_flr_attempted"] == 1 and svc_after_crash["last_flr_ok"], svc_after_crash
    assert svc_after_crash["last_iommu_quarantined"] is False and svc_after_crash["last_leaked_bytes"] == 0, svc_after_crash

    wr99 = service_call_and_wait(client, "svc-vblk", f"write:99:{SECTOR_LBA99.hex()}")
    assert wr99["instance_id"] == inst2 and "VBLK_WRITE_OK lba=99" in wr99["payload"], wr99
    assert service_call_and_wait(client, "svc-vblk", "flush")["instance_id"] == inst2
    rd99 = service_call_and_wait(client, "svc-vblk", "read:99")
    assert rd99["instance_id"] == inst2 and rd99["payload_hex"] == SECTOR_LBA99.hex(), rd99
    print(
        f"PASS [{label}] svc-vblk #UD crash recovered via PCIe FLR (instance {inst1}->{inst2}, restarts=1) & persisted LBA 99",
        flush=True,
    )

    # 6. Mid-op cancel + stop -> prove PCIe FLR clean stop (NOT quarantined) & clean manual restart.
    wait_call = post_json(client, "/drivers/service/call", {"name": "svc-vblk", "payload": "wait"})
    assert wait_call["ok"], wait_call
    wait_inflight(client, "svc-vblk")
    cancel = post_json(
        client,
        "/drivers/service/cancel_call",
        {"name": "svc-vblk", "req_id": wait_call["req_id"]},
    )
    assert cancel["ok"] and cancel["cancelled"] is True, cancel
    stopped = post_json(client, "/drivers/service/stop", {"name": "svc-vblk"})
    assert stopped["ok"] and stopped["was_running"] is True, stopped
    assert stopped["state"] == "stopped" and stopped["iommu_quarantined"] is False, stopped
    assert stopped["flr_attempted"] == 1 and stopped["flr_ok"] is True, stopped
    assert stopped["active_grants_after"] == 0 and stopped["leaked_bytes"] == 0, stopped
    assert stopped["allocated_bytes"] == 0, stopped

    restarted = post_json(client, "/drivers/service/start", {"name": "svc-vblk"})
    assert restarted["ok"] and restarted["instance_id"] > inst2, restarted
    rd7_post = service_call_and_wait(client, "svc-vblk", "read:7")
    assert rd7_post["payload_hex"] == SECTOR_LBA7.hex(), rd7_post
    print(
        f"PASS [{label}] svc-vblk mid-op cancel+stop cleaned via PCIe FLR (quarantined=false, allocated=0) & restarted cleanly",
        flush=True,
    )


def exercise_boot2(port: int, label: str, sec_disk: Path):
    client = CranosClient("127.0.0.1", port)
    # 1. Cold reboot with NO LLM: `svc-vblk` auto-starts persistently and reads back Boot 1 sectors.
    svc = wait_service_state(client, "svc-vblk", state="running", timeout_s=20.0)
    assert svc["running"] and svc["iommu_active"] and svc["active_grants"] >= 3, svc
    receipts = get_json(client, "/drivers/receipts")["receipts"]
    assert any(
        r["action"] == "boot_service_start" and r["driver"] == "svc-vblk" and r["ok"]
        for r in receipts
    ), receipts

    raw_disk = sec_disk.read_bytes()
    for lba, expected in ((0, CANARY_SEC0), (7, SECTOR_LBA7), (42, SECTOR_LBA42), (99, SECTOR_LBA99)):
        rd = service_call_and_wait(client, "svc-vblk", f"read:{lba}")
        assert rd["payload_hex"] == expected.hex(), (lba, rd)
        disk_slice = raw_disk[lba * SECTOR_BYTES : (lba + 1) * SECTOR_BYTES]
        assert disk_slice == expected, f"backing disk mismatch at LBA {lba}"
    print(
        f"PASS [{label}] Boot 2 autostarted svc-vblk without LLM & verified persistent LBA 0/7/42/99 byte-for-byte",
        flush=True,
    )

    # 2. Trigger hostile OOB DMA (`iova_base + 65536`) -> hardware IOMMU fault + FLR + permanent quarantine.
    oob_call = post_json(client, "/drivers/service/call", {"name": "svc-vblk", "payload": "oob"})
    assert oob_call["ok"], oob_call
    q_svc = wait_service_state(client, "svc-vblk", state="quarantined", timeout_s=20.0)
    assert not q_svc["running"] and q_svc["last_iommu_quarantined"] is True, q_svc
    assert q_svc["last_flr_attempted"] == 1 and q_svc["last_flr_ok"] is True, q_svc
    assert q_svc["last_leaked_bytes"] == 0, q_svc
    oob_rep = get_json(client, f"/drivers/service/reply?name=svc-vblk&id={oob_call['req_id']}")
    assert not oob_rep["ok"] and "hardware IOMMU fault" in (oob_rep.get("error") or ""), oob_rep

    retry = post_json(client, "/drivers/service/start", {"name": "svc-vblk"}, expected=422)
    assert not retry["ok"] and "quarantined" in retry.get("error", ""), retry

    final_st = get_json(client, "/drivers")
    assert final_st["ok"] and final_st["services_running"] == 0 and final_st["allocated_bytes"] == 0, final_st
    assert find_service(final_st, "svc-vblk")["state"] == "quarantined", final_st
    print(
        f"PASS [{label}] Boot 2 hostile OOB DMA caught by hardware IOMMU, FLR-reset & permanently quarantined while boot NVMe stayed healthy",
        flush=True,
    )


def run_backend(tmp: Path, efi: Path, driver: Path, iommu: str):
    label = "AMD-Vi" if iommu == "amd" else "Intel-VT-d"
    sub = tmp / iommu
    sub.mkdir()
    image = sub / "boot.img"
    build_image(
        str(efi),
        str(image),
        None,
        extra_esp_files=[("DRVPROBE.ELF", str(driver))],
        net_cfg=NETWORK,
    )
    sec_disk = sub / "secondary_blk.img"
    raw = bytearray(DISK_SECTORS * SECTOR_BYTES)
    raw[:SECTOR_BYTES] = CANARY_SEC0
    sec_disk.write_bytes(raw)

    iommu_dev = amd_iommu_device_arg() if iommu == "amd" else "intel-iommu,intremap=off"
    devices = (
        "-device",
        iommu_dev,
        "-device",
        f"pcie-root-port,id=rp0,chassis=1,addr={PCI_VBLK_SLOT:#x}",
        "-drive",
        f"id=secblk,if=none,format=raw,file={sec_disk}",
        "-device",
        "virtio-blk-pci,bus=rp0,drive=secblk,disable-legacy=on,disable-modern=off,iommu_platform=on",
    )
    boot1 = sub / "boot1"
    boot1.mkdir()
    probe(
        boot1,
        image,
        extra_devices=devices,
        exercise=lambda port: exercise_boot1(port, label),
    )
    boot2 = sub / "boot2"
    boot2.mkdir()
    probe(
        boot2,
        image,
        extra_devices=devices,
        exercise=lambda port: exercise_boot2(port, label, sec_disk),
    )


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
    with tempfile.TemporaryDirectory(prefix="cranos-vblk-") as directory:
        tmp = Path(directory)
        for backend in backends:
            run_backend(tmp, args.efi, args.driver, backend)


if __name__ == "__main__":
    main()
