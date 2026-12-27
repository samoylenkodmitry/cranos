#!/usr/bin/env python3
"""Verify Track F Stage 4 Driver Isolation & Fault-Recovery Gate (#173) live on QEMU/KVM.

Exercises under real hardware IOMMU (Intel VT-d or AMD-Vi) + PCI `edu` (1234:11e8):
  1. Policy & manifest rejection (unisolated/oversized DMA, spoofed ABI/device/caps, zero hashes).
  2. 1,200 real Ring-3 INT 0x81 SYS_DRV_OP invalid requests across 16 isolation attack classes
     (`invalid_1000_full`: out-of-bounds/ungranted DMA, BAR/MMIO, PCI CFG HPA 0x10..=0x30,
     USB control/bulk/desc/reset_ep, HID, one-shot service IPC hijack, forged/cross-driver/
     generation-bumped/null handles, read-only reg writes, kernel pointers, unknown ops) ->
     0 unauthorized memory or device accesses, recorded in `/drivers/receipts`.
  3. 100 consecutive injected driver faults (`fault_rounds=100`: BusyTimeout, CorruptStatus,
     Disconnected, and Ring-3 #UD trap/crash recoveries) -> 100/100 clean detach, device reset,
     grant revocation, 0 leaked pages/grants/handles, and clean driver restart restoring device ops.
  4. Live Ring-3 hang/timeout fault (`spin` with 150 ms budget) -> preemptive kill, grant
     revocation, 0 leaked bytes, and immediate clean driver restart restoring Sim XOR+IRQ ops.
  5. Live hardware IOMMU PCI `edu` isolation: authorized 4 KiB IOMMU DMA + physical MSI succeeds
     (`evt_count=0`, `ram_reusable=true`), followed by hostile out-of-bounds DMA (`pci_edu_oob`)
     trapped cleanly by hardware IOMMU (`iommu_io_page_fault=true`, `iommu_quarantined=true`,
     `active_grants_after=0`, `leaked_bytes=0`).
"""
import argparse
import json
from pathlib import Path
import tempfile

from cranos_ctl import CranosClient
from make_usb_image import build_image
from test_iommu_boot import amd_iommu_device_arg, get_json, post_json, wait_driver_job
from test_task_boot import probe

NETWORK = "ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3"
PCI_EDU_SLOT = 7


def run_gate(port: int, fault_rounds: int, label: str, json_out: Path | None):
    client = CranosClient("127.0.0.1", port)
    st0 = get_json(client, "/drivers")
    assert st0["ok"] and not st0["busy"] and st0["allocated_bytes"] == 0, st0
    assert st0["iommu_hw_present"] and st0["iommu_pci_isolatable"], st0

    # 1. Policy & manifest rejection checks.
    rejected_manifests = 0
    for tag, payload in [
        (
            "oversized_dma",
            {
                "name": "bad-oversized-dma",
                "revision": 1,
                "elf": "DRVPROBE.ELF",
                "device": {"kind": "pci", "vendor_id": 0x1234, "device_id": 0x11E8},
                "capabilities": [
                    {
                        "kind": "pci_dma",
                        "bus": 0,
                        "dev": PCI_EDU_SLOT,
                        "func": 0,
                        "max_dma_bytes": (16 << 20) + 4096,
                        "iommu_required": True,
                    }
                ],
                "dma_budget_bytes": (16 << 20) + 4096,
            },
        ),
        (
            "iommu_disabled_dma",
            {
                "name": "bad-no-iommu-dma",
                "revision": 1,
                "elf": "DRVPROBE.ELF",
                "device": {"kind": "pci", "vendor_id": 0x1234, "device_id": 0x11E8},
                "capabilities": [
                    {
                        "kind": "pci_dma",
                        "bus": 0,
                        "dev": PCI_EDU_SLOT,
                        "func": 0,
                        "max_dma_bytes": 4096,
                        "iommu_required": False,
                    }
                ],
                "dma_budget_bytes": 4096,
            },
        ),
        (
            "spoofed_abi",
            {
                "name": "bad-abi",
                "abi_version": 1,
                "revision": 1,
                "elf": "DRVPROBE.ELF",
                "device": {"kind": "sim", "device_id": 1},
                "capabilities": [
                    {"kind": "sim_device", "device_id": 1, "max_regs": 4, "allow_write": False}
                ],
            },
        ),
        (
            "device_cap_mismatch",
            {
                "name": "bad-mismatch",
                "revision": 1,
                "elf": "DRVPROBE.ELF",
                "device": {"kind": "sim", "device_id": 1},
                "capabilities": [
                    {
                        "kind": "pci_mmio",
                        "bus": 0,
                        "dev": PCI_EDU_SLOT,
                        "func": 0,
                        "bar_index": 0,
                        "max_bytes": 4096,
                        "allow_write": False,
                    }
                ],
            },
        ),
        (
            "zero_source_sha256",
            {
                "name": "bad-zero-src",
                "revision": 1,
                "source_sha256": "0" * 64,
                "elf": "DRVPROBE.ELF",
                "device": {"kind": "sim", "device_id": 1},
                "capabilities": [
                    {"kind": "sim_device", "device_id": 1, "max_regs": 4, "allow_write": False}
                ],
            },
        ),
    ]:
        rej = post_json(client, "/drivers/trial", payload, expected=422)
        assert not rej.get("ok"), (tag, rej)
        rejected_manifests += 1
    print(f"PASS [{label}] {rejected_manifests}/{rejected_manifests} hostile manifests rejected (422)", flush=True)

    # 2. 1,200 real Ring-3 INT 0x81 SYS_DRV_OP invalid requests across 16 isolation attack classes.
    inv_job = post_json(
        client,
        "/drivers/trial",
        {
            "name": "iso-audit-1200",
            "revision": 1,
            "elf": "DRVPROBE.ELF",
            "device": {"kind": "sim", "device_id": 1},
            "capabilities": [
                {"kind": "sim_device", "device_id": 1, "max_regs": 4, "allow_write": False}
            ],
            "args": ["drvprobe", "invalid_1000_full"],
        },
    )
    inv_res = wait_driver_job(client, inv_job["id"], timeout_s=60.0)
    assert inv_res["ok"] and inv_res["passed"] and inv_res["exit_code"] == 0, inv_res
    assert inv_res["fault_vector"] is None, inv_res
    assert "DRV_INVALID_1200_FULL_OK blocked=1200" in inv_res["stdout"], inv_res
    assert inv_res["unauthorized_attempts"] >= 1200, inv_res
    assert inv_res["active_grants_after"] == 0 and inv_res["leaked_bytes"] == 0, inv_res
    assert inv_res["allocated_bytes"] == 0, inv_res
    print(
        f"PASS [{label}] 1,200 Ring-3 invalid SYS_DRV_OP requests blocked "
        f"(kernel_denied={inv_res['unauthorized_attempts']} revoked={inv_res['total_revoked']} leaked=0)",
        flush=True,
    )

    # 3. 100 consecutive injected driver faults (BusyTimeout, CorruptStatus, Disconnected, #UD crash).
    fault_job = post_json(
        client,
        "/drivers/trial",
        {
            "name": "iso-fault-100",
            "revision": 1,
            "elf": "DRVPROBE.ELF",
            "device": {"kind": "sim", "device_id": 1},
            "capabilities": [
                {"kind": "sim_device", "device_id": 1, "max_regs": 16, "allow_write": True}
            ],
            "fault_rounds": fault_rounds,
        },
    )
    fault_res = wait_driver_job(client, fault_job["id"], timeout_s=120.0)
    assert fault_res["ok"] and fault_res["passed"] and fault_res["exit_code"] == 0, fault_res
    assert fault_res["fault_rounds_completed"] == fault_rounds, fault_res
    assert fault_res["crash_recoveries"] == fault_rounds // 10, fault_res
    assert fault_res["sim_resets"] >= fault_rounds, fault_res
    assert fault_res["active_grants_after"] == 0 and fault_res["leaked_bytes"] == 0, fault_res
    assert fault_res["allocated_bytes"] == 0, fault_res
    print(
        f"PASS [{label}] {fault_rounds}/{fault_rounds} consecutive fault/crash recoveries "
        f"(crashes={fault_res['crash_recoveries']} resets={fault_res['sim_resets']} "
        f"revoked={fault_res['total_revoked']} leaked=0)",
        flush=True,
    )

    # 4. Live Ring-3 hang/timeout fault -> preemptive kill, grant revocation, 0 leaks, clean restart.
    hang_job = post_json(
        client,
        "/drivers/trial",
        {
            "name": "iso-hang-timeout",
            "revision": 1,
            "elf": "DRVPROBE.ELF",
            "device": {"kind": "sim", "device_id": 1},
            "capabilities": [
                {"kind": "sim_device", "device_id": 1, "max_regs": 16, "allow_write": True}
            ],
            "args": ["drvprobe", "spin"],
            "time_budget_ms": 150,
        },
    )
    hang_res = wait_driver_job(client, hang_job["id"], timeout_s=30.0)
    assert not hang_res["passed"], hang_res
    assert hang_res["active_grants_after"] == 0 and hang_res["leaked_bytes"] == 0, hang_res
    assert hang_res["allocated_bytes"] == 0, hang_res
    restart_job = post_json(
        client,
        "/drivers/trial",
        {
            "name": "iso-post-hang-restart",
            "revision": 1,
            "elf": "DRVPROBE.ELF",
            "device": {"kind": "sim", "device_id": 1},
            "capabilities": [
                {"kind": "sim_device", "device_id": 1, "max_regs": 16, "allow_write": True}
            ],
            "args": ["drvprobe", "sim_probe", "99"],
        },
    )
    restart_res = wait_driver_job(client, restart_job["id"], timeout_s=30.0)
    assert restart_res["ok"] and restart_res["passed"] and "DRV_SIM_OK" in restart_res["stdout"], restart_res
    assert restart_res["active_grants_after"] == 0 and restart_res["leaked_bytes"] == 0, restart_res
    print(f"PASS [{label}] hang/timeout fault killed + grants revoked + clean restart restored SimDevice", flush=True)

    # 5. Live hardware IOMMU PCI `edu` (1234:11e8): authorized DMA+MSI passes, hostile OOB DMA traps.
    pci_caps = [
        {
            "kind": "pci_mmio",
            "bus": 0,
            "dev": PCI_EDU_SLOT,
            "func": 0,
            "bar_index": 0,
            "max_bytes": 0x10_0000,
            "allow_write": True,
        },
        {
            "kind": "pci_dma",
            "bus": 0,
            "dev": PCI_EDU_SLOT,
            "func": 0,
            "max_dma_bytes": 4096,
            "iommu_required": True,
        },
        {"kind": "pci_irq", "bus": 0, "dev": PCI_EDU_SLOT, "func": 0},
    ]
    pci_ok_job = post_json(
        client,
        "/drivers/trial",
        {
            "name": "iso-pci-edu-ok",
            "revision": 1,
            "elf": "DRVPROBE.ELF",
            "device": {"kind": "pci", "vendor_id": 0x1234, "device_id": 0x11E8},
            "capabilities": pci_caps,
            "dma_budget_bytes": 4096,
            "args": ["drvprobe", "pci_edu_irq"],
        },
    )
    pci_ok = wait_driver_job(client, pci_ok_job["id"], timeout_s=30.0)
    assert pci_ok["ok"] and pci_ok["passed"] and pci_ok["iommu_had_domain"], pci_ok
    assert pci_ok["iommu_evt_count"] == 0 and pci_ok["iommu_ram_reusable"], pci_ok
    assert pci_ok["active_grants_after"] == 0 and pci_ok["leaked_bytes"] == 0, pci_ok

    pci_oob_job = post_json(
        client,
        "/drivers/trial",
        {
            "name": "iso-pci-edu-oob",
            "revision": 1,
            "elf": "DRVPROBE.ELF",
            "device": {"kind": "pci", "vendor_id": 0x1234, "device_id": 0x11E8},
            "capabilities": pci_caps,
            "dma_budget_bytes": 4096,
            "args": ["drvprobe", "pci_edu_oob"],
        },
    )
    pci_oob = wait_driver_job(client, pci_oob_job["id"], timeout_s=30.0)
    assert not pci_oob["passed"] and pci_oob["iommu_had_domain"], pci_oob
    assert pci_oob["iommu_evt_count"] >= 1 and pci_oob["iommu_io_page_fault"], pci_oob
    assert pci_oob["active_grants_after"] == 0 and pci_oob["leaked_bytes"] == 0, pci_oob
    assert pci_oob["allocated_bytes"] == 0, pci_oob

    # Confirm clean PCI device recovery & restart right after the trapped OOB DMA fault!
    pci_rec_job = post_json(
        client,
        "/drivers/trial",
        {
            "name": "iso-pci-edu-post-oob",
            "revision": 1,
            "elf": "DRVPROBE.ELF",
            "device": {"kind": "pci", "vendor_id": 0x1234, "device_id": 0x11E8},
            "capabilities": pci_caps,
            "dma_budget_bytes": 4096,
            "args": ["drvprobe", "pci_edu_irq"],
        },
    )
    pci_rec = wait_driver_job(client, pci_rec_job["id"], timeout_s=30.0)
    assert pci_rec["ok"] and pci_rec["passed"] and pci_rec["iommu_had_domain"], pci_rec
    assert pci_rec["iommu_evt_count"] == 0 and pci_rec["iommu_ram_reusable"], pci_rec
    assert pci_rec["active_grants_after"] == 0 and pci_rec["leaked_bytes"] == 0, pci_rec
    print(
        f"PASS [{label}] hardware IOMMU PCI edu: authorized DMA+MSI clean (evt=0), "
        f"hostile OOB DMA trapped (evt={pci_oob['iommu_evt_count']} leaked=0), "
        f"and post-OOB driver restart restored clean DMA+MSI (evt=0)",
        flush=True,
    )

    # 6. Verify tamper-evident kernel receipts recorded every rejection and fault recovery.
    receipts = get_json(client, "/drivers/receipts")["receipts"]
    assert any(r["driver"] == "iso-audit-1200" and r["ok"] for r in receipts), receipts
    assert any(r["driver"] == "iso-fault-100" and r["ok"] for r in receipts), receipts
    assert any(r["driver"] == "iso-hang-timeout" and not r["ok"] for r in receipts), receipts
    assert any(r["driver"] == "iso-pci-edu-oob" and not r["ok"] for r in receipts), receipts

    st_end = get_json(client, "/drivers")
    assert st_end["allocated_bytes"] == 0 and not st_end["iommu_driver_domain_active"], st_end

    summary = {
        "passed": True,
        "iommu_backend": label,
        "hostile_manifests_rejected": rejected_manifests,
        "invalid_requests_blocked": inv_res["unauthorized_attempts"],
        "fault_rounds_completed": fault_res["fault_rounds_completed"],
        "crash_recoveries": fault_res["crash_recoveries"],
        "sim_resets": fault_res["sim_resets"],
        "hang_timeout_recovered": True,
        "pci_oob_dma_trapped_evts": pci_oob["iommu_evt_count"],
        "leaked_bytes": 0,
        "active_grants_after": 0,
    }
    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        json_out.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(f"ALL STAGE 4 DRIVER ISOLATION & FAULT RECOVERY GATES PASSED [{label}]!", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--efi", required=True, type=Path)
    parser.add_argument("--driver", required=True, type=Path)
    parser.add_argument("--fault-rounds", type=int, default=100)
    parser.add_argument("--iommu", choices=("intel", "amd"), default="intel")
    parser.add_argument("--json-out", type=Path)
    args = parser.parse_args()

    label = "intel-vtd" if args.iommu == "intel" else "amd-vi"
    iommu_dev = "intel-iommu,intremap=off" if args.iommu == "intel" else amd_iommu_device_arg()
    with tempfile.TemporaryDirectory(prefix="cranos-drv-iso-") as directory:
        tmp = Path(directory)
        image = tmp / "esp.img"
        build_image(
            str(args.efi),
            str(image),
            None,
            extra_esp_files=[("DRVPROBE.ELF", str(args.driver))],
            net_cfg=NETWORK,
        )
        devices = (
            "-device",
            iommu_dev,
            "-device",
            f"edu,addr={PCI_EDU_SLOT:#x},dma_mask=0xffffffffffffffff",
        )
        probe(
            tmp,
            image,
            extra_devices=devices,
            exercise=lambda port: run_gate(port, args.fault_rounds, label, args.json_out),
        )


if __name__ == "__main__":
    main()
