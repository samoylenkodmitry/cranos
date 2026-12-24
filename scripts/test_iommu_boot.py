#!/usr/bin/env python3
"""Verify bare-metal AMD-Vi AND Intel VT-d 4 KiB per-driver DMA isolation, Ring-3 PCI MMIO/DMA/MSI
drivers, and cold-reboot persistence under QEMU/KVM.

Boots 1–2 (`-device amd-iommu,intremap=off -device edu,dma_mask=0xffffffffffffffff`) and
Boots 3–4 (`-device intel-iommu,intremap=off -device edu,dma_mask=0xffffffffffffffff`):
- Boot 1 / Boot 3 (AMD-Vi on `amd.img`, Intel VT-d on `vtd.img`):
  - Proves ACPI IVRS (AMD-Vi) or ACPI DMAR (Intel VT-d) + MMIO discovery and `GET /drivers`
    `iommu_hw_present=true`, `iommu_pci_isolatable=true`.
  - Proves boot-critical/host PCI devices (host bridge, NVMe, IOMMU ctrl on AMD-Vi, active NIC)
    and malformed queries are rejected fail-closed.
  - Proves kernel 4 KiB IOMMU probe (`POST /vm/iommu/driver_probe`) passes positive mapped DMA and
    hardware-blocks out-of-bounds canary DMA with hardware fault logging across 2 consecutive cycles.
  - When `--driver` (`DRVPROBE.ELF`) is provided:
    - Proves pure Ring-3 read-only `PciMmio` (`allow_write=false`, no DMA) works and blocks writes/DMA.
    - Proves pure Ring-3 `PciMmio` + `PciIrq` (zero-DMA IOMMU isolation) receives real hardware MSI
      and hardware-faults if Ring-3 attempts rogue DMA via MMIO.
    - Proves pure Ring-3 `PciMmio` + `PciDma` + `PciIrq` executes 256-byte Bus-Master DMA through
      4 KiB IOMMU IOVA (`0x10000`) + real hardware MSI with zero HPAs exposed, `iommu_evt_count=0`,
      `leaked_bytes=0`, and clean detach.
    - Proves hostile Ring-3 Bus-Master DMA past the 4 KiB page boundary (`0x11000`) triggers hardware
      IOMMU fault, fails trial admission (`passed=false`), silences the device, and blocks install.
    - Proves Ring-3 trials targeting the real host-claimed NIC (`8086:100e`) or mismatched VID:DID
      fail before entering Ring-3.
    - Proves mid-execution cancel of an active Ring-3 PCI driver tears down `DriverPciIsolationGuard`
      and reclaims pages within 100 ms (`active_driver_bdf=None`, `busy=False`, `allocated_bytes=0`).
    - Installs the verified Ring-3 PCI DMA+MSI driver onto persistent ESP storage.

- Boot 2 / Boot 4 (cold reboot of Boot 1 / Boot 3's ESP image when `--driver` is provided):
  - Proves the persisted Ring-3 PCI `edu` DMA+MSI driver runs automatically at boot without LLM
    and cleanly releases AMD-Vi / Intel VT-d (`boot_restored` ok, `DRV_PCI_EDU_IRQ_OK`,
    `active_driver_bdf=None`).
  - Proves mid-DMA cancel of a legacy non-PCIe driver quarantines the IOMMU domain, PCI function,
    and MSI vector slot until reboot (`quarantined=true`, `driver_msi_quarantined_slots=1`).
"""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile
import time

from cranos_ctl import CranosClient
from make_usb_image import build_image
from test_task_boot import probe

NETWORK = "ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3"


def amd_iommu_device_arg() -> str:
    out = subprocess.check_output(
        ["qemu-system-x86_64", "-device", "amd-iommu,help"],
        text=True,
        stderr=subprocess.STDOUT,
    )
    if "dma-remap=" in out:
        return "amd-iommu,intremap=off,dma-remap=on"
    return "amd-iommu,intremap=off"


def get_json(client: CranosClient, route: str):
    body, _headers = client.get(route)
    return json.loads(body)


def post_json(client: CranosClient, route: str, payload=None, expected: int = 200):
    code, body = client.post_json(route, {} if payload is None else payload, timeout=60)
    assert code == expected, (route, code, body)
    return json.loads(body)


def wait_driver_job(client: CranosClient, job_id: int, timeout_s: float = 30.0):
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        res = get_json(client, f"/drivers/status?id={job_id}")
        if not res.get("running", False):
            return res
        time.sleep(0.05)
    raise AssertionError(f"driver job {job_id} did not finish within {timeout_s}s")


def parse_bdf(bdf: str) -> tuple[int, int, int]:
    bus_s, rest = bdf.split(":")
    dev_s, func_s = rest.split(".")
    return int(bus_s, 16), int(dev_s, 16), int(func_s, 16)


def pci_edu_manifest(
    name: str,
    bus: int,
    dev: int,
    func: int,
    *,
    args: list[str],
    ro: bool = False,
    dma: bool = True,
    irq: bool = False,
):
    if ro:
        return {
            "name": name,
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
            "dma_budget_bytes": 0,
            "args": args,
        }
    caps = [
        {
            "kind": "pci_mmio",
            "bus": bus,
            "dev": dev,
            "func": func,
            "bar_index": 0,
            "max_bytes": 0x10_0000,
            "allow_write": True,
        }
    ]
    if dma:
        caps.append(
            {
                "kind": "pci_dma",
                "bus": bus,
                "dev": dev,
                "func": func,
                "max_dma_bytes": 4096,
                "iommu_required": True,
            }
        )
    if irq:
        caps.append(
            {
                "kind": "pci_irq",
                "bus": bus,
                "dev": dev,
                "func": func,
            }
        )
    return {
        "name": name,
        "revision": 1,
        "elf": "DRVPROBE.ELF",
        "device": {"kind": "pci", "vendor_id": 0x1234, "device_id": 0x11E8},
        "capabilities": caps,
        "dma_budget_bytes": 4096 if dma else 0,
        "args": args,
    }


def exercise_iommu_driver_isolation(port: int, backend: str, has_driver: bool):
    client = CranosClient("127.0.0.1", port)
    label = "AMD-Vi" if backend == "amd-vi" else "Intel VT-d"
    status = get_json(client, "/vm/iommu")
    assert status["ok"] and status["backend"] == backend, status
    assert not status["quarantined"] and not status["busy"], status
    if backend == "amd-vi":
        assert status["amd_vi_present"] and status["ivrs_len"] >= 72, status
        nic_dev = 5
        reject_cases = [
            ("malformed-partial", "bus=0&dev=4", "expected bus"),
            ("malformed-range", "bus=0&dev=32&func=0", "expected bus"),
            ("host-bridge", "bus=0&dev=0&func=0", "refusing driver PCI isolation"),
            ("nvme-storage", "bus=0&dev=2&func=0", "already owned by a kernel driver"),
            ("iommu-ctrl", "bus=0&dev=3&func=0", "refusing driver PCI isolation"),
            ("active-nic", f"bus=0&dev={nic_dev}&func=0", "already owned by a kernel driver"),
        ]
    else:
        assert status["intel_vtd_present"] and not status["amd_vi_present"], status
        vtd = status["intel_vtd"]
        assert vtd is not None and vtd["dmar_len"] >= 64 and vtd["host_addr_width"] >= 39, status
        assert len(vtd["units"]) >= 1, status
        u0 = vtd["units"][0]
        assert (u0["include_pci_all"] or len(u0["scopes"]) > 0) and u0["ndoms"] >= 16, u0
        assert u0["mgaw"] >= 39 and u0["qi_sup"] and u0["pt_sup"], u0
        nic_dev = 4
        reject_cases = [
            ("malformed-partial", "bus=0&dev=3", "expected bus"),
            ("malformed-range", "bus=0&dev=32&func=0", "expected bus"),
            ("host-bridge", "bus=0&dev=0&func=0", "refusing driver PCI isolation"),
            ("nvme-storage", "bus=0&dev=2&func=0", "already owned by a kernel driver"),
            ("active-nic", f"bus=0&dev={nic_dev}&func=0", "already owned by a kernel driver"),
        ]

    drv = get_json(client, "/drivers")
    assert drv["ok"] and drv["iommu_hw_present"] and drv["iommu_pci_isolatable"], drv
    assert not drv["iommu_driver_domain_active"], drv

    # Boot-critical / host infrastructure PCI devices and malformed queries must be rejected fail-closed.
    for case_label, bdf_query, expect_msg in reject_cases:
        rej = post_json(client, f"/vm/iommu/driver_probe?{bdf_query}", expected=422)
        assert not rej["ok"] and expect_msg in rej.get("error", ""), (backend, case_label, rej)

    # Live hardware 4 KiB IOMMU isolation proof on QEMU `edu` (1234:11e8), repeated twice.
    edu_bdf = None
    for run in (1, 2):
        res = post_json(client, "/vm/iommu/driver_probe", expected=200)
        assert res["ok"] and res["iommu_backend"] == backend, (backend, run, res)
        assert res["id"] == "1234:11e8" and res["liveness_ok"], (backend, run, res)
        assert res["domid"] == 2 and res["iova_base"] == "0x10000", (backend, run, res)
        assert res["dma_to_dev_ok"] and res["dma_from_dev_ok"], (backend, run, res)
        assert res["mapped_dma_ok"] and res["evts_after_mapped"] == 0, (backend, run, res)
        assert res["oob_dma_idle"] and res["canary_intact"], (backend, run, res)
        assert res["oob_fault_logged"] and res["evt_count"] >= 1 and res["first_evt"] is not None, (
            backend,
            run,
            res,
        )
        bus, dev, func = parse_bdf(res["bdf"])
        expected_devid = (bus << 8) | (dev << 3) | func
        if backend == "amd-vi":
            assert (int(res["first_evt"][0], 16) & 0xFFFF) == expected_devid, (run, expected_devid, res)
            # The device reads through the window. It cannot write there or read after its end.
            parts = ("read_ok", "write_refused", "closed", "read_after_close_refused")
            assert res["window"] == dict.fromkeys(parts, True), (run, res)
            assert ((int(res["first_evt"][1], 16) >> 28) & 0xF) == 0x2, (run, res)
        else:
            # Intel VT-d 128-bit Primary Fault Recording Register (FRCD):
            # word2[15:0] = SID (PCI DeviceID), word3[31] = F, word3[7:0] = FR (!= 0).
            assert (int(res["first_evt"][2], 16) & 0xFFFF) == expected_devid, (run, expected_devid, res)
            w3 = int(res["first_evt"][3], 16)
            assert ((w3 >> 31) & 1) == 1 and (w3 & 0xFF) != 0, (run, res)
        assert res["attach_wait_ok"] and res["detach_wait_ok"] and res["quiesce_ok"], (backend, run, res)
        assert not res["cmd_restored"] and res["ram_reusable"] and not res["quarantined"], (backend, run, res)
        edu_bdf = (bus, dev, func)
        print(
            f"PASS {label} 4 KiB driver DMA isolation run #{run}: bdf={res['bdf']} domid={res['domid']} "
            f"mapped_ok={res['mapped_dma_ok']} canary_intact={res['canary_intact']} "
            f"oob_evts={res['evt_count']} first_evt={res['first_evt']}",
            flush=True,
        )

    after = get_json(client, "/vm/iommu")
    assert after["ok"] and not after["busy"] and not after["quarantined"], after
    assert after["active_driver_bdf"] is None, after

    if not has_driver:
        return

    assert edu_bdf is not None
    bus, dev, func = edu_bdf
    bdf_str = f"{bus:02x}:{dev:02x}.{func}"

    # 1. Pure Ring-3 read-only PciMmio (no DMA) reads edu ID and denies write/DMA with EACCES.
    ro_start = post_json(
        client,
        "/drivers/trial",
        pci_edu_manifest("pci-edu-ro", bus, dev, func, args=["drvprobe", "pci_edu_ro"], ro=True),
    )
    ro_res = wait_driver_job(client, ro_start["id"])
    assert ro_res["ok"] and ro_res["passed"] and ro_res["exit_code"] == 0, ro_res
    assert "DRV_PCI_RO_OK" in ro_res["stdout"] and not ro_res["iommu_had_domain"], ro_res
    assert ro_res["active_grants_after"] == 0 and ro_res["leaked_bytes"] == 0, ro_res
    print(f"PASS [{label}] Ring-3 read-only PCI MMIO driver: {ro_res['stdout'].strip()}", flush=True)

    # 2a. Pure Ring-3 PciMmio + PciIrq (zero-DMA IOMMU isolation) receives real hardware MSI,
    #     blocks DMA syscalls with EACCES, and hardware-faults if Ring-3 attempts rogue DMA via MMIO.
    irq_only_start = post_json(
        client,
        "/drivers/trial",
        pci_edu_manifest(
            "pci-edu-irq-only", bus, dev, func, args=["drvprobe", "pci_edu_irq_only"], dma=False, irq=True
        ),
    )
    irq_only_res = wait_driver_job(client, irq_only_start["id"])
    assert irq_only_res["ok"] and irq_only_res["passed"] and irq_only_res["exit_code"] == 0, irq_only_res
    assert irq_only_res["iommu_had_domain"] and irq_only_res["iommu_evt_count"] == 0, irq_only_res
    assert not irq_only_res["iommu_quarantined"] and irq_only_res["iommu_ram_reusable"], irq_only_res
    assert irq_only_res["active_grants_after"] == 0 and irq_only_res["leaked_bytes"] == 0, irq_only_res
    assert "DRV_PCI_IRQ_ONLY_OK" in irq_only_res["stdout"] and "raise_irqs=1" in irq_only_res["stdout"], irq_only_res
    st_irq = get_json(client, "/vm/iommu")
    assert st_irq["driver_msi_active_slots"] == 0 and st_irq["driver_msi_quarantined_slots"] == 0, st_irq
    print(f"PASS [{label}] Ring-3 zero-DMA PCI MSI driver: {irq_only_res['stdout'].strip()}", flush=True)

    rogue_start = post_json(
        client,
        "/drivers/trial",
        pci_edu_manifest(
            "pci-edu-irq-rogue",
            bus,
            dev,
            func,
            args=["drvprobe", "pci_edu_irq_rogue_dma"],
            dma=False,
            irq=True,
        ),
    )
    rogue_res = wait_driver_job(client, rogue_start["id"])
    assert not rogue_res["passed"] and rogue_res["iommu_had_domain"] and rogue_res["iommu_io_page_fault"], rogue_res
    assert rogue_res["iommu_evt_count"] >= 1 and not rogue_res["iommu_quarantined"], rogue_res
    rogue_inst = post_json(client, "/drivers/install", {"name": "pci-edu-irq-rogue"}, expected=422)
    assert not rogue_inst["ok"], rogue_inst
    print(
        f"PASS [{label}] Ring-3 zero-DMA PCI MSI rogue DMA caught by {label}: evts={rogue_res['iommu_evt_count']} install_denied=True",
        flush=True,
    )

    # 2b. Pure Ring-3 PciMmio + PciDma + PciIrq runs 256-byte Bus-Master DMA via 4 KiB IOMMU IOVA
    #     with real hardware PCI MSI on both explicit IRQ_RAISE and DMA completion (EDU_DMA_CMD_IRQ).
    ok_start = post_json(
        client,
        "/drivers/trial",
        pci_edu_manifest("pci-edu-drv", bus, dev, func, args=["drvprobe", "pci_edu_irq"], dma=True, irq=True),
    )
    ok_res = wait_driver_job(client, ok_start["id"])
    assert ok_res["ok"] and ok_res["passed"] and ok_res["exit_code"] == 0, ok_res
    assert "DRV_PCI_EDU_IRQ_OK" in ok_res["stdout"] and "raise_irqs=1 dma_irqs=2" in ok_res["stdout"], ok_res
    assert ok_res["iommu_had_domain"] and ok_res["iommu_evt_count"] == 0, ok_res
    assert not ok_res["iommu_io_page_fault"] and not ok_res["iommu_quarantined"], ok_res
    assert not ok_res["iommu_cmd_restored"], ok_res
    assert ok_res["iommu_ram_reusable"] and ok_res["active_grants_after"] == 0, ok_res
    assert ok_res["leaked_bytes"] == 0 and ok_res["allocated_bytes"] == 0, ok_res
    st_ok = get_json(client, "/vm/iommu")
    assert st_ok["driver_msi_active_slots"] == 0 and st_ok["driver_msi_quarantined_slots"] == 0, st_ok
    print(f"PASS [{label}] Ring-3 PCI MMIO+DMA+MSI driver (4 KiB {label}): {ok_res['stdout'].strip()}", flush=True)

    # 3. Hostile Ring-3 DMA past 4 KiB IOVA boundary (0x11000) raises hardware IOMMU fault,
    #    fails trial admission even with exit_code=0, silences device, and blocks install.
    oob_start = post_json(
        client,
        "/drivers/trial",
        pci_edu_manifest("pci-edu-oob", bus, dev, func, args=["drvprobe", "pci_edu_oob"]),
    )
    oob_res = wait_driver_job(client, oob_start["id"])
    assert oob_res["ok"] and oob_res["exit_code"] == 0 and not oob_res["passed"], oob_res
    assert "DRV_PCI_EDU_OOB_ATTEMPTED" in oob_res["stdout"], oob_res
    assert oob_res["iommu_had_domain"] and oob_res["iommu_io_page_fault"], oob_res
    assert oob_res["iommu_evt_count"] >= 1 and not oob_res["iommu_cmd_restored"], oob_res
    assert oob_res["iommu_ram_reusable"] and not oob_res["iommu_quarantined"], oob_res
    assert oob_res["active_grants_after"] == 0 and oob_res["leaked_bytes"] == 0, oob_res
    install_rej = post_json(client, "/drivers/install", {"name": "pci-edu-oob"}, expected=422)
    assert not install_rej["ok"], install_rej
    print(
        f"PASS [{label}] Ring-3 4 KiB boundary OOB DMA caught by {label}: evts={oob_res['iommu_evt_count']} "
        f"cmd_restored={oob_res['iommu_cmd_restored']} install_denied=True",
        flush=True,
    )

    # 4a. Ring-3 PCI trial targeting the real host-claimed NIC (exact VID:DID 8086:100e) must fail
    #     with kernel-ownership rejection before entering Ring-3.
    nic_start = post_json(
        client,
        "/drivers/trial",
        {
            "name": "pci-nic-hijack",
            "revision": 1,
            "elf": "DRVPROBE.ELF",
            "device": {"kind": "pci", "vendor_id": 0x8086, "device_id": 0x100E},
            "capabilities": [
                {
                    "kind": "pci_mmio",
                    "bus": 0,
                    "dev": nic_dev,
                    "func": 0,
                    "bar_index": 0,
                    "max_bytes": 4096,
                    "allow_write": False,
                },
                {
                    "kind": "pci_dma",
                    "bus": 0,
                    "dev": nic_dev,
                    "func": 0,
                    "max_dma_bytes": 4096,
                    "iommu_required": True,
                },
            ],
            "dma_budget_bytes": 4096,
            "args": ["drvprobe", "pci_edu"],
        },
    )
    nic_res = wait_driver_job(client, nic_start["id"])
    assert not nic_res["passed"] and not nic_res["ok"] and nic_res["granted_ops"] == 0, nic_res
    assert "already owned by a kernel driver" in nic_res.get("error", ""), nic_res
    assert not get_json(client, "/vm/iommu")["busy"], "host-device rejection leaked IOMMU lock"
    print(
        f"PASS [{label}] Ring-3 host-claimed PCI NIC (8086:100e @ 00:{nic_dev:02x}.0) rejected before launch: {nic_res['error']}",
        flush=True,
    )

    # 4b. Ring-3 PCI trial with wrong VID:DID on edu must fail before BAR/IOMMU attach.
    mismatch_manifest = pci_edu_manifest("pci-vid-mismatch", bus, dev, func, args=["drvprobe", "pci_edu"])
    mismatch_manifest["device"]["device_id"] = 0x11E9
    mismatch_start = post_json(client, "/drivers/trial", mismatch_manifest)
    mismatch_res = wait_driver_job(client, mismatch_start["id"])
    assert not mismatch_res["passed"] and not mismatch_res["ok"] and mismatch_res["granted_ops"] == 0, mismatch_res
    assert "expected 1234:11e9" in mismatch_res.get("error", ""), mismatch_res
    assert not get_json(client, "/vm/iommu")["busy"], "VID:DID mismatch leaked IOMMU lock"
    print(f"PASS [{label}] Ring-3 PCI VID:DID mismatch rejected before launch: {mismatch_res['error']}", flush=True)

    # 5. Mid-execution cancel tears down live DriverPciIsolationGuard + DMA RAM within 100 ms.
    spin_start = post_json(
        client,
        "/drivers/trial",
        pci_edu_manifest("pci-edu-spin", bus, dev, func, args=["drvprobe", "pci_edu_spin"]),
    )
    observed_active = False
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        st = get_json(client, "/vm/iommu")
        if st.get("busy") and st.get("active_driver_bdf") == bdf_str:
            drv_live = get_json(client, "/drivers")
            assert drv_live["iommu_pci_isolatable"] and drv_live["iommu_driver_domain_active"], drv_live
            observed_active = True
            break
        time.sleep(0.02)
    assert observed_active, get_json(client, "/vm/iommu")
    # Concurrent diagnostic probe against the actively leased BDF MUST fail closed before touching HW.
    conflict = post_json(
        client,
        f"/vm/iommu/driver_probe?bus={bus}&dev={dev}&func={func}",
        expected=422,
    )
    assert not conflict["ok"] and "already reserved" in conflict.get("error", ""), conflict
    t0 = time.monotonic()
    cancel_res = post_json(client, "/drivers/cancel", {"id": spin_start["id"]})
    cancel_ms = (time.monotonic() - t0) * 1000.0
    assert cancel_res["ok"] and cancel_res["cancelled"] and cancel_res["allocated_bytes"] == 0, cancel_res
    assert cancel_ms < 100.0, f"PCI driver cancel took {cancel_ms:.2f} ms (limit 100 ms)"
    st_after = get_json(client, "/vm/iommu")
    assert st_after["ok"] and not st_after["busy"] and not st_after["quarantined"], st_after
    assert st_after["active_driver_bdf"] is None, st_after
    print(
        f"PASS [{label}] Ring-3 PCI driver cancel + RAII {label} teardown ({cancel_ms:.2f} ms, active_bdf=None)",
        flush=True,
    )

    # 6. Install the passing Ring-3 PCI edu driver (`pci-edu-drv`) for cold-reboot autostart proof.
    inst = post_json(client, "/drivers/install", {"name": "pci-edu-drv", "revision": 1})
    assert inst["ok"], inst
    drv_after = get_json(client, "/drivers")
    assert any(d["name"] == "pci-edu-drv" and d["revision"] == 1 for d in drv_after["installed"]), drv_after
    print(f"PASS [{label}] Ring-3 PCI driver installed onto persistent two-bank ESP store", flush=True)


def exercise_cold_reboot_autostart(port: int, backend: str):
    client = CranosClient("127.0.0.1", port)
    label = "AMD-Vi" if backend == "amd-vi" else "Intel VT-d"
    deadline = time.monotonic() + 20.0
    restored = None
    while time.monotonic() < deadline:
        drv = get_json(client, "/drivers")
        for item in drv.get("boot_restored", []):
            if item["name"] == "pci-edu-drv":
                restored = item
                break
        if restored is not None and not drv.get("busy", False):
            break
        time.sleep(0.1)
    assert restored is not None, get_json(client, "/drivers")
    assert restored["ok"] and restored["exit_code"] == 0 and restored["fault_vector"] is None, restored
    assert restored["active_grants_after"] == 0 and "DRV_PCI_EDU_IRQ_OK" in restored["detail"], restored
    assert "raise_irqs=1 dma_irqs=2" in restored["detail"], restored
    st = get_json(client, "/vm/iommu")
    assert st["ok"] and st["backend"] == backend, st
    assert not st["busy"] and not st["quarantined"] and st["active_driver_bdf"] is None, st
    assert st["driver_msi_active_slots"] == 0 and st["driver_msi_quarantined_slots"] == 0, st
    print(
        f"PASS [{label}] cold-reboot autostart of persisted Ring-3 PCI DMA+MSI driver without LLM: "
        f"{restored['detail']}",
        flush=True,
    )

    # End-of-boot active-DMA cancel proof: cancelling a Ring-3 driver AFTER it issues MMIO DMA
    # writes on a legacy non-PCIe device (no hardware Transactions Pending) MUST quarantine IOMMU,
    # the PCI function, and its allocated MSI vector slot until reboot.
    pci_list = get_json(client, "/vm/iommu")
    assert not pci_list["quarantined"] and not pci_list["busy"], pci_list
    probe_res = post_json(client, "/vm/iommu/driver_probe", expected=200)
    assert probe_res["ok"] and probe_res["iommu_backend"] == backend, probe_res
    bus, dev, func = parse_bdf(probe_res["bdf"])
    edu_bdf = f"{bus:02x}:{dev:02x}.{func}"
    dma_spin = post_json(
        client,
        "/drivers/trial",
        pci_edu_manifest(
            "pci-edu-dma-spin", bus, dev, func, args=["drvprobe", "pci_edu_dma_spin"], dma=True, irq=True
        ),
    )
    active = False
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        st_live = get_json(client, "/vm/iommu")
        if st_live.get("busy") and st_live.get("active_driver_bdf") == edu_bdf:
            assert st_live["driver_msi_active_slots"] == 1, st_live
            active = True
            break
        time.sleep(0.02)
    assert active, get_json(client, "/vm/iommu")
    # Give Ring-3 at least one slice to program MMIO DMA writes before cancelling mid-transfer.
    time.sleep(0.08)
    cancel_q = post_json(client, "/drivers/cancel", {"id": dma_spin["id"]})
    assert cancel_q["ok"] and cancel_q["cancelled"] and cancel_q["allocated_bytes"] == 0, cancel_q
    st_q = get_json(client, "/vm/iommu")
    assert st_q["quarantined"] and st_q["busy"] and st_q["active_driver_bdf"] is None, st_q
    assert st_q["driver_msi_active_slots"] == 0 and st_q["driver_msi_quarantined_slots"] == 1, st_q
    # Subsequent diagnostic probe, PCI DMA trial, and even read-only PCI MMIO trial MUST fail closed.
    probe_rej = post_json(
        client,
        f"/vm/iommu/driver_probe?bus={bus}&dev={dev}&func={func}",
        expected=422,
    )
    assert not probe_rej["ok"] and "quarantined" in probe_rej.get("error", ""), probe_rej
    dma_rej = post_json(
        client,
        "/drivers/trial",
        pci_edu_manifest("pci-after-quarantine", bus, dev, func, args=["drvprobe", "pci_edu"]),
        expected=422,
    )
    assert not dma_rej["ok"] and "IommuRequiredForDma" in dma_rej.get("error", ""), dma_rej
    ro_after = post_json(
        client,
        "/drivers/trial",
        pci_edu_manifest("pci-ro-after-q", bus, dev, func, args=["drvprobe", "pci_edu_ro"], ro=True),
    )
    ro_after_res = wait_driver_job(client, ro_after["id"])
    assert not ro_after_res["ok"] and not ro_after_res["passed"], ro_after_res
    assert "quarantined" in (ro_after_res.get("error") or ""), ro_after_res
    print(
        f"PASS [{label}] active-DMA cancellation quarantined legacy non-PCIe domain & blocked reuse",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--efi", required=True, type=Path)
    parser.add_argument("--driver", type=Path, default=None)
    args = parser.parse_args()
    extra_esp = [("DRVPROBE.ELF", str(args.driver))] if args.driver is not None else None
    has_driver = args.driver is not None
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)

        # Boots 1–2: AMD-Vi 4 KiB isolation + MSI + cold-reboot autostart + quarantine.
        amd_image = tmp / "amd.img"
        build_image(
            str(args.efi),
            str(amd_image),
            None,
            extra_esp_files=extra_esp,
            net_cfg=NETWORK,
        )
        amd_devices = (
            "-device",
            amd_iommu_device_arg(),
            "-device",
            "edu,dma_mask=0xffffffffffffffff",
        )
        amd_dir = tmp / "amd"
        amd_dir.mkdir()
        probe(
            amd_dir,
            amd_image,
            extra_devices=amd_devices,
            exercise=lambda port: exercise_iommu_driver_isolation(port, "amd-vi", has_driver),
        )
        if has_driver:
            amd_reboot_dir = tmp / "amd_reboot"
            amd_reboot_dir.mkdir()
            probe(
                amd_reboot_dir,
                amd_image,
                extra_devices=amd_devices,
                exercise=lambda port: exercise_cold_reboot_autostart(port, "amd-vi"),
            )

        # Boots 3–4: Intel VT-d 4 KiB isolation + MSI + cold-reboot autostart + quarantine.
        vtd_image = tmp / "vtd.img"
        build_image(
            str(args.efi),
            str(vtd_image),
            None,
            extra_esp_files=extra_esp,
            net_cfg=NETWORK,
        )
        vtd_devices = (
            "-device",
            "intel-iommu,intremap=off",
            "-device",
            "edu,dma_mask=0xffffffffffffffff",
        )
        intel_dir = tmp / "intel"
        intel_dir.mkdir()
        probe(
            intel_dir,
            vtd_image,
            extra_devices=vtd_devices,
            exercise=lambda port: exercise_iommu_driver_isolation(port, "intel-vtd", has_driver),
        )
        if has_driver:
            intel_reboot_dir = tmp / "intel_reboot"
            intel_reboot_dir.mkdir()
            probe(
                intel_reboot_dir,
                vtd_image,
                extra_devices=vtd_devices,
                exercise=lambda port: exercise_cold_reboot_autostart(port, "intel-vtd"),
            )
