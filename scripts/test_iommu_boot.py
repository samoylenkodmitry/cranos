#!/usr/bin/env python3
"""Verify bare-metal AMD-Vi 4 KiB per-driver DMA isolation and Intel VT-d DMAR discovery under QEMU/KVM.

Boot 1 (`-device amd-iommu,intremap=off -device edu`):
- Proves ACPI IVRS + AMD-Vi MMIO discovery and `GET /drivers` `iommu_hw_present=true`.
- Proves boot-critical/host PCI devices (NVMe, host bridge, IOMMU) are rejected before domain attach.
- Proves real PCI Bus-Master DMA on QEMU `edu` (`1234:11e8`) succeeds through 4 KiB AMD-Vi IOVA
  translation (`DRIVER_PCI_DOMID=2`, `IOVA=0x10000`) with zero faults.
- Proves unauthorized Bus-Master DMA from `edu` to an unmapped host physical canary page is
  hardware-blocked (canary intact) and raises a real AMD-Vi `IO_PAGE_FAULT` event (`evt_count >= 1`).
- Proves clean teardown leaves the offending device silenced (`cmd_restored=false`), does not
  quarantine AMD-Vi, and supports repeatable re-attachment.

Boot 2 (`-device intel-iommu,intremap=off`):
- Proves ACPI DMAR parsing and live Intel VT-d DRHD MMIO capability/status register discovery.
"""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile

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


def post_json(client: CranosClient, route: str, expected: int = 200):
    code, body = client.post_json(route, {}, timeout=60)
    assert code == expected, (route, code, body)
    return json.loads(body)


def exercise_amd_vi_driver_isolation(port: int):
    client = CranosClient("127.0.0.1", port)
    status = get_json(client, "/vm/iommu")
    assert status["ok"] and status["backend"] == "amd-vi", status
    assert status["amd_vi_present"] and not status["quarantined"] and not status["busy"], status
    assert status["ivrs_len"] >= 72, status

    drv = get_json(client, "/drivers")
    assert drv["ok"] and drv["iommu_hw_present"] and not drv["iommu_driver_domain_active"], drv

    # Boot-critical / host infrastructure PCI devices and malformed queries must be rejected fail-closed.
    for label, bdf_query, expect_msg in [
        ("malformed-partial", "bus=0&dev=4", "expected bus"),
        ("malformed-range", "bus=0&dev=32&func=0", "expected bus"),
        ("host-bridge", "bus=0&dev=0&func=0", "refusing driver PCI isolation"),
        ("nvme-storage", "bus=0&dev=2&func=0", "refusing driver PCI isolation"),
        ("iommu-ctrl", "bus=0&dev=3&func=0", "refusing driver PCI isolation"),
        ("active-nic", "bus=0&dev=5&func=0", "already owned by a kernel driver"),
    ]:
        rej = post_json(client, f"/vm/iommu/driver_probe?{bdf_query}", expected=422)
        assert not rej["ok"] and expect_msg in rej.get("error", ""), (label, rej)

    # Live hardware 4 KiB AMD-Vi isolation proof on QEMU `edu` (1234:11e8), repeated twice to prove
    # clean domain release and zero state corruption.
    for run in (1, 2):
        res = post_json(client, "/vm/iommu/driver_probe", expected=200)
        assert res["ok"], (run, res)
        assert res["id"] == "1234:11e8" and res["liveness_ok"], (run, res)
        assert res["domid"] == 2 and res["iova_base"] == "0x10000", (run, res)
        assert res["dma_to_dev_ok"] and res["dma_from_dev_ok"], (run, res)
        assert res["mapped_dma_ok"] and res["evts_after_mapped"] == 0, (run, res)
        assert res["oob_dma_idle"] and res["canary_intact"], (run, res)
        assert res["oob_fault_logged"] and res["evt_count"] >= 1 and res["first_evt"] is not None, (run, res)
        bus_s, rest = res["bdf"].split(":")
        dev_s, func_s = rest.split(".")
        expected_devid = (int(bus_s, 16) << 8) | (int(dev_s, 16) << 3) | int(func_s, 16)
        assert (int(res["first_evt"][0], 16) & 0xFFFF) == expected_devid, (run, expected_devid, res)
        assert ((int(res["first_evt"][1], 16) >> 28) & 0xF) == 0x2, (run, res)
        assert res["attach_wait_ok"] and res["detach_wait_ok"] and res["quiesce_ok"], (run, res)
        assert not res["cmd_restored"] and res["ram_reusable"] and not res["quarantined"], (run, res)
        print(
            f"PASS AMD-Vi 4 KiB driver DMA isolation run #{run}: bdf={res['bdf']} domid={res['domid']} "
            f"mapped_ok={res['mapped_dma_ok']} canary_intact={res['canary_intact']} "
            f"oob_evts={res['evt_count']} first_evt={res['first_evt']}",
            flush=True,
        )

    after = get_json(client, "/vm/iommu")
    assert after["ok"] and not after["busy"] and not after["quarantined"], after
    assert after["active_driver_bdf"] is None, after


def exercise_intel_vtd_discovery(port: int):
    client = CranosClient("127.0.0.1", port)
    status = get_json(client, "/vm/iommu")
    assert status["ok"] and status["backend"] == "intel-vtd", status
    assert status["intel_vtd_present"] and not status["amd_vi_present"], status
    vtd = status["intel_vtd"]
    assert vtd is not None and vtd["dmar_len"] >= 64 and vtd["host_addr_width"] >= 39, status
    assert len(vtd["units"]) >= 1, status
    u0 = vtd["units"][0]
    assert (u0["include_pci_all"] or len(u0["scopes"]) > 0) and u0["ndoms"] >= 16 and u0["mgaw"] >= 39 and u0["qi_sup"], u0

    drv = get_json(client, "/drivers")
    assert drv["ok"] and drv["iommu_hw_present"] and not drv["iommu_driver_domain_active"], drv
    print(
        f"PASS Intel VT-d DMAR discovery: dmar={vtd['dmar_len']}B haw={vtd['host_addr_width']} "
        f"units={len(vtd['units'])} base={u0['register_base']} ver={u0['ver']} "
        f"ndoms={u0['ndoms']} mgaw={u0['mgaw']} qi={u0['qi_sup']}",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--efi", required=True, type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        image = tmp / "iommu.img"
        build_image(str(args.efi), str(image), None, net_cfg=NETWORK)

        amd_dir = tmp / "amd"
        amd_dir.mkdir()
        probe(
            amd_dir,
            image,
            extra_devices=(
                "-device",
                amd_iommu_device_arg(),
                "-device",
                "edu,dma_mask=0xffffffffffffffff",
            ),
            exercise=exercise_amd_vi_driver_isolation,
        )

        intel_dir = tmp / "intel"
        intel_dir.mkdir()
        probe(
            intel_dir,
            image,
            extra_devices=("-device", "intel-iommu,intremap=off"),
            exercise=exercise_intel_vtd_discovery,
        )
