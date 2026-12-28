#!/usr/bin/env python3
"""Live QEMU/KVM gate verifying the isolated Ring-3 VMM service (boot params, VirtIO-MMIO v2,
4-level/5-level LA57 GVA walking, window surface/event transport, security denials, and hardware
fault recovery with zero leaked pages)."""
import argparse
import json
from pathlib import Path
import tempfile

from cranos_ctl import CranosClient
from make_usb_image import build_image
from test_task_boot import probe


def exercise(port):
    client = CranosClient("127.0.0.1", port)

    def get_json(path):
        raw, _ = client.get(path)
        return json.loads(raw.decode())

    def post_json(path, body):
        code, text = client.post_json(path, body)
        return code, json.loads(text)

    # 1. Confirm kernel health and initial Ring-3 VMM boundary contract.
    health0 = get_json("/health")
    assert health0.get("status") == "ok", health0
    st0 = get_json("/vmm/ring3/status")
    assert st0["ok"] is True and st0["ring3_ready"] is True, st0
    assert st0["ring3_allocated_bytes"] == 0, st0
    assert st0["ring0_retained"] == [
        "vmcb_vmrun",
        "nested_page_tables",
        "asids",
        "interrupt_injection",
        "iommu_domains",
    ], st0
    assert st0["ring3_moved"] == [
        "boot_params",
        "virtio_devices",
        "gva_page_table_walk",
        "window_surface_transport",
    ], st0
    core_alloc_before = st0["core_service_allocated_bytes"]

    # 2. Execute full Ring-3 VMM suite across all 4 moved subsystems in genuine CPL=3.
    code, v0 = post_json("/vmm/ring3/verify", {})
    assert code == 200 and v0["ok"] is True and v0["cpl"] == 3, (code, v0)
    assert v0["distinct_cr3"] is True and v0["vmm_cr3"] != v0["kernel_cr3"], v0
    assert v0["boot_params_ok"] is True and v0["usable_ram_bytes"] > (4 << 30) - (1 << 20), v0
    assert v0["virtio_ok"] is True and v0["virtio_notifies"] == 1, v0
    assert v0["virtq_readable_bytes"] == 16 and v0["virtq_writable_bytes"] == 4097, v0
    assert v0["gva_walk_ok"] is True, v0
    assert v0["gva_4k_gpa"] == "0x0000000000550345", v0
    assert v0["gva_la57_gpa"] == "0x0000000000770777", v0
    assert v0["window_transport_ok"] is True, v0
    assert v0["window_page_count"] == 901 and v0["window_total_bytes"] == 3_686_400, v0
    assert v0["window_events_dropped"] >= 1, v0
    assert v0["leaked_bytes"] == 0 and v0["active_grants_after"] == 0, v0
    assert v0["ring3_allocated_bytes"] == 0, v0
    assert v0["core_service_allocated_bytes"] > core_alloc_before, v0

    # 3. Verify fail-closed security boundary probes (oversized, forbidden PCI MMIO, RO write).
    code, over = post_json("/vmm/ring3/verify", {"fault": "oversized"})
    assert code == 200 and over["oversized_rejected"] is True and over["leaked_bytes"] == 0, (code, over)

    code, mmio = post_json("/vmm/ring3/verify", {"fault": "forbidden_mmio"})
    assert code == 200 and mmio["cpl"] == 3 and mmio["probe_denied"] is True, (code, mmio)
    assert mmio["status"] == -13 and mmio["leaked_bytes"] == 0, mmio

    code, ro = post_json("/vmm/ring3/verify", {"fault": "readonly_write"})
    assert code == 200 and ro["cpl"] == 3 and ro["probe_denied"] is True, (code, ro)
    assert ro["status"] == -13 and ro["leaked_bytes"] == 0, ro

    # 4. Inject genuine hardware faults (#PF=14, #UD=6, #GP=13 via cli, LAPIC timeout=0x40);
    #    prove clean Ring-3 containment, 0 leaked pages, fresh restarted CR3/instance, and
    #    immediate full-suite recovery after every fault.
    for fault_tag, expected_vec in [("pf", 14), ("ud", 6), ("gp", 13), ("timeout", 0x40)]:
        code, fres = post_json("/vmm/ring3/verify", {"fault": fault_tag})
        assert code == 200 and fres["fault_trapped"] is True, (fault_tag, code, fres)
        assert fres["fault_vector"] == expected_vec, (fault_tag, fres)
        assert fres["restarted"] is True, (fault_tag, fres)
        assert fres["new_instance_id"] > fres["old_instance_id"], (fault_tag, fres)
        assert fres["leaked_bytes"] == 0 and fres["active_grants_after"] == 0, (fault_tag, fres)

        code, rec = post_json("/vmm/ring3/verify", {})
        assert code == 200 and rec["ok"] is True and rec["cpl"] == 3, (fault_tag, code, rec)
        assert rec["instance_id"] == fres["new_instance_id"], (fault_tag, rec, fres)
        assert rec["distinct_cr3"] is True and rec["leaked_bytes"] == 0, (fault_tag, rec)

    # Confirm desktop + kernel stayed responsive through all 4 injected Ring-3 VMM faults.
    code, _ = client.post_json("/input", {"type": "mouse", "action": "move", "x": 320, "y": 240})
    assert code == 200, code
    health1 = get_json("/health")
    assert health1.get("status") == "ok", health1

    # 5. Verify aggregate telemetry while persistent Ring-3 VMM is live.
    st_live = get_json("/vmm/ring3/status")
    assert st_live["distinct_cr3"] is True and st_live["cpl_verified"] is True, st_live
    assert st_live["boot_params_calls"] >= 15, st_live
    assert st_live["virtio_calls"] >= 100, st_live
    assert st_live["gva_walk_calls"] >= 40, st_live
    assert st_live["window_transport_calls"] >= 350, st_live
    assert st_live["faults_trapped"] >= 3 and st_live["timeouts_trapped"] >= 1, st_live
    assert st_live["restarts_completed"] >= 4, st_live
    assert st_live["oversized_rejected"] >= 1 and st_live["unauthorized_denied"] >= 2, st_live
    assert st_live["leaked_bytes_total"] == 0 and st_live["active_grants_after"] == 0, st_live
    assert st_live["ring3_allocated_bytes"] == 0, st_live

    # 6. Stop persistent Ring-3 VMM and confirm exact 0 leaked bytes back to baseline CoreService RAM.
    code, stopped = post_json("/vmm/ring3/stop", {})
    assert code == 200 and stopped["ok"] is True and stopped["persistent"] is False, (code, stopped)
    assert stopped["vmm_bytes"] == 0 and stopped["leaked_bytes"] == 0, stopped
    assert stopped["active_grants_after"] == 0 and stopped["ring3_allocated_bytes"] == 0, stopped
    assert stopped["core_service_allocated_bytes"] == core_alloc_before, (
        stopped,
        core_alloc_before,
    )

    print(
        f"PASS Ring-3 VMM gate: reqs={st_live['requests_served']} "
        f"boot_params={st_live['boot_params_calls']} virtio={st_live['virtio_calls']} "
        f"gva_walks={st_live['gva_walk_calls']} window={st_live['window_transport_calls']} "
        f"faults_recovered=4 leaked=0 user_alloc={stopped['ring3_allocated_bytes']} "
        f"core_alloc_delta={stopped['core_service_allocated_bytes'] - core_alloc_before}",
        flush=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--efi", required=True, type=Path)
    args = p.parse_args()
    with tempfile.TemporaryDirectory(prefix="cranos-ring3-vmm-") as d:
        tmp = Path(d)
        image = tmp / "esp.img"
        build_image(
            str(args.efi),
            str(image),
            None,
            net_cfg="ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3",
        )
        probe(tmp, image, exercise=exercise)


if __name__ == "__main__":
    main()
