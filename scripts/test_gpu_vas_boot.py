#!/usr/bin/env python3
"""Live QEMU/KVM UEFI proof for per-client GPU Virtual Address Spaces (#2).

Verifies live inside bare-metal CranOS:
  1. Clean baseline on `GET /gpu/vas/status`, `GET /gpu/vas/clients`, and `GET /gpu/faults/status`.
  2. `POST /gpu/vas/selftest`: real per-client 5-level Turing `MMU VER2` page-table isolation
     (identical GPU VAs across Client A and Client B resolve to disjoint physical VRAM frames
     across 4 KiB, 64 KiB, and 2 MiB pages), explicit revocable RO surface export/import,
     600 adversarial cross-client / RO-write / privileged-exec / stale-generation / guard-gap
     denials + per-client quota & writable physical alias enforcement, single-client MMU fault
     quarantine preserving 2 healthy sibling clients, and 100-client stress cycle with 0 leaks.
  3. `POST /gpu/faults/selftest`: integrated `GpuFaultController` + `GpuVasManager` Xid 31
     two-phase TLB quarantine, watchdog preemption, 3-strike quarantine, and sibling preservation.
  4. Post-run `GET /gpu/vas/clients` and `GET /gpu/vas/status` confirming 0 leaked tables/leases.
"""
import argparse
import json
from pathlib import Path
import tempfile

from cranos_ctl import CranosClient
from make_usb_image import build_image
from test_task_boot import probe

NETWORK = "ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3"


def get_json(client: CranosClient, route: str) -> dict:
    body, _headers = client.get(route)
    return json.loads(body)


def post_json(client: CranosClient, route: str, payload: dict) -> dict:
    code, body = client.post_json(route, payload, timeout=60)
    assert code == 200, (route, code, body)
    return json.loads(body)


def exercise(port: int):
    client = CranosClient("127.0.0.1", port)

    # [1/4] Clean baseline on /gpu/vas/status, /gpu/vas/clients, and /gpu/faults/status.
    vas_base = get_json(client, "/gpu/vas/status")
    assert vas_base["ok"] and vas_base["turing_va_bits"] == 49, vas_base
    assert vas_base["active_vases"] == 0 and vas_base["pending_tlb_tickets"] == 0, vas_base
    assert vas_base["total_quarantined_phys_leases"] == 0, vas_base

    dom_base = get_json(client, "/gpu/vas/clients")
    assert dom_base["ok"] and dom_base["active_clients"] == 0, dom_base
    assert dom_base["active_vases"] == 0 and dom_base["active_channels"] == 0, dom_base
    assert dom_base["allocated_table_pages"] == 0, dom_base
    assert dom_base["free_table_pages"] == dom_base["table_pool_capacity_pages"], dom_base

    fault_base = get_json(client, "/gpu/faults/status")
    assert fault_base["ok"], fault_base
    print(
        f"[1/4] PASS baseline clean (va_bits={vas_base['turing_va_bits']}, "
        f"table_pool={dom_base['table_pool_capacity_pages']} pages, active_clients=0)",
        flush=True,
    )

    # [2/4] Live bare-metal per-client 5-level Turing GMMU VAS isolation & 100-client stress test.
    vas_st = post_json(client, "/gpu/vas/selftest", {})
    assert vas_st["ok"] is True, vas_st
    assert vas_st["identical_va_disjoint_walks"] is True, vas_st
    assert vas_st["page_sizes_verified"] == 3, vas_st
    assert vas_st["adversarial_denied"] == 600, vas_st
    assert vas_st["ro_export_revoked"] is True, vas_st
    assert vas_st["fault_siblings_preserved"] == 2, vas_st
    assert vas_st["stress_clients"] == 100, vas_st
    assert vas_st["leaked_table_pages"] == 0 and vas_st["leaked_pages"] == 0, vas_st
    assert vas_st["active_clients_after"] == 0 and vas_st["active_vases_after"] == 0, vas_st
    assert vas_st["allocated_table_pages_after"] == 0, vas_st
    assert vas_st["quarantined_leases_after"] == 0, vas_st
    assert vas_st["gmmu_walks_ok"] >= 200 and vas_st["tlb_flushes"] >= 100, vas_st
    assert vas_st["cross_client_denials"] >= 200 and vas_st["quota_denials"] >= 1, vas_st
    print(
        f"[2/4] PASS /gpu/vas/selftest (4K+64K+2M disjoint PDB walks, "
        f"adversarial_denied={vas_st['adversarial_denied']}, siblings={vas_st['fault_siblings_preserved']}, "
        f"stress={vas_st['stress_clients']} clients, tlb_flushes={vas_st['tlb_flushes']}, leaks=0)",
        flush=True,
    )

    # [3/4] Live bare-metal integrated GpuFaultController + GpuVasManager Xid 31 / watchdog / quarantine test.
    fault_st = post_json(client, "/gpu/faults/selftest", {})
    assert fault_st["ok"] is True, fault_st
    print(f"[3/4] PASS /gpu/faults/selftest ({fault_st})", flush=True)

    # [4/4] Post-test kernel VAS state remains 100% leak-free.
    dom_after = get_json(client, "/gpu/vas/clients")
    vas_after = get_json(client, "/gpu/vas/status")
    assert dom_after["active_clients"] == 0 and dom_after["allocated_table_pages"] == 0, dom_after
    assert dom_after["active_mappings"] == 0 and dom_after["quarantined_phys_leases"] == 0, dom_after
    assert vas_after["active_vases"] == 0 and vas_after["pending_tlb_tickets"] == 0, vas_after
    print(
        "[4/4] PASS zero-leak global kernel GPU VAS state verified "
        "(active_clients=0, allocated_table_pages=0, quarantined_leases=0)",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--efi", required=True, type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        image = tmp / "esp.img"
        build_image(str(args.efi), str(image), None, net_cfg=NETWORK)
        probe(tmp, image, virtual_clock=True, exercise=exercise)


if __name__ == "__main__":
    main()
