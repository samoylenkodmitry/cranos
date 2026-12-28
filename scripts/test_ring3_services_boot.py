#!/usr/bin/env python3
"""Live QEMU/KVM gate verifying Ring-3 isolation for HTTP, Xapian, and Qwen + bounded chunked GPU submissions."""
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

    # 1. Verify live production HTTP requests ALREADY parsed in a persistent Ring-3 (CPL=3)
    #    HTTP daemon with 0 user-process page allocations (`ring3_allocated_bytes == 0`).
    health0 = get_json("/health")
    assert health0.get("status") == "ok", health0
    st0 = get_json("/services/ring3/status")
    assert st0["ok"] is True and st0["ring3_ready"] is True, st0
    assert st0["ring3_allocated_bytes"] == 0, st0
    assert st0["core_service_allocated_bytes"] > 0, st0
    assert st0["services"]["http"]["requests_served"] >= 2, st0
    assert st0["services"]["http"]["cpl_verified"] is True, st0
    assert st0["services"]["http"]["leaked_bytes_total"] == 0, st0

    # 2. Start all 3 persistent Ring-3 services simultaneously and verify 3 distinct non-zero
    #    hardware CR3 PML4 page tables, all distinct from kernel CR3.
    code, started = post_json("/services/ring3/start", {})
    assert code == 200 and started["ok"] is True, (code, started)
    assert started["persistent"] is True, started
    assert started["distinct_cr3s"] is True, started
    assert started["ring3_allocated_bytes"] == 0, started
    assert started["core_service_allocated_bytes"] > 0, started
    cr3s = {
        started["kernel_cr3"],
        started["http"]["cr3"],
        started["xapian"]["cr3"],
        started["qwen"]["cr3"],
    }
    assert len(cr3s) == 4, started

    # 3. Functional CPL=3 checks + security denials for HTTP service.
    code, hp = post_json(
        "/services/ring3/http/test",
        {"raw": "GET /models/list?limit=4&q=a..b HTTP/1.1\r\nHost: cranos\r\n\r\n"},
    )
    assert code == 200 and hp["ok"] is True and hp["status"] == 0, (code, hp)
    assert hp["cpl"] == 3 and hp["fnv_matches"] is True, hp
    assert hp["path_base"] == "/models/list" and hp["has_query"] is True, hp
    assert hp["traversal_rejected"] is False and hp["leaked_bytes"] == 0, hp

    # Path traversal in path_base must be rejected inside Ring 3 (-EACCES).
    code, htrav = post_json(
        "/services/ring3/http/test",
        {"raw": "GET /../../etc/passwd HTTP/1.1\r\nHost: cranos\r\n\r\n"},
    )
    assert code == 200 and htrav["cpl"] == 3 and htrav["traversal_rejected"] is True, (code, htrav)
    assert htrav["status"] < 0, htrav

    # Oversized HTTP header and unauthorized hardware DRV_OP must be denied fail-closed.
    code, hover = post_json("/services/ring3/http/test", {"fault": "oversized"})
    assert code == 200 and hover["oversized_rejected"] is True, (code, hover)
    code, hdrv = post_json("/services/ring3/http/test", {"fault": "forbidden_drv"})
    assert code == 200 and hdrv["cpl"] == 3 and hdrv["probe_denied"] is True, (code, hdrv)

    # 4. Functional CPL=3 checks + read-only containment for Xapian service.
    code, xp = post_json("/services/ring3/xapian/query", {"query": "Rust Ring3 Isolation", "limit": 3})
    assert code == 200 and xp["ok"] is True and xp["cpl"] == 3, (code, xp)
    assert xp["token_count"] == 3 and xp["docs_scanned"] == 6, xp
    assert len(xp["hits"]) == 3, xp
    assert xp["hits"][0]["doc_id"] == 102, xp  # Matches all 3 tokens + prefix bonus on Rust
    assert xp["hits"][0]["score"] > xp["hits"][1]["score"], xp
    assert xp["leaked_bytes"] == 0 and xp["active_grants_after"] == 0, xp

    code, xover = post_json("/services/ring3/xapian/query", {"fault": "oversized"})
    assert code == 200 and xover["oversized_rejected"] is True, (code, xover)
    code, xro = post_json("/services/ring3/xapian/query", {"fault": "readonly_write"})
    assert code == 200 and xro["cpl"] == 3 and xro["probe_denied"] is True, (code, xro)

    # 5. Functional CPL=3 Qwen inference orchestration + bounded chunked GPU submissions.
    code, qok = post_json(
        "/services/ring3/qwen/dispatch",
        {
            "total_work_units": 24,
            "max_chunk_units": 8,
            "deadline_us": 8000,
            "us_per_unit": 2000,
            "compositor_active": True,
            "chunked": True,
        },
    )
    assert code == 200 and qok["ok"] is True and qok["cpl"] == 3, (code, qok)
    assert qok["effective_chunk_units"] == 4, qok
    assert qok["planned_chunks"] == 6 and qok["chunks_executed"] == 6, qok
    assert qok["max_observed_chunk"] <= 4, qok
    assert qok["compositor_yields"] == 5, qok
    assert qok["sample_cpl"] == 3 and qok["sampled_token_id"] == 7 and qok["sampled_logit"] == 7425, qok
    assert qok["active_jobs"] == 0 and qok["active_inflight_chunks"] == 0, qok

    # Unchunked, oversized, rogue Ring-3 oversized plan, and forbidden PCI MMIO must fail closed.
    code, qunch = post_json("/services/ring3/qwen/dispatch", {"chunked": False, "total_work_units": 16})
    assert code == 200 and qunch["unchunked_rejected"] is True and qunch["active_jobs"] == 0, (code, qunch)
    code, qover = post_json("/services/ring3/qwen/dispatch", {"fault": "oversized", "total_work_units": 10000})
    assert code == 200 and qover["oversized_rejected"] is True and qover["active_jobs"] == 0, (code, qover)
    code, qrogue = post_json("/services/ring3/qwen/dispatch", {"fault": "rogue_unchunked"})
    assert code == 200 and qrogue["cpl"] == 3 and qrogue["rogue_unchunked_rejected"] is True, (code, qrogue)
    code, qmmio = post_json("/services/ring3/qwen/dispatch", {"fault": "forbidden_mmio"})
    assert code == 200 and qmmio["cpl"] == 3 and qmmio["probe_denied"] is True, (code, qmmio)

    # Mid-job cancellation must revoke remaining chunks cleanly with 0 active jobs/inflight chunks.
    code, qcan = post_json(
        "/services/ring3/qwen/dispatch",
        {
            "total_work_units": 24,
            "max_chunk_units": 8,
            "deadline_us": 8000,
            "us_per_unit": 2000,
            "compositor_active": True,
            "cancel_after_chunks": 2,
        },
    )
    assert code == 200 and qcan["cancelled"] is True and qcan["chunks_revoked"] >= 4, (code, qcan)
    assert qcan["active_jobs"] == 0 and qcan["active_inflight_chunks"] == 0, qcan

    # 6. Inject real hardware faults (#PF=14, #UD=6, #GP=13 via cli, LAPIC timeout=0x40) into ALL
    #    THREE Ring-3 services; prove clean Ring-3 trap, 0 leaks, automatic restart, live desktop,
    #    and clean subsequent request handling on the restarted instance!
    fault_matrix = [("pf", 14), ("ud", 6), ("gp", 13), ("timeout", 0x40)]
    endpoints = [
        ("http", "/services/ring3/http/test", {"raw": "GET /health HTTP/1.1\r\nHost: cranos\r\n\r\n"}),
        ("xapian", "/services/ring3/xapian/query", {"query": "xapian glass", "limit": 2}),
        ("qwen", "/services/ring3/qwen/dispatch", {"total_work_units": 8, "max_chunk_units": 4, "deadline_us": 8000, "us_per_unit": 2000}),
    ]
    for svc_name, path, healthy_req in endpoints:
        for fault_tag, expected_vec in fault_matrix:
            code, fres = post_json(path, {"fault": fault_tag})
            assert code == 200 and fres["fault_trapped"] is True, (svc_name, fault_tag, code, fres)
            assert fres["fault_vector"] == expected_vec, (svc_name, fault_tag, fres)
            assert fres["restarted"] is True, (svc_name, fault_tag, fres)
            assert fres["new_instance_id"] > fres["old_instance_id"], (svc_name, fault_tag, fres)
            assert fres["leaked_bytes"] == 0 and fres["active_grants_after"] == 0, (svc_name, fault_tag, fres)
            if svc_name == "qwen":
                assert fres["gpu_chunks_revoked"] >= 1, (svc_name, fault_tag, fres)
            # Confirm restarted service immediately handles a fresh healthy request in CPL=3.
            code, hok = post_json(path, healthy_req)
            assert code == 200 and hok["ok"] is True and hok["cpl"] == 3, (svc_name, fault_tag, code, hok)
            assert hok["instance_id"] == fres["new_instance_id"], (svc_name, fault_tag, hok, fres)

    # Confirm desktop + kernel remained alive throughout all 12 injected Ring-3 hardware faults.
    code, _ = client.post_json("/input", {"type": "mouse", "action": "move", "x": 420, "y": 300})
    assert code == 200, code
    health1 = get_json("/health")
    assert health1.get("status") == "ok", health1

    # Inspect aggregate status while persistent services are still live.
    st_live = get_json("/services/ring3/status")
    assert st_live["distinct_cr3s"] is True, st_live
    for name in ("http", "xapian", "qwen"):
        s = st_live["services"][name]
        assert s["cpl_verified"] is True, (name, s)
        assert s["faults_trapped"] >= 3 and s["timeouts_trapped"] >= 1, (name, s)
        assert s["restarts_completed"] >= 4, (name, s)
        assert s["leaked_bytes_total"] == 0 and s["active_grants_after"] == 0, (name, s)
    g = st_live["gpu_chunk_submitter"]
    assert g["chunks_completed"] >= 14 and g["compositor_yields"] >= 9, g
    assert g["unchunked_rejected"] >= 1 and g["oversized_rejected"] >= 2, g
    assert g["chunks_revoked"] >= 5 and g["active_jobs"] == 0 and g["active_inflight_chunks"] == 0, g

    # 7. Stop persistent services and prove 0 leaked bytes + exact 0 resident core/user allocations.
    code, stopped = post_json("/services/ring3/stop", {})
    assert code == 200 and stopped["ok"] is True and stopped["persistent"] is False, (code, stopped)
    assert stopped["leaked_bytes"] == 0 and stopped["active_grants_after"] == 0, stopped
    assert stopped["ring3_allocated_bytes"] == 0 and stopped["core_service_allocated_bytes"] == 0, stopped

    st_end = get_json("/services/ring3/status")
    assert st_end["ring3_allocated_bytes"] == 0 and st_end["core_service_allocated_bytes"] == 0, st_end
    print(
        f"PASS Ring-3 core services gate: http_reqs={st_end['services']['http']['requests_served']} "
        f"xapian_reqs={st_end['services']['xapian']['requests_served']} "
        f"qwen_reqs={st_end['services']['qwen']['requests_served']} "
        f"faults_recovered=12 gpu_chunks={g['chunks_completed']} yields={g['compositor_yields']} "
        f"revoked={g['chunks_revoked']} leaked=0 user_alloc={st_end['ring3_allocated_bytes']} "
        f"core_alloc={st_end['core_service_allocated_bytes']}",
        flush=True,
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--efi", required=True, type=Path)
    args = p.parse_args()
    with tempfile.TemporaryDirectory(prefix="cranos-ring3-services-") as d:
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
