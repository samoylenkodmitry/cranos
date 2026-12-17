#!/usr/bin/env python3
"""Verify Track F Stage 1 headless Ring-3 worker ABI, isolation, cancellation, and zero leaks."""
import argparse
import json
from pathlib import Path
import tempfile
import time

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


def wait_worker(client: CranosClient, job_id: int, timeout_s: float = 30.0, expect_ok: bool = True):
    deadline = time.monotonic() + timeout_s
    while True:
        st = get_json(client, f"/worker/status?id={job_id}")
        if not st.get("running"):
            if expect_ok:
                assert st.get("ok"), st
            return st
        assert st.get("ok"), st
        assert time.monotonic() < deadline, f"worker {job_id} timed out: {st}"
        time.sleep(0.01)


def wait_allocated(client: CranosClient, job_id: int, timeout_s: float = 10.0):
    deadline = time.monotonic() + timeout_s
    while True:
        st = get_json(client, f"/worker/status?id={job_id}")
        assert st.get("ok") and st.get("running"), st
        if st.get("allocated_bytes", 0) > 0:
            return st
        assert time.monotonic() < deadline, f"worker {job_id} never mapped pages: {st}"
        time.sleep(0.002)


def exercise(port: int, cancel_rounds: int, check_timing: bool):
    client = CranosClient("127.0.0.1", port)
    base = get_json(client, "/worker/stats")
    assert not base["busy"] and base["allocated_bytes"] == 0, base

    # 0. Over-budget load must fail during preflight BEFORE allocating any process pages.
    allocs_before = get_json(client, "/worker/stats")["page_allocs"]
    # WORKER.ELF exists. An incomplete or stale artifact request must never run it.
    missing = {"build_id": 999, "artifact": "app.elf"}
    for bad in [
        {"build_id": 999}, {"artifact": "app.elf"}, missing,
        dict(missing, build_id=0), dict(missing, build_id="999"),
        dict(missing, artifact=None), dict(missing, artifact=""),
        dict(missing, elf="WORKER.ELF"), dict(missing, elf=None), {"elf": False},
    ]:
        denied = post_json(client, "/worker/start", bad, expected=422)
        assert not denied["ok"], denied
    assert get_json(client, "/worker/stats")["page_allocs"] == allocs_before
    print("PASS rejected worker selectors without an ESP fallback or page allocations", flush=True)

    over = post_json(
        client,
        "/worker/start",
        {
            "elf": "WORKER.ELF",
            "args": ["worker", "spin"],
            "memory_limit": 4 * 1024 * 1024,
        },
    )
    over_res = wait_worker(client, over["id"], expect_ok=False)
    assert not over_res.get("ok"), over_res
    assert "exceeds memory limit" in over_res.get("error", ""), over_res
    assert over_res["allocated_bytes"] == 0, over_res
    allocs_after = get_json(client, "/worker/stats")["page_allocs"]
    assert allocs_after == allocs_before, (allocs_before, allocs_after)
    print("PASS over-budget preflight rejected with 0 page allocations", flush=True)

    # 1. Full hosted selftest: std args/env via pal.rs, FS_BASE TLS, >16 MiB mmap/munmap,
    #    2 MiB scoped workspace file I/O + traversal rejection, isolated child spawn (#UD/#PF/depth).
    started = post_json(
        client,
        "/worker/start",
        {
            "elf": "WORKER.ELF",
            "args": ["worker", "selftest"],
            "env": [["CRANOS_STAGE", "1"]],
            "input_bytes": 2 * 1024 * 1024,
            "seed_self": True,
        },
    )
    res = wait_worker(client, started["id"])
    assert res["exit_code"] == 0 and res["fault_vector"] is None, res
    assert "WORKER_SELFTEST_OK bytes=2097152" in res["stdout"], res
    assert res["child_preview"] == "child:alpha:42", res
    files = dict(res["workspace_files"])
    assert files.get("out/copy.bin") == 2 * 1024 * 1024, files
    assert files.get("out/child.txt") == len("child:alpha:42"), files
    assert res["allocated_bytes"] == 0, res
    print(
        f"PASS hosted worker selftest (slices={res['slices']} syscalls={res['syscalls']} "
        f"peak={res['peak_bytes'] >> 20} MiB)",
        flush=True,
    )

    # 2. Preemption + desktop responsiveness (<50 ms p99) + fast cancellation (<100 ms) during spin.
    spin = post_json(
        client,
        "/worker/start",
        {"elf": "WORKER.ELF", "args": ["worker", "spin"], "time_budget_ms": 30000},
    )
    spin_id = spin["id"]
    wait_allocated(client, spin_id)
    latencies_ms = []
    for _ in range(20):
        t0 = time.monotonic()
        desk = get_json(client, "/desktop")
        latencies_ms.append((time.monotonic() - t0) * 1000.0)
        assert "windows" in desk
        st = get_json(client, f"/worker/status?id={spin_id}")
        assert st["running"] and st["allocated_bytes"] > 0, st
    latencies_ms.sort()
    p99_ms = latencies_ms[int(len(latencies_ms) * 0.99)]
    t_cancel = time.monotonic()
    cancelled = post_json(client, "/worker/cancel", {"id": spin_id})
    cancel_ms = (time.monotonic() - t_cancel) * 1000.0
    assert cancelled["cancelled"] and cancelled["allocated_bytes"] == 0, cancelled
    if check_timing:
        assert cancel_ms < 100.0, f"cancel took {cancel_ms:.1f} ms (>= 100 ms)"
        assert p99_ms < 50.0, f"desktop p99 latency {p99_ms:.1f} ms (>= 50 ms) during worker spin"
    print(
        f"PASS preemption + cancel (desktop p99={p99_ms:.2f} ms, cancel={cancel_ms:.2f} ms)",
        flush=True,
    )

    # 3. 100 consecutive cancelled workers (mix of immediate and mid-execution) must leave zero leaked pages.
    bad = post_json(client, "/worker/start", {"elf": "../bad.elf"}, expected=422)
    assert not bad.get("ok"), bad
    max_cancel_ms = 0.0
    for i in range(cancel_rounds):
        s = post_json(
            client,
            "/worker/start",
            {"elf": "WORKER.ELF", "args": ["worker", "spin"], "time_budget_ms": 30000},
        )
        if i % 10 == 0:
            wait_allocated(client, s["id"])
        t0 = time.monotonic()
        c = post_json(client, "/worker/cancel", {"id": s["id"]})
        dt = (time.monotonic() - t0) * 1000.0
        max_cancel_ms = max(max_cancel_ms, dt)
        assert c["cancelled"] and c["allocated_bytes"] == 0, (i, c)
    end_stats = get_json(client, "/worker/stats")
    assert not end_stats["busy"] and end_stats["allocated_bytes"] == 0, end_stats
    if check_timing:
        assert max_cancel_ms < 100.0, f"max cancel {max_cancel_ms:.1f} ms >= 100 ms"
    print(
        f"PASS {cancel_rounds}/{cancel_rounds} cancelled workers left 0 leaked bytes "
        f"(max_cancel={max_cancel_ms:.2f} ms)",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--efi", required=True, type=Path)
    parser.add_argument("--worker", required=True, type=Path)
    parser.add_argument("--cancel-rounds", type=int, default=100)
    parser.add_argument("--skip-timing", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        image = tmp / "worker.img"
        build_image(
            str(args.efi),
            str(image),
            None,
            extra_esp_files=[("WORKER.ELF", str(args.worker))],
            net_cfg=NETWORK,
        )
        probe(
            tmp,
            image,
            virtual_clock=True,
            exercise=lambda port: exercise(port, args.cancel_rounds, not args.skip_timing),
        )
