#!/usr/bin/env python3
"""Verify #2 PR 1 SMP synchronization, Hermit futex PAL, per-core %fs: TLS, and Ring-3/SVM FS_BASE preservation."""
import argparse
import json
from pathlib import Path
import tempfile
import time

from cranos_ctl import CranosClient
from make_usb_image import build_image
from test_task_boot import probe

NETWORK = "ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3"


def get_json(client: CranosClient, route: str):
    body, _headers = client.get(route)
    return json.loads(body)


def post_json(client: CranosClient, route: str, payload: dict, expected: int = 200):
    code, body = client.post_json(route, payload, timeout=60)
    assert code == expected, (route, code, body)
    return json.loads(body)


def wait_worker(client: CranosClient, job_id: int, timeout_s: float = 45.0):
    deadline = time.monotonic() + timeout_s
    while True:
        st = get_json(client, f"/worker/status?id={job_id}")
        if not st.get("running"):
            assert st.get("ok"), st
            return st
        assert st.get("ok"), st
        assert time.monotonic() < deadline, f"worker {job_id} timed out: {st}"
        time.sleep(0.01)


def exercise(port: int, min_cores: int, require_svm: bool, has_worker: bool, has_stalled: bool):
    client = CranosClient("127.0.0.1", port)

    # 1. Baseline BSP %fs: TLS check before any Ring-3 or SMP dispatch.
    tls_before = get_json(client, "/smp/tls_check")
    assert tls_before["ok"], tls_before
    assert tls_before["tdata_ok"] and tls_before["tbss_ok"], tls_before
    assert tls_before["active_futex_waiters"] == 0, tls_before
    print(
        f"PASS baseline BSP TLS: fs_base={tls_before['fs_base']} "
        f"pt_tls={tls_before['pt_tls_filesz']}/{tls_before['pt_tls_memsz']}B align={tls_before['pt_tls_align']}",
        flush=True,
    )

    # 2. Multi-core SMP concurrency + per-core TLS isolation + Condvar timeout/publish + unchanged-word futex + Ring-0 fault + SVM VMLOAD/VMSAVE.
    res = post_json(client, "/smp/selftest", {})
    assert res["ok"], res
    assert res["ran_cores"] >= min_cores, (min_cores, res)
    assert res["distinct_fs"] and res["distinct_tls"] and res["tls_errors"] == 0, res
    assert res["std_mutex_sum"] == res["expected_mutex"], res
    assert res["spin_mutex_sum"] == res["expected_mutex"], res
    assert res["rw_sum"] == res["expected_rw"], res
    assert res["once_inits"] == 1 and res["arc_strong"] == 1, res
    assert res["fault_tls_ok"], res
    assert res["active_futex_waiters"] == 0, res
    if res["ran_cores"] >= 2:
        assert res["cond_timeout_ok"] and res["cond_cancel_ok"] and res["cond_publish_ok"], res
        assert res["futex_unchanged_ok"] and res["futex_wake_ret"] == 1, res
        assert res["recovery_ownership_ok"] and res["ap_msr_ok"], res
    if require_svm:
        assert res["svm_tested"] and res["svm_tls_ok"], res
    else:
        assert res["svm_tls_ok"], res
    # An emulator hides MWAIT, so each core without work must sleep until an interrupt.
    wakes = res["wakes"]
    others = res["ran_cores"] - 1
    assert wakes["ok"] and wakes["by_interrupt"] and wakes["short_jobs"] == 0, wakes
    assert wakes["asleep"] == wakes["device"] == wakes["spare"] == others, wakes
    print(f"PASS wake of {others} sleeping cores: {wakes}", flush=True)
    print(
        f"PASS SMP selftest: ran_cores={res['ran_cores']} std_mutex={res['std_mutex_sum']} "
        f"spin_mutex={res['spin_mutex_sum']} cond_timeout={res['cond_timeout_ok']} "
        f"cond_cancel={res['cond_cancel_ok']} cond_pub={res['cond_publish_ok']} "
        f"unchanged_wake={res['futex_unchanged_ok']} own_ok={res['recovery_ownership_ok']} "
        f"ap_msr_ok={res['ap_msr_ok']} fault_tls={res['fault_tls_ok']} "
        f"svm_tested={res['svm_tested']} svm_tls={res['svm_tls_ok']}",
        flush=True,
    )

    # 3. Ring-3 worker with non-zero FS_BASE (INT 0x81, child #UD/#PF, INT 0x80) must preserve BSP TLS.
    if has_worker:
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
        wres = wait_worker(client, started["id"])
        assert wres["exit_code"] == 0 and wres["fault_vector"] is None, wres
        tls_after_worker = get_json(client, "/smp/tls_check")
        assert tls_after_worker["ok"], tls_after_worker
        assert tls_after_worker["fs_base"] == tls_before["fs_base"], (tls_before, tls_after_worker)
        assert tls_after_worker["scratch_val"] == tls_before["scratch_val"], (tls_before, tls_after_worker)
        print("PASS BSP TLS preserved across Ring-3 worker (non-zero FS_BASE + INT 0x81 + faults)", flush=True)

    # 4. Ring-3 payload with explicit FS_BASE = 0 + LAPIC 0x40 timer preemption must preserve BSP TLS.
    if has_stalled:
        def app(action, item=None):
            args = {"action": action}
            if item:
                args.update({k: item[k] for k in ("handle", "run", "surface")})
            out = post_json(client, "/tool", {"name": "application", "args": args})["result"]
            assert not out.startswith("error:"), out
            return json.loads(out)

        procs = [a for a in app("list") if a["kind"] == "Process"]
        assert procs, "expected STALL.ELF in application catalog"
        frozen = app("open", procs[0])
        deadline = time.monotonic() + 30.0
        while not app("metrics", frozen)["published"]:
            assert time.monotonic() < deadline, "STALL.ELF never published first frame"
            time.sleep(0.02)
        post_json(client, "/input", {"type": "mouse", "action": "click", "x": 200, "y": 200})
        deadline = time.monotonic() + 30.0
        while time.monotonic() < deadline:
            cur = [a for a in app("list") if a["kind"] == "Process"][0]
            if not cur["run"]:
                break
            time.sleep(0.05)
        logs = client.get("/logs")[0].decode(errors="replace")
        assert "[process] STALL.ELF user fault 64" in logs, logs[-1000:]
        tls_after_zero = get_json(client, "/smp/tls_check")
        assert tls_after_zero["ok"], tls_after_zero
        assert tls_after_zero["fs_base"] == tls_before["fs_base"], (tls_before, tls_after_zero)
        assert tls_after_zero["scratch_val"] == tls_before["scratch_val"], (tls_before, tls_after_zero)
        print("PASS BSP TLS preserved across Ring-3 FS_BASE=0 + LAPIC 0x40 timer preemption", flush=True)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--efi", type=Path, default=Path("dist/cranos.efi"))
    parser.add_argument("--worker", type=Path, default=Path("dist/worker.elf"))
    parser.add_argument("--stalled", type=Path, default=Path("dist/stalled.elf"))
    parser.add_argument("--cpus", type=int, default=4)
    parser.add_argument("--min-cores", type=int, default=2)
    parser.add_argument("--require-svm", action="store_true")
    parser.add_argument("--tcg", action="store_true", help="force QEMU TCG emulation instead of KVM")
    parser.add_argument("--host", default=None, help="Run directly against an already-booted CranOS host IP")
    parser.add_argument("--port", type=int, default=8080)
    args = parser.parse_args()

    if args.host:
        client = CranosClient(args.host, args.port)
        tls_before = get_json(client, "/smp/tls_check")
        assert tls_before["ok"], tls_before
        res = post_json(client, "/smp/selftest", {})
        assert res["ok"], res
        assert res["ran_cores"] >= args.min_cores, res
        if args.require_svm:
            assert res["svm_tested"] and res["svm_tls_ok"], res
        print(json.dumps({"tls_before": tls_before, "selftest": res}, indent=2))
        return 0

    with tempfile.TemporaryDirectory(prefix="cranos-smp-sync-") as td:
        tmp = Path(td)
        image = tmp / "esp.img"
        extra = []
        has_worker = args.worker.exists()
        has_stalled = args.stalled.exists()
        if has_worker:
            extra.append(("WORKER.ELF", str(args.worker)))
        if has_stalled:
            manifest = tmp / "APPS.TXT"
            manifest.write_text("STALL.ELF Stalled\n")
            extra.append(("APPS.TXT", str(manifest)))
            extra.append(("STALL.ELF", str(args.stalled)))
        build_image(
            str(args.efi),
            str(image),
            None,
            extra_esp_files=extra,
            net_cfg=NETWORK,
        )
        probe(
            tmp,
            image,
            cpus=args.cpus,
            memory_mib=1024,
            force_tcg=args.tcg,
            exercise=lambda port: exercise(port, args.min_cores, args.require_svm, has_worker, has_stalled),
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
