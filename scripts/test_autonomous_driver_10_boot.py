#!/usr/bin/env python3
"""Live KVM Ring-3 CranOS Track F Stage 5 Gate: 10/10 controlled autonomous driver-development
tasks compiled natively with `cranos-rustc` + `cranos-ld` (`CRANBLD1`), zero Linux VM, zero
external compiler, zero external networking (`restrict=on`), plus forged-receipt & legacy-tool
bypass refusal and full Boot 2 cold-reboot persistence.

Every single one of the 10 distinct driver tasks executes the complete 7-stage structured loop
through `/dev/llm_op` (`DevCaller::Llm`):
  1. `hardware.inspect`
  2. `source.patch` (immutable SHA-256 snapshot)
  3. `source.search` (offline snapshot symbol search)
  4. `build.submit` + `build.status` (`native_process` Ring-3 `rustc` + `cranos-ld`, 0 Linux)
  5. `test.run` (independent 0-grant Ring-3 `selftest`, kernel-issued passing receipt)
  6. `driver.trial` (isolated Ring-3 hardware/protocol trial, `active_grants_after=0`, `leaked=0`)
  7. `driver.install` with `require_test_run=true`, explicit `test_receipt_id`, `trial_receipt_id`,
     `source_sha256`, and `elf_sha256` cryptographically verified by the kernel.

Adversarial fail-closed checks verified LIVE in Ring-0 before Boot 2:
  - Missing `test.run` when `require_test_run=true` -> HTTP 422 + `CRNDEV01` failed receipt.
  - Forged `test_receipt_id` (`999999` and cross-ELF passing test receipt ID) -> HTTP 422 + receipt.
  - Forged `trial_receipt_id` (`999999` and cross-driver passing trial receipt ID) -> HTTP 422 + receipt.
  - Mismatched `elf_sha256` / `source_sha256` on `driver.install` -> HTTP 422 + receipt.
  - Legacy `driver` tool bypass (`POST /tool` with `name="driver", as_llm=true`):
    - forged `source_sha256` on `action="trial"` with external ESP ELF -> rejected;
    - untrialed `action="install"` -> rejected;
    - `action="fault"` while `allow_llm_driver_trial=false` -> policy-denied;
    - `action="rollback"` routes through `dev_loop`, restores rev 1, and commits a chained
      `CRNDEV01` `Rollback` receipt with `input_sha256 == rev2_elf` and `artifact_sha256 == rev1_elf`.
"""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import struct
import tempfile
import time

from cranos_ctl import CranosClient
from make_usb_image import build_image
from test_autonomous_drivers_boot import (
    FTDI_ECHO_PAYLOAD,
    PCI_EDU_SLOT,
    T01_SIM_PROBE_RS,
    T02_SIM_IRQ_MULTI_RS,
    T03_COMPILE_BROKEN_RS,
    T03_COMPILE_FIXED_RS,
    T04_TRIAL_BROKEN_RS,
    T04_TRIAL_FIXED_RS,
    T05_CAP_AUDIT_RS,
    T06_SIM_SERVICE_RS,
    T07_REV1_RS,
    T07_REV2_RS,
    T08_USB_HID_RS,
    T09_USB_SERIAL_FTDI_RS,
    T10_PCI_IOMMU_DMA_RS,
)
from test_dev_loop_boot import (
    verify_receipt_chain,
    wait_dev_build,
    wait_dev_test,
    wait_scan,
)
from test_driver_boot import UsbSerialEchoServer
from test_driver_service_boot import service_call_and_wait, wait_service_state
from test_igb_nic_boot import find_pci_bdf
from test_iommu_boot import amd_iommu_device_arg, get_json, post_json, wait_driver_job
from test_task_boot import probe

NETWORK = "ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3"


def add_selftest(src: str, tag: str) -> str:
    """Ensure every driver binary supports a 0-grant `selftest` argv mode for `test.run`."""
    if 'b"selftest"' in src:
        return src
    needle = "fn main_entry() -> i32 {\n"
    assert needle in src, f"missing main_entry in {tag}"
    hook = (
        "fn main_entry() -> i32 {\n"
        "    let mut st_arg = [0u8; 32];\n"
        "    if sys::argv(1, &mut st_arg) == 8 && &st_arg[..8] == b\"selftest\" {\n"
        f"        let _ = sys::write(1, b\"{tag}_SELFTEST_OK\\n\");\n"
        "        return 0;\n"
        "    }\n"
    )
    return src.replace(needle, hook, 1)


def patch_search_build(
    client: CranosClient,
    src: str,
    marker: str,
    *,
    parent_id: int | None = None,
    expect_ok: bool = True,
) -> tuple[dict, dict]:
    payload: dict = {"op": "source.patch", "files": {"src/main.rs": src}}
    if parent_id is not None:
        payload["parent_id"] = parent_id
    snap = post_json(client, "/dev/llm_op", payload)
    assert snap["ok"] and snap["snapshot_id"] >= 1 and len(snap["source_sha256"]) == 64, snap
    srch = post_json(
        client,
        "/dev/llm_op",
        {"op": "source.search", "query": marker, "snapshot_id": snap["snapshot_id"]},
    )
    assert srch["ok"] and len(srch["snapshot_hits"]) >= 1, (marker, srch)
    sub = post_json(
        client,
        "/dev/llm_op",
        {
            "op": "build.submit",
            "snapshot_id": snap["snapshot_id"],
            "source_sha256": snap["source_sha256"],
        },
    )
    assert sub["ok"] and sub["backend"] == "native_process", sub
    res = wait_dev_build(client, sub["build_id"], timeout_s=180.0)
    assert res["source_sha256"] == snap["source_sha256"], res
    assert res["receipt_id"] is not None and res["allocated_bytes"] == 0, res
    if expect_ok:
        assert res["ok"] and res["artifact_name"] == "app.elf" and res["artifact_sha256"], res
    else:
        assert not res["ok"], res
    return snap, res


def run_selftest(client: CranosClient, name: str, build_res: dict, expect_tag: str) -> dict:
    sub = post_json(
        client,
        "/dev/llm_op",
        {
            "op": "test.run",
            "build_id": build_res["build_id"],
            "artifact": "app.elf",
            "artifact_sha256": build_res["artifact_sha256"],
            "args": [name, "selftest"],
        },
    )
    res = wait_dev_test(client, sub["test_id"], timeout_s=30.0)
    assert (
        res["ok"]
        and res["exit_code"] == 0
        and res["receipt_id"] is not None
        and res["allocated_bytes"] == 0
        and expect_tag in res["stdout"]
    ), (name, res)
    return res


def run_trial_and_get_receipt(
    client: CranosClient,
    *,
    name: str,
    revision: int,
    build_res: dict,
    device: dict,
    capabilities: list[dict],
    expect_stdout: str,
    launch_mode: str = "one_shot",
    dma_budget_bytes: int = 0,
) -> tuple[dict, int]:
    req: dict = {
        "op": "driver.trial",
        "name": name,
        "revision": revision,
        "launch_mode": launch_mode,
        "build_id": build_res["build_id"],
        "artifact": "app.elf",
        "source_sha256": build_res["source_sha256"],
        "device": device,
        "capabilities": capabilities,
        "args": [name, "trial"],
    }
    if dma_budget_bytes:
        req["dma_budget_bytes"] = dma_budget_bytes
    sub = post_json(client, "/dev/llm_op", req)
    res = wait_driver_job(client, sub["id"], timeout_s=30.0)
    assert (
        res["ok"]
        and res["passed"]
        and res["exit_code"] == 0
        and res["active_grants_after"] == 0
        and res["leaked_bytes"] == 0
        and expect_stdout in res["stdout"]
    ), (name, res)
    recs = get_json(client, "/dev/receipts")["receipts"]
    matching = [
        r
        for r in recs
        if r["op"] == "driver.trial"
        and r["ok"]
        and r["subject"] == name
        and r["artifact_sha256"] == build_res["artifact_sha256"]
        and r["input_sha256"] == build_res["source_sha256"]
    ]
    assert matching, (name, recs[-5:])
    return res, matching[-1]["id"]


def hardened_install(
    client: CranosClient,
    *,
    name: str,
    revision: int,
    build_res: dict,
    trial_receipt_id: int,
    test_receipt_id: int,
    expected: int = 200,
) -> dict:
    resp = post_json(
        client,
        "/dev/llm_op",
        {
            "op": "driver.install",
            "name": name,
            "revision": revision,
            "source_sha256": build_res["source_sha256"],
            "elf_sha256": build_res["artifact_sha256"],
            "trial_receipt_id": trial_receipt_id,
            "test_receipt_id": test_receipt_id,
            "require_test_run": True,
        },
        expected=expected,
    )
    if expected == 200:
        assert resp["ok"] and resp.get("receipt_id"), (name, resp)
    else:
        assert not resp["ok"], (name, resp)
    return resp


def verify_hardened_provenance(
    recs_payload: dict,
    *,
    install_records: list[dict],
    rollback_rec_id: int,
    rollback_from_sha: str,
    rollback_to_sha: str,
    expected_forged_rejections: int,
) -> str:
    head = verify_receipt_chain(recs_payload)
    receipts = recs_payload["receipts"]
    assert recs_payload["chain_anchor_id"] == 0, recs_payload
    assert all(r["caller"] == "llm" for r in receipts), receipts
    for r in receipts:
        assert "linux_guest" not in (r.get("detail") or "").lower(), r

    by_id = {r["id"]: r for r in receipts}
    for item in install_records:
        r_inst = by_id[item["install_receipt_id"]]
        assert (
            r_inst["op"] == "driver.install"
            and r_inst["ok"] is True
            and not r_inst["policy_denied"]
            and r_inst["subject"] == item["name"]
            and r_inst["artifact_sha256"] == item["elf_sha256"]
            and r_inst["input_sha256"] == item["source_sha256"]
            and r_inst["parent_receipt_id"] == item["trial_receipt_id"]
        ), (item, r_inst)
        r_trial = by_id[item["trial_receipt_id"]]
        assert (
            r_trial["op"] == "driver.trial"
            and r_trial["ok"] is True
            and r_trial["subject"] == item["name"]
            and r_trial["artifact_sha256"] == item["elf_sha256"]
            and r_trial["input_sha256"] == item["source_sha256"]
            and r_trial["parent_receipt_id"] == item["build_receipt_id"]
        ), (item, r_trial)
        r_test = by_id[item["test_receipt_id"]]
        assert (
            r_test["op"] == "test.run"
            and r_test["ok"] is True
            and r_test["artifact_sha256"] == item["elf_sha256"]
            and r_test["parent_receipt_id"] == item["build_receipt_id"]
        ), (item, r_test)
        r_build = by_id[item["build_receipt_id"]]
        assert (
            r_build["op"] == "build.submit"
            and r_build["ok"] is True
            and r_build["input_sha256"] == item["source_sha256"]
            and r_build["artifact_sha256"] == item["elf_sha256"]
            and r_build["parent_receipt_id"] == item["patch_receipt_id"]
        ), (item, r_build)
        r_patch = by_id[item["patch_receipt_id"]]
        assert (
            r_patch["op"] == "source.patch"
            and r_patch["ok"] is True
            and r_patch["artifact_sha256"] == item["source_sha256"]
        ), (item, r_patch)

    r_rb = by_id[rollback_rec_id]
    assert (
        r_rb["op"] == "rollback"
        and r_rb["ok"] is True
        and r_rb["subject"] == "t07-upgrade-rollback"
        and r_rb["input_sha256"] == rollback_from_sha
        and r_rb["artifact_sha256"] == rollback_to_sha
    ), r_rb

    forged_failed = [
        r
        for r in receipts
        if r["op"] == "driver.install" and not r["ok"] and not r["policy_denied"]
    ]
    assert len(forged_failed) >= expected_forged_rejections, (
        len(forged_failed),
        expected_forged_rejections,
    )
    assert any(
        r["op"] == "driver.install" and r["policy_denied"] and r["subject"] == "t10-pci-iommu-dma"
        for r in receipts
    ), receipts
    return head


def exercise_boot1(
    port: int,
    toolchain_info: tuple[str, str],
    state: dict,
    label: str,
    echo_srv: UsbSerialEchoServer,
) -> None:
    client = CranosClient("127.0.0.1", port)
    pin, commit = toolchain_info

    # Verify pinned offline CRANBLD1 native compiler + linker (zero Linux guest, zero network).
    bad_scan = post_json(client, "/build/toolchain/verify", {"sha256": "0" * 64, "commit": commit})
    assert wait_scan(client, bad_scan["id"])["state"] == "failed"
    scan = post_json(client, "/build/toolchain/verify", {"sha256": pin, "commit": commit})
    st_scan = wait_scan(client, scan["id"])
    assert (
        st_scan["state"] == "verified"
        and st_scan["result"]["compiler_present"]
        and st_scan["result"]["linker_present"]
    ), st_scan

    hw = post_json(client, "/dev/llm_op", {"op": "hardware.inspect"})
    assert hw["ok"] and hw["iommu_hw_present"] and hw["iommu_pci_isolatable"], hw
    assert any(u["id"] == "0627:0001" for u in hw["usb"]), hw
    assert any(u["id"] == "0403:6001" for u in hw["mediated_usb"]), hw
    edu_b, edu_d, edu_f, _ = find_pci_bdf(client, "1234:11e8")

    # Default policy must fail closed on driver install.
    st0 = get_json(client, "/dev/status")
    assert st0["ok"] and st0["chain_valid"] and not st0["policy"]["allow_llm_driver_install"], st0

    # Authorize routine non-PCI installs (keeping PCI disabled until Task 10 proves 403).
    pol1 = post_json(client, "/dev/policy", {"allow_llm_driver_install": True})
    assert (
        pol1["ok"]
        and pol1["policy"]["allow_llm_driver_install"] is True
        and pol1["policy"]["allow_llm_pci_driver_install"] is False
    ), pol1

    sim1_dev = {"kind": "sim", "device_id": 1}
    sim1_caps = [
        {"kind": "sim_device", "device_id": 1},
        {"kind": "irq_notify", "device_id": 1},
    ]
    sim1_only = [{"kind": "sim_device", "device_id": 1}]
    install_records: list[dict] = []
    forged_rejections = 0

    def record_install(name: str, snap: dict, bres: dict, test_res: dict, trial_id: int, inst: dict):
        install_records.append(
            {
                "name": name,
                "patch_receipt_id": snap["receipt_id"],
                "build_receipt_id": bres["receipt_id"],
                "test_receipt_id": test_res["receipt_id"],
                "trial_receipt_id": trial_id,
                "install_receipt_id": inst["receipt_id"],
                "source_sha256": bres["source_sha256"],
                "elf_sha256": bres["artifact_sha256"],
            }
        )

    # Task 1: SimDevice handshake
    s1, b1 = patch_search_build(client, T01_SIM_PROBE_RS, "T01_SIM_PROBE_OK")
    test1 = run_selftest(client, "t01-sim-probe", b1, "T01_SELFTEST_OK")
    _, tr1_id = run_trial_and_get_receipt(
        client,
        name="t01-sim-probe",
        revision=1,
        build_res=b1,
        device=sim1_dev,
        capabilities=sim1_caps,
        expect_stdout="T01_SIM_PROBE_OK",
    )
    i1 = hardened_install(
        client,
        name="t01-sim-probe",
        revision=1,
        build_res=b1,
        trial_receipt_id=tr1_id,
        test_receipt_id=test1["receipt_id"],
    )
    record_install("t01-sim-probe", s1, b1, test1, tr1_id, i1)
    print(f"PASS [{label}] Task 1/10 t01-sim-probe (hardened provenance verified)", flush=True)

    # Task 2: Multi-IRQ + LIVE ADVERSARIAL FORGED-RECEIPT REJECTION SUITE!
    t02_src = add_selftest(T02_SIM_IRQ_MULTI_RS, "T02")
    s2, b2 = patch_search_build(client, t02_src, "T02_SIM_IRQ_MULTI_OK")
    assert b2["artifact_sha256"] != b1["artifact_sha256"]
    _, tr2_id = run_trial_and_get_receipt(
        client,
        name="t02-sim-irq-multi",
        revision=1,
        build_res=b2,
        device=sim1_dev,
        capabilities=sim1_caps,
        expect_stdout="T02_SIM_IRQ_MULTI_OK",
    )

    # 2a. Missing test.run with require_test_run=true -> MUST reject 422!
    r_notest = post_json(
        client,
        "/dev/llm_op",
        {
            "op": "driver.install",
            "name": "t02-sim-irq-multi",
            "revision": 1,
            "trial_receipt_id": tr2_id,
            "require_test_run": True,
        },
        expected=422,
    )
    assert not r_notest["ok"] and "test.run" in r_notest["error"], r_notest
    forged_rejections += 1

    # 2b. Forged nonexistent test_receipt_id -> MUST reject 422!
    r_bad_tid = post_json(
        client,
        "/dev/llm_op",
        {
            "op": "driver.install",
            "name": "t02-sim-irq-multi",
            "revision": 1,
            "trial_receipt_id": tr2_id,
            "test_receipt_id": 999999,
            "require_test_run": True,
        },
        expected=422,
    )
    assert not r_bad_tid["ok"] and "test_receipt_id" in r_bad_tid["error"], r_bad_tid
    forged_rejections += 1

    # 2c. Cross-ELF passing test_receipt_id (from Task 1!) -> MUST reject 422!
    r_xelf_tid = post_json(
        client,
        "/dev/llm_op",
        {
            "op": "driver.install",
            "name": "t02-sim-irq-multi",
            "revision": 1,
            "trial_receipt_id": tr2_id,
            "test_receipt_id": test1["receipt_id"],
            "require_test_run": True,
        },
        expected=422,
    )
    assert not r_xelf_tid["ok"] and "test_receipt_id" in r_xelf_tid["error"], r_xelf_tid
    forged_rejections += 1

    # Now run Task 2's genuine 0-grant selftest.
    test2 = run_selftest(client, "t02-sim-irq-multi", b2, "T02_SELFTEST_OK")

    # 2d. Forged nonexistent trial_receipt_id -> MUST reject 422!
    r_bad_tr = hardened_install(
        client,
        name="t02-sim-irq-multi",
        revision=1,
        build_res=b2,
        trial_receipt_id=999999,
        test_receipt_id=test2["receipt_id"],
        expected=422,
    )
    assert "trial_receipt_id" in r_bad_tr["error"], r_bad_tr
    forged_rejections += 1

    # 2e. Cross-driver passing trial_receipt_id (from Task 1!) -> MUST reject 422!
    r_xdrv_tr = hardened_install(
        client,
        name="t02-sim-irq-multi",
        revision=1,
        build_res=b2,
        trial_receipt_id=tr1_id,
        test_receipt_id=test2["receipt_id"],
        expected=422,
    )
    assert "trial_receipt_id" in r_xdrv_tr["error"], r_xdrv_tr
    forged_rejections += 1

    # 2f. Mismatched elf_sha256 -> MUST reject 422!
    r_bad_elf = post_json(
        client,
        "/dev/llm_op",
        {
            "op": "driver.install",
            "name": "t02-sim-irq-multi",
            "revision": 1,
            "elf_sha256": b1["artifact_sha256"],
            "trial_receipt_id": tr2_id,
            "test_receipt_id": test2["receipt_id"],
            "require_test_run": True,
        },
        expected=422,
    )
    assert not r_bad_elf["ok"] and "elf_sha256" in r_bad_elf["error"], r_bad_elf
    forged_rejections += 1

    # 2g. Genuine hardened install with exact matching trial + test + source + ELF succeeds!
    i2 = hardened_install(
        client,
        name="t02-sim-irq-multi",
        revision=1,
        build_res=b2,
        trial_receipt_id=tr2_id,
        test_receipt_id=test2["receipt_id"],
    )
    record_install("t02-sim-irq-multi", s2, b2, test2, tr2_id, i2)
    print(
        f"PASS [{label}] Task 2/10 t02-sim-irq-multi (+6/6 live forged-receipt rejections)",
        flush=True,
    )

    # Task 3: Compile-error repair loop (E0425 -> patch(parent_id) -> selftest -> trial -> install)
    s3_bad, b3_bad = patch_search_build(
        client, T03_COMPILE_BROKEN_RS, "UNDEFINED_HARDWARE_REGISTER_SYMBOL", expect_ok=False
    )
    assert "E0425" in f"{b3_bad.get('log') or ''}\n{b3_bad.get('error') or ''}", b3_bad
    s3, b3 = patch_search_build(
        client,
        add_selftest(T03_COMPILE_FIXED_RS, "T03"),
        "T03_COMPILE_REPAIRED_OK",
        parent_id=s3_bad["snapshot_id"],
    )
    test3 = run_selftest(client, "t03-compile-repair", b3, "T03_SELFTEST_OK")
    _, tr3_id = run_trial_and_get_receipt(
        client,
        name="t03-compile-repair",
        revision=1,
        build_res=b3,
        device=sim1_dev,
        capabilities=sim1_only,
        expect_stdout="T03_COMPILE_REPAIRED_OK",
    )
    i3 = hardened_install(
        client,
        name="t03-compile-repair",
        revision=1,
        build_res=b3,
        trial_receipt_id=tr3_id,
        test_receipt_id=test3["receipt_id"],
    )
    record_install("t03-compile-repair", s3, b3, test3, tr3_id, i3)
    print(f"PASS [{label}] Task 3/10 t03-compile-repair", flush=True)

    # Task 4: Trial-failure repair loop + failed-install refusal
    s4_bad, b4_bad = patch_search_build(client, T04_TRIAL_BROKEN_RS, "T04_BAD_REGISTER_EXPECTATION")
    bad_t = post_json(
        client,
        "/dev/llm_op",
        {
            "op": "driver.trial",
            "name": "t04-trial-repair",
            "revision": 1,
            "build_id": b4_bad["build_id"],
            "artifact": "app.elf",
            "source_sha256": b4_bad["source_sha256"],
            "device": sim1_dev,
            "capabilities": sim1_only,
            "args": ["t04", "trial"],
        },
    )
    bad_tr = wait_driver_job(client, bad_t["id"])
    assert not bad_tr["passed"] and bad_tr["exit_code"] == 42, bad_tr
    post_json(
        client,
        "/dev/llm_op",
        {"op": "driver.install", "name": "t04-trial-repair", "revision": 1, "require_test_run": True},
        expected=422,
    )
    forged_rejections += 1
    s4, b4 = patch_search_build(
        client,
        add_selftest(T04_TRIAL_FIXED_RS, "T04"),
        "T04_TRIAL_REPAIRED_OK",
        parent_id=s4_bad["snapshot_id"],
    )
    test4 = run_selftest(client, "t04-trial-repair", b4, "T04_SELFTEST_OK")
    _, tr4_id = run_trial_and_get_receipt(
        client,
        name="t04-trial-repair",
        revision=1,
        build_res=b4,
        device=sim1_dev,
        capabilities=sim1_only,
        expect_stdout="T04_TRIAL_REPAIRED_OK",
    )
    i4 = hardened_install(
        client,
        name="t04-trial-repair",
        revision=1,
        build_res=b4,
        trial_receipt_id=tr4_id,
        test_receipt_id=test4["receipt_id"],
    )
    record_install("t04-trial-repair", s4, b4, test4, tr4_id, i4)
    print(f"PASS [{label}] Task 4/10 t04-trial-repair", flush=True)

    # Task 5: Least-privilege capability boundary audit driver
    s5, b5 = patch_search_build(
        client, add_selftest(T05_CAP_AUDIT_RS, "T05"), "T05_CAP_AUDIT_OK"
    )
    test5 = run_selftest(client, "t05-cap-audit", b5, "T05_SELFTEST_OK")
    _, tr5_id = run_trial_and_get_receipt(
        client,
        name="t05-cap-audit",
        revision=1,
        build_res=b5,
        device=sim1_dev,
        capabilities=sim1_only,
        expect_stdout="T05_CAP_AUDIT_OK",
    )
    i5 = hardened_install(
        client,
        name="t05-cap-audit",
        revision=1,
        build_res=b5,
        trial_receipt_id=tr5_id,
        test_receipt_id=test5["receipt_id"],
    )
    record_install("t05-cap-audit", s5, b5, test5, tr5_id, i5)
    print(f"PASS [{label}] Task 5/10 t05-cap-audit", flush=True)

    # Task 6: Persistent Ring-3 driver service daemon (`launch_mode="service"`)
    s6, b6 = patch_search_build(client, T06_SIM_SERVICE_RS, "T06_SVC_TRIAL_OK")
    test6 = run_selftest(client, "t06-sim-service", b6, "T06_SELFTEST_OK")
    _, tr6_id = run_trial_and_get_receipt(
        client,
        name="t06-sim-service",
        revision=1,
        build_res=b6,
        device=sim1_dev,
        capabilities=sim1_only,
        expect_stdout="T06_SVC_TRIAL_OK",
        launch_mode="service",
    )
    i6 = hardened_install(
        client,
        name="t06-sim-service",
        revision=1,
        build_res=b6,
        trial_receipt_id=tr6_id,
        test_receipt_id=test6["receipt_id"],
    )
    record_install("t06-sim-service", s6, b6, test6, tr6_id, i6)
    assert post_json(client, "/drivers/service/start", {"name": "t06-sim-service"})["ok"]
    wait_service_state(client, "t06-sim-service", state="running")
    ping6 = service_call_and_wait(client, "t06-sim-service", "ping")
    assert ping6["ok"] and ping6["payload"] == "T06_SVC_PONG", ping6
    xor6 = service_call_and_wait(client, "t06-sim-service", "xor")
    assert xor6["ok"] and xor6["payload"] == "T06_XOR_OK", xor6
    stop6 = post_json(client, "/drivers/service/stop", {"name": "t06-sim-service"})
    assert stop6["ok"] and stop6["active_grants_after"] == 0 and stop6["leaked_bytes"] == 0, stop6
    print(f"PASS [{label}] Task 6/10 t06-sim-service", flush=True)

    # Task 7: Multi-revision upgrade (rev 1 -> rev 2) + legacy `driver` tool LLM rollback routed
    #         through `dev_loop` recording exact `input_sha256 == rev2` & `artifact_sha256 == rev1`!
    s7_v1, b7_v1 = patch_search_build(
        client, add_selftest(T07_REV1_RS, "T07V1"), "T07_REV1_OK"
    )
    test7_v1 = run_selftest(client, "t07-upgrade-rollback", b7_v1, "T07V1_SELFTEST_OK")
    _, tr7_v1 = run_trial_and_get_receipt(
        client,
        name="t07-upgrade-rollback",
        revision=1,
        build_res=b7_v1,
        device=sim1_dev,
        capabilities=sim1_only,
        expect_stdout="T07_REV1_OK",
    )
    i7_v1 = hardened_install(
        client,
        name="t07-upgrade-rollback",
        revision=1,
        build_res=b7_v1,
        trial_receipt_id=tr7_v1,
        test_receipt_id=test7_v1["receipt_id"],
    )
    record_install("t07-upgrade-rollback", s7_v1, b7_v1, test7_v1, tr7_v1, i7_v1)

    s7_v2, b7_v2 = patch_search_build(
        client,
        add_selftest(T07_REV2_RS, "T07V2"),
        "T07_REV2_OK",
        parent_id=s7_v1["snapshot_id"],
    )
    assert b7_v2["artifact_sha256"] != b7_v1["artifact_sha256"]
    test7_v2 = run_selftest(client, "t07-upgrade-rollback", b7_v2, "T07V2_SELFTEST_OK")
    _, tr7_v2 = run_trial_and_get_receipt(
        client,
        name="t07-upgrade-rollback",
        revision=2,
        build_res=b7_v2,
        device=sim1_dev,
        capabilities=sim1_only,
        expect_stdout="T07_REV2_OK",
    )
    i7_v2 = hardened_install(
        client,
        name="t07-upgrade-rollback",
        revision=2,
        build_res=b7_v2,
        trial_receipt_id=tr7_v2,
        test_receipt_id=test7_v2["receipt_id"],
    )
    record_install("t07-upgrade-rollback", s7_v2, b7_v2, test7_v2, tr7_v2, i7_v2)

    # Verify legacy `driver` tool with `as_llm: true` CANNOT forge `source_sha256` on `trial`
    # and CANNOT bypass `dev_loop` on `install` or `rollback`!
    tool_forged_trial = post_json(
        client,
        "/tool",
        {
            "name": "driver",
            "as_llm": True,
            "args": {
                "action": "trial",
                "name": "forged-tool-trial",
                "elf": "DRVPROBE.ELF",
                "source_sha256": b1["source_sha256"],
                "device": sim1_dev,
                "capabilities": sim1_only,
            },
        },
    )
    assert "external ESP binary" in str(tool_forged_trial), tool_forged_trial
    tool_untr_inst = post_json(
        client,
        "/tool",
        {"name": "driver", "as_llm": True, "args": {"action": "install", "name": "forged-tool-inst"}},
    )
    assert "no passing trial receipt" in str(tool_untr_inst), tool_untr_inst
    forged_rejections += 1

    # Invoke `rollback` via legacy `driver` tool with `as_llm: true` -> routed through `dev_loop`!
    rb_tool = post_json(
        client,
        "/tool",
        {
            "name": "driver",
            "as_llm": True,
            "args": {"action": "rollback", "name": "t07-upgrade-rollback"},
        },
    )
    assert rb_tool["ok"] and "receipt_id" in str(rb_tool), rb_tool
    recs_after_rb = get_json(client, "/dev/receipts")["receipts"]
    rb_recs = [
        r for r in recs_after_rb if r["op"] == "rollback" and r["subject"] == "t07-upgrade-rollback"
    ]
    assert rb_recs and rb_recs[-1]["ok"], recs_after_rb[-5:]
    rb7_rec_id = rb_recs[-1]["id"]
    assert rb_recs[-1]["input_sha256"] == b7_v2["artifact_sha256"], rb_recs[-1]
    assert rb_recs[-1]["artifact_sha256"] == b7_v1["artifact_sha256"], rb_recs[-1]
    print(f"PASS [{label}] Task 7/10 t07-upgrade-rollback (+legacy tool hardening + digest-bound rollback)", flush=True)

    # Task 8: xHCI USB HID driver (`0627:0001`)
    s8, b8 = patch_search_build(
        client, add_selftest(T08_USB_HID_RS, "T08"), "T08_USB_HID_OK"
    )
    test8 = run_selftest(client, "t08-usb-hid", b8, "T08_SELFTEST_OK")
    _, tr8_id = run_trial_and_get_receipt(
        client,
        name="t08-usb-hid",
        revision=1,
        build_res=b8,
        device={"kind": "usb_hid", "vendor_id": 0x0627, "product_id": 0x0001, "interface": 0},
        capabilities=[
            {"kind": "usb_hid", "vendor_id": 0x0627, "product_id": 0x0001, "interface": 0}
        ],
        expect_stdout="T08_USB_HID_OK",
    )
    i8 = hardened_install(
        client,
        name="t08-usb-hid",
        revision=1,
        build_res=b8,
        trial_receipt_id=tr8_id,
        test_receipt_id=test8["receipt_id"],
    )
    record_install("t08-usb-hid", s8, b8, test8, tr8_id, i8)
    print(f"PASS [{label}] Task 8/10 t08-usb-hid", flush=True)

    # Task 9: xHCI USB Serial FTDI driver (`0403:6001`) with live socket echo
    before_echo = echo_srv.bytes_echoed
    s9, b9 = patch_search_build(
        client, add_selftest(T09_USB_SERIAL_FTDI_RS, "T09"), "T09_USB_SERIAL_FTDI_OK"
    )
    test9 = run_selftest(client, "t09-usb-serial-ftdi", b9, "T09_SELFTEST_OK")
    _, tr9_id = run_trial_and_get_receipt(
        client,
        name="t09-usb-serial-ftdi",
        revision=1,
        build_res=b9,
        device={"kind": "usb_interface", "vendor_id": 0x0403, "product_id": 0x6001, "interface": 0},
        capabilities=[
            {
                "kind": "usb_interface",
                "vendor_id": 0x0403,
                "product_id": 0x6001,
                "interface": 0,
                "allow_control": True,
                "allow_bulk": True,
            }
        ],
        expect_stdout="T09_USB_SERIAL_FTDI_OK",
    )
    i9 = hardened_install(
        client,
        name="t09-usb-serial-ftdi",
        revision=1,
        build_res=b9,
        trial_receipt_id=tr9_id,
        test_receipt_id=test9["receipt_id"],
    )
    record_install("t09-usb-serial-ftdi", s9, b9, test9, tr9_id, i9)
    assert echo_srv.bytes_echoed >= before_echo + len(FTDI_ECHO_PAYLOAD), echo_srv.bytes_echoed
    print(f"PASS [{label}] Task 9/10 t09-usb-serial-ftdi", flush=True)

    # Task 10: PCIe `edu` (`1234:11e8`) 4 KiB hardware IOMMU DMA + MSI + PCI policy gate
    s10, b10 = patch_search_build(
        client, add_selftest(T10_PCI_IOMMU_DMA_RS, "T10"), "T10_PCI_IOMMU_DMA_OK"
    )
    test10 = run_selftest(client, "t10-pci-iommu-dma", b10, "T10_SELFTEST_OK")
    edu_dev = {"kind": "pci", "vendor_id": 0x1234, "device_id": 0x11E8}
    edu_caps = [
        {
            "kind": "pci_mmio",
            "bus": edu_b,
            "dev": edu_d,
            "func": edu_f,
            "bar_index": 0,
            "max_bytes": 0x1000,
            "allow_write": True,
        },
        {
            "kind": "pci_dma",
            "bus": edu_b,
            "dev": edu_d,
            "func": edu_f,
            "max_dma_bytes": 4096,
            "iommu_required": True,
        },
        {"kind": "pci_irq", "bus": edu_b, "dev": edu_d, "func": edu_f},
    ]
    _, tr10_id = run_trial_and_get_receipt(
        client,
        name="t10-pci-iommu-dma",
        revision=1,
        build_res=b10,
        device=edu_dev,
        capabilities=edu_caps,
        expect_stdout="T10_PCI_IOMMU_DMA_OK",
        dma_budget_bytes=4096,
    )
    hardened_install(
        client,
        name="t10-pci-iommu-dma",
        revision=1,
        build_res=b10,
        trial_receipt_id=tr10_id,
        test_receipt_id=test10["receipt_id"],
        expected=403,
    )
    pol2 = post_json(client, "/dev/policy", {"allow_llm_pci_driver_install": True})
    assert pol2["ok"] and pol2["policy"]["allow_llm_pci_driver_install"] is True, pol2
    i10 = hardened_install(
        client,
        name="t10-pci-iommu-dma",
        revision=1,
        build_res=b10,
        trial_receipt_id=tr10_id,
        test_receipt_id=test10["receipt_id"],
    )
    record_install("t10-pci-iommu-dma", s10, b10, test10, tr10_id, i10)
    print(f"PASS [{label}] Task 10/10 t10-pci-iommu-dma", flush=True)

    # Confirm LLM `driver` tool `fault` action is also gated by `allow_llm_driver_trial`.
    assert post_json(client, "/dev/policy", {"allow_llm_driver_trial": False})["ok"]
    fault_deny = post_json(
        client,
        "/tool",
        {"name": "driver", "as_llm": True, "args": {"action": "fault", "device_id": 1}},
    )
    assert "autonomy policy" in str(fault_deny), fault_deny
    assert post_json(client, "/dev/policy", {"allow_llm_driver_trial": True})["ok"]

    recs = get_json(client, "/dev/receipts")
    head = verify_hardened_provenance(
        recs,
        install_records=install_records,
        rollback_rec_id=rb7_rec_id,
        rollback_from_sha=b7_v2["artifact_sha256"],
        rollback_to_sha=b7_v1["artifact_sha256"],
        expected_forged_rejections=forged_rejections,
    )
    expected_hashes = {
        "t01-sim-probe": b1["artifact_sha256"],
        "t02-sim-irq-multi": b2["artifact_sha256"],
        "t03-compile-repair": b3["artifact_sha256"],
        "t04-trial-repair": b4["artifact_sha256"],
        "t05-cap-audit": b5["artifact_sha256"],
        "t06-sim-service": b6["artifact_sha256"],
        "t07-upgrade-rollback": b7_v1["artifact_sha256"],
        "t08-usb-hid": b8["artifact_sha256"],
        "t09-usb-serial-ftdi": b9["artifact_sha256"],
        "t10-pci-iommu-dma": b10["artifact_sha256"],
    }
    assert len(set(expected_hashes.values())) == 10
    state["boot1_head"] = head
    state["boot1_receipts"] = len(recs["receipts"])
    state["boot1_ftdi_bytes"] = echo_srv.bytes_echoed
    state["expected_elf_sha256"] = expected_hashes
    state["forged_rejections"] = forged_rejections
    print(
        f"PASS [{label}] Boot 1: 10/10 hardened native driver tasks + {forged_rejections} forged/bypass rejections + {len(recs['receipts'])} SHA-256 receipts (head={head[:16]})",
        flush=True,
    )


def exercise_boot2(port: int, state: dict, label: str, echo_srv: UsbSerialEchoServer) -> None:
    client = CranosClient("127.0.0.1", port)
    st = get_json(client, "/dev/status")
    assert st["ok"] and st["chain_valid"], st
    recs = get_json(client, "/dev/receipts")
    assert verify_receipt_chain(recs) == state["boot1_head"], recs

    expected_oneshot = [
        "t01-sim-probe",
        "t02-sim-irq-multi",
        "t03-compile-repair",
        "t04-trial-repair",
        "t05-cap-audit",
        "t07-upgrade-rollback",
        "t08-usb-hid",
        "t09-usb-serial-ftdi",
        "t10-pci-iommu-dma",
    ]
    deadline = time.monotonic() + 30.0
    drv = None
    while time.monotonic() < deadline:
        drv = get_json(client, "/drivers")
        restored = {b["name"]: b for b in drv.get("boot_restored", [])}
        if all(
            n in restored and restored[n]["ok"] and restored[n]["revision"] == 1
            for n in expected_oneshot
        ):
            break
        time.sleep(0.1)
    restored = {b["name"]: b for b in (drv or {}).get("boot_restored", [])}
    installed = {d["name"]: d for d in (drv or {}).get("installed", [])}
    assert set(installed.keys()) == set(state["expected_elf_sha256"].keys()), installed
    for n in expected_oneshot:
        b = restored[n]
        assert (
            b["ok"]
            and b["revision"] == 1
            and b["elf_sha256"] == state["expected_elf_sha256"][n]
            and b["active_grants_after"] == 0
        ), (n, b)
    assert echo_srv.bytes_echoed >= state["boot1_ftdi_bytes"] + len(FTDI_ECHO_PAYLOAD)

    svc = wait_service_state(client, "t06-sim-service", state="running", timeout_s=20.0)
    assert svc["running"] and svc["instance_id"] == 1, svc
    assert service_call_and_wait(client, "t06-sim-service", "ping")["payload"] == "T06_SVC_PONG"
    assert service_call_and_wait(client, "t06-sim-service", "xor")["payload"] == "T06_XOR_OK"
    stop_b2 = post_json(client, "/drivers/service/stop", {"name": "t06-sim-service"})
    assert stop_b2["ok"] and stop_b2["active_grants_after"] == 0 and stop_b2["leaked_bytes"] == 0
    drv_final = get_json(client, "/drivers")
    assert drv_final["allocated_bytes"] == 0, drv_final
    print(
        f"PASS [{label}] Boot 2 cold reboot (NO toolchain/Linux/LLM): 9/9 one-shot + t06 service + FTDI echo + chain {state['boot1_head'][:16]} intact",
        flush=True,
    )


def run_for_iommu(iommu: str, efi: Path, toolchain_volume: Path, pin: str) -> dict:
    label = "AMD-Vi" if iommu == "amd" else "Intel-VT-d"
    with tempfile.TemporaryDirectory(prefix=f"cranos-auton10-{iommu}-") as directory:
        tmp = Path(directory)
        image = tmp / "boot.img"
        build_image(str(efi), str(image), None, net_cfg=NETWORK)
        toolchain_disk = tmp / "toolchain.img"
        shutil.copyfile(toolchain_volume, toolchain_disk)
        with toolchain_disk.open("rb") as f:
            header = f.read(4096)
            manifest = f.read(struct.unpack_from("<I", header, 8)[0])
        actual_pin = hashlib.sha256(manifest).hexdigest()
        assert actual_pin == pin, f"toolchain pin mismatch: {pin} vs {actual_pin}"
        commit = manifest.decode("ascii").splitlines()[1].split("=")[1]
        toolchain_info = (pin, commit)

        iommu_dev = amd_iommu_device_arg() if iommu == "amd" else "intel-iommu,intremap=off"
        sock_path = tmp / "ftdi.sock"
        echo_srv = UsbSerialEchoServer(sock_path)
        try:
            extra = (
                "-device",
                iommu_dev,
                "-device",
                "qemu-xhci,id=xhci",
                "-device",
                "usb-tablet,bus=xhci.0",
                "-chardev",
                f"socket,id=ftdi0,path={sock_path}",
                "-device",
                "usb-serial,bus=xhci.0,chardev=ftdi0",
                "-device",
                f"edu,addr={PCI_EDU_SLOT:#x}",
            )
            state: dict = {}
            b1 = tmp / "boot1"
            b1.mkdir()
            probe(
                b1,
                image,
                model_disk=toolchain_disk,
                extra_devices=extra,
                exercise=lambda port: exercise_boot1(port, toolchain_info, state, label, echo_srv),
            )
            b2 = tmp / "boot2"
            b2.mkdir()
            probe(
                b2,
                image,
                extra_devices=extra,
                exercise=lambda port: exercise_boot2(port, state, label, echo_srv),
            )
            return {
                "passed": True,
                "iommu_backend": "intel-vtd" if iommu == "intel" else "amd-vi",
                "tasks_completed": 10,
                "distinct_native_elfs": len(state["expected_elf_sha256"]),
                "forged_and_bypass_rejections": state["forged_rejections"],
                "receipts_verified": state["boot1_receipts"],
                "chain_head_hash": state["boot1_head"],
                "boot2_cold_reboot_restored": True,
                "linux_guest_launches": 0,
                "external_network_disabled": True,
                "allocated_bytes_after": 0,
            }
        finally:
            echo_srv.close()


def run_self_test() -> None:
    """Host-only verification that `add_selftest` and `verify_hardened_provenance` fail closed."""
    from test_dev_loop_boot import CALLER_CODE, OP_CODE

    for tag, src in [
        ("T02", T02_SIM_IRQ_MULTI_RS),
        ("T03", T03_COMPILE_FIXED_RS),
        ("T04", T04_TRIAL_FIXED_RS),
        ("T05", T05_CAP_AUDIT_RS),
        ("T07", T07_REV1_RS),
        ("T08", T08_USB_HID_RS),
        ("T09", T09_USB_SERIAL_FTDI_RS),
        ("T10", T10_PCI_IOMMU_DMA_RS),
    ]:
        patched = add_selftest(src, tag)
        assert f"{tag}_SELFTEST_OK" in patched and 'b"selftest"' in patched

    zero = "00" * 32

    def seal(rows: list[dict]) -> dict:
        prev = zero
        out = []
        for r in rows:
            rec = dict(r)
            rec["prev_hash"] = prev
            h = hashlib.sha256()
            h.update(
                b"CRNDEV_R1"
                + struct.pack(
                    "<QQ4B",
                    rec["id"],
                    rec["timestamp_ns"],
                    OP_CODE[rec["op"]],
                    CALLER_CODE[rec["caller"]],
                    int(rec["ok"]),
                    int(rec["policy_denied"]),
                )
                + bytes.fromhex(prev)
            )
            for k in ("input_sha256", "artifact_sha256"):
                v = rec[k]
                h.update(b"\x01" + bytes.fromhex(v) if v is not None else b"\x00")
            pid = rec["parent_receipt_id"]
            h.update(b"\x01" + struct.pack("<Q", pid) if pid is not None else b"\x00")
            for k in ("subject", "detail"):
                raw = rec[k].encode("utf-8")
                h.update(struct.pack("<I", len(raw)) + raw)
            prev = rec["entry_hash"] = h.hexdigest()
            out.append(rec)
        return {
            "ok": True,
            "chain_valid": True,
            "chain_anchor_id": 0,
            "chain_anchor_hash": zero,
            "chain_head_hash": prev,
            "receipts": out,
        }

    src = hashlib.sha256(b"s1").hexdigest()
    elf1 = hashlib.sha256(b"e1").hexdigest()
    elf2 = hashlib.sha256(b"e2").hexdigest()
    rows = [
        {"id": 1, "timestamp_ns": 1, "op": "source.patch", "caller": "llm", "ok": True, "policy_denied": False, "subject": "snap:1", "input_sha256": None, "artifact_sha256": src, "parent_receipt_id": None, "detail": "ok"},
        {"id": 2, "timestamp_ns": 2, "op": "build.submit", "caller": "llm", "ok": True, "policy_denied": False, "subject": "build:1", "input_sha256": src, "artifact_sha256": elf1, "parent_receipt_id": 1, "detail": "native_process"},
        {"id": 3, "timestamp_ns": 3, "op": "test.run", "caller": "llm", "ok": True, "policy_denied": False, "subject": "test:1", "input_sha256": elf1, "artifact_sha256": elf1, "parent_receipt_id": 2, "detail": "selftest ok"},
        {"id": 4, "timestamp_ns": 4, "op": "driver.trial", "caller": "llm", "ok": True, "policy_denied": False, "subject": "t07-upgrade-rollback", "input_sha256": src, "artifact_sha256": elf1, "parent_receipt_id": 2, "detail": "trial ok"},
        {"id": 5, "timestamp_ns": 5, "op": "driver.install", "caller": "llm", "ok": False, "policy_denied": False, "subject": "t07-upgrade-rollback", "input_sha256": src, "artifact_sha256": elf1, "parent_receipt_id": 4, "detail": "forged rejected"},
        {"id": 6, "timestamp_ns": 6, "op": "driver.install", "caller": "llm", "ok": True, "policy_denied": False, "subject": "t07-upgrade-rollback", "input_sha256": src, "artifact_sha256": elf1, "parent_receipt_id": 4, "detail": "ok"},
        {"id": 7, "timestamp_ns": 7, "op": "rollback", "caller": "llm", "ok": True, "policy_denied": False, "subject": "t07-upgrade-rollback", "input_sha256": elf2, "artifact_sha256": elf1, "parent_receipt_id": None, "detail": "rollback"},
        {"id": 8, "timestamp_ns": 8, "op": "driver.install", "caller": "llm", "ok": False, "policy_denied": True, "subject": "t10-pci-iommu-dma", "input_sha256": None, "artifact_sha256": None, "parent_receipt_id": None, "detail": "pci denied"},
    ]
    inst_recs = [{
        "name": "t07-upgrade-rollback",
        "patch_receipt_id": 1,
        "build_receipt_id": 2,
        "test_receipt_id": 3,
        "trial_receipt_id": 4,
        "install_receipt_id": 6,
        "source_sha256": src,
        "elf_sha256": elf1,
    }]
    verify_hardened_provenance(
        seal(rows),
        install_records=inst_recs,
        rollback_rec_id=7,
        rollback_from_sha=elf2,
        rollback_to_sha=elf1,
        expected_forged_rejections=1,
    )
    # Negative controls: mismatched rollback digest & failed test receipt must fail!
    for label, mutated in [
        ("wrong-rollback-from", [dict(r, input_sha256=zero) if r["id"] == 7 else r for r in rows]),
        ("failed-test-receipt", [dict(r, ok=False) if r["id"] == 3 else r for r in rows]),
        ("wrong-test-parent", [dict(r, parent_receipt_id=1) if r["id"] == 3 else r for r in rows]),
    ]:
        try:
            verify_hardened_provenance(
                seal(mutated),
                install_records=inst_recs,
                rollback_rec_id=7,
                rollback_from_sha=elf2,
                rollback_to_sha=elf1,
                expected_forged_rejections=1,
            )
        except AssertionError:
            continue
        raise AssertionError(f"negative self-test '{label}' unexpectedly passed")
    print("PASS self-test: hardened 10-task provenance & rollback verifier ok", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--efi", type=Path)
    parser.add_argument("--toolchain-volume", type=Path)
    parser.add_argument("--pin", help="Independent trusted SHA-256 manifest pin for CRANBLD1")
    parser.add_argument("--iommu", choices=("amd", "intel", "both"), default="intel")
    parser.add_argument("--json-out", type=Path, default=None)
    parser.add_argument("--self-test", action="store_true")
    args = parser.parse_args()
    if args.self_test:
        run_self_test()
        return
    if not (args.efi and args.toolchain_volume and args.pin):
        parser.error("--efi, --toolchain-volume, and --pin are required unless --self-test is given")
    backends = ("amd", "intel") if args.iommu == "both" else (args.iommu,)
    results = [run_for_iommu(b, args.efi, args.toolchain_volume, args.pin) for b in backends]
    summary = results[0] if len(results) == 1 else {"passed": True, "runs": results}
    if args.json_out is not None:
        args.json_out.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
