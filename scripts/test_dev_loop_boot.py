#!/usr/bin/env python3
"""Verify Track F Stage 5b: structured 11-op autonomous LLM development API, user-authorized
autonomy policy (immutable by LLM), immutable SHA-256 source snapshots, and tamper-evident
hash-chained two-bank ESP kernel receipt ledger (`CRNDEV01`, `/esp/CRANDEV0.DAT` / `CRANDEV1.DAT`).

Boot 1:
- Verifies `/dev/status` starts with `chain_valid == true` and fail-closed default `AutonomyPolicy`
  (`allow_llm_driver_install == false`, `allow_llm_pci_driver_install == false`,
  `allow_llm_kernel_trial == false`, `allow_llm_kernel_promote == false`).
- Exercises structured LLM operations via `/dev/llm_op` (hardcoded `DevCaller::Llm`) and the `dev`
  LLM tool via `/tool`:
  1. `hardware.inspect` -> live PCI/IOMMU/boot-slot inventory + chained receipt.
  2. `source.patch` -> immutable SHA-256 source snapshot (rejects path traversal `../evil.rs`).
  3. `source.search` -> locates symbols inside immutable snapshot + chained receipt.
  4. `build.submit` + `build.status` -> submits snapshot to backend-independent build service
     (compiles natively via `bin/rustc` + `bin/ld` when `--toolchain-volume` is supplied, or
     verifies explicit structured failure receipt without launching Linux when absent).
  5. `test.run` -> runs built/staged ELF inside an isolated headless worker with zero grants and
     verifies `exit_code == 0` + chained receipt bound to `artifact_sha256`.
  6. `driver.trial` -> trials an isolated Ring-3 SimDevice driver + verifies kernel-issued passing
     `driver.trial` receipt.
  7. Policy boundary enforcement: LLM attempts `driver.install`, `kernel.trial`, and
     `kernel.promote` under default policy -> ALL rejected HTTP 403 and recorded as
     `policy_denied == true` receipts in the hash chain; LLM `dev` tool rejects unknown/shell ops.
  8. User authorizes routine non-PCI driver installs (`POST /dev/policy` ->
     `allow_llm_driver_install: true`), keeping `allow_llm_pci_driver_install`, `kernel_trial`, and
     `kernel_promote` false.
  9. LLM retries `driver.install` -> succeeds, persists driver + chained receipt linked to the
     passing `driver.trial` receipt (`parent_receipt_id`). Untrialed driver install still fails
     closed; `kernel.trial` and `kernel.promote` remain HTTP 403 denied.
  10. Independently recomputes every SHA-256 `entry_hash` and `prev_hash` in Python across the
      entire `/dev/receipts` chain and asserts 100% cryptographic integrity.

Boot 2 (cold reboot on same ESP, NO toolchain disk, NO LLM):
- Verifies `AutonomyPolicy` (`allow_llm_driver_install == true`, `revision == 1`), every receipt,
  and the exact `chain_head_hash` restored intact from two-bank ESP storage (`CRANDEV0.DAT` /
  `CRANDEV1.DAT`), and verifies the LLM-installed driver auto-verified without LLM.
- Exercises `rollback` (`target: "kernel"` and `target: "driver"`) and verifies chained rollback
  receipts preserve unbroken SHA-256 chain integrity.
"""
import argparse
import hashlib
from pathlib import Path
import shutil
import struct
import tempfile
import time

from cranos_ctl import CranosClient
from make_usb_image import build_image
from test_iommu_boot import get_json, post_json, wait_driver_job
from test_task_boot import probe

NETWORK = "ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3"

NATIVE_SIM_DRIVER_RS = r"""#![no_std]
#![no_main]
extern crate cranos_hosted;

use cranos_hosted::sys;

const SYS_DRV_OP: u64 = 18;
const OP_INFO: u64 = 1;
const OP_REG_READ: u64 = 2;
const OP_REG_WRITE: u64 = 3;
const OP_IRQ_POLL: u64 = 4;
const SIM_VENDOR_ID: i64 = 0x4352_5349;
const SIM_CTRL_ARM_IRQ: u64 = 2;
const SIM_CMD_XOR: u32 = 0xA5A5_5A5A;

fn drv(h: u64, op: u64, a0: u64, a1: u64) -> i64 {
    unsafe { sys::syscall4(SYS_DRV_OP, h, op, a0, a1) }
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.boot")]
pub extern "C" fn _start(version: u64) -> ! {
    unsafe { cranos_hosted::run(version, main_entry) }
}

fn main_entry() -> i32 {
    let mut arg = [0u8; 32];
    let alen = sys::argv(1, &mut arg);
    if alen == 8 && &arg[..8] == b"selftest" {
        let _ = sys::write(1, b"NATIVE_SIM_SELFTEST_OK\n");
        return 0;
    }
    let mut info = [0u8; 24 * 8];
    let n = drv(0, OP_INFO, info.as_mut_ptr() as u64, info.len() as u64);
    if n < 24 {
        return 10;
    }
    let mut handle = 0u64;
    for chunk in info[..n as usize].chunks_exact(24) {
        if chunk[8] == 1 {
            handle = u64::from_le_bytes(chunk[0..8].try_into().unwrap());
            break;
        }
    }
    if handle == 0 {
        return 11;
    }
    if drv(handle, OP_REG_READ, 0, 0) != SIM_VENDOR_ID {
        return 12;
    }
    if drv(handle, OP_REG_WRITE, 2, SIM_CTRL_ARM_IRQ) != 0 {
        return 13;
    }
    let cmd = 0x55AA_1234u32;
    if drv(handle, OP_REG_WRITE, 3, u64::from(cmd)) != 0 {
        return 14;
    }
    if drv(handle, OP_REG_READ, 4, 0) != i64::from(cmd ^ SIM_CMD_XOR) {
        return 15;
    }
    if drv(handle, OP_IRQ_POLL, 0, 0) != 1 {
        return 16;
    }
    if drv(handle, OP_IRQ_POLL, 0, 0) != 0 {
        return 17;
    }
    let _ = sys::write(1, b"NATIVE_SIM_DRV_OK\n");
    0
}
"""

OP_CODE = {
    "hardware.inspect": 1,
    "source.search": 2,
    "source.patch": 3,
    "build.submit": 4,
    "build.status": 5,
    "test.run": 6,
    "driver.trial": 7,
    "driver.install": 8,
    "kernel.trial": 9,
    "kernel.promote": 10,
    "rollback": 11,
}
CALLER_CODE = {"user": 1, "llm": 2}


def verify_receipt_chain(receipts_payload: dict) -> str:
    """Independently recomputes SHA-256 `CRNDEV_R1` hash chain across every kernel receipt."""
    assert receipts_payload["ok"] and receipts_payload["chain_valid"], receipts_payload
    prev = bytes.fromhex(receipts_payload["chain_anchor_hash"])
    last_id = int(receipts_payload["chain_anchor_id"])
    for r in receipts_payload["receipts"]:
        assert r["id"] > last_id, (last_id, r)
        assert bytes.fromhex(r["prev_hash"]) == prev, r
        h = hashlib.sha256()
        h.update(b"CRNDEV_R1")
        h.update(struct.pack("<QQ", r["id"], r["timestamp_ns"]))
        h.update(
            bytes(
                [
                    OP_CODE[r["op"]],
                    CALLER_CODE[r["caller"]],
                    1 if r["ok"] else 0,
                    1 if r["policy_denied"] else 0,
                ]
            )
        )
        h.update(prev)
        for key in ("input_sha256", "artifact_sha256"):
            if r[key] is None:
                h.update(b"\x00")
            else:
                h.update(b"\x01")
                h.update(bytes.fromhex(r[key]))
        if r["parent_receipt_id"] is None:
            h.update(b"\x00")
        else:
            h.update(b"\x01")
            h.update(struct.pack("<Q", r["parent_receipt_id"]))
        subj = r["subject"].encode("utf-8")
        det = r["detail"].encode("utf-8")
        h.update(struct.pack("<I", len(subj)) + subj)
        h.update(struct.pack("<I", len(det)) + det)
        computed = h.hexdigest()
        assert computed == r["entry_hash"], (computed, r)
        prev = bytes.fromhex(computed)
        last_id = r["id"]
    assert prev.hex() == receipts_payload["chain_head_hash"], (prev.hex(), receipts_payload)
    return prev.hex()


def wait_dev_build(client: CranosClient, build_id: int, timeout_s: float = 30.0) -> dict:
    deadline = time.monotonic() + timeout_s
    last = None
    while time.monotonic() < deadline:
        last = post_json(client, "/dev/llm_op", {"op": "build.status", "build_id": build_id})
        if not last.get("running"):
            return last
        time.sleep(0.1)
    raise AssertionError(f"dev build {build_id} did not finish: {last}")


def wait_dev_test(client: CranosClient, test_id: int, timeout_s: float = 20.0) -> dict:
    deadline = time.monotonic() + timeout_s
    last = None
    while time.monotonic() < deadline:
        last = get_json(client, f"/dev/test?id={test_id}")
        if not last.get("running"):
            return last
        time.sleep(0.1)
    raise AssertionError(f"dev test {test_id} did not finish: {last}")


def wait_scan(client: CranosClient, ident: int, timeout_s: float = 180.0) -> dict:
    deadline = time.monotonic() + timeout_s
    last = None
    while time.monotonic() < deadline:
        last = get_json(client, f"/build/toolchain/status?id={ident}")
        if last.get("state") != "running":
            return last
        time.sleep(0.05)
    raise AssertionError(f"toolchain scan {ident} timed out: {last}")


def exercise_boot1(
    port: int,
    driver_sha: str,
    state: dict,
    toolchain_info: tuple[str, str] | None = None,
):
    client = CranosClient("127.0.0.1", port)

    if toolchain_info is not None:
        pin, commit = toolchain_info
        scan = post_json(client, "/build/toolchain/verify", {"sha256": pin, "commit": commit})
        st_scan = wait_scan(client, scan["id"])
        assert st_scan["state"] == "verified", st_scan
        assert st_scan["result"]["compiler_present"] and st_scan["result"]["linker_present"], st_scan

    # 0. Verify clean initial fail-closed autonomy policy and valid chain.
    st0 = get_json(client, "/dev/status")
    assert st0["ok"] and st0["chain_valid"] and st0["receipts_count"] == 0, st0
    p0 = st0["policy"]
    assert p0["allow_llm_build_and_test"] is True and p0["allow_llm_driver_trial"] is True, p0
    assert p0["allow_llm_driver_install"] is False and p0["allow_llm_pci_driver_install"] is False, p0
    assert p0["allow_llm_kernel_trial"] is False and p0["allow_llm_kernel_promote"] is False, p0
    assert p0["allow_llm_rollback"] is True and p0["revision"] == 0, p0

    # 1. `hardware.inspect` as LLM.
    hw = post_json(client, "/dev/llm_op", {"op": "hardware.inspect"})
    assert hw["ok"] and hw["op"] == "hardware.inspect" and len(hw["pci"]) >= 3, hw
    assert hw["receipt_id"] == 1, hw

    # 2. `source.patch`: rejects path traversal + invalid typed `parent_id`, then creates immutable snapshot.
    for bad_parent in ("bad", -1, 0, None):
        bad_pid = post_json(
            client,
            "/dev/llm_op",
            {"op": "source.patch", "parent_id": bad_parent, "files": {"src/a.rs": "fn f(){}"}},
            expected=400,
        )
        assert not bad_pid["ok"], (bad_parent, bad_pid)

    bad_patch = post_json(
        client,
        "/dev/llm_op",
        {"op": "source.patch", "files": {"../escape.rs": "fn main() {}"}},
        expected=422,
    )
    assert not bad_patch["ok"], bad_patch

    snap1 = post_json(
        client,
        "/dev/llm_op",
        {
            "op": "source.patch",
            "files": {
                "src/main.rs": (
                    NATIVE_SIM_DRIVER_RS
                    if toolchain_info is not None
                    else "fn main() { /* CRANOS_STAGE5B_DRIVER_MARKER */ }\n"
                ),
            },
        },
    )
    assert snap1["ok"] and snap1["snapshot_id"] == 1 and len(snap1["source_sha256"]) == 64, snap1
    src_sha = snap1["source_sha256"]

    # 3. `source.search`: finds marker inside immutable snapshot and does NOT silently fall back
    #    to latest when an unknown snapshot_id is requested.
    marker = "NATIVE_SIM_DRV_OK" if toolchain_info is not None else "CRANOS_STAGE5B_DRIVER_MARKER"
    srch = post_json(
        client,
        "/dev/llm_op",
        {"op": "source.search", "query": marker, "snapshot_id": 1},
    )
    assert srch["ok"] and len(srch["snapshot_hits"]) == 1, srch
    assert srch["snapshot_hits"][0]["path"] == "src/main.rs", srch
    srch_missing = post_json(
        client,
        "/dev/llm_op",
        {"op": "source.search", "query": marker, "snapshot_id": 999},
    )
    assert srch_missing["ok"] and len(srch_missing["snapshot_hits"]) == 0, srch_missing

    # 4. `build.submit` + `build.status`: reject invalid typed selectors (`snapshot_id` / `build_id`)
    #    and source_sha256 mismatch fail-closed, then submit valid snapshot; while a live native
    #    build is running, verify a duplicate `build.submit` returns 409 WITHOUT invalidating the
    #    running build or its published artifact!
    for bad_sel in ("bad", -1, 0, None):
        bad_bs = post_json(
            client,
            "/dev/llm_op",
            {"op": "build.submit", "snapshot_id": bad_sel},
            expected=400,
        )
        assert not bad_bs["ok"], (bad_sel, bad_bs)
        bad_st = post_json(
            client,
            "/dev/llm_op",
            {"op": "build.status", "build_id": bad_sel},
            expected=400,
        )
        assert not bad_st["ok"], (bad_sel, bad_st)

    bad_build = post_json(
        client,
        "/dev/llm_op",
        {"op": "build.submit", "snapshot_id": 1, "source_sha256": "0" * 64},
        expected=422,
    )
    assert not bad_build["ok"], bad_build

    sub = post_json(
        client,
        "/dev/llm_op",
        {"op": "build.submit", "snapshot_id": 1, "source_sha256": src_sha},
    )
    assert sub["ok"] and sub["backend"] == "native_process" and sub["build_id"] >= 1, sub
    if toolchain_info is not None:
        dup = post_json(
            client,
            "/dev/llm_op",
            {"op": "build.submit", "snapshot_id": 1, "source_sha256": src_sha},
            expected=409,
        )
        assert not dup["ok"], dup
    b_res = wait_dev_build(client, sub["build_id"], timeout_s=180.0 if toolchain_info else 30.0)
    assert b_res["source_sha256"] == src_sha and b_res["receipt_id"] is not None, b_res
    assert b_res["allocated_bytes"] == 0, b_res
    if toolchain_info is not None:
        assert b_res["ok"] and b_res["artifact_name"] == "app.elf" and b_res["artifact_sha256"], b_res
        native_build_id = sub["build_id"]
        native_build_receipt_id = b_res["receipt_id"]
        native_sha = b_res["artifact_sha256"]
        # Run 0-grant `test.run` on the natively compiled ELF!
        nt_sub = post_json(
            client,
            "/dev/llm_op",
            {
                "op": "test.run",
                "build_id": native_build_id,
                "artifact": "app.elf",
                "artifact_sha256": native_sha,
                "args": ["drv", "selftest"],
            },
        )
        assert nt_sub["ok"] and nt_sub["artifact_sha256"] == native_sha, nt_sub
        nt_res = wait_dev_test(client, nt_sub["test_id"])
        assert (
            nt_res["ok"]
            and nt_res["exit_code"] == 0
            and "NATIVE_SIM_SELFTEST_OK" in nt_res["stdout"]
            and nt_res["allocated_bytes"] == 0
        ), nt_res
    else:
        native_build_id = None
        native_build_receipt_id = None

    # 5. `test.run`: executes DRVPROBE.ELF inside isolated headless worker with zero grants.
    #    First verifies a passing 0-grant test (`noop` -> exit 0, ok == True), then verifies a
    #    failing 0-grant test (`invalid_1000` -> non-zero exit, ok == False) so kernel receipts
    #    faithfully record both passing and failing test outcomes.
    t_sub = post_json(
        client,
        "/dev/llm_op",
        {
            "op": "test.run",
            "elf": "DRVPROBE.ELF",
            "artifact_sha256": driver_sha,
            "args": ["drvprobe", "noop"],
        },
    )
    assert t_sub["ok"] and t_sub["artifact_sha256"] == driver_sha, t_sub
    t_res = wait_dev_test(client, t_sub["test_id"])
    assert (
        t_res["ok"]
        and t_res["exit_code"] == 0
        and t_res["receipt_id"] is not None
        and t_res["allocated_bytes"] == 0
    ), t_res

    t_fail_sub = post_json(
        client,
        "/dev/llm_op",
        {
            "op": "test.run",
            "elf": "DRVPROBE.ELF",
            "artifact_sha256": driver_sha,
            "args": ["drvprobe", "invalid_1000"],
        },
    )
    assert t_fail_sub["ok"], t_fail_sub
    t_fail = wait_dev_test(client, t_fail_sub["test_id"])
    assert (
        not t_fail["ok"]
        and t_fail["exit_code"] != 0
        and t_fail["receipt_id"] is not None
        and t_fail["allocated_bytes"] == 0
    ), t_fail

    # Verify runaway `test.run` (`spin`) rejects malformed cancel `id` selectors (WITHOUT killing
    # the live job!) and then cancels cleanly in <100 ms with 0 leaked worker pages on valid id.
    t_spin = post_json(
        client,
        "/dev/llm_op",
        {
            "op": "test.run",
            "elf": "DRVPROBE.ELF",
            "artifact_sha256": driver_sha,
            "args": ["drvprobe", "spin"],
        },
    )
    assert t_spin["ok"] and t_spin["running"], t_spin
    for bad_cancel_id in ("bad", -1, 0, None):
        rej_c = post_json(
            client,
            "/dev/cancel",
            {"kind": "test", "id": bad_cancel_id},
            expected=400,
        )
        assert not rej_c["ok"], (bad_cancel_id, rej_c)
    still_running = get_json(client, f"/dev/test?id={t_spin['test_id']}")
    assert still_running["running"] is True, still_running
    t0 = time.monotonic()
    cancel_res = post_json(client, "/dev/cancel", {"kind": "test", "id": t_spin["test_id"]})
    cancel_ms = (time.monotonic() - t0) * 1000.0
    assert (
        cancel_res["ok"]
        and cancel_res["cancelled"]
        and cancel_res["allocated_bytes"] == 0
        and cancel_ms < 100.0
    ), (cancel_ms, cancel_res)

    # 6. `driver.trial`: enforce authoritative source provenance!
    #    - External ESP binary (`DRVPROBE.ELF`) MUST NOT acquire a build's `source_sha256` (422).
    #    - Native `build_id` trial MUST reject mismatched `source_sha256` (422) and auto-derive
    #      authoritative `source_sha256` + `parent_receipt_id` from the build report!
    forged_esp_trial = post_json(
        client,
        "/dev/llm_op",
        {
            "op": "driver.trial",
            "name": "forged-lineage",
            "revision": 1,
            "elf": "DRVPROBE.ELF",
            "source_sha256": src_sha,
            "device": {"kind": "sim", "device_id": 1},
            "capabilities": [
                {"kind": "sim_device", "device_id": 1, "max_regs": 8, "allow_write": True},
                {"kind": "irq_notify", "device_id": 1},
            ],
            "args": ["drvprobe", "sim_probe", "1"],
        },
        expected=422,
    )
    assert not forged_esp_trial["ok"] and "external ESP binary" in forged_esp_trial["error"], forged_esp_trial

    if native_build_id is not None:
        mismatched_src = post_json(
            client,
            "/dev/llm_op",
            {
                "op": "driver.trial",
                "name": "bad-src-build",
                "revision": 1,
                "build_id": native_build_id,
                "artifact": "app.elf",
                "source_sha256": "f" * 64,
                "device": {"kind": "sim", "device_id": 1},
                "capabilities": [
                    {"kind": "sim_device", "device_id": 1, "max_regs": 8, "allow_write": True},
                    {"kind": "irq_notify", "device_id": 1},
                ],
                "args": ["drv", "run"],
            },
            expected=422,
        )
        assert not mismatched_src["ok"] and "authoritative build source" in mismatched_src["error"], mismatched_src

    trial_rev1_req = {
        "op": "driver.trial",
        "name": "devloop-sim",
        "revision": 1,
        "device": {"kind": "sim", "device_id": 1},
        "capabilities": [
            {"kind": "sim_device", "device_id": 1, "max_regs": 8, "allow_write": True},
            {"kind": "irq_notify", "device_id": 1},
        ],
    }
    if native_build_id is not None:
        trial_rev1_req["build_id"] = native_build_id
        trial_rev1_req["artifact"] = "app.elf"
        trial_rev1_req["args"] = ["drv", "run"]
    else:
        trial_rev1_req["elf"] = "DRVPROBE.ELF"
        trial_rev1_req["args"] = ["drvprobe", "sim_probe", "1"]
    tr = post_json(client, "/dev/llm_op", trial_rev1_req)
    tr_done = wait_driver_job(client, tr["id"])
    assert tr_done["ok"] and tr_done["passed"], tr_done

    # 7. Default policy MUST reject LLM `driver.install`, `kernel.trial`, `kernel.promote` (403)
    #    and record `policy_denied == true` receipts in the chain!
    for denied_payload in (
        {"op": "driver.install", "name": "devloop-sim", "revision": 1},
        {"op": "kernel.trial", "arm_existing": True, "tries": 2},
        {"op": "kernel.promote"},
    ):
        rej = post_json(client, "/dev/llm_op", denied_payload, expected=403)
        assert not rej["ok"] and "autonomy policy" in rej["error"], (denied_payload, rej)

    # Unknown/shell op rejected fail-closed; `dev` LLM tool enforces `DevCaller::Llm`, and
    # legacy `driver` + `boot_slots` tools under `as_llm: true` (matching `llm_session`) CANNOT
    # bypass `AutonomyPolicy` either!
    bad_op = post_json(client, "/dev/llm_op", {"op": "shell.exec"}, expected=400)
    assert not bad_op["ok"], bad_op
    tool_deny = post_json(
        client,
        "/tool",
        {"tool": "dev", "args": {"op": "kernel.promote"}},
    )
    assert tool_deny["ok"] and "autonomy policy" in str(tool_deny), tool_deny
    for bypass_payload in (
        {"name": "driver", "as_llm": True, "args": {"action": "install", "name": "devloop-sim"}},
        {"name": "boot_slots", "as_llm": True, "args": {"action": "arm_last", "tries": 1}},
        {"name": "boot_slots", "as_llm": True, "args": {"action": "promote"}},
    ):
        bypass_res = post_json(client, "/tool", bypass_payload)
        assert bypass_res["ok"] and "autonomy policy" in str(bypass_res), (bypass_payload, bypass_res)

    # Strict validation on `kernel.trial` rejects invalid `tries: 0` even for User caller.
    bad_tries = post_json(
        client,
        "/dev/op",
        {"op": "kernel.trial", "arm_existing": True, "tries": 0},
        expected=400,
    )
    assert not bad_tries["ok"] and "tries" in bad_tries["error"], bad_tries

    # 8. User pre-authorizes routine non-PCI driver installs via trusted `POST /dev/policy`.
    pol_upd = post_json(
        client,
        "/dev/policy",
        {"allow_llm_driver_install": True},
    )
    assert pol_upd["ok"] and pol_upd["policy"]["allow_llm_driver_install"] is True, pol_upd
    assert pol_upd["policy"]["allow_llm_kernel_trial"] is False, pol_upd
    assert pol_upd["policy"]["revision"] == 1, pol_upd

    # 9. LLM retries `driver.install` -> SUCCEEDS and links to passing `driver.trial` receipt!
    inst_req1 = {"op": "driver.install", "name": "devloop-sim", "revision": 1}
    if native_build_id is not None:
        inst_req1["source_sha256"] = src_sha
    inst = post_json(client, "/dev/llm_op", inst_req1)
    assert inst["ok"] and inst.get("receipt_id"), inst

    # Untrialed driver install still fails closed (cannot forge trial receipt).
    untr = post_json(
        client,
        "/dev/llm_op",
        {"op": "driver.install", "name": "forged-driver", "revision": 1},
        expected=422,
    )
    assert not untr["ok"] and "no passing trial receipt" in untr["error"], untr

    # Boot-critical `kernel.trial` still forbidden for LLM.
    kt_rej = post_json(
        client,
        "/dev/llm_op",
        {"op": "kernel.trial", "arm_existing": True},
        expected=403,
    )
    assert not kt_rej["ok"], kt_rej

    # Trial & install rev=2 so Boot 2 can test `rollback` from rev=2 -> rev=1!
    trial_rev2_req = {
        "op": "driver.trial",
        "name": "devloop-sim",
        "revision": 2,
        "device": {"kind": "sim", "device_id": 1},
        "capabilities": [
            {"kind": "sim_device", "device_id": 1, "max_regs": 8, "allow_write": True},
            {"kind": "irq_notify", "device_id": 1},
        ],
    }
    if native_build_id is not None:
        trial_rev2_req["build_id"] = native_build_id
        trial_rev2_req["artifact"] = "app.elf"
        trial_rev2_req["args"] = ["drv", "run"]
    else:
        trial_rev2_req["elf"] = "DRVPROBE.ELF"
        trial_rev2_req["args"] = ["drvprobe", "sim_probe", "2"]
    tr2 = post_json(client, "/dev/llm_op", trial_rev2_req)
    assert wait_driver_job(client, tr2["id"])["passed"]
    inst_req2 = {"op": "driver.install", "name": "devloop-sim", "revision": 2}
    if native_build_id is not None:
        inst_req2["source_sha256"] = src_sha
    inst2 = post_json(client, "/dev/llm_op", inst_req2)
    assert inst2["ok"], inst2

    # 10. Verify complete SHA-256 hash chain AND authoritative provenance linkage independently!
    recs = get_json(client, "/dev/receipts")
    head = verify_receipt_chain(recs)
    denied_ops = [r["op"] for r in recs["receipts"] if r["policy_denied"]]
    assert "driver.install" in denied_ops and "kernel.trial" in denied_ops and "kernel.promote" in denied_ops, denied_ops
    trial_recs = [r for r in recs["receipts"] if r["op"] == "driver.trial" and r["ok"]]
    assert len(trial_recs) == 2, trial_recs
    if native_build_id is not None:
        assert all(
            r["input_sha256"] == src_sha and r["parent_receipt_id"] == native_build_receipt_id
            for r in trial_recs
        ), trial_recs
    else:
        assert all(
            r["input_sha256"] is None and r["parent_receipt_id"] is None for r in trial_recs
        ), trial_recs
    install_recs = [r for r in recs["receipts"] if r["op"] == "driver.install" and r["ok"]]
    assert len(install_recs) == 2, install_recs
    assert trial_recs[0]["id"] != trial_recs[1]["id"], trial_recs
    assert install_recs[0]["parent_receipt_id"] == trial_recs[0]["id"], (trial_recs, install_recs)
    assert install_recs[1]["parent_receipt_id"] == trial_recs[1]["id"], (trial_recs, install_recs)

    state["boot1_head"] = head
    state["boot1_count"] = len(recs["receipts"])
    state["boot1_gen"] = recs["generation"]
    print(
        f"PASS [Boot 1] Stage 5b structured 11-op LLM dev API + policy gates + {len(recs['receipts'])} SHA-256 chained receipts (gen={recs['generation']}, head={head[:16]})",
        flush=True,
    )


def exercise_boot2(port: int, state: dict):
    client = CranosClient("127.0.0.1", port)

    # 1. Verify persisted policy + exact receipt ledger + exact chain_head_hash restored across reboot!
    st = get_json(client, "/dev/status")
    assert st["ok"] and st["chain_valid"], st
    assert st["policy"]["allow_llm_driver_install"] is True and st["policy"]["revision"] == 1, st
    assert st["policy"]["allow_llm_kernel_trial"] is False, st
    assert st["chain_head_hash"] == state["boot1_head"], (st, state)
    assert st["receipts_count"] == state["boot1_count"], (st, state)

    recs0 = get_json(client, "/dev/receipts")
    assert verify_receipt_chain(recs0) == state["boot1_head"]

    # Wait briefly for Boot 2 one-shot verification probe of LLM-installed `devloop-sim` rev=2.
    deadline = time.monotonic() + 15.0
    drv = None
    while time.monotonic() < deadline:
        drv = get_json(client, "/drivers")
        if any(b["name"] == "devloop-sim" and b["ok"] for b in drv.get("boot_restored", [])):
            break
        time.sleep(0.1)
    assert any(
        b["name"] == "devloop-sim" and b["revision"] == 2 and b["ok"]
        for b in drv.get("boot_restored", [])
    ), drv

    # 2. Exercise `rollback` (`target: "driver"` rev 2 -> rev 1) and `rollback` (`target: "kernel"`).
    rb_drv = post_json(
        client,
        "/dev/llm_op",
        {"op": "rollback", "target": "driver", "name": "devloop-sim"},
    )
    assert rb_drv["ok"] and rb_drv.get("receipt_id"), rb_drv
    rb_kern = post_json(
        client,
        "/dev/llm_op",
        {"op": "rollback", "target": "kernel"},
    )
    assert rb_kern["ok"] and rb_kern.get("receipt_id"), rb_kern

    recs1 = get_json(client, "/dev/receipts")
    head1 = verify_receipt_chain(recs1)
    assert len(recs1["receipts"]) == state["boot1_count"] + 2, recs1
    assert head1 != state["boot1_head"], head1
    print(
        f"PASS [Boot 2] Cold reboot restored policy+chain ({state['boot1_head'][:16]}), auto-verified devloop-sim rev=2 without LLM, and chained driver+kernel rollbacks ({head1[:16]})",
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--efi", required=True, type=Path)
    parser.add_argument("--driver", required=True, type=Path)
    parser.add_argument(
        "--toolchain-volume",
        type=Path,
        default=None,
        help="Optional CRANBLD1 native rustc+ld NVMe image to exercise full native build->test->trial->install->reboot",
    )
    args = parser.parse_args()
    driver_sha = hashlib.sha256(args.driver.read_bytes()).hexdigest()

    with tempfile.TemporaryDirectory(prefix="cranos-devloop-") as directory:
        tmp = Path(directory)
        image = tmp / "boot.img"
        build_image(
            str(args.efi),
            str(image),
            None,
            extra_esp_files=[("DRVPROBE.ELF", str(args.driver))],
            net_cfg=NETWORK,
        )
        toolchain_disk = None
        toolchain_info = None
        if args.toolchain_volume is not None:
            toolchain_disk = tmp / "toolchain.img"
            shutil.copyfile(args.toolchain_volume, toolchain_disk)
            with toolchain_disk.open("rb") as f:
                header = f.read(4096)
                manifest = f.read(struct.unpack_from("<I", header, 8)[0])
            pin = hashlib.sha256(manifest).hexdigest()
            commit = manifest.decode("ascii").splitlines()[1].split("=")[1]
            toolchain_info = (pin, commit)

        state: dict = {}
        b1 = tmp / "boot1"
        b1.mkdir()
        probe(
            b1,
            image,
            model_disk=toolchain_disk,
            exercise=lambda port: exercise_boot1(port, driver_sha, state, toolchain_info),
        )
        b2 = tmp / "boot2"
        b2.mkdir()
        probe(b2, image, exercise=lambda port: exercise_boot2(port, state))


if __name__ == "__main__":
    main()
