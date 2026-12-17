#!/usr/bin/env python3
"""KVM regression test for Track F Stage 5a: disposable CranOS candidate-kernel AMD SVM test guest.

Exercises:
1. Malformed low-half ELF (`LOWCAND.ELF`) rejected fail-closed with HTTP 422 before guest allocation.
2. Under non-SVM hosts (`svm.ready_for_vmrun == false`), `test.run` (`kind="kernel_guest"`) fails
   closed with HTTP 501 (never fakes a pass), and `kernel.trial` (`require_guest_test=true`) fails
   closed with HTTP 422 without modifying ESP Slot B.
3. Under AMD SVM hosts (`svm.ready_for_vmrun == true`, or `--require-svm`):
   - `BADCAND.ELF` (`ud2` triple fault) fails cleanly (`ok=false`, `arena_reclaimed=true`) with a
     durable failure receipt.
   - `HANGCAND.ELF` (`cli; jmp $`) is preempted cleanly within `timeout_ms` (`ok=false`,
     `arena_reclaimed=true`) without hanging the host desktop.
   - `GOODCAND.ELF` verifies higher-half execution, guarded higher-half stack, synthetic `BootInfo`
     magic, COM1 `[CANDIDATE_GUEST_OK]`, and `vmmcall(0xC4A0_00F0)` (`ok=true`,
     `arena_reclaimed=true`), producing a durable chained `test.run` receipt.
   - If `--kernel-elf` is provided, stages the real `cranos-kernel` ELF as `CRANOSB.ELF`, rejects
     `kernel.trial(arm_existing=true, require_guest_test=true)` before guest testing, boots the real
     `cranos-kernel` ELF inside the disposable AMD SVM guest (`[CANDIDATE_GUEST_OK]`), and then
     confirms `kernel.trial(arm_existing=true, require_guest_test=true)` succeeds with
     `parent_receipt_id` linked to the passing `kernel_guest` receipt.
"""

from __future__ import annotations

import argparse
import hashlib
import shutil
import struct
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from cranos_ctl import CranosClient
from make_usb_image import build_image
from test_iommu_boot import get_json, post_json
from test_native_compiler_boot import ROOT as TOOLCHAIN_ROOT, wait_scan
from test_task_boot import probe

NET_CFG = "ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3"
KERNEL_ENTRY_VA = 0xFFFF_FFFF_8000_1000

NATIVE_CANDIDATE_KERNEL_RS = r"""#![no_std]
#![no_main]
use core::arch::asm;
use core::panic::PanicInfo;

static MSG: &[u8] = b"[CANDIDATE_GUEST_OK]\n";
static mut BSS_SCRATCH: [u64; 16] = [0; 16];

unsafe extern "C" {
    static __bss_start: u8;
    static __bss_end: u8;
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.boot")]
pub extern "C" fn _start(boot_info: *const u64) -> ! {
    let magic = unsafe { *boot_info };
    let bss_start = (&raw const __bss_start) as usize;
    let bss_end = (&raw const __bss_end) as usize;
    unsafe { BSS_SCRATCH[0] = magic; }
    let ok = magic == 0x4352_414E_4F53_3031 && bss_end >= bss_start + 128;
    if ok {
        for &b in MSG {
            unsafe {
                asm!("out dx, al", in("dx") 0x3F8u16, in("al") b, options(nomem, nostack, preserves_flags));
            }
        }
    }
    let code: u32 = if ok { 0xC4A0_00F0 } else { 0xC4A0_00F1 };
    unsafe {
        asm!("vmmcall", in("eax") code, options(nomem, nostack));
        asm!("cli; hlt", options(noreturn));
    }
}

#[panic_handler]
fn panic(_: &PanicInfo) -> ! {
    unsafe {
        asm!("vmmcall", in("eax") 0xC4A0_00F1u32, options(nomem, nostack));
        asm!("cli; hlt", options(noreturn));
    }
}
"""


def build_elf64(vaddr: int, code: bytes) -> bytes:
    ehdr_size = 64
    phdr_size = 56
    data_off = 0x1000
    memsz = max(0x1000, (len(code) + 0xFFF) & ~0xFFF)
    ehdr = struct.pack(
        "<16sHHIQQQIHHHHHH",
        b"\x7fELF\x02\x01\x01" + b"\x00" * 9,
        2,  # ET_EXEC
        0x3E,  # EM_X86_64
        1,
        vaddr,
        ehdr_size,
        0,
        0,
        ehdr_size,
        phdr_size,
        1,
        0,
        0,
        0,
    )
    phdr = struct.pack(
        "<IIQQQQQQ",
        1,  # PT_LOAD
        5,  # PF_R | PF_X
        data_off,
        vaddr,
        vaddr,
        len(code),
        memsz,
        0x1000,
    )
    blob = bytearray(data_off + len(code))
    blob[0:ehdr_size] = ehdr
    blob[ehdr_size : ehdr_size + phdr_size] = phdr
    blob[data_off : data_off + len(code)] = code
    return bytes(blob)


def good_candidate_code() -> bytes:
    # Verify BootInfo.magic at [rdi] == 0x4352414E4F533031, exercise stack push/pop,
    # write "[CANDIDATE_GUEST_OK]\n" to COM1 (0x3F8), and signal VMMCALL(0xC4A000F0).
    msg = b"[CANDIDATE_GUEST_OK]\n\x00"
    # Assemble exact x86-64 bytes with RIP-relative lea for msg placed right after code.
    prefix = bytearray()
    # push rdi; pop rax; mov rcx, 0x4352414E4F533031; cmp [rax], rcx; jne fail
    prefix += b"\x57"  # push rdi (exercises higher-half stack)
    prefix += b"\x58"  # pop rax
    prefix += b"\x48\xb9" + struct.pack("<Q", 0x4352_414E_4F53_3031)  # mov rcx, BOOT_INFO_MAGIC
    prefix += b"\x48\x39\x08"  # cmp [rax], rcx
    jne_off = len(prefix)
    prefix += b"\x75\x00"  # jne fail (patched below)
    # lea rsi, [rip + disp32]
    lea_off = len(prefix)
    prefix += b"\x48\x8d\x35\x00\x00\x00\x00"
    # mov dx, 0x3F8
    prefix += b"\x66\xba\xf8\x03"
    # loop: lodsb; test al, al; jz ok; out dx, al; jmp loop
    loop_off = len(prefix)
    prefix += b"\xac"  # lodsb
    prefix += b"\x84\xc0"  # test al, al
    jz_off = len(prefix)
    prefix += b"\x74\x00"  # jz ok (patched below)
    prefix += b"\xee"  # out dx, al
    jmp_rel = loop_off - (len(prefix) + 2)
    prefix += b"\xeb" + struct.pack("<b", jmp_rel)
    ok_off = len(prefix)
    # mov eax, 0xC4A000F0; vmmcall; cli; hlt
    prefix += b"\xb8" + struct.pack("<I", 0xC4A0_00F0)
    prefix += b"\x0f\x01\xd9\xfa\xf4"
    fail_off = len(prefix)
    # mov eax, 0xC4A000F1; vmmcall; cli; hlt
    prefix += b"\xb8" + struct.pack("<I", 0xC4A0_00F1)
    prefix += b"\x0f\x01\xd9\xfa\xf4"
    msg_off = len(prefix)
    prefix += msg

    prefix[jne_off + 1] = fail_off - (jne_off + 2)
    prefix[jz_off + 1] = ok_off - (jz_off + 2)
    lea_disp = msg_off - (lea_off + 7)
    prefix[lea_off + 3 : lea_off + 7] = struct.pack("<i", lea_disp)
    return bytes(prefix)


def wait_dev_test(client: CranosClient, test_id: int, timeout_s: float = 20.0) -> dict:
    deadline = time.monotonic() + timeout_s
    last = None
    while time.monotonic() < deadline:
        body = get_json(client, f"/dev/test?id={test_id}")
        last = body
        if not body.get("running", False):
            return body
        time.sleep(0.05)
    raise AssertionError(f"timed out waiting for dev test {test_id}; last={last}")


def wait_dev_build(client: CranosClient, build_id: int, timeout_s: float = 120.0) -> dict:
    deadline = time.monotonic() + timeout_s
    last = None
    while time.monotonic() < deadline:
        body = post_json(client, "/dev/op", {"op": "build.status", "build_id": build_id}, expected=200)
        last = body
        if not body.get("running", False):
            return body
        time.sleep(0.1)
    raise AssertionError(f"timed out waiting for dev build {build_id}; last={last}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--efi", required=True, type=Path)
    parser.add_argument("--kernel-elf", type=Path, help="optional real cranos-kernel ELF to boot in disposable SVM guest")
    parser.add_argument("--toolchain-volume", type=Path, help="optional CRANBLD1 native rustc+ld volume for end-to-end native kernel build+guest test")
    parser.add_argument("--pin", help="independent manifest SHA-256 for --toolchain-volume")
    parser.add_argument("--require-svm", action="store_true", help="fail if nested/host AMD SVM is unavailable")
    parser.add_argument("--cpu", default=None, help="optional QEMU -cpu override (e.g. host,+svm)")
    args = parser.parse_args()
    if bool(args.toolchain_volume) != bool(args.pin):
        parser.error("--toolchain-volume and --pin must appear together")

    with tempfile.TemporaryDirectory(prefix="cranos-candidate-guest-") as folder:
        tmp = Path(folder)
        extra_dir = tmp / "extra"
        extra_dir.mkdir()
        (extra_dir / "GOODCAND.ELF").write_bytes(build_elf64(KERNEL_ENTRY_VA, good_candidate_code()))
        (extra_dir / "BADCAND.ELF").write_bytes(build_elf64(KERNEL_ENTRY_VA, b"\x0f\x0b\xfa\xf4"))
        (extra_dir / "HANGCAND.ELF").write_bytes(build_elf64(KERNEL_ENTRY_VA, b"\xfa\xeb\xfe"))
        (extra_dir / "LOWCAND.ELF").write_bytes(build_elf64(0x0010_0000, b"\xfa\xf4"))
        if args.kernel_elf:
            shutil.copyfile(args.kernel_elf, extra_dir / "CRANOS_B.ELF")
            real_kernel_sha = hashlib.sha256(args.kernel_elf.read_bytes()).hexdigest()
        else:
            real_kernel_sha = None

        esp = tmp / "esp.img"
        extra_esp_files = [
            (name, str(extra_dir / name))
            for name in ("GOODCAND.ELF", "BADCAND.ELF", "HANGCAND.ELF", "LOWCAND.ELF")
        ]
        if args.kernel_elf:
            extra_esp_files.append(("CRANOS_B.ELF", str(extra_dir / "CRANOS_B.ELF")))
        build_image(
            str(args.efi),
            str(esp),
            None,
            self_test=False,
            net_cfg=NET_CFG,
            extra_esp_files=extra_esp_files,
        )

        def exercise(port: int) -> None:
            client = CranosClient("127.0.0.1", port)
            vm = get_json(client, "/vm/status")
            svm_ready = bool(vm.get("ready_for_vmrun", False))
            if args.require_svm:
                assert svm_ready, f"--require-svm requested but /vm/status={vm}"

            if not svm_ready:
                post_json(
                    client,
                    "/dev/op",
                    {"op": "test.run", "kind": "kernel_guest", "elf": "GOODCAND.ELF"},
                    expected=501,
                )
                if args.kernel_elf:
                    post_json(
                        client,
                        "/dev/op",
                        {"op": "kernel.trial", "arm_existing": True, "require_guest_test": True},
                        expected=422,
                    )
                print("PASS non-SVM fail-closed candidate-kernel guest checks (501 + 422)", flush=True)
                return

            # 1. Malformed low-half ELF rejected at planning time (HTTP 422).
            post_json(
                client,
                "/dev/op",
                {"op": "test.run", "kind": "kernel_guest", "elf": "LOWCAND.ELF"},
                expected=422,
            )

            # 2. Triple-faulting candidate fails cleanly with full RAM reclaim.
            start = post_json(
                client,
                "/dev/op",
                {"op": "test.run", "kind": "kernel_guest", "elf": "BADCAND.ELF", "timeout_ms": 2000},
                expected=200,
            )
            assert start.get("kind") == "kernel_guest", start
            bad = wait_dev_test(client, start["test_id"])
            assert bad["ok"] is False, bad
            assert "arena_reclaimed=true" in bad["stderr"], bad
            assert bad["receipt_persisted"] is True, bad

            # 3. Infinite-loop candidate (cli; jmp $) is preempted cleanly within timeout_ms.
            start = post_json(
                client,
                "/dev/op",
                {"op": "test.run", "kind": "kernel_guest", "elf": "HANGCAND.ELF", "timeout_ms": 500},
                expected=200,
            )
            hang = wait_dev_test(client, start["test_id"])
            assert hang["ok"] is False, hang
            assert "arena_reclaimed=true" in hang["stderr"], hang

            # 4. Valid higher-half candidate passes with [CANDIDATE_GUEST_OK] and 100% RAM reclaim.
            start = post_json(
                client,
                "/dev/op",
                {"op": "test.run", "kind": "kernel_guest", "elf": "GOODCAND.ELF", "timeout_ms": 2000},
                expected=200,
            )
            good = wait_dev_test(client, start["test_id"])
            assert good["ok"] is True, good
            assert "[CANDIDATE_GUEST_OK]" in good["stdout"], good
            assert "marker=true" in good["stderr"] and "arena_reclaimed=true" in good["stderr"], good
            assert good["receipt_persisted"] is True and isinstance(good["receipt_id"], int), good

            # 5. Optional real cranos-kernel ELF full self-check inside disposable SVM guest
            #    followed by gated kernel.trial(require_guest_test=true).
            if args.kernel_elf:
                post_json(
                    client,
                    "/dev/op",
                    {"op": "kernel.trial", "arm_existing": True, "require_guest_test": True},
                    expected=422,
                )

                start = post_json(
                    client,
                    "/dev/op",
                    {"op": "test.run", "kind": "kernel_guest", "elf": "CRANOS_B.ELF", "timeout_ms": 10000},
                    expected=200,
                )
                real_res = wait_dev_test(client, start["test_id"], timeout_s=25.0)
                assert real_res["ok"] is True, real_res
                assert "[CANDIDATE_GUEST_OK]" in real_res["stdout"], real_res
                assert real_res["artifact_sha256"] == real_kernel_sha, real_res
                assert "arena_reclaimed=true" in real_res["stderr"], real_res
                guest_receipt_id = real_res["receipt_id"]
                assert isinstance(guest_receipt_id, int), real_res

                armed = post_json(
                    client,
                    "/dev/op",
                    {"op": "kernel.trial", "arm_existing": True, "require_guest_test": True, "tries": 2},
                    expected=200,
                )
                assert armed.get("ok") is True, armed
                assert armed.get("sha256") == real_kernel_sha, armed
                trial_receipt_id = armed.get("receipt_id")
                receipts = get_json(client, "/dev/receipts").get("receipts", [])
                trial_rec = next((r for r in receipts if r.get("id") == trial_receipt_id), None)
                assert trial_rec is not None and trial_rec.get("parent_receipt_id") == guest_receipt_id, trial_rec
                print(
                    f"PASS real cranos-kernel disposable SVM guest ({real_res['stderr']}) + gated Slot B trial (receipt={trial_receipt_id}, parent={guest_receipt_id})",
                    flush=True,
                )

            # 6. Optional end-to-end native Rust kernel compilation (bin/rustc + cranos-ld --layout kernel),
            #    disposable AMD SVM candidate-kernel test, and gated Slot B trial — zero Linux guest.
            if args.toolchain_volume and args.pin:
                scan = post_json(client, f"{TOOLCHAIN_ROOT}/verify", {"sha256": args.pin}, expected=200)
                st = wait_scan(client, scan["id"])
                assert st["state"] == "verified", st
                assert st["result"]["compiler_present"] and st["result"]["linker_present"], st

                patched = post_json(
                    client,
                    "/dev/op",
                    {"op": "source.patch", "files": {"src/kernel.rs": NATIVE_CANDIDATE_KERNEL_RS}},
                    expected=200,
                )
                assert patched.get("ok") is True, patched
                snap_id = patched["snapshot_id"]

                submitted = post_json(
                    client,
                    "/dev/op",
                    {
                        "op": "build.submit",
                        "snapshot_id": snap_id,
                        "backend": "native_process",
                        "layout": "kernel",
                    },
                    expected=200,
                )
                assert submitted.get("ok") is True, submitted
                bid = submitted["build_id"]
                built = wait_dev_build(client, bid)
                assert built.get("ok") is True, built
                assert built.get("artifact_name") == "kernel.elf", built
                assert built.get("allocated_bytes") == 0, built
                native_sha = built["artifact_sha256"]
                assert isinstance(native_sha, str) and len(native_sha) == 64, built

                # Must refuse Slot B staging before candidate passes disposable SVM guest.
                post_json(
                    client,
                    "/dev/op",
                    {
                        "op": "kernel.trial",
                        "build_id": bid,
                        "artifact": "kernel.elf",
                        "require_guest_test": True,
                    },
                    expected=422,
                )

                tstart = post_json(
                    client,
                    "/dev/op",
                    {
                        "op": "test.run",
                        "kind": "kernel_guest",
                        "build_id": bid,
                        "artifact": "kernel.elf",
                        "timeout_ms": 5000,
                    },
                    expected=200,
                )
                tres = wait_dev_test(client, tstart["test_id"], timeout_s=20.0)
                assert tres["ok"] is True, tres
                assert "[CANDIDATE_GUEST_OK]" in tres["stdout"], tres
                assert tres["artifact_sha256"] == native_sha, tres
                assert "marker=true" in tres["stderr"] and "arena_reclaimed=true" in tres["stderr"], tres
                native_guest_rec = tres["receipt_id"]

                armed = post_json(
                    client,
                    "/dev/op",
                    {
                        "op": "kernel.trial",
                        "build_id": bid,
                        "artifact": "kernel.elf",
                        "require_guest_test": True,
                        "tries": 2,
                    },
                    expected=200,
                )
                assert armed.get("ok") is True and armed.get("sha256") == native_sha, armed
                print(
                    f"PASS native Rust kernel build -> disposable SVM guest -> Slot B trial (build_id={bid}, sha256={native_sha[:12]}, guest_receipt={native_guest_rec})",
                    flush=True,
                )

            print("PASS AMD SVM candidate-kernel test guest suite", flush=True)

        extra_volumes = ()
        if args.toolchain_volume:
            vol_copy = tmp / "toolchain.img"
            shutil.copyfile(args.toolchain_volume, vol_copy)
            extra_volumes = (vol_copy,)
        probe(tmp, esp, volumes=extra_volumes, exercise=exercise)
        print("CANDIDATE_GUEST_PASS", flush=True)


if __name__ == "__main__":
    main()
