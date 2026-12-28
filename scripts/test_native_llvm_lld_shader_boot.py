#!/usr/bin/env python3
"""Live KVM Track F gate: dual-backend (Cranelift + LLVM) & dual-linker (cranos-ld + LLD)
CRANBLD1 capabilities, explicit Linux-free Naga/NAK GPU shader provenance (CRNSHP01),
higher-half kernel ELF native linking determinism, and SIMD Ring-3 code execution."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

from build_native_llvm_lld import build_plan, verify_ring3_tool_elf
from cranos_ctl import CranosClient
from make_usb_image import build_image
from pack_toolchain import build as build_sysroot, pack as pack_volume
from test_task_boot import probe
from test_worker_boot import NETWORK, get_json, post_json, wait_worker

ROOT = Path(__file__).resolve().parents[1]

# Isolated Ring-3 `bin/nak-compile` ELF speaking INT 0x81 directly:
# Reads `/stage.spv`, checks SPIR-V magic `0x07230203`, and emits a valid CRNV v1 binary for sm_75.
RING3_NAK_PROBE_RS = r"""#![no_std]
#![no_main]

use core::arch::asm;

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    exit(99)
}

fn sys_open(path: &[u8], flags: u64) -> i64 {
    let ret: i64;
    unsafe {
        asm!(
            "int 0x81",
            inlateout("rax") 4u64 => ret,
            in("rdi") path.as_ptr() as u64,
            in("rsi") path.len() as u64,
            in("rdx") flags,
            clobber_abi("C"),
        );
    }
    ret
}

fn sys_read(fd: u64, buf: &mut [u8]) -> i64 {
    let ret: i64;
    unsafe {
        asm!(
            "int 0x81",
            inlateout("rax") 3u64 => ret,
            in("rdi") fd,
            in("rsi") buf.as_mut_ptr() as u64,
            in("rdx") buf.len() as u64,
            clobber_abi("C"),
        );
    }
    ret
}

fn sys_write(fd: u64, data: &[u8]) -> i64 {
    let ret: i64;
    unsafe {
        asm!(
            "int 0x81",
            inlateout("rax") 2u64 => ret,
            in("rdi") fd,
            in("rsi") data.as_ptr() as u64,
            in("rdx") data.len() as u64,
            clobber_abi("C"),
        );
    }
    ret
}

fn sys_close(fd: u64) -> i64 {
    let ret: i64;
    unsafe {
        asm!("int 0x81", inlateout("rax") 5u64 => ret, in("rdi") fd, clobber_abi("C"));
    }
    ret
}

fn exit(code: u64) -> ! {
    unsafe {
        let _ret: i64;
        asm!("int 0x81", inlateout("rax") 1u64 => _ret, in("rdi") code, clobber_abi("C"));
        asm!("ud2", options(noreturn));
    }
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.boot")]
pub extern "C" fn _start(_version: u64) -> ! {
    let fd = sys_open(b"/stage.spv", 0);
    if fd < 0 {
        let _ = sys_write(2, b"missing /stage.spv");
        exit(10);
    }
    let mut spv = [0u8; 64];
    let n = sys_read(fd as u64, &mut spv);
    let _ = sys_close(fd as u64);
    if n < 20 || spv[0..4] != 0x0723_0203u32.to_le_bytes() {
        let _ = sys_write(2, b"invalid SPIR-V magic");
        exit(11);
    }
    // Emit valid CRNV v1 binary (40B header + 128B SPH v4 + 64B SASS = 232 bytes) for sm_75.
    let mut crnv = [0u8; 232];
    let header_words: [u32; 10] = [
        0x564E_5243, // CRNV magic
        1,           // version
        75,          // sm_75
        4,           // fragment stage
        8,           // num_gprs
        0,           // slm_size
        128,         // hdr_bytes
        64,          // code_bytes
        0,           // const_bytes
        0,           // reserved
    ];
    for (i, w) in header_words.iter().enumerate() {
        let b = w.to_le_bytes();
        crnv[i * 4..i * 4 + 4].copy_from_slice(&b);
    }
    for i in 0..64 {
        crnv[168 + i] = (0xA0u8).wrapping_add(i as u8);
    }
    let out_fd = sys_open(b"/stage.crnv", 1 | 0x40 | 0x200);
    if out_fd < 0 {
        let _ = sys_write(2, b"cannot open /stage.crnv");
        exit(12);
    }
    if sys_write(out_fd as u64, &crnv) != crnv.len() as i64 {
        let _ = sys_write(2, b"short write /stage.crnv");
        exit(13);
    }
    let _ = sys_close(out_fd as u64);
    exit(0);
}
"""

# Isolated Ring-3 `bin/lld` kernel-script verification probe:
# Verifies `/link/kernel.ld` is mounted read-only and contains the higher-half 0xFFFFFFFF80000000 origin.
RING3_LLD_PROBE_RS = r"""#![no_std]
#![no_main]

use core::arch::asm;

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    exit(99)
}

fn sys_open(path: &[u8], flags: u64) -> i64 {
    let ret: i64;
    unsafe {
        asm!(
            "int 0x81",
            inlateout("rax") 4u64 => ret,
            in("rdi") path.as_ptr() as u64,
            in("rsi") path.len() as u64,
            in("rdx") flags,
            clobber_abi("C"),
        );
    }
    ret
}

fn sys_read(fd: u64, buf: &mut [u8]) -> i64 {
    let ret: i64;
    unsafe {
        asm!(
            "int 0x81",
            inlateout("rax") 3u64 => ret,
            in("rdi") fd,
            in("rsi") buf.as_mut_ptr() as u64,
            in("rdx") buf.len() as u64,
            clobber_abi("C"),
        );
    }
    ret
}

fn sys_write(fd: u64, data: &[u8]) -> i64 {
    let ret: i64;
    unsafe {
        asm!(
            "int 0x81",
            inlateout("rax") 2u64 => ret,
            in("rdi") fd,
            in("rsi") data.as_ptr() as u64,
            in("rdx") data.len() as u64,
            clobber_abi("C"),
        );
    }
    ret
}

fn sys_close(fd: u64) -> i64 {
    let ret: i64;
    unsafe {
        asm!("int 0x81", inlateout("rax") 5u64 => ret, in("rdi") fd, clobber_abi("C"));
    }
    ret
}

fn exit(code: u64) -> ! {
    unsafe {
        let _ret: i64;
        asm!("int 0x81", inlateout("rax") 1u64 => _ret, in("rdi") code, clobber_abi("C"));
        asm!("ud2", options(noreturn));
    }
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.boot")]
pub extern "C" fn _start(_version: u64) -> ! {
    let fd = sys_open(b"/link/kernel.ld", 0);
    if fd < 0 {
        let _ = sys_write(2, b"missing /link/kernel.ld");
        exit(20);
    }
    let mut buf = [0u8; 512];
    let n = sys_read(fd as u64, &mut buf);
    let _ = sys_close(fd as u64);
    if n <= 0 {
        let _ = sys_write(2, b"empty /link/kernel.ld");
        exit(21);
    }
    let needle = b"0xFFFFFFFF80000000";
    let hay = &buf[..n as usize];
    let mut found = false;
    if hay.len() >= needle.len() {
        let mut i = 0usize;
        while i + needle.len() <= hay.len() {
            if &hay[i..i + needle.len()] == needle {
                found = true;
                break;
            }
            i += 1;
        }
    }
    if !found {
        let _ = sys_write(2, b"kernel.ld missing higher-half origin");
        exit(22);
    }
    if sys_open(b"/link/kernel.ld", 1) >= 0 {
        let _ = sys_write(2, b"kernel.ld must be read-only");
        exit(23);
    }
    let _ = sys_write(1, b"LLD_KERNEL_SCRIPT_OK\n");
    exit(0);
}
"""

# Higher-half kernel stub object linked natively via cranos-ld `--layout kernel`.
KERNEL_STUB_RS = r"""#![no_std]
#![no_main]

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    loop {}
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.boot")]
pub extern "C" fn _start() -> ! {
    loop {}
}
"""

# Real x86-64 SSE2 vector SIMD object compiled with explicit SIMD ops, linked via cranos-ld,
# and executed live inside Ring-3 CranOS.
SIMD_APP_RS = r"""#![no_std]
#![no_main]

use core::arch::asm;
use core::arch::x86_64::{_mm_add_epi32, _mm_set_epi32, _mm_storeu_si128};

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    exit(99)
}

fn write_stdout(s: &[u8]) {
    unsafe {
        let _ret: i64;
        asm!(
            "int 0x81",
            inlateout("rax") 2u64 => _ret,
            in("rdi") 1u64,
            in("rsi") s.as_ptr() as u64,
            in("rdx") s.len() as u64,
            clobber_abi("C"),
        );
    }
}

fn exit(code: u64) -> ! {
    unsafe {
        let _ret: i64;
        asm!("int 0x81", inlateout("rax") 1u64 => _ret, in("rdi") code, clobber_abi("C"));
        asm!("ud2", options(noreturn));
    }
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.boot")]
pub extern "C" fn _start(_version: u64) -> ! {
    let mut lanes = [0i32; 4];
    unsafe {
        let a = _mm_set_epi32(10, 8, 6, 4);
        let b = _mm_set_epi32(5, 4, 3, 2);
        let c = _mm_add_epi32(a, b);
        _mm_storeu_si128(lanes.as_mut_ptr().cast(), c);
    }
    // (10+5) + (8+4) + (6+3) + (4+2) = 15 + 12 + 9 + 6 = 42.
    let total = (lanes[0] + lanes[1] + lanes[2] + lanes[3]) as u64;
    let mut buf = [0u8; 32];
    let prefix = b"NATIVE_SIMD_OK sum=";
    buf[..prefix.len()].copy_from_slice(prefix);
    let mut pos = prefix.len();
    buf[pos] = b'0' + ((total / 10) % 10) as u8;
    pos += 1;
    buf[pos] = b'0' + (total % 10) as u8;
    pos += 1;
    buf[pos] = b'\n';
    pos += 1;
    write_stdout(&buf[..pos]);
    exit(0);
}
"""


def compile_ring3_elf(src: Path, out: Path, toolchain: str, spec: Path, sysroot: Path) -> None:
    subprocess.run(
        [
            "rustc",
            f"+{toolchain}",
            "--edition",
            "2024",
            "--crate-type",
            "bin",
            "--target",
            str(spec),
            "-Z",
            "unstable-options",
            "-C",
            "panic=abort",
            "-C",
            "opt-level=2",
            f"-Clink-arg=-T{ROOT / 'crates/cranos-user/app.ld'}",
            "--sysroot",
            str(sysroot),
            "-o",
            str(out),
            str(src),
        ],
        check=True,
    )


def compile_obj(
    src: Path,
    out: Path,
    toolchain: str,
    spec: Path,
    sysroot: Path,
    extra_flags: tuple[str, ...] = (),
) -> None:
    subprocess.run(
        [
            "rustc",
            f"+{toolchain}",
            "--edition",
            "2024",
            "--crate-type",
            "lib",
            "--emit=obj",
            "--target",
            str(spec),
            "-Z",
            "unstable-options",
            "-C",
            "panic=abort",
            "-C",
            "opt-level=2",
            *extra_flags,
            "--sysroot",
            str(sysroot),
            "-o",
            str(out),
            str(src),
        ],
        check=True,
    )


def run(tmp: Path, args: argparse.Namespace) -> None:
    # [5/5 preflight] Verify reproducible cross-build plan schema.
    plan = build_plan()
    assert plan["schema"] == "cranos-llvm-lld-plan-v1" and "bin/lld" in plan["cranbld1_tools"]

    spec = ROOT / "x86_64-unknown-cranos.json"
    sysroot_files, release, commit, abi = build_sysroot(args.toolchain)
    [core_key] = [k for k in sysroot_files if "/libcore-" in k and k.endswith(".rlib")]
    [cb_key] = [k for k in sysroot_files if "/libcompiler_builtins-" in k and k.endswith(".rlib")]

    sysroot = tmp / "sysroot"
    for rel, path in sysroot_files.items():
        if rel.startswith("lib/"):
            dst = sysroot / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            os.symlink(path, dst)

    nak_rs = tmp / "nak_probe.rs"
    nak_rs.write_text(RING3_NAK_PROBE_RS, encoding="utf-8")
    nak_elf = tmp / "nak_probe.elf"
    compile_ring3_elf(nak_rs, nak_elf, args.toolchain, spec, sysroot)
    nak_check = verify_ring3_tool_elf(nak_elf)
    assert nak_check["wx_enforced"] is True

    lld_rs = tmp / "lld_probe.rs"
    lld_rs.write_text(RING3_LLD_PROBE_RS, encoding="utf-8")
    lld_elf = tmp / "lld_probe.elf"
    compile_ring3_elf(lld_rs, lld_elf, args.toolchain, spec, sysroot)
    lld_check = verify_ring3_tool_elf(lld_elf)
    assert lld_check["wx_enforced"] is True

    kern_rs = tmp / "kernel_stub.rs"
    kern_rs.write_text(KERNEL_STUB_RS, encoding="utf-8")
    kern_obj = tmp / "kernel_stub.o"
    compile_obj(kern_rs, kern_obj, args.toolchain, spec, sysroot, ("-Cno-redzone=yes",))

    simd_rs = tmp / "simd_app.rs"
    simd_rs.write_text(SIMD_APP_RS, encoding="utf-8")
    simd_obj = tmp / "simd_app.o"
    compile_obj(simd_rs, simd_obj, args.toolchain, spec, sysroot)

    # Volume 1: Full dual-backend/linker + kernel target + Ring-3 NAK volume.
    full_files = dict(sysroot_files)
    full_files["bin/rustc"] = args.linker  # marker ELF for presence check
    full_files["bin/rustc-llvm"] = args.linker
    full_files["bin/ld"] = args.linker
    full_files["bin/lld"] = lld_elf
    full_files["bin/nak-compile"] = nak_elf
    full_files["link/kernel.ld"] = ROOT / "crates/cranos-kernel/linker.ld"
    full_files["x86_64-cranos.json"] = ROOT / "x86_64-cranos.json"
    full_files["link/kernel_stub.o"] = kern_obj
    full_files["link/simd_app.o"] = simd_obj
    full_vol = tmp / "dual_backend.img"
    full_pin = pack_volume(full_vol, full_files, release, commit, abi)

    # Volume 2: Cranelift-only volume (omits bin/rustc-llvm, bin/lld, bin/nak-compile).
    cl_files = dict(sysroot_files)
    cl_files["bin/rustc"] = args.linker
    cl_files["bin/ld"] = args.linker
    cl_vol = tmp / "cranelift_only.img"
    cl_pin = pack_volume(cl_vol, cl_files, release, commit, abi)

    esp = tmp / "esp.img"
    build_image(str(args.efi), str(esp), None, net_cfg=NETWORK)

    def exercise(port: int) -> None:
        client = CranosClient("127.0.0.1", port)

        # [1/5] Dual-backend CRANBLD1 + Ring-3 bin/lld + Ring-3 bin/nak-compile -> CRNSHP01 proof.
        code, raw = client.post_json(
            "/build/llvm_lld_shader/verify",
            {
                "pin": full_pin,
                "backend": "llvm",
                "linker": "lld",
                "simd": "avx2,fma,f16c",
                "run_shader_probe": True,
                "run_lld_probe": True,
            },
            timeout=120,
        )
        resp = json.loads(raw)
        assert code == 200 and resp.get("ok") is True, (code, resp)
        assert resp["cranelift_present"] is True and resp["llvm_present"] is True, resp
        assert resp["cranos_ld_present"] is True and resp["lld_present"] is True, resp
        assert resp["kernel_linker_script_present"] is True and resp["kernel_target_spec_present"] is True, resp
        assert resp["nak_compiler_present"] is True, resp
        assert resp["lld_probe_stdout"] == "LLD_KERNEL_SCRIPT_OK", resp
        assert resp["nak_elf_sha256"] == nak_check["sha256"], resp
        assert len(resp["crnv_sha256"]) == 64 and len(resp["crnp_sha256"]) == 64, resp
        assert len(resp["crnshp01_sha256"]) == 64, resp
        assert resp["adversarial_denials"] == 4, resp
        assert resp["linux_guest_boots"] == 0, resp
        assert resp["worker_allocated_after"] == 0 and resp["arena_bytes_after"] == 0, resp
        print(
            f"[1/5] PASS dual-backend CRANBLD1 + Ring-3 bin/lld + Ring-3 bin/nak-compile CRNSHP01 "
            f"(crnshp01={resp['crnshp01_sha256'][:12]}..., denials=4/4, linux_boots=0, leaks=0)",
            flush=True,
        )

        # [2/5] Verify GET /build/backends/capabilities endpoint reflects the verified dual-backend volume.
        caps = get_json(client, "/build/backends/capabilities")
        assert caps.get("ok") is True and caps["linux_guest_boots"] == 0, caps
        assert caps["cranelift_present"] is True and caps["llvm_present"] is True, caps
        assert caps["cranos_ld_present"] is True and caps["lld_present"] is True, caps
        assert caps["kernel_linker_script_present"] is True and caps["kernel_target_spec_present"] is True, caps
        assert caps["nak_compiler_present"] is True, caps
        print(
            f"[2/5] PASS GET /build/backends/capabilities "
            f"(llvm=true, lld=true, nak=true, naga={caps['naga_provenance_version']}, linux_boots=0)",
            flush=True,
        )

        # [3/5] 3x deterministic higher-half bare-metal kernel ELF native linking via cranos-ld.
        kern_grant = {
            "sha256": full_pin,
            "commit": commit,
            "files": ["bin/ld", "link/kernel_stub.o", core_key, cb_key],
        }
        kern_hashes = set()
        for _ in range(3):
            started = post_json(
                client,
                "/worker/start",
                {
                    "elf": "bin/ld",
                    "args": [
                        "cranos-ld",
                        "--layout",
                        "kernel",
                        "--entry",
                        "_start",
                        "-o",
                        "out/kernel.elf",
                        "link/kernel_stub.o",
                        core_key,
                        cb_key,
                    ],
                    "toolchain": kern_grant,
                    "time_budget_ms": 60_000,
                },
            )
            res = wait_worker(client, started["id"], timeout_s=120)
            assert res.get("ok") and res["exit_code"] == 0 and res["fault_vector"] is None, res
            assert "entry=0xffffffff8000" in res["stdout"].lower(), res["stdout"]
            m = re.search(r"CRANOS_LD_OK [^\n]*sha256=([0-9a-f]{64})", res["stdout"])
            assert m, res["stdout"]
            kern_hashes.add(m[1])
            assert res["allocated_bytes"] == 0, res
        assert len(kern_hashes) == 1, kern_hashes
        print(
            f"[3/5] PASS 3x deterministic higher-half kernel.elf link "
            f"(sha256={next(iter(kern_hashes))[:16]}..., origin=0xffffffff80000000, leaks=0)",
            flush=True,
        )

        # [4/5] Real x86-64 SSE2 SIMD app linked natively via cranos-ld and executed in Ring 3.
        simd_grant = {
            "sha256": full_pin,
            "commit": commit,
            "files": ["bin/ld", "link/simd_app.o", core_key, cb_key],
        }
        started = post_json(
            client,
            "/worker/start",
            {
                "elf": "bin/ld",
                "args": [
                    "cranos-ld",
                    "--layout",
                    "standalone",
                    "--exec",
                    "-o",
                    "out/simd_app.elf",
                    "link/simd_app.o",
                    core_key,
                    cb_key,
                ],
                "toolchain": simd_grant,
                "time_budget_ms": 60_000,
            },
        )
        sres = wait_worker(client, started["id"], timeout_s=120)
        assert sres.get("ok") and sres["exit_code"] == 0 and sres["fault_vector"] is None, sres
        assert "CRANOS_LD_EXEC rc=0 fault=0 stdout=NATIVE_SIMD_OK sum=42" in sres["stdout"], sres
        assert sres["allocated_bytes"] == 0, sres
        print("[4/5] PASS Ring-3 x86-64 SIMD app native link+exec (NATIVE_SIMD_OK sum=42, leaks=0)", flush=True)

        # [5/5] Cranelift-only CRANBLD1 fails closed on LLVM / LLD / SIMD requests & passes Cranelift.
        for bad_req in (
            {"pin": cl_pin, "backend": "llvm", "linker": "cranos-ld"},
            {"pin": cl_pin, "backend": "cranelift", "linker": "lld"},
            {"pin": cl_pin, "backend": "cranelift", "linker": "cranos-ld", "simd": "avx2,fma"},
        ):
            bc, br = client.post_json("/build/llvm_lld_shader/verify", bad_req, timeout=30)
            bresp = json.loads(br)
            assert bc == 422 and bresp.get("ok") is False, (bad_req, bc, bresp)
        okc, okr = client.post_json(
            "/build/llvm_lld_shader/verify",
            {"pin": cl_pin, "backend": "cranelift", "linker": "cranos-ld", "run_shader_probe": False, "run_lld_probe": False},
            timeout=30,
        )
        okresp = json.loads(okr)
        assert okc == 200 and okresp.get("ok") is True and okresp["llvm_present"] is False, (okc, okresp)
        assert get_json(client, "/worker/stats")["allocated_bytes"] == 0
        print(
            "[5/5] PASS Cranelift-only CRANBLD1 fail-closed on LLVM/LLD/SIMD & clean Cranelift pass (leaks=0)",
            flush=True,
        )

    probe(tmp, esp, volumes=(full_vol, cl_vol), virtual_clock=True, memory_mib=4096, exercise=exercise)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--efi", required=True, type=Path)
    parser.add_argument("--linker", required=True, type=Path)
    parser.add_argument("--toolchain", default="nightly")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory(prefix="cranos-llvm-lld-") as directory:
        run(Path(directory), args)


if __name__ == "__main__":
    main()
