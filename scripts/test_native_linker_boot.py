#!/usr/bin/env python3
"""Verify native pure-Rust ELF64 linking (cranos-ld / bin/ld) from a pinned CRANBLD1 NVMe volume."""
import argparse
import hashlib
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile

from cranos_ctl import CranosClient
from make_usb_image import build_image
from pack_toolchain import build as build_sysroot, pack as pack_volume
from test_task_boot import probe
from test_worker_boot import NETWORK, post_json, wait_worker

# Real no_std Rust application using core::str::split, mutable static state, and CranOS INT 0x81.
STANDALONE_APP_RS = r"""#![no_std]
#![no_main]

use core::arch::asm;

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    unsafe {
        let _ret: i64;
        asm!(
            "int 0x81",
            inlateout("rax") 1u64 => _ret,
            in("rdi") 99u64,
            clobber_abi("C"),
        );
        asm!("ud2", options(noreturn));
    }
}

static mut ACCUM: u64 = 12;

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
        asm!(
            "int 0x81",
            inlateout("rax") 1u64 => _ret,
            in("rdi") code,
            clobber_abi("C"),
        );
        asm!("ud2", options(noreturn));
    }
}

#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.boot")]
pub extern "C" fn _start(_version: u64) -> ! {
    let mut sum = 0u64;
    for part in "cranos,native,linker,works!".split(',') {
        sum = sum.wrapping_add(part.len() as u64);
    }
    let total = unsafe {
        ACCUM = ACCUM.wrapping_add(sum).wrapping_add(6);
        ACCUM
    };
    let mut buf = [0u8; 32];
    let prefix = b"NATIVE_LINKED_APP_OK sum=";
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


def compile_obj(src: Path, out: Path, toolchain: str, spec: Path, sysroot: Path):
    cmd = [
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
        "--sysroot",
        str(sysroot),
        "-o",
        str(out),
        str(src),
    ]
    subprocess.run(cmd, check=True)


def run(tmp: Path, args):
    repo = Path(__file__).resolve().parents[1]
    sysroot_files, release, commit, abi = build_sysroot(args.toolchain)
    [core_key] = [k for k in sysroot_files if "/libcore-" in k and k.endswith(".rlib")]
    [cb_key] = [k for k in sysroot_files if "/libcompiler_builtins-" in k and k.endswith(".rlib")]

    sysroot = tmp / "sysroot"
    for rel, path in sysroot_files.items():
        if rel.startswith("lib/"):
            dst = sysroot / rel
            dst.parent.mkdir(parents=True, exist_ok=True)
            os.symlink(path, dst)

    src = tmp / "app.rs"
    src.write_text(STANDALONE_APP_RS)
    obj = tmp / "app_standalone.o"
    compile_obj(
        src,
        obj,
        args.toolchain,
        repo / "x86_64-unknown-cranos.json",
        sysroot,
    )

    obj_path = f"link/{obj.name}"
    vol_files = dict(sysroot_files)
    vol_files["bin/ld"] = args.linker
    vol_files[obj_path] = obj
    vol = tmp / "linker_vol.img"
    pin = pack_volume(vol, vol_files, release, commit, abi)

    with vol.open("rb") as f:
        header = f.read(4096)
        manifest = f.read(struct.unpack_from("<I", header, 8)[0])
    assert hashlib.sha256(manifest).hexdigest() == pin
    core_rlib = core_key
    cb_rlib = cb_key
    grant = {
        "sha256": pin,
        "commit": commit,
        "files": ["bin/ld", obj_path, core_rlib, cb_rlib],
    }

    esp = tmp / "esp.img"
    build_image(str(args.efi), str(esp), None, net_cfg=NETWORK)

    def exercise(port: int):
        client = CranosClient("127.0.0.1", port)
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
                    "out/app.elf",
                    obj_path,
                    core_rlib,
                    cb_rlib,
                ],
                "toolchain": grant,
                "time_budget_ms": 60_000,
            },
        )
        res = wait_worker(client, started["id"], timeout_s=120)
        assert res.get("ok") and res["exit_code"] == 0 and res["fault_vector"] is None, res
        assert "CRANOS_LD_OK out=out/app.elf" in res["stdout"], res
        assert "CRANOS_LD_EXEC rc=0 fault=0 stdout=NATIVE_LINKED_APP_OK sum=42" in res["stdout"], res
        assert res["allocated_bytes"] == 0, res
        print(
            f"PASS native link+exec from CRANBLD1: "
            f"slices={res['slices']} syscalls={res['syscalls']} peak={res['peak_bytes'] >> 20} MiB",
            flush=True,
        )

        started = post_json(
            client,
            "/worker/start",
            {
                "elf": "bin/ld",
                "args": [
                    "cranos-ld",
                    "--layout",
                    "sandbox",
                    "-o",
                    "out/sandbox.elf",
                    obj_path,
                    core_rlib,
                    cb_rlib,
                ],
                "toolchain": grant,
                "time_budget_ms": 60_000,
            },
        )
        sb = wait_worker(client, started["id"], timeout_s=120)
        assert sb.get("ok") and sb["exit_code"] == 0 and sb["fault_vector"] is None, sb
        assert "CRANOS_LD_OK out=out/sandbox.elf" in sb["stdout"] and "entry=0x8000001010" in sb["stdout"], sb
        assert sb["allocated_bytes"] == 0, sb
        print(f"PASS native sandbox link from CRANBLD1: {sb['stdout'].strip()}", flush=True)

        pipe = post_json(client, "/api/build/cargo_pipeline_probe", {})
        assert pipe.get("ok") is True, pipe
        assert pipe["linux_guest_launches"] == 0, pipe
        assert pipe["ring3_exit_code"] == 0, pipe
        assert pipe["ring3_fault_vector"] is None, pipe
        assert pipe["ring3_stdout"] == "CRANOS_CARGO_PIPE_RING3_OK tag=v1\n", pipe
        assert pipe["first_run_compiled_units"] == pipe["total_units"], pipe
        assert pipe["second_run_compiled_units"] == 0, pipe
        assert pipe["second_run_cached_units"] == pipe["total_units"], pipe
        assert pipe["archive_members_loaded"] >= 1, pipe
        assert pipe["crnart01_tamper_rejected"] is True, pipe
        assert pipe["elf_sha256_deterministic"] is True, pipe
        assert pipe["allocated_bytes"] == 0, pipe
        print(
            f"PASS live Ring-3 cargo_pipeline+elf_link+CRNART01: "
            f"elf={pipe['elf_bytes']}B sha256={pipe['elf_sha256'][:16]}.. "
            f"crnart01={pipe['crnart01_bytes']}B syscalls={pipe['ring3_syscalls']} "
            f"cached={pipe['second_run_cached_units']}/{pipe['total_units']}",
            flush=True,
        )

    probe(tmp, esp, volumes=(vol,), virtual_clock=True, exercise=exercise)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--efi", required=True, type=Path)
    parser.add_argument("--linker", required=True, type=Path)
    parser.add_argument("--toolchain", default="nightly")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as directory:
        run(Path(directory), args)
