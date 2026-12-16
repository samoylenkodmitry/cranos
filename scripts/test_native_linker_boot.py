#!/usr/bin/env python3
"""Verify native pure-Rust ELF64 linking (cranos-ld.elf) and execution inside CranOS Ring-3."""
import argparse
import json
from pathlib import Path
import subprocess
import tempfile
import time

from cranos_ctl import CranosClient
from make_usb_image import build_image
from test_task_boot import probe

NETWORK = "ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3"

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
    // 6 + 6 + 6 + 6 = 24; + ACCUM (12) = 36; + 6 = 42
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


def find_elf_sysroot():
    sysroot = Path(
        subprocess.check_output(["rustc", "+nightly", "--print", "sysroot"], text=True).strip()
    )
    for target in ("x86_64-unknown-none", "x86_64-unknown-linux-gnu"):
        lib_dir = sysroot / "lib" / "rustlib" / target / "lib"
        if not lib_dir.is_dir():
            continue
        cores = sorted(lib_dir.glob("libcore-*.rlib"))
        cbs = sorted(lib_dir.glob("libcompiler_builtins-*.rlib"))
        if cores and cbs:
            return target, cores[0], cbs[0]
    raise RuntimeError("No x86_64 ELF rustc +nightly sysroot (none/linux-gnu) found")


def has_cranelift() -> bool:
    r = subprocess.run(
        ["rustc", "+nightly", "-Z", "codegen-backend=cranelift", "--version"],
        capture_output=True,
    )
    return r.returncode == 0


def compile_obj(src: Path, out: Path, target: str, cranelift: bool):
    cmd = [
        "rustc",
        "+nightly",
        "--edition",
        "2024",
        "--target",
        target,
        "--crate-type",
        "rlib" if cranelift else "lib",
        "-C",
        "panic=abort",
        "-C",
        "opt-level=2",
        "-C",
        "relocation-model=pic",
    ]
    if cranelift:
        # Cranelift emits inline asm!() into a sibling CGU object bundled inside the .rlib archive.
        cmd.extend(["-Z", "codegen-backend=cranelift"])
    else:
        cmd.append("--emit=obj")
    cmd.extend([str(src), "-o", str(out)])
    subprocess.run(cmd, check=True)


def post_json(client: CranosClient, route: str, payload: dict):
    code, body = client.post_json(route, payload, timeout=60)
    assert code == 200, (route, code, body)
    return json.loads(body)


def get_json(client: CranosClient, route: str):
    body, _ = client.get(route)
    return json.loads(body)


def wait_worker(client: CranosClient, job_id: int, timeout_s: float = 60.0):
    deadline = time.monotonic() + timeout_s
    while True:
        st = get_json(client, f"/worker/status?id={job_id}")
        if not st.get("running"):
            return st
        assert st.get("ok"), st
        assert time.monotonic() < deadline, f"worker {job_id} timed out: {st}"
        time.sleep(0.02)


def exercise(port: int, tested_backends: list[tuple[str, str]]):
    client = CranosClient("127.0.0.1", port)
    for label, esp_obj in tested_backends:
        started = post_json(
            client,
            "/worker/start",
            {
                "elf": "CRANOSLD.ELF",
                "args": [
                    "cranos-ld",
                    "--layout",
                    "standalone",
                    "--exec",
                    "-o",
                    "out/app.elf",
                    "in/app.o",
                    "in/libcore.rlib",
                    "in/libcb.rlib",
                ],
                "esp_files": [
                    ["in/app.o", esp_obj],
                    ["in/libcore.rlib", "LIBCORE.ELF"],
                    ["in/libcb.rlib", "LIBCB.ELF"],
                ],
                "time_budget_ms": 60000,
            },
        )
        res = wait_worker(client, started["id"])
        assert res.get("ok") and res["exit_code"] == 0 and res["fault_vector"] is None, (label, res)
        assert "CRANOS_LD_OK out=out/app.elf" in res["stdout"], (label, res)
        assert "CRANOS_LD_EXEC rc=0 fault=0 stdout=NATIVE_LINKED_APP_OK sum=42" in res["stdout"], (
            label,
            res,
        )
        assert res["allocated_bytes"] == 0, res
        print(
            f"PASS native link+exec inside CranOS ({label}): "
            f"slices={res['slices']} syscalls={res['syscalls']} peak={res['peak_bytes'] >> 20} MiB",
            flush=True,
        )

    # Also verify Sandbox-layout linking at 0x8000001010 inside CranOS Ring-3.
    started = post_json(
        client,
        "/worker/start",
        {
            "elf": "CRANOSLD.ELF",
            "args": [
                "cranos-ld",
                "--layout",
                "sandbox",
                "-o",
                "out/sandbox.elf",
                "in/app.o",
                "in/libcore.rlib",
                "in/libcb.rlib",
            ],
            "esp_files": [
                ["in/app.o", tested_backends[0][1]],
                ["in/libcore.rlib", "LIBCORE.ELF"],
                ["in/libcb.rlib", "LIBCB.ELF"],
            ],
            "time_budget_ms": 60000,
        },
    )
    sb = wait_worker(client, started["id"])
    assert sb.get("ok") and sb["exit_code"] == 0 and sb["fault_vector"] is None, sb
    assert "CRANOS_LD_OK out=out/sandbox.elf" in sb["stdout"] and "entry=0x8000001010" in sb["stdout"], sb
    assert sb["allocated_bytes"] == 0, sb
    print(f"PASS native sandbox link inside CranOS: {sb['stdout'].strip()}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--efi", required=True, type=Path)
    parser.add_argument("--linker", required=True, type=Path)
    args = parser.parse_args()
    target, libcore, libcb = find_elf_sysroot()
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        src = tmp / "app.rs"
        src.write_text(STANDALONE_APP_RS)
        llvm_obj = tmp / "app_llvm.o"
        compile_obj(src, llvm_obj, target, cranelift=False)
        extra = [
            ("CRANOSLD.ELF", str(args.linker)),
            ("APPLLVM.ELF", str(llvm_obj)),
            ("LIBCORE.ELF", str(libcore)),
            ("LIBCB.ELF", str(libcb)),
        ]
        tested = [(f"llvm/{target}", "APPLLVM.ELF")]
        if has_cranelift():
            clif_obj = tmp / "app_clif.o"
            compile_obj(src, clif_obj, target, cranelift=True)
            extra.append(("APPCLIF.ELF", str(clif_obj)))
            tested.append((f"cranelift/{target}", "APPCLIF.ELF"))

        image = tmp / "linker.img"
        build_image(
            str(args.efi),
            str(image),
            None,
            extra_esp_files=extra,
            net_cfg=NETWORK,
        )
        probe(tmp, image, virtual_clock=True, exercise=lambda port: exercise(port, tested))
