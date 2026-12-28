#!/usr/bin/env python3
"""Live KVM Stage 3 gate: content-addressed CRANSRC1 v5 store, sandboxed Ring-3 build scripts,
isolated Ring-3 proc-macro workers within the 32 MiB combined limit, fail-closed tamper &
forged-directive rejections, and 3x deterministic native cranos-ld final linking."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import struct
import subprocess
import tempfile

from cranos_ctl import CranosClient
from freeze_build import write_volume
from make_usb_image import build_image
from pack_toolchain import build as build_sysroot, pack as pack_volume
from test_task_boot import probe
from test_worker_boot import NETWORK, get_json, post_json, wait_worker

ROOT = Path(__file__).resolve().parents[1]

# Sandboxed Ring-3 build script:
# 1. Verifies OUT_DIR=/out and CARGO_FEATURE_STAGE3_DEMO=1 via SYS_GETENV.
# 2. Verifies per-unit sandbox confinement: sibling crate /cranos/main.rs cannot be opened.
# 3. Verifies read-only package file /vendor/dep/src/lib.rs can be read.
# 4. Writes generated Rust code into /out/generated_const.rs and emits valid cargo: directives.
GEN_CFG_RS = r"""#![no_std]
#![no_main]

use core::arch::asm;

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    exit(99)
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

fn sys_close(fd: u64) -> i64 {
    let ret: i64;
    unsafe {
        asm!(
            "int 0x81",
            inlateout("rax") 5u64 => ret,
            in("rdi") fd,
            clobber_abi("C"),
        );
    }
    ret
}

fn sys_getenv(key: &[u8], buf: &mut [u8]) -> i64 {
    let ret: i64;
    unsafe {
        asm!(
            "int 0x81",
            inlateout("rax") 12u64 => ret,
            in("rdi") key.as_ptr() as u64,
            in("rsi") key.len() as u64,
            in("rdx") buf.as_mut_ptr() as u64,
            in("r10") buf.len() as u64,
            clobber_abi("C"),
        );
    }
    ret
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
    let mut env_buf = [0u8; 64];
    let n_out = sys_getenv(b"OUT_DIR", &mut env_buf);
    if n_out != 4 || &env_buf[..4] != b"/out" {
        let _ = sys_write(2, b"unexpected OUT_DIR");
        exit(10);
    }
    let n_feat = sys_getenv(b"CARGO_FEATURE_STAGE3_DEMO", &mut env_buf);
    if n_feat != 1 || env_buf[0] != b'1' {
        let _ = sys_write(2, b"missing CARGO_FEATURE_STAGE3_DEMO");
        exit(11);
    }
    // Sibling crate source MUST NOT be visible in unit 0's build-script sandbox.
    if sys_open(b"/cranos/main.rs", 0) >= 0 {
        let _ = sys_write(2, b"sandbox leaked sibling crate");
        exit(12);
    }
    // Own unit source MUST be readable read-only, and writable open MUST fail.
    let ro_fd = sys_open(b"/vendor/dep/src/lib.rs", 0);
    if ro_fd < 0 {
        let _ = sys_write(2, b"cannot read own unit source");
        exit(13);
    }
    let _ = sys_close(ro_fd as u64);
    if sys_open(b"/vendor/dep/src/lib.rs", 1) >= 0 {
        let _ = sys_write(2, b"frozen input was writable");
        exit(14);
    }
    // Write generated Rust code into /out/generated_const.rs (O_WRONLY | O_CREAT | O_TRUNC).
    let out_fd = sys_open(b"/out/generated_const.rs", 1 | 0x40 | 0x200);
    if out_fd < 0 {
        let _ = sys_write(2, b"failed to open /out/generated_const.rs");
        exit(15);
    }
    let gen_src = b"pub const STAGE3_VALUE: u64 = 42;\n";
    if sys_write(out_fd as u64, gen_src) != gen_src.len() as i64 {
        let _ = sys_write(2, b"short write to OUT_DIR");
        exit(16);
    }
    let _ = sys_close(out_fd as u64);
    let directives = concat!(
        "cargo::rerun-if-changed=src/lib.rs\n",
        "cargo:rustc-check-cfg=cfg(stage3_verified)\n",
        "cargo:rustc-cfg=stage3_verified\n",
        "cargo:rustc-env=CFG_STAGE3_TAG=ok\n",
    );
    let _ = sys_write(1, directives.as_bytes());
    exit(0);
}
"""

# Hostile Ring-3 build script attempting to smuggle raw linker flags (must fail closed!).
FORGED_CFG_RS = r"""#![no_std]
#![no_main]

use core::arch::asm;

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    exit(99)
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
    let evil = b"cargo:rustc-link-arg=-Wl,--evil\n";
    unsafe {
        let _ret: i64;
        asm!(
            "int 0x81",
            inlateout("rax") 2u64 => _ret,
            in("rdi") 1u64,
            in("rsi") evil.as_ptr() as u64,
            in("rdx") evil.len() as u64,
            clobber_abi("C"),
        );
    }
    exit(0);
}
"""

# Isolated Ring-3 CRNMAC1 proc-macro worker ELF.
STAGE3_MACRO_RS = r"""#![no_std]
#![no_main]

use core::arch::asm;

#[panic_handler]
fn panic(_: &core::panic::PanicInfo) -> ! {
    exit(99)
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

fn sys_close(fd: u64) -> i64 {
    let ret: i64;
    unsafe {
        asm!(
            "int 0x81",
            inlateout("rax") 5u64 => ret,
            in("rdi") fd,
            clobber_abi("C"),
        );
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
    let fd = sys_open(b"/request", 0);
    if fd < 0 {
        let _ = sys_write(2, b"missing request");
        exit(2);
    }
    let mut buf = [0u8; 256];
    let n = sys_read(fd as u64, &mut buf);
    let _ = sys_close(fd as u64);
    if n <= 0 {
        let _ = sys_write(2, b"empty request");
        exit(2);
    }
    let req = &buf[..n as usize];
    if req.starts_with(b"CRNMAC1\ntwice\n0\n") {
        let reply = b"CRNMAC1\n11\n(20 + 1)* 2";
        let _ = sys_write(1, reply);
        exit(0);
    }
    let _ = sys_write(2, b"unknown macro");
    exit(2);
}
"""

# Real consumer application linked 3x natively via cranos-ld inside CranOS.
CONSUMER_APP_RS = r"""#![no_std]
#![no_main]

use core::arch::asm;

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
    let mut sum = 0u64;
    for part in "cranos,stage3,offline,store".split(',') {
        sum = sum.wrapping_add(part.len() as u64);
    }
    // 6 + 6 + 7 + 5 = 24; 24 + 18 = 42.
    let total = sum.wrapping_add(18);
    let mut buf = [0u8; 40];
    let prefix = b"NATIVE_STAGE3_LINK_OK sum=";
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
    cmd = [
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
        "-C",
        f"link-arg=-T{ROOT / 'crates/cranos-user/app.ld'}",
        "--sysroot",
        str(sysroot),
        "-o",
        str(out),
        str(src),
    ]
    subprocess.run(cmd, check=True)


def compile_ring3_obj(src: Path, out: Path, toolchain: str, spec: Path, sysroot: Path) -> None:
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


def build_stage3_v5_volume(
    tmp: Path,
    name: str,
    compiler_pin: str,
    script_elf: Path,
    macro_elf: Path,
    expected_stdout_sha: str | None,
) -> tuple[Path, str]:
    stage = tmp / f"stage_{name}"
    (stage / "cranos").mkdir(parents=True, exist_ok=True)
    (stage / "vendor/dep/src").mkdir(parents=True, exist_ok=True)
    (stage / "vendor/dep/out").mkdir(parents=True, exist_ok=True)
    (stage / "scripts").mkdir(parents=True, exist_ok=True)
    (stage / "macros").mkdir(parents=True, exist_ok=True)
    (stage / "inputs").mkdir(parents=True, exist_ok=True)

    (stage / "cranos/Cargo.lock").write_text("version = 4\n", encoding="utf-8")
    (stage / "cranos/Cargo.toml").write_text('[package]\nname = "app"\n', encoding="utf-8")
    (stage / "cranos/main.rs").write_text("fn main() {}\n", encoding="utf-8")
    (stage / "vendor/dep/Cargo.toml").write_text('[package]\nname = "dep"\n', encoding="utf-8")
    (stage / "vendor/dep/src/lib.rs").write_text("pub fn v() -> u64 { 42 }\n", encoding="utf-8")
    pre_gen = b"pub const PRE_PINNED: u32 = 7;\n"
    (stage / "vendor/dep/out/pre.rs").write_bytes(pre_gen)
    pre_gen_sha = hashlib.sha256(pre_gen).hexdigest()

    script_rel = f"scripts/{script_elf.name}"
    shutil.copyfile(script_elf, stage / script_rel)
    (stage / script_rel).chmod(0o755)
    macro_rel = f"macros/{macro_elf.name}"
    shutil.copyfile(macro_elf, stage / macro_rel)
    (stage / macro_rel).chmod(0o755)

    (stage / "inputs/0").write_text(
        "\n".join(
            sorted([
                "vendor/dep/Cargo.toml",
                "vendor/dep/out/pre.rs",
                "vendor/dep/src/lib.rs",
            ])
        )
        + "\n",
        encoding="utf-8",
    )
    (stage / "inputs/1").write_text(
        "\n".join(sorted(["cranos/Cargo.toml", "cranos/main.rs"])) + "\n",
        encoding="utf-8",
    )

    bs_line = f"build-script:elf {script_rel}"
    if expected_stdout_sha:
        bs_line += f" {expected_stdout_sha}"
    snapshot = "bb" * 32
    plan = "\n".join([
        f"v5 {compiler_pin} {snapshot}",
        "dep 2024 vendor/dep/src/lib.rs +stage3-demo",
        bs_line,
        f"generated:vendor/dep/out/pre.rs {pre_gen_sha}",
        f"proc-macro:priv:stage3_pm {macro_rel}",
        "app 2024 cranos/main.rs dep=0",
    ]) + "\n"
    (stage / "plan").write_text(plan, encoding="utf-8")
    img = tmp / f"{name}.img"
    pin = write_volume(stage, img)
    return img, pin


def tamper_volume_payload(src: Path, dst: Path) -> None:
    shutil.copyfile(src, dst)
    with dst.open("r+b") as image:
        header = image.read(4096)
        (index_len,) = struct.unpack_from("<I", header, 8)
        index_bytes = image.read(index_len)
        offset = 4096 + ((index_len + 4095) // 4096) * 4096
        extents = {}
        paths = {}
        for row in index_bytes.decode().splitlines():
            digest, _, length, path_name = row.split(" ", 3)
            if digest not in extents:
                extents[digest] = offset
                offset += ((int(length) + 4095) // 4096) * 4096
            paths[path_name] = extents[digest]
        target_off = paths["vendor/dep/out/pre.rs"]
        image.seek(target_off)
        b = image.read(1)[0]
        image.seek(target_off)
        image.write(bytes([b ^ 0x01]))


def run(tmp: Path, args: argparse.Namespace) -> None:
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

    gen_rs = tmp / "gen_cfg.rs"
    gen_rs.write_text(GEN_CFG_RS, encoding="utf-8")
    gen_elf = tmp / "gen_cfg.elf"
    compile_ring3_elf(gen_rs, gen_elf, args.toolchain, spec, sysroot)

    forged_rs = tmp / "forged_cfg.rs"
    forged_rs.write_text(FORGED_CFG_RS, encoding="utf-8")
    forged_elf = tmp / "forged_cfg.elf"
    compile_ring3_elf(forged_rs, forged_elf, args.toolchain, spec, sysroot)

    macro_rs = tmp / "stage3_macro.rs"
    macro_rs.write_text(STAGE3_MACRO_RS, encoding="utf-8")
    macro_elf = tmp / "stage3_macro.elf"
    compile_ring3_elf(macro_rs, macro_elf, args.toolchain, spec, sysroot)

    consumer_rs = tmp / "consumer_app.rs"
    consumer_rs.write_text(CONSUMER_APP_RS, encoding="utf-8")
    consumer_obj = tmp / "consumer_app.o"
    compile_ring3_obj(consumer_rs, consumer_obj, args.toolchain, spec, sysroot)

    obj_path = f"link/{consumer_obj.name}"
    vol_files = dict(sysroot_files)
    vol_files["bin/ld"] = args.linker
    vol_files[obj_path] = consumer_obj
    linker_vol = tmp / "linker_vol.img"
    compiler_pin = pack_volume(linker_vol, vol_files, release, commit, abi)

    expected_bs_stdout = (
        b"cargo::rerun-if-changed=src/lib.rs\n"
        b"cargo:rustc-check-cfg=cfg(stage3_verified)\n"
        b"cargo:rustc-cfg=stage3_verified\n"
        b"cargo:rustc-env=CFG_STAGE3_TAG=ok\n"
    )
    expected_bs_sha = hashlib.sha256(expected_bs_stdout).hexdigest()
    expected_gen_sha = hashlib.sha256(b"pub const STAGE3_VALUE: u64 = 42;\n").hexdigest()

    good_img, good_pin = build_stage3_v5_volume(
        tmp, "good_v5", compiler_pin, gen_elf, macro_elf, expected_bs_sha
    )
    forged_img, forged_pin = build_stage3_v5_volume(
        tmp, "forged_v5", compiler_pin, forged_elf, macro_elf, None
    )
    dup_img = tmp / "dup_v5.img"
    shutil.copyfile(good_img, dup_img)
    tampered_img = tmp / "tampered_v5.img"
    tamper_volume_payload(good_img, tampered_img)

    esp = tmp / "esp.img"
    build_image(str(args.efi), str(esp), None, net_cfg=NETWORK)

    grant = {
        "sha256": compiler_pin,
        "commit": commit,
        "files": ["bin/ld", obj_path, core_key, cb_key],
    }

    # Boot 1: verify valid CRANSRC1 v5 build-script + macro-worker execution, hostile build-script
    # fail-closed denial, and 3x deterministic native cranos-ld link+exec (zero Linux guest).
    def boot_primary(port: int) -> None:
        client = CranosClient("127.0.0.1", port)
        code, raw = client.post_json(
            "/build/stage3/verify",
            {
                "pin": good_pin,
                "compiler_pin": compiler_pin,
                "macro_request": "CRNMAC1\ntwice\n0\n20 + 1",
                "macro_worker": "macros/stage3_macro.elf",
            },
            timeout=120,
        )
        resp = json.loads(raw)
        assert code == 200 and resp.get("ok") is True, (code, resp)
        assert resp["linux_guest_launches"] == 0, resp
        assert resp["units"] == 2, resp
        assert resp["build_scripts_executed"] == 1, resp
        assert resp["build_script_directives"] == 4, resp
        assert resp["build_script_generated_files"] == 1, resp
        assert resp["last_generated_sha256"] == expected_gen_sha, resp
        assert resp["macro_workers_executed"] == 1, resp
        assert resp["macro_reply"] == "(20 + 1)* 2", resp
        assert resp["peak_live_macro_bytes"] <= resp["live_macro_budget_bytes"] == (32 << 20), resp
        assert resp["worker_allocated_after"] == 0 and resp["arena_bytes_after"] == 0, resp
        print(
            f"[1/5] PASS CRANSRC1 v5 sandboxed build-script + isolated proc-macro Ring-3 proof "
            f"(units={resp['units']}, directives={resp['build_script_directives']}, "
            f"gen_sha={resp['last_generated_sha256'][:12]}, macro_reply={resp['macro_reply']!r}, "
            f"linux_boots=0, leaks=0)",
            flush=True,
        )

        # [2/5] Hostile build script emitting cargo:rustc-link-arg MUST fail closed (HTTP 422).
        bad_code, bad_raw = client.post_json(
            "/build/stage3/verify",
            {"pin": forged_pin, "compiler_pin": compiler_pin},
            timeout=60,
        )
        bad_resp = json.loads(bad_raw)
        assert bad_code == 422 and bad_resp.get("ok") is False, (bad_code, bad_resp)
        assert get_json(client, "/worker/stats")["allocated_bytes"] == 0
        print(
            f"[2/5] PASS hostile build-script forged linker directive rejected fail-closed "
            f"({bad_resp.get('error')}, leaks=0)",
            flush=True,
        )

        # [3/5] 3x clean native cranos-ld static ELF64 link + Ring-3 execution determinism.
        link_hashes = set()
        for run_idx in range(3):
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
                        "out/stage3_app.elf",
                        obj_path,
                        core_key,
                        cb_key,
                    ],
                    "toolchain": grant,
                    "time_budget_ms": 60_000,
                },
            )
            res = wait_worker(client, started["id"], timeout_s=120)
            assert res.get("ok") and res["exit_code"] == 0 and res["fault_vector"] is None, res
            assert "CRANOS_LD_EXEC rc=0 fault=0 stdout=NATIVE_STAGE3_LINK_OK sum=42" in res["stdout"], res
            match = re.search(r"CRANOS_LD_OK [^\n]*sha256=([0-9a-f]{64})", res["stdout"])
            assert match, res["stdout"]
            link_hashes.add(match[1])
            assert res["allocated_bytes"] == 0, res
        assert len(link_hashes) == 1, link_hashes
        sha_hex = next(iter(link_hashes))
        print(
            f"[3/5] PASS 3x deterministic native cranos-ld link+exec "
            f"(sha256={sha_hex[:16]}..., stdout=NATIVE_STAGE3_LINK_OK sum=42, leaks=0)",
            flush=True,
        )

        # Optional full-scale real cranos-user CRANSRC1 v5 volume live verification!
        if args.full_volume:
            fc_code, fc_raw = client.post_json(
                "/build/stage3/verify",
                {"pin": args.full_pin, "compiler_pin": args.full_compiler_pin},
                timeout=300,
            )
            fc = json.loads(fc_raw)
            assert fc_code == 200 and fc.get("ok") is True, (fc_code, fc)
            assert fc["linux_guest_launches"] == 0, fc
            assert fc["units"] >= 142, fc
            assert fc["distinct_macro_workers"] >= 10, fc
            assert fc["macro_workers_executed"] == fc["distinct_macro_workers"], fc
            assert fc["peak_live_macro_bytes"] <= fc["live_macro_budget_bytes"] == (32 << 20), fc
            assert fc["worker_allocated_after"] == 0 and fc["arena_bytes_after"] == 0, fc
            print(
                f"[FULL] PASS live real cranos-user CRANSRC1 v5 Ring-3 proof "
                f"(units={fc['units']}, files={fc['total_source_files']}, "
                f"gen={fc['generated_files']}, macros_exec={fc['macro_workers_executed']}/"
                f"{fc['distinct_macro_workers']}, total_macro_mib={fc['total_macro_worker_bytes']/(1<<20):.2f}, "
                f"peak_live_mib={fc['peak_live_macro_bytes']/(1<<20):.2f}/32.00, "
                f"build_scripts_exec={fc['build_scripts_executed']}, leaks=0)",
                flush=True,
            )

    boot1_vols = [linker_vol, good_img, forged_img]
    if args.full_volume:
        boot1_vols.append(args.full_volume)
    probe(tmp, esp, volumes=tuple(boot1_vols), virtual_clock=True, memory_mib=4096, exercise=boot_primary)

    # Boot 2: duplicate CRANSRC1 volume MUST fail closed.
    def boot_dup(port: int) -> None:
        client = CranosClient("127.0.0.1", port)
        code, raw = client.post_json(
            "/build/stage3/verify",
            {"pin": good_pin, "compiler_pin": compiler_pin},
            timeout=60,
        )
        resp = json.loads(raw)
        assert code == 422 and resp.get("ok") is False and "ambiguous" in resp.get("error", ""), (code, resp)
        assert get_json(client, "/worker/stats")["allocated_bytes"] == 0
        print("[4/5] PASS duplicate CRANSRC1 volume rejected fail-closed (leaks=0)", flush=True)

    probe(tmp, esp, volumes=(good_img, dup_img), virtual_clock=True, memory_mib=4096, exercise=boot_dup)

    # Boot 3: 1-bit payload corruption inside CRANSRC1 MUST fail closed.
    def boot_tamper(port: int) -> None:
        client = CranosClient("127.0.0.1", port)
        code, raw = client.post_json(
            "/build/stage3/verify",
            {"pin": good_pin, "compiler_pin": compiler_pin},
            timeout=60,
        )
        resp = json.loads(raw)
        assert code == 422 and resp.get("ok") is False, (code, resp)
        assert get_json(client, "/worker/stats")["allocated_bytes"] == 0
        print(
            f"[5/5] PASS 1-bit CRANSRC1 payload corruption rejected fail-closed "
            f"({resp.get('error')}, leaks=0)",
            flush=True,
        )

    probe(tmp, esp, volumes=(tampered_img,), virtual_clock=True, memory_mib=4096, exercise=boot_tamper)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--efi", required=True, type=Path)
    parser.add_argument("--linker", required=True, type=Path)
    parser.add_argument("--toolchain", default="nightly")
    parser.add_argument("--full-volume", type=Path, help="Optional real full cranos-user CRANSRC1 v5 volume")
    parser.add_argument("--full-pin", help="SHA-256 pin for --full-volume")
    parser.add_argument("--full-compiler-pin", help="Compiler pin embedded in --full-volume plan")
    args = parser.parse_args()
    if bool(args.full_volume) != (bool(args.full_pin) and bool(args.full_compiler_pin)):
        parser.error("--full-volume, --full-pin, and --full-compiler-pin must appear together")
    with tempfile.TemporaryDirectory(prefix="cranos-stage3-") as directory:
        run(Path(directory), args)


if __name__ == "__main__":
    main()
