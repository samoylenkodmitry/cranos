#!/usr/bin/env python3
"""Run the frozen cranos-boot-info digest example without a Linux builder disk."""
import argparse
import hashlib
from pathlib import Path
import re
import shutil
import struct
import tempfile
import time

from cranos_ctl import CranosClient
from freeze_build import verified_settings, write_volume
from make_usb_image import build_image
from pack_source_store import pack
from test_native_compiler_boot import ROOT, call_tool, extract_build_id, wait_scan
from test_task_boot import probe
from test_worker_boot import NETWORK, get_json, post_json, wait_worker


def settings_volume(tmp, compiler_pin):
    """Exercise two different build script results with one compiler and one source."""
    tree = tmp / "settings"
    package = tree / "cranos"
    package.mkdir(parents=True)
    (package / "Cargo.lock").write_text("version = 4\n")
    (package / "lib.rs").write_text("""#![no_std]
#[cfg(any(all(first, second), not(any(first, second))))]
compile_error!("expected exactly one cfg");
pub fn value() -> &'static str {
    concat!(env!("CFG_LABEL"), "\\n")
}
""")
    (package / "main.rs").write_text("""#![no_std]
#![no_main]
extern crate cranos_hosted;
#[cfg(any(first, second))]
compile_error!("dependency settings leaked");
const _: () = assert!(option_env!("CFG_LABEL").is_none());
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.boot")]
pub extern "C" fn _start(version: u64) -> ! {
    unsafe { cranos_hosted::run(version, entry) }
}
fn entry() -> i32 {
    cranos_hosted::sys::write(1, one::value().as_bytes());
    cranos_hosted::sys::write(1, two::value().as_bytes());
    0
}
""")
    snapshot = pack(tree, tmp / "settings-store")
    plan = [f"v2 {compiler_pin} {snapshot}"]
    for name, cfg, label in [("one", "first", "first value=1"), ("two", "second", "second value=2")]:
        plan.append(f"{name} 2024 cranos/lib.rs")
        output = f"cargo:rustc-cfg={cfg}\ncargo:rustc-env=CFG_LABEL={label}\n".encode()
        plan.extend(verified_settings(output, hashlib.sha256(output).hexdigest(), package))
    plan.append("app 2024 cranos/main.rs one=0 two=1")
    (tree / "plan").write_text("\n".join(plan) + "\n")
    disk = tmp / "settings.img"
    return disk, write_volume(tree, disk)


def run(tmp, args):
    esp = tmp / "esp.img"
    compiler = tmp / "compiler.img"
    source = tmp / "source.img"
    shutil.copyfile(args.compiler, compiler)
    shutil.copyfile(args.source, source)
    build_image(str(args.efi), str(esp), None, net_cfg=NETWORK)
    command = "build --frozen " + args.pin

    def activate(port):
        client = CranosClient("127.0.0.1", port)
        scan = post_json(client, ROOT + "/verify", {"sha256": args.compiler_pin})
        status = wait_scan(client, scan["id"])
        assert status["state"] == "verified", status

        def build(cmd=command, action="run", **extra):
            return call_tool(client, "vm_exec", action=action, backend="native_process", cmd=cmd, **extra)

        return client, build

    def boot(port):
        client, build = activate(port)
        missing = build("build --frozen " + "0" * 64)
        assert "pinned frozen source volume not found" in missing, missing
        call_tool(client, "write_file", path="/ram/src/main.rs", content="compile_error!(\"ambient\");")
        mixed = build(inputs="src/main.rs")
        assert "no RAM inputs" in mixed, mixed

        hashes = set()
        for n in range(3):
            t = time.monotonic()
            result = build(command + " --exec" if n else command)
            assert "exit_status=0" in result and "worker_allocated_after=0 arena_bytes_after=0" in result, result
            assert f"frozen={args.pin}" in result and f"toolchain={args.compiler_pin} units=3" in result, result
            if n:
                expect = hashlib.sha256(b"").hexdigest()
                assert f"CRANOS_LD_EXEC rc=0 fault=0 stdout={expect}" in result, result
            else:
                assert "CRANOS_LD_EXEC" not in result, result
            match = re.search(r"app\.elf .*sha256=([0-9a-f]{64})", result)
            assert match, result
            hashes.add(match[1])
            print(f"build {n+1} in {time.monotonic()-t:.2f}s {result}", flush=True)
        assert len(hashes) == 1, hashes
        ident = extract_build_id(result)
        call_tool(client, "vm_exec", action="pin", build_id=ident)
        job = extract_build_id(build(action="start"))
        time.sleep(.1)
        cancel = call_tool(client, "vm_exec", action="cancel", build_id=job)
        assert "cancelled" in cancel, cancel
        assert get_json(client, "/worker/stats")["allocated_bytes"] == 0
        assert f"build_id={ident}:" in call_tool(client, "vm_exec", action="pinned")
        job = post_json(client, "/worker/start", {"build_id": ident, "artifact": "app.elf"})
        result = wait_worker(client, job["id"])
        assert result["exit_code"] == 0 and result["fault_vector"] is None, result
        assert expect in result["stdout"], result
        assert not result["workspace_files"] and result["allocated_bytes"] == 0, result
        print("PASS pinned frozen executable runs without source or compiler grants", flush=True)
        print("PASS frozen build repeatability, input isolation, cancellation and pin retention", flush=True)

    probe(tmp, esp, volumes=(compiler, source), virtual_clock=True, memory_mib=4096, exercise=boot)

    def rejection(volumes, expected):
        def check(port):
            client, build = activate(port)
            failure = build(command + " --exec")
            assert failure.startswith("error:") and expected in failure, failure
            assert "CRANOS_LD_EXEC" not in failure
            assert get_json(client, "/worker/stats")["allocated_bytes"] == 0
            print("PASS rejected " + expected, flush=True)

        probe(tmp, esp, volumes=(compiler, *volumes), virtual_clock=True, memory_mib=4096, exercise=check)

    duplicate = tmp / "duplicate.img"
    shutil.copyfile(source, duplicate)
    rejection((source, duplicate), "ambiguous frozen source volume")
    # The first payload can be an ungranted lockfile. Damage a verified
    # object instead. The index and its pin remain intact.
    with source.open("r+b") as image:
        size, = struct.unpack_from("<I", image.read(4096), 8)
        offset = 4096 + ((size + 4095) // 4096) * 4096
        extents = {}
        paths = {}
        for row in image.read(size).decode().splitlines():
            digest, _, length, name = row.split(" ", 3)
            if digest not in extents:
                extents[digest] = offset
                offset += ((int(length) + 4095) // 4096) * 4096
            paths[name] = extents[digest]
        offset = paths.get("inputs/0", paths["plan"])
        image.seek(offset)
        byte = image.read(1)[0]
        image.seek(offset)
        image.write(bytes([byte ^ 1]))
    rejection((source,), "invalid source object")

    settings, settings_pin = settings_volume(tmp, args.compiler_pin)

    def check_settings(port):
        _, build = activate(port)
        result = build(f"build --frozen {settings_pin} --exec")
        assert "exit_status=0" in result and "worker_allocated_after=0 arena_bytes_after=0" in result, result
        assert "CRANOS_LD_EXEC rc=0 fault=0 stdout=first value=1\nsecond value=2" in result, result
        print("PASS frozen compiler settings stayed local to each dependency", flush=True)

    probe(tmp, esp, volumes=(compiler, settings), virtual_clock=True, memory_mib=4096, exercise=check_settings)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--efi", required=True, type=Path)
    ap.add_argument("--compiler", required=True, type=Path)
    ap.add_argument("--compiler-pin", required=True)
    ap.add_argument("--source", required=True, type=Path)
    ap.add_argument("--pin", required=True)
    with tempfile.TemporaryDirectory() as directory:
        run(Path(directory), ap.parse_args())
