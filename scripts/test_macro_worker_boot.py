#!/usr/bin/env python3
"""Exercise a statically linked macro worker under the release CranOS EFI."""
import argparse
import re
import shutil
from pathlib import Path
import tempfile

from freeze_build import write_volume
from make_usb_image import build_image
from test_native_compiler_boot import ROOT, call_tool, wait_scan
from test_task_boot import probe
from test_worker_boot import CranosClient, NETWORK, get_json, post_json, wait_allocated, wait_worker


MAX_MACRO_REPLY = 4000 * 1024


def encode(name, item, attr=""):
    return f"CRNMAC1\n{name}\n{len(attr.encode())}\n{attr}{item}"


def decode(frame):
    version, length, body = frame.split("\n", 2)
    if version != "CRNMAC1" or length != str(len(body.encode())) or int(length) > MAX_MACRO_REPLY:
        raise ValueError("invalid reply")
    return body


def compile_consumer(client, pin, twice, shifted, tag):
    scan = post_json(client, f"{ROOT}/verify", {"sha256": pin})
    status = wait_scan(client, scan["id"])
    assert status["state"] == "verified", status
    assert status["result"]["compiler_present"] and status["result"]["linker_present"], status

    # Only fixed test inputs and the checked expansions below enter this source.
    source = f"""#![no_std]
#![no_main]
extern crate cranos_hosted;
use cranos_hosted::sys;
struct Sample;
{tag}
{shifted}
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.boot")]
pub extern "C" fn _start(version: u64) -> ! {{
    unsafe {{ cranos_hosted::run(version, app) }}
}}
fn app() -> i32 {{
    if ({twice}) != 42 || SHIFTED != 42 {{ return 1; }}
    sys::write(1, Sample::TAG.as_bytes());
    0
}}
"""
    call_tool(client, "write_file", path="/ram/src/app.rs", content=source)
    result = call_tool(client, "vm_exec", action="run", backend="native_process",
                       inputs="src/app.rs", cmd="build --exec")
    assert "backend=native layout=standalone" in result and "exit_status=0" in result, result
    assert "CRANOS_LD_EXEC rc=0 fault=0 stdout=Sample" in result, result
    assert "worker_allocated_after=0 arena_bytes_after=0" in result, result
    print("PASS native consumer evaluated both expressions to 42 and printed Sample", flush=True)


def compile_frozen_v3(client, compiler_pin, source_pin, bad_pin):
    hashes = set()
    for _ in range(3):
        result = call_tool(
            client,
            "vm_exec",
            action="run",
            backend="native_process",
            cmd=f"build --frozen {source_pin} --exec",
        )
        assert "backend=native layout=standalone" in result and "exit_status=0" in result, result
        assert f"frozen={source_pin}" in result and f"toolchain={compiler_pin} units=1 macros=3" in result, result
        assert "CRANOS_LD_EXEC rc=0 fault=0 stdout=Sample" in result, result
        assert "worker_allocated_after=0 arena_bytes_after=0" in result, result
        match = re.search(r"app\.elf .*sha256=([0-9a-f]{64})", result)
        assert match, result
        hashes.add(match[1])
    assert len(hashes) == 1, hashes
    print("PASS v3 frozen build expanded 3 isolated proc-macros inside CranOS with deterministic ELF hash", flush=True)

    # A failing macro worker in a v3 frozen plan must fail closed with zero leaked allocations.
    failed = call_tool(
        client,
        "vm_exec",
        action="run",
        backend="native_process",
        cmd=f"build --frozen {bad_pin} --exec",
    )
    assert failed.startswith("error:") and "macro=macros/examples.elf" in failed, failed
    assert "CRANOS_LD_EXEC" not in failed, failed
    assert "worker_allocated_after=0 arena_bytes_after=0" in failed, failed
    assert get_json(client, "/worker/stats")["allocated_bytes"] == 0
    print("PASS v3 frozen build rejected panicking proc-macro cleanly with zero leaked memory", flush=True)


def build_v3_macro_volume(dest_dir: Path, worker_path: Path, compiler_pin: str, *, bad_macro: bool = False) -> str:
    stage = dest_dir / ("bad_stage" if bad_macro else "v3_stage")
    (stage / "cranos").mkdir(parents=True, exist_ok=True)
    (stage / "macros").mkdir(parents=True, exist_ok=True)
    (stage / "cranos/Cargo.lock").write_text("version = 4\n", encoding="utf-8")
    shutil.copyfile(worker_path, stage / "macros/examples.elf")
    (stage / "macros/examples.elf").chmod(0o755)
    (stage / "cranos/twice.req").write_text(encode("twice", "20 + 1"), encoding="utf-8")
    (stage / "cranos/shifted.req").write_text(encode("offset", "const BASE: i32 = 5;", "37"), encoding="utf-8")
    (stage / "cranos/tag.req").write_text(
        encode("tag", "enum Bad {}" if bad_macro else "struct Sample;"),
        encoding="utf-8",
    )
    (stage / "cranos/main.rs").write_text(
        """#![no_std]
#![no_main]
extern crate cranos_hosted;
use cranos_hosted::sys;
struct Sample;
include!("/gen/tag.rs");
include!("/gen/shifted.rs");
#[unsafe(no_mangle)]
#[unsafe(link_section = ".text.boot")]
pub extern "C" fn _start(version: u64) -> ! {
    unsafe { cranos_hosted::run(version, app) }
}
fn app() -> i32 {
    if (include!("/gen/twice.rs")) != 42 || SHIFTED != 42 { return 1; }
    sys::write(1, Sample::TAG.as_bytes());
    0
}
""",
        encoding="utf-8",
    )
    snapshot = "bb" * 32
    plan = (
        f"v3 {compiler_pin} {snapshot}\n"
        "app 2024 cranos/main.rs\n"
        "macro:macros/examples.elf cranos/twice.req gen/twice.rs\n"
        "macro:macros/examples.elf cranos/shifted.req gen/shifted.rs\n"
        "macro:macros/examples.elf cranos/tag.req gen/tag.rs\n"
    )
    (stage / "plan").write_text(plan, encoding="utf-8")
    img = dest_dir / ("bad_source.img" if bad_macro else "v3_source.img")
    return write_volume(stage, img)


def exercise(port, pin, v3_pins=None):
    client = CranosClient("127.0.0.1", port)

    def start(request):
        return post_json(client, "/worker/start", {
            "elf": "MACRO.ELF", "args": ["macro"], "memory_limit": 64 << 20,
            "time_budget_ms": 10000, "inline_files": [["request", request]],
        })["id"]

    def invoke(request, error=None):
        result = wait_worker(client, start(request))
        assert result["fault_vector"] is None and result["allocated_bytes"] == 0, result
        assert dict(result["workspace_files"]) == {"request": len(request.encode())}, result
        if error is not None:
            assert result["exit_code"] == 2 and result["stderr"] == error and not result["stdout"], result
            return
        assert result["exit_code"] == 0 and not result["stderr"], result
        output = decode(result["stdout"])
        print("Expanded", repr(output), flush=True)
        return output

    first = invoke(encode("twice", "20 + 1"))
    shifted = invoke(encode("offset", "const BASE: i32 = 5;", "37"))
    tag = invoke(encode("tag", "struct Sample;"))
    assert first == "(20 + 1)* 2", first
    assert shifted == "const BASE : i32 = 5 ; const SHIFTED : i32 = BASE + (37);", shifted
    assert tag == """impl Sample {const TAG : &'static str = "Sample";}""", tag
    assert invoke(encode("twice", "β + 2")) == "(β + 2)* 2"
    v2_req = "CRNMAC2\nwrap_caller\n0\n20 + 1"
    v2_res = wait_worker(client, start(v2_req))
    assert v2_res["fault_vector"] is None and v2_res["allocated_bytes"] == 0, v2_res
    assert v2_res["exit_code"] == 0 and not v2_res["stderr"], v2_res
    v2_ver, v2_len, v2_body = v2_res["stdout"].split("\n", 2)
    assert v2_ver == "CRNMAC2" and v2_len == str(len(v2_body.encode())), v2_res["stdout"]
    assert (
        "G 0 1 1 3\n" in v2_body
        and "L 4 2 0 2 0\n20\n" in v2_body
        and "P 4 43 0\n" in v2_body
        and "P 1 42 0\n" in v2_body
        and "L 3 2 0 1 0\n2\n" in v2_body
    ), v2_body
    print("PASS CRNMAC2 preserves distinct caller (4), call_site (1), and mixed_site (3) spans", flush=True)
    invoke("CRNMAC9\ntwice\n0\n5", "invalid protocol")
    invoke(encode("missing", "x"), "unknown macro")
    invoke(encode("twice", "x", "abc"), "unexpected attributes")
    invoke("CRNMAC1\ntwice\n00\nx", "invalid length")
    invoke("CRNMAC1\noffset\n1\nα", "invalid attribute length")
    invoke(encode("twice", "(1"), "invalid tokens")
    invoke(encode("twice", "x" * (512 * 1024)), "invalid request or registry")
    invoke(encode("repeat", ""), "reply too large")

    # A panic inside a faulty macro must leave no reply or resident pages.
    fault = wait_worker(client, start(encode("tag", "enum Bad {}")), expect_ok=False)
    assert fault["exit_code"] != 0 or fault["fault_vector"] is not None, fault
    assert fault["allocated_bytes"] == 0 and not fault["stdout"], fault

    spin = start(encode("spin", ""))
    wait_allocated(client, spin)
    cancelled = post_json(client, "/worker/cancel", {"id": spin})
    assert cancelled["cancelled"] and cancelled["allocated_bytes"] == 0, cancelled
    assert invoke(encode("twice", "20 + 1")) == first
    stats = get_json(client, "/worker/stats")
    assert not stats["busy"] and stats["allocated_bytes"] == 0, stats
    print("PASS isolated macro expansion, bounds, panic recovery and cancellation", flush=True)
    if pin:
        compile_consumer(client, pin, first, shifted, tag)
        if v3_pins:
            compile_frozen_v3(client, pin, v3_pins[0], v3_pins[1])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--efi", required=True, type=Path)
    parser.add_argument("--worker", required=True, type=Path)
    parser.add_argument("--volume", type=Path, help="CRANBLD1 volume with native rustc and ld")
    parser.add_argument("--pin", help="Independent manifest SHA-256 for --volume")
    args = parser.parse_args()
    if bool(args.volume) != bool(args.pin):
        parser.error("--volume and --pin must appear together")
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        image = tmp / "worker.img"
        build_image(str(args.efi), str(image), None,
                    extra_esp_files=[("MACRO.ELF", str(args.worker))], net_cfg=NETWORK)
        disk = None
        extra_volumes = ()
        v3_pins = None
        if args.volume:
            disk = tmp / "toolchain.img"
            shutil.copyfile(args.volume, disk)
            good_pin = build_v3_macro_volume(tmp, args.worker, args.pin, bad_macro=False)
            bad_pin = build_v3_macro_volume(tmp, args.worker, args.pin, bad_macro=True)
            v3_pins = (good_pin, bad_pin)
            extra_volumes = (tmp / "v3_source.img", tmp / "bad_source.img")
        probe(
            tmp,
            image,
            model_disk=disk,
            volumes=extra_volumes,
            virtual_clock=True,
            exercise=lambda port: exercise(port, args.pin, v3_pins),
        )
