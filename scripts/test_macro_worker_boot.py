#!/usr/bin/env python3
"""Exercise a statically linked macro worker under the release CranOS EFI."""
import argparse
import shutil
from pathlib import Path
import tempfile

from make_usb_image import build_image
from test_native_compiler_boot import ROOT, call_tool, wait_scan
from test_task_boot import probe
from test_worker_boot import CranosClient, NETWORK, get_json, post_json, wait_allocated, wait_worker


def encode(name, item, attr=""):
    return f"CRNMAC1\n{name}\n{len(attr.encode())}\n{attr}{item}"


def decode(frame):
    version, length, body = frame.split("\n", 2)
    if version != "CRNMAC1" or length != str(len(body.encode())) or int(length) > 16384:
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


def exercise(port, pin):
    client = CranosClient("127.0.0.1", port)

    def start(request):
        return post_json(client, "/worker/start", {
            "elf": "MACRO.ELF", "args": ["macro"], "memory_limit": 32 << 20,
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
    invoke("CRNMAC2\ntwice\n0\n5", "invalid protocol")
    invoke(encode("missing", "x"), "unknown macro")
    invoke(encode("twice", "x", "abc"), "unexpected attributes")
    invoke("CRNMAC1\ntwice\n00\nx", "invalid length")
    invoke("CRNMAC1\noffset\n1\nα", "invalid attribute length")
    invoke(encode("twice", "(1"), "invalid tokens")
    invoke(encode("twice", "x" * 8192), "invalid request or registry")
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
        if args.volume:
            disk = tmp / "toolchain.img"
            shutil.copyfile(args.volume, disk)
        probe(tmp, image, model_disk=disk, virtual_clock=True, exercise=lambda port: exercise(port, args.pin))
