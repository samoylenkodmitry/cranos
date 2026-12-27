#!/usr/bin/env python3
"""End-to-end KVM proof for Issue #2:

Unseen WGSL -> in-kernel Naga SPIR-V 1.3 -> trusted Mesa 26.0.1 NAK compiler (either
standalone Ring-3 `NAK_COMP.ELF` with zero Linux guest boots, ephemeral `CRWS0001` Linux
guest reference, or bit-exact `--mode compare` differential parity across both) ->
verified CRNV -> pinned CRNP v2 + per-surface OpaqueShaderHandle -> CranScript ShaderRect
live render -> cross-surface isolation denial -> Ring-3 fault/timeout containment &
post-fault recovery -> complete teardown proof, with malformed inputs rejected HTTP 422.
"""
from __future__ import annotations

import argparse
import json
import os
import re
import secrets
import shutil
import socket
import struct
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import zlib
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))

from make_usb_image import build_image
from test_ext4_boot import SECTOR, build_minimal_ntfs_partition
from test_task_boot import ovmf_paths

NET_CFG = "ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3"


def host_cpu_flags() -> tuple[bool, bool]:
    cpuinfo = ""
    try:
        cpuinfo = Path("/proc/cpuinfo").read_text(errors="replace")
    except OSError:
        pass
    has_vmx = ("GenuineIntel" in cpuinfo) and (" vmx" in cpuinfo or "\tvmx" in cpuinfo)
    has_svm = ("AuthenticAMD" in cpuinfo) and (" svm" in cpuinfo or "\tsvm" in cpuinfo)
    return has_vmx, has_svm


def build_initrd(out_cpo: Path) -> None:
    with tempfile.TemporaryDirectory(prefix="cranos-nak-initrd-") as td:
        tmp = Path(td)
        init_bin = tmp / "init"
        subprocess.run(
            [
                "cc",
                "-Os",
                "-ffreestanding",
                "-fno-stack-protector",
                "-static",
                "-nostdlib",
                "-mstackrealign",
                str(SCRIPTS / "cranos_builder_init.c"),
                "-o",
                str(init_bin),
            ],
            check=True,
        )
        proc = subprocess.run(
            ["cpio", "-o", "-H", "newc"],
            cwd=tmp,
            input=b"init\n",
            capture_output=True,
            check=True,
        )
        out_cpo.write_bytes(proc.stdout)


def copy_with_libs(binary: Path, tree: Path, dest_rel: str) -> None:
    dest = tree / dest_rel
    dest.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(binary, dest)
    dest.chmod(0o755)
    out = subprocess.check_output(["ldd", str(binary)], text=True)
    for line in out.splitlines():
        m = re.search(r"=>\s+(\S+)", line)
        lib = Path(m.group(1)) if m else None
        if lib is None:
            m2 = re.match(r"\s*(/\S+)", line)
            if m2 and "linux-vdso" not in m2.group(1):
                lib = Path(m2.group(1))
        if lib is None or not lib.exists():
            continue
        real = lib.resolve()
        # `cranos_builder_init.c` symlinks /usr -> /mnt/usr and /lib,/lib64 -> /mnt/usr/lib.
        target_dir = tree / "usr/lib"
        target_dir.mkdir(parents=True, exist_ok=True)
        for name in {lib.name, real.name}:
            dst = target_dir / name
            if not dst.exists():
                shutil.copy2(real, dst)


def build_nak_builder_image(nak_bin: Path, out_img: Path) -> None:
    with tempfile.TemporaryDirectory(prefix="cranos-nak-rootfs-") as td:
        tree = Path(td) / "tree"
        for d in ("usr/bin", "usr/local/bin", "usr/lib", "tmp", "work", "dev", "proc", "sys"):
            (tree / d).mkdir(parents=True, exist_ok=True)
        bash_bin = Path(shutil.which("bash") or "/usr/bin/bash")
        mkdir_bin = Path(shutil.which("mkdir") or "/usr/bin/mkdir")
        copy_with_libs(bash_bin, tree, "usr/bin/bash")
        copy_with_libs(mkdir_bin, tree, "usr/bin/mkdir")
        copy_with_libs(nak_bin, tree, "usr/bin/cranos-nak-compile")

        total = sum(p.stat().st_size for p in tree.rglob("*") if p.is_file())
        size = ((total + (32 << 20)) + (1 << 20) - 1) // (1 << 20) * (1 << 20)
        if out_img.exists():
            out_img.unlink()
        with out_img.open("wb") as f:
            f.truncate(size)
        subprocess.run(
            ["mkfs.ext4", "-q", "-F", "-b", "4096", "-m", "0", "-d", str(tree), str(out_img)],
            check=True,
        )


def build_data_disk(builder_img: Path, out_disk: Path, stage_root: Path) -> None:
    if stage_root.exists():
        shutil.rmtree(stage_root)
    (stage_root / "cranos").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(builder_img, stage_root / "cranos/slotb_builder.img")

    part_img = Path(str(out_disk) + ".part")
    for p in (part_img, out_disk):
        if p.exists():
            p.unlink()
    total_bytes = sum(p.stat().st_size for p in stage_root.rglob("*") if p.is_file())
    model_mb = ((total_bytes + (1 << 20) - 1) >> 20) + 64
    subprocess.check_call(["truncate", "-s", f"{model_mb}M", str(part_img)])
    subprocess.check_call(
        ["mkfs.ext4", "-q", "-F", "-b", "4096", "-m", "0", "-d", str(stage_root), str(part_img)]
    )

    ntfs_blob = build_minimal_ntfs_partition()
    ntfs_sectors = len(ntfs_blob) // SECTOR
    part_sectors = (model_mb * 1024 * 1024) // SECTOR
    start_lba = 2048
    end_lba = start_lba + part_sectors - 1
    ntfs_start_lba = end_lba + 1
    ntfs_end_lba = ntfs_start_lba + ntfs_sectors - 1
    total_lbas = ntfs_end_lba + 2048

    mbr = bytearray(SECTOR)
    struct.pack_into(
        "<BBBBBBBBII",
        mbr,
        446,
        0x00,
        0x00,
        0x02,
        0x00,
        0xEE,
        0xFF,
        0xFF,
        0xFF,
        1,
        min(total_lbas - 1, 0xFFFFFFFF),
    )
    mbr[510:512] = b"\x55\xAA"

    entries = bytearray(128 * 128)
    linux_fs_guid = uuid.UUID("0FC63DAF-8483-4772-8E79-3D69D8477DE4").bytes_le
    ms_basic_guid = uuid.UUID("EBD0A0A2-B9E5-4433-87C0-68B6B72699C7").bytes_le
    struct.pack_into(
        "<16s16sQQQ72s",
        entries,
        0,
        linux_fs_guid,
        uuid.uuid4().bytes_le,
        start_lba,
        end_lba,
        0,
        "cranos-data".encode("utf-16le"),
    )
    struct.pack_into(
        "<16s16sQQQ72s",
        entries,
        128,
        ms_basic_guid,
        uuid.uuid4().bytes_le,
        ntfs_start_lba,
        ntfs_end_lba,
        0,
        "win-rescue".encode("utf-16le"),
    )
    entries_crc = zlib.crc32(entries) & 0xFFFFFFFF

    def gpt_header(my_lba: int, alt_lba: int, entries_lba: int) -> bytes:
        h = bytearray(SECTOR)
        struct.pack_into(
            "<8sIIIIQQQQ16sQIII",
            h,
            0,
            b"EFI PART",
            0x00010000,
            92,
            0,
            0,
            my_lba,
            alt_lba,
            34,
            total_lbas - 34,
            uuid.uuid4().bytes_le,
            entries_lba,
            128,
            128,
            entries_crc,
        )
        crc = zlib.crc32(h[:92]) & 0xFFFFFFFF
        struct.pack_into("<I", h, 16, crc)
        return bytes(h)

    with out_disk.open("wb") as f:
        f.truncate(total_lbas * SECTOR)
        f.seek(0)
        f.write(mbr)
        f.seek(SECTOR)
        f.write(gpt_header(1, total_lbas - 1, 2))
        f.seek(2 * SECTOR)
        f.write(entries)
        f.seek(start_lba * SECTOR)
        with part_img.open("rb") as pf:
            shutil.copyfileobj(pf, f, length=4 * 1024 * 1024)
        f.seek(ntfs_start_lba * SECTOR)
        f.write(ntfs_blob)
        f.seek((total_lbas - 33) * SECTOR)
        f.write(entries)
        f.seek((total_lbas - 1) * SECTOR)
        f.write(gpt_header(total_lbas - 1, 1, total_lbas - 33))
    part_img.unlink()


def http_req(port: int, method: str, path: str, body: bytes | str | None = None, timeout: float = 90.0) -> tuple[int, bytes]:
    url = f"http://127.0.0.1:{port}{path}"
    data = body.encode("utf-8") if isinstance(body, str) else body
    req = urllib.request.Request(url, data=data, method=method)
    if data is not None:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read()
    except urllib.error.HTTPError as e:
        return e.code, e.read()


def http_json(port: int, method: str, path: str, body: bytes | str | dict | None = None, timeout: float = 90.0) -> tuple[int, dict]:
    raw_body = json.dumps(body) if isinstance(body, dict) else body
    code, raw = http_req(port, method, path, raw_body, timeout=timeout)
    return code, json.loads(raw.decode("utf-8"))


def start_qemu(
    tmp: Path,
    esp: Path,
    disk: Path | None,
    *,
    cpus: int,
    memory_mib: int,
    require_nested_virt: bool,
) -> tuple[subprocess.Popen, int, Path]:
    code, template = ovmf_paths()
    vars_fd = tmp / "vars.fd"
    shutil.copyfile(template, vars_fd)
    log = tmp / "serial.log"
    log.write_text("", encoding="utf-8")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    has_vmx, has_svm = host_cpu_flags()
    if require_nested_virt:
        if os.access("/dev/kvm", os.R_OK | os.W_OK) and has_vmx:
            accel = ["-enable-kvm", "-cpu", "host,+vmx"]
        elif os.access("/dev/kvm", os.R_OK | os.W_OK) and has_svm:
            accel = ["-enable-kvm", "-cpu", "host,+svm"]
        else:
            raise RuntimeError("nested KVM with Intel VMX or AMD SVM is required")
    elif os.access("/dev/kvm", os.R_OK | os.W_OK):
        accel = ["-enable-kvm", "-cpu", "host"]
    else:
        accel = ["-cpu", "qemu64"]

    cmd = [
        "qemu-system-x86_64",
        "-machine", "q35",
        *accel,
        "-m", str(memory_mib),
        "-smp", str(cpus),
        "-drive", f"if=pflash,format=raw,readonly=on,file={code}",
        "-drive", f"if=pflash,format=raw,file={vars_fd}",
        "-drive", f"id=esp,if=none,format=raw,file={esp}",
        "-device", "nvme,drive=esp,serial=NAKE2EESP",
    ]
    if disk is not None:
        cmd.extend([
            "-drive", f"id=data,if=none,format=raw,file={disk}",
            "-device", "nvme,drive=data,serial=NAKE2EDATA",
        ])
    cmd.extend([
        "-netdev", f"user,id=n,restrict=on,hostfwd=tcp:127.0.0.1:{port}-:8080",
        "-device", "e1000,netdev=n,id=ethernet,bus=pcie.0",
        "-vga", "std",
        "-display", "none",
        "-serial", f"file:{log}",
        "-monitor", "none",
        "-no-reboot",
    ])
    proc = subprocess.Popen(cmd)
    deadline = time.monotonic() + 30.0
    while time.monotonic() < deadline and proc.poll() is None:
        try:
            st, js = http_json(port, "GET", "/health", timeout=2.0)
            if st == 200 and js.get("status") == "ok":
                return proc, port, log
        except Exception:
            time.sleep(0.1)
    proc.terminate()
    raise RuntimeError(f"CranOS failed to boot:\n{log.read_text(errors='replace')[-2000:]}")


def exercise(port: int, *, mode: str, nonce: int) -> dict:
    assert mode in ("ring3", "guest"), mode
    if mode == "ring3":
        st, cstat = http_json(port, "GET", "/gpu/compiler/status")
        assert st == 200 and cstat.get("ok") is True, (st, cstat)
        assert cstat.get("installed") is True, cstat
        assert cstat.get("source_path") == "/EFI/cranos/NAK_COMP.ELF", cstat
        assert int(cstat["elf_bytes"]) >= 1_000_000, cstat
        assert int(cstat["linux_guest_boots"]) == 0, cstat
        assert int(cstat["ring3_allocated_bytes"]) == 0, cstat
        print(
            f"[1/8] ring3_nak ready: path={cstat['source_path']} elf={cstat['elf_bytes']}B "
            f"fnv1a={cstat['elf_fnv1a64']} linux_guest_boots=0",
            flush=True,
        )
    else:
        st, virt = http_json(port, "GET", "/vm/virt/status")
        assert st == 200 and virt.get("hardware_virt_ready") is True, virt
        backend = virt.get("active_backend")
        print(f"[1/8] hardware virt ready: backend={backend}", flush=True)

    st, wgpu_before = http_json(port, "GET", "/gpu/wgpu")
    assert st == 200 and wgpu_before.get("enabled") is True, wgpu_before
    handles_baseline = int(wgpu_before["shader_handles"])
    expected_cid_hex = str(wgpu_before["expected_compiler_id"]).lower()
    assert expected_cid_hex.startswith("0x") and int(expected_cid_hex, 16) != 0, wgpu_before
    print(f"[1/8] wgpu_custom baseline: handles={handles_baseline} expected_compiler_id={expected_cid_hex}", flush=True)

    # 2. Malformed & adversarial WGSL/SPIR-V inputs -> HTTP 422 fail-closed, 0 leaked handles.
    malformed_cases = [
        ("missing_surface_id", "/gpu/compile_wgsl?stage=fs&entry=main", "@fragment fn main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }"),
        ("syntax_error", "/gpu/compile_wgsl?surface_id=501&stage=fs&entry=main", "@fragment fn main( -> broken"),
        ("invalid_stage", "/gpu/compile_wgsl?surface_id=501&stage=geom&entry=main", "@fragment fn main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }"),
        ("shell_injection_entry", "/gpu/compile_wgsl?surface_id=501&stage=fs&entry=main;id", "@fragment fn main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }"),
        ("unsupported_sm", "/gpu/compile_wgsl?surface_id=501&stage=fs&entry=main&sm=50", "@fragment fn main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }"),
        ("restricted_compute", "/gpu/compile_wgsl?surface_id=501&stage=cs&entry=main&policy=restricted", "@compute @workgroup_size(1) fn main() {}"),
        ("restricted_storage_write", "/gpu/compile_wgsl?surface_id=501&stage=fs&entry=main&policy=restricted",
         "@group(0) @binding(0) var<storage, read_write> out_buf: array<u32>;\n@fragment fn main() -> @location(0) vec4<f32> { out_buf[0] = 1u; return vec4<f32>(1.0); }"),
        ("restricted_atomic", "/gpu/compile_wgsl?surface_id=501&stage=fs&entry=main&policy=restricted",
         "@group(0) @binding(0) var<storage, read_write> counter: atomic<u32>;\n@fragment fn main() -> @location(0) vec4<f32> { let _v = atomicAdd(&counter, 1u); return vec4<f32>(1.0); }"),
        ("restricted_oversized_ubo", "/gpu/compile_wgsl?surface_id=501&stage=fs&entry=main&policy=restricted",
         "struct Big { data: array<vec4<f32>, 32> };\n@group(0) @binding(0) var<uniform> big: Big;\n@fragment fn main() -> @location(0) vec4<f32> { return big.data[0]; }"),
        ("missing_entry", "/gpu/compile_wgsl?surface_id=501&stage=fs&entry=not_present", "@fragment fn main() -> @location(0) vec4<f32> { return vec4<f32>(1.0); }"),
    ]
    for label, path, wgsl in malformed_cases:
        code, resp = http_json(port, "POST", path, wgsl)
        assert code == 422 and resp.get("ok") is False, f"{label}: expected 422, got {code} {resp}"
    bad_spv_path = "/EFI/cranos/NAK_COMP.ELF" if mode == "ring3" else "/EFI/cranos/CRANOSBL.CPO"
    code, spv_err = http_json(port, "POST", f"/gpu/compile_spirv?surface_id=501&path={bad_spv_path}&stage=fs&entry=main&sm=75", "")
    assert code == 422 and spv_err.get("ok") is False, (code, spv_err)

    _, wgpu_after_422 = http_json(port, "GET", "/gpu/wgpu")
    assert int(wgpu_after_422["shader_handles"]) == handles_baseline, wgpu_after_422
    print(f"[2/8] malformed input gate: {len(malformed_cases) + 1}/{len(malformed_cases) + 1} rejected with HTTP 422, 0 leaked handles", flush=True)

    # 3. Compile TWO genuinely unseen WGSL fragment shaders (shared nonce across compare mode).
    entry_a = f"fs_unseen_emerald_{nonce}"
    entry_b = f"fs_unseen_amber_{nonce}"
    entry_c = f"fs_unseen_postfault_{nonce}"
    wgsl_a = f"""
// Unseen run nonce {nonce}
@fragment fn {entry_a}(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {{
    let u = clamp(pos.x / 64.0, 0.0, 1.0);
    let v = clamp(pos.y / 64.0, 0.0, 1.0);
    let cx = floor(pos.x / 8.0);
    let cy = floor(pos.y / 8.0);
    let checker = fract((cx + cy) * 0.5) * 2.0;
    let r = mix(0.08, 0.28, u) + checker * 0.05;
    let g = mix(0.45, 0.92, v);
    let b = mix(0.35, 0.78, u * 0.5 + v * 0.5);
    return vec4<f32>(r, g, b, 1.0);
}}
"""
    wgsl_b = f"""
// Unseen run nonce {nonce} variant B
@fragment fn {entry_b}(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {{
    let u = clamp(pos.x / 64.0, 0.0, 1.0);
    let v = clamp(pos.y / 64.0, 0.0, 1.0);
    let r = mix(0.75, 0.98, u);
    let g = mix(0.25, 0.62, v);
    let b = mix(0.10, 0.45, 1.0 - u);
    return vec4<f32>(r, g, b, 1.0);
}}
"""

    # Spawn CranScript app first to obtain real immutable surface_a and surface_b.
    starter = 'fn App() { Column(Modifier.fill_max_width(), || { Text("Waiting for unseen WGSL"); }); }'
    code, tool_run = http_json(port, "POST", "/tool", {"name": "compose_app", "args": {"action": "run", "name": "nak_shader_a", "title": "NakShaderA", "code": starter}})
    assert code == 200 and tool_run.get("ok") and not str(tool_run.get("result", "")).startswith("error:"), (code, tool_run)
    code, spawn_a = http_json(port, "POST", "/tool", {"name": "compose_app", "args": {"action": "spawn", "name": "nak_shader_a", "title": "NakShaderA"}})
    assert code == 200 and spawn_a.get("ok") and str(spawn_a.get("result", "")).startswith("{"), (code, spawn_a)
    spawn_a_data = json.loads(spawn_a["result"])
    surface_a = int(spawn_a_data["surface"])
    assert surface_a > 0, spawn_a_data

    code, spawn_b = http_json(port, "POST", "/tool", {"name": "compose_app", "args": {"action": "spawn", "name": "nak_shader_a", "title": "NakShaderB"}})
    assert code == 200 and spawn_b.get("ok") and str(spawn_b.get("result", "")).startswith("{"), (code, spawn_b)
    spawn_b_data = json.loads(spawn_b["result"])
    surface_b = int(spawn_b_data["surface"])
    assert surface_b > 0 and surface_b != surface_a, spawn_b_data
    print(f"[3/8] spawned CranScript surfaces: surface_a={surface_a} surface_b={surface_b}", flush=True)

    t0 = time.monotonic()
    code, comp_a = http_json(
        port,
        "POST",
        f"/gpu/compile_wgsl?surface_id={surface_a}&stage=fs&entry={entry_a}&policy=restricted&sm=75",
        wgsl_a,
        timeout=120.0,
    )
    dt_a = time.monotonic() - t0
    assert code == 200 and comp_a.get("ok") is True, (code, comp_a)
    handle_a = int(comp_a["handle_id"])
    assert handle_a > 0, comp_a
    assert comp_a["surface_id"] == surface_a, comp_a
    assert comp_a["sm"] == 75, comp_a
    assert comp_a["compiler_id"] == expected_cid_hex, comp_a
    assert int(comp_a["spirv_bytes"]) >= 200, comp_a
    assert int(comp_a["crnv_bytes"]) >= 128, comp_a
    assert comp_a["guest_reclaimed"] is True, comp_a
    assert comp_a["guest_arena_after"] == comp_a["guest_arena_before"], comp_a
    assert comp_a["active_builders_after"] == 0, comp_a
    assert comp_a["ring3_bytes_after"] == comp_a["ring3_bytes_before"], comp_a
    assert str(comp_a["crnv_fnv1a64"]).startswith("0x") and int(comp_a["crnv_fnv1a64"], 16) != 0, comp_a
    assert str(comp_a["crnp_fnv1a64"]).startswith("0x") and int(comp_a["crnp_fnv1a64"], 16) != 0, comp_a
    if mode == "ring3":
        assert comp_a["guest_backend"] == "ring3_nak", comp_a
        assert int(comp_a["linux_guest_boots"]) == 0, comp_a
    else:
        assert comp_a["guest_backend"] in ("vtx", "svm"), comp_a
        assert int(comp_a["linux_guest_boots"]) >= 1, comp_a
    print(
        f"[4/8] unseen WGSL A compiled in {dt_a:.2f}s via {comp_a['guest_backend']}: "
        f"handle={handle_a} spirv={comp_a['spirv_bytes']}B crnv={comp_a['crnv_bytes']}B "
        f"crnv_hash={comp_a['crnv_fnv1a64']} crnp_hash={comp_a['crnp_fnv1a64']} "
        f"linux_guest_boots={comp_a['linux_guest_boots']} ring3_bytes={comp_a['ring3_bytes_before']}->{comp_a['ring3_bytes_after']}",
        flush=True,
    )

    t1 = time.monotonic()
    code, comp_b = http_json(
        port,
        "POST",
        f"/gpu/compile_wgsl?surface_id={surface_a}&stage=fs&entry={entry_b}&policy=restricted&sm=75",
        wgsl_b,
        timeout=120.0,
    )
    dt_b = time.monotonic() - t1
    assert code == 200 and comp_b.get("ok") is True, (code, comp_b)
    handle_b = int(comp_b["handle_id"])
    assert handle_b > 0 and handle_b != handle_a, (handle_a, handle_b, comp_b)
    assert comp_b["naga_hash"] != comp_a["naga_hash"], (comp_a, comp_b)
    assert comp_b["crnv_fnv1a64"] != comp_a["crnv_fnv1a64"], (comp_a, comp_b)
    assert comp_b["crnp_fnv1a64"] != comp_a["crnp_fnv1a64"], (comp_a, comp_b)
    assert comp_b["guest_reclaimed"] is True and comp_b["active_builders_after"] == 0, comp_b
    assert comp_b["ring3_bytes_after"] == comp_b["ring3_bytes_before"], comp_b
    if mode == "ring3":
        assert comp_b["guest_backend"] == "ring3_nak", comp_b
        assert int(comp_b["linux_guest_boots"]) == 0, comp_b
    else:
        assert comp_b["guest_backend"] in ("vtx", "svm"), comp_b
        assert int(comp_b["linux_guest_boots"]) >= 2, comp_b
    print(
        f"[4/8] unseen WGSL B compiled in {dt_b:.2f}s via {comp_b['guest_backend']}: "
        f"handle={handle_b} spirv={comp_b['spirv_bytes']}B crnv={comp_b['crnv_bytes']}B "
        f"crnp_hash={comp_b['crnp_fnv1a64']} linux_guest_boots={comp_b['linux_guest_boots']}",
        flush=True,
    )

    # 5. Bind handle_a and handle_b into CranScript ShaderRect and render live via wgpu::custom.
    cs_a = (
        f'fn App() {{\n'
        f'    Column(Modifier.fill_max_width(), || {{\n'
        f'        Text("Unseen WGSL Shader A");\n'
        f'        ShaderRect(Modifier.fill_max_width().height(120.0), {handle_a});\n'
        f'    }});\n'
        f'}}\n'
    )
    code, r1 = http_json(port, "POST", "/tool", {"name": "compose_app", "args": {"action": "run", "name": "nak_render_a", "title": "NakRenderA", "code": cs_a}})
    assert code == 200 and r1.get("ok") and not str(r1.get("result", "")).startswith("error:"), (code, r1)
    code, rend_a = http_json(port, "POST", "/compose/shader/render", {"app": "nak_render_a", "surface_id": surface_a, "width": 64, "height": 64})
    assert code == 200 and rend_a.get("ok") is True, (code, rend_a)
    assert rend_a["handle_id"] == handle_a, rend_a
    assert rend_a["compiler_id"] == expected_cid_hex, rend_a
    assert rend_a["sm"] == 75, rend_a
    assert rend_a["non_blank_px"] == 64 * 64, rend_a
    assert rend_a["unique_colors"] >= 32, rend_a
    assert rend_a["render_passes"] >= 1 and rend_a["draws"] >= 1 and rend_a["shader_nodes"] == 1, rend_a
    # Center pixel (32, 32): pos=(32.5,32.5) -> u=v=0.5078125, cx=cy=4 -> checker=0 -> emerald green > red!
    ca = rend_a["center"]
    assert ca[1] > ca[0] + 80 and ca[3] == 255, f"unexpected emerald shader A center pixel: {ca}"

    cs_b = (
        f'fn App() {{\n'
        f'    Column(Modifier.fill_max_width(), || {{\n'
        f'        Text("Unseen WGSL Shader B");\n'
        f'        ShaderRect(Modifier.fill_max_width().height(120.0), {handle_b});\n'
        f'    }});\n'
        f'}}\n'
    )
    code, r2 = http_json(port, "POST", "/tool", {"name": "compose_app", "args": {"action": "run", "name": "nak_render_b", "title": "NakRenderB", "code": cs_b}})
    assert code == 200 and r2.get("ok") and not str(r2.get("result", "")).startswith("error:"), (code, r2)
    code, rend_b = http_json(port, "POST", "/compose/shader/render", {"app": "nak_render_b", "surface_id": surface_a, "width": 64, "height": 64})
    assert code == 200 and rend_b.get("ok") is True, (code, rend_b)
    assert rend_b["non_blank_px"] == 64 * 64 and rend_b["unique_colors"] >= 32, rend_b
    assert rend_b["frame_fnv1a64"] != rend_a["frame_fnv1a64"], (rend_a, rend_b)
    cb = rend_b["center"]
    assert cb[0] > cb[1] + 60 and cb[3] == 255, f"unexpected amber shader B center pixel: {cb}"
    print(
        f"[5/8] CranScript ShaderRect live render PASS: "
        f"A(center={ca}, colors={rend_a['unique_colors']}, hash={rend_a['frame_fnv1a64']}) "
        f"vs B(center={cb}, colors={rend_b['unique_colors']}, hash={rend_b['frame_fnv1a64']})",
        flush=True,
    )
    bmp_code, bmp_bytes = http_req(port, "GET", "/screen.bmp")
    assert bmp_code == 200 and bmp_bytes[:2] == b"BM" and len(bmp_bytes) > 65536, (bmp_code, len(bmp_bytes))

    # 6. Cross-surface isolation: Surface B attempting to render Surface A's handle_a MUST be denied!
    code, cross_resp = http_json(port, "POST", "/compose/shader/render", {"app": "nak_render_a", "surface_id": surface_b, "width": 64, "height": 64})
    assert code == 422 and cross_resp.get("ok") is False, (code, cross_resp)
    assert "cross-surface" in str(cross_resp.get("error", "")).lower(), cross_resp
    print(f"[6/8] cross-surface denial PASS: {cross_resp['error']}", flush=True)

    # 7. Surface A teardown revokes both handles cleanly -> 0 leaked handles & post-revoke denial!
    code, rev = http_json(port, "POST", f"/gpu/revoke_surface?surface_id={surface_a}", "")
    assert code == 200 and rev.get("ok") is True, (code, rev)
    assert int(rev["handles_revoked"]) == 2, rev
    assert int(rev["active_handles_after"]) == handles_baseline, rev

    code, post_rev = http_json(port, "POST", "/compose/shader/render", {"app": "nak_render_a", "surface_id": surface_a, "width": 64, "height": 64})
    assert code == 422 and post_rev.get("ok") is False, (code, post_rev)

    _, wgpu_final = http_json(port, "GET", "/gpu/wgpu")
    assert int(wgpu_final["shader_handles"]) == handles_baseline, wgpu_final
    print(
        f"[7/8] teardown & zero-leak PASS: revoked={rev['handles_revoked']} "
        f"handles={handles_baseline}->{wgpu_final['shader_handles']} post_revoke_denied=True",
        flush=True,
    )

    if mode == "ring3":
        # 8. Fault/timeout/isolation containment selftest + post-fault unseen compile C recovery.
        code, st_res = http_json(port, "POST", "/gpu/compiler/selftest", "", timeout=30.0)
        assert code == 200 and st_res.get("ok") is True, (code, st_res)
        assert st_res["probes_passed"] == 6 and st_res["probes_total"] == 6, st_res
        assert st_res["ud2_vector"] == 6 and st_res["pf_vector"] == 14 and st_res["timeout_vector"] == 64, st_res
        assert st_res["path_escape_denied"] is True and st_res["drv_op_denied"] is True and st_res["spawn_denied"] is True, st_res
        assert st_res["zero_leaked_pages"] is True and st_res["zero_guest_boots"] is True, st_res
        assert int(st_res["linux_guest_boots_after"]) == 0, st_res

        wgsl_c = f"""
// Post-fault recovery nonce {nonce}
@fragment fn {entry_c}(@builtin(position) pos: vec4<f32>) -> @location(0) vec4<f32> {{
    let u = clamp(pos.x / 64.0, 0.0, 1.0);
    return vec4<f32>(0.15, 0.35 + u * 0.4, 0.90, 1.0);
}}
"""
        t2 = time.monotonic()
        code, comp_c = http_json(
            port,
            "POST",
            f"/gpu/compile_wgsl?surface_id={surface_b}&stage=fs&entry={entry_c}&policy=restricted&sm=75",
            wgsl_c,
            timeout=60.0,
        )
        dt_c = time.monotonic() - t2
        assert code == 200 and comp_c.get("ok") is True, (code, comp_c)
        assert comp_c["guest_backend"] == "ring3_nak" and int(comp_c["linux_guest_boots"]) == 0, comp_c
        assert comp_c["ring3_bytes_after"] == comp_c["ring3_bytes_before"], comp_c
        code, rev_b = http_json(port, "POST", f"/gpu/revoke_surface?surface_id={surface_b}", "")
        assert code == 200 and rev_b.get("ok") is True and int(rev_b["handles_revoked"]) == 1, (code, rev_b)

        code, cstat_end = http_json(port, "GET", "/gpu/compiler/status")
        assert code == 200 and cstat_end.get("ok") is True, (code, cstat_end)
        assert int(cstat_end["runs"]) == 3 and int(cstat_end["succeeded"]) == 3, cstat_end
        assert int(cstat_end["faults"]) == 0 and int(cstat_end["timeouts"]) == 0, cstat_end
        assert int(cstat_end["linux_guest_boots"]) == 0 and int(cstat_end["ring3_allocated_bytes"]) == 0, cstat_end
        print(
            f"[8/8] Ring-3 containment (6/6 probes, 0 leaks, 0 guest boots) + post-fault recovery C "
            f"in {dt_c:.2f}s PASS (peak={cstat_end['last_peak_bytes']}B syscalls={cstat_end['last_syscalls']})",
            flush=True,
        )
    else:
        print("[8/8] Linux guest reference run complete", flush=True)

    print(f"WGSL_NAK_CRANSCRIPT_E2E_BOOT_PASS mode={mode}", flush=True)
    return {
        "mode": mode,
        "A": {
            "compiler_id": comp_a["compiler_id"],
            "naga_hash": comp_a["naga_hash"],
            "spirv_bytes": int(comp_a["spirv_bytes"]),
            "crnv_bytes": int(comp_a["crnv_bytes"]),
            "crnv_fnv1a64": comp_a["crnv_fnv1a64"],
            "crnp_fnv1a64": comp_a["crnp_fnv1a64"],
            "frame_fnv1a64": rend_a["frame_fnv1a64"],
            "center": rend_a["center"],
            "unique_colors": int(rend_a["unique_colors"]),
            "dt_s": dt_a,
        },
        "B": {
            "compiler_id": comp_b["compiler_id"],
            "naga_hash": comp_b["naga_hash"],
            "spirv_bytes": int(comp_b["spirv_bytes"]),
            "crnv_bytes": int(comp_b["crnv_bytes"]),
            "crnv_fnv1a64": comp_b["crnv_fnv1a64"],
            "crnp_fnv1a64": comp_b["crnp_fnv1a64"],
            "frame_fnv1a64": rend_b["frame_fnv1a64"],
            "center": rend_b["center"],
            "unique_colors": int(rend_b["unique_colors"]),
            "dt_s": dt_b,
        },
    }


def run_single_mode(
    *,
    mode: str,
    efi: Path,
    nak_elf: Path | None,
    nak_bin: Path | None,
    nonce: int,
    cpus: int,
    memory_mib: int,
) -> dict:
    with tempfile.TemporaryDirectory(prefix=f"cranos-wgsl-nak-{mode}-") as td:
        tmp = Path(td)
        esp = tmp / "esp.img"
        disk: Path | None = None
        if mode == "ring3":
            if nak_elf is None or not nak_elf.exists():
                raise SystemExit(f"standalone Ring-3 compiler ELF not found: {nak_elf}")
            build_image(
                str(efi),
                str(esp),
                None,
                extra_esp_files=[("NAK_COMP.ELF", str(nak_elf))],
                net_cfg=NET_CFG,
            )
            require_nested_virt = False
        else:
            if nak_bin is None or not nak_bin.exists():
                raise SystemExit(f"Linux guest cranos-nak-compile binary not found: {nak_bin}")
            initrd = tmp / "CRANOSBL.CPO"
            builder_img = tmp / "slotb_builder.img"
            build_initrd(initrd)
            build_nak_builder_image(nak_bin, builder_img)
            build_image(
                str(efi),
                str(esp),
                None,
                extra_esp_files=[("CRANOSBL.CPO", str(initrd))],
                net_cfg=NET_CFG,
            )
            disk = tmp / "data.img"
            build_data_disk(builder_img, disk, tmp / "root")
            require_nested_virt = True

        proc, port, log = start_qemu(
            tmp,
            esp,
            disk,
            cpus=cpus,
            memory_mib=memory_mib,
            require_nested_virt=require_nested_virt,
        )
        try:
            return exercise(port, mode=mode, nonce=nonce)
        except Exception:
            if log.exists():
                print(f"=== CRANOS SERIAL TAIL ({mode}) ===", file=sys.stderr, flush=True)
                print("\n".join(log.read_text(errors="replace").splitlines()[-80:]), file=sys.stderr, flush=True)
            raise
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--efi", type=Path, required=True, help="CranOS EFI built with desktop-demo,wgpu-custom (and embedded guest Linux kernel for guest/compare)")
    parser.add_argument("--mode", choices=("ring3", "guest", "compare"), default="ring3")
    parser.add_argument("--nak-elf", type=Path, default=None, help="Path to standalone Ring-3 Mesa 26.0.1 cranos-nak-compile.elf")
    parser.add_argument(
        "--nak-bin",
        type=Path,
        default=Path.home() / "develop/tools/mesa-nak/mesa/build/src/nouveau/compiler/cranos-nak-compile",
        help="Path to Linux Mesa 26.0.1 cranos-nak-compile binary (for --mode guest/compare)",
    )
    parser.add_argument("--nonce", type=int, default=None, help="Shared unseen shader nonce")
    parser.add_argument("--cpus", type=int, default=2)
    parser.add_argument("--memory-mib", type=int, default=4096)
    args = parser.parse_args()

    nonce = args.nonce if args.nonce is not None else (secrets.randbelow(9000) + 1000)
    if args.mode in ("ring3", "guest"):
        run_single_mode(
            mode=args.mode,
            efi=args.efi,
            nak_elf=args.nak_elf,
            nak_bin=args.nak_bin,
            nonce=nonce,
            cpus=args.cpus,
            memory_mib=args.memory_mib,
        )
        return

    ring3_res = run_single_mode(
        mode="ring3",
        efi=args.efi,
        nak_elf=args.nak_elf,
        nak_bin=None,
        nonce=nonce,
        cpus=args.cpus,
        memory_mib=args.memory_mib,
    )
    guest_res = run_single_mode(
        mode="guest",
        efi=args.efi,
        nak_elf=None,
        nak_bin=args.nak_bin,
        nonce=nonce,
        cpus=args.cpus,
        memory_mib=args.memory_mib,
    )

    for label in ("A", "B"):
        r = ring3_res[label]
        g = guest_res[label]
        for key in ("compiler_id", "naga_hash", "spirv_bytes", "crnv_bytes", "crnv_fnv1a64", "crnp_fnv1a64", "frame_fnv1a64", "center"):
            assert r[key] == g[key], f"Shader {label} mismatch on {key}: ring3={r[key]} vs guest={g[key]}"
        speedup = g["dt_s"] / max(r["dt_s"], 1e-6)
        print(
            f"[PARITY {label}] BIT-EXACT MATCH: compiler_id={r['compiler_id']} "
            f"crnv={r['crnv_bytes']}B ({r['crnv_fnv1a64']}) crnp={r['crnp_fnv1a64']} "
            f"frame={r['frame_fnv1a64']} ring3={r['dt_s']:.3f}s vs guest={g['dt_s']:.3f}s ({speedup:.2f}x faster)",
            flush=True,
        )
    print("DIFFERENTIAL_BIT_EXACT_PARITY_PASS", flush=True)


if __name__ == "__main__":
    main()
