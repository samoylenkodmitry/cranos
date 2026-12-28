#!/usr/bin/env python3
"""End-to-end KVM proof for Issue #2 disposable builder limits, persistent writable scratch/cache
disk, and optional read-only offline toolchain volume:

1. Independent Base ISO Boot: CranOS boots cleanly with NO optional toolchain and NO scratch cache
   disk attached; GET /build/status reports base_iso_independent=true and lifted ceilings
   (4096 files, depth 16, 256 MiB file/disk cap, dynamic size=75% /work tmpfs).
2. Persistent Writable Scratch/Cache + Optional Read-Only Toolchain Discovery:
   CranOS discovers vol0:/cranos/builder-cache.img (rw, verified NVMe extents) and
   vol0:/cranos/toolchain.img (ro) on the data volume.
3. Live Disposable Builder Builds (when nested VMX/SVM is exposed or --require-nested-virt is set):
   - Build #1: proves /work tmpfs > 256 MiB, mounts rw /cache + ro /opt/toolchain (verifying
     toolchain probe succeeds and write to /opt/toolchain fails EROFS), writes persistent cache
     sentinel + 1 MiB incremental blob to /cache, produces 160 nested files (> 128) at depth 6
     (> depth 2) AND a 36 MiB (> 32 MiB) deterministic artifact verified bit-for-bit by SHA-256,
     with 0 leaked guest RAM and active_builders == 0.
   - Build #2: brand-new disposable builder guest sees clean /work, reuses Build #1's persisted
     /cache sentinel + 1 MiB blob bit-for-bit, and still enforces ro /opt/toolchain.
   - Build #3: symlink inside /work/out is rejected fail-closed with 0 leaked RAM.
"""
from __future__ import annotations

import argparse
import hashlib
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
MIB = 1 << 20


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
    with tempfile.TemporaryDirectory(prefix="cranos-bld-initrd-") as td:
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
        target_dir = tree / "usr/lib"
        target_dir.mkdir(parents=True, exist_ok=True)
        for name in {lib.name, real.name}:
            dst = target_dir / name
            if not dst.exists():
                shutil.copy2(real, dst)


def build_minimal_builder_rootfs(out_img: Path) -> None:
    with tempfile.TemporaryDirectory(prefix="cranos-bld-rootfs-") as td:
        tree = Path(td) / "tree"
        for d in ("usr/bin", "usr/local/bin", "usr/lib", "tmp", "work", "dev", "proc", "sys"):
            (tree / d).mkdir(parents=True, exist_ok=True)
        for tool in ("bash", "mkdir", "dd", "sha256sum", "touch", "cat", "ln", "df", "ls", "stat", "rm", "sync"):
            found = shutil.which(tool) or f"/usr/bin/{tool}"
            path = Path(found)
            if path.exists():
                copy_with_libs(path, tree, f"usr/bin/{tool}")
            else:
                raise RuntimeError(f"required host utility not found for builder rootfs: {tool}")

        total = sum(p.stat().st_size for p in tree.rglob("*") if p.is_file())
        size = max(64 * MIB, ((total * 2 + (48 * MIB)) + (MIB - 1)) // MIB * MIB)
        if out_img.exists():
            out_img.unlink()
        with out_img.open("wb") as f:
            f.truncate(size)
        subprocess.run(
            ["mkfs.ext4", "-q", "-F", "-b", "4096", "-m", "0", "-O", "^has_journal", "-d", str(tree), str(out_img)],
            check=True,
        )


def build_offline_toolchain_image(out_img: Path) -> None:
    with tempfile.TemporaryDirectory(prefix="cranos-tc-img-") as td:
        tree = Path(td) / "tc"
        (tree / "bin").mkdir(parents=True, exist_ok=True)
        (tree / "rust/bin").mkdir(parents=True, exist_ok=True)
        probe = tree / "bin/cranos-tc-probe"
        probe.write_text("#!/usr/bin/bash\necho CRANOS_OFFLINE_TOOLCHAIN_OK_V1\n", encoding="utf-8")
        probe.chmod(0o755)
        (tree / "toolchain.manifest").write_text("rust=offline-v1\nllvm=offline-v1\nnak=26.0.1\n", encoding="utf-8")
        if out_img.exists():
            out_img.unlink()
        with out_img.open("wb") as f:
            f.truncate(16 * MIB)
        subprocess.run(
            ["mkfs.ext4", "-q", "-F", "-b", "4096", "-m", "0", "-O", "^has_journal", "-d", str(tree), str(out_img)],
            check=True,
        )


def stamp_real_ext4_into_allocated_extents(part_img: Path, ext4_rel_path: str, payload_img: Path) -> None:
    """Writes a real ext4 filesystem image directly into the already-allocated non-sparse physical
    blocks of `ext4_rel_path` inside `part_img` so `verified_nvme_extents` sees zero holes."""
    out = subprocess.check_output(
        ["debugfs", "-R", f"extents {ext4_rel_path}", str(part_img)],
        text=True,
        stderr=subprocess.STDOUT,
    )
    extents: list[tuple[int, int, int]] = []
    for line in out.splitlines():
        # Typical debugfs `extents` leaf row:
        # 0/ 0   1/  1     0 - 16383   10240 - 26623  16384
        m = re.match(
            r"^\s*\d+/\s*\d+\s+\d+/\s*\d+\s+(\d+)\s*-\s*(\d+)\s+(\d+)\s*-\s*(\d+)\s+(\d+)",
            line,
        )
        if not m:
            continue
        log_start = int(m.group(1))
        log_end = int(m.group(2))
        phys_start = int(m.group(3))
        length = int(m.group(5))
        assert log_end - log_start + 1 == length, line
        extents.append((log_start, phys_start, length))
    assert extents, f"no extents found for {ext4_rel_path} in debugfs output:\n{out}"
    total_blocks = sum(length for _, _, length in extents)
    payload_bytes = payload_img.read_bytes()
    assert total_blocks * 4096 == len(payload_bytes), (total_blocks * 4096, len(payload_bytes))
    with part_img.open("r+b") as pf:
        for log_start, phys_start, length in extents:
            pf.seek(phys_start * 4096)
            src_off = log_start * 4096
            pf.write(payload_bytes[src_off : src_off + length * 4096])


def build_data_disk(
    builder_img: Path,
    toolchain_img: Path,
    out_disk: Path,
    stage_root: Path,
    cache_mib: int = 32,
) -> None:
    if stage_root.exists():
        shutil.rmtree(stage_root)
    (stage_root / "cranos").mkdir(parents=True, exist_ok=True)
    shutil.copyfile(builder_img, stage_root / "cranos/slotb_builder.img")
    shutil.copyfile(toolchain_img, stage_root / "cranos/toolchain.img")

    # Pre-fill builder-cache.img with non-zero bytes so mkfs.ext4 -d allocates 100% initialized,
    # non-sparse extents, then stamp a real clean ext4 filesystem into those physical blocks.
    cache_placeholder = stage_root / "cranos/builder-cache.img"
    with cache_placeholder.open("wb") as cf:
        chunk = b"\x5a" * MIB
        for _ in range(cache_mib):
            cf.write(chunk)

    real_cache = out_disk.parent / "real_builder_cache.img"
    if real_cache.exists():
        real_cache.unlink()
    with real_cache.open("wb") as rf:
        rf.truncate(cache_mib * MIB)
    subprocess.run(
        ["mkfs.ext4", "-q", "-F", "-b", "4096", "-m", "0", "-E", "nodiscard,lazy_itable_init=0,lazy_journal_init=0", str(real_cache)],
        check=True,
    )

    part_img = Path(str(out_disk) + ".part")
    for p in (part_img, out_disk):
        if p.exists():
            p.unlink()
    total_bytes = sum(p.stat().st_size for p in stage_root.rglob("*") if p.is_file())
    model_mb = ((total_bytes + MIB - 1) >> 20) + 64
    subprocess.check_call(["truncate", "-s", f"{model_mb}M", str(part_img)])
    subprocess.check_call(
        ["mkfs.ext4", "-q", "-F", "-b", "4096", "-m", "0", "-d", str(stage_root), str(part_img)]
    )
    stamp_real_ext4_into_allocated_extents(part_img, "/cranos/builder-cache.img", real_cache)
    real_cache.unlink()

    ntfs_blob = build_minimal_ntfs_partition()
    ntfs_sectors = len(ntfs_blob) // SECTOR
    part_sectors = (model_mb * MIB) // SECTOR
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
        0x00, 0x00, 0x02, 0x00, 0xEE, 0xFF, 0xFF, 0xFF,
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
            shutil.copyfileobj(pf, f, length=4 * MIB)
        f.seek(ntfs_start_lba * SECTOR)
        f.write(ntfs_blob)
        f.seek((total_lbas - 33) * SECTOR)
        f.write(entries)
        f.seek((total_lbas - 1) * SECTOR)
        f.write(gpt_header(total_lbas - 1, 1, total_lbas - 33))
    part_img.unlink()


def http_json(port: int, method: str, path: str, body: dict | str | None = None, timeout: float = 120.0) -> tuple[int, dict]:
    url = f"http://127.0.0.1:{port}{path}"
    raw_body = json.dumps(body).encode("utf-8") if isinstance(body, dict) else (body.encode("utf-8") if isinstance(body, str) else None)
    req = urllib.request.Request(url, data=raw_body, method=method)
    if raw_body is not None:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read().decode("utf-8"))


def start_qemu(tmp: Path, esp: Path, disk: Path | None, *, cpus: int, memory_mib: int) -> tuple[subprocess.Popen, int, Path]:
    code, template = ovmf_paths()
    vars_fd = tmp / "vars.fd"
    shutil.copyfile(template, vars_fd)
    log = tmp / "serial.log"
    log.write_text("", encoding="utf-8")
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]

    has_vmx, has_svm = host_cpu_flags()
    if os.access("/dev/kvm", os.R_OK | os.W_OK) and has_vmx:
        accel = ["-enable-kvm", "-cpu", "host,+vmx"]
    elif os.access("/dev/kvm", os.R_OK | os.W_OK) and has_svm:
        accel = ["-enable-kvm", "-cpu", "host,+svm"]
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
        "-device", "nvme,drive=esp,serial=BLDLIMESP",
    ]
    if disk is not None:
        cmd.extend([
            "-drive", f"id=data,if=none,format=raw,file={disk}",
            "-device", "nvme,drive=data,serial=BLDLIMDATA",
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


def stop_qemu(proc: subprocess.Popen) -> None:
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()


def vm_exec_tool(port: int, cmd: str, *, disk_mib: int = 8, mem_mib: int = 768) -> str:
    st, js = http_json(
        port,
        "POST",
        "/tool",
        {
            "name": "vm_exec",
            "args": {
                "action": "run",
                "inputs": "",
                "disk_mib": disk_mib,
                "mem_mib": mem_mib,
                "cmd": cmd,
            },
        },
        timeout=180.0,
    )
    assert st == 200 and js.get("ok") is True, (st, js)
    return str(js["result"])


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--efi", type=Path, required=True)
    parser.add_argument("--cpus", type=int, default=2)
    parser.add_argument("--memory-mib", type=int, default=4096)
    parser.add_argument("--require-nested-virt", action="store_true")
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="cranos-bld-limits-") as td:
        tmp = Path(td)
        initrd = tmp / "CRANOSBL.CPO"
        build_initrd(initrd)

        esp = tmp / "esp.img"
        build_image(
            str(args.efi),
            str(esp),
            None,
            extra_esp_files=[("CRANOSBL.CPO", str(initrd))],
            net_cfg=NET_CFG,
        )

        # 1. Independent Base ISO Boot (NO data volume, NO scratch cache, NO optional toolchain).
        boot1_dir = tmp / "boot1"
        boot1_dir.mkdir()
        proc1, port1, log1 = start_qemu(boot1_dir, esp, None, cpus=args.cpus, memory_mib=2048)
        try:
            st, bstat1 = http_json(port1, "GET", "/build/status")
            assert st == 200 and bstat1.get("ok") is True, (st, bstat1)
            assert bstat1["base_iso_independent"] is True, bstat1
            assert bstat1["scratch_cache"]["available"] is False, bstat1
            assert bstat1["offline_toolchain"]["available"] is False, bstat1
            lim = bstat1["limits"]
            assert lim["max_files"] == 4096 and lim["max_depth"] == 16 and lim["max_disk_mib"] == 256, lim
            assert lim["work_tmpfs"] == "size=75%", lim
            print(
                f"[1/4] independent base ISO boot PASS: no toolchain/cache required, "
                f"limits={lim['max_files']} files / depth {lim['max_depth']} / {lim['max_disk_mib']} MiB / {lim['work_tmpfs']}",
                flush=True,
            )
        except Exception:
            print("=== BOOT 1 SERIAL TAIL ===", file=sys.stderr)
            print("\n".join(log1.read_text(errors="replace").splitlines()[-60:]), file=sys.stderr)
            raise
        finally:
            stop_qemu(proc1)

        # 2. Boot with persistent writable scratch/cache + optional read-only toolchain on vol0:.
        builder_img = tmp / "slotb_builder.img"
        toolchain_img = tmp / "toolchain.img"
        build_minimal_builder_rootfs(builder_img)
        build_offline_toolchain_image(toolchain_img)
        data_disk = tmp / "data.img"
        build_data_disk(builder_img, toolchain_img, data_disk, tmp / "stage", cache_mib=32)

        boot2_dir = tmp / "boot2"
        boot2_dir.mkdir()
        proc2, port2, log2 = start_qemu(boot2_dir, esp, data_disk, cpus=args.cpus, memory_mib=args.memory_mib)
        try:
            st, bstat2 = http_json(port2, "GET", "/build/status")
            assert st == 200 and bstat2.get("ok") is True, (st, bstat2)
            assert bstat2["base_iso_independent"] is True, bstat2
            sc = bstat2["scratch_cache"]
            tc = bstat2["offline_toolchain"]
            assert sc["available"] is True and sc["writable"] is True and sc["path"] == "vol0:/cranos/builder-cache.img", sc
            assert sc["bytes"] == 32 * MIB and sc["extents"] >= 1, sc
            assert tc["available"] is True and tc["read_only"] is True and tc["path"] == "vol0:/cranos/toolchain.img", tc
            assert tc["bytes"] == 16 * MIB, tc
            hw_backend = bstat2["hardware_virt_backend"]
            print(
                f"[2/4] volume discovery PASS: backend={hw_backend} "
                f"cache={sc['path']} ({sc['bytes'] >> 20} MiB rw, extents={sc['extents']}) "
                f"toolchain={tc['path']} ({tc['bytes'] >> 20} MiB ro)",
                flush=True,
            )

            if hw_backend not in ("vtx", "svm"):
                if args.require_nested_virt:
                    raise RuntimeError(f"--require-nested-virt set but hardware_virt_backend={hw_backend}")
                print("BUILDER_LIMITS_VOLUMES_BOOT_PASS mode=discovery_only (nested virt unavailable on host)", flush=True)
                return

            # Compute exact expected SHA-256 of the 36 MiB deterministic artifact generated by Build #1.
            nonce = secrets.randbelow(900000) + 100000
            hdr_bytes = f"CRANOS36M_{nonce}\n".encode("ascii")
            h_large = hashlib.sha256()
            h_large.update(hdr_bytes)
            rem = (36 * MIB) - len(hdr_bytes)
            zchunk = b"\x00" * MIB
            while rem > 0:
                take = min(rem, len(zchunk))
                h_large.update(zchunk[:take])
                rem -= take
            expected_large_sha = h_large.hexdigest()

            # Build #1: lifted limits (>256 MiB /work tmpfs, 160 files at depth 6, 36 MiB artifact)
            # + rw /cache persistence + ro /opt/toolchain enforcement.
            cmd1 = f"""set -euo pipefail
[ "$CRANOS_CACHE_ATTACHED" = "1" ]
[ "$CRANOS_BUILDER_CACHE" = "/cache" ]
[ "$CARGO_TARGET_DIR" = "/cache/target" ]
[ "$CRANOS_TOOLCHAIN_ATTACHED" = "1" ]
[ "$CRANOS_TOOLCHAIN_DIR" = "/opt/toolchain" ]

# 1. Verify /work tmpfs exceeds legacy 256 MiB cap (75% of 768 MiB RAM > 300 MiB).
work_kb=$(df -k /work)
echo "WORK_DF=$work_kb"

# 2. Verify optional offline toolchain is on PATH and strictly read-only.
tc_out=$(cranos-tc-probe)
[ "$tc_out" = "CRANOS_OFFLINE_TOOLCHAIN_OK_V1" ]
if touch /opt/toolchain/forbidden_write 2>/dev/null; then
    echo "ERROR: toolchain mount was writable!"
    exit 42
fi
echo "TOOLCHAIN_RO_VERIFIED=1"

# 3. Write persistent cache state to /cache.
printf 'CRANOS_PERSISTENT_CACHE_{nonce}\\n' > /cache/cargo/build1_sentinel.txt
dd if=/dev/zero of=/cache/target/inc_blob.bin bs=1048576 count=1 2>/dev/null
printf 'INC_{nonce}' | dd of=/cache/target/inc_blob.bin conv=notrunc 2>/dev/null
inc_sha=$(sha256sum /cache/target/inc_blob.bin)
echo "CACHE_BUILD1_SHA=$inc_sha"

# 4. Create 160 nested files (> 128) at depth 6 (> depth 2).
mkdir -p out/l1/l2/l3/l4/l5/l6
i=0
while [ "$i" -lt 160 ]; do
    printf 'deep-%d-{nonce}\\n' "$i" > "out/l1/l2/l3/l4/l5/l6/f_$i.txt"
    i=$((i + 1))
done

# 5. Create 36 MiB (> 32 MiB) deterministic artifact in /work/out.
dd if=/dev/zero of=out/large_36m.bin bs=1048576 count=36 2>/dev/null
printf 'CRANOS36M_{nonce}\\n' | dd of=out/large_36m.bin conv=notrunc 2>/dev/null
echo "BUILD1_ALL_OK"
"""
            t0 = time.monotonic()
            res1 = vm_exec_tool(port2, cmd1, disk_mib=48, mem_mib=768)
            dt1 = time.monotonic() - t0
            assert "exit_status=0 " in res1, res1
            assert "arena_bytes_after=0" in res1, res1
            assert "TOOLCHAIN_RO_VERIFIED=1" in res1, res1
            assert "BUILD1_ALL_OK" in res1, res1
            assert f"large_36m.bin ({36 * MIB} bytes, kind=binary) sha256={expected_large_sha}" in res1, res1
            assert "l1/l2/l3/l4/l5/l6/f_0.txt" in res1 and "l1/l2/l3/l4/l5/l6/f_159.txt" in res1, res1
            # Verify df -k /work reports > 300,000 KiB (> 256 MiB old ceiling).
            m_df = re.search(r"tmpfs\s+(\d+)\s+\d+\s+\d+", res1)
            assert m_df and int(m_df.group(1)) > 300_000, f"expected /work tmpfs > 300000 KiB: {res1}"
            m_inc = re.search(r"CACHE_BUILD1_SHA=([0-9a-f]{64})", res1)
            assert m_inc, res1
            inc_sha_1 = m_inc.group(1)

            st, bstat_mid = http_json(port2, "GET", "/build/status")
            assert st == 200 and bstat_mid["active_builders"] == 0 and bstat_mid["vm_arena_used_bytes"] == 0, bstat_mid
            assert bstat_mid["linux_guest_boots"] == 1, bstat_mid
            print(
                f"[3/4] Build #1 PASS in {dt1:.2f}s ({hw_backend}): /work={int(m_df.group(1)) // 1024} MiB tmpfs, "
                f"160 depth-6 files, 36 MiB artifact SHA-256 bit-exact ({expected_large_sha[:16]}...), "
                f"ro toolchain verified, arena=0",
                flush=True,
            )

            # Build #2: fresh disposable guest verifies clean /work + persisted /cache across boots.
            cmd2 = f"""set -euo pipefail
[ ! -e /work/out/large_36m.bin ]
[ ! -d /work/out/l1 ]
[ "$(cat /cache/cargo/build1_sentinel.txt)" = "CRANOS_PERSISTENT_CACHE_{nonce}" ]
inc_sha2=$(sha256sum /cache/target/inc_blob.bin)
echo "CACHE_BUILD2_SHA=$inc_sha2"
printf 'BUILD2_OK_{nonce}\\n' > /cache/cargo/build2_sentinel.txt
[ "$(cranos-tc-probe)" = "CRANOS_OFFLINE_TOOLCHAIN_OK_V1" ]
if touch /opt/toolchain/forbidden_write_2 2>/dev/null; then exit 43; fi
echo "PERSISTENT_CACHE_REUSED_OK"
"""
            t1 = time.monotonic()
            res2 = vm_exec_tool(port2, cmd2, disk_mib=8, mem_mib=768)
            dt2 = time.monotonic() - t1
            assert "exit_status=0 " in res2 and "arena_bytes_after=0" in res2, res2
            assert "PERSISTENT_CACHE_REUSED_OK" in res2, res2
            assert f"CACHE_BUILD2_SHA={inc_sha_1}" in res2, (inc_sha_1, res2)

            # Build #3: adversarial symlink inside /work/out must fail closed with 0 leaked RAM.
            cmd3 = "set -euo pipefail\nln -s /proc/version out/escape_link\n"
            res3 = vm_exec_tool(port2, cmd3, disk_mib=8, mem_mib=768)
            assert res3.startswith("error:") and "shutdown=3" in res3, res3

            st, bstat_end = http_json(port2, "GET", "/build/status")
            assert st == 200 and bstat_end["active_builders"] == 0 and bstat_end["vm_arena_used_bytes"] == 0, bstat_end
            assert bstat_end["linux_guest_boots"] == 3, bstat_end
            print(
                f"[4/4] Build #2 cross-boot persistent /cache reuse ({dt2:.2f}s, sha256={inc_sha_1[:16]}...) "
                f"+ Build #3 symlink escape fail-closed PASS (boots=3, active=0, arena=0)",
                flush=True,
            )
            print("BUILDER_LIMITS_VOLUMES_BOOT_PASS mode=full", flush=True)
        except Exception:
            print("=== BOOT 2 SERIAL TAIL ===", file=sys.stderr)
            print("\n".join(log2.read_text(errors="replace").splitlines()[-80:]), file=sys.stderr)
            raise
        finally:
            stop_qemu(proc2)


if __name__ == "__main__":
    main()
