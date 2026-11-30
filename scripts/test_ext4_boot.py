#!/usr/bin/env python3
"""Integration test verifying CranOS fast UEFI boot into the Model Chooser,
kernel bare-metal PCIe NVMe + GPT + ext4 discovery of /cranos/model.gguf,
and interactive on-demand DMA streaming into the reclaimable Model Arena via key '1'."""

import os
import select
import shutil
import socket
import struct
import subprocess
import sys
import time
import urllib.request
import uuid
import zlib

SECTOR = 512


def build_gpt_ext4_disk(model_path: str, out_disk: str, stage_root: str) -> None:
    if os.path.exists(stage_root):
        shutil.rmtree(stage_root)
    os.makedirs(os.path.join(stage_root, "cranos"))
    os.makedirs(os.path.join(stage_root, "home", "s", "Downloads"))
    # Regression guard: multi-byte UTF-8 filenames whose len-5 falls mid-codepoint must never panic ext4 scan.
    for utf8_name in (
        "Запросы для шедулера на АндройдТВ обновление.sql",
        "Нефариус.mp4",
        "Без названия.mov",
    ):
        with open(os.path.join(stage_root, "home", "s", utf8_name), "wb") as uf:
            uf.write(b"utf8-test")
        with open(os.path.join(stage_root, "home", "s", "Downloads", utf8_name), "wb") as uf:
            uf.write(b"utf8-test")
    dst_model = os.path.join(stage_root, "cranos", os.path.basename(model_path))
    try:
        os.link(model_path, dst_model)
    except OSError:
        shutil.copyfile(model_path, dst_model)

    part_img = out_disk + ".part"
    for p in (part_img, out_disk):
        if os.path.exists(p):
            os.remove(p)

    file_mb = os.path.getsize(model_path) // (1024 * 1024)
    overhead_mb = max(128, (file_mb // 12) + 128)
    model_mb = file_mb + overhead_mb
    subprocess.check_call(["truncate", "-s", f"{model_mb}M", part_img])
    subprocess.check_call(["mkfs.ext4", "-q", "-F", "-m", "0", "-d", stage_root, part_img])

    part_sectors = (model_mb * 1024 * 1024) // SECTOR
    start_lba = 2048
    end_lba = start_lba + part_sectors - 1
    total_lbas = end_lba + 2048

    mbr = bytearray(SECTOR)
    mbr[446:462] = struct.pack(
        "<BBBBBBBBII", 0, 0, 2, 0, 0xEE, 0xFF, 0xFF, 0xFF, 1, min(0xFFFF_FFFF, total_lbas - 1)
    )
    mbr[510:512] = b"\x55\xAA"

    linux_guid = uuid.UUID("0FC63DAF-8483-4772-8E79-3D69D8477DE4").bytes_le
    part_guid = uuid.uuid5(uuid.NAMESPACE_DNS, "cranos.ext4.test").bytes_le
    disk_guid = uuid.uuid5(uuid.NAMESPACE_DNS, "cranos.ext4.disk").bytes_le
    entries = bytearray(128 * 128)
    entries[0:128] = (
        linux_guid
        + part_guid
        + struct.pack("<QQQ", start_lba, end_lba, 0)
        + "data".encode("utf-16le").ljust(72, b"\x00")
    )
    ecrc = zlib.crc32(entries) & 0xFFFFFFFF

    def gpt_hdr(my_lba: int, alt_lba: int, e_lba: int) -> bytes:
        h = bytearray(SECTOR)
        struct.pack_into(
            "<8sIIIIQQQQ16sQIII",
            h,
            0,
            b"EFI PART",
            0x10000,
            92,
            0,
            0,
            my_lba,
            alt_lba,
            34,
            total_lbas - 34,
            disk_guid,
            e_lba,
            128,
            128,
            ecrc,
        )
        struct.pack_into("<I", h, 16, zlib.crc32(h[:92]) & 0xFFFFFFFF)
        return bytes(h)

    with open(out_disk, "wb") as f:
        f.truncate(total_lbas * SECTOR)
        f.seek(0)
        f.write(mbr)
        f.seek(512)
        f.write(gpt_hdr(1, total_lbas - 1, 2))
        f.seek(1024)
        f.write(entries)
        f.seek((total_lbas - 33) * SECTOR)
        f.write(entries)
        f.seek((total_lbas - 1) * SECTOR)
        f.write(gpt_hdr(total_lbas - 1, 1, total_lbas - 33))
        f.seek(start_lba * SECTOR)
        with open(part_img, "rb") as src:
            shutil.copyfileobj(src, f, 8 * 1024 * 1024)

    os.remove(part_img)
    shutil.rmtree(stage_root)


def main() -> None:
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    efi_bin = os.path.join(root, "dist", "cranos.efi")
    model_path = sys.argv[1] if len(sys.argv) > 1 else "/media/data/cranos/Qwen3-0.6B-Q8_0.gguf"
    file_mb = os.path.getsize(model_path) // (1024 * 1024)
    work_dir = os.environ.get(
        "CRANOS_TEST_WORKDIR",
        os.path.dirname(model_path) if file_mb > 4096 else os.path.join(root, "dist"),
    )
    esp_img = os.path.join(work_dir, "test-esp-only.img")
    ext4_disk = os.path.join(work_dir, "test-ext4-disk.img")
    ovmf_vars = os.path.join(work_dir, "OVMF_VARS_ext4.fd")
    stage_root = os.path.join(os.path.dirname(model_path), ".cranos-ext4-stage")

    subprocess.check_call(["python3", os.path.join(root, "scripts", "make_usb_image.py"), efi_bin, esp_img])
    build_gpt_ext4_disk(model_path, ext4_disk, stage_root)

    ram_mb = int(os.environ.get("CRANOS_QEMU_RAM", str(max(4096, file_mb + 4096))))
    timeout_s = int(os.environ.get("CRANOS_QEMU_TIMEOUT", str(max(25, 25 + file_mb // 200))))

    shutil.copyfile("/usr/share/edk2/x64/OVMF_VARS.4m.fd", ovmf_vars)
    cmd = [
        "qemu-system-x86_64", "-machine", "q35", "-enable-kvm", "-cpu", "host",
        "-smp", "6", "-m", str(ram_mb),
        "-drive", "if=pflash,format=raw,readonly=on,file=/usr/share/edk2/x64/OVMF_CODE.4m.fd",
        "-drive", f"if=pflash,format=raw,file={ovmf_vars}",
        "-drive", f"id=esp,if=none,format=raw,file={esp_img}",
        "-device", "nvme,drive=esp,serial=ESP001",
        "-drive", f"id=ext4d,if=none,format=raw,file={ext4_disk}",
        "-device", "nvme,drive=ext4d,serial=DATA01",
        "-audiodev", "none,id=snd0",
        "-device", "intel-hda",
        "-device", "hda-duplex,audiodev=snd0",
        "-netdev", "user,id=net0,hostfwd=tcp::18080-:8080,hostfwd=tcp::15900-:5900",
        "-device", "e1000,netdev=net0",
        "-vga", "std", "-display", "none", "-serial", "stdio", "-no-reboot",
    ]

    output = []
    sent_key = False
    saw_loaded = False
    proc = subprocess.Popen(
        cmd,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
    )
    try:
        deadline = time.monotonic() + timeout_s
        buf = b""
        while time.monotonic() < deadline:
            rlist, _, _ = select.select([proc.stdout], [], [], 0.25)
            if rlist:
                chunk = os.read(proc.stdout.fileno(), 4096)
                if not chunk:
                    break
                buf += chunk
                while b"\n" in buf:
                    line_b, buf = buf.split(b"\n", 1)
                    line = line_b.decode("utf-8", errors="replace")
                    output.append(line)
                    print(line, flush=True)
                    if "[CRANOS_READY]" in line and not sent_key:
                        sent_key = True
                        assert proc.stdin is not None
                        proc.stdin.write(b"1")
                        proc.stdin.flush()
                    if "[MODEL_LOADED]" in line:
                        saw_loaded = True
                        break
                if saw_loaded:
                    break
            elif proc.poll() is not None:
                break

        full = "\n".join(output)
        # Live TCP/IP HTTP + KVM + VNC RFB 3.8 verification against CranOS!
        http_health = urllib.request.urlopen("http://127.0.0.1:18080/health", timeout=4).read().decode("utf-8", errors="replace")
        http_sys = urllib.request.urlopen("http://127.0.0.1:18080/sys", timeout=4).read().decode("utf-8", errors="replace")
        http_kvm = urllib.request.urlopen("http://127.0.0.1:18080/kvm", timeout=4).read().decode("utf-8", errors="replace")
        http_logs = urllib.request.urlopen("http://127.0.0.1:18080/logs", timeout=4).read().decode("utf-8", errors="replace")
        t_bmp0 = time.monotonic()
        http_bmp = urllib.request.urlopen("http://127.0.0.1:18080/screen.bmp?scale=2", timeout=10).read()
        t_bmp_ms = int((time.monotonic() - t_bmp0) * 1000)
        inp_req = urllib.request.Request(
            "http://127.0.0.1:18080/input",
            data=b'{"type":"mouse","x":400,"y":300,"action":"move"}',
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        http_inp = urllib.request.urlopen(inp_req, timeout=4).read().decode("utf-8", errors="replace")
        chat_req = urllib.request.Request(
            "http://127.0.0.1:18080/v1/chat/completions",
            data=b'{"messages":[{"role":"user","content":"Reply with one word: READY"}],"max_tokens":16}',
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        http_chat = urllib.request.urlopen(chat_req, timeout=15).read().decode("utf-8", errors="replace")

        # Verify live RFB 3.8 VNC handshake + FramebufferUpdate rectangle + PointerEvent on port 5900!
        def recv_exact(sock: socket.socket, n: int) -> bytes:
            data = bytearray()
            while len(data) < n:
                chunk = sock.recv(n - len(data))
                if not chunk:
                    raise RuntimeError(f"VNC EOF after {len(data)}/{n} bytes")
                data.extend(chunk)
            return bytes(data)

        vnc = socket.create_connection(("127.0.0.1", 15900), timeout=8)
        try:
            ver = recv_exact(vnc, 12)
            assert ver == b"RFB 003.008\n", f"unexpected VNC version: {ver!r}"
            vnc.sendall(b"RFB 003.008\n")
            sec_hdr = recv_exact(vnc, 2)
            assert sec_hdr == b"\x01\x01", f"unexpected VNC security types: {sec_hdr!r}"
            vnc.sendall(b"\x01")
            sec_res = struct.unpack(">I", recv_exact(vnc, 4))[0]
            assert sec_res == 0, f"VNC security failed: {sec_res}"
            vnc.sendall(b"\x01")  # ClientInit (shared=1)
            srv_init = recv_exact(vnc, 24)
            vw, vh = struct.unpack(">HH", srv_init[:4])
            name_len = struct.unpack(">I", srv_init[20:24])[0]
            vnc_name = recv_exact(vnc, name_len).decode("utf-8", errors="replace")
            # Request a 128x128 non-incremental Raw rectangle at (0, 0)
            vnc.sendall(struct.pack(">BBHHHH", 3, 0, 0, 0, 128, 128))
            fbu_hdr = recv_exact(vnc, 4)
            assert fbu_hdr[0] == 0, f"expected FramebufferUpdate (0), got {fbu_hdr!r}"
            rect_cnt = struct.unpack(">H", fbu_hdr[2:4])[0]
            assert rect_cnt >= 1
            total_px_bytes = 0
            nonzero_px = False
            for _ in range(rect_cnt):
                rh = recv_exact(vnc, 12)
                rx, ry, rw, rh_h, enc = struct.unpack(">HHHHi", rh)
                assert enc == 0, f"expected Raw encoding 0, got {enc}"
                pix = recv_exact(vnc, rw * rh_h * 4)
                total_px_bytes += len(pix)
                if any(pix):
                    nonzero_px = True
            # Inject PointerEvent + KeyEvent over VNC
            vnc.sendall(struct.pack(">BBHH", 5, 0, 640, 360))
            print(f"[vnc-verify] RFB 3.8 '{vnc_name}' {vw}x{vh} rects={rect_cnt} bytes={total_px_bytes} nonzero={nonzero_px}", flush=True)
            assert vw == 1920 and vh == 1080 and total_px_bytes == 128 * 128 * 4 and nonzero_px
        finally:
            vnc.close()

        print(f"[http-verify] /health -> {http_health.strip()}", flush=True)
        print(f"[http-verify] /screen.bmp?scale=2 -> {len(http_bmp)} bytes in {t_bmp_ms}ms", flush=True)
        print(f"[http-verify] /v1/chat/completions -> {http_chat.strip()}", flush=True)
        assert '"os":"CranOS v0.8"' in http_health and '"ip":"10.0.2.15"' in http_health, f"unexpected /health response: {http_health}"
        assert "NVMe SMART & Storage Audit" in http_sys and "SMART:" in http_sys, f"unexpected /sys response: {http_sys}"
        assert "CranOS Bare-Metal KVM" in http_kvm, "unexpected /kvm HTML response"
        assert "[MODEL_LOADED]" in http_logs and "[net] Ready Intel e1000" in http_logs, "unexpected /logs response"
        assert http_bmp[:2] == b"BM" and len(http_bmp) == 54 + 960 * 540 * 3 and any(http_bmp[54:4096]), f"unexpected /screen.bmp len={len(http_bmp)}"
        assert '"ok":true' in http_inp, f"unexpected /input response: {http_inp}"
        assert '"object":"chat.completion"' in http_chat and '"choices"' in http_chat, f"unexpected /v1/chat/completions response: {http_chat}"

        assert "[nvme] PCI scan:" in full, "kernel bare-metal NVMe driver did not initialize"
        assert "[ring0] Fault-trapping JIT trampoline verified" in full, "Ring-0 fault trampoline self-test failed"
        assert "[hda] Ready" in full and "dma_ok=true" in full, "bare-metal Intel HDA PCIe audio driver or DMA verification failed"
        assert "[net] Ready Intel e1000" in full and "IP=10.0.2.15" in full, "bare-metal Ethernet e1000 or DHCP failed"
        assert "[selftest] CranScript + list_files(/cranos)=" in full, "CranScript or list_files self-test failed"
        assert "[selftest] Rescue+Net verified (SMART+GPT+ACPI+grep+ICMP)" in full, "NVMe SMART/GPT/ACPI/grep/ICMP self-test failed"
        assert "[selftest] 3D/canvas/HDA primitives verified" in full, "3D/canvas/HDA primitive self-test failed"
        assert "[ext4] Discovered 1 .gguf model(s)" in full, "kernel ext4 did not discover GGUF model"
        assert "[CRANOS_READY]" in full and "model_loaded=false" in full, "CranOS did not fast-boot into Model Chooser"
        assert saw_loaded, "selecting model '1' via serial did not complete NVMe DMA load + GGUF parse"
        print("EXT4_NVME_BOOT_VERIFIED_OK")
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=3)
        except subprocess.TimeoutExpired:
            proc.kill()
        for p in (esp_img, ext4_disk, ovmf_vars):
            if os.path.exists(p):
                os.remove(p)


if __name__ == "__main__":
    main()
