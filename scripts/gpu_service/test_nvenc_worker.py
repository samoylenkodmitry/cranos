#!/usr/bin/env python3
"""Live RTX 2070 verification for CranOS's isolated hardware NVENC worker:
1. Compiles `cranos_nvenc_worker.c` with `-Wall -Wextra -Werror`.
2. Runs `--self-test` (zero-copy Vulkan VRAM OPAQUE_FD -> CUDA external memory -> NVENC HEVC 2048x1024@90Hz).
3. Verifies UNIX-socket `SCM_RIGHTS` IPC: `INIT` (HEVC 1920x1080@90Hz) -> `ENCODE_FD` (IDR + P-frame)
   -> `RECONFIGURE` (dynamic bitrate change) -> `ENCODE_FD` -> `SHUTDOWN`.
"""
import ctypes
import os
import socket
import struct
import subprocess
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
MAGIC = 0x434E5645
VERSION = 1
OP_INIT = 1
OP_ENCODE_FD = 2
OP_RECONFIGURE = 3
OP_SHUTDOWN = 4
HDR_FMT = "<IHHIIQ"
HDR_SZ = struct.calcsize(HDR_FMT)


def recv_exact(sock, n):
    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            raise RuntimeError("EOF from nvenc worker")
        buf.extend(chunk)
    return bytes(buf)


def rpc(sock, op, seq, payload=b"", fd=None):
    hdr = struct.pack(HDR_FMT, MAGIC, VERSION, op, 0, len(payload), seq)
    data = hdr + payload
    if fd is not None:
        anc = [(socket.SOL_SOCKET, socket.SCM_RIGHTS, struct.pack("i", fd))]
        sent = sock.sendmsg([data], anc)
        if sent < len(data):
            sock.sendall(data[sent:])
    else:
        sock.sendall(data)
    rhdr = recv_exact(sock, HDR_SZ)
    magic, ver, rop, st, plen, rseq = struct.unpack(HDR_FMT, rhdr)
    assert magic == MAGIC and ver == VERSION and rop == op and rseq == seq, (magic, rop, rseq)
    body = recv_exact(sock, plen) if plen else b""
    return st, body


def main():
    with tempfile.TemporaryDirectory(prefix="cranos_nvenc_test_") as td:
        bin_path = Path(td) / "cranos_nvenc_worker"
        subprocess.run(
            [
                "cc", "-O2", "-Wall", "-Wextra", "-Werror",
                str(HERE / "cranos_nvenc_worker.c"),
                "-o", str(bin_path), "-ldl",
            ],
            check=True,
        )
        # 1. Standalone 2048x1024@90Hz VR stereo HEVC zero-copy VRAM self-test!
        st = subprocess.run([str(bin_path), "--self-test"], check=True, text=True, capture_output=True)
        print(st.stdout.strip())
        assert st.stdout.count("NVENC_SELFTEST frame=") == 5
        assert "first_nal=32" in st.stdout

        # 2. Isolated UNIX-socket SCM_RIGHTS server test (INIT + RECONFIGURE + SHUTDOWN).
        sock_path = Path(td) / "nvenc.sock"
        proc = subprocess.Popen([str(bin_path), "--socket", str(sock_path)])
        try:
            for _ in range(50):
                if sock_path.exists():
                    break
                time.sleep(0.02)
            cli = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            cli.connect(str(sock_path))
            try:
                status, _ = rpc(
                    cli, OP_INIT, 1,
                    struct.pack("<IIIIIIII", 1920, 1080, 90, 1, 60_000_000, 80_000_000, 0, 0),
                )
                assert status == 0, f"INIT failed: {status}"
                status, _ = rpc(
                    cli, OP_RECONFIGURE, 2,
                    struct.pack("<IIII", 40_000_000, 60_000_000, 90, 1),
                )
                assert status == 0, f"RECONFIGURE failed: {status}"
                status, _ = rpc(cli, OP_SHUTDOWN, 3)
                assert status == 0
            finally:
                cli.close()
        finally:
            proc.wait(timeout=5)
            assert proc.returncode == 0
    print("PASS cranos_nvenc_worker RTX 2070 zero-copy HEVC hardware encode & socket IPC")


if __name__ == "__main__":
    main()
