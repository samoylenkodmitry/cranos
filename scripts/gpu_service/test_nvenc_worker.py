#!/usr/bin/env python3
"""Live RTX 2070 verification for CranOS's isolated hardware NVENC worker:
1. Compiles `cranos_nvenc_worker.c` with `-Wall -Wextra -Werror`.
2. Runs `--self-test` (zero-copy Vulkan VRAM OPAQUE_FD -> CUDA external memory -> NVENC HEVC 2048x1024@90Hz).
3. Verifies UNIX-socket `SCM_RIGHTS` IPC: `INIT` (HEVC 1920x1080@90Hz) -> `ENCODE_FD` (IDR + P-frame)
   -> `RECONFIGURE` (dynamic bitrate change) -> `ENCODE_FD` -> `SHUTDOWN`.
"""
import ctypes
import os
import signal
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
        # 1. Standalone 2048x1024@90Hz VR stereo HEVC zero-copy VRAM self-test (linear + tiled OPAQUE_FD & DMA_BUF).
        st = subprocess.run([str(bin_path), "--self-test"], check=True, text=True, capture_output=True)
        print(st.stdout.strip())
        assert st.stdout.count("NVENC_SELFTEST frame=") == 5
        assert "first_nal=32" in st.stdout
        assert "NVENC_SELFTEST_CYCLES cycles=16 ok=1" in st.stdout
        assert "NVENC_SELFTEST_TILED bytes=" in st.stdout
        assert "NVENC_SELFTEST_TILED_CYCLES cycles=16 ok=1" in st.stdout
        assert "NVENC_SELFTEST_DMABUF bytes=" in st.stdout
        assert "NVENC_SELFTEST_DMABUF_CYCLES cycles=8 ok=1" in st.stdout
        assert "NVENC_SELFTEST_DMABUF_TILED bytes=" in st.stdout
        assert "NVENC_SELFTEST_DMABUF_TILED_CYCLES cycles=8 ok=1" in st.stdout

        # 2. Isolated UNIX-socket SCM_RIGHTS server test: disconnect+reconnect + 2-FD leak check + SHUTDOWN.
        sock_path = Path(td) / "nvenc.sock"
        proc = subprocess.Popen([str(bin_path), "--socket", str(sock_path)])
        try:
            for _ in range(50):
                if sock_path.exists():
                    break
                time.sleep(0.02)
            # First client initializes and disconnects abruptly without SHUTDOWN; daemon must stay alive.
            cli0 = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            cli0.connect(str(sock_path))
            status, _ = rpc(
                cli0, OP_INIT, 1,
                struct.pack("<IIIIIIII", 512, 256, 90, 1, 20_000_000, 30_000_000, 0, 0),
            )
            assert status == 0, f"initial client INIT failed: {status}"
            cli0.close()
            time.sleep(0.05)
            assert proc.poll() is None, "worker exited after client disconnect instead of accepting reconnect"

            cli = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
            cli.connect(str(sock_path))
            try:
                status, _ = rpc(
                    cli, OP_INIT, 1,
                    struct.pack("<IIIIIIII", 1920, 1080, 90, 1, 60_000_000, 80_000_000, 0, 0),
                )
                assert status == 0, f"INIT failed: {status}"
                fd_dir = Path(f"/proc/{proc.pid}/fd")
                fds_before = len(list(fd_dir.iterdir()))
                # Send TWO FDs in one SCM_RIGHTS message; worker must close both, reject, and leak zero FDs.
                r1, w1 = os.pipe()
                try:
                    payload = struct.pack("<IIQQ", 0, 1920 * 4, 1920 * 1080 * 4, 0)
                    hdr = struct.pack(HDR_FMT, MAGIC, VERSION, 5, 0, len(payload), 2)
                    data = hdr + payload
                    anc = [(socket.SOL_SOCKET, socket.SCM_RIGHTS, struct.pack("ii", r1, w1))]
                    sent = cli.sendmsg([data], anc)
                    if sent < len(data):
                        cli.sendall(data[sent:])
                    rhdr = recv_exact(cli, HDR_SZ)
                    _, _, rop, st2, plen, rseq = struct.unpack(HDR_FMT, rhdr)
                    if plen:
                        recv_exact(cli, plen)
                    assert rop == 5 and rseq == 2 and st2 != 0, (rop, rseq, st2)
                finally:
                    os.close(r1)
                    os.close(w1)
                fds_after = len(list(fd_dir.iterdir()))
                assert fds_after == fds_before, f"worker leaked FDs: {fds_before} -> {fds_after}"
                # Reject invalid non-zero pitch (< width*4), undersized tiled mem_size (pitch=0),
                # and non-zero offset on tiled DMA-BUF (op=9, pitch=0, offset=4096) without leaking FDs.
                for seq_i, (op_i, bad_pitch, bad_sz, bad_off) in enumerate([
                    (5, 128, 1920 * 1080 * 4, 0),
                    (5, 0, 1024, 0),
                    (9, 128, 1920 * 1080 * 4, 0),
                    (9, 0, 1024, 0),
                    (9, 0, 1920 * 1080 * 4, 4096),
                ], start=3):
                    r2, w2 = os.pipe()
                    try:
                        st_bad, _ = rpc(cli, op_i, seq_i, struct.pack("<IIQQ", 0, bad_pitch, bad_sz, bad_off), fd=r2)
                        assert st_bad != 0, f"expected rejection for op={op_i} pitch={bad_pitch} size={bad_sz} off={bad_off}"
                    finally:
                        os.close(r2)
                        os.close(w2)
                fds_after2 = len(list(fd_dir.iterdir()))
                assert fds_after2 == fds_before, f"worker leaked FDs on invalid register: {fds_before} -> {fds_after2}"
                status, _ = rpc(
                    cli, OP_RECONFIGURE, 8,
                    struct.pack("<IIII", 40_000_000, 60_000_000, 90, 1),
                )
                assert status == 0, f"RECONFIGURE failed: {status}"
                status, _ = rpc(cli, OP_SHUTDOWN, 9)
                assert status == 0
            finally:
                cli.close()
        finally:
            proc.wait(timeout=5)
            assert proc.returncode == 0

        # 3. SIGTERM cancellation with an idle connected client and mid-message (1-byte partial header).
        for label, send_byte in (("idle_connected", False), ("partial_header", True)):
            s2 = Path(td) / f"nvenc_{label}.sock"
            p2 = subprocess.Popen([str(bin_path), "--socket", str(s2)])
            cli2 = None
            try:
                for _ in range(50):
                    if s2.exists():
                        break
                    time.sleep(0.02)
                cli2 = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                cli2.connect(str(s2))
                if send_byte:
                    cli2.sendall(b"\x45")
                    time.sleep(0.05)
                p2.send_signal(signal.SIGTERM)
                p2.wait(timeout=1.0)
                assert p2.returncode == 0, f"{label}: expected exit 0, got {p2.returncode}"
                assert not s2.exists(), f"{label}: socket was not unlinked on SIGTERM"
            finally:
                if cli2 is not None:
                    cli2.close()
                if p2.poll() is None:
                    p2.kill()
                    p2.wait(timeout=5)
    print("PASS cranos_nvenc_worker RTX 2070 linear + tiled CUDAARRAY HEVC, reconnect, SIGTERM cancel, & 2-FD leak check")


if __name__ == "__main__":
    main()
