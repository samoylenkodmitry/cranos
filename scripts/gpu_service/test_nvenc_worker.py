#!/usr/bin/env python3
"""Live RTX 2070 verification for CranOS's isolated hardware NVENC worker:
1. Compiles `cranos_nvenc_worker.c` with `-Wall -Wextra -Werror`.
2. Runs `--self-test` (zero-copy Vulkan VRAM OPAQUE_FD -> CUDA external memory -> NVENC HEVC 2048x1024@90Hz).
3. Verifies UNIX-socket `SCM_RIGHTS` IPC: `INIT` (HEVC 1920x1080@90Hz) -> `ENCODE_FD` (IDR + P-frame)
   -> `RECONFIGURE` (dynamic bitrate change) -> `ENCODE_FD` -> `SHUTDOWN`.
"""
import ctypes
import fcntl
import mmap
import os
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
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
OP_ENCODE_SLOT = 6
OP_UNREGISTER = 7
OP_CLOSE = 8
OP_REGISTER_SHM = 10
OP_ENCODE_SHM = 11
OP_DRAIN = 12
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


def check_desktop_sessions(path):
    """Verify actual pixels through two independent, reusable encoder slots."""
    width, height = 320, 192
    stride, offset = width * 4 + 32, 64
    size = offset + stride * height

    def connect():
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(4)
        sock.connect(str(path))
        return sock

    def encode(cli, index):
        status, data = rpc(cli, OP_ENCODE_SHM, index, struct.pack("<IIQ", 0, 1, index))
        assert status == 0 and len(data) > 24
        frame, count, _, _, _ = struct.unpack_from("<QIIII", data)
        assert frame == index and count == len(data) - 24
        return data[24:]

    def verify(codec, data, color):
        rgb = subprocess.run(
            ["ffmpeg", "-v", "error", "-f", codec, "-i", "pipe:0", "-frames:v", "1",
             "-pix_fmt", "rgb24", "-f", "rawvideo", "pipe:1"],
            input=data, stdout=subprocess.PIPE, check=True, timeout=10,
        ).stdout
        assert len(rgb) == width * height * 3
        for x, y in [(8, 8), (width // 2, height // 2), (width - 8, height - 8)]:
            i = 3 * (y * width + x)
            assert all(abs(a - b) < 20 for a, b in zip(rgb[i:i + 3], color)), rgb[i:i + 3]

    def paint(mapping, rgba, color):
        pixels = bytes(color if rgba else color[::-1]) + bytes([255])
        for y in range(height):
            start = offset + stride * y
            mapping[start:start + width * 4] = pixels * width

    with ExitStack() as stack:
        clients = [stack.enter_context(connect()) for _ in range(2)]
        colors = [(215, 40, 10), (12, 55, 221)]
        codecs = ["hevc", "h264"]
        maps = []
        for fmt, client in enumerate(clients):
            init = struct.pack("<8I", width, height, 60, 1, 6_000_000, 8_000_000, fmt, fmt)
            assert rpc(client, OP_INIT, 1, init) == (0, b"")
            fd = os.memfd_create("desktop", os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING)
            stack.callback(os.close, fd)
            os.ftruncate(fd, size)
            mapping = stack.enter_context(mmap.mmap(fd, size))
            maps.append(mapping)
            paint(mapping, fmt, colors[fmt])
            slot = struct.pack("<IIQQ", 0, stride, size, offset)
            assert rpc(client, OP_REGISTER_SHM, 2, slot, fd)[0] == 1  # shrinkable
            fcntl.fcntl(fd, fcntl.F_ADD_SEALS, fcntl.F_SEAL_SHRINK | fcntl.F_SEAL_GROW | fcntl.F_SEAL_SEAL)
            assert rpc(client, OP_REGISTER_SHM, 3, slot, fd) == (0, b"")
            # A rejected replacement must leave the prior slot intact.
            for request in [(8, stride, size, offset), (0, width * 4 - 1, size, offset),
                            (0, stride, size, offset + 1), (0, stride, size + 1, offset),
                            (0, stride, size, 2**64 - 1)]:
                assert rpc(client, OP_REGISTER_SHM, 4, struct.pack("<IIQQ", *request), fd)[0] == 1
            assert rpc(client, OP_ENCODE_SLOT, 5, struct.pack("<IIQ", 0, 1, 7))[0] == 1

        with connect() as probe:
            assert rpc(probe, OP_DRAIN, 6)[0] != 0
        # An incomplete third request must not prevent either live encoder from running.
        with connect() as idle, ThreadPoolExecutor(max_workers=2) as threads:
            idle.sendall(b"E")
            for frame in (7, 8):
                futures = [threads.submit(encode, client, frame) for client in clients]
                for i, future in enumerate(futures):
                    verify(codecs[i], future.result(), colors[i])
                colors.reverse()
                for i, mapping in enumerate(maps):
                    paint(mapping, i, colors[i])
        assert rpc(clients[0], OP_UNREGISTER, 9, struct.pack("<II", 0, 0)) == (0, b"")
        assert rpc(clients[0], OP_ENCODE_SHM, 10, struct.pack("<IIQ", 0, 1, 9))[0] == 1
        assert rpc(clients[0], OP_CLOSE, 11) == (0, b"")
        verify(codecs[1], encode(clients[1], 12), colors[1])
        # The driver fault appeared after the sibling's close reply, during
        # subsequent frames. Exercise the surviving session across that gap.
        for frame in range(13, 21):
            time.sleep(0.1)
            assert encode(clients[1], frame)
        verify(codecs[1], encode(clients[1], 21), colors[1])
        clients[1].close()  # EOF still releases its registered memfd and CUDA buffer.
    with connect() as probe:
        assert rpc(probe, OP_DRAIN, 22) == (0, b"")
    print("PASS two simultaneous SHM streams, HEVC/BGRA and H264/RGBA decoded pixels, reuse and drain")


def session_pids(listener, count):
    children = Path(f"/proc/{listener}/task/{listener}/children")
    for _ in range(100):
        sessions = set(map(int, children.read_text().split()))
        if len(sessions) == count:
            return sessions
        time.sleep(0.01)
    raise AssertionError((sessions, count))


def check_session_crash(path, listener):
    init = struct.pack("<8I", 320, 192, 60, 1, 6_000_000, 8_000_000, 0, 0)
    with socket.socket(socket.AF_UNIX) as a, socket.socket(socket.AF_UNIX) as b:
        a.settimeout(4)
        b.settimeout(4)
        a.connect(str(path))
        assert rpc(a, OP_INIT, 1, init) == (0, b"")
        first, = session_pids(listener, 1)
        b.connect(str(path))
        assert rpc(b, OP_INIT, 1, init) == (0, b"")
        both = session_pids(listener, 2)
        assert first in both
        pidfd = os.pidfd_open(first)
        try:
            signal.pidfd_send_signal(pidfd, signal.SIGKILL)
        finally:
            os.close(pidfd)
        assert a.recv(1) == b""
        assert session_pids(listener, 1) == both - {first}
        assert rpc(b, OP_RECONFIGURE, 2, struct.pack("<4I", 5_000_000, 8_000_000, 60, 1)) == (0, b"")
        assert rpc(b, OP_CLOSE, 3) == (0, b"")
    session_pids(listener, 0)
    print("PASS encoder process crash, sibling reconfiguration and reap")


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
            check_desktop_sessions(sock_path)
            check_session_crash(sock_path, proc.pid)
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
                session, = session_pids(proc.pid, 1)
                fd_dir = Path(f"/proc/{session}/fd")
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
            assert proc.wait(timeout=5) == 0
        finally:
            if proc.poll() is None:
                proc.terminate()
                proc.wait(timeout=5)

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
