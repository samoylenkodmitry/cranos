#!/usr/bin/env python3
"""Exercise cranos_compute_worker and cranos_gpu_service card-channel lifecycle (#415 point 117).

Without --pinned: tests cranos_compute_worker directly over SOCK_SEQPACKET (software mode,
memfd RW sharing, VRAM OOM capacity & VA reuse, invalid IDs, clean CLOSE, SIGKILL EOF) and
tests cranos_gpu_service HOST_CARD_GEN validation & unprivileged ERR_UNSUPPORTED rejection.

With --pinned (inside a disposable VM with cranos_pfnmap.ko loaded): exercises the full
supervisor + cranos_pfnmap + cranos_compute_worker flow including pinned guest PFN runs,
RENDERER_DRAIN rejection while open, worker SIGKILL -> unsolicited CARD_LOST while pin FDs
remain held, pin release only on CARD_CLOSE, and clean reopen.
"""
import argparse
from contextlib import ExitStack
import errno
import fcntl
import mmap
import os
from pathlib import Path
import signal
import socket
import struct
import subprocess
import tempfile
import time

from test_gpu_service import (
    ERR_CAPACITY,
    ERR_DUPLICATE,
    ERR_INVALID,
    ERR_RENDERER,
    ERR_UNSUPPORTED,
    ERR_WORKER_DEAD,
    HDR_FMT,
    HDR_SIZE,
    MAGIC,
    OK,
    OP_CLIENT_CLOSE,
    OP_CLIENT_OPEN,
    OP_GET_CAPSET,
    OP_HELLO,
    OP_NVENC_INIT,
    OP_PING_WORKER,
    OP_RENDERER_DRAIN,
    VERSION,
    recv_exact,
    rpc,
)

HOST_CARD_GEN = 0xFFFFFFFB
OP_CARD_OPEN = 35
OP_CARD_TAKE = 36
OP_CARD_GIVE = 37
OP_CARD_CLOSE = 38
OP_CARD_LOST = 39

OPEN_BYTES = 2 * (0x10000 + 4096)
KIND_VRAM = 0
KIND_SHARED = 1
KIND_WINDOW = 2

WORKER_OPEN = 1
WORKER_TAKE = 2
WORKER_GIVE = 3
WORKER_CLOSE = 4
WORKER_WINDOW_BEGIN = 5
WORKER_WINDOW_CHUNK = 6

PFNMAP_IOC_WINDOW = 0xC0184303  # _IOWR('C', 3, struct cranos_pfnmap_window_req)
WINDOW_GPA_BASE = 64 << 30
WINDOW_ALIGN = 2 << 20

WREQ = struct.Struct("<IIQ")
WRESP = struct.Struct("<IIIIQQ")


def make_rw_memfd(size: int, fill: int = 0) -> int:
    fd = os.memfd_create("test-card", os.MFD_CLOEXEC | os.MFD_ALLOW_SEALING)
    os.ftruncate(fd, size)
    if fill:
        with mmap.mmap(fd, size, access=mmap.ACCESS_WRITE) as m:
            m[:] = bytes([fill]) * size
    fcntl.fcntl(fd, fcntl.F_ADD_SEALS, fcntl.F_SEAL_SHRINK | fcntl.F_SEAL_GROW | fcntl.F_SEAL_SEAL)
    return fd


def worker_rpc(sock: socket.socket, op: int, kind: int = 0, arg: int = 0, fd: int = -1):
    payload = WREQ.pack(op, kind, arg)
    if fd >= 0:
        socket.send_fds(sock, [payload], [fd])
    else:
        sock.sendall(payload)
    raw = sock.recv(WRESP.size)
    assert len(raw) == WRESP.size, f"short worker reply: {len(raw)}"
    return WRESP.unpack(raw)


def spawn_worker(worker_exe: Path, extra_args=()):
    parent, child = socket.socketpair(socket.AF_UNIX, socket.SOCK_SEQPACKET)
    parent.settimeout(4)
    os.set_inheritable(child.fileno(), True)
    proc = subprocess.Popen(
        [str(worker_exe), *extra_args],
        stdin=child.fileno(),
        close_fds=True,
    )
    child.close()
    return proc, parent


def test_worker_direct(worker_exe: Path):
    # 1. Basic lifecycle, memfd zeroing, VRAM OOM recovery & VA reuse, shared RW, clean close.
    limit = 64 << 20
    proc, sock = spawn_worker(worker_exe, ("--software", "--vram-limit-bytes", str(limit)))
    try:
        # Must reject TAKE before OPEN.
        st, *_ = worker_rpc(sock, WORKER_TAKE, KIND_VRAM, 4096)
        assert st == ERR_INVALID

        # OPEN with pre-dirtied memfd must zero it and return distinct valid tokens.
        open_fd = make_rw_memfd(OPEN_BYTES, fill=0x5A)
        try:
            st, flags, tok0, tok1, _, open_va = worker_rpc(sock, WORKER_OPEN, 0, OPEN_BYTES, open_fd)
            assert st == OK and flags == 1, (st, flags)
            assert tok0 != tok1 and (tok0 & ~0x007F0FFF) == 0 and (tok1 & ~0x007F0FFF) == 0
            assert open_va >= 0x20_0000_0000 and open_va % 4096 == 0
            with mmap.mmap(open_fd, OPEN_BYTES, access=mmap.ACCESS_READ) as m:
                assert m[:] == b"\x00" * OPEN_BYTES, "OPEN did not zero shared queue memfd"
        finally:
            os.close(open_fd)

        # Duplicate OPEN rejected without breaking the session.
        dup_fd = make_rw_memfd(OPEN_BYTES)
        try:
            st, *_ = worker_rpc(sock, WORKER_OPEN, 0, OPEN_BYTES, dup_fd)
            assert st == ERR_DUPLICATE
        finally:
            os.close(dup_fd)

        # Allocate two 32 MiB VRAM blocks filling the 64 MiB limit; third returns CAPACITY (non-fatal).
        st, _, _, _, id1, va1 = worker_rpc(sock, WORKER_TAKE, KIND_VRAM, 32 << 20)
        assert st == OK and id1 > 0 and va1 != open_va
        st, _, _, _, id2, va2 = worker_rpc(sock, WORKER_TAKE, KIND_VRAM, 32 << 20)
        assert st == OK and id2 > 0 and id2 != id1 and va2 >= va1 + (34 << 20)
        st, *_ = worker_rpc(sock, WORKER_TAKE, KIND_VRAM, 4096)
        assert st == ERR_CAPACITY, f"expected OOM capacity, got {st}"

        # Return first 32 MiB block; next 32 MiB take succeeds AND reuses freed GPU VA slot.
        st, *_ = worker_rpc(sock, WORKER_GIVE, 0, id1)
        assert st == OK
        st, _, _, _, id3, va3 = worker_rpc(sock, WORKER_TAKE, KIND_VRAM, 32 << 20)
        assert st == OK and id3 != id1 and id3 != id2 and va3 == va1, (va1, va3)

        # Shared RAM allocation with RW memfd and clean GIVE.
        sh_size = 64 * 1024
        sh_fd = make_rw_memfd(sh_size, fill=0x33)
        try:
            st, _, _, _, sh_id, sh_va = worker_rpc(sock, WORKER_TAKE, KIND_SHARED, sh_size, sh_fd)
            assert st == OK and sh_id > 0 and sh_va % 4096 == 0
            with mmap.mmap(sh_fd, sh_size, access=mmap.ACCESS_WRITE) as m:
                m[0:4] = b"CRAN"
                assert m[0:4] == b"CRAN"
        finally:
            os.close(sh_fd)
        st, *_ = worker_rpc(sock, WORKER_GIVE, 0, sh_id)
        assert st == OK

        # Invalid GIVEs (0, double-give, unknown) return ERR_INVALID without killing worker.
        for bad_id in (0, sh_id, 999999):
            st, *_ = worker_rpc(sock, WORKER_GIVE, 0, bad_id)
            assert st == ERR_INVALID, (bad_id, st)

        # Clean CLOSE returns OK and exits 0.
        st, *_ = worker_rpc(sock, WORKER_CLOSE)
        assert st == OK
        assert proc.wait(timeout=4) == 0
    finally:
        sock.close()
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=4)

    # 2. Sudden SIGKILL causes immediate EOF on the seqpacket socket.
    proc, sock = spawn_worker(worker_exe, ("--software",))
    try:
        open_fd = make_rw_memfd(OPEN_BYTES)
        try:
            st, *_ = worker_rpc(sock, WORKER_OPEN, 0, OPEN_BYTES, open_fd)
            assert st == OK
        finally:
            os.close(open_fd)
        proc.kill()
        assert proc.wait(timeout=4) == -signal.SIGKILL
        assert sock.recv(WRESP.size) == b""
    finally:
        sock.close()

    # 3. Delayed software multi-chunk window mapping exercises --window-chunk-delay-ms cleanly.
    proc, sock = spawn_worker(worker_exe, ("--software", "--window-chunk-delay-ms", "30"))
    try:
        open_fd = make_rw_memfd(OPEN_BYTES)
        try:
            st, *_ = worker_rpc(sock, WORKER_OPEN, 0, OPEN_BYTES, open_fd)
            assert st == OK
        finally:
            os.close(open_fd)
        win_total = 300 << 20
        t0 = time.monotonic()
        st, _, _, _, wid, wva = worker_rpc(sock, WORKER_WINDOW_BEGIN, 0, win_total)
        assert st == OK and wid > 0 and wva % WINDOW_ALIGN == 0
        # ReadWindow must stay in its disjoint [512 GiB, 1 TiB) VA partition away from RW VRAM.
        assert 0x80_0000_0000 <= wva < (1 << 40), f"window VA out of disjoint partition: {wva:#x}"
        for chunk_bytes in (256 << 20, 44 << 20):
            cfd = make_rw_memfd(4096)
            try:
                st, *_ = worker_rpc(sock, WORKER_WINDOW_CHUNK, wid, chunk_bytes, cfd)
                assert st == OK
            finally:
                os.close(cfd)
        elapsed_ms = (time.monotonic() - t0) * 1000.0
        assert elapsed_ms >= 50.0, f"expected >= 50 ms delay across 2 chunks, got {elapsed_ms:.1f} ms"
        st, *_ = worker_rpc(sock, WORKER_GIVE, 0, wid)
        assert st == OK
        # Subsequent RW VRAM take after ReadWindow give must stay strictly below 0x80_0000_0000.
        st, _, _, _, vid, vva = worker_rpc(sock, WORKER_TAKE, KIND_VRAM, 4 << 20)
        assert st == OK and vid > 0
        assert 0x20_0000_0000 <= vva < 0x80_0000_0000, f"RW VRAM VA crossed into window partition: {vva:#x}"
        st, *_ = worker_rpc(sock, WORKER_GIVE, 0, vid)
        assert st == OK
        st, *_ = worker_rpc(sock, WORKER_CLOSE)
        assert st == OK
        assert proc.wait(timeout=4) == 0
    finally:
        sock.close()
        if proc.poll() is None:
            proc.kill()
            proc.wait(timeout=4)


def count_pfnmap_fds(pid: int) -> int:
    count = 0
    for entry in os.listdir(f"/proc/{pid}/fd"):
        try:
            target = os.readlink(f"/proc/{pid}/fd/{entry}")
        except OSError:
            continue
        if "cranos_pfnmap" in target:
            count += 1
    return count


def find_child_worker(parent_pid: int) -> int:
    children = [int(c) for c in Path(f"/proc/{parent_pid}/task/{parent_pid}/children").read_text().split()]
    matches = []
    for pid in children:
        try:
            cmdline = Path(f"/proc/{pid}/cmdline").read_bytes()
        except OSError:
            continue
        if b"cranos_compute_worker" in cmdline:
            matches.append(pid)
    assert len(matches) == 1, f"expected 1 compute worker child among {children}, got {matches}"
    return matches[0]


def test_async_window_concurrency_cancel_and_loss(service_exe: Path, worker_exe: Path):
    """Verify async multi-chunk ReadWindow does not block Venus/supervisor RPCs,
    handles mid-window CARD_CLOSE cancellation with zero pin leaks, and handles
    mid-window compute-worker SIGKILL with strict CARD_LOST + pin retention."""
    with ExitStack() as stack:
        host, child = socket.socketpair()
        stack.enter_context(host)
        host.settimeout(6)
        cmd = [
            str(service_exe),
            "--fd", str(child.fileno()),
            "--compute-worker", str(worker_exe),
            "--compute-worker-arg", "--software",
            "--compute-worker-arg", "--window-chunk-delay-ms",
            "--compute-worker-arg", "60",
        ]
        with child:
            proc = subprocess.Popen(cmd, pass_fds=(child.fileno(),))

        seq = 0

        def send_frame(op: int, body: bytes = b"", gen: int = HOST_CARD_GEN, flags: int = 0) -> int:
            nonlocal seq
            seq += 1
            host.sendall(struct.pack(HDR_FMT, MAGIC, VERSION, op, flags, len(body), gen, 0, seq) + body)
            return seq

        def recv_frame():
            hdr = struct.unpack(HDR_FMT, recv_exact(host, HDR_SIZE))
            data = recv_exact(host, hdr[4])
            assert hdr[0] == MAGIC and hdr[1] == VERSION and hdr[6] == 0, hdr
            return hdr[2], hdr[3], hdr[5], hdr[7], data

        def call(op: int, body: bytes = b"", gen: int = HOST_CARD_GEN):
            tag = send_frame(op, body, gen=gen)
            rop, rst, rgen, rseq, data = recv_frame()
            assert (rop, rgen, rseq) == (op, gen, tag), (rop, rst, rgen, rseq, op, gen, tag)
            return rst, data

        try:
            # Open a live Venus client alongside the compute worker.
            assert call(OP_CLIENT_OPEN, gen=10)[0] == OK
            assert call(OP_CARD_OPEN)[0] == OK
            assert count_pfnmap_fds(proc.pid) == 1

            # 1. Start a 1 GiB (4 x 256 MiB chunks, >= 240 ms) ReadWindow asynchronously and
            #    verify concurrent OP_HELLO and Venus OP_PING_WORKER + OP_GET_CAPSET replies
            #    arrive immediately BEFORE the multi-chunk window completes.
            t0 = time.monotonic()
            win_seq = send_frame(OP_CARD_TAKE, struct.pack("<QQ", KIND_WINDOW, 1 << 30))
            hello_seq = send_frame(OP_HELLO, gen=0)
            ping_seq = send_frame(OP_PING_WORKER, gen=10)
            cap_seq = send_frame(OP_GET_CAPSET, struct.pack("<II", 5, 0), gen=10)

            seen = {}
            interleaved_before_win = []
            while len(seen) < 4:
                rop, rst, rgen, rseq, data = recv_frame()
                elapsed_ms = (time.monotonic() - t0) * 1000.0
                seen[rseq] = (rop, rst, rgen, data, elapsed_ms)
                if win_seq not in seen and rseq in (hello_seq, ping_seq, cap_seq):
                    interleaved_before_win.append((rop, elapsed_ms))

            assert seen[hello_seq][1] == OK, seen[hello_seq]
            assert seen[ping_seq][1] == OK, seen[ping_seq]
            assert seen[cap_seq][1] in (OK, ERR_UNSUPPORTED), seen[cap_seq]
            assert seen[win_seq][1] == OK and len(seen[win_seq][3]) == 16, seen[win_seq]
            assert len(interleaved_before_win) >= 2, (
                f"expected concurrent supervisor/Venus RPCs to complete before 4-chunk window; "
                f"interleaved={interleaved_before_win}, win_ms={seen[win_seq][4]:.1f}"
            )
            assert seen[hello_seq][4] < 150.0, f"OP_HELLO stalled during window map: {seen[hello_seq][4]:.1f} ms"
            assert seen[ping_seq][4] < 150.0, f"Venus PING stalled during window map: {seen[ping_seq][4]:.1f} ms"

            win_id, win_va = struct.unpack("<QQ", seen[win_seq][3])
            assert win_id > 0 and win_va % WINDOW_ALIGN == 0
            assert call(OP_CARD_GIVE, struct.pack("<Q", win_id))[0] == OK
            assert count_pfnmap_fds(proc.pid) == 1
            assert call(OP_CLIENT_CLOSE, gen=10)[0] == OK

            # 2. Mid-window cancellation: allocate a shared pin, start a delayed 4-chunk window,
            #    then immediately send OP_CARD_CLOSE mid-window -> OK, zero leaked pin FDs, clean reopen.
            st, sdata = call(OP_CARD_TAKE, struct.pack("<QQ", KIND_SHARED, 65536))
            assert st == OK and count_pfnmap_fds(proc.pid) == 2
            _cancel_win_seq = send_frame(OP_CARD_TAKE, struct.pack("<QQ", KIND_WINDOW, 1 << 30))
            time.sleep(0.04)
            t_close = time.monotonic()
            close_seq = send_frame(OP_CARD_CLOSE)
            rop, rst, rgen, rseq, _ = recv_frame()
            assert (rop, rst, rgen, rseq) == (OP_CARD_CLOSE, OK, HOST_CARD_GEN, close_seq), (
                rop, rst, rgen, rseq
            )
            assert (time.monotonic() - t_close) * 1000.0 < 1500.0
            assert count_pfnmap_fds(proc.pid) == 0, "pins leaked after mid-window CARD_CLOSE cancel"

            # Reopen and complete a normal multi-chunk ReadWindow right after cancellation.
            assert call(OP_CARD_OPEN)[0] == OK and count_pfnmap_fds(proc.pid) == 1
            st, wdata = call(OP_CARD_TAKE, struct.pack("<QQ", KIND_WINDOW, 300 << 20))
            assert st == OK and len(wdata) == 16
            wid2, _ = struct.unpack("<QQ", wdata)
            assert call(OP_CARD_GIVE, struct.pack("<Q", wid2))[0] == OK

            # 3. Mid-window worker crash (SIGKILL): deliver OP_CARD_LOST + OP_CARD_TAKE(ERR_WORKER_DEAD)
            #    while holding every pin until explicit OP_CARD_CLOSE, then reopen cleanly.
            st, _ = call(OP_CARD_TAKE, struct.pack("<QQ", KIND_SHARED, 65536))
            assert st == OK and count_pfnmap_fds(proc.pid) == 2
            lost_win_seq = send_frame(OP_CARD_TAKE, struct.pack("<QQ", KIND_WINDOW, 1 << 30))
            time.sleep(0.04)
            wpid = find_child_worker(proc.pid)
            os.kill(wpid, signal.SIGKILL)

            f1 = recv_frame()
            f2 = recv_frame()
            assert f1[:4] == (OP_CARD_LOST, OK, HOST_CARD_GEN, 0), f1
            assert f2[:4] == (OP_CARD_TAKE, ERR_WORKER_DEAD, HOST_CARD_GEN, lost_win_seq), f2
            time.sleep(0.05)
            assert count_pfnmap_fds(proc.pid) == 2, "pins released before explicit CARD_CLOSE after mid-window SIGKILL"
            assert call(OP_CARD_TAKE, struct.pack("<QQ", KIND_VRAM, 4096))[0] == ERR_WORKER_DEAD
            assert count_pfnmap_fds(proc.pid) == 2

            assert call(OP_CARD_CLOSE)[0] == OK
            assert count_pfnmap_fds(proc.pid) == 0, "pins leaked after mid-window crash CARD_CLOSE"
            assert call(OP_CARD_OPEN)[0] == OK and count_pfnmap_fds(proc.pid) == 1
            assert call(OP_CARD_CLOSE)[0] == OK and count_pfnmap_fds(proc.pid) == 0
            assert rpc(host, OP_RENDERER_DRAIN, 0, 9100)[0] == OK
        finally:
            host.close()
            if proc.poll() is None:
                try:
                    proc.wait(timeout=4)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=4)


def test_supervisor(service_exe: Path, worker_exe: Path, pinned: bool):
    with ExitStack() as stack:
        host, child = socket.socketpair()
        stack.enter_context(host)
        host.settimeout(4)
        cmd = [
            str(service_exe),
            "--fd", str(child.fileno()),
            "--compute-worker", str(worker_exe),
            "--compute-worker-arg", "--software",
            "--compute-worker-arg", "--vram-limit-bytes",
            "--compute-worker-arg", str(64 << 20),
        ]
        with child:
            proc = subprocess.Popen(cmd, pass_fds=(child.fileno(),))

        seq = 0

        def call(op: int, body: bytes = b"", gen: int = HOST_CARD_GEN, flags: int = 0, use_seq: int | None = None):
            nonlocal seq
            if use_seq is None:
                seq += 1
                tag = seq
            else:
                tag = use_seq
            host.sendall(struct.pack(HDR_FMT, MAGIC, VERSION, op, flags, len(body), gen, 0, tag) + body)
            hdr = struct.unpack(HDR_FMT, recv_exact(host, HDR_SIZE))
            data = recv_exact(host, hdr[4])
            assert (hdr[0], hdr[1], hdr[2], hdr[5], hdr[6], hdr[7]) == (MAGIC, VERSION, op, gen, 0, tag), hdr
            return hdr[3], data

        try:
            # Validation checks: wrong generation, wrong opcode, zero seq, nonzero flags.
            for bad_gen in (0, 1, 0xFFFFFFFC):
                assert call(OP_CARD_OPEN, gen=bad_gen)[0] == ERR_INVALID
                assert call(OP_CARD_CLOSE, gen=bad_gen)[0] == ERR_INVALID
            for bad_op in (OP_CLIENT_OPEN, OP_NVENC_INIT, OP_RENDERER_DRAIN):
                assert call(bad_op, gen=HOST_CARD_GEN)[0] == ERR_INVALID
            assert call(OP_CARD_OPEN, use_seq=0)[0] == ERR_INVALID
            assert call(OP_CARD_OPEN, flags=1)[0] == ERR_INVALID
            assert call(OP_CARD_TAKE, struct.pack("<QQ", KIND_VRAM, 4096))[0] == ERR_INVALID
            assert call(OP_CARD_GIVE, struct.pack("<Q", 1))[0] == ERR_INVALID
            assert call(OP_CARD_CLOSE)[0] == OK

            if not pinned:
                st, data = call(OP_CARD_OPEN)
                assert st == ERR_UNSUPPORTED and not data, (st, len(data))
                return

            # Full pinned supervisor flow with real cranos_pfnmap.ko.
            st, data = call(OP_CARD_OPEN)
            assert st == OK and len(data) >= 40, (st, len(data))
            tok0, tok1, addr, flags, mapped_size, map_info, run_count = struct.unpack_from("<IIQQQII", data)
            assert tok0 != tok1 and flags == 1 and addr % 4096 == 0
            assert mapped_size == OPEN_BYTES and map_info == 1 and run_count > 0
            assert len(data) == 40 + run_count * 16
            runs = list(struct.iter_unpack("<QQ", data[40:]))
            assert sum(n for _, n in runs) == OPEN_BYTES // 4096
            assert count_pfnmap_fds(proc.pid) == 1

            # RENDERER_DRAIN must refuse while compute worker holds pins.
            assert rpc(host, OP_RENDERER_DRAIN, 0, 9001)[0] == ERR_RENDERER

            # VRAM allocation + non-fatal OOM + shared allocation with real PFN runs.
            st, data = call(OP_CARD_TAKE, struct.pack("<QQ", KIND_VRAM, 48 << 20))
            assert st == OK and len(data) == 16
            vram_id, vram_va = struct.unpack("<QQ", data)
            assert vram_id > 0 and vram_va % 4096 == 0
            assert call(OP_CARD_TAKE, struct.pack("<QQ", KIND_VRAM, 32 << 20))[0] == ERR_CAPACITY

            sh_size = 65536
            st, data = call(OP_CARD_TAKE, struct.pack("<QQ", KIND_SHARED, sh_size))
            assert st == OK and len(data) >= 32
            sh_id, sh_va, msz, minfo, rcnt = struct.unpack_from("<QQQII", data)
            assert sh_id > 0 and sh_id != vram_id and sh_va % 4096 == 0
            assert msz == sh_size and minfo == 1 and rcnt > 0
            assert len(data) == 32 + rcnt * 16
            assert count_pfnmap_fds(proc.pid) == 2

            # GIVE shared allocation drops its pin FD immediately after worker unmaps it.
            assert call(OP_CARD_GIVE, struct.pack("<Q", sh_id))[0] == OK
            assert count_pfnmap_fds(proc.pid) == 1

            # Verify CRANOS_PFNMAP_IOC_WINDOW enforces bounds & denies guest CPU mmap (-EPERM).
            pfd = os.open("/dev/cranos_pfnmap", os.O_RDONLY)
            try:
                for bad_gpa, bad_sz, bad_rsv in (
                    (0, WINDOW_ALIGN, 0),
                    (WINDOW_GPA_BASE - WINDOW_ALIGN, WINDOW_ALIGN, 0),
                    (128 << 30, WINDOW_ALIGN, 0),
                    (WINDOW_GPA_BASE, 4096, 0),
                    (WINDOW_GPA_BASE, 512 << 20, 0),
                    (WINDOW_GPA_BASE, WINDOW_ALIGN, 1),
                ):
                    try:
                        fcntl.ioctl(pfd, PFNMAP_IOC_WINDOW, bytearray(struct.pack("<QQiI", bad_gpa, bad_sz, -1, bad_rsv)))
                        raise AssertionError(f"expected EINVAL for {(bad_gpa, bad_sz, bad_rsv)}")
                    except OSError as exc:
                        assert exc.errno == errno.EINVAL, exc
                buf = bytearray(struct.pack("<QQiI", WINDOW_GPA_BASE, WINDOW_ALIGN, -1, 0))
                fcntl.ioctl(pfd, PFNMAP_IOC_WINDOW, buf)
                _, _, dmabuf_fd, _ = struct.unpack("<QQiI", buf)
                assert dmabuf_fd >= 0
                try:
                    try:
                        mmap.mmap(dmabuf_fd, 4096, access=mmap.ACCESS_READ)
                        raise AssertionError("window dma_buf allowed CPU mmap!")
                    except OSError as exc:
                        assert exc.errno == errno.EPERM, exc
                finally:
                    os.close(dmabuf_fd)
            finally:
                os.close(pfd)

            # Weights-only ReadWindow allocation across 2 chunks (300 MiB > 256 MiB chunk size)
            # exports dma_bufs, maps contiguous GPU VA, leaks zero pfnmap FDs, and unmaps on GIVE.
            win_size = 300 << 20
            st, data = call(OP_CARD_TAKE, struct.pack("<QQ", KIND_WINDOW, win_size))
            assert st == OK and len(data) == 16, (st, len(data))
            win_id, win_va = struct.unpack("<QQ", data)
            assert win_id > 0 and win_va % (2 << 20) == 0
            assert count_pfnmap_fds(proc.pid) == 1
            assert call(OP_CARD_GIVE, struct.pack("<Q", win_id))[0] == OK
            assert count_pfnmap_fds(proc.pid) == 1

            # Allocate another shared block + VRAM slab, then kill worker mid-session -> unsolicited
            # CARD_LOST MUST fire AND pins MUST remain held across failed GIVE until CARD_CLOSE!
            st, data = call(OP_CARD_TAKE, struct.pack("<QQ", KIND_SHARED, sh_size))
            assert st == OK
            sh2_id, _ = struct.unpack_from("<QQ", data)
            assert count_pfnmap_fds(proc.pid) == 2

            worker_pid = find_child_worker(proc.pid)
            os.kill(worker_pid, signal.SIGKILL)
            lost_hdr = struct.unpack(HDR_FMT, recv_exact(host, HDR_SIZE))
            assert lost_hdr == (MAGIC, VERSION, OP_CARD_LOST, OK, 0, HOST_CARD_GEN, 0, 0), lost_hdr
            # Pins MUST stay held across failed TAKE and failed reclaim GIVE until explicit CARD_CLOSE!
            time.sleep(0.05)
            assert count_pfnmap_fds(proc.pid) == 2, "supervisor unpinned pages before CARD_CLOSE"
            assert call(OP_CARD_TAKE, struct.pack("<QQ", KIND_VRAM, 4096))[0] == ERR_WORKER_DEAD
            assert call(OP_CARD_GIVE, struct.pack("<Q", vram_id))[0] == ERR_WORKER_DEAD
            assert call(OP_CARD_GIVE, struct.pack("<Q", sh2_id))[0] == ERR_WORKER_DEAD
            assert count_pfnmap_fds(proc.pid) == 2, "supervisor unpinned pages on failed GIVE"

            # Explicit CARD_CLOSE reaps worker and releases ALL pins; reopen works cleanly.
            assert call(OP_CARD_CLOSE)[0] == OK
            assert count_pfnmap_fds(proc.pid) == 0, "pins leaked after CARD_CLOSE"

            st, _ = call(OP_CARD_OPEN)
            assert st == OK and count_pfnmap_fds(proc.pid) == 1
            assert call(OP_CARD_CLOSE)[0] == OK
            assert count_pfnmap_fds(proc.pid) == 0
            assert rpc(host, OP_RENDERER_DRAIN, 0, 9002)[0] == OK
        finally:
            host.close()
            if proc.poll() is None:
                try:
                    proc.wait(timeout=4)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait(timeout=4)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("service", type=Path, help="path to cranos_gpu_service binary")
    parser.add_argument("worker", type=Path, help="path to cranos_compute_worker binary")
    parser.add_argument("--pinned", action="store_true", help="exercise real cranos_pfnmap pinning")
    args = parser.parse_args()
    service = args.service.resolve()
    worker = args.worker.resolve()
    test_worker_direct(worker)
    test_supervisor(service, worker, args.pinned)
    if args.pinned:
        test_async_window_concurrency_cancel_and_loss(service, worker)
    print(f"PASS test_compute_worker (pinned={args.pinned})")


if __name__ == "__main__":
    main()
