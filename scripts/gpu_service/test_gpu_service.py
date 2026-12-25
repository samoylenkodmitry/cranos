#!/usr/bin/env python3
"""Live multi-client isolation & worker-crash survival test for cranos_gpu_service.

Compiles cranos_gpu_service.c with -Wall -Wextra -Werror and exercises two concurrent isolated
Venus clients backed by the real host GPU (no sudo, no reboot), then SIGKILLs Client A's worker
process to prove Client B continues rendering/creating contexts undisturbed and Client A fails
closed with CRANOS_GPU_ERR_WORKER_DEAD.
"""
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import os
from pathlib import Path
import pty
import select
import signal
import socket
import struct
import subprocess
import tempfile
import termios
import threading
import time

HERE = Path(__file__).resolve().parent

MAGIC = 0x43475055
VERSION = 1
HDR_FMT = "<IHHIIIIQ"
HDR_SIZE = struct.calcsize(HDR_FMT)

OP_HELLO = 1
OP_CLIENT_OPEN = 2
OP_CLIENT_CLOSE = 3
OP_GET_CAPSET = 4
OP_CTX_CREATE = 5
OP_CTX_DESTROY = 6
OP_SUBMIT_CMD = 7
OP_CREATE_BLOB = 8
OP_MAP_BLOB = 9
OP_UNREF_RESOURCE = 11
OP_CREATE_FENCE = 12
OP_PING_WORKER = 15
OP_CONFIRM_REVOCATION = 16
OP_CTX_ATTACH_RESOURCE = 17
OP_CTX_DETACH_RESOURCE = 18
OP_NVENC_INIT = 19
OP_NVENC_BIND_RESOURCE = 20
OP_NVENC_ENCODE_SLOT = 21
OP_NVENC_UNBIND_SLOT = 22
OP_NVENC_SHUTDOWN = 23
OP_NVENC_READ_CHUNK = 24
OP_RENDERER_DRAIN = 25
OP_DISPLAY_COPY = 26
OP_GPU_TELEMETRY = 40
CLIENT_FLAG_RENDERER_DRAIN = 1

OK = 0
ERR_INVALID = 1
ERR_UNKNOWN_CLIENT = 2
ERR_CAPACITY = 3
ERR_DUPLICATE = 4
ERR_WORKER_DEAD = 5
ERR_RENDERER = 6
ERR_UNSUPPORTED = 7
CAPSET_VENUS = 4
BLOB_MEM_HOST3D = 2
BLOB_FLAG_USE_MAPPABLE = 1


def recv_exact(sock: socket.socket, n: int) -> bytes:
    chunks = []
    got = 0
    while got < n:
        part = sock.recv(n - got)
        if not part:
            raise RuntimeError("EOF from cranos_gpu_service")
        chunks.append(part)
        got += len(part)
    return b"".join(chunks)


def rpc(sock: socket.socket, opcode: int, client_gen: int, seq: int, payload: bytes = b""):
    hdr = struct.pack(HDR_FMT, MAGIC, VERSION, opcode, 0, len(payload), client_gen, 0, seq)
    sock.sendall(hdr + payload)
    rhdr = recv_exact(sock, HDR_SIZE)
    magic, ver, rop, status, plen, rgen, _, rseq = struct.unpack(HDR_FMT, rhdr)
    assert magic == MAGIC and ver == VERSION and rop == opcode and rseq == seq, (
        f"header mismatch: {(magic, ver, rop, status, plen, rgen, rseq)}"
    )
    body = recv_exact(sock, plen) if plen else b""
    return status, body


def check_encoder_isolation(exe, directory, env=None):
    """Drive two worker sockets manually. Neither client can depend on the other replying."""
    nv_hdr = struct.Struct("<IHHIIQ")
    nv_magic = 0x434E5645
    path = str(Path(directory) / "split.sock")
    with ExitStack() as stack:
        listener = stack.enter_context(socket.socket(socket.AF_UNIX))
        listener.bind(path)
        listener.listen(4)
        listener.settimeout(3)
        host, child = socket.socketpair()
        stack.enter_context(host)
        host.settimeout(4)
        with child:
            proc = subprocess.Popen(
                [str(exe), "--fd", str(child.fileno()), "--worker-timeout-ms", "3000",
                 "--nvenc-socket", path], pass_fds=(child.fileno(),), env=env,
            )

        def request(gen, op, seq, body=b""):
            host.sendall(struct.pack(HDR_FMT, MAGIC, VERSION, op, 0, len(body), gen, 0, seq) + body)

        def response(gen, op, seq):
            header = struct.unpack(HDR_FMT, recv_exact(host, HDR_SIZE))
            assert header == (MAGIC, VERSION, op, OK, header[4], gen, 0, seq), header
            return recv_exact(host, header[4])

        def worker_request(sock, op):
            magic, ver, kind, status, count, seq = nv_hdr.unpack(recv_exact(sock, nv_hdr.size))
            assert (magic, ver, kind, status) == (nv_magic, 1, op, 0)
            return seq, recv_exact(sock, count)

        def accept():
            sock = stack.enter_context(listener.accept()[0])
            sock.settimeout(3)
            return sock

        def encode(gen, seq, frame):
            body = struct.pack("<IIQ", 0, 1, frame)
            request(gen, OP_NVENC_ENCODE_SLOT, seq, body)
            tag, req = worker_request(encoders[gen], 6)
            assert req == body
            data = bytes([gen]) * (1024 * 1024 + 1300)
            reply = struct.pack("<QIIII", frame, len(data), 111, 3, 0) + data
            return nv_hdr.pack(nv_magic, 1, 6, 0, len(reply), tag) + reply

        def finish_frame(gen, seq, payload):
            with ThreadPoolExecutor(max_workers=1) as pool:
                sent = pool.submit(encoders[gen].sendall, payload)
                reply = response(gen, OP_NVENC_ENCODE_SLOT, seq)
                sent.result()
            fidx, size, inline, _, _ = struct.unpack_from("<QIIII", reply)
            assert fidx == 77 and size > inline and inline == len(reply) - 24
            assert reply[24:] == bytes([gen]) * inline
            return struct.pack("<QII", fidx, inline, size - inline)

        encoders = {}
        try:
            for gen in (1, 2):
                assert rpc(host, OP_CLIENT_OPEN, gen, gen)[0] == OK
                init = struct.pack("<8I", 320, 192, 60, 1, 8_000_000, 10_000_000, 0, 0)
                request(gen, OP_NVENC_INIT, gen + 2, init)
                # A supervisor with one global owner rejects the second init.
                if host in select.select([host, listener], [], [], 3)[0]:
                    raise AssertionError(("early init reply", struct.unpack(HDR_FMT, recv_exact(host, HDR_SIZE))))
                peer = encoders[gen] = accept()
                tag, received = worker_request(peer, 1)
                assert received == init
                peer.sendall(nv_hdr.pack(nv_magic, 1, 1, 0, 0, tag))
                assert response(gen, OP_NVENC_INIT, gen + 2) == b""

            # Send only half of A's header. B must complete before A can continue.
            a = encode(1, 5, 77)
            encoders[1].sendall(a[:12])
            tail_b = finish_frame(2, 6, encode(2, 6, 77))
            tail_a = finish_frame(1, 5, a[12:])
            for gen, query in [(1, tail_a), (2, tail_b)]:
                request(gen, OP_NVENC_READ_CHUNK, 6 + gen, query)
                assert response(gen, OP_NVENC_READ_CHUNK, 6 + gen) == bytes([gen]) * 1324

            # Interrupt a partial body. A's cached frame and close must not affect B.
            encoders[1].sendall(encode(1, 9, 78)[:100])
            request(1, OP_CLIENT_CLOSE, 10)
            assert response(1, OP_CLIENT_CLOSE, 10) == b""
            try:
                assert encoders[1].recv(1) == b""
            except ConnectionResetError:
                pass  # The unread body may still have been queued at close.
            request(2, OP_NVENC_READ_CHUNK, 11, tail_b)
            assert response(2, OP_NVENC_READ_CHUNK, 11) == bytes([2]) * 1324
            request(2, OP_NVENC_SHUTDOWN, 12)
            tag, body = worker_request(encoders[2], 8)
            assert not body
            encoders[2].sendall(nv_hdr.pack(nv_magic, 1, 8, 0, 0, tag))
            assert response(2, OP_NVENC_SHUTDOWN, 12) == b""
            assert rpc(host, OP_CLIENT_CLOSE, 2, 13) == (OK, b"")
            request(0, OP_RENDERER_DRAIN, 14)
            probe = accept()
            tag, body = worker_request(probe, 12)
            assert not body
            probe.sendall(nv_hdr.pack(nv_magic, 1, 12, 0, 0, tag))
            assert response(0, OP_RENDERER_DRAIN, 14) == b""
            print("PASS isolated frame 77 caches, partial replies and mid-encode disconnect")
        finally:
            host.close()
            for peer in encoders.values():
                peer.close()
            try:
                assert proc.wait(timeout=6) == 0
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()
                raise


def display_fixture(work: Path) -> bytes:
    """Use the actual KMS producer with two simulated controllers."""
    fixture = work / "console"
    drm = subprocess.check_output(["pkg-config", "--cflags", "--libs", "libdrm"], text=True).split()
    subprocess.run(["cc", "-Wall", "-Wextra", "-Werror", "-O2", HERE / "test_display_console.c",
                    *drm, "-o", fixture], check=True)
    raw = subprocess.check_output([fixture, "--fixture"])
    assert len(raw) == 2376 and struct.unpack_from("<4sI", raw) == (b"DSP1", 2)
    assert struct.unpack_from("<10I", raw, 8) == (8, 14, 1, 1, 7, 20, 1280, 800, 60000, 0)
    assert struct.unpack_from("<10I", raw, 304) == (11, 11, 1, 1, 9, 20, 3840, 2160, 60000, 0)
    return raw


def main():
    with tempfile.TemporaryDirectory(prefix="cranos_gpu_svc_") as td:
        exe = Path(td) / "cranos_gpu_service"
        cflags = subprocess.check_output(["pkg-config", "--cflags", "virglrenderer", "libdrm"], text=True).split()
        libs = subprocess.check_output(["pkg-config", "--libs", "virglrenderer", "libdrm"], text=True).split()
        subprocess.run(
            [
                "cc",
                "-O2",
                "-Wall",
                "-Wextra",
                "-Werror",
                *cflags,
                str(HERE / "cranos_gpu_service.c"),
                "-o",
                str(exe),
                *libs, "-lvulkan", "-ldl",
            ],
            check=True,
        )

        check_encoder_isolation(exe, td)

        # 0a. Verify standalone --self-test mode on real GPU
        self_out = subprocess.check_output([str(exe), "--self-test"], text=True).strip()
        assert "CRANOS_GPU_SERVICE_SELFTEST" in self_out and "venus_size=0" not in self_out, self_out
        print(f"SELF-TEST: {self_out}")

        nvenc_exe = Path(td) / "cranos_nvenc_worker"
        nvenc_sock = Path(td) / "nvenc.sock"
        nvenc_proc = None
        if os.access("/usr/lib/libnvidia-encode.so.1", os.R_OK):
            subprocess.run(
                [
                    "cc",
                    "-O2",
                    "-Wall",
                    "-Wextra",
                    "-Werror",
                    str(HERE / "cranos_nvenc_worker.c"),
                    "-o",
                    str(nvenc_exe),
                    "-ldl",
                ],
                check=True,
            )
            nv_self = subprocess.check_output([str(nvenc_exe), "--self-test"], text=True)
            assert "NVENC_SELFTEST_CYCLES cycles=16 ok=1" in nv_self, nv_self
            assert "NVENC_SELFTEST_TILED_CYCLES cycles=16 ok=1" in nv_self, nv_self
            assert "NVENC_SELFTEST_DMABUF_CYCLES cycles=8 ok=1" in nv_self, nv_self
            print("NVENC WORKER SELF-TEST: OPAQUE (16x) + TILED (16x) + DMABUF (8x + pitch=0 reject) verified")
            nvenc_proc = subprocess.Popen([str(nvenc_exe), "--socket", str(nvenc_sock)],
                                          start_new_session=True)
            for _ in range(100):
                if nvenc_sock.exists():
                    break
                time.sleep(0.02)
            assert nvenc_sock.exists(), "cranos_nvenc_worker failed to create socket"

        # 0. Verify unresponsive capability probe child is bounded and reaped cleanly
        p_client, p_daemon = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        os.set_inheritable(p_daemon.fileno(), True)
        p_proc = subprocess.Popen(
            [
                str(exe),
                "--fd",
                str(p_daemon.fileno()),
                "--init-timeout-ms",
                "300",
                "--test-hang-probe",
            ],
            pass_fds=(p_daemon.fileno(),),
        )
        p_daemon.close()
        try:
            t0 = time.monotonic()
            st, body = rpc(p_client, OP_HELLO, 0, 1)
            elapsed = time.monotonic() - t0
            assert st == OK and len(body) == 16
            _, _, cap_size_hang, nvenc_no_sock = struct.unpack("<IIII", body)
            assert cap_size_hang == 0 and elapsed < 2.0, (
                f"hung probe expected cap_size=0 within 2s, got {cap_size_hang} in {elapsed:.2f}s"
            )
            assert nvenc_no_sock == 0, f"no-socket HELLO must advertise nvenc=0, got {nvenc_no_sock}"
            print(f"HUNG PROBE ISOLATION: bounded HELLO returned in {elapsed:.2f}s (venus_size=0 nvenc=0)")
            # Without --nvenc-socket, OP_NVENC_INIT must reject with ERR_UNSUPPORTED.
            st, _ = rpc(p_client, OP_CLIENT_OPEN, 5, 2)
            assert st == OK
            nv_init_no_sock = struct.pack("<IIIIIIII", 2048, 1024, 90, 1, 60_000_000, 80_000_000, 0, 0)
            st, _ = rpc(p_client, OP_NVENC_INIT, 5, 3, nv_init_no_sock)
            assert st == ERR_UNSUPPORTED, f"expected ERR_UNSUPPORTED without --nvenc-socket, got {st}"
            st, _ = rpc(p_client, OP_CLIENT_CLOSE, 5, 4)
            assert st == OK
            print("NO-SOCKET NVENC GATE: HELLO nvenc=0 and OP_NVENC_INIT -> ERR_UNSUPPORTED verified")
        finally:
            p_client.close()
            p_proc.wait(timeout=10)
            assert p_proc.returncode == 0, f"hang-probe supervisor exited with {p_proc.returncode}"

        # 0b. Verify init.sh NVENC socket-wait loop works with a delayed socket and restricted
        # image PATH (bash + sleep only, no seq).
        min_bin = Path(td) / "minbin"
        min_bin.mkdir()
        for tool in ("bash", "sleep"):
            os.symlink(f"/usr/bin/{tool}", min_bin / tool)
        delayed_sock = Path(td) / "delayed-nvenc.sock"
        srv_sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        def delayed_bind():
            time.sleep(0.15)
            srv_sock.bind(str(delayed_sock))
            srv_sock.listen(1)
        t_bind = threading.Thread(target=delayed_bind, daemon=True)
        t_bind.start()
        init_src = (HERE / "init.sh").read_text()
        assert "seq " not in init_src, "init.sh must not rely on seq (not packaged by build.py)"
        wait_script = (
            "set -euo pipefail\n"
            f"sock={delayed_sock}\n"
            "sleep 2 &\n"
            "nvenc_pid=$!\n"
            "trap 'kill $nvenc_pid 2>/dev/null || true' EXIT\n"
            "nvenc_args=()\n"
            "for ((attempt = 0; attempt < 40; attempt++)); do\n"
            "  [[ -S $sock ]] && break\n"
            "  kill -0 \"$nvenc_pid\" 2>/dev/null || break\n"
            "  sleep 0.05\n"
            "done\n"
            "if [[ -S $sock ]]; then nvenc_args=(--nvenc-socket \"$sock\"); fi\n"
            "printf '%s\\n' \"${nvenc_args[*]}\"\n"
        )
        try:
            out_wait = subprocess.check_output(
                [str(min_bin / "bash"), "-c", wait_script],
                env={"PATH": str(min_bin)},
                text=True,
                timeout=5,
            ).strip()
            assert out_wait == f"--nvenc-socket {delayed_sock}", f"unexpected wait output: {out_wait!r}"
            print("INIT.SH RESTRICTED PATH WAIT: delayed socket detected without seq")
        finally:
            t_bind.join(timeout=2)
            srv_sock.close()

        # 0c. Verify >256 KiB chunked OP_NVENC_ENCODE_SLOT + OP_NVENC_READ_CHUNK + bad frame_index
        # fail-closed drop using a mock UNIX NVENC responder against the real supervisor binary.
        mock_sock = Path(td) / "mock-nvenc.sock"
        mock_srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        mock_srv.bind(str(mock_sock))
        mock_srv.listen(8)
        large_bs = bytes((i * 37 + 11) & 0xFF for i in range(1100 * 1024))
        mock_done = threading.Event()
        close_calls = [0]
        def run_mock_nvenc():
            NV_MAGIC = 0x434E5645
            NV_HDR = "<IHHIIQ"
            NV_HDR_SZ = struct.calcsize(NV_HDR)
            try:
                for _ in range(7):
                    conn, _ = mock_srv.accept()
                    with conn:
                        while True:
                            raw = conn.recv(NV_HDR_SZ, socket.MSG_WAITALL)
                            if not raw or len(raw) < NV_HDR_SZ:
                                break
                            magic, ver, op, _st, plen, nseq = struct.unpack(NV_HDR, raw)
                            body = conn.recv(plen, socket.MSG_WAITALL) if plen else b""
                            assert magic == NV_MAGIC and ver == 1
                            if op == 1:  # INIT
                                conn.sendall(struct.pack(NV_HDR, NV_MAGIC, 1, op, 0, 0, nseq))
                            elif op == 6:  # ENCODE_SLOT
                                _slot, _flags, fidx = struct.unpack("<IIQ", body)
                                if fidx == 91:
                                    # Valid worker ERR_ENCODE (4) reply -> supervisor maps ERR_RENDERER and drops session.
                                    conn.sendall(struct.pack(NV_HDR, NV_MAGIC, 1, op, 4, 0, nseq))
                                    continue
                                if fidx == 77:
                                    resp_body = struct.pack("<QIIII", fidx, len(large_bs), 1234, 3, 0) + large_bs
                                elif fidx == 79:
                                    # Deliberate 0-byte bitstream must drop session fail-closed.
                                    resp_body = struct.pack("<QIIII", fidx, 0, 100, 0, 0)
                                else:
                                    # Deliberate mismatched frame_index to prove fail-closed session drop.
                                    resp_body = struct.pack("<QIIII", fidx + 1, 4, 100, 0, 0) + b"\x00\x00\x00\x01"
                                conn.sendall(struct.pack(NV_HDR, NV_MAGIC, 1, op, 0, len(resp_body), nseq) + resp_body)
                            elif op == 7:  # UNREGISTER_SLOT
                                # Valid worker ERR_CUDA (3) reply -> supervisor maps ERR_RENDERER and drops session.
                                conn.sendall(struct.pack(NV_HDR, NV_MAGIC, 1, op, 3, 0, nseq))
                            elif op == 8:  # CLOSE_SESSION
                                close_calls[0] += 1
                                if close_calls[0] <= 3:
                                    conn.sendall(struct.pack(NV_HDR, NV_MAGIC, 1, op, 0, 0, nseq))
                                    break
                                # Fourth CLOSE_SESSION intentionally stalls past worker timeout.
                                time.sleep(1.2)
                                break
            finally:
                mock_done.set()
        t_mock = threading.Thread(target=run_mock_nvenc, daemon=True)
        t_mock.start()
        mc, md = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        os.set_inheritable(md.fileno(), True)
        mproc = subprocess.Popen(
            [str(exe), "--fd", str(md.fileno()), "--worker-timeout-ms", "400", "--nvenc-socket", str(mock_sock)],
            pass_fds=(md.fileno(),),
        )
        md.close()
        try:
            st, hbody = rpc(mc, OP_HELLO, 0, 1)
            assert st == OK
            if os.access("/usr/lib/libnvidia-encode.so.1", os.R_OK):
                assert struct.unpack("<IIII", hbody)[3] == 1
            st, _ = rpc(mc, OP_CLIENT_OPEN, 1, 2)
            assert st == OK
            st, _ = rpc(mc, OP_CLIENT_OPEN, 2, 200)
            assert st == OK
            nv_init_m = struct.pack("<IIIIIIII", 2048, 1024, 90, 1, 60_000_000, 80_000_000, 0, 0)
            st, _ = rpc(mc, OP_NVENC_INIT, 1, 3, nv_init_m)
            assert st == OK
            st, ebody = rpc(mc, OP_NVENC_ENCODE_SLOT, 1, 4, struct.pack("<IIQ", 0, 1, 77))
            assert st == OK and len(ebody) > 24
            fidx, total_b, chunk_b, enc_us, pic_ty = struct.unpack_from("<QIIII", ebody, 0)
            assert fidx == 77 and total_b == len(large_bs) and chunk_b == 1048576 - 24
            assert enc_us == 1234 and pic_ty == 3 and len(ebody) == 24 + chunk_b
            assembled = bytearray(ebody[24:])
            st, tail = rpc(mc, OP_NVENC_READ_CHUNK, 1, 5, struct.pack("<QII", 77, chunk_b, 1048576))
            assert st == OK and len(tail) == len(large_bs) - chunk_b
            assembled.extend(tail)
            assert bytes(assembled) == large_bs, "chunked bitstream reassembly mismatch"
            # Bad frame_index / offset / max_len=0 must fail closed.
            st, _ = rpc(mc, OP_NVENC_READ_CHUNK, 1, 6, struct.pack("<QII", 78, chunk_b, 4096))
            assert st == ERR_INVALID
            st, _ = rpc(mc, OP_NVENC_READ_CHUNK, 1, 7, struct.pack("<QII", 77, len(large_bs), 4096))
            assert st == ERR_INVALID
            st, _ = rpc(mc, OP_NVENC_READ_CHUNK, 1, 8, struct.pack("<QII", 77, 0, 0))
            assert st == ERR_INVALID
            # 0-byte bitstream from worker must drop session fail-closed.
            st, _ = rpc(mc, OP_NVENC_ENCODE_SLOT, 1, 9, struct.pack("<IIQ", 0, 0, 79))
            assert st == ERR_RENDERER
            st, _ = rpc(mc, OP_NVENC_READ_CHUNK, 1, 10, struct.pack("<QII", 77, 0, 4096))
            assert st == ERR_INVALID
            # Re-init and verify mismatched frame_index from worker also drops session fail-closed.
            st, _ = rpc(mc, OP_NVENC_INIT, 1, 11, nv_init_m)
            assert st == OK
            st, _ = rpc(mc, OP_NVENC_ENCODE_SLOT, 1, 12, struct.pack("<IIQ", 0, 0, 88))
            assert st == ERR_RENDERER
            # Valid worker ERR_ENCODE (4) must map to ERR_RENDERER and drop supervisor ownership so
            # the SAME alive client immediately recovers with OP_NVENC_INIT (never ERR_DUPLICATE).
            st, _ = rpc(mc, OP_NVENC_INIT, 1, 13, nv_init_m)
            assert st == OK
            st, _ = rpc(mc, OP_NVENC_ENCODE_SLOT, 1, 14, struct.pack("<IIQ", 0, 0, 91))
            assert st == ERR_RENDERER and close_calls[0] == 1
            st, _ = rpc(mc, OP_NVENC_INIT, 1, 15, nv_init_m)
            assert st == OK, f"same alive guest wedged after ERR_ENCODE: {st}"
            # Valid worker ERR_CUDA (3) on UNBIND must also drop supervisor ownership so a SIBLING
            # guest immediately acquires NVENC (never ERR_CAPACITY).
            st, _ = rpc(mc, OP_NVENC_UNBIND_SLOT, 1, 16, struct.pack("<II", 0, 0))
            assert st == ERR_RENDERER and close_calls[0] == 2
            st, _ = rpc(mc, OP_NVENC_INIT, 2, 17, nv_init_m)
            assert st == OK, f"sibling guest wedged after ERR_CUDA: {st}"
            # Confirmed OP_NVENC_SHUTDOWN uses CRANOS_NVENC_OP_CLOSE_SESSION and keeps worker alive.
            st, _ = rpc(mc, OP_NVENC_SHUTDOWN, 2, 18)
            assert st == OK and close_calls[0] == 3
            # Stalled worker on OP_CLOSE_SESSION must cause OP_NVENC_SHUTDOWN -> ERR_RENDERER (never OK).
            st, _ = rpc(mc, OP_NVENC_INIT, 1, 19, nv_init_m)
            assert st == OK
            t_sd = time.monotonic()
            st, _ = rpc(mc, OP_NVENC_SHUTDOWN, 1, 20)
            sd_elapsed = time.monotonic() - t_sd
            assert st == ERR_RENDERER and sd_elapsed < 2.0, (
                f"stalled shutdown must fail with ERR_RENDERER, got {st} in {sd_elapsed:.2f}s"
            )
            # Both renderer slots have closed. A dropped socket after a timeout
            # still cannot prove the encoder released its imported buffers.
            assert rpc(mc, OP_CLIENT_CLOSE, 1, 21)[0] == OK
            assert rpc(mc, OP_CLIENT_CLOSE, 2, 22)[0] == OK
            started = time.monotonic()
            assert rpc(mc, OP_RENDERER_DRAIN, 0, 23) == (ERR_RENDERER, b"")
            assert time.monotonic() - started < 1.0
            print("NVENC CHUNKED FRAME, ERR RECOVERY & SHUTDOWN FENCE: 1100 KiB reassembly + ERR_ENCODE/ERR_CUDA owner drop + confirmed/stalled shutdown verified")
        finally:
            mc.close()
            mproc.wait(timeout=10)
            assert mproc.returncode == 0
            mock_done.wait(timeout=5)
            mock_srv.close()

        s_client, s_daemon = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        os.set_inheritable(s_daemon.fileno(), True)
        svc_cmd = [str(exe), "--fd", str(s_daemon.fileno()), "--worker-timeout-ms", "500"]
        snapshot = Path(td) / "displays.bin"
        snapshot.write_bytes(display_fixture(Path(td)))
        svc_cmd.extend(["--display-inventory", str(snapshot)])
        if nvenc_proc is not None:
            svc_cmd.extend(["--nvenc-socket", str(nvenc_sock)])
        proc = subprocess.Popen(svc_cmd, pass_fds=(s_daemon.fileno(),))
        s_daemon.close()

        seq = 1
        try:
            # 1. HELLO probe
            st, body = rpc(s_client, OP_HELLO, 0, seq)
            seq += 1
            assert st == OK and len(body) == 16
            max_clients, cap_ver, cap_size, nvenc = struct.unpack("<IIII", body)
            print(f"HELLO: max_clients={max_clients} venus_ver={cap_ver} venus_size={cap_size} nvenc={nvenc}")
            assert max_clients == 8 and cap_size > 0

            st, extended = rpc(s_client, OP_HELLO, 0, seq, b"DSP1")
            seq += 1
            assert st == OK and extended[:16] == body and extended[16:] == snapshot.read_bytes()
            st, legacy = rpc(s_client, OP_HELLO, 0, seq, b"DSP2")
            seq += 1
            assert st == OK and legacy == body
            print("PASS negotiated display inventory and legacy HELLO")

            # 1b. On-demand NVML GPU telemetry: reject invalid arguments, accept OK (48 B) or ERR_UNSUPPORTED.
            for gen, req_seq, payload in ((10, seq, b""), (0, seq + 1, b"x"), (0, 0, b"")):
                assert rpc(s_client, OP_GPU_TELEMETRY, gen, req_seq, payload) == (ERR_INVALID, b"")
            seq += 2
            for _ in range(2):
                st, tbody = rpc(s_client, OP_GPU_TELEMETRY, 0, seq)
                seq += 1
                if st == OK:
                    assert len(tbody) == 48, f"unexpected telemetry payload length {len(tbody)}"
                    flags, pstate, power_mw, temp_c, g_util, m_util, v_used, v_free, v_tot = (
                        struct.unpack("<IIIIIIQQQ", tbody)
                    )
                    assert flags != 0 and (flags & ~0x1F) == 0, f"bad telemetry flags {flags:#x}"
                    if flags & 1:
                        assert pstate <= 15, f"pstate out of range: {pstate}"
                    if flags & 4:
                        assert temp_c <= 255, f"temp_c out of range: {temp_c}"
                    if flags & 8:
                        assert v_tot > 0, f"vram_total_bytes must be > 0: {v_tot}"
                    if flags & 16:
                        assert g_util <= 100 and m_util <= 100, f"util out of range: {(g_util, m_util)}"
                else:
                    assert st == ERR_UNSUPPORTED and tbody == b"", (
                        f"unexpected telemetry status={st} len={len(tbody)}"
                    )
            print(f"PASS on-demand GPU telemetry probe (status={st})")

            # 2. Open two parallel isolated clients (Chrome=10, BeatSaber=20)
            st, body = rpc(s_client, OP_CLIENT_OPEN, 10, seq)
            seq += 1
            assert st == OK
            pid_a, ver_a, sz_a, flags = struct.unpack("<IIII", body)
            assert flags & CLIENT_FLAG_RENDERER_DRAIN

            st, body = rpc(s_client, OP_CLIENT_OPEN, 20, seq)
            seq += 1
            assert st == OK
            pid_b, ver_b, sz_b, _ = struct.unpack("<IIII", body)
            assert pid_a != pid_b and sz_a == cap_size and sz_b == cap_size
            for gen, payload, expected in ((10, b"", ERR_INVALID), (0, b"x", ERR_INVALID),
                                           (0, b"", ERR_RENDERER)):
                assert rpc(s_client, OP_RENDERER_DRAIN, gen, seq, payload) == (expected, b"")
                seq += 1
            print(f"OPENED isolated workers: client10_pid={pid_a} client20_pid={pid_b}")

            # Reject stale/non-monotonic client_generation reuse
            st, _ = rpc(s_client, OP_CLIENT_OPEN, 10, seq)
            seq += 1
            assert st == ERR_DUPLICATE

            # 3. Query Venus capset 4 and create Venus contexts on BOTH clients
            for gen, name in ((10, b"chrome-venus"), (20, b"beatsaber-venus")):
                st, caps = rpc(s_client, OP_GET_CAPSET, gen, seq, struct.pack("<II", CAPSET_VENUS, 0))
                seq += 1
                assert st == OK and len(caps) == cap_size
                wire_ver, vk_ver = struct.unpack_from("<II", caps, 0)
                print(f"CLIENT {gen} Venus capset: wire_format_ver={wire_ver} vk_xml_ver={vk_ver:#x}")
                assert wire_ver >= 1

                ctx_req = struct.pack("<IIII", 1, CAPSET_VENUS, len(name), 0) + name
                st, _ = rpc(s_client, OP_CTX_CREATE, gen, seq, ctx_req)
                seq += 1
                assert st == OK

            # 3b. Verify failed CREATE_BLOB (blob_id=0 without USE_MAPPABLE) does not leak res_handle,
            # and verify CREATE_BLOB -> UNREF -> handle reuse cleanly succeeds on the same res_handle:
            bad_nonmap = struct.pack("<IIIIQQ", 11, 1, BLOB_MEM_HOST3D, 0, 0, 4096)
            st, _ = rpc(s_client, OP_CREATE_BLOB, 10, seq, bad_nonmap)
            seq += 1
            assert st == ERR_RENDERER, f"expected ERR_RENDERER for unmappable blob_id=0, got {st}"
            reusable_req = struct.pack("<IIIIQQ", 11, 1, BLOB_MEM_HOST3D, BLOB_FLAG_USE_MAPPABLE, 0, 4096)
            st, _ = rpc(s_client, OP_CREATE_BLOB, 10, seq, reusable_req)
            seq += 1
            assert st == OK, f"CREATE_BLOB on handle 11 after failed create failed: {st}"
            st, _ = rpc(s_client, OP_UNREF_RESOURCE, 10, seq, struct.pack("<I", 11))
            seq += 1
            assert st == OK, f"UNREF on handle 11 failed: {st}"
            st, _ = rpc(s_client, OP_CREATE_BLOB, 10, seq, reusable_req)
            seq += 1
            assert st == OK, f"reused handle 11 CREATE_BLOB failed: {st}"
            creation = seq - 1
            # The old allocation must fail before export. The current shmem
            # allocation reaches export but cannot serve as a DMA-BUF image.
            for gen, tag, expected in [(10, creation - 2, ERR_INVALID),
                                       (20, creation, ERR_INVALID),
                                       (10, creation, ERR_UNSUPPORTED)]:
                copy = struct.pack("<IIIIQ", 11, 16, 16, 64, tag)
                st, _ = rpc(s_client, OP_DISPLAY_COPY, gen, seq, copy)
                seq += 1
                assert st == expected, (gen, tag, st)
            st, _ = rpc(s_client, OP_UNREF_RESOURCE, 10, seq, struct.pack("<I", 11))
            seq += 1
            assert st == OK

            # 3c. Pin a real Venus host-visible blob (blob_id=0 shmem) on Client 10 via SCM_RIGHTS:
            # verify supervisor holds its own mmap+fd even AFTER Client 10's worker is SIGKILLed
            # and closed, releasing the fd ONLY upon OP_CONFIRM_REVOCATION!
            fds_before_pin = len(os.listdir(f"/proc/{proc.pid}/fd"))
            blob_req = struct.pack("<IIIIQQ", 10, 1, BLOB_MEM_HOST3D, BLOB_FLAG_USE_MAPPABLE, 0, 65536)
            st, _ = rpc(s_client, OP_CREATE_BLOB, 10, seq, blob_req)
            seq += 1
            assert st == OK
            st, _ = rpc(s_client, OP_CTX_ATTACH_RESOURCE, 10, seq, struct.pack("<II", 1, 10))
            seq += 1
            assert st == OK
            # Empty fenced ring-kick submit (ndw == 0) used by Mesa Venus.
            st, _ = rpc(s_client, OP_SUBMIT_CMD, 10, seq, struct.pack("<II", 1, 0))
            seq += 1
            assert st == OK
            st, mbody = rpc(s_client, OP_MAP_BLOB, 10, seq, struct.pack("<IIQ", 10, 0, 1001))
            seq += 1
            assert st == OK and len(mbody) >= 16
            mapped_sz, map_info, _ = struct.unpack_from("<QII", mbody, 0)
            assert mapped_sz == 65536 and (map_info & 0x0F) == 1
            fds_after_pin = len(os.listdir(f"/proc/{proc.pid}/fd"))
            assert fds_after_pin == fds_before_pin + 1, (
                f"expected supervisor to hold pinned fd ({fds_before_pin} -> {fds_after_pin})"
            )

            # 3c. Exercise NVENC session ownership, non-opaque rejection, zero FD leaks, and
            # automatic release on owning client worker SIGKILL!
            if nvenc_proc is not None:
                nv_init = struct.pack("<IIIIIIII", 2048, 1024, 90, 1, 60_000_000, 80_000_000, 0, 0)
                st, _ = rpc(s_client, OP_NVENC_INIT, 10, seq, nv_init)
                seq += 1
                assert st == OK, f"client 10 NVENC_INIT failed: {st}"
                # Each live generation can acquire one independent encoder.
                st, _ = rpc(s_client, OP_NVENC_INIT, 10, seq, nv_init)
                seq += 1
                assert st == ERR_DUPLICATE
                st, _ = rpc(s_client, OP_NVENC_INIT, 20, seq, nv_init)
                seq += 1
                assert st == OK, f"concurrent client 20 init failed: {st}"
                st, _ = rpc(s_client, OP_NVENC_ENCODE_SLOT, 20, seq, struct.pack("<IIQ", 0, 1, 0))
                seq += 1
                assert st == ERR_INVALID
                # Reject SHM blob (non-opaque) and missing resource without leaking FDs.
                fds_pre_bind = len(os.listdir(f"/proc/{proc.pid}/fd"))
                st, _ = rpc(s_client, OP_NVENC_BIND_RESOURCE, 10, seq, struct.pack("<IIIIQQ", 10, 0, 0, 0, 65536, 0))
                seq += 1
                assert st == ERR_UNSUPPORTED, f"expected ERR_UNSUPPORTED for SHM blob, got {st}"
                st, _ = rpc(s_client, OP_NVENC_BIND_RESOURCE, 10, seq, struct.pack("<IIIIQQ", 999, 0, 0, 0, 65536, 0))
                seq += 1
                assert st == ERR_RENDERER, f"expected ERR_RENDERER for missing resource, got {st}"
                # Missing-resource ERR_RENDERER must drop supervisor session so alive client 10 can
                # re-init cleanly without ERR_DUPLICATE (matching host NvencBridge drop semantics).
                st, _ = rpc(s_client, OP_NVENC_INIT, 10, seq, nv_init)
                seq += 1
                assert st == OK, f"expected client 10 recovery after bind ERR_RENDERER, got {st}"
                st, _ = rpc(s_client, OP_NVENC_ENCODE_SLOT, 10, seq, struct.pack("<IIQ", 0, 1, 0))
                seq += 1
                assert st == ERR_INVALID, f"expected ERR_INVALID for unbound slot, got {st}"
                st, _ = rpc(s_client, OP_NVENC_READ_CHUNK, 10, seq, struct.pack("<QII", 0, 0, 4096))
                seq += 1
                assert st == ERR_INVALID, f"expected ERR_INVALID with no cached chunk, got {st}"
                st, _ = rpc(s_client, OP_NVENC_READ_CHUNK, 20, seq, struct.pack("<QII", 0, 0, 4096))
                seq += 1
                assert st == ERR_INVALID, f"expected ERR_INVALID for sibling with an empty chunk cache, got {st}"
                fds_post_bind = len(os.listdir(f"/proc/{proc.pid}/fd"))
                assert fds_post_bind == fds_pre_bind, f"FD leak on failed NVENC bind: {fds_pre_bind}->{fds_post_bind}"
                print("NVENC PROXY OWNERSHIP: independent encoders + non-opaque rejection + zero FD leak verified")

            # 4. Simulate fatal worker crash on Client 10 (Chrome): SIGKILL its worker PID
            os.kill(pid_a, signal.SIGKILL)
            time.sleep(0.05)

            st, _ = rpc(s_client, OP_PING_WORKER, 10, seq)
            seq += 1
            assert st == ERR_WORKER_DEAD, f"expected ERR_WORKER_DEAD for crashed client 10, got {st}"
            print("CRASH ISOLATION: dead client 10 returned ERR_WORKER_DEAD")

            # 5. Sibling Client 20 (Beat Saber) must stay 100% alive and operational
            st, _ = rpc(s_client, OP_PING_WORKER, 20, seq)
            seq += 1
            assert st == OK
            st, _ = rpc(s_client, OP_CREATE_FENCE, 20, seq, struct.pack("<IIIIQ", 1, 0, 0, 0, 77))
            seq += 1
            assert st == OK
            st, _ = rpc(s_client, OP_CTX_DESTROY, 20, seq, struct.pack("<I", 1))
            seq += 1
            assert st == OK
            if nvenc_proc is not None:
                # Client 10's crash must leave client 20's existing encoder alive.
                nv_init = struct.pack("<IIIIIIII", 2048, 1024, 90, 1, 60_000_000, 80_000_000, 0, 0)
                st, _ = rpc(s_client, OP_NVENC_INIT, 20, seq, nv_init)
                seq += 1
                assert st == ERR_DUPLICATE, f"client 20 lost its encoder on sibling crash: {st}"
                st, _ = rpc(s_client, OP_NVENC_UNBIND_SLOT, 20, seq, struct.pack("<II", 0, 0))
                seq += 1
                assert st == OK
                st, _ = rpc(s_client, OP_NVENC_SHUTDOWN, 20, seq)
                seq += 1
                assert st == OK
                assert nvenc_proc.poll() is None, "OP_NVENC_SHUTDOWN must keep nvenc worker daemon alive"
                # Stalled real NVENC worker during OP_NVENC_SHUTDOWN must fail with ERR_RENDERER (not OK).
                st, _ = rpc(s_client, OP_NVENC_INIT, 20, seq, nv_init)
                seq += 1
                assert st == OK
                os.killpg(nvenc_proc.pid, signal.SIGSTOP)
                t0 = time.monotonic()
                st, _ = rpc(s_client, OP_NVENC_SHUTDOWN, 20, seq)
                sd_elapsed = time.monotonic() - t0
                seq += 1
                os.killpg(nvenc_proc.pid, signal.SIGCONT)
                assert st == ERR_RENDERER and sd_elapsed < 2.5, (
                    f"expected bounded ERR_RENDERER on stalled nvenc shutdown, got {st} in {sd_elapsed:.2f}s"
                )
                # Hung NVENC worker must also time out boundedly on OP_NVENC_INIT without wedging Venus clients.
                os.killpg(nvenc_proc.pid, signal.SIGSTOP)
                t0 = time.monotonic()
                st, _ = rpc(s_client, OP_NVENC_INIT, 20, seq, nv_init)
                nv_elapsed = time.monotonic() - t0
                seq += 1
                os.killpg(nvenc_proc.pid, signal.SIGCONT)
                assert st == ERR_RENDERER and nv_elapsed < 2.5, (
                    f"expected bounded ERR_RENDERER on hung nvenc worker, got {st} in {nv_elapsed:.2f}s"
                )
                print(f"NVENC CRASH & HANG RECOVERY: takeover OK; stalled shutdown={sd_elapsed:.2f}s hung init={nv_elapsed:.2f}s")
            print("SIBLING SURVIVAL: client 20 remained healthy across client 10 SIGKILL")

            # 6. Close crashed Client 10 — pinned backing fd MUST STILL BE HELD by supervisor until
            # OP_CONFIRM_REVOCATION(1001) arrives!
            st, _ = rpc(s_client, OP_CLIENT_CLOSE, 10, seq)
            seq += 1
            assert st == OK
            fds_after_close = len(os.listdir(f"/proc/{proc.pid}/fd"))
            assert fds_after_close >= fds_before_pin, (
                f"supervisor released pinned fd before OP_CONFIRM_REVOCATION ({fds_after_close} < {fds_before_pin})"
            )
            st, _ = rpc(s_client, OP_CONFIRM_REVOCATION, 10, seq, struct.pack("<Q", 1001))
            seq += 1
            assert st == OK
            fds_after_confirm = len(os.listdir(f"/proc/{proc.pid}/fd"))
            assert fds_after_confirm == fds_after_close - 1, (
                f"expected pinned fd release on OP_CONFIRM_REVOCATION ({fds_after_close} -> {fds_after_confirm})"
            )
            # Duplicate revocation ack fails closed.
            st, _ = rpc(s_client, OP_CONFIRM_REVOCATION, 10, seq, struct.pack("<Q", 1001))
            seq += 1
            assert st == ERR_INVALID
            print("SUPERVISOR PINNING: SCM_RIGHTS backing survived worker SIGKILL+CLOSE and released ONLY on OP_CONFIRM_REVOCATION")

            st, _ = rpc(s_client, OP_PING_WORKER, 10, seq)
            seq += 1
            assert st == ERR_UNKNOWN_CLIENT

            st, body = rpc(s_client, OP_CLIENT_OPEN, 30, seq)
            seq += 1
            assert st == OK
            pid_c = struct.unpack("<IIII", body)[0]
            assert pid_c not in (pid_a, pid_b)
            print(f"RECOVERY: fresh client 30 opened cleanly on pid={pid_c}")

            # 7. Simulate a wedged/hung worker on Client 30 (SIGSTOP): supervisor must kill it
            # after timeout and return ERR_WORKER_DEAD while sibling Client 20 stays healthy.
            os.kill(pid_c, signal.SIGSTOP)
            t0 = time.monotonic()
            st, _ = rpc(s_client, OP_PING_WORKER, 30, seq)
            elapsed = time.monotonic() - t0
            seq += 1
            assert st == ERR_WORKER_DEAD and elapsed < 2.5, (
                f"expected ERR_WORKER_DEAD within 2.5s for hung client 30, got {st} in {elapsed:.2f}s"
            )
            st, _ = rpc(s_client, OP_PING_WORKER, 20, seq)
            seq += 1
            assert st == OK
            print(f"HANG ISOLATION: hung client 30 reaped in {elapsed:.2f}s; client 20 stayed healthy")

            # 8. Simulate a non-reading worker that fills the supervisor->worker send buffer:
            # send a max-sized 1 MiB SUBMIT_CMD frame to a SIGSTOPped worker and verify the
            # single monotonic deadline aborts the blocked write and leaves sibling Client 20 usable.
            st, body = rpc(s_client, OP_CLIENT_OPEN, 40, seq)
            seq += 1
            assert st == OK
            pid_d = struct.unpack("<IIII", body)[0]
            os.kill(pid_d, signal.SIGSTOP)
            big_ndw = (1024 * 1024 - 8) // 4
            big_submit = struct.pack("<II", 1, big_ndw) + (b"\x00" * (big_ndw * 4))
            t0 = time.monotonic()
            st, _ = rpc(s_client, OP_SUBMIT_CMD, 40, seq, big_submit)
            elapsed = time.monotonic() - t0
            seq += 1
            assert st == ERR_WORKER_DEAD and elapsed < 2.5, (
                f"expected write-timeout ERR_WORKER_DEAD within 2.5s, got {st} in {elapsed:.2f}s"
            )
            st, caps20 = rpc(s_client, OP_GET_CAPSET, 20, seq, struct.pack("<II", CAPSET_VENUS, 0))
            seq += 1
            assert st == OK and len(caps20) == cap_size
            print(f"NON-READING WORKER ISOLATION: 1 MiB blocked write timed out in {elapsed:.2f}s; client 20 still serves Venus capset")

            # Keep one pin past the last close. A drain request must not free it.
            context = struct.pack("<IIII", 1, CAPSET_VENUS, 5, 0) + b"drain"
            assert rpc(s_client, OP_CTX_CREATE, 20, seq, context)[0] == OK
            seq += 1
            assert rpc(s_client, OP_CREATE_BLOB, 20, seq, blob_req)[0] == OK
            seq += 1
            assert rpc(s_client, OP_CTX_ATTACH_RESOURCE, 20, seq, struct.pack("<II", 1, 10))[0] == OK
            seq += 1
            assert rpc(s_client, OP_MAP_BLOB, 20, seq, struct.pack("<IIQ", 10, 0, 2002))[0] == OK
            seq += 1
            if nvenc_proc is not None:
                # Asynchronous owner close leaves no explicit NVENC_SHUTDOWN.
                assert rpc(s_client, OP_NVENC_INIT, 20, seq, nv_init)[0] == OK
                seq += 1
            for gen in (20, 30, 40):
                st, _ = rpc(s_client, OP_CLIENT_CLOSE, gen, seq)
                seq += 1
                assert st == OK
            assert rpc(s_client, OP_RENDERER_DRAIN, 0, seq) == (ERR_RENDERER, b"")
            seq += 1
            assert rpc(s_client, OP_CONFIRM_REVOCATION, 20, seq, struct.pack("<Q", 2002))[0] == OK
            seq += 1
            assert rpc(s_client, OP_RENDERER_DRAIN, 0, seq) == (OK, b"")
            s_client.settimeout(2)
            assert s_client.recv(1) == b""
            print("RENDERER DRAIN: rejected live clients and held pin, confirmed final release")
        finally:
            s_client.close()
            proc.wait(timeout=10)
            assert proc.returncode == 0, f"supervisor exited with {proc.returncode}"
            if nvenc_proc is not None:
                nvenc_proc.terminate()
                nvenc_proc.wait(timeout=5)
                assert nvenc_proc.returncode == 0, f"nvenc worker exited with {nvenc_proc.returncode}"

        # 9. Verify `--device <tty>` configures raw binary mode (no ECHO/ICANON/ISIG/ONLCR),
        #    flushes stale pre-open input, proactively emits initial OP_HELLO (seq=0), and
        #    round-trips frames containing 0x03 (^C), 0x0A (\n), 0x0D (\r), and 0x11/0x13
        #    (XON/XOFF) without corruption. Keep canonical/ISIG/IXON/OPOST enabled on the PTY
        #    before launch so this test fails if the daemon omits cfmakeraw() or tcflush().
        master_fd, slave_fd = pty.openpty()
        slave_name = os.ttyname(slave_fd)
        s_attr = termios.tcgetattr(slave_fd)
        s_attr[0] |= termios.IXON | termios.ICRNL
        s_attr[1] |= termios.OPOST | termios.ONLCR
        s_attr[3] = (s_attr[3] | termios.ICANON | termios.ISIG) & ~termios.ECHO
        termios.tcsetattr(slave_fd, termios.TCSANOW, s_attr)
        os.write(master_fd, b"stale-pre-open-line\n")
        tty_proc = subprocess.Popen([str(exe), "--device", slave_name, "--display-inventory", str(snapshot)])
        slave_open = True
        try:
            def read_fd_exact(fd: int, n: int, timeout_s: float = 5.0) -> bytes:
                buf = bytearray()
                deadline = time.monotonic() + timeout_s
                while len(buf) < n:
                    rem = deadline - time.monotonic()
                    assert rem > 0, f"timed out reading {n} bytes from PTY (got {len(buf)})"
                    r, _, _ = select.select([fd], [], [], rem)
                    assert r, "PTY select timed out"
                    chunk = os.read(fd, n - len(buf))
                    assert chunk, "PTY EOF"
                    buf.extend(chunk)
                return bytes(buf)

            raw_hdr = read_fd_exact(master_fd, HDR_SIZE)
            os.close(slave_fd)
            slave_open = False
            magic, ver, op, st, plen, gen, rsv, seq_rx = struct.unpack(HDR_FMT, raw_hdr)
            assert (magic, ver, op, st, gen, rsv, seq_rx) == (MAGIC, VERSION, OP_HELLO, OK, 0, 0, 0), (
                f"unexpected initial PTY HELLO header: {(magic, ver, op, st, plen, gen, rsv, seq_rx)}"
            )
            assert plen == 16, f"unexpected initial PTY HELLO payload_len={plen}"
            h_body = read_fd_exact(master_fd, plen)
            max_c, v_ver, v_sz, _ = struct.unpack("<IIII", h_body)
            assert (max_c, v_ver, v_sz) == (max_clients, cap_ver, cap_size), (
                f"PTY HELLO differs from the socket: {(max_c, v_ver, v_sz)}"
            )

            tricky_seq = 0x13110D0A03030A0D
            req_frame = struct.pack(HDR_FMT, MAGIC, VERSION, OP_HELLO, 0, 0, 0, 0, tricky_seq)
            os.write(master_fd, req_frame)
            raw_hdr2 = read_fd_exact(master_fd, HDR_SIZE)
            magic2, ver2, op2, st2, plen2, gen2, rsv2, seq_rx2 = struct.unpack(HDR_FMT, raw_hdr2)
            assert (magic2, ver2, op2, st2, gen2, rsv2, seq_rx2) == (
                MAGIC, VERSION, OP_HELLO, OK, 0, 0, tricky_seq
            ), f"PTY binary frame corrupted: {(magic2, ver2, op2, st2, plen2, gen2, rsv2, seq_rx2)}"
            assert plen2 == 16, f"unexpected reply PTY HELLO payload_len={plen2}"
            _ = read_fd_exact(master_fd, plen2)
            print("PTY RAW TTY HANDSHAKE: unsolicited OP_HELLO + binary 0x03/0x0A/0x0D/0x11/0x13 verified")
        finally:
            if slave_open:
                os.close(slave_fd)
            os.close(master_fd)
            tty_proc.wait(timeout=5)
            assert tty_proc.returncode == 0, f"PTY daemon exited with {tty_proc.returncode}"

        # 10. Verify OP_NVENC_ENCODE_SLOT runs asynchronously inside host_readable() so Venus
        #     commands for both owning and sibling clients never stall behind a slow encode,
        #     and mid-encode OP_NVENC_SHUTDOWN tears down cleanly without framing desync.
        nv_magic = 0x434E5645
        nv_hdr_fmt = "<IHHIIQ"
        nv_hdr_size = struct.calcsize(nv_hdr_fmt)
        nv_op_init = 1
        nv_op_encode_slot = 6
        nv_op_close_session = 8
        mock_sock_path = Path(td) / "mock_nvenc.sock"
        mock_srv = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        mock_srv.bind(str(mock_sock_path))
        mock_srv.listen(4)
        mock_srv.settimeout(0.2)
        mock_stop = threading.Event()
        mock_close_count = [0]

        def run_mock_nvenc():
            while not mock_stop.is_set():
                try:
                    conn, _ = mock_srv.accept()
                except socket.timeout:
                    continue
                except OSError:
                    break
                with conn:
                    conn.settimeout(2.0)
                    while not mock_stop.is_set():
                        try:
                            rh = recv_exact(conn, nv_hdr_size)
                        except (RuntimeError, OSError):
                            break
                        magic, ver, op, _st, plen, nseq = struct.unpack(nv_hdr_fmt, rh)
                        assert magic == nv_magic and ver == 1
                        body = recv_exact(conn, plen) if plen else b""
                        if op == nv_op_init:
                            conn.sendall(struct.pack(nv_hdr_fmt, nv_magic, 1, op, 0, 0, nseq))
                        elif op in (nv_op_close_session, 12):  # CLOSE_SESSION or DRAIN
                            mock_close_count[0] += 1
                            conn.sendall(struct.pack(nv_hdr_fmt, nv_magic, 1, op, 0, 0, nseq))
                        elif op == nv_op_encode_slot:
                            _slot_id, _flags, fidx = struct.unpack("<IIQ", body)
                            time.sleep(0.25 if fidx == 7 else 0.12)
                            bs = b"\x00\x00\x00\x01\x26\x01\xde\xad"
                            payload = struct.pack("<QIIII", fidx, len(bs), 3123, 3, 0) + bs
                            try:
                                conn.sendall(
                                    struct.pack(nv_hdr_fmt, nv_magic, 1, op, 0, len(payload), nseq)
                                    + payload
                                )
                            except OSError:
                                break

        mock_thread = threading.Thread(target=run_mock_nvenc, daemon=True)
        mock_thread.start()
        a_client, a_daemon = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        os.set_inheritable(a_daemon.fileno(), True)
        a_proc = subprocess.Popen(
            [str(exe), "--fd", str(a_daemon.fileno()), "--nvenc-socket", str(mock_sock_path)],
            pass_fds=(a_daemon.fileno(),),
        )
        a_daemon.close()
        try:
            a_client.settimeout(5.0)
            st, _ = rpc(a_client, OP_CLIENT_OPEN, 10, 1)
            assert st == OK
            st, _ = rpc(a_client, OP_CLIENT_OPEN, 20, 2)
            assert st == OK
            nv_init = struct.pack("<IIIIIIII", 1920, 1080, 120, 1, 80_000_000, 100_000_000, 0, 0)
            st, _ = rpc(a_client, OP_NVENC_INIT, 10, 3, nv_init)
            assert st == OK

            # Submit slow 250 ms encode without waiting for its reply yet.
            enc_req = struct.pack("<IIQ", 0, 1, 7)
            a_client.sendall(
                struct.pack(HDR_FMT, MAGIC, VERSION, OP_NVENC_ENCODE_SLOT, 0, len(enc_req), 10, 0, 100)
                + enc_req
            )
            t0 = time.monotonic()
            st_sib, _ = rpc(a_client, OP_PING_WORKER, 20, 101)
            st_own, _ = rpc(a_client, OP_GET_CAPSET, 10, 102, struct.pack("<II", CAPSET_VENUS, 0))
            st_dup, _ = rpc(a_client, OP_NVENC_ENCODE_SLOT, 10, 103, struct.pack("<IIQ", 0, 0, 8))
            overlap_s = time.monotonic() - t0
            assert st_sib == OK and st_own == OK and st_dup == ERR_INVALID
            assert overlap_s < 0.12, f"Venus RPCs stalled behind in-flight NVENC encode ({overlap_s:.3f}s)"

            # Now receive the delayed async ENCODE_SLOT reply (seq=100).
            rhdr = recv_exact(a_client, HDR_SIZE)
            magic, ver, rop, st_enc, plen, rgen, _, rseq = struct.unpack(HDR_FMT, rhdr)
            body = recv_exact(a_client, plen) if plen else b""
            assert (magic, ver, rop, st_enc, rgen, rseq) == (
                MAGIC, VERSION, OP_NVENC_ENCODE_SLOT, OK, 10, 100
            )
            fidx, total_b, chunk_b, enc_us, pic_t = struct.unpack("<QIIII", body[:24])
            assert (fidx, total_b, chunk_b, enc_us, pic_t) == (7, 8, 8, 3123, 3)
            assert body[24:] == b"\x00\x00\x00\x01\x26\x01\xde\xad"

            # Mid-encode shutdown must discard the late frame and fence the same connection.
            enc_req2 = struct.pack("<IIQ", 0, 0, 8)
            a_client.sendall(
                struct.pack(HDR_FMT, MAGIC, VERSION, OP_NVENC_ENCODE_SLOT, 0, len(enc_req2), 10, 0, 104)
                + enc_req2
            )
            st_sd, _ = rpc(a_client, OP_NVENC_SHUTDOWN, 10, 105)
            assert st_sd == OK and mock_close_count[0] >= 1

            assert rpc(a_client, OP_CLIENT_CLOSE, 10, 106)[0] == OK
            assert rpc(a_client, OP_CLIENT_CLOSE, 20, 107)[0] == OK
            assert rpc(a_client, OP_RENDERER_DRAIN, 0, 108) == (OK, b"")
            print(f"ASYNC NVENC PIPELINE: sibling+owner Venus RPCs completed in {overlap_s * 1000:.1f}ms during 250ms encode; mid-encode shutdown confirmed")
        finally:
            a_client.close()
            a_proc.wait(timeout=10)
            assert a_proc.returncode == 0, f"async nvenc daemon exited with {a_proc.returncode}"
            mock_stop.set()
            mock_srv.close()
            mock_thread.join(timeout=2)

    print("PASS cranos_gpu_service multi-client Venus isolation and crash recovery")


if __name__ == "__main__":
    main()
