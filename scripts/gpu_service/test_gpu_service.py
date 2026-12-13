#!/usr/bin/env python3
"""Live multi-client isolation & worker-crash survival test for cranos_gpu_service.

Compiles cranos_gpu_service.c with -Wall -Wextra -Werror and exercises two concurrent isolated
Venus clients backed by the real host GPU (no sudo, no reboot), then SIGKILLs Client A's worker
process to prove Client B continues rendering/creating contexts undisturbed and Client A fails
closed with CRANOS_GPU_ERR_WORKER_DEAD.
"""
import os
from pathlib import Path
import signal
import socket
import struct
import subprocess
import tempfile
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


def main():
    with tempfile.TemporaryDirectory(prefix="cranos_gpu_svc_") as td:
        exe = Path(td) / "cranos_gpu_service"
        cflags = subprocess.check_output(["pkg-config", "--cflags", "virglrenderer"], text=True).split()
        libs = subprocess.check_output(["pkg-config", "--libs", "virglrenderer"], text=True).split()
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
                *libs,
            ],
            check=True,
        )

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
            nvenc_proc = subprocess.Popen([str(nvenc_exe), "--socket", str(nvenc_sock)])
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
            _, _, cap_size_hang, _ = struct.unpack("<IIII", body)
            assert cap_size_hang == 0 and elapsed < 2.0, (
                f"hung probe expected cap_size=0 within 2s, got {cap_size_hang} in {elapsed:.2f}s"
            )
            print(f"HUNG PROBE ISOLATION: bounded HELLO returned in {elapsed:.2f}s (venus_size=0)")
        finally:
            p_client.close()
            p_proc.wait(timeout=10)
            assert p_proc.returncode == 0, f"hang-probe supervisor exited with {p_proc.returncode}"

        s_client, s_daemon = socket.socketpair(socket.AF_UNIX, socket.SOCK_STREAM)
        os.set_inheritable(s_daemon.fileno(), True)
        svc_cmd = [str(exe), "--fd", str(s_daemon.fileno()), "--worker-timeout-ms", "500"]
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

            # 2. Open two parallel isolated clients (Chrome=10, BeatSaber=20)
            st, body = rpc(s_client, OP_CLIENT_OPEN, 10, seq)
            seq += 1
            assert st == OK
            pid_a, ver_a, sz_a, _ = struct.unpack("<IIII", body)

            st, body = rpc(s_client, OP_CLIENT_OPEN, 20, seq)
            seq += 1
            assert st == OK
            pid_b, ver_b, sz_b, _ = struct.unpack("<IIII", body)
            assert pid_a != pid_b and sz_a == cap_size and sz_b == cap_size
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

            # 3b. Pin a real Venus host-visible blob (blob_id=0 shmem) on Client 10 via SCM_RIGHTS:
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
                # Duplicate init by same owner fails closed; sibling client gets ERR_CAPACITY.
                st, _ = rpc(s_client, OP_NVENC_INIT, 10, seq, nv_init)
                seq += 1
                assert st == ERR_DUPLICATE
                st, _ = rpc(s_client, OP_NVENC_INIT, 20, seq, nv_init)
                seq += 1
                assert st == ERR_CAPACITY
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
                st, _ = rpc(s_client, OP_NVENC_ENCODE_SLOT, 10, seq, struct.pack("<IIQ", 0, 1, 0))
                seq += 1
                assert st == ERR_INVALID, f"expected ERR_INVALID for unbound slot, got {st}"
                st, _ = rpc(s_client, OP_NVENC_READ_CHUNK, 10, seq, struct.pack("<QII", 0, 0, 4096))
                seq += 1
                assert st == ERR_INVALID, f"expected ERR_INVALID with no cached chunk, got {st}"
                st, _ = rpc(s_client, OP_NVENC_READ_CHUNK, 20, seq, struct.pack("<QII", 0, 0, 4096))
                seq += 1
                assert st == ERR_INVALID, f"expected ERR_INVALID for non-owner chunk read, got {st}"
                fds_post_bind = len(os.listdir(f"/proc/{proc.pid}/fd"))
                assert fds_post_bind == fds_pre_bind, f"FD leak on failed NVENC bind: {fds_pre_bind}->{fds_post_bind}"
                print("NVENC PROXY OWNERSHIP: exclusive owner + non-opaque rejection + zero FD leak verified")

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
                # Client 10's SIGKILL must have automatically released NVENC so Client 20 can take it!
                nv_init = struct.pack("<IIIIIIII", 2048, 1024, 90, 1, 60_000_000, 80_000_000, 0, 0)
                st, _ = rpc(s_client, OP_NVENC_INIT, 20, seq, nv_init)
                seq += 1
                assert st == OK, f"client 20 NVENC takeover after client 10 crash failed: {st}"
                st, _ = rpc(s_client, OP_NVENC_UNBIND_SLOT, 20, seq, struct.pack("<II", 0, 0))
                seq += 1
                assert st == OK
                st, _ = rpc(s_client, OP_NVENC_SHUTDOWN, 20, seq)
                seq += 1
                assert st == OK
                # Hung NVENC worker must time out boundedly without wedging Venus clients.
                os.kill(nvenc_proc.pid, signal.SIGSTOP)
                t0 = time.monotonic()
                st, _ = rpc(s_client, OP_NVENC_INIT, 20, seq, nv_init)
                nv_elapsed = time.monotonic() - t0
                seq += 1
                os.kill(nvenc_proc.pid, signal.SIGCONT)
                assert st == ERR_RENDERER and nv_elapsed < 2.5, (
                    f"expected bounded ERR_RENDERER on hung nvenc worker, got {st} in {nv_elapsed:.2f}s"
                )
                print(f"NVENC CRASH & HANG RECOVERY: takeover OK; hung nvenc timed out in {nv_elapsed:.2f}s")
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
            # send a max-sized 256 KiB SUBMIT_CMD frame to a SIGSTOPped worker and verify the
            # single monotonic deadline aborts the blocked write and leaves sibling Client 20 usable.
            st, body = rpc(s_client, OP_CLIENT_OPEN, 40, seq)
            seq += 1
            assert st == OK
            pid_d = struct.unpack("<IIII", body)[0]
            os.kill(pid_d, signal.SIGSTOP)
            big_ndw = (256 * 1024 - 8) // 4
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
            print(f"NON-READING WORKER ISOLATION: 256 KiB blocked write timed out in {elapsed:.2f}s; client 20 still serves Venus capset")

            for gen in (20, 30, 40):
                st, _ = rpc(s_client, OP_CLIENT_CLOSE, gen, seq)
                seq += 1
                assert st == OK
        finally:
            s_client.close()
            proc.wait(timeout=10)
            assert proc.returncode == 0, f"supervisor exited with {proc.returncode}"
            if nvenc_proc is not None:
                nvenc_proc.terminate()
                nvenc_proc.wait(timeout=5)
                assert nvenc_proc.returncode == 0, f"nvenc worker exited with {nvenc_proc.returncode}"

    print("PASS cranos_gpu_service multi-client Venus isolation and crash recovery")


if __name__ == "__main__":
    main()
