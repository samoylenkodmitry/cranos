#!/usr/bin/env python3
"""Measure a live Venus ring-zero fence. This exercises CPU notification, not a GPU queue."""
import os
import select
import socket
import signal
from statistics import median
import struct
import subprocess
import sys
import time

from test_gpu_service import (
    CAPSET_VENUS, HDR_FMT, HDR_SIZE, MAGIC, OK, OP_CLIENT_CLOSE, OP_CLIENT_OPEN,
    OP_CREATE_FENCE, OP_CTX_CREATE, OP_CTX_DESTROY, OP_PING_WORKER, VERSION, recv_exact,
)

FENCE_READY = 27
POLL_FENCES = 13
ALLOW_WAKE = 2


def measure(exe, wake, disable_mt=False):
    client, daemon = socket.socketpair()
    client.settimeout(4)
    env = os.environ.copy()
    if disable_mt:
        env["VIRGL_DISABLE_MT"] = "1"
    with daemon:
        proc = subprocess.Popen([exe, "--fd", str(daemon.fileno())],
                                pass_fds=(daemon.fileno(),), env=env)
    seq = 0

    pushed = []

    def read(opcode, gen, number):
        header = struct.unpack(HDR_FMT, recv_exact(client, HDR_SIZE))
        magic, ver, op, status, size, owner, reserved, reply = header
        if op == FENCE_READY and opcode != FENCE_READY:
            assert wake and not pushed and owner == gen and number and reply == 0
            assert (magic, ver, status, size, reserved) == (MAGIC, VERSION, OK, 16, 0)
            payload = recv_exact(client, size)
            pushed.append((payload, time.monotonic_ns()))
            return read(opcode, gen, number)
        assert (magic, ver, op, status, owner, reserved, reply) == (
            MAGIC, VERSION, opcode, OK, gen, 0, number), header
        return recv_exact(client, size) if size else b""

    def rpc(opcode, gen, data=b"", flags=0):
        nonlocal seq
        seq += 1
        client.sendall(struct.pack(HDR_FMT, MAGIC, VERSION, opcode, flags, len(data), gen, 0, seq) + data)
        return read(opcode, gen, seq)

    try:
        timings = []
        retries = 0
        pushes = 0
        workers = {}
        for gen in (10, 20):
            opened = rpc(OP_CLIENT_OPEN, gen, flags=ALLOW_WAKE if wake else 0)
            workers[gen] = struct.unpack_from("<I", opened)[0]
            assert bool(struct.unpack("<IIII", opened)[3] & ALLOW_WAKE) == wake
            rpc(OP_CTX_CREATE, gen, struct.pack("<IIII", 1, CAPSET_VENUS, 5, 0) + b"probe")
        for i in range(100):
            gen = 10 if i % 2 else 20
            observed = None
            start = time.monotonic_ns()
            data = rpc(OP_CREATE_FENCE, gen, struct.pack("<IIIIQ", 1, 0, 0, 0, i + 1))
            if not data:
                # CranOS can poll immediately. Include that round trip in both
                # measurements, then let events interrupt each 1 ms retry.
                for attempt in range(50):
                    if attempt:
                        if select.select([client], [], [], .001)[0]:
                            data = read(FENCE_READY, gen, 0)
                            pushes += 1
                            break
                        retries += 1
                    data = rpc(POLL_FENCES, gen)
                    if pushed:
                        assert not data
                        data, observed = pushed.pop()
                        pushes += 1
                    if data:
                        break
            # A notification can wake the guest before the fallback RPC
            # returns. Drain the response but record first delivery.
            timings.append(((observed or time.monotonic_ns()) - start) / 1000)
            assert data == struct.pack("<IIQ", 1, 0, i + 1), data
        if wake and not disable_mt:
            # Hold back the safety poll once to exercise just the wake path.
            os.kill(workers[20], signal.SIGSTOP)
            try:
                assert rpc(OP_CREATE_FENCE, 10, struct.pack("<IIIIQ", 1, 0, 0, 0, 101)) == b""
                assert read(FENCE_READY, 10, 0) == struct.pack("<IIQ", 1, 0, 101)
            finally:
                os.kill(workers[20], signal.SIGCONT)
        elif not wake:
            assert not pushes
        for gen in (10, 20):
            rpc(OP_PING_WORKER, gen)
            rpc(OP_CTX_DESTROY, gen, struct.pack("<I", 1))
            rpc(OP_CLIENT_CLOSE, gen)
        print(f"wake={wake} disabled_mt={disable_mt} count={len(timings)} "
              f"events={pushes} retries={retries} median_us={median(timings):.1f} "
              f"p95_us={sorted(timings)[94]:.1f}", flush=True)
    finally:
        client.close()
        proc.wait(timeout=10)
        assert proc.returncode == 0


if __name__ == "__main__":
    measure(sys.argv[1], False)
    measure(sys.argv[1], True)
    measure(sys.argv[1], True, True)
