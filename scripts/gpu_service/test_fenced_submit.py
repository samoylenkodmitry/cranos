#!/usr/bin/env python3
"""Measure Venus command submission through fence delivery on a service socket.

A ring-zero fence orders the transport. This test does not measure GPU execution.
Use the same binary for all modes or supply a previous binary with --baseline.
"""
import argparse
import select
import socket
import struct
import subprocess
import time
from statistics import median

from test_gpu_service import (
    CAPSET_VENUS, ERR_INVALID, ERR_RENDERER, HDR_FMT, HDR_SIZE, MAGIC, OK,
    OP_CLIENT_CLOSE, OP_CLIENT_OPEN, OP_CREATE_FENCE, OP_CTX_CREATE,
    OP_CTX_DESTROY, OP_SUBMIT_CMD, VERSION, recv_exact,
)

POLL, READY, SUBMIT_FENCED = 13, 27, 28
ALLOW_WAKE, FUSE, EVENT_FIRST = 2, 4, 8
# Venus vkEnumerateInstanceVersion, no reply stream, one output pointer.
COMMAND = struct.pack("<IIQ", 137, 0, 1)
SUBMIT = struct.pack("<II", 1, len(COMMAND) // 4) + COMMAND


class Client:
    def __init__(self, sock):
        self.sock = sock
        self.seq = 0
        self.observed = None
        self.events = 0
        self.polls = 0

    def send(self, op, data=b"", flags=0):
        self.seq += 1
        header = struct.pack(HDR_FMT, MAGIC, VERSION, op, flags, len(data), 1, 0, self.seq)
        self.sock.sendall(header + data)
        return self.seq

    def read(self, op, seq, expected=OK):
        while True:
            fields = struct.unpack(HDR_FMT, recv_exact(self.sock, HDR_SIZE))
            magic, ver, actual, status, length, owner, reserved, reply = fields
            assert (magic, ver, owner, reserved) == (MAGIC, VERSION, 1, 0), fields
            data = recv_exact(self.sock, length) if length else b""
            if actual == READY:
                assert status == OK and reply == 0 and data
                self.events += 1
                self.observe(data)
                if op != READY:
                    continue
            assert (actual, reply, status) == (op, seq, expected), fields
            return data

    def rpc(self, op, data=b"", flags=0, expected=OK):
        return self.read(op, self.send(op, data, flags), expected)

    def observe(self, data):
        if data:
            assert self.observed is None and data == self.expected_event, data
            self.observed = time.monotonic_ns()

    def measure(self, flags, serial):
        self.observed = None
        self.expected_event = struct.pack("<IIQ", 1, 0, serial)
        prefix = struct.pack("<IIIIQ", 1, 0, 0, 0, serial)
        if flags & FUSE:
            op, command = SUBMIT_FENCED, prefix + COMMAND
        else:
            op, command = OP_CREATE_FENCE, prefix
        start = time.monotonic_ns()
        if not flags & FUSE:
            assert self.rpc(OP_SUBMIT_CMD, SUBMIT) == b""
        request = self.send(op, command)
        # The legacy scheduler can enqueue a poll before the creation reply.
        poll = None if flags & EVENT_FIRST else self.send(POLL)
        self.observe(self.read(op, request))
        ack = time.monotonic_ns()
        if poll is not None:
            self.polls += 1
            self.observe(self.read(POLL, poll))
        deadline = start + 1_000_000
        while self.observed is None:
            assert time.monotonic_ns() - start < 2_000_000_000, "fence timeout"
            timeout = max(0, deadline - time.monotonic_ns()) / 1e9
            if select.select([self.sock], [], [], timeout)[0]:
                self.read(READY, 0)
            else:
                self.polls += 1
                deadline = time.monotonic_ns() + 1_000_000
                self.observe(self.rpc(POLL))
        return (ack - start) / 1000, (self.observed - start) / 1000


def measure(exe, flags, count, baseline):
    client, daemon = socket.socketpair()
    client.settimeout(3)
    with daemon:
        proc = subprocess.Popen([exe, "--fd", str(daemon.fileno())], pass_fds=(daemon.fileno(),))
    try:
        c = Client(client)
        result = c.rpc(OP_CLIENT_OPEN, flags=flags)
        negotiated = struct.unpack("<IIII", result)[3]
        assert negotiated & (ALLOW_WAKE | FUSE | EVENT_FIRST) == flags, negotiated
        c.rpc(OP_CTX_CREATE, struct.pack("<IIII", 1, CAPSET_VENUS, 5, 0) + b"probe")
        if not baseline:
            prefix = struct.pack("<IIIIQ", 1, 0, 0, 0, 1)
            if flags & FUSE:
                for bad in [prefix[:-1], prefix, prefix + b"x", bytes(24) + COMMAND]:
                    assert not c.rpc(SUBMIT_FENCED, bad, expected=ERR_INVALID)
                missing = struct.pack("<IIIIQ", 99, 0, 0, 0, 1)
                assert not c.rpc(SUBMIT_FENCED, missing + COMMAND, expected=ERR_RENDERER)
            else:
                assert not c.rpc(SUBMIT_FENCED, prefix + COMMAND, expected=ERR_INVALID)
        for i in range(1, 21):
            c.measure(flags, i)
        c.events = c.polls = 0
        samples = [c.measure(flags, i + 21) for i in range(count)]
        c.rpc(OP_CTX_DESTROY, struct.pack("<I", 1))
        c.rpc(OP_CLIENT_CLOSE)
        acks, times = zip(*samples)
        print(f"fused={int(bool(flags & FUSE))} event_first={int(bool(flags & EVENT_FIRST))} "
              f"n={count} events={c.events} polls={c.polls} ack_us={median(acks):.1f} "
              f"median_us={median(times):.1f} p95_us={sorted(times)[(count * 95 - 1) // 100]:.1f}",
              flush=True)
    finally:
        client.close()
        assert proc.wait(timeout=10) == 0


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("service")
    parser.add_argument("--baseline")
    parser.add_argument("--count", type=int, default=500)
    args = parser.parse_args()
    if args.count <= 0:
        parser.error("positive count required")
    measure(args.baseline or args.service, ALLOW_WAKE, args.count, bool(args.baseline))
    for mode in [FUSE, EVENT_FIRST, FUSE | EVENT_FIRST]:
        measure(args.service, ALLOW_WAKE | mode, args.count, False)
