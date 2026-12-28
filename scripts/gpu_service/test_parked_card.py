#!/usr/bin/env python3
"""Give a program its card again after another program has used it.

The test speaks to the service as CranOS does, and sends the Venus commands of a guest. A program
writes card memory with the card and leaves. CranOS then takes each page from its guest. A second
program writes its own card memory. The first program comes back, finds each value, and draws again.

    python3 test_parked_card.py SERVICE [--driver-files ICD.json] [--megabytes 64]
"""
import argparse
import ctypes
import mmap
import os
import socket
import struct
import subprocess
import time

from test_gpu_service import (
    BLOB_FLAG_USE_MAPPABLE, BLOB_MEM_HOST3D, CAPSET_VENUS, ERR_WORKER_DEAD, OK,
    OP_CLIENT_CLOSE, OP_CLIENT_OPEN, OP_CONFIRM_REVOCATION, OP_CREATE_BLOB, OP_CREATE_FENCE,
    OP_CTX_ATTACH_RESOURCE, OP_CTX_CREATE, OP_HELLO, OP_MAP_BLOB, OP_PING_WORKER, OP_SUBMIT_CMD, rpc,
)

OP_UNMAP_BLOB, OP_POLL_FENCES = 10, 13
DEVICE_LOCAL, HOST_VISIBLE, HOST_COHERENT = 1, 2, 4
SHARED = 1  # The blob of the ring, the replies and the numbers of the ring.
RING, RING_SIZE, REPLY = 0x1000, 0x8000, 0x10000
SHARED_SIZE = 0x20000
SAMPLE = 1 << 16
# Object numbers of the guest.
INSTANCE, GPU, DEVICE, QUEUE, POOL, COMMANDS, CARD, CARD_BUFFER, HOST, HOST_BUFFER = range(1, 11)


def u32(*values):
    return struct.pack(f"<{len(values)}I", *values)


def u64(*values):
    return struct.pack(f"<{len(values)}Q", *values)


def info(kind, body, chain=b""):
    """A structure behind a pointer."""
    return u64(1) + u32(kind) + (u64(1) + chain if chain else u64(0)) + body


def text(value):
    """A text fills a multiple of four bytes. A guest leaves the unused bytes as they were in its memory."""
    data = value.encode() + b"\0"
    return u64(len(data)) + data + os.urandom(-len(data) % 4)


def create(command, owner, structure, handle):
    return u32(command, 0) + owner + structure + u64(0, 1, handle)


class Service:
    def __init__(self, exe, env, *options):
        self.sock, daemon = socket.socketpair()
        self.sock.settimeout(20)
        with daemon:
            self.proc = subprocess.Popen([exe, "--fd", str(daemon.fileno()), *options],
                                         pass_fds=(daemon.fileno(),), env=env)
        self.seq = self.pin = 0
        self.ask(OP_HELLO, 0)

    def ask(self, op, owner, data=b"", expected=OK):
        self.seq += 1
        status, answer = rpc(self.sock, op, owner, self.seq, data)
        assert status == expected, f"operation {op} of program {owner} gives status {status}"
        return answer

    def files(self):
        return set(os.listdir(f"/proc/{self.proc.pid}/fd"))

    def close(self):
        self.sock.close()
        assert self.proc.wait(timeout=20) == 0


class Program:
    """A guest: its worker in the service, and the pages that it sees now."""

    def __init__(self, service, number, request=b""):
        self.service, self.number = service, number
        self.pages, self.pins = {}, {}
        self.tail = self.fence = 0
        self.worker = struct.unpack("<IIII", service.ask(OP_CLIENT_OPEN, number, request))[0]
        self.ask(OP_CTX_CREATE, u32(1, CAPSET_VENUS, 5, 0) + b"probe")
        self.blob(SHARED, 0, SHARED_SIZE)

    def ask(self, op, data=b"", expected=OK):
        return self.service.ask(op, self.number, data, expected)

    def submit(self, *commands):
        data = b"".join(commands)
        self.ask(OP_SUBMIT_CMD, u32(1, len(data) // 4) + data)

    def blob(self, resource, memory, size):
        self.ask(OP_CREATE_BLOB, u32(resource, 1, BLOB_MEM_HOST3D, BLOB_FLAG_USE_MAPPABLE) + u64(memory, size))
        self.ask(OP_CTX_ATTACH_RESOURCE, u32(1, resource))
        self.map(resource)

    def map(self, resource):
        """Map the pages that the supervisor would give to the guest."""
        self.service.pin += 1
        old = self.service.files()
        size = struct.unpack_from("<Q", self.ask(OP_MAP_BLOB, u32(resource, 0) + u64(self.service.pin)))[0]
        (name,) = self.service.files() - old
        libc = ctypes.CDLL(None, use_errno=True)
        process = os.pidfd_open(self.service.proc.pid)
        file = libc.syscall(438, process, int(name), 0)  # pidfd_getfd
        assert file >= 0, os.strerror(ctypes.get_errno())
        self.pages[resource] = mmap.mmap(file, size)
        self.pins[resource] = self.service.pin
        os.close(process)
        os.close(file)

    def leave(self):
        """What CranOS does when a program leaves the screen and its worker stays."""
        kept = list(self.pages)
        for resource in kept:
            self.pages.pop(resource).close()
            self.ask(OP_CONFIRM_REVOCATION, u64(self.pins.pop(resource)))
            self.ask(OP_UNMAP_BLOB, u32(resource))
        return kept

    def wait(self, queue):
        """Wait for the commands of the processor (0) or of the card (1)."""
        self.fence += 1
        wanted = u32(1, queue) + u64(self.fence)
        seen = self.ask(OP_CREATE_FENCE, u32(1, 0, queue, 0) + u64(self.fence))
        end = time.monotonic() + 20
        while wanted not in seen:
            assert time.monotonic() < end, "the card does not finish"
            time.sleep(0.001)
            seen = self.ask(OP_POLL_FENCES)

    def ring(self, *commands):
        """Send commands as Mesa does, through the memory that the program shares with its worker."""
        data, shared = b"".join(commands), self.pages[SHARED]
        for at in range(0, len(data), 4):
            place = RING + (self.tail + at) % RING_SIZE
            shared[place:place + 4] = data[at:at + 4]
        self.tail += len(data)
        shared[64:68] = u32(self.tail)
        self.submit(u32(190, 0) + u64(1) + u32(self.tail, 0))
        end = time.monotonic() + 20
        while shared[0:4] != u32(self.tail):
            assert shared[128] & 2 == 0 and time.monotonic() < end, "the ring does not go on"
            time.sleep(0.001)

    def new_instance(self):
        application = info(0, text("probe") + u32(0) + u64(0) + u32(0, 1 << 22 | 1 << 12))
        return create(0, b"", info(1, u32(0) + application + u32(0) + u64(0) + u32(0) + u64(0)), INSTANCE)

    def new_device(self):
        queues = u32(2) + u64(0) + u32(0, 0, 1) + u64(1) + struct.pack("<f", 1)
        return create(11, u64(GPU), info(3, u32(0, 1) + u64(1) + queues + u32(0) + u64(0)
                                         + u32(1) + u64(1) + text("VK_KHR_multiview") + u64(0)), DEVICE)

    def start(self, size):
        """Open the card and take card memory and memory that the program can read."""
        self.submit(self.new_instance(),
                    u32(2, 0) + u64(INSTANCE, 1) + u32(1) + u64(1, GPU))
        self.submit(u32(178, 0) + u64(1) + u32(SHARED) + u64(REPLY, SHARED_SIZE - REPLY),
                    u32(8, 1) + u64(GPU, 1, 32, 16))
        self.wait(0)
        reply = self.pages[SHARED][REPLY:SHARED_SIZE]
        assert struct.unpack_from("<IQ", reply) == (8, 1)
        kinds = [struct.unpack_from("<I", reply, 24 + 8 * i)[0]
                 for i in range(struct.unpack_from("<I", reply, 12)[0])]
        card = next(i for i, flags in enumerate(kinds) if flags & DEVICE_LOCAL)
        host = next(i for i, flags in enumerate(kinds) if flags & HOST_VISIBLE and flags & HOST_COHERENT)
        self.submit(self.new_device(),
                    # The first ring index belongs to the processor. The queue has the second.
                    u32(155, 0) + u64(DEVICE) + info(1000145003, u32(0, 0, 0), u32(1000384005) + u64(0) + u32(1))
                    + u64(1, QUEUE),
                    create(85, u64(DEVICE), info(39, u32(2, 0)), POOL),
                    u32(88, 0) + u64(DEVICE) + info(40, u64(POOL) + u32(0, 1)) + u64(1, COMMANDS))
        for memory, buffer, bytes_, kind in ((CARD, CARD_BUFFER, size, card), (HOST, HOST_BUFFER, SAMPLE, host)):
            self.submit(create(21, u64(DEVICE), info(5, u64(bytes_) + u32(kind)), memory),
                        create(50, u64(DEVICE), info(12, u32(0) + u64(bytes_) + u32(3, 0, 0) + u64(0)), buffer),
                        u32(28, 0) + u64(DEVICE, buffer, memory, 0))
        self.blob(HOST, HOST, SAMPLE)
        self.submit(u32(188, 0) + u64(1) + info(1000384000, u32(0, SHARED) + u64(
            0, REPLY, 1_000_000, 0, 64, 128, RING, RING_SIZE, 192, 0)))

    def run(self, *commands):
        self.ring(u32(90, 0) + u64(COMMANDS) + info(42, u32(1) + u64(0)), *commands,
                  u32(91, 0) + u64(COMMANDS),
                  u32(18, 0) + u64(QUEUE) + u32(1) + u64(1) + u32(4) + u64(0) + u32(0) + u64(0, 0)
                  + u32(1) + u64(1, COMMANDS) + u32(0) + u64(0, 0))
        self.wait(1)

    def draw(self, parts, size, value):
        """The card writes its own memory. The processor never sees these bytes."""
        part = size // parts
        self.run(*(u32(118, 0) + u64(COMMANDS, CARD_BUFFER, i * part, part) + u32(value + i)
                   for i in range(parts)))

    def check(self, parts, size, value):
        """The card copies a sample of each part into memory that the program can read."""
        part, piece = size // parts, SAMPLE // parts
        self.pages[HOST][:] = b"\xee" * SAMPLE
        for at in (0, part - piece):
            self.run(*(u32(112, 0) + u64(COMMANDS, CARD_BUFFER, HOST_BUFFER) + u32(1)
                       + u64(1, i * part + at, i * piece, piece) for i in range(parts)))
            for i in range(parts):
                seen = self.pages[HOST][i * piece:(i + 1) * piece]
                assert seen == u32(value + i) * (piece // 4), f"program {self.number}: part {i} is {seen[:16].hex()}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("service")
    parser.add_argument("--driver-files")
    parser.add_argument("--megabytes", type=int, default=64)
    args = parser.parse_args()
    env = dict(os.environ)
    if args.driver_files:
        env["VK_DRIVER_FILES"] = args.driver_files
    size = args.megabytes << 20
    service = Service(args.service, env)
    try:
        first = Program(service, 1)
        first.start(size)
        first.draw(8, size, 0x11110000)
        first.check(8, size, 0x11110000)
        files = service.files()

        for turn in range(3):
            started = time.monotonic()
            kept = first.leave()
            left = time.monotonic() - started
            assert len(service.files()) == len(files) - len(kept), "the service still holds a page of the guest"

            second = Program(service, 2 + turn)
            second.start(size)
            second.draw(4, size, 0x22220000 + turn)
            second.check(4, size, 0x22220000 + turn)

            started = time.monotonic()
            for resource in kept:
                first.map(resource)
            back = time.monotonic() - started
            # The memory of the card, then the memory of both programs after new work.
            first.check(8, size, 0x11110000 + turn)
            first.draw(8, size, 0x11110001 + turn)
            second.check(4, size, 0x22220000 + turn)
            first.check(8, size, 0x11110001 + turn)
            second.leave()
            service.ask(OP_CLIENT_CLOSE, second.number)
            assert len(service.files()) <= len(files)
            print(f"PASS turn {turn}: {len(kept)} blobs left in {left * 1000:.1f} ms, "
                  f"came back in {back * 1000:.1f} ms, {args.megabytes} MiB of card memory kept")

        # A worker that ends while its program is away gives an error and no wrong page.
        kept = first.leave()
        os.kill(first.worker, 9)
        time.sleep(0.1)
        service.ask(OP_PING_WORKER, 1, expected=ERR_WORKER_DEAD)
        service.ask(OP_MAP_BLOB, 1, u32(kept[0], 0) + u64(9999), ERR_WORKER_DEAD)
        service.ask(OP_CLIENT_CLOSE, 1)
        print("PASS a dead worker gives an error")
    finally:
        service.close()


if __name__ == "__main__":
    main()
