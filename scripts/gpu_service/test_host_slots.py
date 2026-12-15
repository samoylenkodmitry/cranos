"""Exercise the CGPU host encoder without opening any Venus clients.

CI checks unprivileged failure. Run with --pinned inside a disposable GPU service
test VM with cranos_pfnmap loaded to check real PFNs and revoke after worker loss.
"""
import argparse
from contextlib import ExitStack
import fcntl
import mmap
import os
from pathlib import Path
import socket
import struct
import subprocess
import tempfile

from test_gpu_service import (
    HDR_FMT, HDR_SIZE, MAGIC, VERSION, OK, ERR_INVALID, ERR_RENDERER, ERR_UNSUPPORTED,
    OP_CLIENT_OPEN, OP_NVENC_INIT, OP_NVENC_ENCODE_SLOT,
    OP_NVENC_SHUTDOWN, OP_RENDERER_DRAIN, recv_exact, rpc,
)

ALLOC, ENCODE, FREE = 29, 30, 31
BASE = 0xfffffffc
INIT = struct.pack("<8I", 320, 192, 60, 1, 8_000_000, 10_000_000, 0, 0)
PITCH = 1296
SIZE = (PITCH * 192 + 4095) & ~4095


def check_mapping(file, pixels, pfns):
    """Match the worker's read-only mapping against every published page."""
    assert not any(pixels[:])  # fault the fresh mapping before inspecting its PTEs
    inode = os.fstat(file.fileno()).st_ino
    with open("/proc/self/maps") as maps:
        entries = [int(line.split("-")[0], 16) for line in maps
                   if "r--s" in line and int(line.split()[4]) == inode]
    assert len(entries) == 1
    with open("/proc/self/pagemap", "rb") as table:
        table.seek(entries[0] // 4096 * 8)
        raw = table.read(len(pfns) * 8)
        assert [entry & ((1 << 55) - 1) for entry, in struct.iter_unpack("<Q", raw)] == pfns


def check_host_slots(exe, directory, env=None, pinned=False, writer=None):
    wire = struct.Struct("<IHHIIQ")
    path = str(Path(directory) / "host.sock")
    with ExitStack() as stack:
        listener = stack.enter_context(socket.socket(socket.AF_UNIX))
        listener.bind(path)
        listener.listen(4)
        listener.settimeout(4)
        host, child = socket.socketpair()
        stack.enter_context(host)
        host.settimeout(4)
        with child:
            proc = subprocess.Popen(
                [str(exe), "--fd", str(child.fileno()), "--nvenc-socket", path],
                pass_fds=(child.fileno(),), env=env,
            )

        seq = 0

        def send(gen, op, body=b""):
            nonlocal seq
            seq += 1
            host.sendall(struct.pack(HDR_FMT, MAGIC, VERSION, op, 0, len(body), gen, 0, seq) + body)
            return (gen, op, seq)

        def response(request, status=OK):
            gen, op, tag = request
            header = struct.unpack(HDR_FMT, recv_exact(host, HDR_SIZE))
            assert header == (MAGIC, VERSION, op, status, header[4], gen, 0, tag), header
            return recv_exact(host, header[4])

        def reject(gen, op, body=b""):
            assert rpc(host, op, gen, 990, body)[0] != OK, (gen, op)

        def worker(sock, op, body=b"", reply=b"", status=0, hold=False):
            data, fds, _, _ = socket.recv_fds(sock, wire.size, 1)
            magic, ver, kind, flags, count, tag = wire.unpack(data + recv_exact(sock, wire.size - len(data)))
            assert (magic, ver, kind, flags) == (0x434e5645, 1, op, 0)
            assert recv_exact(sock, count) == body
            assert len(fds) == int(op == 10)
            packet = wire.pack(magic, ver, op, status, len(reply), tag) + reply
            if hold:
                return packet
            sock.sendall(packet)
            if fds:
                return stack.enter_context(os.fdopen(fds[0], "rb"))

        def start(gen):
            req = send(gen, OP_NVENC_INIT, INIT)
            peer = stack.enter_context(listener.accept()[0])
            peer.settimeout(4)
            worker(peer, 1, INIT)
            assert not response(req)
            return peer

        def shutdown(gen, peer):
            req = send(gen, OP_NVENC_SHUTDOWN)
            worker(peer, 8)
            assert not response(req)
            assert not peer.recv(1)

        def allocate(gen, sid=0, fail=False):
            req = send(gen, ALLOC, struct.pack("<II", sid, PITCH))
            file = worker(streams[gen], 10, struct.pack("<IIQQ", sid, PITCH, SIZE, 0), status=int(fail))
            assert fcntl.fcntl(file, fcntl.F_GETFL) & os.O_ACCMODE == os.O_RDONLY
            seals = (fcntl.F_SEAL_SHRINK | fcntl.F_SEAL_GROW | fcntl.F_SEAL_SEAL
                     | getattr(fcntl, "F_SEAL_FUTURE_WRITE", 0x10))
            assert fcntl.fcntl(file, fcntl.F_GET_SEALS) & seals == seals
            if fail:
                assert not response(req, ERR_INVALID)
                return
            data = response(req)
            token, size, mode, count = struct.unpack_from("<QQII", data)
            assert token and size == SIZE and mode == 1 and count and len(data) == 24 + count * 16
            runs = list(struct.iter_unpack("<QQ", data[24:]))
            assert all(n for _, n in runs) and sum(n for _, n in runs) == size // 4096
            pfns = [p for start, n in runs for p in range(start, start + n)]
            assert len(set(pfns)) == len(pfns) == size // 4096 and min(pfns) > 0
            pixels = stack.enter_context(mmap.mmap(file.fileno(), SIZE, access=mmap.ACCESS_READ))
            check_mapping(file, pixels, pfns)
            if writer:
                writer(pfns, pixels)
            return token, set(pfns)

        def release(gen, token, sid=0, orphan=False):
            req = send(gen, FREE, struct.pack("<IIQ", sid, 0, token))
            if not orphan:
                worker(streams[gen], 7, struct.pack("<II", sid, 0))
            assert not response(req)

        try:
            alloc = struct.pack("<II", 0, PITCH)
            reject(1, ALLOC, alloc)
            reject(0, OP_NVENC_INIT, INIT)
            streams = {}
            for gen in range(BASE, BASE + 4):
                reject(gen, OP_CLIENT_OPEN)
                streams[gen] = start(gen)
                reject(gen, OP_NVENC_ENCODE_SLOT, struct.pack("<IIQ", 0, 1, 7))
                for sid, pitch in ((2, PITCH), (0, 1276), (0, 1281), (0, 0xfffffffc)):
                    reject(gen, ALLOC, struct.pack("<II", sid, pitch))
            reject(0, OP_RENDERER_DRAIN)
            if not pinned:
                assert not response(send(BASE, ALLOC, alloc), ERR_UNSUPPORTED)
            else:
                allocate(BASE, fail=True)
                a, pages = allocate(BASE)
                b, more = allocate(BASE + 1)
                c, second = allocate(BASE, 1)
                assert len({a, b, c}) == 3 and not (pages & more or pages & second or more & second)
                reject(BASE, ALLOC, alloc)
                reject(BASE + 1, FREE, struct.pack("<IIQ", 0, 0, a))
                reject(BASE, FREE, struct.pack("<IIQ", 0, 1, a))
                reject(BASE, ENCODE, struct.pack("<IIQQ", 0, 2, 7, a))
                reject(BASE, ENCODE, struct.pack("<IIQQ", 0, 1, 7, b))
                release(BASE, a)
                d, _ = allocate(BASE)
                assert d != a
                reject(BASE, ENCODE, struct.pack("<IIQQ", 0, 1, 7, a))
                reject(BASE, FREE, struct.pack("<IIQ", 0, 0, a))
                # A stalled encode and an unexpected EOF must preserve both pools.
                job = struct.pack("<IIQ", 0, 1, 7)
                stuck = send(BASE, ENCODE, job + struct.pack("<Q", d))
                worker(streams[BASE], 11, job, hold=True)
                reject(BASE, FREE, struct.pack("<IIQ", 0, 0, d))
                live = send(BASE + 1, ENCODE, job + struct.pack("<Q", b))
                frame = struct.pack("<QIIII", 7, 4, 13, 3, 0) + b"data"
                worker(streams[BASE + 1], 11, job, frame)
                assert response(live) == struct.pack("<QIIII", 7, 4, 4, 13, 3) + b"data"
                streams[BASE].close()
                assert not response(stuck, ERR_RENDERER)
                release(BASE, d, orphan=True)
                reject(BASE, OP_NVENC_INIT, INIT)
                release(BASE, c, 1, orphan=True)
                streams[BASE] = start(BASE)
                # Mid-frame shutdown suppresses the cancelled encode reply and
                # closes the original worker before reporting completion.
                peer = streams.pop(BASE + 1)
                send(BASE + 1, ENCODE, job + struct.pack("<Q", b))
                held = worker(peer, 11, job, frame, hold=True)
                closing = send(BASE + 1, OP_NVENC_SHUTDOWN)
                reject(BASE + 1, FREE, struct.pack("<IIQ", 0, 0, b))
                peer.sendall(held)
                worker(peer, 8)
                assert not response(closing)
                reject(BASE + 1, OP_NVENC_INIT, INIT)
            for gen, sock in streams.items():
                shutdown(gen, sock)
            if pinned:
                reject(0, OP_RENDERER_DRAIN)
                release(BASE + 1, b, orphan=True)
            req = send(0, OP_RENDERER_DRAIN)
            probe = stack.enter_context(listener.accept()[0])
            probe.settimeout(4)
            worker(probe, 12)
            assert not response(req)
            assert proc.wait(timeout=4) == 0
            print("PASS four host channels,", "PFN leases and crash recovery" if pinned else "missing pin device")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait(timeout=4)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("daemon", type=Path)
    parser.add_argument("--pinned", action="store_true")
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as temp:
        check_host_slots(args.daemon.resolve(), temp, pinned=args.pinned)
