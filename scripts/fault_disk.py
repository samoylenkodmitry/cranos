"""A disposable disk with a write cache and faults. QEMU attaches it over a private Unix socket.

The disk speaks the NBD protocol. Written data stays in a cache in memory until QEMU sends a flush.
`cut_power` drops the cache, like a drive without power loss protection.
"""
from concurrent.futures import ThreadPoolExecutor
import errno
import os
import random
import socket
import struct
import threading
import time

SECTOR = 512
READ, WRITE, DISC, FLUSH = range(4)
NAMES = {READ: "read", WRITE: "write", FLUSH: "flush"}


class FaultDisk:
    def __init__(self, image, endpoint, width=1):
        """The disk works on `width` reads at a time."""
        self.image = open(image, "r+b", buffering=0)
        self.size = os.fstat(self.image.fileno()).st_size
        assert self.size % SECTOR == 0, self.size
        self.uri = f"nbd:unix:{endpoint}"
        self.lock = threading.Lock()
        self.count = dict.fromkeys(NAMES.values(), 0)
        # Each entry holds one written sector in the order of the writes.
        self.cache = []
        self.newest = {}
        self.fail = set()
        # The next request of a kind waits for these seconds. None waits until `release`.
        self.hold = {}
        self.release = threading.Event()
        self.powered = True
        self.writable = True
        # Seconds before the answer to each request. The disk counts these requests.
        self.delay = 0
        self.delayed = 0
        # Seconds before the answer to each request of one kind.
        self.slow = {}
        # The request that waits for this delay.
        self.busy = None
        # No request gets an answer while this event is clear.
        self.open = threading.Event()
        self.open.set()
        # The request that waits for this event.
        self.held = None
        # The disk calls this after each flush and before its answer. Its image then has what a loss of power leaves.
        self.after_flush = None
        self.width = width
        # The reads that the disk works on, and their greatest number.
        self.reads = 0
        self.most = 0
        self.server = socket.socket(socket.AF_UNIX)
        self.server.bind(str(endpoint))
        self.server.listen(1)
        threading.Thread(target=self._accept, daemon=True).start()

    def cut_power(self, seed=None):
        """Stop the disk and drop the cache. A seed keeps a random part of the cached sectors.

        A drive may write cached sectors in any order. The seed selects one possible result.
        """
        with self.lock:
            self.powered = False
            cached = len(self.cache)
            if seed is not None:
                pick = random.Random(seed)
                self.cache = [entry for entry in self.cache if pick.random() < 0.5]
                self._store()
            self.cache, self.newest = [], {}
        return cached

    def lose_cache(self):
        """Drop the cache and refuse each write and flush until `writable` is set again.

        Reads continue. An empty cache changes nothing.
        """
        with self.lock:
            lost = len(self.cache)
            self.writable = not lost
            self.cache, self.newest = [], {}
        return lost

    def close(self):
        self.server.close()
        self.image.close()

    def _store(self):
        # Neighbours go together. CranOS gives up a flush after some seconds.
        first, run = 0, []
        for sector, data in self.cache:
            if sector != first + len(run):
                os.pwrite(self.image.fileno(), b"".join(run), first * SECTOR)
                first, run = sector, []
            run.append(data)
        os.pwrite(self.image.fileno(), b"".join(run), first * SECTOR)
        self.cache, self.newest = [], {}

    def _serve(self, kind, offset, length, data):
        with self.lock:
            if not self.powered or kind != READ and not self.writable:
                return errno.EIO, b""
            self.count[NAMES[kind]] += 1
            if NAMES[kind] in self.fail:
                return errno.EIO, b""
            if kind == FLUSH:
                self._store()
                return 0, b""
            if offset % SECTOR or length % SECTOR or offset + length > self.size:
                return errno.EINVAL, b""
            first = offset // SECTOR
            sectors = range(first, first + length // SECTOR)
            if kind == WRITE:
                for i, sector in enumerate(sectors):
                    piece = data[i * SECTOR:(i + 1) * SECTOR]
                    self.cache.append((sector, piece))
                    self.newest[sector] = piece
                return 0, b""
            found = bytearray(os.pread(self.image.fileno(), length, offset))
            for i, sector in enumerate(sectors if self.newest else ()):
                if sector in self.newest:
                    found[i * SECTOR:(i + 1) * SECTOR] = self.newest[sector]
            return 0, bytes(found)

    def _accept(self):
        while True:
            try:
                sock, _ = self.server.accept()
            except OSError:
                return
            threading.Thread(target=self._client, args=(sock,), daemon=True).start()

    def _read(self, sock, sending, handle, offset, length):
        with self.lock:
            self.reads += 1
            self.most = max(self.most, self.reads)
        time.sleep(self.slow.get("read", self.delay))
        error, payload = self._serve(READ, offset, length, b"")
        with self.lock:
            self.reads -= 1
        with sending:
            sock.sendall(struct.pack(">IIQ", 0x67446698, error, handle) + payload)

    def _client(self, sock):
        stream = sock.makefile("rb")
        sending = threading.Lock()
        pool = ThreadPoolExecutor(self.width)

        def take(size):
            data = stream.read(size)
            if len(data) != size:
                raise EOFError
            return data

        try:
            self._negotiate(sock, take)
            while True:
                magic, _, kind, handle, offset, length = struct.unpack(">IHHQQI", take(28))
                assert magic == 0x25609513, hex(magic)
                if kind == DISC:
                    return
                if kind == READ and self.width > 1:
                    pool.submit(self._read, sock, sending, handle, offset, length)
                    continue
                data = take(length) if kind == WRITE else b""
                if delay := self.slow.get(NAMES[kind], self.delay):
                    self.busy = NAMES[kind]
                    time.sleep(delay)
                    self.busy = None
                    self.delayed += 1
                if NAMES[kind] in self.hold:
                    self.release.wait(self.hold.pop(NAMES[kind]))
                if not self.open.is_set():
                    self.held = NAMES[kind]
                    self.open.wait()
                    self.held = None
                error, payload = self._serve(kind, offset, length, data)
                if kind == FLUSH and not error and self.after_flush:
                    self.after_flush()
                with sending:
                    sock.sendall(struct.pack(">IIQ", 0x67446698, error, handle) + payload)
        except (EOFError, OSError, ValueError):
            pass
        finally:
            pool.shutdown(wait=False, cancel_futures=True)
            sock.close()

    def _negotiate(self, sock, take):
        sock.sendall(b"NBDMAGICIHAVEOPT" + struct.pack(">H", 3))
        take(4)
        export = struct.pack(">QH", self.size, 0b101)  # The disk accepts a flush.
        while True:
            assert take(8) == b"IHAVEOPT"
            option, length = struct.unpack(">II", take(8))
            take(length)

            def reply(kind, data=b""):
                sock.sendall(struct.pack(">QIII", 0x3E889045565A9, option, kind, len(data)) + data)

            if option == 1:  # NBD_OPT_EXPORT_NAME
                sock.sendall(export)
                return
            if option in (6, 7):  # NBD_OPT_INFO and NBD_OPT_GO
                reply(3, struct.pack(">H", 0) + export)
                reply(1)
                if option == 7:
                    return
            elif option == 2:  # NBD_OPT_ABORT
                reply(1)
                raise EOFError
            else:
                reply(0x80000001)
