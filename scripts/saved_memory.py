"""Writes the file `cranos/snapshots.img` with the memory of programs that never ran.

CranOS reads such a memory like a real one: it finds the entry in the index, checks the header and the
hash of each chunk and keeps the memory in the RAM. It cannot run it. The formats are in
`crates/cranos-runtime/src/vm_snapshot.rs`.
"""
from hashlib import sha256
import struct

MIB = 1 << 20
CHUNK = 2 * MIB
PAGE = 4096


def chunk_of(number):
    """Each page of a chunk is different."""
    return b"".join(struct.pack("<II", number + 1, page + 1) * (PAGE // 8) for page in range(CHUNK // PAGE))


def text(value):
    return struct.pack("<H", len(value)) + value.encode()


def manifest(name, hashes):
    out = b"CRANSNP1" + struct.pack("<IIQ", 4, len(hashes) * 2, 1) + text(name)
    out += bytes(6) + struct.pack("<H", 1)
    # One processor: its number, 32 registers, 10 segments and no further state.
    out += bytes(1 + 32 * 8 + 10 * 16 + 2)
    out += struct.pack("<I", len(hashes))
    for number, digest in enumerate(hashes):
        out += struct.pack("<IQI", number, number * CHUNK, CHUNK) + digest
    # The timers, the interrupt controller and no devices.
    out += bytes(6 + 3 * 8 + 6 * 4 + 6 * 4 + 2 * 4 + 2 * 8 + 2)
    # The key of the program, the image, the home and no other processors.
    out += text(name) + struct.pack("<Q", 1) + b"\1" * 32 + bytes(8 + 2)
    return out + sha256(out).digest()


def header(name, hashes):
    body = manifest(name, hashes)
    size = -(-(24 + len(body) + 8 * len(hashes) + 32) // PAGE) * PAGE
    out = b"CRANDSK2" + struct.pack("<IIII", size, len(body), len(hashes), 0) + body
    out += struct.pack(f"<{len(hashes)}Q", *(size + i * CHUNK for i in range(len(hashes))))
    return (out + sha256(out).digest()).ljust(size, b"\0")


def write_store(path, programs, spare_mib=64):
    """`programs` has the MiB of each program by its name. The newest one is the last one."""
    slots, place = [], CHUNK
    with path.open("wb") as file:
        file.write(b"\xff" * CHUNK)
        for age, (name, mib) in enumerate(programs.items()):
            chunks = [chunk_of(age * 1000 + i) for i in range(mib * MIB // CHUNK)]
            head = header(name, [sha256(chunk).digest() for chunk in chunks])
            file.seek(place)
            file.write(head)
            file.writelines(chunks)
            size = len(head) + len(chunks) * CHUNK
            slots.append(text(name) + struct.pack("<5Q", place, size, 1, 0, age + 1)
                         + struct.pack("<IIB", mib, len(chunks), 1))
            end = -(-(place + size) // CHUNK) * CHUNK
            # A file system leaves out blocks of zeros. The store has no such holes.
            file.write(b"\xff" * (end - place - size))
            place = end
        file.write(b"\xff" * (spare_mib * MIB))
        index = (b"CRANIDX1" + struct.pack("<IIQ", 1, len(slots), 1) + b"".join(slots)).ljust(PAGE - 32, b"\0")
        file.seek(PAGE)
        file.write(index + sha256(index).digest())
