"""Read files of the folder EFI/cranos in an image of a boot disk, while the computer is off."""
from pathlib import Path
import struct

FOLDER = ("EFI        ", "CRANOS     ")


def short(name):
    base, _, end = name.partition(".")
    return f"{base:<8}{end:<3}".encode()


class Partition:
    def __init__(self, image: Path):
        self.file = image.open("r+b")
        self.first = struct.unpack("<Q", self.read(1024 + 32, 8))[0] * 512
        head = self.read(self.first, 512)
        self.sector, per_cluster, reserved, fats = struct.unpack_from("<HBHB", head, 11)
        self.cluster = self.sector * per_cluster
        self.fat = self.first + reserved * self.sector
        self.data = self.fat + fats * struct.unpack_from("<I", head, 36)[0] * self.sector
        self.folder = struct.unpack_from("<I", head, 44)[0]
        for name in FOLDER:
            self.folder = self.entry(name.encode())[1]

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.file.close()

    def read(self, at, size):
        self.file.seek(at)
        return self.file.read(size)

    def places(self, cluster):
        while 2 <= cluster < 0x0FFF_FFF8:
            yield self.data + (cluster - 2) * self.cluster
            cluster = struct.unpack("<I", self.read(self.fat + cluster * 4, 4))[0] & 0x0FFF_FFFF

    def entry(self, name):
        """The place of the entry in the folder, the first cluster of the file and its size."""
        for place in self.places(self.folder):
            block = self.read(place, self.cluster)
            for at in range(0, len(block), 32):
                # A part of a long name has the attribute 15.
                if block[at:at + 11] == name and block[at + 11] != 15:
                    high, low, size = (struct.unpack_from(kind, block, at + offset)[0]
                                       for kind, offset in (("<H", 20), ("<H", 26), ("<I", 28)))
                    return place + at, high << 16 | low, size
        return None

    def content(self, name):
        """The bytes of the file, or None without the file."""
        if found := self.entry(short(name)):
            return b"".join(self.read(place, self.cluster) for place in self.places(found[1]))[:found[2]]
        return None

    def rename(self, old, new):
        place = self.entry(short(old))[0]
        self.file.seek(place)
        self.file.write(short(new))


def files(image: Path, *names):
    with Partition(image) as partition:
        return [partition.content(name) for name in names]


def rename(image: Path, names):
    with Partition(image) as partition:
        for old, new in names.items():
            partition.rename(old, new)
