#!/usr/bin/env python3
"""Run the native app lifecycle on disposable QEMU disks with nested SVM."""
import argparse
import mmap
from pathlib import Path
import shutil
import struct
import tempfile

from cranos_ctl import CranosClient
from make_usb_image import build_image, PART_START_LBA, make_dir_entry
from test_application import write
from test_ext4_boot import build_gpt_ext4_disk
from test_migration import check
from test_saved_app import save
from test_task_boot import probe


def fill(volume):
    """Reserve the remaining clusters of our temporary image for one file."""
    start = PART_START_LBA * 512
    assert volume[start + 82:start + 90] == b"FAT32   "
    sectors = volume[start + 13]
    reserved, copies = struct.unpack_from("<HB", volume, start + 14)
    total, size = struct.unpack_from("<II", volume, start + 32)
    count = (total - reserved - copies * size) // sectors
    fat = start + reserved * 512
    root = fat + size * 512 * copies
    assert struct.unpack_from("<I", volume, start + 44)[0] == 2
    slot = next(i for i in range(root, root + sectors * 512, 32) if volume[i] in (0, 0xe5))
    table = memoryview(volume)[fat:fat + size * 512].cast("I")
    free = [i for i in range(2, count + 2) if table[i] == 0]
    for current, following in zip(free, free[1:] + [0x0fffffff]):
        table[current] = following
    table.release()
    for i in range(1, copies):
        offset = fat + size * i * 512
        volume[offset:offset + size * 512] = volume[fat:fat + size * 512]
    volume[slot:slot + 32] = make_dir_entry(b"FULL    DAT", 0x20, free[0], len(free) * sectors * 512)
    for sector in (1, 7):
        struct.pack_into("<II", volume, start + sector * 512 + 488, 0, 0xffffffff)
    print(f"Reserved all {len(free)} remaining clusters")


def run(tmp, args):
    image = tmp / "esp.img"
    disk = tmp / "builder.img"
    captures = tmp / "capture"
    captures.mkdir()
    assert args.builder.name == "slotb_builder.img"
    build_gpt_ext4_disk(str(args.builder), str(disk), str(tmp / "tree"), kernel=args.kernel)
    build_image(str(args.efi), str(image), None, extra_esp_files=[("CRANOSBL.CPO", str(args.initrd))],
                net_cfg="ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3")

    def phase(name, esp=image):
        def exercise(port):
            client = CranosClient("127.0.0.1", port)
            if name == "install":
                save(client, captures)
            elif name == "write":
                write(client, captures)
            else:
                check(client, captures, name)

        builder = disk if name in ("install", "write", "full", "upgrade") else None
        probe(tmp, esp, model_disk=builder, exercise=exercise)

    def full_copy():
        copy = tmp / "full.img"
        shutil.copyfile(image, copy)
        with copy.open("r+b") as f, mmap.mmap(f.fileno(), 0) as volume:
            fill(volume)
        return copy

    phase("install")
    phase("write")
    full = full_copy()
    phase("full", full)
    phase("recover", full)
    phase("upgrade")
    phase("full-undo", full_copy())
    phase("rollback")
    phase("redo")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("efi", "builder", "initrd", "kernel"):
        parser.add_argument("--" + option, type=Path, required=True)
    with tempfile.TemporaryDirectory() as directory:
        run(Path(directory), parser.parse_args())
