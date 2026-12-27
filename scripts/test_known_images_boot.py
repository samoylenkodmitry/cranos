#!/usr/bin/env python3
"""CranOS reads an image with programs again only after a change of its content.

The settings and each start through the network ask for the list of the images. The disk of this test is slow, so a
look at all images takes seconds. The next answers must not wait for the disk. Then the test changes one image like a
guest that writes to it: other bytes inside and another superblock, without a change of the file times.

Another disk has a FAT32 volume with a million small clusters. Each answer counts its free clusters, which takes more
than 60 reads one after another. The desktop core rests between two answers, and it must not sleep between two reads."""
import argparse
import concurrent.futures
import json
from pathlib import Path
import socket
import statistics
import struct
import subprocess
import tempfile
import time
import uuid

from cranos_ctl import CranosClient
from fault_disk import FaultDisk
from make_usb_image import build_image
from test_task_boot import probe

IMAGES, ENTRIES = 8, 40
SPEED = 2 << 20  # Bytes in a second.
SCRIPT = "#!/bin/bash\nexec {0}\n"
ENTRY = "[Desktop Entry]\nType=Application\nName=Entry {0}\nExec=entry{0} %U\nMimeType=text/plain;\n"
VOLUME_MIB, FIRST_SECTOR = 512, 2048
BASIC_DATA = "EBD0A0A2-B9E5-4433-87C0-68B6B72699C7"
# The places of the write time and of the UUID in a superblock.
WRITE_TIME, UUID = 0x30, 0x68


def make_disk(tmp):
    folder = tmp / "disk/cranos"
    folder.mkdir(parents=True)
    names = [uuid.uuid4() for _ in range(IMAGES)]
    for index, name in enumerate(names):
        root = tmp / f"image{index}"
        (root / "apps").mkdir(parents=True)
        (root / "usr/share/applications").mkdir(parents=True)
        (root / f"apps/before{index}.sh").write_text(SCRIPT.format(f"before{index}"))
        for entry in range(ENTRIES):
            (root / f"usr/share/applications/{entry}.desktop").write_text(ENTRY.format(entry))
        subprocess.run(["mkfs.ext4", "-q", "-F", "-b", "4096", "-O", "^metadata_csum", "-U", str(name), "-d", root,
                        folder / f"pkg_{index}.img", "8M"], check=True)
    disk = tmp / "disk.img"
    subprocess.run(["mkfs.ext4", "-q", "-F", "-b", "4096", "-d", tmp / "disk", disk, "128M"], check=True)
    return disk, names


def make_volume(tmp):
    volume = tmp / "volume.img"
    with volume.open("wb") as file:
        file.truncate(VOLUME_MIB << 20)
    subprocess.run(["sfdisk", "-q", volume], input=f"label: gpt\n{FIRST_SECTOR},,{BASIC_DATA}\n", text=True, check=True)
    size = (VOLUME_MIB << 10) - 2 * (FIRST_SECTOR >> 1)
    subprocess.run(["mkfs.fat", "-F", "32", "-s", "1", f"--offset={FIRST_SECTOR}", volume, str(size)], check=True,
                   stdout=subprocess.DEVNULL)
    return volume


def change(disk, name, old_script=b"before0.sh", new_script=b"after_0.sh"):
    """Give the program of the first image another name."""
    data = disk.read_bytes()
    assert data.count(old_script) == 1, f"the name {old_script!r} is not unique"
    superblock = data.index(name.bytes) - UUID
    written = int.from_bytes(data[superblock + WRITE_TIME:][:4], "little")
    with disk.open("r+b") as file:
        file.seek(data.index(old_script))
        file.write(new_script)
        file.seek(superblock + WRITE_TIME)
        file.write((written + 60).to_bytes(4, "little"))


def drop_config_client(port, abort_rst):
    """Send GET /config and immediately leave mid-answer via RST or FIN."""
    with socket.create_connection(("127.0.0.1", port), timeout=10) as sock:
        if abort_rst:
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_LINGER, struct.pack("ii", 1, 0))
        sock.sendall(b"GET /config HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n")
        time.sleep(0.01)


def exercise(port, disk, names):
    client = CranosClient("127.0.0.1", port)

    def programs():
        began = time.monotonic()
        answer = json.loads(client.get("/config", timeout=60)[0])
        took = time.monotonic() - began
        assert any(volume["free_mib"] > VOLUME_MIB // 2 for volume in answer["cranos_storage"]["writable_volumes"]), answer
        return {image["image"]: image["programs"] for image in answer["discovered_images"]}, took

    expected = {f"pkg_{index}": [f"before{index}"] for index in range(IMAGES)}
    end = time.monotonic() + 90
    while programs()[0] != expected:
        assert time.monotonic() < end, programs()
        time.sleep(0.5)
    answers = [programs() for _ in range(5)]
    assert all(found == expected for found, _ in answers), answers
    known = statistics.median(seconds for _, seconds in answers)

    change(disk, names[0])
    found, changed = programs()
    print(f"an answer with known images: {known * 1000:.0f} ms, after a change of one: {changed * 1000:.0f} ms", flush=True)
    assert found == expected | {"pkg_0": ["after_0"]}, found
    assert programs()[0] == found
    assert known < 0.4, "CranOS read the images again, or it slept between two reads"

    # Trigger another real slow image rescan, then have 20 clients disconnect mid-GET /config
    # (10 RST + 10 FIN) and immediately fire 12 concurrent live GET /config requests: none may
    # receive 503 Service Unavailable.
    change(disk, names[0], b"after_0.sh", b"after_1.sh")
    with concurrent.futures.ThreadPoolExecutor(max_workers=20) as pool:
        futs = [pool.submit(drop_config_client, port, i % 2 == 0) for i in range(20)]
        for fut in futs:
            fut.result()

    def live_config(_):
        body, _headers = CranosClient("127.0.0.1", port).get("/config", timeout=60)
        parsed = json.loads(body)
        return {image["image"]: image["programs"] for image in parsed["discovered_images"]}

    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        live_results = list(pool.map(live_config, range(12)))
    expected_after_drop = expected | {"pkg_0": ["after_1"]}
    assert all(res == expected_after_drop for res in live_results), live_results
    print("PASS 20 dropped GET /config clients followed by 12 live concurrent requests returned 12/12 HTTP 200 (0x 503)")
    print("PASS the known images answer at once, and a changed image is read again")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--efi", type=Path, required=True)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as name:
        tmp = Path(name)
        disk, names = make_disk(tmp)
        # This disk answers after about 0.1 ms, like a real one. A file of the emulator answers faster.
        volume = FaultDisk(make_volume(tmp), tmp / "volume.sock")
        esp = tmp / "esp.img"
        build_image(str(args.efi), str(esp), None, net_cfg="ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3")
        probe(tmp, esp, model_disk=disk, disk_bps=SPEED, volumes=(volume.uri,),
              exercise=lambda port: exercise(port, disk, names))


if __name__ == "__main__":
    main()
