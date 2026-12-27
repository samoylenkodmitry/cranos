#!/usr/bin/env python3
"""CranOS reads an image with programs again only after a change of its content.

The settings and each start through the network ask for the list of the images. The disk of this test is slow, so a
look at all images takes seconds. The next answers must not wait for the disk. Then the test changes one image like a
guest that writes to it: other bytes inside and another superblock, without a change of the file times.

With --storage-initrd and --kernel the storage service also moves another file to the place of an image. This needs
nested virtualization."""
import argparse
import json
from pathlib import Path
import statistics
import subprocess
import tempfile
import time
import uuid

from cranos_ctl import CranosClient
from make_usb_image import build_image
from test_ext4_boot import build_gpt_ext4_disk
from test_task_boot import probe

IMAGES, ENTRIES = 8, 40
SPEED = 2 << 20  # Bytes in a second.
SCRIPT = "#!/bin/bash\nexec {0}\n"
ENTRY = "[Desktop Entry]\nType=Application\nName=Entry {0}\nExec=entry{0} %U\nMimeType=text/plain;\n"
# The places of the write time and of the UUID in a superblock.
WRITE_TIME, UUID = 0x30, 0x68


def make_disk(tmp, kernel):
    folder = tmp / "images"
    folder.mkdir()
    names = [uuid.uuid4() for _ in range(IMAGES + 1)]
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
    others = {f"cranos/pkg_{index}.img": folder / f"pkg_{index}.img" for index in range(1, IMAGES)}
    # The last image waits in another folder.
    others["home/s/next.img"] = folder / f"pkg_{IMAGES}.img"
    build_gpt_ext4_disk(str(folder / "pkg_0.img"), str(disk), str(tmp / "root"), kernel=kernel, others=others)
    return disk, names


def change(disk, name):
    """Give the program of the first image another name."""
    data = disk.read_bytes()
    assert data.count(b"before0.sh") == 1, "the name is not unique"
    superblock = data.index(name.bytes) - UUID
    written = int.from_bytes(data[superblock + WRITE_TIME:][:4], "little")
    with disk.open("r+b") as file:
        file.seek(data.index(b"before0.sh"))
        file.write(b"after_0.sh")
        file.seek(superblock + WRITE_TIME)
        file.write((written + 60).to_bytes(4, "little"))


def exercise(port, disk, names, has_service):
    client = CranosClient("127.0.0.1", port)

    def programs():
        began = time.monotonic()
        found = json.loads(client.get("/config", timeout=60)[0])["discovered_images"]
        return {image["image"]: image["programs"] for image in found}, time.monotonic() - began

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
    assert known < 0.4, "CranOS read the images again"
    print("PASS the known images answer at once, and a changed image is read again", flush=True)
    if has_service:
        def post(path, body):
            code, text = client.post_json(path, body, timeout=60)
            assert code == 200 and json.loads(text).get("ok") is not False, (path, body, code, text)

        post("/storage/service/start", {})
        end = time.monotonic() + 60
        while not any(part["vol"] == "vol0" and part["owner"] == "storage_service" and part["rw"]
                      for part in json.loads(client.get("/storage/service")[0])["partitions"]):
            assert time.monotonic() < end, client.get("/storage/service")[0]
            time.sleep(0.5)
        post("/storage/vfs", {"action": "rename", "path": "/vol0/home/s/next.img", "dst": "/vol0/cranos/pkg_1.img"})
        expected = found | {"pkg_1": [f"before{IMAGES}"]}
        end = time.monotonic() + 30
        while (found := programs()[0]) != expected:
            assert time.monotonic() < end, found
            time.sleep(0.5)
        print("PASS CranOS reads an image from the storage service in the place of a known one")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--efi", type=Path, required=True)
    parser.add_argument("--storage-initrd", type=Path)
    parser.add_argument("--kernel", type=Path)
    args = parser.parse_args()
    with tempfile.TemporaryDirectory() as name:
        tmp = Path(name)
        disk, names = make_disk(tmp, args.kernel)
        esp = tmp / "esp.img"
        service = args.storage_initrd
        build_image(str(args.efi), str(esp), None, extra_esp_files=[("STORAGE.CPO", str(service))] if service else (),
                    net_cfg="ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3")
        probe(tmp, esp, model_disk=disk, disk_bps=SPEED, exercise=lambda port: exercise(port, disk, names, bool(service)))


if __name__ == "__main__":
    main()
