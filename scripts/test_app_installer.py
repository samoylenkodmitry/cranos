#!/usr/bin/env python3
"""Install an Arch package inside CranOS, then offer an altered one to the same installer.

The host needs KVM with nested AMD SVM, internet access and about 20 GiB of free memory.
Both boots use disposable media and a pkgbuilder.img from linux_app/build_pkgbuilder.py.
Pass the CranOS guest kernel. The storage service needs its built-in virtio_mmio driver.
"""
import argparse
import json
from pathlib import Path
import secrets
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time

from cranos_ctl import CranosClient
from make_usb_image import build_image
from test_ext4_boot import build_gpt_ext4_disk
from test_task_boot import probe

sys.path.insert(0, str(Path(__file__).resolve().parent / "linux_app"))
from test_pkgbuilder import write_database

CATALOG = "pkgbuilder pkgbuilder+web+ram=8192+vcpus=4 Arch Package Builder\n"


def offer_altered(builder, source, tmp):
    """Put a mirror into the builder image. It serves the package with one changed byte."""
    mirror = tmp / "mirror"
    mirror.mkdir()
    raw = tmp / "package.tar"
    subprocess.run(["zstd", "-dqf", source, "-o", raw], check=True)
    with tarfile.open(raw) as tar:
        info = dict(line.split(" = ", 1) for line in
                    tar.extractfile(".PKGINFO").read().decode().splitlines() if " = " in line)
        member = next(m for m in tar if m.isreg() and m.size and not m.name.startswith("."))
    data = bytearray(raw.read_bytes())
    data[member.offset_data] ^= 1
    raw.write_bytes(data)
    altered = mirror / source.name
    subprocess.run(["zstd", "-qf", raw, "-o", altered], check=True)
    shutil.copyfile(f"{source}.sig", f"{altered}.sig")
    entry = (altered, info["pkgname"], info["pkgver"], info["arch"])
    write_database(mirror / "extra.db", [entry])
    write_database(mirror / "core.db", [(altered, "other", info["pkgver"], info["arch"])])
    (tmp / "mirrorlist").write_text("Server = file:///mnt/mirror\n")
    commands = ["rm etc/pacman.d/mirrorlist", f"write {tmp / 'mirrorlist'} etc/pacman.d/mirrorlist",
                "mkdir mirror", *(f"write {file} mirror/{file.name}" for file in mirror.iterdir())]
    subprocess.run(["debugfs", "-w", "-f", "-", builder], input="\n".join(commands), text=True,
                   check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return info["pkgname"]


def install(client, package, timeout):
    """Return the final installer state and the image files in the output directory."""
    def post(path, body):
        code, text = client.post_json(path, body)
        assert code == 200, (path, code, text)
        return json.loads(text)

    post("/storage/service/start", {})
    deadline = time.monotonic() + 60
    while not any(p["vol"] == "vol0" and p["owner"] == "storage_service" and p["rw"]
                  for p in json.loads(client.get("/storage/service")[0])["partitions"]):
        assert time.monotonic() < deadline, client.get("/storage/service")[0]
        time.sleep(1)
    started = time.monotonic()
    print(post("/apps/install", {"package": package, "gpu": False, "audio": False}), flush=True)
    while True:
        state = json.loads(client.get("/apps/install/status")[0])
        if state["installing"] is None:
            break
        assert time.monotonic() - started < timeout, state
        time.sleep(2)
    print(f"{package}: {state['status']} ({state['error']}) in {time.monotonic() - started:.0f}s", flush=True)
    listing = post("/storage/vfs", {"action": "readdir", "path": "/vol0/cranos/images"})
    # The folder of the job must be gone too.
    images = {e["name"]: e["size"] for e in listing["entries"] if e["name"] not in (".", "..")}
    return state, images


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("efi", "kernel", "initrd", "storage-initrd", "builder", "capture"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--package", default="galculator", help="package from the public Arch mirrors")
    parser.add_argument("--altered", type=Path, required=True,
                        help="signed .pkg.tar.zst without dependencies, next to its .sig file")
    parser.add_argument("--timeout", type=int, default=900)
    args = parser.parse_args()
    args.capture.mkdir(parents=True, exist_ok=True)

    def boot(case):
        with tempfile.TemporaryDirectory(prefix="cranos-installer-") as directory:
            tmp = Path(directory)
            builder = tmp / "pkgbuilder.img"
            subprocess.run(["cp", "--sparse=always", args.builder, builder], check=True)
            package = offer_altered(builder, args.altered, tmp) if case == "altered" else args.package
            # The hole at the end takes no blocks. It leaves room on the volume for the new image.
            subprocess.run(["truncate", "-s", "+3G", builder], check=True)
            disk, esp = tmp / "data.img", tmp / "esp.img"
            build_gpt_ext4_disk(str(builder), str(disk), str(tmp / "root"), kernel=str(args.kernel))
            (tmp / "LINUX.CFG").write_text(CATALOG)
            token = secrets.token_hex(32)
            build_image(str(args.efi), str(esp), None, token=token,
                        extra_esp_files=[("CRANOSBL.CPO", str(args.initrd)),
                                         ("STORAGE.CPO", str(args.storage_initrd)),
                                         ("LINUX.CFG", str(tmp / "LINUX.CFG"))],
                        net_cfg="ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3")
            try:
                return package, *probe(
                    tmp, esp, model_disk=disk, memory_mib=16384, cpus=8, allow_web=True, console_token=token,
                    exercise=lambda port: install(CranosClient("127.0.0.1", port, token=token),
                                                  package, args.timeout))
            finally:
                shutil.copyfile(tmp / "serial.log", args.capture / f"{case}.log")

    package, state, images = boot("altered")
    assert "signature from" in state["error"] and "is invalid" in state["error"], state
    assert not images, images
    print(f"PASS CranOS rejected the altered {package} package and kept no image")

    package, state, images = boot("signed")
    assert state["error"] is None and state["status"].startswith("Installed"), state
    assert images.get(f"pkg_{package}.img"), images
    print(f"PASS CranOS installed {package} from a public Arch mirror", images)


if __name__ == "__main__":
    main()
