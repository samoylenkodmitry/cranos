#!/usr/bin/env python3
"""Take the request buffer of the storage guest away, then end the guest inside a request.

Linux can move a page of the buffer while the storage program is in a hypercall. The first boot does
that for every page of every frame. The second boot stops the guest while CranOS waits for a reply.

The host needs KVM with nested AMD SVM and a C compiler with a static libc. Pass the CranOS guest
kernel. Its virtio_mmio driver is built in.
"""
import argparse
import json
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import tempfile
import time

from cranos_ctl import CranosClient
from make_usb_image import build_image
from test_ext4_boot import build_gpt_ext4_disk
from test_task_boot import probe

BUILD = Path(__file__).resolve().parent / "storage_service/build_storage_initrd.sh"
REQUESTS = 40


def vfs(client, action, path, text=""):
    code, reply = client.post_json("/storage/vfs", {"action": action, "path": path, "text": text})
    assert code == 200, (code, reply)
    return json.loads(reply)


def start(client):
    client.post_json("/storage/service/start", {})
    deadline = time.monotonic() + 60
    while (state := json.loads(client.get("/storage/service")[0]))["state"] != "ready":
        assert time.monotonic() < deadline, state
        time.sleep(0.5)
    return state["generation"]


def lose_pages(client):
    start(client)
    for size in (0, 1, 4064, 4065, 20_000, 60_000):
        text = "".join(chr(97 + (i * i + size) % 26) for i in range(size))
        path = f"/vol0/size-{size}"
        written = vfs(client, "write", path, text)
        assert written["ok"] and written["written"] == size, (size, written)
        read = vfs(client, "read", path)
        assert read["ok"] and read["text"] == text, (size, read)
        print(f"  {size} bytes returned unchanged", flush=True)
    listing = vfs(client, "readdir", "/vol0")
    assert {"size-0", "size-60000"} <= {e["name"] for e in listing["entries"]}, listing


def stop_in_a_request(client):
    first = start(client)
    assert vfs(client, "write", "/vol0/kept", "before the stop")["ok"]
    for _ in range(REQUESTS + 1):
        asked = time.monotonic()
        reply = vfs(client, "stat", "/vol0/kept")
        if not reply["ok"]:
            break
    waited = time.monotonic() - asked
    print(f"  the request in the stopped guest failed after {waited:.2f} s: {reply}", flush=True)
    assert not reply["ok"] and waited < 2, (waited, reply)
    deadline = time.monotonic() + 10
    while (state := json.loads(client.get("/storage/service")[0]))["state"] != "stopped":
        assert time.monotonic() < deadline, state
        time.sleep(0.2)
    second = start(client)
    assert second > first, (first, second)
    assert vfs(client, "read", "/vol0/kept")["text"] == "before the stop"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("efi", "kernel", "capture"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--case", choices=("pages", "stop"), help="run one case")
    args = parser.parse_args()
    args.capture.mkdir(parents=True, exist_ok=True)

    def boot(case, flag, exercise):
        if args.case not in (None, case):
            return ""
        with tempfile.TemporaryDirectory(prefix="cranos-storage-") as directory:
            tmp = Path(directory)
            subprocess.run(["bash", BUILD, tmp / "storage.cpio", flag], check=True, stdout=subprocess.DEVNULL)
            (tmp / "files.img").write_bytes(b"\0" * (1 << 20))
            build_gpt_ext4_disk(str(tmp / "files.img"), str(tmp / "data.img"), str(tmp / "root"),
                                kernel=str(args.kernel))
            token = secrets.token_hex(32)
            build_image(str(args.efi), str(tmp / "esp.img"), None, token=token,
                        extra_esp_files=[("STORAGE.CPO", str(tmp / "storage.cpio"))],
                        net_cfg="ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3")
            try:
                probe(tmp, tmp / "esp.img", model_disk=tmp / "data.img", cpus=4, console_token=token,
                      exercise=lambda port: exercise(CranosClient("127.0.0.1", port, token=token)))
            finally:
                shutil.copyfile(tmp / "serial.log", args.capture / f"{case}.log")
        return (args.capture / f"{case}.log").read_text(errors="replace")

    if log := boot("pages", "-DSTORAGE_TEST_FAULTS", lose_pages):
        faults = [int(n) for n in re.findall(r"page fault (\d+) in a hypercall", log)]
        assert faults and faults[-1] >= 32, faults
        print(f"PASS the storage guest repeated at least {faults[-1]} hypercalls after a page fault")
    if boot("stop", f"-DSTORAGE_TEST_EXIT_AFTER={REQUESTS}", stop_in_a_request):
        print("PASS a stopped storage guest fails its request at once and starts again")


if __name__ == "__main__":
    main()
