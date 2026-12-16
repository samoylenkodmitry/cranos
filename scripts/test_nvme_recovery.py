#!/usr/bin/env python3
"""Delay a private read and replace a live namespace on disposable QEMU media."""
import argparse
import hashlib
import json
from pathlib import Path
import socket
import tempfile
import time

from cranos_ctl import CranosClient
from make_data_volume import create
from make_usb_image import build_image
from test_rust_app import Desktop
from test_storage_boot import MISSING_DISK, NEW, RESTORED, check
from test_task_boot import probe


class Monitor:
    def __init__(self, sock, stream):
        self.sock = sock
        self.stream = stream
        assert "QMP" in json.loads(self.stream.readline())
        self.call("qmp_capabilities")

    def call(self, command, **args):
        request = {"execute": command, "arguments": args}
        self.sock.sendall(json.dumps(request).encode() + b"\n")
        while True:
            reply = json.loads(self.stream.readline())
            if "event" not in reply:
                assert "return" in reply, (command, reply)
                return reply["return"]

    def throttle(self, bps):
        self.call("block_set_io_throttle", device="models", bps=bps, bps_rd=0,
                  bps_wr=0, iops=0, iops_rd=0, iops_wr=0)

    def reads(self):
        return next(x["stats"]["rd_operations"] for x in self.call("query-blockstats")
                    if x.get("device") == "models")

    def attach(self, name, path):
        self.call("blockdev-add", **{"node-name": name, "driver": "raw",
                  "file": {"driver": "file", "filename": str(path)}})
        self.call("device_add", driver="nvme-ns", bus="files", id=name, drive=name, nsid=1)


def exercise(port, monitor, tmp, data, other):
    desktop = Desktop(CranosClient("127.0.0.1", port), tmp)

    def app(action, item=None):
        args = {"action": action}
        if item:
            args.update({k: item[k] for k in ("handle", "run", "surface")})
        result = desktop.post("/tool", {"name": "application", "args": args})["result"]
        return result if result.startswith("error:") else json.loads(result)

    def wait_for_failure(min_seconds):
        item = next(x for x in app("list") if x["kind"] == "Process")
        start = time.monotonic()
        run = app("open", item)
        pending = False
        while True:
            metrics = app("metrics", run)
            elapsed = time.monotonic() - start
            if isinstance(metrics, str):
                assert "retired" in metrics, metrics
                break
            pending |= metrics["waiting_for_io"]
            assert not metrics["frames"] and elapsed < 12, metrics
            time.sleep(0.05)
        assert elapsed >= min_seconds and (pending or not min_seconds), elapsed
        print("failed request retired after", round(elapsed, 2), "s", flush=True)
        assert not desktop.get("/health")["model"]

    # QEMU services the first 4 KiB request immediately. The second waits
    # longer than the driver's five-second deadline.
    before = monitor.reads()
    monitor.throttle(384)
    wait_for_failure(4.9)
    completed = monitor.reads()
    assert completed > before
    monitor.throttle(0)
    deadline = time.monotonic() + 5
    while monitor.reads() == completed:
        assert time.monotonic() < deadline, "missing late read completion"
        time.sleep(0.05)
    check(port, tmp, "after-timeout", [NEW])
    check(port, tmp, "restore", [RESTORED])
    written = data.read_bytes()
    assert written.count("Новый файл".encode()) == 1

    monitor.call("device_del", id="volume")
    wait_for_failure(0)
    untouched = other.read_bytes()
    monitor.attach("other", other)
    check(port, tmp, "wrong-volume", [MISSING_DISK])
    monitor.call("device_del", id="other")
    assert other.read_bytes() == untouched
    monitor.attach("original", data)
    check(port, tmp, "reattached", [RESTORED])
    assert data.read_bytes() == written


def run(args, tmp):
    data, other = tmp / "data.img", tmp / "other.img"
    uid = create(data)
    create(other)
    manifest, cfg = tmp / "APPS.TXT", tmp / "DATA.CFG"
    manifest.write_text("ONE.ELF Files\n")
    digest = hashlib.sha256(args.app.read_bytes()).hexdigest()
    cfg.write_text(f"{uid}\n0 ONE.ELF {digest}\n")
    image = tmp / "esp.img"
    files = [("APPS.TXT", str(manifest)), ("DATA.CFG", str(cfg)), ("ONE.ELF", str(args.app))]
    build_image(str(args.efi), str(image), None, extra_esp_files=files,
                net_cfg="ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3")
    endpoint = tmp / "monitor"

    def test(port):
        with socket.socket(socket.AF_UNIX) as sock:
            sock.settimeout(12)
            sock.connect(str(endpoint))
            with sock.makefile("rb") as stream:
                exercise(port, Monitor(sock, stream), tmp, data, other)

    probe(tmp, image, model_disk=data, nvme_monitor=endpoint, exercise=test)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--efi", required=True, type=Path)
    parser.add_argument("--app", required=True, type=Path)
    with tempfile.TemporaryDirectory() as directory:
        run(parser.parse_args(), Path(directory))
    print("PASS late read, live namespace removal, rejected replacement and recovery")
