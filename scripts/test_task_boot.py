#!/usr/bin/env python3
"""Boot two disposable UEFI sessions and exercise the live task service and compositor."""
import json
import os
from pathlib import Path
import re
import shutil
import socket
import subprocess
import tempfile
import time
from urllib.request import Request, urlopen

from make_usb_image import build_image

ROOT = Path(__file__).resolve().parents[1]
MODEL = "vol0:/cranos/absent.gguf"
NAME = "qemu_heat"
SOURCE = "gpu_c 250 60 1 line"


def probe(tmp, image, second):
    code, template = next(
        (Path(folder) / code, Path(folder) / variables)
        for folder, code, variables in [
            ("/usr/share/OVMF", "OVMF_CODE_4M.fd", "OVMF_VARS_4M.fd"),
            ("/usr/share/OVMF", "OVMF_CODE.fd", "OVMF_VARS.fd"),
            ("/usr/share/edk2/x64", "OVMF_CODE.4m.fd", "OVMF_VARS.4m.fd"),
        ] if (Path(folder) / code).exists()
    )
    variables = tmp / "vars.fd"
    shutil.copyfile(template, variables)
    log = tmp / "serial.log"
    log.write_text("")
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    accel = ["-enable-kvm", "-cpu", "host"] if os.access("/dev/kvm", os.R_OK | os.W_OK) else ["-cpu", "max"]
    cmd = [
        "qemu-system-x86_64", "-machine", "q35", *accel, "-m", "4096", "-smp", "2",
        "-drive", f"if=pflash,format=raw,readonly=on,file={code}",
        "-drive", f"if=pflash,format=raw,file={variables}",
        "-drive", f"id=esp,if=none,format=raw,file={image}",
        "-device", "nvme,drive=esp,serial=TASKTEST",
        "-netdev", f"user,id=n,restrict=on,hostfwd=tcp:127.0.0.1:{port}-:8080",
        "-device", "e1000,netdev=n", "-vga", "std", "-display", "none",
        "-serial", f"file:{log}", "-monitor", "none", "-no-reboot",
    ]
    proc = subprocess.Popen(cmd)

    def wait_for(condition, timeout=35):
        end = time.monotonic() + timeout
        while time.monotonic() < end and proc.poll() is None:
            text = log.read_text(errors="replace")
            if condition(text):
                return text
            time.sleep(0.1)
        raise RuntimeError("Missing expected kernel state")

    def request(path, body=None):
        data = json.dumps(body).encode() if body is not None else None
        req = Request(f"http://127.0.0.1:{port}{path}", data,
                      headers={"Content-Type": "application/json"})
        with urlopen(req, timeout=30) as response:
            return json.load(response)

    def task(action, source="", invalid=False):
        reply = request("/tool", {"name": "task", "args": {
            "action": action, "id": NAME, "source": source}})
        result = reply["result"]
        print(action, result, flush=True)
        assert result.startswith("error:") == invalid, result
        return result

    def window(visible):
        def matches(text):
            lines = [line for line in text.splitlines() if "[cranpose-host] desktop " in line]
            return lines and ((f'"{NAME}"@(' in lines[-1]) == visible)
        wait_for(matches)

    try:
        text = wait_for(lambda t: re.search(r"\[CRANOS_READY\].*model_loaded=false", t), 180)
        assert ("[MODEL_RECOVERY] Configured model unavailable" in text) == second
        assert request("/health")["status"] == "ok"
        assert "[sandbox] Ring-3 W^X hardware isolation verified" in text
        if second:
            restored = task("query")
            assert "pinned=true" in restored and "instance=stopped" in restored
            assert SOURCE in restored and "samples=0" in restored
            task("open")
            window(True)
            task("remove")
            window(False)
            return
        started = task("run", SOURCE)
        assert "visible=false" in started
        instance = re.search(r"instance=(\d+)", started).group()
        window(False)
        task("open")
        window(True)
        edit = task("run", "gpu_c 250 60 5 bars")
        assert instance in edit and "5 bars" in edit
        task("run", "gpu_c 250 60 999 bars", invalid=True)
        assert "5 bars" in task("query")
        assert SOURCE in task("undo")
        task("close")
        window(False)
        time.sleep(1)
        hidden = task("query")
        assert instance in hidden and int(re.search(r"samples=(\d+)", hidden)[1]) >= 2
        result = request("/script", {"code": "return task_value('qemu_heat','peak');"})
        assert result["ok"] and "return" in result
        assert "pinned=true" in task("pin")
        assert "instance=stopped" in task("stop")
        assert request("/esp/write", {"path": "/EFI/cranos/MODEL.CFG",
                                      "content": MODEL, "confirm": True})["ok"]
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()
        print(log.read_text(errors="replace")[-4500:])


if __name__ == "__main__":
    with tempfile.TemporaryDirectory() as folder:
        tmp = Path(folder)
        image = tmp / "esp.img"
        build_image(str(ROOT / "dist/cranos.efi"), str(image), None,
                    net_cfg="ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3")
        probe(tmp, image, False)
        probe(tmp, image, True)
        print("PASS manual boot, live Cranpose task, recovery boot and pinned relaunch")
