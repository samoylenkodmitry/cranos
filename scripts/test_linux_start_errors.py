#!/usr/bin/env python3
"""Check the reason that CranOS gives when a Linux application fails before its first frame.

The guest runs three clients. The first never ends and never draws. It sleeps now and then, which
must not extend its startup budget. The second prints a line and ends with status 137. It starts
twice: in a new guest and from the snapshot of an empty container. The third draws at once. Its two
normal ends must report nothing. A second boot repeats the last two clients in a guest with two
virtual processors. Such a guest has no budget.
"""
import argparse
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
import time

from cranos_ctl import CranosClient
from linux_guest import start_entry, surfaces, wait_released
from make_usb_image import build_image
from test_ext4_boot import build_gpt_ext4_disk
from test_rust_app import Desktop
from test_task_boot import probe

HERE = Path(__file__).resolve().parent
CLIENTS = {
    "busy": """while :; do
    end=$((SECONDS+1))
    while ((SECONDS<end)); do :; done
    sleep .1
done
""",
    "broken": "echo no such library\nexit 137\n",
    "good": "exec /usr/bin/xcalc -geometry 540x580+285+60\n",
}


def fixture(tmp, source):
    """Add the clients to a copy of the image, with the session script and X11 bridge of this checkout."""
    image = tmp / "desktop.img"
    shutil.copyfile(source, image)
    subprocess.run(["cc", "-O2", "-Wall", "-Wextra", "-Werror", "-Wl,--as-needed", HERE / "linux_app/x11.c",
                    "-o", tmp / "x11", "-lX11", "-lXtst", "-lXdamage", "-lXext"], check=True)
    shutil.copyfile(HERE / "linux_app/session.sh", tmp / "session.sh")
    commands = "rm /x11\nwrite x11 /x11\nrm /session.sh\nwrite session.sh /session.sh\n"
    for name, script in CLIENTS.items():
        (tmp / name).write_text(script)
        commands += f"write {name} /apps/{name}.sh\n"
    # debugfs copies host modes into root-owned files. The guest user reads them.
    for name in ("session.sh", *CLIENTS):
        (tmp / name).chmod(0o644)
    (tmp / "x11").chmod(0o755)
    subprocess.run(["debugfs", "-w", "-f", "-", image], cwd=tmp, input=commands, text=True, check=True)
    return image


def check(client, capture, log, vcpus):
    d = Desktop(client, capture)

    def text():
        return log.read_text(errors="replace")

    def wait(condition, timeout, label):
        deadline = time.monotonic() + timeout
        while not (result := condition()):
            assert time.monotonic() < deadline, (label, d.get("/vm/window"), text()[-2000:])
            time.sleep(.1)
        return result

    def fails(index, label, reason, timeout):
        start = len(text())
        began = time.monotonic()
        session = start_entry(d, index)
        line = wait(lambda: re.search(rf"\[guest-app\] '{label}' failed: (.*)\n", text()[start:]), timeout, label)
        assert re.fullmatch(reason, line[1]), line[1]
        wait(lambda: session not in surfaces(d.get("/vm/window")), 10, label)
        d.screen(f"{label.lower()}-{vcpus}-{start}")
        print(f"PASS after {time.monotonic() - began:.1f} s: {line[1]}", flush=True)
        return text()[start:]

    broken = ("Linux container 'Broken' exited with status 14: "
              "broken ended with status 137 before a frame")
    output = fails(1, "Broken", broken, 60)
    assert "no such library\nbroken ended with status 137" in output, output
    wait_released(d)

    def draws(index, label, restored=False):
        start = len(text())
        began = time.monotonic()
        session = start_entry(d, index)
        wait(lambda: d.get("/vm/window").get("presented"), 60, label)
        took = time.monotonic() - began
        d.screen(f"{label.lower()}-{vcpus}-{start}")
        d.post("/desktop", dict(action="close", app="guest", surface_id=session))
        wait(lambda: not d.get("/vm/window")["active"], 15, label)
        output = text()[start:]
        assert "[guest-app]" not in output, output
        # The kernel logs the restore after the end of the session.
        assert ("[guest-app-snap]" in output) == restored, output
        print(f"PASS '{label}' drew its first frame after {took:.1f} s and closed without an error", flush=True)

    if vcpus == 1:
        fails(0, "Busy", r"Linux container 'Busy' used its startup budget of \d+ s without a frame", 180)
        wait_released(d)
    draws(2, "Good")
    draws(2, "Good", restored=True)
    wait_released(d)

    if vcpus < 2:
        reply = d.post("/vm/warm_base", {"image": "desktop"})
        assert not reply["ok"] and "two guest processors" in reply.get("error", ""), reply
    else:
        reply = d.post("/vm/warm_base", {"image": "desktop"})
        assert reply["ok"], reply
        wait(
            lambda: "base:@linux" in [s["name"] for s in d.get("/vm/snapshots")["snapshots"]],
            90,
            "snapshot",
        )
        assert d.post("/vm/warm_base", {"image": "desktop"})["ok"]
        output = fails(1, "Broken", broken, 60)
        assert "[guest-app-snap] 'Broken' restored from 'base:@linux'" in output, output
        wait_released(d)
    print(f"PASS all starts with {vcpus} virtual processors", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("efi", "kernel", "initrd", "bundle", "capture"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    args.capture.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        catalog = tmp / "LINUX.CFG"
        catalog.write_text("".join(f"desktop {name} {name.capitalize()}\n" for name in CLIENTS))
        disk = tmp / "data.img"
        build_gpt_ext4_disk(str(fixture(tmp, args.bundle / "desktop.img")), str(disk), str(tmp / "root"),
                            kernel=str(args.kernel))
        boot = tmp / "esp.img"
        build_image(str(args.efi), str(boot), None, no_vnc=True,
                    extra_esp_files=[("CRANOSBL.CPO", str(args.initrd)), ("LINUX.CFG", str(catalog))],
                    net_cfg="ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3")
        # A guest gets one virtual processor from one spare processor, and two from four.
        for cpus, vcpus in ((2, 1), (5, 2)):
            probe(tmp, boot, model_disk=disk, memory_mib=8192, no_vnc=True, cpus=cpus,
                  exercise=lambda port: check(CranosClient("127.0.0.1", port), args.capture,
                                              tmp / "serial.log", vcpus))


if __name__ == "__main__":
    main()
