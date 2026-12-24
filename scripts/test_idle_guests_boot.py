#!/usr/bin/env python3
"""Count the wakes of the cores while five Linux programs do nothing.

A sixth program sends each packet of a server back, after a pause and in a series. The host needs KVM
with nested AMD SVM. The image comes from scripts/linux_app/build.py with --calculator, --web and
--audio.
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import socket
import statistics
import subprocess
import sys
import tempfile
import time

from cranos_ctl import CranosClient
from linux_guest import start_entry
from make_usb_image import build_image
from test_ext4_boot import build_gpt_ext4_disk
from test_rust_app import Desktop
from test_task_boot import probe

IDLE = 5
SERVER = "9.9.9.5"  # A guest can reach a public address only. The test runs in a network of its own.
CALCULATOR = "exec /usr/bin/xcalc -geometry 540x580+285+60"
APPS = {"calc": CALCULATOR, "echo": f"/mnt/echo {SERVER} &\n{CALCULATOR}"}
# One connection for all packets. The network of the emulator needs up to 200 ms for a new connection.
ECHO = r"""
#include <arpa/inet.h>
#include <netinet/tcp.h>
#include <unistd.h>
int main(int argc, char **argv) {
    struct sockaddr_in to = {.sin_family = AF_INET, .sin_port = htons(80)};
    char text[64];
    int on = 1, s;
    ssize_t n;
    if (argc != 2 || inet_pton(AF_INET, argv[1], &to.sin_addr) != 1) return 1;
    while ((s = socket(AF_INET, SOCK_STREAM, 0)) >= 0 && connect(s, (struct sockaddr *)&to, sizeof(to))) {
        close(s);
        sleep(1);
    }
    setsockopt(s, IPPROTO_TCP, TCP_NODELAY, &on, sizeof(on));
    while ((n = read(s, text, sizeof(text))) > 0)
        if (write(s, text, n) != n) return 1;
    return 0;
}
"""


def enter_network():
    """Start this script again in a network of its own. The address of the server exists only there."""
    if os.environ.get("CRANOS_TEST_NETWORK") != "1":
        os.environ["CRANOS_TEST_NETWORK"] = "1"
        os.execvp("unshare", ["unshare", "--map-current-user", "--net", "--keep-caps", sys.executable, *sys.argv])
    subprocess.run(["ip", "link", "set", "lo", "up"], check=True)
    subprocess.run(["ip", "address", "add", f"{SERVER}/32", "dev", "lo"], check=True)


def echoes(server):
    """Send packets to the guest. Return the times to their echo in ms, after a pause and in a series."""
    guest, _ = server.accept()
    guest.settimeout(20)
    guest.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

    def echo():
        start = time.monotonic()
        guest.sendall(b"packet")
        assert guest.recv(64) == b"packet", "the guest ended the connection"
        return (time.monotonic() - start) * 1000

    def after(pause):
        time.sleep(pause)
        return echo()

    with guest:
        echo()
        # The pauses differ, so the packets meet each part of a period of the guest.
        return [after(3 + i / 300) for i in range(12)], [echo() for _ in range(500)]


def fixture(tmp, source):
    # Never edit the original installation.
    image = tmp / "desktop.img"
    subprocess.run(["cp", "--sparse=always", source, image], check=True)
    subprocess.run(["cc", "-O2", "-Wall", "-Wextra", "-Werror", "-static", "-x", "c", "-", "-o", tmp / "echo"],
                   input=ECHO, text=True, check=True)
    commands = ["write echo /echo", "sif /echo mode 0100755"]
    for name, command in APPS.items():
        (tmp / f"{name}.sh").write_text(command + "\n")
        commands += [f"rm /apps/{name}.sh", f"write {name}.sh /apps/{name}.sh", f"sif /apps/{name}.sh mode 0100755"]
    subprocess.run(["debugfs", "-w", "-f", "-", image], cwd=tmp, input="\n".join(commands) + "\n",
                   text=True, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return image


def numbers(tree, path=()):
    for key, value in tree.items():
        if isinstance(value, dict):
            yield from numbers(value, path + (key,))
        elif isinstance(value, int) and not isinstance(value, bool):
            yield "/".join(path + (key,)), value


def rates(d, seconds):
    """Read the counters twice and return the change per second."""
    def read():
        state = d.get("/vm/status")
        return time.monotonic(), dict(numbers({key: state[key] for key in ("smp_exits", "vcpu_pool")}))
    start, before = read()
    time.sleep(seconds)
    end, after = read()
    return {key: round((value - before.get(key, 0)) / (end - start)) for key, value in after.items()
            if value != before.get(key, 0)}


def exercise(port, tmp, seconds):
    server = socket.create_server((SERVER, 80))
    server.settimeout(100)
    d = Desktop(CranosClient("127.0.0.1", port), tmp)
    for _ in range(IDLE):
        start_entry(d, 0)
        time.sleep(3)
    time.sleep(20)
    idle = rates(d, seconds)
    print(f"{IDLE} idle programs, changes per second: {json.dumps(idle)}", flush=True)
    start_entry(d, 1)
    with server:
        return idle, *echoes(server)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    for option in ("efi", "image", "initrd"):
        p.add_argument("--" + option, required=True, type=Path)
    p.add_argument("--kernel", required=True, help="Linux kernel of the guests")
    p.add_argument("--work", type=Path, help="folder for the temporary disks")
    p.add_argument("--log", type=Path, help="copy the serial log to this file")
    p.add_argument("--seconds", type=int, default=20)
    p.add_argument("--only-measure", action="store_true", help="print the numbers of an older system")
    args = p.parse_args()
    enter_network()
    with tempfile.TemporaryDirectory(dir=args.work) as directory:
        tmp = Path(directory)
        image = fixture(tmp, args.image)
        build_gpt_ext4_disk(str(image), str(tmp / "data.img"), str(tmp / "root"), kernel=args.kernel)
        (tmp / "LINUX.CFG").write_text("desktop calc+audio+web Calculator\ndesktop echo+audio+web Echo\n")
        build_image(str(args.efi), str(tmp / "esp.img"), None,
                    extra_esp_files=[("LINUX.CFG", str(tmp / "LINUX.CFG")), ("CRANOSBL.CPO", str(args.initrd))],
                    net_cfg="ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3")
        try:
            idle, pauses, series = probe(
                tmp, tmp / "esp.img", model_disk=tmp / "data.img", memory_mib=10240, cpus=8, allow_web=True,
                audio_capture=tmp / "sound.wav", exercise=lambda port: exercise(port, tmp, args.seconds))
        finally:
            if args.log:
                shutil.copy(tmp / "serial.log", args.log)
    for name, values in (("after a pause of 3 s", pauses), ("in a series", series)):
        values.sort()
        print(f"echo of a packet {name}: median {statistics.median(values):.1f} ms, "
              f"90 % {values[len(values) * 9 // 10]:.1f} ms, longest {values[-1]:.1f} ms")
    if args.only_measure:
        return
    # Measured in an emulator with 8 processors, each program with sound and network:
    #   calls of one program per second: 2244 to 2393 before each guest asked less often, 513 to 518 after it.
    #   moves for one halt: 0.33 to 0.36 while each idle core woke for each timer, 0.15 to 0.21 with one alarm.
    calls = next(value for key, value in idle.items() if key.endswith("/vmmcall")) / IDLE
    moves = idle.get("vcpu_pool/migrations", 0) / next(value for key, value in idle.items() if key.endswith("/hlt"))
    print(f"{calls:.0f} calls per second from one idle program, {moves:.2f} moves to another core for one halt")
    assert calls < 1000, "an idle program asks CranOS too often"
    assert moves < 0.25, "a virtual CPU goes to another core too often"
    print(f"PASS {IDLE} idle programs and the echo of each packet")


if __name__ == "__main__":
    main()
