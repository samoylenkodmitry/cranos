#!/usr/bin/env python3
"""A Linux program that waits must use no core, and each wake must reach it in time.

One calculator waits. Its virtual CPUs may use a part of a core only. Then a second program stays on the
first virtual CPU, because that one gets the interrupts of the devices. It sleeps, does one thing and
sleeps again. The things are a timer, a read of the disk, a save to its home and a page from the network.
The keys go to the calculator. A lost wake shows as a long time.

The host needs KVM with nested AMD SVM. The image comes from scripts/linux_app/build.py with --calculator,
--web and --audio.
"""
import argparse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import os
from pathlib import Path
import shutil
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from urllib.parse import parse_qsl, urlsplit

from cranos_ctl import CranosClient
from linux_guest import start_entry
from make_usb_image import build_image
from test_pooled_vfs_boot import build_data_disk
from test_rust_app import Desktop
from test_task_boot import probe

SERVER = "9.9.9.5"  # A guest can reach a public address only. The test runs in a network of its own.
CALCULATOR = "exec /usr/bin/xcalc -geometry 540x580+285+60"
APPS = {"calc": CALCULATOR, "wakes": f"/mnt/wakes {SERVER} &\n{CALCULATOR}"}
KINDS = "timer", "disk", "home", "page"
ROUNDS = 30
WAKES = r"""
#define _GNU_SOURCE
#include <arpa/inet.h>
#include <fcntl.h>
#include <sched.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <unistd.h>
static double now(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}
static int page(const char *server, const char *path) {
    struct sockaddr_in to = {.sin_family = AF_INET, .sin_port = htons(80)};
    char text[512];
    int s = socket(AF_INET, SOCK_STREAM, 0);
    inet_pton(AF_INET, server, &to.sin_addr);
    if (s < 0 || connect(s, (struct sockaddr *)&to, sizeof(to))) {
        if (s >= 0) close(s);
        return -1;
    }
    int n = snprintf(text, sizeof(text), "GET %s HTTP/1.0\r\n\r\n", path);
    if (write(s, text, n) != n) n = -1;
    while (n > 0) n = read(s, text, sizeof(text));
    close(s);
    return n;
}
static int save(void) {
    char path[256], text[4096];
    snprintf(path, sizeof(path), "%s/wake.txt", getenv("HOME"));
    memset(text, 'x', sizeof(text));
    int f = open(path, O_CREAT | O_WRONLY | O_TRUNC, 0644);
    int bad = f < 0 || write(f, text, sizeof(text)) != sizeof(text) || fsync(f);
    if (f >= 0) close(f);
    return bad ? -1 : 0;
}
int main(int argc, char **argv) {
    cpu_set_t first;
    char path[128];
    void *block;
    if (argc != 2 || posix_memalign(&block, 4096, 4096)) return 1;
    CPU_ZERO(&first);
    CPU_SET(0, &first);
    if (sched_setaffinity(0, sizeof(first), &first)) return 1;
    int disk = open("/dev/vda", O_RDONLY | O_DIRECT);
    while (page(argv[1], "/first") < 0) sleep(1);
    for (;;) {
        for (int kind = 0; kind < 4; kind++) {
            int bad = 0;
            usleep(200000 + rand() % 100000);
            double start = now();
            if (kind == 0) usleep(20000);
            if (kind == 1) bad = pread(disk, block, 4096, (off_t)(rand() % 16384) * 4096) != 4096;
            if (kind == 2) bad = save();
            if (kind == 3) bad = page(argv[1], "/page") < 0;
            double ms = now() - start - (kind ? 0 : 20);
            snprintf(path, sizeof(path), "/wake?kind=%d&ms=%.3f", kind, bad ? -1 : ms);
            page(argv[1], path);
        }
    }
}
"""


def enter_network():
    """Start this script again in a network of its own. The address of the server exists only there."""
    if os.environ.get("CRANOS_TEST_NETWORK") != "1":
        os.environ["CRANOS_TEST_NETWORK"] = "1"
        os.execvp("unshare", ["unshare", "--map-current-user", "--net", "--keep-caps", sys.executable, *sys.argv])
    subprocess.run(["ip", "link", "set", "lo", "up"], check=True)
    subprocess.run(["ip", "address", "add", f"{SERVER}/32", "dev", "lo"], check=True)


def serve():
    """Answer each page. Return the times that the program reports."""
    times = {kind: [] for kind in KINDS}

    class Pages(BaseHTTPRequestHandler):
        def log_message(self, *args):
            pass

        def do_GET(self):
            report = dict(parse_qsl(urlsplit(self.path).query))
            if report:
                times[KINDS[int(report["kind"])]].append(float(report["ms"]))
            # One write is one packet. With two, the emulator holds the second one up to 200 ms.
            self.wfile.write(b"HTTP/1.0 200 OK\r\nContent-Length: 2\r\n\r\nok")

    server = ThreadingHTTPServer((SERVER, 80), Pages)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return times


def fixture(tmp, source):
    # Never edit the original installation.
    image = tmp / "desktop.img"
    subprocess.run(["cp", "--sparse=always", source, image], check=True)
    subprocess.run(["cc", "-O2", "-Wall", "-Wextra", "-Werror", "-static", "-x", "c", "-", "-o", tmp / "wakes"],
                   input=WAKES, text=True, check=True)
    commands = ["write wakes /wakes", "sif /wakes mode 0100755"]
    for name, command in APPS.items():
        (tmp / f"{name}.sh").write_text(command + "\n")
        commands += [f"rm /apps/{name}.sh", f"write {name}.sh /apps/{name}.sh", f"sif /apps/{name}.sh mode 0100755"]
    subprocess.run(["debugfs", "-w", "-f", "-", image], cwd=tmp, input="\n".join(commands) + "\n",
                   text=True, check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return image


def idle(d, seconds):
    """How many cores the guests use, and how often in a second a halted virtual CPU goes on at once."""
    def read():
        state = d.get("/vm/status")
        return time.monotonic(), state["vcpu_pool"]["guest_us"], state["smp_exits"]["halt_wake"]
    before = read()
    time.sleep(seconds)
    passed, cores, wakes = (b - a for a, b in zip(before, read()))
    return cores / passed / 1e6, wakes / passed


def keys(d, count):
    """The time from a key to its picture, in milliseconds. The program sleeps before each key."""
    times = []
    # The keys go to the program below the pointer. This point is the number field of the calculator.
    d.post("/input", dict(type="mouse", x=950, y=275))
    d.post("/input", dict(type="key", code="5"))
    for _ in range(count):
        time.sleep(0.4)
        before = d.get("/vm/window")["frames"]
        began = time.monotonic()
        d.post("/input", dict(type="key", code="n"))  # Changes the sign of the number.
        while d.get("/vm/window")["frames"] == before:
            assert time.monotonic() - began < 5, "the program does not answer to a key"
        times.append((time.monotonic() - began) * 1000)
    return times


def exercise(port, tmp, seconds):
    times = serve()
    d = Desktop(CranosClient("127.0.0.1", port), tmp)
    start_entry(d, 0)
    time.sleep(20)
    cores, wakes = idle(d, seconds)
    print(f"one waiting program uses {cores:.2f} cores, a halted CPU goes on {wakes:.0f} times in a second", flush=True)
    pressed = keys(d, ROUNDS)
    start_entry(d, 1, saved=True)
    end = time.monotonic() + 200
    while len(times[KINDS[-1]]) < ROUNDS:
        assert time.monotonic() < end, ("the program does not go on", {k: len(v) for k, v in times.items()})
        time.sleep(1)
    return wakes, {"key": pressed, **times}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for option in ("efi", "image", "initrd", "storage-initrd", "app-kernel", "storage-kernel"):
        p.add_argument("--" + option, required=True, type=Path)
    p.add_argument("--work", type=Path, help="folder for the temporary disks")
    p.add_argument("--log", type=Path, help="copy the serial log to this file")
    p.add_argument("--seconds", type=int, default=20)
    p.add_argument("--only-measure", action="store_true", help="print the numbers of an older system")
    args = p.parse_args()
    enter_network()
    with tempfile.TemporaryDirectory(dir=args.work) as directory:
        tmp = Path(directory)
        image = fixture(tmp, args.image)
        (tmp / "extra" / "homes" / "wakes").mkdir(parents=True)
        build_data_disk(image, tmp / "data.img", tmp / "root", args.app_kernel, args.storage_kernel, tmp / "extra")
        (tmp / "LINUX.CFG").write_text("desktop calc+audio+web Calculator\n"
                                       "desktop wakes+audio+web+home=dir:/vol0/homes/wakes Wakes\n")
        build_image(str(args.efi), str(tmp / "esp.img"), None,
                    extra_esp_files=[("LINUX.CFG", str(tmp / "LINUX.CFG")), ("CRANOSBL.CPO", str(args.initrd)),
                                     ("STORAGE.CPO", str(args.storage_initrd))],
                    net_cfg="ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3")
        try:
            wakes, times = probe(
                tmp, tmp / "esp.img", model_disk=tmp / "data.img", memory_mib=10240, cpus=8, allow_web=True,
                audio_capture=tmp / "sound.wav", exercise=lambda port: exercise(port, tmp, args.seconds))
        finally:
            if args.log:
                shutil.copy(tmp / "serial.log", args.log)
    for kind, values in times.items():
        failed = sum(value < 0 for value in values)
        print(f"{kind:6} middle {statistics.median(values):8.2f} ms, longest {max(values):8.2f} ms, "
              f"{len(values)} times, {failed} failed")
        assert not failed, f"{kind} failed"
    if args.only_measure:
        return
    # Measured before the repair: WAKES_BEFORE times. The first virtual CPU did not sleep.
    assert wakes < 20_000, f"a halted CPU goes on {wakes:.0f} times in a second"
    for kind, values in times.items():
        assert max(values) < 1000, f"a wake for {kind} came after {max(values):.0f} ms"
    print("PASS a waiting program sleeps and each wake reaches it")


if __name__ == "__main__":
    main()
