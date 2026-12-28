#!/usr/bin/env python3
"""The storage service rests until its next request (#415 point 94).

rest    Nobody asks the service for 20 s. The test prints how often its guest stops for CranOS. The journal of a
        volume must still reach the disk during a rest, because Linux does this by itself. Then a person ejects
        the disks, starts the service and ejects them again. Each eject meets a service that rests.
time    A program makes folders in its home, first after a rest and then in a row. The test prints the time of
        one request in microseconds.
cache   A program writes and reads a file of 256 MiB in its home, so the service keeps it in memory. The service has to
        give the memory back while the program goes on. It then holds less than 128 MiB. The test prints the longest
        request in this time and the time of a read before and after it.
crash   The guest of the service ends during a rest. CranOS starts it again, and the next request works.
end     The service ends at the first request after a rest. The request fails at once.

`--no-check` prints the numbers without a limit, to compare another EFI file. `--service` takes a finished
STORAGE.CPO for the first three cases, for example one of an earlier version.

The test needs KVM with nested AMD SVM, Arch Linux packages for the guest image, guest kernels and a static libc.
"""
import argparse
import json
from pathlib import Path
import secrets
import shutil
import subprocess
import tempfile
import time

from cranos_ctl import CranosClient
from fault_disk import FaultDisk
from linux_guest import start_entry
from make_usb_image import build_image
from test_ext4_boot import build_gpt_ext4_disk
from test_home_files_boot import build_guest
from test_pooled_vfs_boot import NET_CFG, Desktop, build_initrd, start_qemu
from test_storage_faults_boot import BUILD, next_start, start, vfs, wait_stopped
from test_task_boot import probe
from test_uefi_vm_boot import build_ext4_with_files

# The service asks again soon for 0.1 s after a request.
QUIET = 1
CRASH_AFTER = 8
BIG_MIB = 256
AT_REST_MIB = 128  # the service had 82 MiB here on 2026-12-28
# CranOS sends some requests by itself at the start.
REQUESTS = 15
TIMES = r"""
#define _GNU_SOURCE
#include <assert.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>

static long now_us(void) {
    struct timespec t;
    clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1000000L + t.tv_nsec / 1000;
}

static int longer(const void *a, const void *b) {
    return (*(const long *)a > *(const long *)b) - (*(const long *)a < *(const long *)b);
}

static void measure(const char *what, int count, unsigned rest_us, FILE *out) {
    long *us = calloc(count, sizeof(*us));
    for (int i = 0; i < count; i++) {
        char name[64];
        snprintf(name, sizeof(name), "%s-%d", what, i);
        /* The rests differ, so the requests meet each part of a period of the service. */
        if (rest_us) usleep(rest_us + i * 137 % 4000);
        long began = now_us();
        assert(mkdir(name, 0755) == 0);
        us[i] = now_us() - began;
    }
    qsort(us, count, sizeof(*us), longer);
    fprintf(out, "%s %ld %ld %ld\n", what, us[count / 2], us[count * 9 / 10], us[count - 1]);
    free(us);
}

#define PIECE (1 << 20)

/* The memory of the program does not serve the read, so the service gets each request. */
static void read_all(const char *what, int file, FILE *out) {
    static char piece[PIECE];
    assert(posix_fadvise(file, 0, 0, POSIX_FADV_DONTNEED) == 0 && lseek(file, 0, SEEK_SET) == 0);
    long began = now_us();
    for (int at = 0; at < BIG_MIB; at++) {
        for (ssize_t got = 0, more; got < PIECE; got += more) assert((more = read(file, piece + got, PIECE - got)) > 0);
        assert(piece[0] == (char)at && piece[PIECE - 1] == (char)at);
    }
    long took = now_us() - began;
    fprintf(out, "%s %ld %ld %ld\n", what, took, took, took);
}

static void fill_cache(FILE *out) {
    static char piece[PIECE];
    int file = open("big", O_RDWR | O_CREAT, 0644);
    assert(file >= 0);
    for (int at = 0; at < BIG_MIB; at++) {
        memset(piece, at, PIECE);
        assert(write(file, piece, PIECE) == PIECE);
    }
    assert(fsync(file) == 0);
    read_all("read-cached", file, out);
    measure("work", 9000, 10000, out);
    read_all("read-again", file, out);
}

int main(int argc, char **argv) {
    assert(argc == 2 && chdir(getenv("HOME")) == 0);
    sleep(3);
    FILE *out = fopen("times.new", "w");
    assert(out);
    if (strcmp(argv[1], "cache") == 0) {
        fill_cache(out);
    } else {
        measure("rest", 100, 300000, out);
        measure("short", 100, 20000, out);
        measure("row", 1000, 0, out);
    }
    return fclose(out) || rename("times.new", "times");
}
"""
PROGRAM = """#!/bin/bash
/usr/bin/home_times CASE 2>"$HOME/error" &
exec /usr/bin/xcalc -geometry 540x580+10+60
"""


def status(client):
    state = json.loads(client.get("/vm/status")[0])
    return time.monotonic(), {**state["smp_exits"], **state["vcpu_pool"]}


def eject(client):
    time.sleep(QUIET)
    began = time.monotonic()
    reply = json.loads(client.post_json("/storage/service/stop", {}, timeout=60)[1])
    took = time.monotonic() - began
    assert reply["ok"], reply
    wait_stopped(client)
    print(f"  an eject during a rest took {took * 1000:.0f} ms", flush=True)
    assert took < 2, took


def rest(client, disk, check):
    start(client)
    assert vfs(client, "write", "/vol0/kept", "saved during the rest")["ok"]
    flushes = disk.count["flush"]
    time.sleep(8)
    print(f"  the journal sent {disk.count['flush'] - flushes} flushes during a rest", flush=True)
    assert disk.count["flush"] > flushes, "a written file did not reach the disk during a rest"
    began, before = status(client)
    time.sleep(20)
    ended, after = status(client)
    rates = {key: round((value - before.get(key, 0)) / (ended - began), 1) for key, value in after.items()}
    print(f"REST in a second: {json.dumps({key: value for key, value in rates.items() if value > 0})}", flush=True)
    if check:
        assert rates["vmmcall"] < 5 and rates["hlt"] < 40, rates
    eject(client)
    start(client)
    assert vfs(client, "stat", "/vol0/kept")["ok"]
    eject(client)


def crash(client, _disk, _check):
    start(client)
    assert vfs(client, "write", "/vol0/kept", "before the crash")["ok"]
    # Linux keeps new data in memory for up to 30 s. An eject brings it to the disk.
    eject(client)
    began = time.monotonic()
    first = start(client)
    time.sleep(max(0, CRASH_AFTER + 2 - (time.monotonic() - began)))
    second = next_start(client, first)
    read = vfs(client, "read", "/vol0/kept")
    assert read["ok"] and read["text"] == "before the crash", read
    print(f"  start {first} ended during a rest, start {second} answers", flush=True)
    assert second > first, (first, second)
    eject(client)


def end(client, _disk, _check):
    first = start(client)
    written = vfs(client, "write", "/vol0/kept", "before the end")
    assert written["ok"], written
    reply = {"ok": True}
    asked = 0
    while reply["ok"] and asked <= REQUESTS:
        time.sleep(QUIET)
        began = time.monotonic()
        reply = vfs(client, "stat", "/vol0/kept")
        asked += 1
    waited = time.monotonic() - began
    print(f"  request {asked} after a rest failed after {waited:.2f} s: {reply}", flush=True)
    assert not reply["ok"] and waited < 2, (waited, reply)
    assert next_start(client, first) > first
    read = vfs(client, "read", "/vol0/kept")
    assert read["ok"] and read["text"] == "before the end", read


def times(args, tmp, service, case):
    """Run the program of this case. Return what it measured and the memory of the service in MiB for each look."""
    build_initrd(tmp / "CRANOSBL.CPO")
    build_guest(tmp / "guest.img", {case: PROGRAM.replace("CASE", case)}, ())
    subprocess.run(["cc", "-O2", "-Wall", "-Wextra", "-Werror", "-static", f"-DBIG_MIB={BIG_MIB}", "-x", "c", "-",
                    "-o", tmp / "times"], input=TIMES, text=True, check=True)
    subprocess.run(["debugfs", "-w", "-f", "-", tmp / "guest.img"], cwd=tmp, text=True, check=True, capture_output=True,
                   input="write times /usr/bin/home_times\nsif /usr/bin/home_times mode 0100755\n")
    # The volume gets the size of its files, so this one keeps the place for the program.
    with (tmp / "space").open("wb") as file:
        file.truncate((BIG_MIB + 64) << 20)
    build_ext4_with_files(tmp / "data.img", {
        "cranos_root/space": tmp / "space",
        "cranos_root/cranos/guest.img": tmp / "guest.img",
        "cranos_root/cranos/vmlinuz-cranos-app": args.app_kernel,
        "cranos_root/cranos/vmlinuz-cranos-storage": args.storage_kernel})
    (tmp / "LINUX.CFG").write_text(f"guest {case}+home=dir:/vol0/homes/times Times\n")
    build_image(str(args.efi), str(tmp / "esp.img"), None, net_cfg=NET_CFG, extra_esp_files=[
        ("CRANOSBL.CPO", str(tmp / "CRANOSBL.CPO")), ("LINUX.CFG", str(tmp / "LINUX.CFG")), ("STORAGE.CPO", str(service))])
    memory = []
    proc, port, log = start_qemu(tmp, tmp / "esp.img", tmp / "data.img", cpus=8)
    try:
        client = CranosClient("127.0.0.1", port)
        desktop = Desktop(client, args.capture)
        deadline = time.monotonic() + 60
        while not desktop.get("/config").get("catalog"):
            assert time.monotonic() < deadline, "the program is not in the catalog"
            time.sleep(0.2)
        start(client)
        assert (reply := vfs(client, "unlink", "/vol0/space"))["ok"], reply
        start_entry(desktop, 0, saved=True)
        deadline = time.monotonic() + 240
        while not (said := vfs(client, "read", "/vol0/homes/times/times"))["ok"]:
            assert time.monotonic() < deadline, (said, vfs(client, "read", "/vol0/homes/times/error"))
            memory.append(desktop.get("/vm/snapshots")["storage_service_bytes"] >> 20)
            time.sleep(2)
    finally:
        proc.terminate()
        proc.wait(30)
        shutil.copyfile(log, args.capture / f"{case}.log")
    measured = {}
    for line in said["text"].splitlines():
        name, median, most, longest = line.split()
        measured[name] = int(longest)
        print(f"TIME {name}: median {median} us, nine of ten {most} us, longest {longest} us", flush=True)
    return measured, memory


def cache(args, tmp, service):
    measured, memory = times(args, tmp, service, "cache")
    print(f"  the service had {memory} MiB", flush=True)
    if not args.no_check:
        most = memory.index(max(memory))
        assert memory[most] > BIG_MIB, "the service kept no files, so the test shows nothing"
        assert min(memory[most:]) < memory[most] - BIG_MIB * 3 // 4, "the service gave no memory back"
        assert min(memory) < AT_REST_MIB, "the service holds blocks that it never used"
        assert measured["work"] < 500_000, measured


CASES = {"rest": (rest, ()), "time": (lambda args, tmp, service: times(args, tmp, service, "time"), ()),
         "cache": (cache, ()), "crash": (crash, (f"-DSTORAGE_TEST_CRASH_ASLEEP={CRASH_AFTER}",)),
         "end": (end, (f"-DSTORAGE_TEST_EXIT_AFTER={REQUESTS}",))}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("efi", "app-kernel", "storage-kernel", "capture"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--case", choices=CASES, help="run one case")
    parser.add_argument("--service", type=Path, help="a finished STORAGE.CPO for the cases rest and time")
    parser.add_argument("--no-check", action="store_true", help="only print the numbers")
    args = parser.parse_args()
    args.capture.mkdir(parents=True, exist_ok=True)
    for case, (exercise, flags) in CASES.items():
        if args.case not in (None, case):
            continue
        with tempfile.TemporaryDirectory(prefix="cranos-rest-") as directory:
            tmp = Path(directory)
            service = tmp / "storage.cpio"
            if args.service and not flags:
                shutil.copyfile(args.service, service)
            else:
                subprocess.run(["bash", BUILD, service, *flags], check=True, stdout=subprocess.DEVNULL)
            if case in ("time", "cache"):
                exercise(args, tmp, service)
                print(f"PASS {case}", flush=True)
                continue
            (tmp / "files.img").write_bytes(b"\0" * (1 << 20))
            build_gpt_ext4_disk(str(tmp / "files.img"), str(tmp / "data.img"), str(tmp / "root"),
                                kernel=str(args.storage_kernel))
            token = secrets.token_hex(32)
            build_image(str(args.efi), str(tmp / "esp.img"), None, token=token,
                        extra_esp_files=[("STORAGE.CPO", str(service))],
                        net_cfg="ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3")
            disk = FaultDisk(tmp / "data.img", tmp / "disk")
            try:
                probe(tmp, tmp / "esp.img", model_disk=disk.uri, cpus=4, console_token=token,
                      exercise=lambda port: exercise(CranosClient("127.0.0.1", port, token=token), disk,
                                                     not args.no_check))
            finally:
                shutil.copyfile(tmp / "serial.log", args.capture / f"{case}.log")
        print(f"PASS {case}", flush=True)


if __name__ == "__main__":
    main()
