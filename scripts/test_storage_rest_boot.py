#!/usr/bin/env python3
"""The storage service rests until its next request (#415 point 94).

rest    Nobody asks the service for 20 s. The test prints how often its guest stops for CranOS. The journal of a
        volume must still reach the disk during a rest, because Linux does this by itself. Then a person ejects
        the disks, starts the service and ejects them again. Each eject meets a service that rests.
time    A program makes folders in its home, first after a rest and then in a row. The test prints the time of
        one request in microseconds.
cache   A program writes and reads a file of 256 MiB in its home, so the service keeps it in memory. The service has to
        give the memory back while the program goes on. It then holds less than 180 MiB. The test prints the longest
        request in this time and the time of a read before and after it.
ask     The same cache lies there, and then a program needs its memory. The service of this case looks at its cache
        only after an hour, so CranOS has to ask for the memory. The program goes on without a question to the person.
room    The same cache lies there while the first program stays open. Then the person starts a second program that has
        no room beside the cache.
full    The first program reads a file while a second one holds all free memory. The service stands still when it finds no
        memory for the file, and the desktop goes on. Then the person ends the second program. The same service goes on,
        and the first program gets its whole file.
eject   The same, and the person ejects the disks while the service stands still. It writes its last changes with the
        memory that it leaves to the programs that end, so the second program stays open.
limit   The same with the limit for the file cache, so the service never stands still. The first program gets its whole
        file while the second one holds all free memory, or it needs a block for itself and stands still until the
        second one ends. The cases full and eject have a service without this limit.
crash   The guest of the service ends during a rest. CranOS starts it again, and the next request works.
end     The service ends at the first request after a rest. The request fails at once.

`--no-check` prints the numbers without a limit, to compare another EFI file. `--service` takes a finished
STORAGE.CPO for the first three cases, for example one of an earlier version.

The test needs KVM with nested AMD SVM, Arch Linux packages for the guest image, guest kernels and a static libc.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
import secrets
import shutil
import subprocess
import tempfile
import time

from cranos_ctl import CranosClient
from fault_disk import FaultDisk
from linux_guest import start_entry, surfaces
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
# The computer of the case "ask" has 1,440 MiB free before the program starts.
ASK_MEMORY_MIB, ASK_BIG_MIB, TAKES_MIB, START_FREE_MIB = 2560, 600, 800, 1350
# The second program needs its own 1,024 MiB, the rest that the first one can still take and a reserve.
ROOM_MEMORY_MIB = 3840
# The service had 140 to 146 MiB here on 2026-12-28. It had 216 MiB when a guest got 128 MiB before its start.
AT_REST_MIB = 180
# CranOS starts a program only when it has memory for the open ones too, so both programs start before they take their
# 800 MiB. The second one comes last and finds too little.
FULL_MEMORY_MIB, SECOND_ROOM_MIB, HOLDS_AFTER = 3200, 1536, 20
# A program leaves 64 MiB to the devices of the guests and to the services.
LEFT_MIB = 66
# CranOS sends some requests by itself at the start.
REQUESTS = 15
TIMES = r"""
#define _GNU_SOURCE
#include <assert.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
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

static void hold(size_t mib) {
    volatile char *memory = malloc(mib * PIECE);
    assert(memory);
    for (size_t at = 0; at < mib * PIECE; at += 4096) memory[at] = 1;
}

/* The program needs more memory than CranOS has beside the file cache. */
static void take_memory(FILE *out) {
    /* Linux gives the pages of the file back to CranOS in this time. */
    sleep(5);
    long began = now_us();
    hold(TAKES_MIB);
    long took = now_us() - began;
    fprintf(out, "take %ld %ld %ld\n", took, took, took);
    /* The test looks at the memory of the service until the program ends. */
    sleep(6);
}

static void leave(const char *name) {
    int file = open(name, O_WRONLY | O_CREAT, 0644);
    assert(file >= 0 && close(file) == 0);
}

static void wait_for(const char *name) {
    while (access(name, F_OK) != 0) usleep(100000);
}

/* Linux keeps these single free pages and uses them first. It gives only free pieces of 2 MiB back to CranOS. */
#define FREE_MIB 32
static void keep_free_pages(void) {
    size_t size = 2 * FREE_MIB * PIECE;
    char *memory = mmap(NULL, size, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    assert(memory != MAP_FAILED);
    /* It fails on a Linux without huge pages. */
    (void)madvise(memory, size, MADV_NOHUGEPAGE);
    memset(memory, 1, size);
    for (size_t at = 0; at < size; at += 8192) assert(madvise(memory + at, 4096, MADV_DONTNEED) == 0);
}

/* The program starts to read when the other one stands still without memory. */
static void read_later(int file) {
    assert(posix_fadvise(file, 0, 0, POSIX_FADV_DONTNEED) == 0);
    leave("ready");
    wait_for("hold");
    hold(TAKES_MIB - 2 * FREE_MIB);
    keep_free_pages();
    leave("held");
    wait_for("go");
}

/* The memory of the program does not serve the read, so the service gets each request. */
static void read_all(const char *what, int file, FILE *out) {
    static char piece[PIECE] __attribute__((aligned(4096)));
    assert(posix_fadvise(file, 0, 0, POSIX_FADV_DONTNEED) == 0 && lseek(file, 0, SEEK_SET) == 0);
    long began = now_us();
    for (int at = 0; at < BIG_MIB; at++) {
        for (ssize_t got = 0, more; got < PIECE; got += more) assert((more = read(file, piece + got, PIECE - got)) > 0);
        assert(piece[0] == (char)at && piece[PIECE - 1] == (char)at);
    }
    long took = now_us() - began;
    fprintf(out, "%s %ld %ld %ld\n", what, took, took, took);
}

static int write_big(void) {
    static char piece[PIECE];
    int file = open("big", O_RDWR | O_CREAT, 0644);
    assert(file >= 0);
    for (int at = 0; at < BIG_MIB; at++) {
        memset(piece, at, PIECE);
        assert(write(file, piece, PIECE) == PIECE);
    }
    assert(fsync(file) == 0);
    return file;
}

static void fill_cache(FILE *out) {
    int file = write_big();
    read_all("read-cached", file, out);
    measure("work", 9000, 10000, out);
    read_all("read-again", file, out);
}

int main(int argc, char **argv) {
    assert(argc == 2 && chdir(getenv("HOME")) == 0);
    if (strcmp(argv[1], "hold") == 0) {
        sleep(HOLDS_AFTER);
        hold(TAKES_MIB);
        return pause();
    }
    sleep(3);
    FILE *out = fopen("times.new", "w");
    assert(out);
    if (strcmp(argv[1], "cache") == 0) {
        fill_cache(out);
    } else if (strcmp(argv[1], "ask") == 0 || strcmp(argv[1], "room") == 0) {
        read_all("read", write_big(), out);
        assert(posix_fadvise(open("big", O_RDONLY), 0, 0, POSIX_FADV_DONTNEED) == 0);
        if (argv[1][0] == 'a') take_memory(out);
        else sleep(5);
    } else if (strcmp(argv[1], "full") == 0) {
        int file = write_big();
        read_later(file);
        /* The file goes into the buffer without the memory of Linux. The program would wait for this memory itself. */
        int direct = open("big", O_RDONLY | O_DIRECT);
        assert(direct >= 0);
        read_all("read", direct, out);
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
SECOND = """#!/bin/bash
exec /usr/bin/xcalc -geometry 540x580+10+60
"""
HOLDS = PROGRAM.replace("CASE", "hold")


class Ejected(Exception):
    """The case ends with the eject."""


def memory(desktop):
    """The memory of the service and the free memory in MiB."""
    state = desktop.get("/vm/snapshots")
    return state["storage_service_bytes"] >> 20, state["free_bytes"] >> 20


def drawn(desktop):
    return sum(session["frames"] > 0 for session in desktop.get("/vm/window")["sessions"])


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


def times(args, tmp, service, case, memory_mib=8192, big_mib=BIG_MIB, start_free_mib=0, then=lambda desktop: None,
          second=SECOND, beside=lambda desktop, log: None):
    """Run the program of this case with `beside`, and `then` after its work. Return what the program measured, the memory of the
    service in MiB for each look and the messages of CranOS."""
    build_initrd(tmp / "CRANOSBL.CPO")
    build_guest(tmp / "guest.img", {case: PROGRAM.replace("CASE", "full" if case in ("eject", "limit") else case), "second": second}, ())
    subprocess.run(["cc", "-O2", "-Wall", "-Wextra", "-Werror", "-static", f"-DBIG_MIB={big_mib}",
                    f"-DTAKES_MIB={TAKES_MIB}", f"-DHOLDS_AFTER={HOLDS_AFTER}", "-x", "c", "-", "-o", tmp / "times"],
                   input=TIMES, text=True, check=True)
    subprocess.run(["debugfs", "-w", "-f", "-", tmp / "guest.img"], cwd=tmp, text=True, check=True, capture_output=True,
                   input="write times /usr/bin/home_times\nsif /usr/bin/home_times mode 0100755\n")
    # The volume gets the size of its files, so this one keeps the place for the program and for the file of the
    # closed programs.
    with (tmp / "space").open("wb") as file:
        file.truncate((big_mib + 320) << 20)
    build_ext4_with_files(tmp / "data.img", {
        "cranos_root/space": tmp / "space",
        "cranos_root/cranos/guest.img": tmp / "guest.img",
        "cranos_root/cranos/vmlinuz-cranos-app": args.app_kernel,
        "cranos_root/cranos/vmlinuz-cranos-storage": args.storage_kernel})
    (tmp / "LINUX.CFG").write_text(f"guest {case}+home=dir:/vol0/homes/times Times\nguest second Second\n")
    build_image(str(args.efi), str(tmp / "esp.img"), None, net_cfg=NET_CFG, extra_esp_files=[
        ("CRANOSBL.CPO", str(tmp / "CRANOSBL.CPO")), ("LINUX.CFG", str(tmp / "LINUX.CFG")), ("STORAGE.CPO", str(service))])
    memory = []
    proc, port, log = start_qemu(tmp, tmp / "esp.img", tmp / "data.img", cpus=8, memory_mib=memory_mib)
    try:
        client = CranosClient("127.0.0.1", port)
        desktop = Desktop(client, args.capture)
        deadline = time.monotonic() + 60
        while not desktop.get("/config").get("catalog"):
            assert time.monotonic() < deadline, "the program is not in the catalog"
            time.sleep(0.2)
        start(client)
        assert (reply := vfs(client, "unlink", "/vol0/space"))["ok"], reply
        # A small computer first saves its prepared Linux. Its memory is free after that.
        deadline = time.monotonic() + 60
        while desktop.get("/vm/snapshots")["free_bytes"] >> 20 < start_free_mib:
            assert time.monotonic() < deadline, "the prepared Linux keeps its memory"
            time.sleep(0.5)
        start_entry(desktop, 0, saved=True)
        beside(desktop, log)
        deadline = time.monotonic() + 240
        while not (said := vfs(client, "read", "/vol0/homes/times/times"))["ok"]:
            assert time.monotonic() < deadline, (said, vfs(client, "read", "/vol0/homes/times/error"))
            memory.append(desktop.get("/vm/snapshots")["storage_service_bytes"] >> 20)
            time.sleep(2)
        then(desktop)
        memory.append(desktop.get("/vm/snapshots")["storage_service_bytes"] >> 20)
    finally:
        proc.terminate()
        proc.wait(30)
        shutil.copyfile(log, args.capture / f"{case}.log")
        text = log.read_text(errors="replace")
    measured = {}
    for line in said["text"].splitlines():
        name, median, most, longest = line.split()
        measured[name] = int(longest)
        print(f"TIME {name}: median {median} us, nine of ten {most} us, longest {longest} us", flush=True)
    return measured, memory, text


def cache(args, tmp, service):
    measured, memory, _ = times(args, tmp, service, "cache")
    print(f"  the service had {memory} MiB", flush=True)
    if not args.no_check:
        assert max(memory) > BIG_MIB, "the service kept no files, so the test shows nothing"
        # The program reads the files again at the end, so the last value can be the highest one.
        fall = max(now - min(memory[at:]) for at, now in enumerate(memory))
        assert fall > BIG_MIB * 3 // 4, "the service gave no memory back"
        assert min(memory) < AT_REST_MIB, "the service holds blocks that it never used"
        assert measured["work"] < 500_000, measured


def most_at_request(text):
    """The memory of the service when CranOS asked for its cache. The limit then keeps the cache small."""
    return max(int(mib) for mib in re.findall(r"asks a storage service with (\d+) MiB", text))


def ask(args, tmp, service):
    measured, memory, text = times(args, tmp, service, "ask", ASK_MEMORY_MIB, ASK_BIG_MIB, START_FREE_MIB)
    said = [line for line in text.splitlines() if "for its file cache" in line or "stands still" in line]
    print(f"  the service had {memory} MiB", *said, sep="\n  ", flush=True)
    if not args.no_check:
        assert said and "stands still" not in " ".join(said), "the person got a question"
        assert most_at_request(text) > ASK_BIG_MIB // 2, "the service kept no files, so the test shows nothing"
        assert measured["take"] < 5_000_000, "the program waited for its memory"
        assert memory[-1] < AT_REST_MIB, "the cache stayed"


def room(args, tmp, service):
    def second(desktop):
        free = desktop.get("/vm/snapshots")["free_bytes"] >> 20
        began = time.monotonic()
        start_entry(desktop, 1)
        while drawn(desktop) < 2:
            assert time.monotonic() - began < 20, "the second program did not start"
            time.sleep(0.05)
        print(f"  the second program had {free} MiB and started after {time.monotonic() - began:.1f} s", flush=True)

    _, memory, text = times(args, tmp, service, "room", ROOM_MEMORY_MIB, ASK_BIG_MIB, then=second)
    print(f"  the service had {memory} MiB", flush=True)
    if not args.no_check:
        assert "for its file cache" in text, "the second program had room beside the cache, so the test shows nothing"
        assert most_at_request(text) > ASK_BIG_MIB // 2, "the service kept no files, so the test shows nothing"
        assert memory[-1] < AT_REST_MIB, "the cache stayed"


def full(args, tmp, service, case="full"):
    def answer(desktop, longest):
        began = time.monotonic()
        state = desktop.get("/storage/service")
        longest[0] = max(longest[0], time.monotonic() - began)
        return state

    def beside(desktop, log):
        client, longest = desktop.client, [0]
        said = lambda text: text in log.read_text(errors="replace")

        def wait(what, ready, seconds):
            deadline = time.monotonic() + seconds
            while not (found := ready()):
                assert time.monotonic() < deadline, f"{what}: {memory(desktop)}, {answer(desktop, longest)}"
                time.sleep(0.2)
            return found

        wait("the file", lambda: vfs(client, "stat", "/vol0/homes/times/ready")["ok"], 60)
        wait("the cache of the service", lambda: memory(desktop)[0] < AT_REST_MIB, 60)
        # Linux gives the pages of the file back in some seconds. The second program starts only with this room.
        wait("room for the second program", lambda: memory(desktop)[1] >= SECOND_ROOM_MIB, 60)
        before = answer(desktop, longest)["generation"]
        holder = start_entry(desktop, 1)
        wait("the picture of the second program", lambda: drawn(desktop) > 1, 20)
        assert vfs(client, "write", "/vol0/homes/times/hold", "")["ok"]
        wait("the memory of the first program", lambda: vfs(client, "stat", "/vol0/homes/times/held")["ok"], HOLDS_AFTER - 2)
        wait("the full memory", lambda: memory(desktop)[1] <= LEFT_MIB, 60)
        time.sleep(3)
        print(f"  the service has {memory(desktop)[0]} MiB, {memory(desktop)[1]} MiB are free", flush=True)
        assert vfs(client, "write", "/vol0/homes/times/go", "")["ok"]
        if case == "limit":
            before_read, began = memory(desktop)[0], time.monotonic()
            done = lambda: vfs(client, "stat", "/vol0/homes/times/times")["ok"]
            # The reader can need a block for itself. It then stands still like each other program.
            waits = lambda: said("'Times' stands still")
            wait("the file of the reader", lambda: done() or waits(), 60)
            held, _ = memory(desktop)
            print(f"  the reader {'ended' if done() else 'needs memory of its own'} after {time.monotonic() - began:.1f} s. "
                  f"The service had {before_read} MiB and has {held} MiB. The desktop answers after {longest[0]:.3f} s at "
                  "most", flush=True)
            assert holder in surfaces(desktop.get("/vm/window")), "the second program ended"
            assert not said("[storage] the service stands still") and held <= before_read + 16, "the cache still grows"
            desktop.press(window=desktop.control(label="Second stands still", reachable=True)["window"], label="End It")
            wait("the file of the reader", done, 60)
            wait("the end of the limit", lambda: log.read_text(errors="replace").rfind("CranOS ends the limit") >
                 log.read_text(errors="replace").rfind("CranOS asks for the limit"), 60)
            ends.append((before, lambda: answer(desktop, longest)["generation"]))
            return
        wait("the pause", lambda: said("the service stands still") or said("ended without an unmount"), 30)
        longest[0], pause = 0, time.monotonic()
        with ThreadPoolExecutor(2) as pool:
            # A request in the pause waits for its end.
            waits = pool.submit(client.post_json, "/storage/vfs", dict(action="stat", path="/vol0/homes/times/ready", text=""),
                                timeout=90)
            stop = pool.submit(client.post_json, "/storage/service/stop", {}, timeout=90) if case == "eject" else None
            if case == "eject":
                code, reply = stop.result()
                print(f"  the eject ended after {time.monotonic() - pause:.1f} s: {code} {reply}", flush=True)
                if not args.no_check:
                    assert code == 200 and json.loads(reply)["ok"], reply
                    wait_stopped(client)
                    assert holder in surfaces(desktop.get("/vm/window")), "another program had to end"
                raise Ejected
            while time.monotonic() - pause < 5:
                state = answer(desktop, longest)
                time.sleep(0.1)
            print(f"  the service has {memory(desktop)[0]} MiB, {memory(desktop)[1]} MiB are free. The start {before} "
                  f"is {state}. The desktop answers after {longest[0]:.3f} s at most", flush=True)
            if not args.no_check:
                assert state["generation"] == before and longest[0] < 1, "the service ended or the desktop stood still"
                assert not waits.done(), "a request got its answer from a service that stands still"
            began = time.monotonic()
            # The first program can stand still too, and it has the same button.
            panel = desktop.control(label="Second stands still", reachable=True)["window"]
            desktop.press(window=panel, label="End It")
            wait("the end of the second program", lambda: holder not in surfaces(desktop.get("/vm/window")), 60)
            print(f"  the second program ended after {time.monotonic() - began:.1f} s", flush=True)
            code, reply = waits.result()
            print(f"  the request that waited: {code} {reply}", flush=True)
            assert json.loads(reply)["ok"], reply
        wait("the end of the pause", lambda: said("the service has memory and goes on"), 20)
        ends.append((before, lambda: answer(desktop, longest)["generation"]))

    ends = []
    same = []
    try:
        _, _, text = times(args, tmp, service, case, FULL_MEMORY_MIB, ASK_BIG_MIB, START_FREE_MIB,
                           then=lambda _: same.extend(before == now() for before, now in ends),
                           second=HOLDS, beside=beside)
    except Ejected:
        return
    print(*[f"  {line}" for line in text.splitlines()
            if "[storage] the service" in line or "the limit of the file cache" in line], sep="\n", flush=True)
    assert same == [True], "another service read the end of the file"


CASES = {"rest": (rest, ()), "time": (lambda args, tmp, service: times(args, tmp, service, "time"), ()),
         "cache": (cache, ()), "ask": (ask, ("-DCACHE_REST_S=3600",)),
         "room": (room, ("-DCACHE_REST_S=3600",)),
         "full": (full, ("-DCACHE_REST_S=5", "-DSTORAGE_TEST_NO_LIMIT")),
         "eject": (lambda args, tmp, service: full(args, tmp, service, "eject"),
                   ("-DCACHE_REST_S=5", "-DSTORAGE_TEST_NO_LIMIT")),
         "limit": (lambda args, tmp, service: full(args, tmp, service, "limit"), ("-DCACHE_REST_S=5",)),
         "crash": (crash, (f"-DSTORAGE_TEST_CRASH_ASLEEP={CRASH_AFTER}",)),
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
            if case in ("time", "cache", "ask", "room", "full", "eject", "limit"):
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
