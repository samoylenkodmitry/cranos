#!/usr/bin/env python3
"""A program does not wait while the driver ends its device and its instance, see virgl-end-thread.patch.

The test puts its own driver before the real one. This driver needs half a second for each end, and it notes each call.

    python3 test_end_thread.py SERVICE [--driver-files ICD.json]
"""
import argparse
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

from test_parked_card import DEVICE, INSTANCE, OP_CLIENT_CLOSE, Program, Service, u32, u64
from test_ready_instance import wait_for
from test_worker_users import family

SLOW = r"""
#include <dlfcn.h>
#include <fcntl.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>

typedef void (*call)(void);
typedef call (*lookup)(void *owner, const char *name);
static lookup device_calls;
static int (*new_instance)(const void *, const void *, void **);
static int (*new_device)(void *, const void *, const void *, void **);
static void (*end_instance)(void *, const void *);
static void (*end_device)(void *, const void *);

static void note(const char *what) {
    char line[64];
    int size = snprintf(line, sizeof(line), "%d %s\n", getpid(), what);
    int fd = open(getenv("SLOW_NOTES"), O_WRONLY | O_APPEND);
    if (fd < 0 || write(fd, line, size) != size) abort();
    close(fd);
}
static int first_instance(const void *info, const void *memory, void **out) {
    note("new instance");
    return new_instance(info, memory, out);
}
static int first_device(void *card, const void *info, const void *memory, void **out) {
    note("new device");
    return new_device(card, info, memory, out);
}
static void last_instance(void *instance, const void *memory) {
    usleep(500000);
    end_instance(instance, memory);
    note("end instance");
}
static void last_device(void *device, const void *memory) {
    usleep(500000);
    end_device(device, memory);
    note("end device");
}
static call of_device(void *device, const char *name) {
    call real = device_calls(device, name);
    if (!real || strcmp(name, "vkDestroyDevice")) return real;
    end_device = (void *)real;
    return (call)last_device;
}
static void *driver(const char *name) {
    static void *file;
    if (!file && !(file = dlopen(getenv("SLOW_DRIVER"), RTLD_NOW | RTLD_LOCAL))) abort();
    return dlsym(file, name);
}
call vk_icdGetInstanceProcAddr(void *instance, const char *name) {
    call real = ((lookup)driver("vk_icdGetInstanceProcAddr"))(instance, name);
    if (!real) return real;
    if (!strcmp(name, "vkCreateInstance")) return new_instance = (void *)real, (call)first_instance;
    if (!strcmp(name, "vkDestroyInstance")) return end_instance = (void *)real, (call)last_instance;
    if (!strcmp(name, "vkCreateDevice")) return new_device = (void *)real, (call)first_device;
    if (!strcmp(name, "vkDestroyDevice")) return end_device = (void *)real, (call)last_device;
    if (!strcmp(name, "vkGetDeviceProcAddr")) return device_calls = (void *)real, (call)of_device;
    return real;
}
call vk_icdGetPhysicalDeviceProcAddr(void *instance, const char *name) {
    lookup real = driver("vk_icdGetPhysicalDeviceProcAddr");
    return real ? real(instance, name) : NULL;
}
int vk_icdNegotiateLoaderICDInterfaceVersion(unsigned *version) {
    return ((int (*)(unsigned *))driver("vk_icdNegotiateLoaderICDInterfaceVersion"))(version);
}
"""
END_DEVICE, END_INSTANCE = u32(12, 0) + u64(DEVICE, 0), u32(1, 0) + u64(INSTANCE, 0)


def slow_driver(folder, driver_files):
    """The variables for a Vulkan loader that finds the slow driver."""
    icd = json.loads(Path(driver_files).read_text())
    source, target, files, notes = (Path(folder, name) for name in ("slow.c", "slow.so", "slow.json", "notes"))
    source.write_text(SLOW)
    subprocess.run(["cc", "-shared", "-fPIC", source, "-o", target], check=True)
    real, icd["ICD"]["library_path"] = icd["ICD"]["library_path"], str(target)
    files.write_text(json.dumps(icd))
    notes.touch()
    for path, mode in (Path(folder), 0o755), (target, 0o755), (files, 0o644), (notes, 0o666):
        path.chmod(mode)
    return notes, dict(os.environ, VK_DRIVER_FILES=str(files), SLOW_DRIVER=real, SLOW_NOTES=str(notes))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("service")
    parser.add_argument("--driver-files")
    args = parser.parse_args()
    software = sorted(Path("/usr/share/vulkan/icd.d").glob("lvp_icd*.json"))
    with tempfile.TemporaryDirectory(prefix="cranos-slow-") as folder:
        notes, env = slow_driver(folder, args.driver_files or software[0])
        service = Service(args.service, env)

        def calls(number):
            """What the driver did in the process that made the device of this program."""
            lines = [line.split(" ", 1) for line in notes.read_text().splitlines()]
            owner = [pid for pid, what in lines if what == "new device"]
            owners = list(dict.fromkeys(owner))
            return [what for pid, what in lines if pid == owners[number]]

        def timed(program, *commands):
            started = time.monotonic()
            program.submit(*commands)
            program.wait(0)
            return time.monotonic() - started

        first = Program(service, 1)
        first.start(1 << 20)
        before = calls(0)
        took = timed(first, END_DEVICE)
        assert took < 0.3 and calls(0) == before, f"the program waits {took:.2f} s for the end of its device"
        took = timed(first, first.new_device())
        assert took > 0.3 and calls(0) == before + ["end device", "new device"], calls(0)
        print("PASS a program goes on at once, and its next device comes after the end of the last one")

        before = calls(0)
        took = timed(first, END_DEVICE, END_INSTANCE)
        assert took < 0.3 and calls(0) == before, f"the program waits {took:.2f} s for the end of its instance"
        took = timed(first, first.new_instance())
        assert took > 0.8 and calls(0) == before + ["end device", "end instance", "new instance"], calls(0)
        print("PASS the driver ends the device before the instance, and the next instance comes after both")

        second = Program(service, 2)
        second.start(1 << 20)
        assert timed(second, END_DEVICE, END_INSTANCE) < 0.3
        workers = family(second.worker)
        second.leave()
        second.ask(OP_CLIENT_CLOSE)
        wait_for("end of the worker", lambda: not any(Path(f"/proc/{pid}/task").exists() for pid in workers))
        third = Program(service, 3)
        third.start(1 << 20)
        third.draw(4, 1 << 20, 7)
        third.check(4, 1 << 20, 7)
        print("PASS a program can leave during the end of its device, and the next one draws")
        service.close()


if __name__ == "__main__":
    main()
