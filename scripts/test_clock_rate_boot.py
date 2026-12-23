#!/usr/bin/env python3
"""Compare the clocks of CranOS and of its Linux programs with the clock of the host.

CranOS measures the rate of the TSC again after the boot. Linux takes the rate once, at its start, so a
program from a saved memory still knows the rate of that boot. Its clock must be right all the same.

--before takes an image with a wrong rate, for example one that multiplies the first rate by 1.05 and has
no second measurement. The first boot uses it, the second one has the image of --efi. This is the update
of a computer on which a program is closed.

The host needs KVM with nested AMD SVM, the libX11 headers and the two guest kernels.
"""
import argparse
from pathlib import Path
import shutil
import tempfile
import time

from make_usb_image import build_image
from test_close_copy_boot import PROGRAMS, Session, build_program_image, same, wait_for
from test_pooled_vfs_boot import NET_CFG, build_data_disk, build_initrd, build_storage_initrd
from test_task_boot import probe
from test_uefi_vm_boot import build_ext4_with_files

STORE_MIB = 1024
# The answer of the program goes through a file. The wrong rate should be at least 3 % off.
LIMIT = 0.015


def error(read, seconds):
    """Return the error of a clock as a share and the doubt of this measurement.

    `read` returns the milliseconds of the clock. The answer belongs to any time of the call.
    """

    def sample():
        # The shortest one of some calls has the best time.
        best = None
        for _ in range(5):
            began = time.monotonic()
            value = read()
            took = time.monotonic() - began
            if best is None or took < best[0]:
                best = (took, began + took / 2, value)
        return best

    took, began, first = sample()
    time.sleep(seconds)
    took_last, ended, last = sample()
    return (last - first) / 1000 / (ended - began) - 1, (took + took_last) / 2 / (ended - began)


def program_ms(session, program):
    before = session.report(program)
    session.key("F3")

    def checked():
        report = session.report(program)
        return report if report.get("checks") != before.get("checks") else None

    return int(wait_for("answer of the program", checked, 30, 0)["ms"])


def check_program(session, program, limit):
    share, doubt = error(lambda: program_ms(session, program), 30)
    print(f"  the clock of the program has an error of {share * 100:+.2f} % (doubt {doubt * 100:.2f} %)", flush=True)
    assert abs(share) < limit, f"the clock of the program is wrong by {share * 100:+.2f} %"


def check_desktop(session, limit):
    clock = session.desktop.get("/health").get("clock")
    if clock is None:
        return print("  this image does not show its clock", flush=True)
    share, doubt = error(lambda: session.desktop.get("/health")["clock"]["now_ns"] / 1e6, 60)
    print(f"  {clock}\n  the clock of CranOS has an error of {share * 1e6:+.0f} ppm (doubt {doubt * 1e6:.0f} ppm)",
          flush=True)
    assert doubt < 0.0005, "the answers take too long for this test"
    assert abs(share) < limit + doubt, f"the clock of CranOS is wrong by {share * 1e6:+.0f} ppm"
    return clock


def first_boot(session, wrong):
    check_desktop(session, 1 if wrong else 0.0002)
    surface, report = session.start("first")
    check_program(session, "first", 1 if wrong else LIMIT)
    report = close(session, surface)
    # After a power cut the home can lack the mark that belongs to the copy.
    session.desktop.post("/reboot", {})
    wait_for("restart", lambda: "[reboot] DMA quiesced" in session.text(), 60)
    return report


def close(session, surface):
    session.close("first", surface, 1000)
    session.wait_saved(1000)
    return session.report("first")


def second_boot(session, before):
    clock = check_desktop(session, 0.0002)
    assert clock["state"] == "corrected", clock
    for name in ("after the boot", "after one more close"):
        surface, report = session.start("first")
        same(report, before)
        check_program(session, "first", LIMIT)
        print(f"PASS the program goes on {name} and has the right time", flush=True)
        before = close(session, surface)
    session.start("second")
    check_program(session, "second", LIMIT)
    print("PASS a new program has the right time", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for option in ("efi", "app-kernel", "storage-kernel", "capture"):
        parser.add_argument("--" + option, required=True, type=Path)
    parser.add_argument("--before", type=Path, help="image with a wrong rate for the first boot")
    parser.add_argument("--work", type=Path, help="folder for the temporary disks")
    args = parser.parse_args()
    args.capture.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="cranos-clock-", dir=args.work) as directory:
        tmp = Path(directory)
        build_initrd(tmp / "CRANOSBL.CPO")
        build_storage_initrd(tmp / "STORAGE.CPO")
        build_program_image(tmp / "programs.img", 64)
        (tmp / "snapshots.img").write_bytes(b"\1" * (STORE_MIB << 20))
        build_data_disk(tmp / "programs.img", tmp / "data.img", tmp / "root", args.app_kernel, args.storage_kernel,
                        store=tmp / "snapshots.img")
        shutil.rmtree(tmp / "root")
        (tmp / "empty").touch()
        build_ext4_with_files(tmp / "homes.img", {"cranos_root/empty": tmp / "empty"})
        (tmp / "LINUX.CFG").write_text("".join(
            f"programs {name}+ram=512+home=dir:/vol1/{name} {label}\n" for name, label in PROGRAMS.items()))

        def boot(name, efi, case, *more):
            print(f"--- {name}", flush=True)
            build_image(str(efi), str(tmp / "esp.img"), None, net_cfg=NET_CFG, extra_esp_files=[
                (file, str(tmp / file)) for file in ("LINUX.CFG", "CRANOSBL.CPO", "STORAGE.CPO")])
            try:
                return probe(tmp, tmp / "esp.img", model_disk=tmp / "data.img", volumes=[tmp / "homes.img"],
                             memory_mib=8192, cpus=8,
                             exercise=lambda port: case(Session(port, tmp / "serial.log", args.capture), *more))
            finally:
                shutil.copyfile(tmp / "serial.log", args.capture / f"{name}.log")

        report = boot("first", args.before or args.efi, first_boot, args.before is not None)
        boot("second", args.efi, second_boot, report)
    print("PASS CLOCK RATE")


if __name__ == "__main__":
    main()
