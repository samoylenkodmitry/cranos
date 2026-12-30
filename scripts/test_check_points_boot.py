#!/usr/bin/env python3
"""Run check_points.py on a CranOS in an emulator, also with faults.

The disk has one program with a home. A person used CranOS before: a file lies beside the own folder of the check, and
the dock has other icons. All of this must be the same at the end. For the faults the client of the script changes the
state behind the back of a check, as a broken CranOS would. Then exactly the points of this check must fail.
The test runs on Linux with KVM and nested SVM. It needs no GPU. With --look-image the disk also has an image with a
program of GTK 3 that follows Dark and Light. The program has the name of the image. The emulator has no stored Windows,
so this program also takes the place of a Windows program. The start and the end of the real one need the hardware.
"""
import argparse
import json
from pathlib import Path
import shutil
import tempfile
import time

import check_points as c
from test_linux_base_boot import checkpoint
from test_pooled_vfs_boot import (
    NET_CFG, CranosClient, Desktop, build_data_disk, build_image, build_initrd, build_storage_initrd, build_test_image,
    start_qemu, vfs, wait_storage_ready,
)

NAME, HOME = "Folder", "/vol0/homes/one"
CATALOG = f"pvfs calc_persist+render=venus+home=dir:{HOME} {NAME}\npvfs calc_shared1 Plain\n"
POINTS = {point for _, _, points, wants in c.CHECKS if wants not in (("look",), ("windows",)) for point in points}
WINDOWS = ("--windows", "program.exe", "--disk", "disk")


class Fault(c.PointsClient):
    """Changes a request or an answer, as a broken CranOS would."""
    name = begun = None

    def post_json(self, path, obj, timeout=30):
        op, code = obj.get("op"), obj.get("code")
        if self.name == "text" and op == "put_back":
            own = obj["paths"][0].rpartition("/")[2]
            done = super().post_json(path, obj, timeout)
            time.sleep(1)
            super().post_json("/storage/vfs", dict(action="write", path=f"{self.folder}/{own}", text="other"))
            return done
        if self.name == "stop" and op == "copy":
            raise KeyboardInterrupt
        if self.name == "key" and code == "Home":
            return 200, "{}"
        if self.name == "switch":
            obj = {key: value for key, value in obj.items() if key != "keep_memory"}
        return super().post_json(path, obj, timeout)

    def get(self, path, timeout=20, headers=None):
        if self.name == "wait" and path == "/health":
            time.sleep(0.3)
        answer = super().get(path, timeout, headers)
        change = getattr(self, f"{self.name}_{path.strip('/').replace('/', '_')}", None)
        if not change:
            return answer
        body = json.loads(answer[0])
        change(body)
        return json.dumps(body).encode(), *answer[1:]

    def memory_vm_snapshots(self, body):
        """The memory of a closed program is lost."""
        for name in [s["name"] for s in body["snapshots"] if s["name"].startswith("app:")]:
            self.delete_copy(name.removeprefix("app:"))
        body["snapshots"], body["store"] = [], None

    def icon_config(self, body):
        body["dock"] = [item for item in body["dock"] if not item.startswith("container:")]

    def word_desktop_controls(self, body):
        body["controls"].append(dict(body["controls"][0], tag="", label="Compose Studio | Ring-3"))

    def service_storage_service(self, body):
        for partition in body["partitions"]:
            partition["owner"] = "kernel"

    def clock_health(self, body):
        """The clock gains 1 ms in each second."""
        now = body["clock"]["now_ns"]
        Fault.begun = Fault.begun or now
        body["clock"]["now_ns"] = now + (now - Fault.begun) // 1000


FAULTS = {"memory": {25, 26, 29, 30}, "switch": {88}, "icon": {7}, "text": {6}, "key": {28, 56, 57}, "word": {75, 78},
          "wait": {16}, "service": {22}, "clock": {33}}


def start_instead(m, _exe, _disk):
    m.instead, m.instead_host, _ = m.start("Follows")


def stop_instead(m):
    if surface := m.__dict__.pop("instead", None):
        m.end(surface, force=True)


c.Points.stored_windows, c.Points.windows_host = lambda m, disk: None, lambda m: m.instead_host
c.Points.start_windows, c.Points.stop_windows = start_instead, stop_instead


def run(port, folder, *more):
    """Return the exit code and the state of each point."""
    try:
        c.main(["--host", "127.0.0.1", "--port", str(port), "--folder", str(folder), "--own-address", "10.0.2.2", *more])
    except SystemExit as end:
        code = end.code
    return code, {int(k): v for k, v in json.loads(max(folder.glob("*/points.json")).read_text()).items()}


def is_same(d, old):
    now = d.get("/config")
    assert now["dock"] == old["dock"] and now["catalog"] == old["catalog"], (old, now)
    assert now["desktop"] == old["desktop"], (old["desktop"], now["desktop"])
    assert not d.get("/desktop")["launcher"], "the launcher stays open"
    assert vfs(d, "read", "/vol0/notes.txt")["text"] == "of a person"
    names = [entry["name"] for entry in vfs(d, "readdir", "/vol0")["entries"]]
    assert not [name for name in names if name.startswith("CranOS check")], names
    # CranOS can prepare a program of a person after its use. The own entry draws without the card, so its name is short.
    left = [s["name"] for s in d.get("/vm/snapshots")["snapshots"] if s["name"] == "app:pvfs/calc_persist"]
    assert not left and not d.get("/vm/window").get("sessions"), left


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for option in ("efi", "app-kernel", "storage-kernel", "capture"):
        parser.add_argument("--" + option, required=True, type=Path)
    parser.add_argument("--look-image", type=Path)
    args = parser.parse_args()
    args.capture.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="cranos-check-points-") as directory:
        tmp = Path(directory)
        build_initrd(tmp / "CRANOSBL.CPO")
        build_storage_initrd(tmp / "STORAGE.CPO")
        build_test_image(tmp / "pvfs.img")
        program = args.look_image.stem if args.look_image else None
        (tmp / "LINUX.CFG").write_text(CATALOG + (f"{program} {program} Follows\n" if program else ""))
        (tmp / "extra/cranos").mkdir(parents=True)
        if program:
            shutil.copyfile(args.look_image, tmp / f"extra/cranos/{program}.img")
        build_image(str(args.efi), str(tmp / "esp.img"), None, net_cfg=NET_CFG, extra_esp_files=[
            (name, str(tmp / name)) for name in ("LINUX.CFG", "CRANOSBL.CPO", "STORAGE.CPO")])
        store = tmp / "store"
        store.write_bytes(b"\1" * (1 << 30))
        build_data_disk(tmp / "pvfs.img", tmp / "data.img", tmp / "root", args.app_kernel, args.storage_kernel,
                        tmp / "extra", store)
        store.unlink()
        proc, port, log = start_qemu(tmp, tmp / "esp.img", tmp / "data.img", cpus=8, memory_mib=12288, network=True)
        d = Desktop(CranosClient("127.0.0.1", port), args.capture)
        try:
            wait_storage_ready(d)
            c.wait_for("stored Linux", lambda: checkpoint(d), 90)
            assert vfs(d, "write", "/vol0/notes.txt", "of a person")["ok"]
            old = d.get("/config")
            more = ["--look", "Follows", *WINDOWS] if program else []
            code, states = run(port, args.capture / "good", "--linux", NAME, "--pictures", *more)
            look = {119: "pass" if program else "not run"}
            assert (code, states) == (0, dict.fromkeys(POINTS, "pass") | look), (code, states)
            is_same(d, old)
            print("PASS the check confirms its points and leaves nothing", flush=True)

            c.PointsClient = Fault
            for fault, points in FAULTS.items():
                Fault.name = fault
                found = run(port, args.capture / fault, "--linux", NAME, "--only", ",".join(map(str, points)))
                Fault.name = None
                assert found == (1, dict.fromkeys(points, "fail")), (fault, found)
                is_same(d, old)
                print(f"PASS the check finds the fault: {fault}", flush=True)

            # This program never follows the look.
            found = run(port, args.capture / "look", "--look", "Plain", "--only", "119", *(WINDOWS if program else ()))
            assert found == (1, {119: "fail"}), found
            is_same(d, old)
            print("PASS the check finds a program that does not follow the look", flush=True)

            if program:
                found = run(port, args.capture / "half", "--look", "Follows", "--only", "119")
                assert found == (0, {119: "not run"}), found
                is_same(d, old)
                print("PASS the check needs both kinds of programs for the look", flush=True)

            Fault.name = "stop"
            try:
                run(port, args.capture / "stop", "--linux", NAME, "--only", "6")
                raise AssertionError("the check did not stop")
            except KeyboardInterrupt:
                Fault.name = None
            is_same(d, old)
            print("PASS a check that a person stops leaves nothing", flush=True)
        finally:
            shutil.copyfile(log, args.capture / "serial.log")
            proc.terminate()
            proc.wait(timeout=20)


if __name__ == "__main__":
    main()
