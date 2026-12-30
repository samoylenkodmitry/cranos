#!/usr/bin/env python3
"""Run check_points.py on a CranOS in an emulator, also with faults.

The disk has one program with a home. A person used CranOS before: a file lies beside the own folder of the check, and
the dock has other icons. All of this must be the same at the end. For the faults the client of the script changes the
state behind the back of a check, as a broken CranOS would. Then exactly the points of this check must fail.
The test runs on Linux with KVM and nested SVM. It needs no GPU. With --look-image the disk also has an image with a
program of GTK 3 that follows Dark and Light. The program has the name of the image. The emulator has no stored Windows,
so this program also takes the place of a Windows program. The start and the end of the real one need the hardware.
The program must also open text files and save them with Ctrl+S.
"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

import check_points as c
from day_steps import folder_support
from test_linux_base_boot import checkpoint
from test_pooled_vfs_boot import (
    NET_CFG, CranosClient, Desktop, build_data_disk, build_image, build_initrd, build_storage_initrd, build_test_image,
    start_qemu, vfs, wait_storage_ready,
)

EDITOR = "editor {}+render=venus+home=dir:/vol0/homes/two Editor\n"
NAME, HOME = "Folder", "/vol0/homes/one"
CATALOG = f"pvfs calc_persist+render=venus+home=dir:{HOME} {NAME}\npvfs calc_shared1 Plain\n"
POINTS = {point for _, _, points, wants in c.CHECKS if not {"look", "windows", "editor"} & set(wants) for point in points}
c.FAST_NETWORK = 3  # The network of an emulator is slower than a cable.
EDITS = (1, 2, 18, 27, 39)
WINDOWS = ("--windows", "program.exe", "--disk", "disk")


class Fault(c.PointsClient):
    """Changes a request or an answer, as a broken CranOS would."""
    name = begun = None
    closes = 0

    def post_json(self, path, obj, timeout=30):
        op, code = obj.get("op"), obj.get("code")
        if self.name == "late" and op is None and (obj.get("action"), obj.get("app")) == ("close", "guest"):
            # The first close ends a program that is open. The next one comes during a start and gets lost.
            self.closes += 1
            if self.closes == 2:
                return 200, "{}"
        if self.name == "home" and obj.get("action") == "write":
            return 200, '{"ok": true}'
        if self.name == "text" and op == "put_back":
            own = obj["paths"][0].rpartition("/")[2]
            done = super().post_json(path, obj, timeout)
            time.sleep(1)
            super().post_json("/storage/vfs", dict(action="write", path=f"{self.folder}/files/{own}", text="other"))
            return done
        if self.name == "letter" and obj.get("action") == "read" and obj["path"].endswith("/two.txt"):
            obj = dict(obj, path=f"{obj['path'][:-7]}one.txt")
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
        if self.name == "save" and path == "/logs":
            return answer[0].replace(b"has its files after", b"still writes after"), *answer[1:]
        change = getattr(self, f"{self.name}_{path.partition('?')[0].strip('/').replace('/', '_')}", None)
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

    def folder_desktop_controls(self, body):
        body["controls"].append(dict(body["controls"][0], tag="files:item:CRANCFG.DAT", label=""))

    def menu_desktop_controls(self, body):
        """The first menu has all programs."""
        for control in body["controls"]:
            if control["tag"] == "files:others":
                body["controls"].append(dict(control, tag="files:with:99", label=c.OWN_ENTRY))
                break

    def zone_config(self, body):
        body["time"]["zone"] = "Asia/Tokyo"

    def models_models(self, body):
        body["models"] = [{}]

    def models_desktop_pause(self, body):
        body["longest_us"] = 280_000

    def service_storage_service(self, body):
        for partition in body["partitions"]:
            partition["owner"] = "kernel"

    def clock_health(self, body):
        """The clock gains 1 ms in each second."""
        now = body["clock"]["now_ns"]
        Fault.begun = Fault.begun or now
        body["clock"]["now_ns"] = now + (now - Fault.begun) // 1000


FAULTS = {"memory": {25, 26, 29, 30}, "switch": {88}, "icon": {7}, "text": {6}, "key": {28, 56, 57}, "word": {75, 78},
          "wait": {16}, "service": {22}, "clock": {33}, "late": {81}, "home": {19, 22, 97}, "save": {125}, "zone": {11},
          "folder": {72}, "models": {90}}
# Point 22 has two steps. The other one also has these points, and this fault does not touch it.
PASSES = {"service": {19: "pass", 97: "pass"}}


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
    assert not [name for name in names if name.startswith(c.OWN_FOLDER)], names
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
        (tmp / "LINUX.CFG").write_text(CATALOG + (f"{program} {program} Follows\n{EDITOR.format(program)}" if program else ""))
        (tmp / "extra/cranos").mkdir(parents=True)
        if program:
            shutil.copyfile(args.look_image, tmp / f"extra/cranos/{program}.img")
            # Two entries of one image must differ, and the check makes a third one.
            shutil.copyfile(args.look_image, tmp / "extra/cranos/editor.img")
            # Not each builder adds the program that shows a file of CranOS to the guest.
            (tmp / "steps").write_text("\n".join(folder_support(tmp)) + "\n")
            subprocess.run(["debugfs", "-w", "-f", "steps", "extra/cranos/editor.img"], cwd=tmp, check=True,
                           capture_output=True)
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
            d.post("/config", {"time_zone": "Asia/Kolkata"})
            c.wait_for("zone in the menu bar", lambda: "UTC" not in d.get("/desktop")["clock"], 10)
            old = d.get("/config")
            more = ["--look", "Follows", "--editor", "Editor", *WINDOWS] if program else []
            code, states = run(port, args.capture / "good", "--linux", NAME, "--pictures", *more)
            # The emulator has no model.
            look = dict.fromkeys((119, *EDITS), "pass" if program else "not run") | {90: "not run"}
            assert (code, states) == (0, dict.fromkeys(POINTS, "pass") | look), (code, states)
            is_same(d, old)
            print("PASS the check confirms its points and leaves nothing", flush=True)

            c.PointsClient = Fault
            for fault, points in FAULTS.items():
                Fault.name = fault
                found = run(port, args.capture / fault, "--linux", NAME, "--only", ",".join(map(str, points)))
                Fault.name = None
                assert found == (1, dict.fromkeys(points, "fail") | PASSES.get(fault, {})), (fault, found)
                is_same(d, old)
                print(f"PASS the check finds the fault: {fault}", flush=True)

            # This program never follows the look.
            found = run(port, args.capture / "look", "--look", "Plain", "--only", "119", *(WINDOWS if program else ()))
            assert found == (1, {119: "fail"}), found
            is_same(d, old)
            print("PASS the check finds a program that does not follow the look", flush=True)

            if program:
                for fault, points in (("letter", EDITS[:4]), ("menu", (39,))):
                    Fault.name = fault
                    found = run(port, args.capture / fault, "--editor", "Editor", "--only", ",".join(map(str, points)))
                    Fault.name = None
                    assert found == (1, dict.fromkeys(points, "fail")), (fault, found)
                    is_same(d, old)
                    print(f"PASS the check finds the fault of an editor: {fault}", flush=True)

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
