#!/usr/bin/env python3
"""A container with two programs and one home keeps its memory at a close, under nested AMD SVM.

1. Both programs run. A close keeps the memory of the container. A start of one program brings both back with
   their numbers and without a new start.
2. Only the first program runs at the close. A start of the second one brings the first one back and starts
   the second one beside it.
3. Both programs run at a restart of the computer. The restart asks them nothing, and the container comes back.
4. Quit keeps nothing. The next start is new.
5. CranOS then prepares the last used program. The next start continues it. Another program of the container
   starts there too, and the prepared one ends.
6. A person switches the saved memory off for the second program. This counts for the whole container: its copy
   goes away, a close keeps nothing, and CranOS prepares none of its programs.
7. Both programs have Wayland windows of their own. A start of one of them brings both back, and its window is
   in front of the other one.
"""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "linux_app"))

from cranos_ctl import CranosClient
from linux_guest import start_entry, surfaces
from make_usb_image import build_image
from test_close_copy_boot import wait_for
from test_guest_windows_boot import NO_GPU_GROUP, NO_GPU_SERVER, SHARED, build_client, build_compositor, wait_windows, windows
from test_guest_notices_boot import press_setting
from test_linux_base_boot import KEY
from test_pooled_vfs_boot import NET_CFG, build_data_disk, build_initrd, build_storage_initrd, start_qemu, vfs, wait_present, wait_storage_ready
from test_rust_app import Desktop
from test_shared_container_home_boot import ALPHA_HOME, build_app_image

ROWS = f"pkg_alpha alpha+share=pair+home=dir:{ALPHA_HOME} Alpha\n#group-home\npkg_alpha beta+share=pair Beta\n"


class Session:
    def __init__(self, proc, port, log, capture):
        self.proc, self.d, self.log = proc, Desktop(CranosClient("127.0.0.1", port), capture), log

    def start(self, name):
        """Start a program. Return its surface, the time to a picture and the new log lines."""
        at, began = self.log.stat().st_size, time.monotonic()
        surface = start_entry(self.d, ["alpha", "beta"].index(name), saved=True)
        wait_present(self.d, surface, max_rtt_ms=5000, timeout_s=60)
        return surface, (time.monotonic() - began) * 1000, self.log.read_bytes()[at:].decode(errors="replace")

    def join(self, name, surface):
        """Start a program in the running container."""
        start_entry(self.d, ["alpha", "beta"].index(name), saved=True, wait=lambda: self.runs(name))
        assert self.open() == {surface}, self.d.get("/vm/window")

    def programs(self):
        groups = self.d.get("/zygote/status")["groups"]
        return {app["program"]: (app["app_id"], app["pid"]) for group in groups for app in group["apps"]
                if app["state"] == "running"}

    def runs(self, name):
        return wait_for(f"program {name}", lambda: name in self.programs(), 60)

    def starts(self):
        return vfs(self.d, "read", f"{ALPHA_HOME}/launches.log")["text"].split()

    def open(self):
        return surfaces(self.d.get("/vm/window"))

    def front(self):
        """The programs of the windows that take the keys."""
        names = {app_id: name for name, (app_id, _) in self.programs().items()}
        return [names.get(window["launch_id"]) for window in windows(self.d).values() if window["focused"]]

    def copies(self):
        state = self.d.get("/vm/snapshots")
        return [slot["app_key"] for slot in state["store"].get("slots", []) if not slot["app_key"].startswith("base:")]

    def end(self, surface, how):
        began = time.monotonic()
        self.d.post("/desktop", dict(action=how, app="guest", surface_id=surface))
        wait_for("end", lambda: surface not in self.open(), 60)
        return time.monotonic() - began

    def close(self, surface):
        seconds = self.end(surface, "close")
        keys = wait_for("copy of the container", self.copies, 60)
        assert len(keys) == 1 and keys[0].startswith("pkg_alpha/zygote+pair~"), keys
        return seconds

    def restart(self):
        """Restart the computer with open programs. The emulator ends at a restart."""
        began = time.monotonic()
        reply = self.d.post("/reboot", {})
        assert reply["ok"] and len(reply["waiting_for"]) == 1, reply
        wait_for("restart", lambda: self.proc.poll() is not None, 90)
        steps = [line for line in self.log.read_text(errors="replace").splitlines() if line.startswith("[session]")]
        assert any("Save(" in line for line in steps) and not any("Ask(" in line for line in steps), steps
        return time.monotonic() - began


def comes_back(s, name, before, limit):
    surface, ms, lines = s.start(name)
    assert "forked 'app:pkg_alpha/zygote" in lines and "launching" not in lines, lines[-3000:]
    assert before.items() <= s.programs().items(), (before, s.programs())
    assert ms < limit, f"{ms:.0f} ms"
    return surface, ms


def wait_linux(s):
    wait_for("common Linux", lambda: any(slot["app_key"] == KEY for slot in s.d.get("/vm/snapshots")["store"]["slots"]), 120)


def first_boot(s, limit):
    wait_linux(s)
    surface, ms, _ = s.start("alpha")
    s.runs("alpha")
    print(f"first start of the container: {ms:.0f} ms", flush=True)
    s.join("beta", surface)
    # A new process is known before it writes its line.
    wait_for("both starts", lambda: len(s.starts()) > 1, 20)
    both, starts = s.programs(), s.starts()
    assert sorted(starts) == ["alpha", "beta"], starts
    seconds = s.close(surface)
    print(f"PASS a close keeps the container, {seconds:.1f} s", flush=True)

    surface, ms = comes_back(s, "beta", both, limit)
    time.sleep(2)
    assert s.programs() == both and s.starts() == starts, (s.programs(), s.starts())
    print(f"PASS one start brings both programs back after {ms:.0f} ms", flush=True)

    s.d.post("/zygote/kill", dict(group="pair", app_id=both["beta"][0]))
    wait_for("end of one program", lambda: "beta" not in s.programs(), 20)
    s.close(surface)
    surface, ms = comes_back(s, "beta", {"alpha": both["alpha"]}, limit)
    s.runs("beta")
    now = s.programs()
    assert now["alpha"] == both["alpha"] and now["beta"][0] > both["beta"][0], (both, now)
    wait_for("start of beta", lambda: s.starts() == starts + ["beta"], 20)
    print(f"PASS a start of the other program continues the first one after {ms:.0f} ms", flush=True)
    print(f"PASS a restart with open programs asks nothing, {s.restart():.1f} s", flush=True)
    return now


def second_boot(s, limit, before):
    wait_for("open store", s.copies, 60)
    starts = s.starts()
    surface, ms = comes_back(s, "alpha", before, limit)
    time.sleep(2)
    assert s.programs() == before and s.starts() == starts, (before, s.programs(), s.starts())
    print(f"PASS the container continues after a restart, {ms:.0f} ms", flush=True)
    s.end(surface, "quit")
    assert not s.copies(), s.copies()
    surface, ms, lines = s.start("beta")
    s.runs("beta")
    assert "forked 'app:" not in lines and list(s.programs()) == ["beta"], (lines[-3000:], s.programs())
    print(f"PASS Quit keeps nothing, new start {ms:.0f} ms", flush=True)

    for name in ("beta", "alpha"):
        s.end(surface, "quit")
        wait_for("prepared program", s.copies, 180, 1)
        wait_for("end of the preparation", lambda: s.d.get("/vm/snapshots")["prepare"]["now"] is None, 60, 1)
        surface, ms, lines = s.start(name)
        assert "forked 'app:pkg_alpha/zygote" in lines and "launching" not in lines, lines[-3000:]
        wait_for("only one program", lambda: list(s.programs()) == [name], 20)
        assert ms < limit, f"{ms:.0f} ms"
        print(f"PASS {name} starts from the program that CranOS prepared, {ms:.0f} ms", flush=True)

    s.close(surface)
    s.d.post("/desktop", dict(action="open", app="triage"))
    s.d.press(tag="settings:storage")
    time.sleep(0.5)
    press_setting(s.d, "container:edit:1")
    press_setting(s.d, "container:keep-memory")
    press_setting(s.d, "container:save")
    s.d.post("/desktop", dict(action="close", app="triage"))
    wait_for("switch", lambda: not any(row["keep_memory"] for row in s.d.get("/config")["catalog"]), 10)
    wait_for("end of the wipe", lambda: not s.copies() and not s.d.get("/vm/snapshots")["store"]["wipes"], 60)
    surface, _, lines = s.start("alpha")
    s.runs("alpha")
    assert "forked 'app:" not in lines and list(s.programs()) == ["alpha"], (lines[-3000:], s.programs())
    s.end(surface, "close")
    # A preparation begins 10 seconds after the last request.
    time.sleep(25)
    state = s.d.get("/vm/snapshots")
    assert not s.copies() and not state["saving"] and state["prepare"]["now"] is None, state
    assert not any("pkg_alpha" in snap["name"] for snap in state["snapshots"]), state
    print("PASS the switch of one program counts for the whole container", flush=True)


def wayland_programs(img, temp):
    """Put two programs with Wayland windows into the image.

    CranOS gives the X11 display to a program without the graphics card, and no card is here. So the
    supervisor of this test does not read that wish."""
    wish = "((req->flags & SPAWN_FLAG_X11) != 0) || "
    text = (HERE / "linux_app/cranos_zygote.c").read_text()
    assert wish in text
    source, group = temp / "cranos_zygote.c", temp / "cranos_zygote.bin"
    source.write_text(text.replace(wish, ""))
    subprocess.run(["cc", "-O2", f"-I{HERE / 'linux_app'}", source, "-ldl", "-o", group], check=True)
    img.binary(group, "cranos_zygote.bin")
    img.binary(build_compositor(temp), "wl_headless.bin")
    img.binary(build_client(temp), "twins")
    # NO_GPU_GROUP needs it.
    img.binary("/usr/bin/ln")
    # The guest takes no programs from the EFI.
    img.write("etc/cran-own-tools", "1\n")
    scripts = {"cranos_zygote": NO_GPU_GROUP, "wl_headless": NO_GPU_SERVER}
    for name in ("alpha", "beta"):
        (img.root / f"apps/{name}.x11").unlink()
        scripts[f"apps/{name}.sh"] = SHARED.replace("{arguments}", "own")
    for name, text in scripts.items():
        img.write(name, text)
        img.target(name).chmod(0o755)


def wayland_boot(s):
    def start(name, count):
        order = ["alpha", "beta"].index(name)
        return start_entry(s.d, order, saved=True, wait=lambda: wait_windows(s.d, name, lambda ws: len(ws) == count))

    wait_linux(s)
    start("alpha", 1)
    start("beta", 2)
    before = s.programs()
    # The last opened program is in front at each close.
    for name in ("alpha", "beta", "beta", "alpha"):
        [surface] = s.open()
        s.close(surface)
        start(name, 2)
        time.sleep(2)
        assert s.programs() == before, (before, s.programs())
        assert s.front() == [name], (name, s.front(), windows(s.d))
    print("PASS the opened program is in front of the other one", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=float, default=2000, help="the longest time from the click to the picture in ms")
    for flag in ("efi", "app-kernel", "storage-kernel", "capture"):
        parser.add_argument("--" + flag, type=Path, required=True)
    parser.add_argument("--parts", nargs="+", choices=("x11", "wayland"), default=("x11", "wayland"))
    args = parser.parse_args()
    args.capture.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="cranos-group-") as directory:
        tmp = Path(directory)
        build_initrd(tmp / "CRANOSBL.CPO")
        build_storage_initrd(tmp / "STORAGE.CPO")
        (tmp / "LINUX.CFG").write_text(ROWS)

        def disks(**change):
            for name in ("esp.img", "pkg_alpha.img", "snapshots.img", "data.img"):
                (tmp / name).unlink(missing_ok=True)
            build_image(str(args.efi), str(tmp / "esp.img"), None, net_cfg=NET_CFG, extra_esp_files=[
                (name, str(tmp / name)) for name in ("LINUX.CFG", "CRANOSBL.CPO", "STORAGE.CPO")])
            build_app_image(tmp / "pkg_alpha.img", include_beta=True, **change)
            store = tmp / "snapshots.img"
            with store.open("wb") as out:
                for _ in range(1024):
                    out.write(b"\1" * (1 << 20))
            build_data_disk(tmp / "pkg_alpha.img", tmp / "data.img", tmp / "root", args.app_kernel, args.storage_kernel,
                            store=store)

        def boot(name, exercise):
            proc, port, log = start_qemu(tmp, tmp / "esp.img", tmp / "data.img", cpus=4, memory_mib=10240)
            try:
                session = Session(proc, port, log, args.capture)
                wait_storage_ready(session.d)
                return exercise(session)
            finally:
                proc.terminate()
                proc.wait(timeout=20)
                shutil.copyfile(log, args.capture / f"{name}.log")

        if "x11" in args.parts:
            disks()
            before = boot("boot0", lambda s: first_boot(s, args.limit))
            boot("boot1", lambda s: second_boot(s, args.limit, before))
        if "wayland" in args.parts:
            disks(change=wayland_programs)
            boot("wayland", wayland_boot)


if __name__ == "__main__":
    main()
