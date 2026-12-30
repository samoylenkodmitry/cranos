#!/usr/bin/env python3
"""The keys of a container with two X11 programs go to the window in front, under nested AMD SVM.

Both programs take the keyboard at their start. The first one also takes it every 5 ms while the other one is in
front. It comes back from the kept memory of the container. Each program writes the letters that it gets.
1. The second program starts beside the first one and gets the keys.
2. Its dialog gets the keys. A click on the program window behind the dialog gives them to this window.
3. After the end of the dialog the keys go to its program again.
4. The next window gets the keys.
5. The launcher and the dock bring a program that runs behind the other one to the front, and the keys with it. A
   second click in the dock hides the window.
6. A program ends between two keys. The keys go to the other program.
7. The container comes back from its kept memory with the program in front that the person starts.

Each run makes its own disk, so the container starts with the tools of this CranOS. A container that an older CranOS
kept in its memory still runs the older tools. On such a disk end each program of the container first, then test.
"""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

sys.path.insert(0, str(Path(__file__).resolve().parent / "linux_app"))

import build as linux_build
from make_usb_image import build_image
from test_close_copy_boot import wait_for
from test_group_copy_boot import Session as Container
from test_pooled_vfs_boot import NET_CFG, build_data_disk, build_initrd, build_storage_initrd, start_qemu, vfs, wait_storage_ready

HERE = Path(__file__).resolve().parent
HOME = "/vol0/cranos/homes/pkg_alpha"
ROWS = f"pkg_alpha alpha+share=pair+home=dir:{HOME} Alpha\n#group-home\npkg_alpha beta+share=pair Beta\n"


def build_programs(out):
    with tempfile.TemporaryDirectory(dir=out.parent) as directory:
        tmp = Path(directory)
        image = linux_build.Image(tmp / "tree")
        image.base(tmp)
        for source, name, flags in ((HERE / "guest_windows/keys_x11.c", "keys_x11", ["-lX11"]),
                                    (HERE / "linux_app/vfs_ro.c", "vfs_ro", [])):
            subprocess.run(["cc", "-O2", "-Wall", "-Wextra", "-Werror", source, "-o", tmp / name, *flags], check=True)
            image.binary(tmp / name, name)
        for name in ("etc/cran-vfs-ro-v1", "etc/cran-vfs-daemon-v1"):
            image.write(name, "1\n")
        image.write("cran-packages-v1", "alpha\nbeta\n")
        for name, color in (("alpha", "3060c0"), ("beta", "208040")):
            image.write(f"apps/{name}.sh", f'cd "$HOME"\nexec /mnt/keys_x11 {name} {color}\n')
        with out.open("xb") as file:
            file.truncate(512 << 20)
        subprocess.run(["mkfs.ext4", "-q", "-F", "-d", tmp / "tree", out], check=True)


class Session(Container):
    def letters(self, window):
        reply = vfs(self.d, "read", f"{HOME}/{window}")
        return reply["text"] if reply["ok"] else ""

    def type(self, text):
        for letter in text:
            self.d.post("/input", dict(type="key", code=letter))

    def expect(self, what, **want):
        """Each window has these letters and no other one. `alpha` is the program window, `alpha_dialog` its dialog."""
        def now():
            return {name: self.letters(name.replace("_dialog", ".dialog") if "_" in name else name + ".keys")
                    for name in ("alpha", "beta", "beta_dialog")}
        end = time.monotonic() + 5
        want = {"alpha": "", "beta": "", "beta_dialog": ""} | want
        while now() != want and time.monotonic() < end:
            time.sleep(0.1)
        time.sleep(0.3)
        assert now() == want, f"{what}: the windows have {now()}, not {want}"
        print(f"PASS {what}", flush=True)

    def click(self, across, down):
        view = self.d.control(tag="guest:view")
        self.d.click((round(view["x"] + view["w"] * across), round(view["y"] + view["h"] * down)))

    def next_window(self):
        self.d.press(tag="guest:next")
        time.sleep(0.5)


    def dock(self, name):
        """Press the icon of a running program."""
        launch = self.programs()[name][0]
        self.d.press(tag=f"dock:guest:{self.d.get('/vm/window')['surface_id']}:{launch}")
        time.sleep(1)

    def launcher(self, name):
        self.d.press(tag="dock:launcher")
        self.d.press(tag=f"launcher:container:{['alpha', 'beta'].index(name)}")
        time.sleep(1)

    def hidden(self):
        return not self.d.controls(tag="guest:view")

    def shows(self, name):
        """The menu bar has the name of the program in front."""
        shown = self.d.control(tag="bar:app")["label"]
        assert shown == name, f"the program in front is {shown}, not {name}"


def exercise(s, capture):
    surface, _, _ = s.start("alpha")
    s.runs("alpha")
    time.sleep(2)
    s.type("t")
    s.expect("the only program gets the key", alpha="t")
    before = s.programs()
    s.close(surface)
    surface, _, lines = s.start("beta")
    assert "forked 'app:pkg_alpha/zygote" in lines, lines[-3000:]
    s.runs("beta")
    assert before.items() <= s.programs().items(), (before, s.programs())
    time.sleep(3)
    s.type("abc")
    s.expect("the new program gets the keys, not the one from the kept memory", alpha="t", beta="abc")
    s.type("d")
    time.sleep(1)
    s.type("ef")
    s.expect("a dialog gets the keys of its program", alpha="t", beta="abcd", beta_dialog="ef")
    s.click(0.05, 0.05)
    s.type("g")
    s.expect("a click chooses the program window behind the dialog", alpha="t", beta="abcdg", beta_dialog="ef")
    s.click(0.5, 0.5)
    s.type("x")
    time.sleep(0.5)
    s.type("hi")
    s.expect("the end of the dialog gives the keys to its program", alpha="t", beta="abcdghi", beta_dialog="efx")
    (capture / "beta.bmp").write_bytes(s.d.client.get("/screen.bmp?scale=1", timeout=45)[0])
    s.next_window()
    s.type("jk")
    s.expect("the next window gets the keys", alpha="tjk", beta="abcdghi", beta_dialog="efx")
    s.shows("Alpha")

    s.dock("beta")
    s.type("p")
    s.expect("the dock brings the program behind to the front", alpha="tjk", beta="abcdghip", beta_dialog="efx")
    s.shows("Beta")
    s.dock("beta")
    assert s.hidden(), "a second click in the dock does not hide the window"
    s.dock("alpha")
    assert not s.hidden()
    s.type("q")
    s.expect("the dock shows the hidden window with the other program", alpha="tjkq", beta="abcdghip", beta_dialog="efx")
    s.launcher("beta")
    s.type("r")
    s.expect("the launcher brings a running program to the front", alpha="tjkq", beta="abcdghipr", beta_dialog="efx")
    s.next_window()
    s.dock("beta")
    assert not s.hidden(), "a click on the program behind hides the window"
    s.type("s")
    s.expect("the next window and the dock agree on the program in front", alpha="tjkq", beta="abcdghiprs", beta_dialog="efx")

    s.type("x")
    # The end of the program takes a moment. A key in this moment can still go to its last window.
    s.type("lm")
    time.sleep(1)
    s.type("no")
    time.sleep(1)
    first, second = s.letters("alpha.keys"), s.letters("beta.keys")
    assert first.startswith("tjkq") and first.endswith("no") and second.startswith("abcdghiprsx"), (first, second)
    assert set(second[11:]) <= set("lm"), (first, second)
    print(f"PASS the end of a program between two keys gives them to the other one: {first} {second}", flush=True)

    s.join("beta", surface)
    time.sleep(2)
    s.type("u")
    time.sleep(1)
    first, second = s.letters("alpha.keys"), s.letters("beta.keys")
    assert first.endswith("no") and second.endswith("u"), (first, second)
    s.close(surface)
    surface, _, _ = s.start("alpha")
    time.sleep(2)
    s.type("v")
    time.sleep(1)
    assert (s.letters("alpha.keys"), s.letters("beta.keys")) == (first + "v", second), "the wrong program is in front"
    s.shows("Alpha")
    print("PASS a container from its kept memory shows the program that the person starts", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("efi", "app-kernel", "storage-kernel", "capture"):
        parser.add_argument("--" + flag, type=Path, required=True)
    args = parser.parse_args()
    args.capture.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="cranos-keyboard-") as directory:
        tmp = Path(directory)
        build_initrd(tmp / "CRANOSBL.CPO")
        build_storage_initrd(tmp / "STORAGE.CPO")
        (tmp / "LINUX.CFG").write_text(ROWS)
        build_programs(tmp / "pkg_alpha.img")
        build_image(str(args.efi), str(tmp / "esp.img"), None, net_cfg=NET_CFG, extra_esp_files=[
            (name, str(tmp / name)) for name in ("LINUX.CFG", "CRANOSBL.CPO", "STORAGE.CPO")])
        store = tmp / "snapshots.img"
        with store.open("wb") as out:
            for _ in range(1024):
                out.write(b"\1" * (1 << 20))
        build_data_disk(tmp / "pkg_alpha.img", tmp / "data.img", tmp / "root", args.app_kernel, args.storage_kernel,
                        store=store)
        proc, port, log = start_qemu(tmp, tmp / "esp.img", tmp / "data.img", cpus=4, memory_mib=10240)
        try:
            session = Session(proc, port, log, args.capture)
            wait_storage_ready(session.d)
            exercise(session, args.capture)
        finally:
            proc.terminate()
            proc.wait(timeout=20)
            shutil.copyfile(log, args.capture / "boot.log")


if __name__ == "__main__":
    main()
