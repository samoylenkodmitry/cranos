#!/usr/bin/env python3
"""Prepare a new, diagnostic-only ext4 image without mounting or changing the original."""
import argparse
from pathlib import Path
import shutil
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent


def stage(source, output):
    with tempfile.TemporaryDirectory(dir=output.resolve().parent) as tmp:
        root = Path(tmp)
        copy = root / "probe.img"
        shutil.copyfile(source, copy)
        copy.chmod(0o600)

        def fs(command):
            return subprocess.check_output(["debugfs", "-w", "-R", command, copy], cwd=root,
                                           stderr=subprocess.DEVNULL)

        def install(name, dest):
            fs(f"write {name} {dest}")
            if fs(f"cat {dest}") != (root / name).read_bytes():
                raise ValueError(f"failed to install {dest}")

        cc = ["cc", "-Wall", "-Wextra", "-Werror", "-O2"]
        subprocess.run([*cc, "-shared", "-fPIC", "-pthread", HERE / "queue_layer.c",
                        "-o", root / "queue_layer.so"], check=True)
        subprocess.run([*cc, HERE / "wl_observer.c", "-o", root / "observer"], check=True)
        for name in ("queue_layer.json", "webgpu.html", "scroll.html", "queue_launch.sh"):
            shutil.copyfile(HERE / name, root / name)
        if not fs("cat /apps/chrome.sh") or not fs("cat /wl_headless") or fs("stat /queues"):
            raise ValueError("expected an unmodified Chrome Venus image")
        launch = fs("cat /launch.sh")
        if b"/mnt/session.sh" not in launch:
            raise ValueError("missing Linux launcher")
        (root / "launch.sh").write_bytes(launch)
        fs("mkdir /queues")
        for name in ("queue_layer.so", "queue_layer.json", "observer", "webgpu.html", "scroll.html", "launch.sh"):
            install(name, f"/queues/{name}")
        fs("rm /launch.sh")
        install("queue_launch.sh", "/launch.sh")
        subprocess.run(["e2fsck", "-fn", copy], check=True)
        # A hard link publishes a complete image and refuses existing paths.
        output.hardlink_to(copy)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    stage(args.source, args.output)
