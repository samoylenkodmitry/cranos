#!/usr/bin/env python3
"""Prepare a new, diagnostic-only ext4 image without mounting or changing the original."""
import argparse
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from linux_app.build import build_compositor


def stage(source, output, group=None, quad=None, core_driver=None):
    with tempfile.TemporaryDirectory(dir=output.resolve().parent) as tmp:
        root = Path(tmp)
        copy = root / "probe.img"
        shutil.copyfile(source, copy)
        copy.chmod(0o600)

        def fs(command):
            return subprocess.check_output(["debugfs", "-w", "-R", command, copy], cwd=root,
                                           stderr=subprocess.DEVNULL)

        def install(name, dest):
            # The guest compositor and observer run under the guest user.
            executable = name in ("observer", "wl_headless", "quad.exe")
            (root / name).chmod(0o755 if executable else 0o644)
            fs(f"write {name} {dest}")
            if fs(f"cat {dest}") != (root / name).read_bytes():
                raise ValueError(f"failed to install {dest}")

        cc = ["cc", "-Wall", "-Wextra", "-Werror", "-O2"]
        subprocess.run([*cc, "-shared", "-fPIC", "-pthread", HERE / "queue_layer.c",
                        "-o", root / "queue_layer.so"], check=True)
        subprocess.run([*cc, HERE / "wl_observer.c", "-o", root / "observer"], check=True)
        for name in ("queue_layer.json", "webgpu.html", "scroll.html", "busy.html", "queue_launch.sh"):
            shutil.copyfile(HERE / name, root / name)
        chrome = fs("cat /apps/chrome.sh")
        if not chrome or not fs("stat /wl_headless") or fs("stat /queues"):
            raise ValueError("expected an unmodified Chrome Venus image")
        build_compositor(root)
        # Use the same startup gate as a fresh install on this private copy.
        shutil.copyfile(HERE.parent / "linux_app/session.sh", root / "session.sh")
        fs("rm /session.sh")
        install("session.sh", "/session.sh")
        fs("rm /wl_headless")
        install("wl_headless", "/wl_headless")
        if core_driver:
            if not fs("stat /usr/lib/libvulkan_virtio.so"):
                raise ValueError("missing Venus library")
            shutil.copyfile(core_driver, root / "core.so")
            fs("rm /usr/lib/libvulkan_virtio.so")
            install("core.so", "/usr/lib/libvulkan_virtio.so")
            if not fs("stat /etc/cran-venus-core"):
                (root / "core").write_text("1\n")
                install("core", "/etc/cran-venus-core")
            chrome = (HERE.parent / "linux_app/chrome.sh").read_bytes()
        # Keep the installed Chrome binary and sandbox. Select
        # the test tabs by number to avoid rendering address bar suggestions.
        last = b'"$page"'
        if not chrome.rstrip().endswith(last):
            raise ValueError("expected a Chrome launcher with a trailing page argument")
        tabs = (b"pages=(file:///mnt/queues/webgpu.html file:///mnt/queues/scroll.html)\n"
                b'if [[ ${CRANOS_BUSY:-} == 1 ]]; then pages=(file:///mnt/queues/busy.html); fi\n')
        layer = b"export VK_LAYER_PATH=/mnt/queues VK_INSTANCE_LAYERS=VK_LAYER_CRANOS_queue_counts\n"
        (root / "chrome.sh").write_bytes(layer + tabs + chrome.rstrip()[:-len(last)] + b'"${pages[@]}"\n')
        fs("rm /apps/chrome.sh")
        install("chrome.sh", "/apps/chrome.sh")
        launch = fs("cat /launch.sh")
        if b"/mnt/session.sh" not in launch:
            raise ValueError("missing Linux launcher")
        (root / "launch.sh").write_bytes(launch)
        fs("mkdir /queues")
        for name in ("queue_layer.so", "queue_layer.json", "observer", "webgpu.html", "scroll.html", "busy.html", "launch.sh"):
            install(name, f"/queues/{name}")
        if group:
            if not fs("stat /apps/shared.sh") or not fs(f"stat /apps/{group}.sh"):
                raise ValueError("missing installed shared group or member")
            (root / "group").write_text(f"chrome {group}\n")
            fs("rm /etc/cran-group")
            install("group", "/etc/cran-group")
            if group == "wine":
                if quad:
                    shutil.copyfile(quad, root / "quad.exe")
                else:
                    subprocess.run(["x86_64-w64-mingw32-gcc", "-O2", HERE / "quad.c",
                                    "-ld3d11", "-ld3dcompiler", "-ldxguid",
                                    "-o", root / "quad.exe"], check=True)
                install("quad.exe", "/queues/quad.exe")
                script = fs("cat /apps/wine.sh")
                if b"/d3dcheck.exe" not in script:
                    raise ValueError("missing Wine test launcher")
            # A disappearing surface alone does not prove that the member
            # exited. Record the lifetime of each installed launcher.
            for member in ("chrome", group):
                script = f"/apps/{member}.sh"
                client = fs(f"cat {script}")
                if member == "wine":
                    client = client.replace(b"/d3dcheck.exe", b"/mnt/queues/quad.exe")
                (root / "client").write_bytes(client)
                install("client", f"/queues/{member}.sh")
                (root / "wrapper").write_text(
                    f'bash /mnt/queues/{member}.sh "$@"\nrc=$?\n'
                    f': > /tmp/{member}-exited\nexit "$rc"\n')
                fs(f"rm {script}")
                install("wrapper", script)
        fs("rm /launch.sh")
        install("queue_launch.sh", "/launch.sh")
        subprocess.run(["e2fsck", "-fn", copy], check=True)
        # A hard link publishes a complete image and refuses existing paths.
        output.hardlink_to(copy)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--venus-core-driver", type=Path,
                        help="install the trusted driver from build_venus.sh and current Chrome launcher")
    parser.add_argument("--group", choices=("calc", "wine"), help="test a trusted Chrome pair")
    parser.add_argument("--quad", type=Path, help="prebuilt quad.exe for the Wine pair")
    args = parser.parse_args()
    if args.quad and args.group != "wine":
        parser.error("--quad requires --group wine")
    stage(args.source, args.output, args.group, args.quad, args.venus_core_driver)
