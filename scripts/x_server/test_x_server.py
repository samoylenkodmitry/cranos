#!/usr/bin/env python3
"""Run the X server of the common Linux from an archive of the guest tools, with this computer as the image.

    test_x_server.py ARCHIVE

It needs root, or a user with a range of numbers for user namespaces. The test has its own mounts, processes and
network, so it does not touch an X server of this computer."""
import argparse
import gzip
import os
from pathlib import Path
import shutil
import signal
import socket
import struct
import subprocess
import sys
import tempfile
import time

HERE = Path(__file__).resolve().parent
ROOT = "/tools/xserver"
SOCKETS = f"{ROOT}/tmp/.X11-unix"


def shell(command, **options):
    return subprocess.run(["bash", "-euc", command], check=True, **options)


def outside(archive):
    with tempfile.TemporaryDirectory(prefix="x-server-") as work:
        helper = Path(work, "helper")
        subprocess.run(["cc", "-O2", "-Wall", "-Wextra", "-Werror", "-Wno-unused-function", "-static",
                        HERE / "test_x_server.c", "-o", helper], check=True)
        user = [] if os.geteuid() == 0 else ["-U", "--map-auto", "--map-root-user"]
        os.chmod(work, 0o755)
        return subprocess.run(["unshare", *user, "-mpfn", "--mount-proc", sys.executable, "-B", __file__, archive,
                               "--inside", helper], timeout=120).returncode


def enter(archive, helper):
    """Make a root folder with the tools and this computer."""
    shell("mount --make-rprivate /; mount -t tmpfs none /mnt")
    subprocess.run(["cpio", "-idm", "--quiet"], cwd="/mnt", input=gzip.decompress(archive.read_bytes()), check=True)
    shutil.copy2(helper, "/mnt/helper")
    shell("""cd /mnt; for d in usr bin sbin lib lib64 etc dev proc; do
        if [[ -L /$d ]]; then cp -d /$d $d; elif [[ -d /$d ]]; then mkdir -p $d; mount --rbind /$d $d; fi; done
        mkdir -p tmp/.X11-unix tools/xserver/dev; chmod 1777 tmp
        # A user namespace cannot make a device.
        touch tools/xserver/dev/null; mount --bind /dev/null tools/xserver/dev/null""")
    os.chroot("/mnt")
    os.chdir("/")


def ask(*words):
    return subprocess.run(["/helper", *words], stdout=subprocess.PIPE, text=True, timeout=30)


def gone(process):
    try:
        os.waitpid(process, os.WNOHANG)
    except ChildProcessError:
        pass
    return not Path(f"/proc/{process}").exists()


class Display:
    """A connection with the few messages of X11 that this test needs."""

    def __init__(self):
        self.socket = socket.socket(socket.AF_UNIX)
        self.socket.connect("/tmp/.X11-unix/X0")
        self.socket.sendall(struct.pack("<BxHHHHxx", ord("l"), 11, 0, 0, 0))
        state, _, _, words = struct.unpack("<BBH2xH", self.read(8))
        assert state == 1, state
        self.read(words * 4)

    def read(self, size):
        data = b""
        while len(data) < size:
            part = self.socket.recv(size - len(data))
            assert part, "the server closed the connection"
            data += part
        return data

    def request(self, code, data, detail=0):
        data += b"\0" * (-len(data) % 4)
        self.socket.sendall(struct.pack("<BBH", code, detail, 1 + len(data) // 4) + data)

    def answer(self):
        head = self.read(32)
        # The other numbers are events, such as a new keyboard table.
        while head[0] > 1:
            head = self.read(32)
        assert head[0] == 1, f"X error {head[1]}"
        return head, self.read(struct.unpack_from("<I", head, 4)[0] * 4)

    def has(self, name):
        self.request(98, struct.pack("<H2x", len(name)) + name.encode())
        return self.answer()[0][8] == 1

    def key(self, code):
        self.request(101, struct.pack("<BB2x", code, 1))
        return struct.unpack_from("<I", self.answer()[1])[0]

    def fonts(self):
        """Return the number of the fonts."""
        self.request(49, struct.pack("<HH", 65535, 1) + b"*")
        return struct.unpack_from("<H", self.answer()[0], 8)[0]

    def font_folders(self):
        self.request(52, b"")
        head, data = self.answer()
        folders, at = [], 0
        for _ in range(struct.unpack_from("<H", head, 8)[0]):
            folders.append(data[at + 1:at + 1 + data[at]].decode())
            at += 1 + data[at]
        return folders

    def use_fonts(self, *folders):
        path = b"".join(bytes([len(name)]) + name.encode() for name in folders)
        self.request(51, struct.pack("<H2x", len(folders)) + path)


def inside(archive, helper):
    enter(archive, helper)
    assert ask("find").stdout == "-1\n"
    begin = time.monotonic()
    started = ask("start")
    took = time.monotonic() - begin
    log = Path(ROOT, "tmp/log")
    assert started.returncode == 0, log.read_text() if log.exists() else "no log"
    server = int(started.stdout)
    assert ask("find").stdout == f"{server}\n"
    status = dict(line.split(":\t", 1) for line in Path(f"/proc/{server}/status").read_text().splitlines())
    assert status["Uid"].split() == ["1000"] * 4 and status["Gid"].split() == ["1000"] * 4, status
    assert not status["Groups"].split() and status["Threads"] == "1", status
    assert os.readlink(f"/proc/{server}/root").endswith(ROOT)
    # A guest does this with the first files of its image.
    shell(f"mount --bind /usr {ROOT}/usr; mount --bind {SOCKETS} /tmp/.X11-unix")
    # An image has its loader in /usr/lib. Ubuntu has another folder for it.
    if not Path("/usr/lib/ld-linux-x86-64.so.2").exists():
        shell(f"ln -sfn usr/lib64 {ROOT}/lib64")
    memory = Path(f"/proc/{server}/smaps_rollup").read_text()
    dirty = int(memory.split("Private_Dirty:")[1].split()[0]) // 1024
    assert dirty < 16, f"{dirty} MiB: the empty screen uses memory"
    display = Display()
    missing = [name for name in ("BIG-REQUESTS", "Composite", "DAMAGE", "GLX", "MIT-SHM", "RANDR", "RENDER", "XFIXES",
                                 "XInputExtension", "XKEYBOARD", "XTEST") if not display.has(name)]
    assert not missing, missing
    # The key right of T. The real xkbcomp of the image makes the table of another layout.
    assert display.key(29) == ord("y"), display.key(29)
    subprocess.run(["setxkbmap", "de"], env={"DISPLAY": ":0", "PATH": "/usr/bin"}, check=True)
    assert Display().key(29) == ord("z"), log.read_text()
    # A program sees the old fonts of the image, but the server reads them only for such a program.
    folders = [f"/usr/share/fonts/{name}" for name in ("misc", "TTF", "OTF", "Type1", "100dpi", "75dpi")]
    wanted = [folder for folder in folders if Path(folder, "fonts.dir").exists()] + ["built-ins"]
    many = display.fonts()
    assert display.font_folders() == wanted, display.font_folders()
    display.use_fonts("built-ins")
    few = display.fonts()
    assert display.font_folders() == ["built-ins"] and 0 < few and (few < many or len(wanted) == 1), (few, many)
    display.use_fonts()
    assert display.font_folders() == wanted
    ask("end")
    assert gone(server) and not Path(SOCKETS, "X0").exists()
    assert ask("find").stdout == "-1\n"
    # A server that cannot start does not hold up the common Linux.
    shell(f"rm {ROOT}/bin/sh {ROOT}/bin/xkbcomp; rm -r {ROOT}/tmp; umount /tmp/.X11-unix; echo no > {ROOT}/bin/Xvfb")
    failed = ask("start")
    assert failed.returncode == 1 and failed.stdout == "-1\n" and ask("find").stdout == "-1\n"
    print(f"The X server started in {took * 1000:.0f} ms and used {dirty} MiB. All checks passed.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--inside", type=Path, help=argparse.SUPPRESS)
    args = parser.parse_args()
    signal.signal(signal.SIGCHLD, signal.SIG_DFL)
    if args.inside:
        inside(args.archive, args.inside)
    else:
        sys.exit(outside(args.archive.resolve()))
