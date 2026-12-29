#!/usr/bin/env python3
"""Boot installed images under a CranOS that brings its own guest tools.

The image comes from an earlier builder. Its programs must get the tools of the running EFI. The test
makes a second EFI with other tools from the same file, so no kernel build takes part. A third EFI
has display programs that do not start. The same disk goes through all boots. With --before the first
boot takes the EFI of an older CranOS, so a program comes back with the Linux kernel of that time. The image also lacks the
commands that an early builder did not install.

A program writes the checksums of the tools that run to its output. The kernel prints this output
when the session ends. The test needs no GPU and no internet. It runs on Linux with KVM, a C
compiler, wayland-scanner and debugfs."""
import argparse
import gzip
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import time
import zlib

from cranos_ctl import CranosClient
from linux_guest import start_entry, surfaces
from make_usb_image import build_image
from test_ext4_boot import build_gpt_ext4_disk
from test_guest_windows_boot import add_files, build_client, libraries, windows
from test_rust_app import Desktop
from test_task_boot import probe

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "linux_app"))
from build import build_compositor  # noqa: E402
from guest_tools import COMMANDS  # noqa: E402

STORE_BYTES = 3 << 29
# The font settings in the images of earlier builders.
FONTS = "<fontconfig><dir>/usr/share/fonts</dir><cachedir>/tmp/fonts</cachedir></fontconfig>"
FILES = ("x11", "wl_headless", "launch.sh", "session.sh", "cranos_snap_wait", "cranos_init", "cranos_zygote")
# A small image has no program for checksums. This one prints the real path and the checksum of a file.
LOOK = r"""#include <stdio.h>
#include <stdlib.h>
int main(int argc, char **argv) {
    unsigned crc = ~0u;
    char *path = argc == 2 ? realpath(argv[1], NULL) : NULL;
    FILE *file = path ? fopen(argv[1], "rb") : NULL;
    if (!file) return puts("none none") < 0;
    for (int c; (c = getc(file)) != EOF;) {
        crc ^= (unsigned)c;
        for (int bit = 0; bit < 8; bit++) crc = crc >> 1 ^ (crc & 1 ? 0xedb88320u : 0);
    }
    return printf("%s %08x\n", path, ~crc) < 0;
}
"""
# The number of the start tells if the program came back from its kept memory.
REPORT = r"""#!/bin/bash
set -euo pipefail
start=$RANDOM$RANDOM
export WAYLAND_DISPLAY=tools-0
/mnt/wl_headless --hypercall --no-vulkan --drm /dev/null --width 1280 --height 720 --socket tools-0 &
display=$!
# The snapshot helper tells this process that the program came back.
echo "$display" >/tmp/cranos-wl.pid
for ((i = 0; i < 200; i++)); do
    [[ ! -S $XDG_RUNTIME_DIR/tools-0 ]] || break
    sleep .05
done
sum() { local place crc; read -r place crc < <(/mnt/look "$1"); printf '%s' "$crc"; }
report() {
    local path place rest line
    read -r place rest < <(/mnt/look /mnt/usr/bin/bash)
    line="REPORT start=$start when=$1 place=$place"
    line+=" display=$(sum "/proc/$display/exe") bridge=$(sum "/proc/$(< /tmp/cranos-x11.pid)/exe")"
    for path in {files}; do
        [[ ! -e /mnt/$path ]] || line+=" $path=$(sum "/mnt/$path")"
    done
    for path in /mnt/etc/cran-*; do line+=" ${path##*/}=mark"; done
    line+=" link=$(type -P xdg-open || true)"
    if [[ $(< /etc/fonts/fonts.conf) == *cran-fonts-v1* ]]; then line+=" fonts=rules"; else line+=" fonts=line"; fi
    # The Linux kernels of two CranOS can know a different number of file systems.
    mapfile -t kinds </proc/filesystems
    line+=" kinds=${#kinds[@]}"
    if : 2>/dev/null >/mnt/new; then line+=" mnt=writable"; else line+=" mnt=readonly"; fi
    printf '%s\n' "$line"
}
report start
# The debug output of the Wayland library names each key. The number of the key 1 is 2.
while IFS= read -r line; do
    [[ ! $line =~ wl_keyboard.*key\([0-9]+,\ [0-9]+,\ 2,\ 1\) ]] || report key
done < <(WAYLAND_DEBUG=1 /mnt/twins own 2>&1)
sleep .2
kill "$(< /tmp/cranos-x11.pid)"
""".replace("{files}", " ".join(FILES))
# An X11 program first names the X server of its session. It ends with an error, because CranOS prints the output of a
# program only then.
NAME_SERVER = rb"""
for file in /proc/[0-9]*/cmdline; do
    mapfile -d '' -t words <"$file" || continue
    [[ ${words[0]##*/} != Xvfb ]] || echo "X SERVER ${words[*]}"
done 2>/dev/null
"""
CATALOG = ("desktop report Report\n"
           "desktop calc Calculator\n"
           "own report Own tools\n")


def checksum(data):
    return f"{zlib.crc32(data):08x}"


class Tools:
    """The archive inside an EFI."""

    def __init__(self, efi):
        self.efi = efi.read_bytes()
        for found in re.finditer(re.escape(b"\x1f\x8b\x08\x00\x00\x00\x00\x00\x02"), self.efi):
            reader = zlib.decompressobj(31)
            try:
                plain = reader.decompress(self.efi[found.start():found.start() + (8 << 20)])
            except zlib.error:
                continue
            if reader.eof and b"tools/cranos_tools\0" in plain:
                self.at, self.plain = found.start(), plain
                self.size = len(self.efi[found.start():found.start() + (8 << 20)]) - len(reader.unused_data)
                break
        else:
            raise SystemExit(f"{efi} has no guest tools")
        self.files = dict(self.entries())

    def entries(self):
        at = 0
        while True:
            fields = [int(self.plain[at + 6 + 8 * i:at + 14 + 8 * i], 16) for i in range(13)]
            name_at, size, name_size = at + 110, fields[6], fields[11]
            name = self.plain[name_at:name_at + name_size - 1].decode()
            data_at = (name_at + name_size + 3) & ~3
            if name == "TRAILER!!!":
                return
            yield name, (data_at, size)
            at = (data_at + size + 3) & ~3

    def data(self, name):
        at, size = self.files[f"tools/{name}"]
        return self.plain[at:at + size]

    def sum(self, name):
        data = self.data(name)
        if data == b"/tools/cranos_tools":
            data = self.data("cranos_tools")
        return checksum(data)

    def write(self, out, change):
        """Write an EFI with other tools of the same size. Zeros may follow the compressed part."""
        plain = bytearray(self.plain)
        for name, new in change.items():
            at, size = self.files[f"tools/{name}"]
            assert len(new) == size, name
            plain[at:at + size] = new
        packed = gzip.compress(bytes(plain), 9, mtime=0)
        assert len(packed) <= self.size, (len(packed), self.size)
        out.write_bytes(self.efi[:self.at] + packed.ljust(self.size, b"\0") + self.efi[self.at + self.size:])
        return Tools(out)


def without_comment(script):
    """Take the longest comment out. The script works as before."""
    comments = re.findall(rb"(?m)^# .*$", script)
    longest = max(comments, key=len)
    return script.replace(longest, b"#".ljust(len(longest)), 1)


def dump(image, name, tmp):
    copy = tmp / "copy"
    copy.unlink(missing_ok=True)
    subprocess.run(["debugfs", "-R", f"dump /{name} {copy}", image], check=True, capture_output=True)
    return copy.read_bytes() if copy.exists() else b""


def remove_commands(image, tmp):
    """Make the image as old as the first ones. It has no command that the guest tools bring."""
    for name in COMMANDS:
        assert dump(image, f"usr/bin/{name}", tmp), name
        subprocess.run(["debugfs", "-w", "-R", f"rm /usr/bin/{name}", image], check=True, capture_output=True)
        assert not dump(image, f"usr/bin/{name}", tmp), name
    print("The image lacks", ", ".join(COMMANDS), flush=True)


def of_image(image, tmp):
    """The checksums of the tools in an image."""
    return {name: checksum(data) for name in FILES if (data := dump(image, name, tmp))}


def images(tmp, source):
    early = tmp / "early"
    early.mkdir()
    server, client = build_compositor(early, ("-O1", "-g")), build_client(tmp)
    changed = {}
    # An image of today can have the scripts of this EFI. One more line shows which script runs.
    for name in ("launch.sh", "session.sh"):
        (early / name).write_bytes(dump(source, name, tmp) + b"# the script of the image\n")
        changed[f"/{name}"] = early / name
    # A small image has no display program. It gets one from another build.
    if not dump(source, "wl_headless", tmp):
        changed["/wl_headless"] = server
    first_line, rest = dump(source, "apps/calc.sh", tmp).split(b"\n", 1)
    calculator = tmp / "calc.sh"
    calculator.write_bytes(first_line + NAME_SERVER + rest.replace(b"exec ", b"").rstrip() + b" &\nsleep 4\nkill $!\nexit 1\n")
    report, one, look, fonts = tmp / "report.sh", tmp / "one", tmp / "look", tmp / "fonts.conf"
    fonts.write_text(FONTS)
    report.write_text(REPORT)
    subprocess.run(["cc", "-O2", "-static", "-x", "c", "-", "-o", look], input=LOOK, text=True, check=True)
    one.write_text("1\n")
    system, own = tmp / "desktop.img", tmp / "own.img"
    shutil.copyfile(source, system)
    add_files(system, {"/twins": client, "/look": look, "/apps/report.sh": report,
                       "/apps/calc.sh": calculator, "/etc/fonts/fonts.conf": fonts, **changed,
                       **libraries(server, ("libwayland-server.so", "libvulkan.so"))})
    shutil.copyfile(system, own)
    add_files(own, {"/etc/cran-own-tools": one})
    remove_commands(system, tmp)
    return system, own


class Boot:
    def __init__(self, client, log, capture):
        self.d = Desktop(client, capture)
        self.log = log
        self.kinds = None

    def text(self):
        return self.log.read_text(errors="replace")

    def wait(self, label, ready, timeout=60):
        end = time.monotonic() + timeout
        while not (found := ready()):
            assert time.monotonic() < end, (label, self.d.get("/vm/window"), self.text()[-4000:])
            time.sleep(0.05)
        return found

    def saved(self, name):
        return name in [s["name"] for s in self.d.get("/vm/snapshots")["snapshots"]]

    def report(self, index, close=False, kept=False):
        """Start the program, ask it once more with a key, and return its lines. A program from its
        kept memory has the lines from before the restart too."""
        d, before, began = self.d, len(self.text()), time.monotonic()
        surface = start_entry(d, index)
        [host] = self.wait("the window", lambda: [w["host_id"] for w in windows(d).values()], 90)
        self.took = time.monotonic() - began
        d.click(d.center(d.control(window_id=host, tag="guest:view")))
        self.wait("focus", lambda: windows(d)[host]["focused"])
        time.sleep(1)
        d.post("/input", {"type": "key", "code": "1"})
        time.sleep(2)
        d.screen(f"report-{index}-{self.log.parent.name}")
        if close:
            reply = d.post("/vm/snapshot/app", {"surface_id": surface, "exit": True})
            assert reply["ok"], reply
        else:
            d.post("/input", {"type": "key", "code": "q"})
        self.wait("the end", lambda: surface not in surfaces(d.get("/vm/window")))
        if close:
            return None
        want = ["start", "key", "key"] if kept else ["start", "key"]
        text = self.wait("the report", lambda: (t := self.text()[before:]).count("REPORT") >= len(want) and t, 30)
        lines = [dict(pair.split("=", 1) for pair in line.split()) for line in re.findall(r"REPORT (.*)", text)]
        assert [line["when"] for line in lines] == want, lines
        assert len({line["start"] for line in lines}) == 1, lines
        assert len({line["kinds"] for line in lines}) == 1, lines
        self.kinds = int(lines[0]["kinds"])
        assert all(line["mnt"] == "readonly" and line["place"] == "/mnt/usr/bin/bash" for line in lines), lines
        return lines, text


def expect(line, want):
    """The files in the image and the programs that run come from the same tools."""
    got = {name: line[name] for name in want}
    assert got == want, {name: (got[name], want[name]) for name in want if got[name] != want[name]}
    assert (line["display"], line["bridge"]) == (want["wl_headless"], want["x11"]), line


def calculate(boot, tools):
    """The X11 program uses the X server of the common Linux."""
    d, before = boot.d, len(boot.text())
    surface = start_entry(d, 1)
    boot.wait("the calculator", lambda: (w := d.get("/vm/window")).get("surface_id") == surface and w.get("presented"))
    d.screen("calculator")
    boot.wait("the end", lambda: surface not in surfaces(d.get("/vm/window")))
    server = boot.wait("the X server", lambda: re.findall(r"X SERVER (.*)", boot.text()[before:]), 30)
    assert ("-displayfd" in server[0]) == ("tools/xserver/bin/Xvfb" in tools.files), server


def first(boot, tools, image):
    """The desktop with the tools A."""
    d = boot.d
    own, _ = boot.report(2)
    expect(own[0], image)
    assert "cran-own-tools" in own[0], own
    print(f"PASS an image with its own tools kept them, first window after {boot.took:.2f} s", flush=True)
    lines, text = boot.report(0)
    assert "forked 'base:@linux'" in text, text[-3000:]
    expect(lines[0], {name: tools.sum(name) for name in image})
    assert lines[0]["link"] == "/mnt/cranos/bin/xdg-open", lines
    print(f"PASS a new container took the tools of the EFI, first window after {boot.took:.2f} s", flush=True)

    d.post("/vm/warm_base", {"image": "desktop"})
    boot.wait("the template", lambda: boot.saved("base:@linux"), 90)
    lines, text = boot.report(0)
    assert "forked 'base:@linux'" in text, text[-3000:]
    expect(lines[0], {name: tools.sum(name) for name in image})
    if "cranos_snap_wait" in image:
        assert lines[0].get("cran-wait-socket-v1") == "mark", lines
    assert own[0]["link"] != "/mnt/cranos/bin/xdg-open" and lines[0]["link"] == "/mnt/cranos/bin/xdg-open", (own, lines)
    assert (own[0]["fonts"], lines[0]["fonts"]) == ("line", "rules"), (own, lines)
    # The image has no vfs_ro. So no script may see its marker.
    assert "vfs_ro" in image or "cran-vfs-ro-v1" not in lines[0], lines
    print(f"PASS a start from the template has them too, first window after {boot.took:.2f} s", flush=True)

    before = len(boot.text())
    calculate(boot, tools)
    assert "keeps" not in boot.text()[before:]
    print("PASS an X11 program of the image draws through the bridge of the EFI", flush=True)

    boot.report(0, close=True)
    boot.wait("the kept memory", lambda: boot.saved("app:desktop/report"))
    time.sleep(3)
    return boot.kinds


def second(boot, tools, image, old, kinds, older):
    """The desktop with the tools B. The template and the kept memory have the tools A."""
    d = boot.d
    assert boot.saved("base:@linux") or "slot(s)" in boot.text(), d.get("/vm/snapshots")
    before = len(boot.text())
    lines, text = boot.report(0, kept=True)
    assert "forked 'app:desktop/report'" in text, text[-3000:]
    # The last line comes from the time after the restart.
    expect(lines[-1], {name: old.sum(name) for name in image})
    assert boot.kinds == kinds, (boot.kinds, kinds)
    print("PASS a program from kept memory kept its tools and its Linux kernel", flush=True)

    # A start from its own kept memory needs no template.
    if boot.saved("app:desktop/calc"):
        d.client.delete("/vm/snapshots", {"name": "app:desktop/calc"})
    calculate(boot, tools)
    text = boot.text()[before:]
    assert "forked 'base:@linux'" in text, text[-3000:]
    trace = boot.text()
    assert trace.count("[linux-base] preparing") == 1, trace[-3000:]
    assert trace.index("[linux-base] preparing") < trace.index("forked 'base:@linux'")
    print("PASS the desktop rebuilt Linux once before the first fresh launch", flush=True)

    # The program ended by itself. Its next start is a fresh one.
    if boot.saved("app:desktop/report"):
        d.client.delete("/vm/snapshots", {"name": "app:desktop/report"})
    lines, text = boot.report(0)
    assert "forked 'app:desktop/report'" not in text, text[-3000:]
    expect(lines[0], {name: tools.sum(name) for name in image})
    assert (boot.kinds != kinds) == older, (boot.kinds, kinds)
    print("PASS a fresh start got the new tools" + " and the new Linux kernel" * older, flush=True)

    job = d.post("/tool", {"name": "vm_exec", "args": {
        "action": "run", "backend": "linux_guest", "blk": "vol0:/cranos/own.img", "inputs": "", "cmd": "mapfile -t k </proc/filesystems; echo ${#k[@]} >/work/out/kinds; cat /work/out/kinds"}})
    assert "exit_status=0" in job["result"] and re.search(rf"\b{boot.kinds}\b", job["result"]), job
    print("PASS a build job ran with the same Linux kernel", flush=True)


def broken(boot, tools, image):
    """The display programs of this EFI do not start in the image."""
    boot.d.client.delete("/vm/snapshots", {"name": "app:desktop/report"})
    lines, text = boot.report(0)
    want = {name: tools.sum(name) for name in image} | {name: image[name] for name in ("x11", "wl_headless")}
    expect(lines[0], want)
    for name in ("x11", "wl_headless"):
        assert f"CranOS keeps {name} of this image" in text, text[-3000:]
    print("PASS a tool that does not start left the copy of the image", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("efi", "kernel", "app-kernel", "initrd", "image", "capture"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--before", type=Path, help="the EFI of an older CranOS for the first boot")
    args = parser.parse_args()
    args.capture.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="cranos-tools-") as directory:
        tmp = Path(directory)
        tools = Tools(args.efi)
        assert tools.size < 3 << 20, tools.size
        script = {name: without_comment(tools.data(name)) for name in ("launch.sh", "session.sh")}
        later = tools.write(tmp / "later.efi", script)
        start = args.before or args.efi
        before = Tools(start)
        # The scripts are the later ones too. So a mixed set would show.
        no_start = later.write(tmp / "broken.efi", {
            name: b"#!/usr/bin/false\n".ljust(len(tools.data(name)), b"\n") for name in ("x11", "wl_headless")})
        system, own = images(tmp, args.image)
        image = of_image(system, tmp)
        assert {"x11", "wl_headless", "launch.sh", "session.sh"} <= image.keys(), image
        print("The image has", ", ".join(image), flush=True)
        same = [name for name in image if image[name] == before.sum(name)]
        # A display program with the same bytes could not show which one runs.
        assert not {"x11", "wl_headless", "launch.sh", "session.sh"} & set(same), same
        cfg, store, disk = tmp / "LINUX.CFG", tmp / "snapshots.img", tmp / "disk.img"
        cfg.write_text(CATALOG)
        # The store needs real blocks. mke2fs leaves a hole for each block of zeros.
        with store.open("wb") as file:
            for _ in range(STORE_BYTES >> 20):
                file.write(b"\xff" * (1 << 20))
        build_gpt_ext4_disk(str(system), str(disk), str(tmp / "root"), kernel=str(args.kernel),
                            others={"cranos/own.img": own, "cranos/vmlinuz-cranos-app": args.app_kernel,
                                    "cranos/snapshots.img": store})
        kinds = []
        for name, efi, exercise in (("a", start, lambda b: kinds.append(first(b, before, image))),
                                    ("b", tmp / "later.efi", lambda b: second(b, later, image, before, kinds[0], bool(args.before))),
                                    ("c", tmp / "broken.efi", lambda b: broken(b, no_start, image))):
            # The automatic size of a guest follows the memory of the computer. An update changes it too.
            home, memory = tmp / name, 8192 if name == "a" else 8128
            home.mkdir()
            esp = home / "esp.img"
            build_image(str(efi), str(esp), None,
                        extra_esp_files=[("CRANOSBL.CPO", str(args.initrd)), ("LINUX.CFG", str(cfg))])
            try:
                probe(home, esp, model_disk=disk, memory_mib=memory, cpus=4, exercise=lambda port: exercise(
                    Boot(CranosClient("127.0.0.1", port), home / "serial.log", args.capture)))
            finally:
                shutil.copyfile(home / "serial.log", args.capture / f"serial-{name}.log")


if __name__ == "__main__":
    main()
