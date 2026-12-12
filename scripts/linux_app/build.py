#!/usr/bin/env python3
"""Build a private Linux application image from installed x86-64 Arch packages.

The guest has no access to host profiles or the host X display. The web
option grants public HTTP and HTTPS access to the catalog browser.
"""
import argparse
from pathlib import Path
import platform
import re
import shutil
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent


class Image:
    def __init__(self, root):
        self.root = root

    def put(self, src, dst=None):
        src = Path(src)
        target = self.root / str(dst or src).lstrip("/")
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            shutil.copyfile(src, target)
            target.chmod(0o755 if src.stat().st_mode & 0o111 else 0o644)

    def write(self, name, data):
        dst = self.root / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(data, encoding="utf-8")

    def binary(self, src, dst=None):
        # Use ldd only for the system packages below and our own X11 client.
        self.put(src, dst)
        report = subprocess.check_output(["ldd", src], text=True, env={"PATH": "/usr/bin", "LC_ALL": "C"})
        if "not found" in report:
            raise RuntimeError(report)
        for name in re.findall(r"(/[^\s()]+) \(0x", report):
            self.put(name, "usr/lib/" + Path(name).name)

    def directory(self, name):
        shutil.copytree(name, self.root / name.lstrip("/"))

    def base(self, build):
        bridge = build / "bridge"
        subprocess.run(["cc", "-O2", "-Wall", "-Wextra", "-Werror", HERE / "x11.c",
                        "-o", bridge, "-lX11", "-lXtst"], check=True)
        self.binary(bridge, "x11")
        for program in ("bash", "cp", "cat", "chmod", "chown", "ln", "mkdir", "mount",
                        "setpriv", "tail", "sleep", "ip", "Xvfb", "xkbcomp"):
            self.binary("/usr/bin/" + program)
        self.put("/usr/bin/bash", "usr/bin/sh")
        for script in ("launch.sh", "session.sh"):
            self.put(HERE / script, script)
        for name in ("xkb", "locale"):
            self.directory("/usr/share/X11/" + name)
        self.put("/usr/share/zoneinfo/UTC", "etc/localtime")
        self.write("etc/cran-guest", "1\n")
        self.write("etc/passwd", "root:x:0:0:root:/root:/bin/bash\napp:x:1000:1000:app:/tmp/home:/bin/bash\n")
        self.write("etc/group", "root:x:0:\napp:x:1000:\n")
        self.write("etc/hosts", "127.0.0.1 localhost\n")
        self.write("etc/nsswitch.conf", "passwd: files\ngroup: files\nhosts: files\n")

    def network(self, build, release, url):
        bridge = build / "net"
        subprocess.run(["cc", "-O2", "-Wall", "-Wextra", "-Werror", HERE / "net.c",
                        "-o", bridge], check=True)
        self.binary(bridge, "net")
        module = subprocess.check_output(
            ["modinfo", "-k", release, "-F", "filename", "tun"], text=True).strip()
        if module.endswith(".zst"):
            subprocess.run(["zstd", "-dq", module, "-o", self.root / "tun.ko"], check=True)
        else:
            self.put(module, "tun.ko")
        self.put("/etc/ssl/certs/ca-certificates.crt")
        self.write("etc/nsswitch.conf", "passwd: files\ngroup: files\nhosts: files dns\n")
        self.write("etc/resolv.conf", "nameserver 10.77.0.1\n")
        self.write("url", url + "\n")

    def browser(self, book, article):
        self.put(HERE / "chrome.sh", "apps/chrome.sh")
        chrome = Path("/opt/google/chrome")
        self.binary(chrome / "chrome")
        self.binary(chrome / "chrome_crashpad_handler")
        for name in ("chrome_100_percent.pak", "chrome_200_percent.pak", "resources.pak",
                     "icudtl.dat", "v8_context_snapshot.bin", "locales/en-US.pak", "CHROME_VERSION_EXTRA"):
            self.put(chrome / name)
        # Chrome also loads X11, GTK and NSS modules dynamically.
        for name in ("libX11-xcb.so.1", "libgtk-3.so.0", "libgdk-3.so.0", "libsoftokn3.so",
                     "libfreeblpriv3.so", "libnssckbi.so", "libnss_files.so.2", "libnss_dns.so.2",
                     "libXcursor.so.1", "libXss.so.1", "libxkbcommon-x11.so.0", "libEGL.so.1",
                     "libGLESv2.so.2"):
            self.binary("/usr/lib/" + name)
        for lib in Path("/usr/lib").glob("libxcb-*.so.[0-9]"):
            self.binary(lib)
        self.directory("/usr/share/glib-2.0/schemas")
        for font in Path("/usr/share/fonts/TTF").glob("DejaVu*.ttf"):
            self.put(font)
        self.write("etc/fonts/fonts.conf",
                   "<fontconfig><dir>/usr/share/fonts</dir><cachedir>/tmp/fonts</cachedir></fontconfig>")
        if book:
            self.binary("/usr/bin/kiwix-serve")
            self.put(book, "library.zim")
            if article:
                self.write("article", article + "\n")

    def calculator(self):
        self.put(HERE / "calc.sh", "apps/calc.sh")
        self.binary("/usr/bin/xcalc")
        for name in ("XCalc", "XCalc-color"):
            self.put("/usr/share/X11/app-defaults/" + name)
        for family in ("75dpi", "misc"):
            self.directory("/usr/share/fonts/" + family)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", required=True, type=Path, help="new directory for the image and catalog")
    parser.add_argument("--zim", type=Path, help="a local archive to serve within the browser guest")
    parser.add_argument("--article", help="initial archive path, for example Steam")
    parser.add_argument("--calculator", action="store_true", help="include XCalc as a second client")
    parser.add_argument("--web", metavar="KERNEL_RELEASE",
                        help="grant public web access and include the TUN module for this Linux guest release")
    parser.add_argument("--url", help="initial public HTTPS page for --web")
    args = parser.parse_args()
    if args.url and (not args.web or not re.fullmatch(r"https://[A-Za-z0-9.-]+(/[A-Za-z0-9_.%/-]*)?", args.url)):
        parser.error("--url needs --web and a public HTTPS URL without credentials")
    if (platform.system(), platform.machine()) != ("Linux", "x86_64"):
        parser.error("build on the Linux machine with the installed applications")
    if args.article and (not args.zim or not re.fullmatch(r"[A-Za-z0-9_./%-]+", args.article)):
        parser.error("--article requires --zim and an encoded article path")
    if args.out.exists():
        parser.error("output directory already exists")
    with tempfile.TemporaryDirectory(dir=args.out.parent) as temporary:
        temp = Path(temporary)
        tree = temp / "tree"
        image = Image(tree)
        image.base(temp)
        image.browser(args.zim, args.article)
        catalog = "desktop chrome Google Chrome\n"
        if args.web:
            image.network(temp, args.web, args.url or "https://example.org/")
            catalog = "desktop chrome+web Google Chrome (Web)\n"
        if args.calculator:
            image.calculator()
            catalog += "desktop calc Calculator\n"
        files = sum(p.stat().st_size for p in tree.rglob("*") if p.is_file())
        size = files + max(192 << 20, files // 8)
        result = temp / "output"
        result.mkdir()
        disk = result / "desktop.img"
        with disk.open("xb") as f:
            f.truncate((size + (1 << 20) - 1) // (1 << 20) * (1 << 20))
        subprocess.run(["mkfs.ext4", "-q", "-F", "-d", tree, disk], check=True)
        (result / "LINUX.CFG").write_text(catalog)
        result.rename(args.out)
        print(f"Wrote {args.out} with a {disk.name} image and LINUX.CFG")


if __name__ == "__main__":
    main()
