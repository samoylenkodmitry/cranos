#!/usr/bin/env python3
"""Check the build order of AUR packages. On Arch, also build packages of a local AUR.

The builds need the Arch mirrors, makepkg and user namespaces. They change no file outside their
temporary directory.
"""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import http.server
import io
import json
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tarfile
import tempfile
import threading
import unittest
from unittest import mock
import urllib.parse

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import aur
from aur import BuildError, Source, parse_srcinfo, plan

SPLIT = """
pkgbase = shop
\tpkgver = 1
\tmakedepends = git
\tmakedepends_x86_64 = nasm
\tmakedepends_aarch64 = other
\tdepends = gtk3>=3.24
\tcheckdepends = tests
\toptdepends = extra: more
\tsource = https://example.org/?a=b

pkgname = shop
\tdepends = shop-data
\tdepends = qt6-base

pkgname = shop-data
\tdepends =

pkgname = shop-server
\tdepends = database
"""


class SrcinfoTests(unittest.TestCase):
    def test_a_build_needs_its_tools_and_the_libraries_of_the_wanted_package(self):
        source = parse_srcinfo(SPLIT, "shop")
        self.assertEqual((source.base, source.packages), ("shop", ["shop", "shop-data", "shop-server"]))
        self.assertEqual(source.needs, ["git", "nasm", "gtk3>=3.24", "shop-data", "qt6-base"])

    def test_broken_text_is_rejected(self):
        for text in ("", "pkgbase = shop", "pkgname = shop", "pkgbase = ../x\npkgname = x",
                     "pkgbase = shop\npkgname = a/b", "pkgbase = shop\npkgname = --root"):
            with self.assertRaisesRegex(BuildError, "broken .SRCINFO"):
                parse_srcinfo(text, "shop")


class LoadTests(unittest.TestCase):
    def load(self, *answers):
        with (mock.patch.object(aur.urllib.request, "urlopen", side_effect=map(io.BytesIO, answers)) as asked,
              mock.patch.object(aur.time, "sleep")):
            try:
                return aur.fetch_url("https://aur.example/x.tar.gz", 100), asked.call_count
            except aur.BuildError as error:
                return str(error), asked.call_count

    def test_an_empty_answer_is_asked_again(self):
        self.assertEqual(self.load(b"", b"", b"archive"), (b"archive", 3))
        error = "cannot load https://aur.example/x.tar.gz: the answer is empty"
        self.assertEqual(self.load(b"", b"", b"", b""), (error, 4))


class PlanTests(unittest.TestCase):
    ARCH = {"git", "gtk3>=3.24", "qt6-base", "python>=3"}

    def order(self, sources, *wanted):
        by_name = {name: source for source in sources for name in source.packages}
        builds = plan(list(wanted), by_name.get, self.ARCH.__contains__)
        return [(source.base, packages, arch) for source, packages, arch in builds]

    def test_an_aur_dependency_comes_first(self):
        shop = Source("shop", ["shop"], ["git", "engine>=2", "gtk3>=3.24"])
        engine = Source("engine", ["engine", "engine-docs"], ["python>=3", "core"])
        core = Source("core", ["core"])
        self.assertEqual(self.order([shop, engine, core], "shop"),
                         [("core", ["core"], []), ("engine", ["engine"], ["python>=3"]),
                          ("shop", ["shop"], ["git", "gtk3>=3.24"])])

    def test_one_script_builds_all_its_wanted_packages_once(self):
        shop = Source("shop", ["shop", "shop-data"], ["shop-data", "git"])
        tool = Source("tool", ["tool"], ["shop-data"])
        self.assertEqual(self.order([shop, tool], "shop", "tool"),
                         [("shop", ["shop", "shop-data"], ["git"]), ("tool", ["tool"], [])])

    def test_a_package_brings_the_other_packages_of_its_script(self):
        needs = {"shop": ["shop-data"], "shop-data": ["fonts", "git"], "shop-server": ["database"]}
        def fetch(name):
            if name == "fonts":
                return Source("fonts", ["fonts"])
            return Source("shop", list(needs), needs[name]) if name in needs else None
        builds = plan(["shop"], fetch, self.ARCH.__contains__)
        self.assertEqual([(source.base, packages, arch) for source, packages, arch in builds],
                         [("fonts", ["fonts"], []), ("shop", ["shop", "shop-data"], ["git"])])

    def test_an_unknown_dependency_has_a_clear_error(self):
        with self.assertRaisesRegex(BuildError, "^shop needs lib32-gtk3: Arch and the AUR have no"):
            self.order([Source("shop", ["shop"], ["lib32-gtk3"])], "shop")
        with self.assertRaisesRegex(BuildError, "^shop: Arch and the AUR have no"):
            self.order([], "shop")

    def test_a_loop_has_an_end(self):
        sources = [Source("a", ["a"], ["b"]), Source("b", ["b"], ["c"]), Source("c", ["c"], ["b"])]
        with self.assertRaisesRegex(BuildError, "^b needs c needs b$"):
            self.order(sources, "a")
        chain = [Source(f"p{i}", [f"p{i}"], [f"p{i + 1}"]) for i in range(100)]
        with self.assertRaisesRegex(BuildError, "more than 32 packages"):
            self.order(chain, "p0")


NAMESPACE = ["unshare", "--map-root-user", "--map-auto", "--mount", "--pid", "--fork", "--mount-proc"]


def can_build():
    # Debian has pacman and makepkg too, but no keys of the Arch packagers.
    return Path("/etc/pacman.d/gnupg").is_dir() and all(map(shutil.which, ("pacman", "makepkg", "unshare"))) and subprocess.run(
        [*NAMESPACE, "true"], capture_output=True).returncode == 0


class LocalAur(http.server.BaseHTTPRequestHandler):
    """Answers like the AUR. `packages` maps a name to its build script and .SRCINFO."""
    packages = {}

    def do_GET(self):
        url = urllib.parse.urlparse(self.path)
        if url.path == "/rpc/v5/info":
            name = urllib.parse.parse_qs(url.query)["arg[]"][0]
            found = [{"Name": name, "PackageBase": name}] if name in self.packages else []
            body = json.dumps({"results": found}).encode()
        else:
            name = Path(url.path).name.removesuffix(".tar.gz")
            data = io.BytesIO()
            with tarfile.open(fileobj=data, mode="w:gz") as tar:
                for file, text in self.packages[name].items():
                    info = tarfile.TarInfo(f"{name}/{file}")
                    info.size = len(text.encode())
                    tar.addfile(info, io.BytesIO(text.encode()))
            body = data.getvalue()
        self.send_response(200)
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *args):
        pass


def recipe(name, body, depends=(), makedepends=(), text="data\n", checksum=None):
    checksum = checksum or hashlib.sha256(text.encode()).hexdigest()
    lines = [f"pkgbase = {name}", *(f"\tdepends = {dep}" for dep in depends),
             *(f"\tmakedepends = {dep}" for dep in makedepends), f"pkgname = {name}"]
    script = (f"pkgname={name}\npkgver=1\npkgrel=1\narch=(any)\ndepends=({shlex.join(depends)})\n"
              f"makedepends=({shlex.join(makedepends)})\nsource=(data.txt)\nsha256sums=({checksum})\n"
              f"build() {{\n[[ $(id -u) == {aur.BUILDER} ]]\n}}\npackage() {{\n{body}\n}}\n")
    return {"PKGBUILD": script, ".SRCINFO": "\n".join(lines) + "\n", "data.txt": text}


# It runs in the namespace and prints the files of the packages.
DRIVER = """
import contextlib, io, json, sys, tarfile
from pathlib import Path
sys.path.insert(0, sys.argv.pop(1))
import aur
aur.SITE = sys.argv.pop(1)
out = io.StringIO()
with contextlib.redirect_stdout(out):
    aur.main()
packages = {}
for file in map(Path, out.getvalue().split()):
    with tarfile.open(file) as tar:
        packages[file.name.removesuffix(".pkg.tar")] = {
            m.name: tar.extractfile(m).read().decode() for m in tar if m.isreg() and m.name.startswith("usr/")}
left = [p.name for p in Path("/proc").iterdir() if p.name.isdigit() and p.stat().st_uid == aur.BUILDER]
print(json.dumps({"packages": packages, "processes": left,
                  "build root": (file.parent.parent / "root").exists()}))
"""


@unittest.skipUnless(can_build(), "needs Arch Linux with user namespaces")
class BuildTests(unittest.TestCase):
    def test_builds_of_a_local_aur(self):
        LocalAur.packages = {
            # The second build needs a program from the first one. The first leaves a process, settings
            # for makepkg and a file name with an option for pacman. It looks for the installer too.
            "engine": recipe("engine", 'install -Dm755 /dev/stdin "$pkgdir/usr/bin/engine" <<< "echo engine"\n'
                             "setsid sleep 1000 &\n"
                             'echo "PKGEXT=.none" | tee /tmp/left ~/.makepkg.conf\n'
                             "touch \"$PKGDEST\"/$'0\\n--overwrite=*\\n.pkg.tar'\n"
                             '! grep -l "[d]river.py" /proc/[0-9]*/cmdline || exit 1'),
            "shop": recipe("shop", '[[ ! -e /tmp/left && ! -e ~/.makepkg.conf ]] || exit 1\n'
                           'mkdir -p "$pkgdir/usr/share/shop"\n'
                           'bash /usr/bin/engine > "$pkgdir/usr/share/shop/made-by"\n'
                           'cp "$srcdir/data.txt" "$pkgdir/usr/share/shop/"', makedepends=["engine>=1", "bash"]),
            "broken": recipe("broken", "false"),
            "altered": recipe("altered", "true", checksum="0" * 64),
        }
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), LocalAur)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        with tempfile.TemporaryDirectory(prefix="cranos-aur-") as directory:
            base = Path(directory)
            config = base / "pacman.conf"
            # The builder guest has no package database of its own.
            config.write_text("[options]\nArchitecture = x86_64\nDBPath = /nonexistent\nGPGDir = /etc/pacman.d/gnupg\n"
                              "SigLevel = Required DatabaseOptional\nLocalFileSigLevel = Optional\n"
                              "[core]\nInclude = /etc/pacman.d/mirrorlist\n"
                              "[extra]\nInclude = /etc/pacman.d/mirrorlist\n")
            (base / "driver.py").write_text(DRIVER)

            def build(name):
                work = base / name
                work.mkdir()
                done = subprocess.run(
                    [*NAMESPACE, "bash", "-c", 'mount -t tmpfs none "$1" && mkdir "$1/cache" && exec "${@:2}"', "build",
                     work, sys.executable, "-B", base / "driver.py", HERE, f"http://127.0.0.1:{server.server_port}",
                     "--work", work / "work", "--config", config, "--cache", work / "cache", name],
                    text=True, capture_output=True, timeout=300)
                return done.returncode, done.stdout, done.stderr

            names = ("shop", "broken", "altered")
            with ThreadPoolExecutor() as pool:
                results = dict(zip(names, pool.map(build, names)))
        status, output, log = results["shop"]
        self.assertEqual(status, 0, log[-3000:])
        self.assertEqual(json.loads(output), {
            "packages": {"engine": {"usr/bin/engine": "echo engine\n"},
                         "shop": {"usr/share/shop/data.txt": "data\n", "usr/share/shop/made-by": "engine\n"}},
            "processes": [], "build root": False})
        for name in ("broken", "altered"):
            status, output, log = results[name]
            self.assertEqual((status, output), (1, ""), log[-3000:])
            self.assertRegex(log, rf"\nAUR: makepkg cannot build {name} \(status \d+\)\n$")
        self.assertIn("did not pass the validity check", results["altered"][2])


if __name__ == "__main__":
    unittest.main()
