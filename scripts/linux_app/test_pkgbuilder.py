#!/usr/bin/env python3
"""Run pkgbuilder.sh with the real pacman against a hostile local mirror.

The test makes its own master keys, packager keys, packages and repository. It needs
pacman, pacman-key, gpg and fakeroot. It changes no file outside its temporary directory.
"""
import hashlib
import io
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import build as linux_build
import build_pkgbuilder
import image_packages

TOOLS = ("pacman", "pacman-key", "gpg", "gpgconf", "fakeroot", "mkfs.ext4", "debugfs")
MISSING = [tool for tool in TOOLS if shutil.which(tool) is None]
# The packager stub copies one file of each package from the sysroot into the image.
STUB = """
import sys
from pathlib import Path
args = dict(zip(sys.argv[1::2], sys.argv[2::2]))
out = Path(args["--out"])
out.mkdir()
listed = [line.split() for line in Path(args["--packages"]).read_text().splitlines()]
files = [Path(args["--sysroot"], "usr/bin", package).read_bytes() for package, _, _ in listed]
(out / (args["--image"] + ".img")).write_bytes(b"".join(files))
package, _, program = listed[-1]
program = package if program == "-" else program
row = "" if package == "words" else f"{args['--image']} {program}+web Hello World\\n"
(out / "LINUX.CFG").write_text(row)
"""


def archive(path, files):
    with tarfile.open(path, "w:xz") as tar:
        for name, data in files:
            info = tarfile.TarInfo(name)
            info.size, info.mode = len(data), 0o755
            tar.addfile(info, io.BytesIO(data))


def package(path, name, payload):
    info = (f"pkgname = {name}\npkgver = 1.0-1\npkgdesc = Signature test\narch = any\n"
            "builddate = 1700000000\nsize = 6\n")
    archive(path, [(".PKGINFO", info.encode()), (f"usr/bin/{name}", payload)])


def write_database(path, packages):
    """Write a pacman database that matches the published files, as any mirror can."""
    entries = []
    for file, name, version, arch in packages:
        data = file.read_bytes()
        fields = {"FILENAME": file.name, "NAME": name, "VERSION": version, "ARCH": arch,
                  "PACKAGER": "Test <packager@example.org>", "CSIZE": len(data), "ISIZE": 6,
                  "SHA256SUM": hashlib.sha256(data).hexdigest()}
        desc = "".join(f"%{key}%\n{value}\n\n" for key, value in fields.items())
        entries.append((f"{name}-{version}/desc", desc.encode()))
    archive(path, entries)


@unittest.skipIf(MISSING and not os.environ.get("CI"), f"needs {', '.join(MISSING)}")
class SignatureTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # A short path keeps the gpg-agent socket below its length limit.
        cls.directory = tempfile.TemporaryDirectory(prefix="cranos-sig-")
        cls.addClassCleanup(cls.directory.cleanup)
        cls.base = Path(cls.directory.name)
        cls.home = cls.base / "keys"
        cls.home.mkdir(mode=0o700)
        cls.addClassCleanup(subprocess.run, ["gpgconf", "--homedir", cls.home, "--kill", "all"])
        masters = [cls.key(f"master{i}") for i in range(3)]
        # Arch accepts a packager key with signatures from three master keys.
        cls.packager = cls.key("packager", masters)
        cls.untrusted = cls.key("untrusted", masters[:2])
        cls.unknown = cls.key("unknown", masters)
        keyrings = cls.base / "keyrings"
        keyrings.mkdir()
        cls.gpg("--output", keyrings / "test.gpg", "--export", *masters, cls.packager, cls.untrusted)
        (keyrings / "test-trusted").write_text("".join(f"{key}:4:\n" for key in masters))
        (keyrings / "test-revoked").write_text("")
        cls.tree = cls.base / "tree"
        build_pkgbuilder.pacman_keyring(linux_build.Image(cls.tree), keyrings, "test")

    @classmethod
    def gpg(cls, *args):
        return subprocess.run(["gpg", "--homedir", cls.home, "--batch", "--yes", "--quiet",
                               "--pinentry-mode", "loopback", "--passphrase", "", *args],
                              check=True, text=True, stdout=subprocess.PIPE).stdout

    @classmethod
    def key(cls, name, signers=()):
        cls.gpg("--quick-gen-key", f"{name} <{name}@example.org>", "ed25519", "sign", "never")
        listing = cls.gpg("--with-colons", "--list-keys", f"{name}@example.org")
        fingerprint = re.search(r"^fpr:+([0-9A-F]+):", listing, re.M)[1]
        for signer in signers:
            cls.gpg("--local-user", signer, "--quick-sign-key", fingerprint)
        return fingerprint

    def install(self, *, signer=None, altered=False, config=lambda text: text, names=None, installed=None):
        """Publish the packages, install one of them, and return (receipt, images, log).

        `installed` holds the files of the image that the container has before the install.
        """
        root = Path(tempfile.mkdtemp(dir=self.base))
        for name in ("tmp", "etc", "dev", "host", "out", "mirror/core", "mirror/extra"):
            (root / name).mkdir(parents=True)
        shutil.copytree(self.tree, root / "mnt")
        (root / "mnt/arch_pkg.py").write_text(STUB)
        shutil.copy2(HERE / "image_packages.py", root / "mnt")
        if installed is not None:
            for name, text in installed.items():
                (root / "old").mkdir(exist_ok=True)
                (root / "old" / name).write_text(text)
            image = root / "out/pkg_shop.img"
            image.write_bytes(bytes(8 << 20))
            subprocess.run(["mkfs.ext4", "-q", "-F", "-d", root / "old", image], check=True)
            self.old_image = image.read_bytes()
        (root / "mnt/etc/pacman.d/mirrorlist").write_text(f"Server = file://{root}/mirror/$repo\n")

        published = []
        for name in ("hello", "other", "words"):
            file = root / f"mirror/extra/{name}-1.0-1-any.pkg.tar.xz"
            package(file, name, f"{name}\n".encode())
            if signer:
                self.gpg("--local-user", signer, "--detach-sign", file)
            if altered:
                # The mirror changes one byte of the program and leaves a well-formed package.
                package(file, name, b"jello\n")
            published.append((file, name, "1.0-1", "any"))
        write_database(root / "mirror/extra/extra.db", published)
        write_database(root / "mirror/core/core.db", [(published[0][0], "base", "1.0-1", "any")])

        job = root / "job.json"
        job.write_text(json.dumps({"package": "hello", "job_id": 7, **(names or {})}))
        # Move the guest paths of the script below the temporary root.
        text = (HERE / "pkgbuilder.sh").read_text(encoding="utf-8")
        text = re.sub(r"(?<![\w/}])/(mnt|tmp|etc|host|dev/ttyS0)(?![\w-])", rf"{root}/\1", text)
        script = root / "pkgbuilder.sh"
        script.write_text(config(text))
        subprocess.run(["fakeroot", "--", "bash", script], timeout=60, stderr=subprocess.DEVNULL, env={
            # Ubuntu keeps debugfs in /usr/sbin.
            "PATH": "/usr/bin:/bin:/usr/sbin:/sbin", "LANG": "C.UTF-8", "CRANOS_INSTALL_JOB": str(job),
            "CRANOS_IMAGES_OUT": str(root / "out")})
        raw = (root / "out/CRANINST.OK").read_bytes()
        # The kernel reads no more than 4096 bytes.
        self.assertLess(len(raw), 4096)
        receipt = json.loads(raw)
        self.assertEqual((receipt["package"], receipt["job_id"]), ((names or {}).get("package", "hello"), 7))
        images = {path.name: path.read_bytes() for path in (root / "out").glob("*.img*")}
        log = root / "tmp/cranos-pkgbuilder.log"
        return receipt, images, log.read_text() if log.exists() else ""

    def rejected(self, reason, **mirror):
        receipt, images, log = self.install(**mirror)
        self.assertFalse(receipt["ok"], log)
        self.assertRegex(receipt["error"], reason, log)
        self.assertEqual(images, {}, log)

    def test_signed_package_installs(self):
        receipt, images, log = self.install(signer=self.packager)
        self.assertTrue(receipt["ok"], log)
        self.assertEqual(images, {"pkg_hello.img": b"hello\n"})

    def test_the_job_names_the_image_and_the_program(self):
        receipt, images, log = self.install(
            signer=self.packager, names={"image": "pkg2_a_pb", "program": "old-name"})
        self.assertTrue(receipt["ok"], log)
        self.assertEqual((receipt["image"], receipt["program"]), ("pkg2_a_pb", "old-name"))
        self.assertEqual(images, {"pkg2_a_pb.img": b"hello\n"})

    def test_a_package_joins_an_existing_container(self):
        job = {"image": "pkg_shop", "programs": ["old-name"], "add": True}
        listed = {image_packages.NAME: "other official old-name\n"}
        receipt, images, log = self.install(signer=self.packager, names=job, installed=listed)
        self.assertTrue(receipt["ok"], log)
        self.assertEqual((receipt["image"], receipt["program"], receipt["label"]),
                         ("pkg_shop", "hello", "Hello World"))
        self.assertEqual(images, {"pkg_shop.img": b"other\nhello\n"})

        # A dictionary has no application, so the catalog gets no entry.
        receipt, images, log = self.install(signer=self.packager, names={**job, "package": "words"},
                                            installed=listed)
        self.assertEqual((receipt["ok"], receipt["program"], receipt["label"]), (True, "", ""), log)
        self.assertEqual(images, {"pkg_shop.img": b"other\nwords\n"})

    def test_a_second_install_keeps_the_other_packages_of_the_container(self):
        receipt, images, log = self.install(
            signer=self.packager, names={"image": "pkg_shop", "programs": ["hello-app", "other-app"]},
            installed={image_packages.NAME: "hello official hello-app\nother official other-app\n"})
        self.assertEqual((receipt["ok"], receipt.get("program")), (True, "hello-app"), log)
        self.assertEqual(images, {"pkg_shop.img": b"other\nhello\n"})

    def test_the_receipt_has_the_last_line_of_a_failed_step(self):
        self.rejected("can't open file .*no-packager.py", signer=self.packager,
                      config=lambda text: text.replace("arch_pkg.py \"", "no-packager.py \""))

    def test_the_job_can_bring_the_package_list(self):
        # The builder of a new CranOS gets an empty folder. It cannot read the installed image.
        job = {"image": "pkg_shop", "programs": ["old-name"], "add": True}
        receipt, images, log = self.install(
            signer=self.packager, names={**job, "installed": "other official old-name\n"})
        self.assertEqual((receipt["ok"], receipt.get("program")), (True, "hello"), log)
        self.assertEqual(images, {"pkg_shop.img": b"other\nhello\n"})
        for text, reason in ((None, "no package list"), ("", "list of the image is broken"),
                             ("words official -\n", "does not name the program old-name")):
            receipt, images, log = self.install(signer=self.packager, names={**job, "installed": text})
            self.assertFalse(receipt["ok"], log)
            self.assertRegex(receipt["error"], reason)
            self.assertEqual(images, {})

    def test_a_failed_addition_keeps_the_installed_image(self):
        job = {"image": "pkg_shop", "programs": ["other"], "add": True}
        listed = {image_packages.NAME: "other official other\n"}
        for reason, signer, installed in (
                ("no package list", self.packager, {"readme": "built on a host"}),
                ("does not name the program other", self.packager, {image_packages.NAME: "words official -\n"}),
                ("^pacman: ", None, listed)):
            receipt, images, log = self.install(signer=signer, names=job, installed=installed)
            self.assertFalse(receipt["ok"], log)
            self.assertRegex(receipt["error"], reason, log)
            self.assertEqual(images, {"pkg_shop.img": self.old_image})

    def test_a_name_with_a_path_is_rejected(self):
        for names in ({"image": "../pkg"}, {"image": "pkg", "program": "a/b"},
                      {"image": "pkg", "programs": ["a", "--add"]}):
            receipt, images, _ = self.install(signer=self.packager, names=names)
            self.assertEqual((receipt["ok"], receipt["error"]), (False, "invalid image or program name"))
            self.assertEqual(images, {})

    def test_the_image_is_on_the_disk_before_it_replaces_the_old_one(self):
        # A sync without a file name does not cross the FUSE mount of the output directory.
        def trace(text):
            return text.replace("set -euo pipefail\n", """set -euo pipefail
sync() { echo "TRACE sync ${*##*/}"; command sync "$@"; }
mv() { echo "TRACE mv ${*: -1}" | sed 's,mv .*/,mv ,'; command mv "$@"; }
""", 1).replace("write_receipt 1 ", "echo TRACE receipt\nwrite_receipt 1 ")

        receipt, _, log = self.install(signer=self.packager, config=trace)
        self.assertTrue(receipt["ok"], log)
        self.assertEqual(re.findall(r"^TRACE (.*)$", log, re.M),
                         ["sync pkg_hello.img.tmp", "mv pkg_hello.img", "sync out", "receipt"])

    def test_progress_stages_are_logged_in_order(self):
        receipt, _, log = self.install(signer=self.packager)
        self.assertTrue(receipt["ok"], log)
        stages = re.findall(r"^(downloading \d+ official|packaging |writing |installed )", log, re.M)
        self.assertEqual(
            stages,
            ["downloading 1 official", "packaging ", "writing ", "installed "],
            log,
        )

    def test_altered_package_is_rejected(self):
        self.rejected(r'^pacman: hello: signature from "packager .*" is invalid; .*PGP signature',
                      signer=self.packager, altered=True)

    def test_unsigned_package_is_rejected(self):
        self.rejected(r"^pacman: .*hello.*(\.sig|signature)", signer=None)

    def test_key_without_three_master_signatures_is_rejected(self):
        self.rejected(r'signature from "untrusted .*" is (unknown|marginal) trust', signer=self.untrusted)

    def test_key_outside_the_keyring_is_rejected(self):
        self.rejected(r"^pacman: .*required key missing from keyring", signer=self.unknown)

    def test_only_the_signature_stops_the_altered_package(self):
        # Without this control a broken archive or checksum could pass for a signature check.
        def unsigned(text):
            changed = re.sub(r"^SigLevel = .*$", "SigLevel = Never", text, flags=re.M)
            self.assertNotEqual(changed, text)
            return changed

        receipt, images, log = self.install(signer=self.packager, altered=True, config=unsigned)
        self.assertTrue(receipt["ok"], log)
        self.assertEqual(images, {"pkg_hello.img": b"jello\n"})

    def test_missing_keyring_stops_the_install(self):
        self.rejected("no usable Arch keyring", signer=self.packager,
                      config=lambda text: text.replace("/gnupg/{pubring.gpg", "/gnupg/{absent.gpg"))

    def test_image_receives_public_key_files_only(self):
        found = sorted(str(path.relative_to(self.tree)) for path in self.tree.rglob("*") if path.is_file())
        self.assertEqual(found, [f"etc/pacman.d/gnupg/{name}"
                                 for name in ("gpg.conf", "pubring.gpg", "trustdb.gpg")])
        packets = subprocess.run(["gpg", "--homedir", self.home, "--list-packets",
                                  self.tree / "etc/pacman.d/gnupg/pubring.gpg"],
                                 check=True, text=True, capture_output=True).stdout
        self.assertIn(":public key packet:", packets)
        self.assertNotIn("secret key packet", packets)


if __name__ == "__main__":
    unittest.main()
