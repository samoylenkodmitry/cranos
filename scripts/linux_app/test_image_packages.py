#!/usr/bin/env python3
"""Check the package list of an installed image."""
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import image_packages
from image_packages import plan

SHOP = {"shop": ("official", "shop")}


class PlanTests(unittest.TestCase):
    def test_a_new_container_holds_its_package_only(self):
        self.assertEqual(plan(None, [], "shop", "official", False), {"shop": ("official", "")})

    def test_an_image_from_an_older_installer_gets_a_list_on_its_next_install(self):
        self.assertEqual(plan(None, ["old-name"], "shop", "official", False), {"shop": ("official", "old-name")})

    def test_an_image_without_a_list_takes_no_other_package(self):
        for programs, add in ((["shop"], True), ([], True), (["shop", "editor"], False)):
            with self.assertRaisesRegex(ValueError, "no package list"):
                plan(None, programs, "editor", "official", add)

    def test_an_added_package_comes_last_and_the_others_stay(self):
        installed = {**SHOP, "words": ("official", "")}
        self.assertEqual(list(plan(installed, ["shop"], "editor", "aur", True).items()),
                         [("shop", ("official", "shop")), ("words", ("official", "")), ("editor", ("aur", ""))])

    def test_a_second_install_keeps_every_package_and_program(self):
        installed = {**SHOP, "editor": ("official", "edit")}
        self.assertEqual(list(plan(installed, ["shop", "edit"], "shop", "official", False).items()),
                         [("editor", ("official", "edit")), ("shop", ("official", "shop"))])

    def test_a_program_of_the_catalog_must_be_in_the_list(self):
        with self.assertRaisesRegex(ValueError, "does not name the program editor"):
            plan(SHOP, ["shop", "editor"], "shop", "official", False)

    def test_a_broken_list_is_rejected(self):
        for text in ("shop\n", "shop mirror shop\n", "shop official shop more\n",
                     "words official -\nwords aur -\n"):
            with self.assertRaises(ValueError):
                image_packages.parse(text)
        installed = {**SHOP, "words": ("aur", "")}
        self.assertEqual(image_packages.parse(image_packages.render(installed)), installed)


@unittest.skipUnless(shutil.which("mkfs.ext4") and shutil.which("debugfs"), "needs e2fsprogs")
class ImageTests(unittest.TestCase):
    def image(self, files):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        tree = Path(directory.name) / "tree"
        tree.mkdir()
        for name, text in files.items():
            (tree / name).write_text(text)
        image = Path(directory.name) / "pkg.img"
        with image.open("xb") as file:
            file.truncate(8 << 20)
        subprocess.run(["mkfs.ext4", "-q", "-F", "-d", tree, image], check=True)
        return image

    def test_the_list_comes_back_from_an_image(self):
        self.assertEqual(image_packages.read(self.image({image_packages.NAME: image_packages.render(SHOP)})), SHOP)
        self.assertIsNone(image_packages.read(self.image({"other": "x"})))

    def test_an_unreadable_image_is_no_image_without_a_list(self):
        image = self.image({image_packages.NAME: ""})
        with self.assertRaisesRegex(ValueError, "list of the image is broken"):
            image_packages.read(image)
        image.write_bytes(bytes(8 << 20))
        with self.assertRaisesRegex(ValueError, "cannot read"):
            image_packages.read(image)
        image.unlink()
        with self.assertRaisesRegex(ValueError, "cannot read"):
            image_packages.read(image)


if __name__ == "__main__":
    unittest.main()
