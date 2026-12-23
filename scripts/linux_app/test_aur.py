#!/usr/bin/env python3
"""Check the build order of AUR packages without a network."""
from pathlib import Path
import sys
import unittest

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


if __name__ == "__main__":
    unittest.main()
