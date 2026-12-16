#!/usr/bin/env python3
"""Check the frozen planner without compiling or running code from a snapshot."""
import json
from pathlib import Path
import struct
import tempfile
import unittest

from freeze_build import TARGET, project, write_volume


class Projection(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name).resolve()
        self.root = self.base / "tree"
        self.dest = self.base / "out"
        self.graph = {"version": 1, "roots": [0], "units": []}
        self.meta = {"packages": []}
        for name, package, kind in [("app", "cranos", "bin"), ("lib", "vendor/dep", "lib")]:
            folder = self.root / package
            (folder / "src").mkdir(parents=True)
            (folder / "src/lib.rs").write_text("// shared\n")
            (folder / "Cargo.toml").write_text(name)
            # Cargo may retain the relative vendor path from .cargo/config.toml.
            path = self.root / "cranos/.." / package
            self.meta["packages"].append({"id": name, "manifest_path": str(path / "Cargo.toml")})
            self.graph["units"].append({
                "pkg_id": name, "mode": "build", "platform": str(self.root / "cranos" / TARGET),
                "target": {"kind": [kind], "crate_types": [kind], "name": name,
                           "edition": "2024", "src_path": str(path / "src/lib.rs")},
                "dependencies": [], "features": ["b", "a"],
            })
        self.graph["units"][0]["dependencies"].append({"index": 1, "extern_crate_name": "renamed"})
        (self.root / "cranos/Cargo.lock").write_text("version = 4\n")

    def project(self):
        project(self.root, self.dest, "b"*64, "a"*64, self.graph, self.meta)

    def test_aliases_topology_relocation_and_atomic_publish(self):
        self.project()
        plan = (self.dest / "plan").read_text().splitlines()
        self.assertEqual(plan[1:], ["lib 2024 vendor/dep/src/lib.rs +a +b",
                                    "app 2024 cranos/src/lib.rs +a +b renamed=0"])
        out = self.base / "volume"
        pin = write_volume(self.dest, out)
        data = out.read_bytes()
        self.assertEqual(data[12:44].hex(), pin)
        size, = struct.unpack_from("<I", data, 8)
        self.assertEqual(len(data[4096:4096+size].splitlines()), 6)
        self.assertEqual(len(data), 7*4096)  # header, index and five unique objects
        (self.dest / "cranos/Cargo.lock").write_text("changed")
        with self.assertRaises(FileExistsError):
            write_volume(self.dest, out)
        self.assertEqual(out.read_bytes(), data)
        self.assertNotEqual(pin, write_volume(self.dest, self.base / "other"))

    def test_rejects_non_target_units_and_bad_edges(self):
        base = json.dumps(self.graph)
        for change in ({"mode": "run-custom-build"}, {"platform": None},
                       {"dependencies": [{"index": 0, "extern_crate_name": "cycle"}]},
                       {"features": ["--cfg=bad"]}):
            self.graph = json.loads(base)
            self.graph["units"][1].update(change)
            with self.assertRaises(ValueError):
                self.project()
        for kind in ("proc-macro", "custom-build", "cdylib"):
            self.graph = json.loads(base)
            self.graph["units"][1]["target"]["kind"] = [kind]
            with self.assertRaises(ValueError):
                self.project()
        self.assertFalse(self.dest.exists())


if __name__ == "__main__":
    unittest.main()
