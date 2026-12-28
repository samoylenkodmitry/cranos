#!/usr/bin/env python3
"""Check the frozen planner without compiling or running code from a snapshot."""
import copy
import hashlib
import json
from pathlib import Path
import struct
import tempfile
import unittest

from freeze_build import (
    LIVE_MACRO_WORKERS_LIMIT,
    SCOPED_UNIT_BYTES,
    TARGET,
    project,
    verified_settings,
    write_inputs,
    write_volume,
)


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

    def project(self, *, scoped=False):
        project(self.root, self.dest, "b"*64, "a"*64, self.graph, self.meta, scoped=scoped)

    def test_scoped_lists_follow_plan_order_and_exclude_nested_packages(self):
        nested = self.root / "cranos/src/nested"
        nested.mkdir()
        (nested / "Cargo.toml").write_text("nested")
        (nested / "data").write_text("unrelated")
        (self.root / "vendor/dep/README.md").write_text("dependency docs")
        self.project(scoped=True)
        self.assertTrue((self.dest / "plan").read_text().startswith("v5 "))
        self.assertEqual((self.dest / "inputs/0").read_text(),
                         "vendor/dep/Cargo.toml\nvendor/dep/README.md\nvendor/dep/src/lib.rs\n")
        self.assertEqual((self.dest / "inputs/1").read_text(), "cranos/Cargo.toml\ncranos/src/lib.rs\n")
        self.assertFalse((self.dest / "cranos/src/nested").exists())
        pin = write_volume(self.dest, self.base / "first")
        (self.dest / "inputs/0").write_text("vendor/dep/src/lib.rs\n")
        self.assertNotEqual(pin, write_volume(self.dest, self.base / "second"))

    def test_scoped_totals_can_exceed_one_workspace(self):
        units = self.graph["units"]
        for i in range(2, 34):
            units.append(copy.deepcopy(units[-1]))
            units[i-1]["dependencies"] = [{"index": i, "extern_crate_name": "next"}]
        with self.assertRaisesRegex(ValueError, "32 units"):
            self.project()
        for package in ["vendor/dep", "cranos"]:
            for i in range(600):
                (self.root / package / "src" / f"resource_{i:04d}_component_source.rs").touch()
        self.project(scoped=True)
        self.assertTrue((self.dest / "inputs/33").is_file())
        out = self.base / "large"
        write_volume(self.dest, out)
        self.assertGreater(struct.unpack_from("<I", out.read_bytes(), 8)[0], 128 << 10)

    def test_scoped_input_limits(self):
        for i, files in enumerate([[], ["plan"], ["cranos/../plan"], ["cranos/src/lib.rs"] * 2]):
            folder = self.base / str(i)
            folder.mkdir()
            with self.assertRaises(ValueError):
                write_inputs(folder, [files])
        with (self.root / "cranos/src/data").open("wb") as stream:
            stream.truncate(SCOPED_UNIT_BYTES)
        with self.assertRaisesRegex(ValueError, "oversized unit inputs"):
            self.project(scoped=True)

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

    def test_verified_settings(self):
        package = self.root / "vendor/dep"
        script = package / "build.rs"
        script.write_text("fn main() {}\n")
        tracked = b"cargo:rerun-if-changed=build.rs\n"
        fields = (b"cargo:rustc-check-cfg=cfg(optimize)\ncargo:rustc-cfg=optimize\n"
                  b'cargo:rustc-check-cfg=cfg(getrandom_backend, values(none(), "custom"))\n'
                  b'cargo:rustc-cfg=getrandom_backend="custom"\n'
                  b"cargo:rustc-env=STD_ENV_ARCH=x86_64\n"
                  b"cargo:rustc-env=CARGO_PKG_VERSION=0.4.4\n"
                  b"cargo:rustc-env=CRANPOSE_SOURCE_REF=795c0c9652509d8bef6d0e92d141df7e95dd631d\n"
                  b'cargo:rustc-env=CFG_LIST=["a", "b=c"]\n')
        stdout = tracked + fields
        digest = hashlib.sha256(stdout).hexdigest()
        self.assertEqual(verified_settings(stdout, digest, package), fields.decode().splitlines())
        # Scoped v5 also normalizes cargo:: double-colon directives, multi-name check-cfg,
        # cfg(feature, values(...)), leading-underscore check-cfg, and rerun-if-env-changed.
        v5_raw = (
            b"cargo::rerun-if-env-changed=CRANPOSE_SOURCE_REF\n"
            b"cargo::rustc-check-cfg=cfg(cranpose_web_runtime)\n"
            b'cargo:rustc-check-cfg=cfg(feature, values("result"))\n'
            b'cargo::rustc-check-cfg=cfg(__ashldi3, values("optimized-c"))\n'
            b"cargo:rustc-check-cfg=cfg(portable_atomic_no_asm,portable_atomic_s_mode)\n"
        )
        self.assertEqual(
            verified_settings(v5_raw, hashlib.sha256(v5_raw).hexdigest(), package, scoped=True),
            [
                "cargo:rustc-check-cfg=cfg(cranpose_web_runtime)",
                'cargo:rustc-check-cfg=cfg(feature, values("result"))',
                'cargo:rustc-check-cfg=cfg(__ashldi3, values("optimized-c"))',
                "cargo:rustc-check-cfg=cfg(portable_atomic_no_asm, portable_atomic_s_mode)",
            ],
        )
        self.assertEqual(verified_settings(b"", hashlib.sha256(b"").hexdigest(), package), [])
        with self.assertRaises(ValueError):
            verified_settings(stdout + b"cargo:rustc-cfg=extra\n", digest, package)
        script.unlink()
        with self.assertRaises(ValueError):
            verified_settings(stdout, digest, package)
        script.symlink_to(package / "Cargo.toml")
        with self.assertRaises(ValueError):
            verified_settings(stdout, digest, package)

    def test_rejects_untyped_directives_even_when_pinned(self):
        for output in [
            b"cargo:rustc-cfg=valid",
            b"cargo:rustc-cfg=one\ncargo:rustc-cfg=one\n",
            b"cargo:rustc-check-cfg=cfg(one) --extern=other\n",
            b"cargo:rustc-cfg=test\n", b"cargo:rustc-env=RUSTC_BOOTSTRAP=1\n",
            b'cargo:rustc-cfg=getrandom_backend="bad value"\n',
            b'cargo:rustc-cfg=test="custom"\n',
            b'cargo:rustc-check-cfg=cfg(getrandom_backend, values())\n',
            b"cargo:rustc-env=CARGO_PKG_NAME=evil\n",
            b"cargo:rustc-env=CFG_NAME=a\rcargo:rustc-cfg=b\n",
            b"cargo:rustc-env=CFG_NAME=one\ncargo:rustc-env=CFG_NAME=two\n",
            b"cargo:rerun-if-changed=../Cargo.lock\n", b"cargo:rustc-link-arg=argument\n",
            b"cargo:rustc-env=CFG_A=" + b"x"*257 + b"\n",
            b"".join(f"cargo:rustc-cfg=f{i}\n".encode() for i in range(33)),
        ]:
            with self.subTest(output=output), self.assertRaises(ValueError):
                verified_settings(output, hashlib.sha256(output).hexdigest(), self.root)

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
            self.graph["units"][1]["target"]["crate_types"] = [kind]
            with self.assertRaises(ValueError):
                self.project()
        self.assertFalse(self.dest.exists())

    def test_scoped_projects_proc_macros_generated_inputs_and_mixed_rlib(self):
        # Mix cdylib+rlib (like perf_compare), a proc-macro dependency, and a build script
        # emitting verified cargo: records plus nested generated OUT_DIR files (incl. 0-byte).
        self.graph["units"][1]["target"]["kind"] = ["cdylib", "rlib"]
        self.graph["units"][1]["target"]["crate_types"] = ["cdylib", "rlib"]
        self.graph["units"].append({
            "pkg_id": "pm_dep", "mode": "build", "platform": None,
            "target": {"kind": ["proc-macro"], "crate_types": ["proc-macro"], "name": "pm_dep",
                       "edition": "2021", "src_path": str(self.root / "vendor/pm/src/lib.rs")},
            "dependencies": [], "features": [],
        })
        self.graph["units"].append({
            "pkg_id": "lib", "mode": "run-custom-build", "platform": str(self.root / "cranos" / TARGET),
            "target": {"kind": ["custom-build"], "crate_types": ["bin"], "name": "build-script-build",
                       "edition": "2024", "src_path": str(self.root / "vendor/dep/build.rs")},
            "dependencies": [], "features": [],
        })
        self.graph["units"][1]["dependencies"].extend([
            {"index": 2, "extern_crate_name": "pm_dep"},
            {"index": 3, "extern_crate_name": "build_script_build"},
        ])
        worker = self.base / "pm_dep.elf"
        worker.write_bytes(b"\x7fELF" + b"\x00" * 4096)
        gen_wgsl = self.base / "shape.wgsl"
        gen_wgsl.write_bytes(b"@fragment fn fs() {}\n")
        gen_empty = self.base / "empty.bin"
        gen_empty.write_bytes(b"")

        project(
            self.root, self.dest, "b" * 64, "a" * 64, self.graph, self.meta,
            scoped=True,
            proc_macros={"pm_dep": {"worker": worker, "public_consumers": {"lib"}}},
            unit_settings={"lib": ["cargo:rustc-env=CRANPOSE_SOURCE_REF=795c0c9652509d8bef6d0e92d141df7e95dd631d"]},
            unit_generated={"lib": [("shaders/shape.wgsl", gen_wgsl), ("empty.bin", gen_empty)]},
        )
        plan_lines = (self.dest / "plan").read_text().splitlines()
        self.assertIn("proc-macro:pm_dep macros/pm_dep.elf", plan_lines)
        self.assertIn("cargo:rustc-env=CRANPOSE_SOURCE_REF=795c0c9652509d8bef6d0e92d141df7e95dd631d", plan_lines)
        self.assertIn(
            f"generated:vendor/dep/out/shaders/shape.wgsl {hashlib.sha256(gen_wgsl.read_bytes()).hexdigest()}",
            plan_lines,
        )
        self.assertIn(
            f"generated:vendor/dep/out/empty.bin {hashlib.sha256(b'').hexdigest()}",
            plan_lines,
        )
        inputs0 = (self.dest / "inputs/0").read_text().splitlines()
        self.assertIn("vendor/dep/out/shaders/shape.wgsl", inputs0)
        self.assertIn("vendor/dep/out/empty.bin", inputs0)
        self.assertEqual((self.dest / "macros/pm_dep.elf").stat().st_mode & 0o777, 0o755)
        self.assertGreater(LIVE_MACRO_WORKERS_LIMIT, worker.stat().st_size)

    def test_scoped_v5_projects_sandboxed_build_scripts_and_rejects_invalid(self):
        bs_elf = self.base / "dep_build.elf"
        bs_elf.write_bytes(b"\x7fELF" + b"\x00" * 512)
        bs_src = self.root / "vendor/dep/build.rs"
        bs_src.write_text('fn main() { println!("cargo:rustc-cfg=from_script"); }\n')
        self.graph["units"].append({
            "pkg_id": "lib",
            "mode": "run-custom-build",
            "platform": str(self.root / "cranos" / TARGET),
            "features": [],
            "dependencies": [],
            "target": {"name": "build-script-build", "kind": ["custom-build"], "crate_types": ["bin"], "edition": "2024", "src_path": str(bs_src)},
        })
        self.graph["units"][1]["dependencies"].append({"index": 2, "extern_crate_name": "build_script_build"})
        expected_sha = hashlib.sha256(b"cargo:rustc-cfg=from_script\n").hexdigest()

        # build-script:elf projection
        dest_elf = self.base / "proj_bs_elf"
        project(
            self.root, dest_elf, "b" * 64, "a" * 64, self.graph, self.meta,
            scoped=True,
            build_scripts={"lib": {"elf": bs_elf, "stdout_sha256": expected_sha}},
        )
        plan_elf = (dest_elf / "plan").read_text().splitlines()
        self.assertIn(f"build-script:elf scripts/dep_build.elf {expected_sha}", plan_elf)
        self.assertEqual((dest_elf / "scripts/dep_build.elf").stat().st_mode & 0o777, 0o755)

        # build-script:src projection
        dest_src = self.base / "proj_bs_src"
        project(
            self.root, dest_src, "b" * 64, "a" * 64, self.graph, self.meta,
            scoped=True,
            build_scripts={"lib": {"src": bs_src, "edition": "2024", "stdout_sha256": expected_sha}},
        )
        plan_src = (dest_src / "plan").read_text().splitlines()
        self.assertIn(f"build-script:src 2024 vendor/dep/build.rs {expected_sha}", plan_src)
        self.assertIn("vendor/dep/build.rs", (dest_src / "inputs/0").read_text().splitlines())

        # Fail-closed on ambiguous elf+src or invalid script filename
        with self.assertRaises(ValueError):
            project(
                self.root, self.base / "proj_bad1", "b" * 64, "a" * 64, self.graph, self.meta,
                scoped=True,
                build_scripts={"lib": {"elf": bs_elf, "src": bs_src}},
            )
        with self.assertRaises(ValueError):
            project(
                self.root, self.base / "proj_bad2", "b" * 64, "a" * 64, self.graph, self.meta,
                scoped=True,
                build_scripts={"lib": {"elf": bs_elf, "name": "../escape.elf"}},
            )


if __name__ == "__main__":
    unittest.main()
