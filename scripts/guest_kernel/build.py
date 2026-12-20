#!/usr/bin/env python3
"""Build a separate, opt-in x86-64 Linux kernel for CranOS application guests."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import urllib.request

HERE = Path(__file__).resolve().parent
VERSION = "6.18.65"
ARCHIVE = f"linux-{VERSION}.tar.xz"
URL = f"https://cdn.kernel.org/pub/linux/kernel/v6.x/{ARCHIVE}"
SHA256 = "c92606f956f09dc50b5a0e2af9e86763fce27ada1647de97f8d1ac8cfc95801d"
VARIANTS = {
    "app": {
        "release": f"{VERSION}-cranos-app",
        "config": HERE / "app.config",
        "builtins": (
            "virtio_mmio", "virtio_blk", "virtio_console", "virtio_gpu",
            "ext4", "overlay", "tun", "fuse", "soundcore", "snd", "snd-timer",
            "snd-pcm", "snd-aloop",
        ),
    },
    "storage": {
        "release": f"{VERSION}-cranos-storage",
        "config": HERE / "storage.config",
        "builtins": (
            "virtio_mmio", "virtio_blk", "virtio_balloon",
            "ext4", "ntfs3", "btrfs", "xfs", "exfat", "vfat", "f2fs", "isofs",
        ),
    },
}
RELEASE = VARIANTS["app"]["release"]
CONFIG = VARIANTS["app"]["config"]


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def check_config(resolved, fragment):
    """Fail when Kconfig silently drops a requirement or enables a forbidden bus."""
    lines = set(resolved.splitlines())
    required = {s for s in fragment.splitlines() if s.startswith("CONFIG_")}
    required.update(("CONFIG_MITIGATION_PAGE_TABLE_ISOLATION=y", "CONFIG_MITIGATION_RETPOLINE=y"))
    excluded = {s.split()[1] for s in fragment.splitlines()
                if s.startswith("# CONFIG_") and s.endswith(" is not set")}
    active = {s.split("=", 1)[0] for s in lines if s.startswith("CONFIG_")}
    errors = sorted((required - lines) | (active & excluded))
    if errors:
        raise ValueError("unexpected kernel configuration " + ", ".join(errors))


def module_index(obj, result, release=RELEASE, builtins=VARIANTS["app"]["builtins"]):
    """Expose the built-ins for offline packaging without modifying /lib/modules."""
    directory = result / "lib/modules" / release
    directory.mkdir(parents=True)
    for name in ("modules.builtin", "modules.builtin.modinfo"):
        shutil.copyfile(obj / name, directory / name)
    (directory / "modules.order").touch()
    subprocess.run(["depmod", "-b", result, release], check=True)
    for driver in builtins:
        value = subprocess.check_output(
            ["modinfo", "-b", result, "-k", release, "-F", "filename", driver], text=True)
        if value.strip() != "(builtin)":
            raise ValueError(f"expected a built-in driver for {driver}")


def build(output, archive, jobs, variant="app"):
    if jobs < 1:
        raise ValueError("jobs must be positive")
    if variant not in VARIANTS:
        raise ValueError(f"unknown variant: {variant}")
    spec = VARIANTS[variant]
    cfg_path = spec["config"]
    expected_release = spec["release"]
    if output.exists() or output.is_symlink():
        raise FileExistsError(f"output exists: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent, prefix=".guest-kernel-") as work:
        root = Path(work).resolve()
        source = root / f"linux-{VERSION}"
        local = root / ARCHIVE
        if archive is None:
            with urllib.request.urlopen(URL, timeout=90) as response, local.open("xb") as stream:
                shutil.copyfileobj(response, stream)
        else:
            shutil.copyfile(archive, local)
        if digest(local) != SHA256:
            raise ValueError(f"bad SHA-256 for {ARCHIVE}")
        subprocess.run(["tar", "--no-same-owner", "-xf", local, "-C", root], check=True)
        obj = root / "obj"
        obj.mkdir()
        env = dict(os.environ, ARCH="x86_64", KCONFIG_ALLCONFIG=str(cfg_path),
                   KBUILD_BUILD_USER="cranos", KBUILD_BUILD_HOST="builder",
                   KBUILD_BUILD_TIMESTAMP="1970-01-01 00:00:00 UTC", KBUILD_BUILD_VERSION="1")
        make = ["make", "-s", "-C", source, f"O={obj}", f"-j{jobs}"]
        subprocess.run([*make, "alldefconfig"], env=env, check=True)
        config = obj / ".config"
        check_config(config.read_text(), cfg_path.read_text())
        subprocess.run([*make, "bzImage"], env=env, check=True)
        kernel = obj / "arch/x86/boot/bzImage"
        release = (obj / "include/config/kernel.release").read_text().strip()
        with kernel.open("rb") as stream:
            header = stream.read(0x238)
        if (release != expected_release or header[0x1fe:0x200] != b"\x55\xaa"
                or header[0x202:0x206] != b"HdrS" or len(header) != 0x238 or not header[0x236] & 1):
            raise ValueError("unexpected kernel release or x86-64 boot header")
        result = root / "result"
        result.mkdir()
        shutil.copyfile(kernel, result / "bzImage")
        shutil.copyfile(config, result / "config")
        module_index(obj, result, release=expected_release, builtins=spec["builtins"])
        metadata = {"release": release, "source": URL, "source_sha256": SHA256,
                    "config_sha256": digest(config), "kernel_sha256": digest(kernel),
                    "kernel_bytes": kernel.stat().st_size}
        (result / "manifest.json").write_text(json.dumps(metadata, indent=2) + "\n")
        result.rename(output)
        print(json.dumps(metadata))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help=f"local {ARCHIVE} instead of downloading it")
    parser.add_argument("--out", type=Path, required=True, help="new output directory")
    parser.add_argument("--jobs", type=int, default=4)
    parser.add_argument("--variant", choices=sorted(VARIANTS), default="app")
    args = parser.parse_args()
    build(args.out, args.archive, args.jobs, variant=args.variant)
