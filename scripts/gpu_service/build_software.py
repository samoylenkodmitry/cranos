#!/usr/bin/env python3
"""Build a graphics service image that draws with the processor, for the emulator tests.

CranOS starts `vol0:/cranos/software-gpu-service.img` on a computer without a card that it can pass on. The
image has the same supervisor and the same renderer as the image of `build.py`. Mesa's lavapipe takes the
place of the driver of the card, so a guest draws with real Vulkan commands. It says nothing about the driver
or the speed of a card."""
import argparse
import os
from pathlib import Path
import subprocess
import tempfile

from build import HERE, ServiceImage


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kernel-release", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--virgl-archive", type=Path)
    parser.add_argument("--driver", type=Path, default=Path("/usr/lib/libvulkan_lvp.so"))
    args = parser.parse_args()
    if args.out.exists():
        parser.error("output image already exists")
    with tempfile.TemporaryDirectory(dir=args.out.parent) as directory:
        tmp = Path(directory)
        tree = tmp / "tree"
        tree.mkdir()
        os.umask(0o022)  # The workers of the service are other users. They read the image too.
        image = ServiceImage(tree)
        image.install_renderer(tmp, archive=args.virgl_archive)
        for program in ("bash", "chmod", "insmod", "ln", "mkdir", "mount"):
            image.binary(Path("/usr/bin") / program)
        image.put(HERE / "init_software.sh", "init.sh")
        (tree / "init.sh").chmod(0o755)
        image.put_symlink("run_builder.sh", "init.sh")
        for folder in ("proc", "sys", "dev", "tmp", "run", "etc"):
            (tree / folder).mkdir()
        for link, target in (("lib64", "usr/lib"), ("lib", "usr/lib"), ("bin", "usr/bin")):
            image.put_symlink(link, target)
        image.module(args.kernel_release, "virtio_mmio")
        image.build_kernel_module(tmp, args.kernel_release, "cranos_pfnmap", ("cranos_pfnmap_uapi.h",))
        image.binary(image.build_compute_worker(tmp), "usr/bin/cranos_compute_worker")
        image.binary(Path("/usr/lib/libvulkan.so.1"))
        image.binary(args.driver, "usr/lib/libvulkan_lvp.so")
        manifest = tree / "usr/share/vulkan/icd.d/lvp_icd.json"
        manifest.parent.mkdir(parents=True)
        manifest.write_text('{"file_format_version": "1.0.1", "ICD": {"api_version": "1.4.0", '
                            '"library_path": "/usr/lib/libvulkan_lvp.so"}}\n')
        size = sum(p.stat().st_size for p in tree.rglob("*") if p.is_file() and not p.is_symlink())
        staged = tmp / "service.img"
        with staged.open("xb") as file:
            file.truncate((size // (1 << 20) + 96) << 20)
        subprocess.run(["mkfs.ext4", "-q", "-F", "-d", tree, staged], check=True)
        staged.rename(args.out)
        print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
