#!/usr/bin/env python3
"""Build the image of a guest that asks one question (#415 point 111, step 2):

Can the driver of the graphics card save the whole card into the memory of its guest and bring it back after
the card lost everything? If it can, CranOS can store the graphics service like any other container.

The image has the driver of `build.py` and two programs that fill memory of the card. `suspend_test.sh` does
the steps and prints the results. The image does not replace the installed graphics service.

Never run the script on an installed Linux. It suspends the card, so the screen of this computer goes dark.
Run the image only as a guest of CranOS on a computer with nobody at work. Copy it to
`vol0:/cranos/suspend-test.img`. Start the computer and open no program with the graphics card before this
request:

    POST /vm/card_test?seconds=400

CranOS ends the session as for a restart. Then it gives the card to the guest. The screen goes dark at the first
reset of the card, because the picture comes from this card. CranOS restarts the computer after the test in each
case, at the latest after 520 seconds. The firmware then starts the card again. The result is in
`/EFI/cranos/CARDTEST.TXT`, which `GET /esp/read?path=/EFI/cranos/CARDTEST.TXT` returns.

With --software the image has a driver for the processor and files in place of the two switches of the driver.
This tests the script itself. See `test_card_suspend_boot.py`.
"""
import argparse
from pathlib import Path
import subprocess
import tempfile

from build import HERE, NvidiaImage

PROGRAMS = ("bash", "awk", "cat", "cut", "df", "dmesg", "grep", "insmod", "ln", "mkdir", "mknod", "mount",
            "sleep", "tail", "tr")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--kernel-release", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--mib", type=int, default=256, help="memory of the card for each program")
    parser.add_argument("--software", type=Path, metavar="LIBVULKAN_LVP", help="Mesa's driver for the processor")
    args = parser.parse_args()
    if args.out.exists():
        parser.error("output image already exists")
    with tempfile.TemporaryDirectory(dir=args.out.parent) as directory:
        tmp = Path(directory)
        tree = tmp / "tree"
        tree.mkdir()
        image = NvidiaImage(tree)
        for program in PROGRAMS:
            image.binary(Path("/usr/bin") / program)
        checker = tmp / "card_memory"
        subprocess.run(["cc", "-O2", "-Wall", "-Wextra", "-Werror", "-DNO_WINDOW", f"-DBYTES=({args.mib}u << 20)",
                        HERE.parent / "test_card_memory.c", "-lvulkan", "-o", checker], check=True)
        image.binary(checker, "usr/bin/card_memory")
        image.put(HERE / "suspend_test.sh", "init.sh")
        (tree / "init.sh").chmod(0o755)
        image.put_symlink("run_builder.sh", "init.sh")
        for folder in ("proc", "sys", "dev", "tmp", "run", "etc"):
            (tree / folder).mkdir(exist_ok=True)
        for link, target in (("lib64", "usr/lib"), ("lib", "usr/lib"), ("bin", "usr/bin")):
            image.put_symlink(link, target)
        if args.software:
            image.binary(args.software, "usr/lib/libvulkan_lvp.so")
            manifest = tree / "usr/share/vulkan/icd.d/lvp_icd.json"
            manifest.parent.mkdir(parents=True, exist_ok=True)
            manifest.write_text('{"file_format_version": "1.0.1", "ICD": {"api_version": "1.4.0", '
                                '"library_path": "/usr/lib/libvulkan_lvp.so"}}\n')
        else:
            image.driver(tmp, args.kernel_release)
        (tree / "etc/cranos-suspend-test").write_text("software\n" if args.software else "nvidia\n")
        size = sum(p.stat().st_size for p in tree.rglob("*") if p.is_file() and not p.is_symlink())
        staged = tmp / "suspend-test.img"
        with staged.open("xb") as file:
            file.truncate((size * 6 // 5 >> 20) + 96 << 20)
        subprocess.run(["mkfs.ext4", "-q", "-F", "-d", tree, staged], check=True)
        staged.rename(args.out)
        print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
