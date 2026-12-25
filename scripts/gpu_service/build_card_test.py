#!/usr/bin/env python3
"""Build the image of a guest that tests the graphics card (#415). The first argument names the question.

suspend (point 111): can the driver of the graphics card save the whole card into the memory of its guest and
bring it back after the card lost everything? If it can, CranOS can store the graphics service like any other
container. Two programs fill memory of the card, `suspend_test.sh` does the steps.

share (point 117): can the local model and the programs use the card at the same time? `share_test.sh` runs
kernels of the model on a queue of its own beside a program that draws.

Both images have the driver of `build.py`. They do not replace the installed graphics service.

Never run a script on an installed Linux. The suspend test stops the card, so the screen of this computer goes
dark. `share_test.sh --here` is the exception, see there. Run an image only as a guest of CranOS on a computer
with nobody at work. Copy it to `vol0:/cranos/`. Start the computer and open no program with the graphics card
before this request:

    POST /vm/card_test?image=vol0:/cranos/suspend-test.img&seconds=400

CranOS ends the session as for a restart. Then it gives the card to the guest. The screen goes dark at the first
reset of the card, because the picture comes from this card. CranOS restarts the computer after the test in each
case, at the latest after 520 seconds. The firmware then starts the card again. The result is in
`/EFI/cranos/CARDTEST.TXT`, which `GET /esp/read?path=/EFI/cranos/CARDTEST.TXT` returns.

With --software the image has a driver for the processor and files in place of the two switches of the driver.
This tests the script itself. The share test then only says that there is no card. See
`test_card_suspend_boot.py`.
"""
import argparse
from pathlib import Path
import re
import subprocess
import tempfile

from build import HERE, NvidiaImage

PROGRAMS = ("bash", "awk", "cat", "cut", "df", "dmesg", "grep", "insmod", "ln", "mkdir", "mkfifo", "mknod",
            "mktemp", "mount", "rm", "sleep", "tail", "tr")
CC = ["cc", "-O2", "-Wall", "-Wextra", "-Werror"]
KERNELS = HERE.parents[1] / "crates/cranos-kernel/src/nvgpu_qwen4_v2_kernels.rs"


def model_kernels(names):
    """The machine code of kernels of the model, as a C header."""
    source = KERNELS.read_text()
    out = ["#include <stdint.h>",
           "struct kernel { uint32_t registers, shared, bytes, params, size; const uint8_t *code; };"]
    for name in names:
        text = source.split(f"pub static {name}: ", 1)[1].split("};", 1)[0]
        numbers = [re.search(rf"\b{key}: (\d+)", text)[1] for key in ("nregs", "shmem", "cbuf0_size", "param_off")]
        code = re.findall(r"0x[0-9a-f]{2}\b", text.split("code:", 1)[1])
        out += [f"static const uint8_t {name}_CODE[] = {{{','.join(code)}}};",
                f"static const struct kernel {name} = {{{', '.join(numbers)}, {len(code)}, {name}_CODE}};"]
    return "\n".join(out) + "\n"


def share_programs(folder, driver_source):
    """The two programs of the share test."""
    (folder / "model_kernels.h").write_text(model_kernels(("K_MATMUL_BF16_B", "K_Q4_F32_ADD_B")))
    headers = [f"-I{driver_source / path}" for path in (
        "src/common/sdk/nvidia/inc", "kernel-open/common/inc", "src/nvidia/arch/nvalloc/unix/include")]
    compute, draw = folder / "share_compute", folder / "share_draw"
    subprocess.run([*CC, "-Wno-missing-field-initializers", f"-I{folder}", *headers, HERE / "share_compute.c", "-lm",
                    "-o", compute], check=True)
    subprocess.run([*CC, HERE / "share_draw.c", "-lEGL", "-lGLESv2", "-o", draw], check=True)
    return compute, draw


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("test", choices=("suspend", "share"))
    parser.add_argument("--kernel-release", required=True)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--mib", type=int, default=256, help="suspend: memory of the card for each program")
    parser.add_argument("--driver-source", type=Path, help="share: source of the driver (default: /usr/src/nvidia-*)")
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
        if args.test == "suspend":
            checker = tmp / "card_memory"
            subprocess.run([*CC, "-DNO_WINDOW", f"-DBYTES=({args.mib}u << 20)", HERE.parent / "test_card_memory.c",
                            "-lvulkan", "-o", checker], check=True)
            programs = (checker,)
        else:
            version = subprocess.check_output(["modinfo", "-k", args.kernel_release, "-F", "version", "nvidia"],
                                              text=True).strip()
            programs = share_programs(tmp, args.driver_source or Path(f"/usr/src/nvidia-{version}"))
        for program in programs:
            image.binary(program, f"usr/bin/{program.name}")
        image.put(HERE / f"{args.test}_test.sh", "init.sh")
        (tree / "init.sh").chmod(0o755)
        image.put(HERE / "test_guest.sh", "test_guest.sh")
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
        (tree / "etc/cranos-card-test").write_text("software\n" if args.software else "nvidia\n")
        size = sum(p.stat().st_size for p in tree.rglob("*") if p.is_file() and not p.is_symlink())
        staged = tmp / "test.img"
        with staged.open("xb") as file:
            file.truncate((size * 6 // 5 >> 20) + 96 << 20)
        subprocess.run(["mkfs.ext4", "-q", "-F", "-d", tree, staged], check=True)
        staged.rename(args.out)
        print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
