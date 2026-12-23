"""The packages of an installed image.

The package installer builds an image from packages every time. It adds this list to the image, so
the next build keeps the packages that are there. One line holds a package, its source and the
program of its catalog entry. A package without an application, such as a dictionary, has "-" for
the program.
"""
import argparse
from pathlib import Path
import subprocess
import sys

NAME = "cran-packages-v1"
SOURCES = ("official", "aur")


def render(packages: dict[str, tuple[str, str]]) -> str:
    return "".join(f"{package} {source} {program or '-'}\n"
                   for package, (source, program) in packages.items())


def parse(text: str) -> dict[str, tuple[str, str]]:
    packages = {}
    for line in text.splitlines():
        fields = line.split()
        if len(fields) != 3 or fields[1] not in SOURCES or fields[0] in packages:
            raise ValueError("the package list of the image is broken")
        package, source, program = fields
        packages[package] = (source, "" if program == "-" else program)
    return packages


def debugfs(image: Path, command: str) -> str:
    # debugfs ends with 0 after most errors, so the caller must look at the text.
    return subprocess.run(["debugfs", "-R", command, image], check=True, text=True,
                          stdout=subprocess.PIPE, stderr=subprocess.DEVNULL).stdout


def load(path: Path) -> dict[str, tuple[str, str]]:
    """Return the list in a text file."""
    packages = parse(path.read_text(encoding="utf-8"))
    if not packages:
        raise ValueError("the package list of the image is broken")
    return packages


def read(image: Path) -> dict[str, tuple[str, str]] | None:
    """Return the list in an ext4 image, or None for an image without a list."""
    names = [line.split("/")[5] for line in debugfs(image, "ls -p /").splitlines() if line.count("/") > 5]
    if "." not in names:
        raise ValueError("cannot read the installed image")
    if NAME not in names:
        return None
    packages = parse(debugfs(image, f"cat /{NAME}"))
    if not packages:
        raise ValueError("the package list of the image is broken")
    return packages


def plan(installed, programs: list[str], package: str, source: str, add: bool):
    """Return the packages for a new build, with `package` last.

    `installed` is the list of the image. `programs` names every program that the catalog starts
    from this image. `add` means that the user chose an existing container for the package.
    """
    if not programs and not add:
        # The image is new, or it belongs to an entry that the user removed.
        return {package: (source, "")}
    if installed is None:
        if add or len(programs) != 1:
            raise ValueError("this container has no package list. Install its own package again first")
        return {package: (source, programs[0])}
    if lost := sorted(set(programs) - {program for _, program in installed.values()}):
        raise ValueError(f"the package list of the image does not name the program {lost[0]}")
    others = {name: value for name, value in installed.items() if name != package}
    return {**others, package: (source, installed.get(package, ("", ""))[1])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("image", type=Path, help="the installed image, or its list with --list")
    parser.add_argument("package")
    parser.add_argument("source", choices=SOURCES)
    parser.add_argument("programs", nargs="*")
    parser.add_argument("--add", action="store_true")
    parser.add_argument("--list", action="store_true",
                        help="the kernel read the list, because this guest cannot reach the image")
    args = parser.parse_args()
    try:
        # A new container replaces the image of an entry that the user removed.
        used = args.programs or args.add
        source = load if args.list else read
        installed = source(args.image) if used and args.image.is_file() else None
        packages = plan(installed, args.programs, args.package, args.source, args.add)
    except (ValueError, subprocess.CalledProcessError) as error:
        sys.exit(str(error))
    print(render(packages), end="")


if __name__ == "__main__":
    main()
