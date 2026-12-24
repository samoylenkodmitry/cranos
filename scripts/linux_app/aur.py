"""Build packages of the Arch User Repository inside the package builder guest.

The AUR holds build scripts of its users. `makepkg` runs such a script as an unprivileged user in a
root folder of its own. That root gets signed packages from the Arch mirrors only. The guest is the
security border: it reaches the internet and the folder of its job. pacman runs the install script of
a finished package as root, so the author controls the whole image of the container.

The program prints the files of the built packages. A package comes after the packages that it needs.
"""
import argparse
from dataclasses import dataclass, field
import http.client
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import time
import urllib.parse
import urllib.request

SITE = "https://aur.archlinux.org"
NAME = re.compile(r"[a-z0-9@_+][a-z0-9@._+-]{0,127}")
# No other process of the guest has this user.
BUILDER = 1500
MAX_BUILDS = 32


class BuildError(Exception):
    pass


@dataclass
class Source:
    """One build script. It can produce more than one package."""
    base: str
    packages: list[str] = field(default_factory=list)
    needs: list[str] = field(default_factory=list)


def parse_srcinfo(text: str, wanted: str, arch: str = "x86_64") -> Source:
    """Read .SRCINFO. The author made this file, so the build script does not have to run.

    `needs` holds what the build needs and what the package `wanted` needs later.
    """
    keys = {"depends", "makedepends", f"depends_{arch}", f"makedepends_{arch}"}
    base, section = "", None
    common, own = {}, {}
    for line in text.splitlines():
        key, found, value = (part.strip() for part in line.partition("="))
        if not found or key.startswith("#"):
            continue
        if key == "pkgbase":
            base, section = value, common
        elif key == "pkgname":
            section = own[value] = {}
        elif key in keys and section is not None:
            # An empty value in the part of a package clears the common list. The build has it anyway.
            section.setdefault(key, []).extend([value] if value else [])
    if not NAME.fullmatch(base) or not own or not all(NAME.fullmatch(name) for name in own):
        raise BuildError("the AUR sent a broken .SRCINFO")
    needs = dict.fromkeys(dep for part in (common, own.get(wanted, {}))
                          for values in part.values() for dep in values)
    return Source(base, list(own), list(needs))


def plain(dep: str) -> str:
    """Return the name in a dependency such as `python>=3.12`."""
    return re.split(r"[<>=:]", dep, maxsplit=1)[0].strip()


def plan(wanted: list[str], fetch, official) -> list[tuple[Source, list[str], list[str]]]:
    """Return the builds in order: the source, its packages for the image and its Arch packages.

    `fetch(name)` returns the source of an AUR package or None. `official(dep)` tells whether the Arch
    mirrors have a package for a dependency.
    """
    builds, order, path = {}, [], []

    def visit(name: str, needed_by: str):
        source = fetch(name)
        if source is None:
            who = f"{needed_by} needs {name}" if needed_by else name
            raise BuildError(f"{who}: Arch and the AUR have no package with this name")
        base = source.base
        if name not in source.packages:
            raise BuildError(f"the build script {base} does not build {name}")
        if base in path:
            raise BuildError(" needs ".join([*path[path.index(base):], base]))
        _, packages, arch = builds.setdefault(base, (source, {}, {}))
        if name in packages:
            return
        if len(builds) > MAX_BUILDS:
            raise BuildError(f"{wanted[0]} needs more than {MAX_BUILDS} packages from the AUR")
        path.append(base)
        group = [name]
        for member in group:
            packages[member] = None
            for dep in fetch(member).needs:
                if official(dep):
                    arch[dep] = None
                elif plain(dep) not in source.packages:
                    visit(plain(dep), base)
                elif plain(dep) not in group and plain(dep) not in packages:
                    group.append(plain(dep))
        path.pop()
        if base not in order:
            order.append(base)

    for name in wanted:
        visit(name, "")
    return [(builds[base][0], list(builds[base][1]), list(builds[base][2])) for base in order]


def fetch_url(url: str, limit: int) -> bytes:
    for wait in (2, 4, 8, 0):
        try:
            with urllib.request.urlopen(url, timeout=60) as reply:
                data = reply.read(limit + 1)
            # The AUR sometimes sends an archive without content and without an error.
            if not data:
                raise OSError("the answer is empty")
            break
        except (OSError, http.client.HTTPException) as error:
            if not wait or getattr(error, "code", 500) < 500:
                raise BuildError(f"cannot load {url}: {error}") from error
            time.sleep(wait)
    if len(data) > limit:
        raise BuildError(f"{url} is too large")
    return data


class Builder:
    def __init__(self, work: Path, config: Path, cache: Path):
        self.work, self.config, self.cache = work, config, cache
        self.root = work / "root"
        self.sources = {}
        self.mounts = []

    def pacman_command(self, *args):
        return ["pacman", "--config", self.config, "--root", self.root, "--dbpath",
                self.root / "var/lib/pacman", "--cachedir", self.cache, "--noconfirm", *args]

    def pacman(self, *args, quiet=False):
        out = subprocess.DEVNULL if quiet else sys.stderr
        return subprocess.run(self.pacman_command(*args), stdout=out, stderr=out).returncode == 0

    def prepare(self):
        """Install the build tools. Their hooks and the builds need /proc and /dev."""
        for name in ("var/lib/pacman", "proc", "dev", "etc", "build"):
            (self.root / name).mkdir(parents=True)
        for name in ("proc", "dev"):
            subprocess.run(["mount", "--rbind", f"/{name}", self.root / name], check=True)
            self.mounts.append(self.root / name)
        if not self.pacman("-Sy", "--needed", "base-devel"):
            raise BuildError("pacman cannot install the build tools")
        if Path("/etc/resolv.conf").is_file():
            (self.root / "etc/resolv.conf").unlink(missing_ok=True)
            shutil.copyfile("/etc/resolv.conf", self.root / "etc/resolv.conf")
        with (self.root / "etc/passwd").open("a") as file:
            file.write(f"cranos-build:x:{BUILDER}:{BUILDER}::/build/.home:/bin/bash\n")
        with (self.root / "etc/group").open("a") as file:
            file.write(f"cranos-build:x:{BUILDER}:\n")
        # The image takes the files at once, so a compressed package would only cost time.
        with (self.root / "etc/makepkg.conf").open("a") as file:
            file.write("\nOPTIONS+=(!debug !lto)\nPKGEXT=.pkg.tar\nPKGDEST=/build/.out\n"
                       f"MAKEFLAGS=-j{os.cpu_count() or 1}\n")

    def official(self, dep: str) -> bool:
        return self.pacman("-Sp", dep, quiet=True)

    def fetch(self, name: str) -> Source | None:
        if name in self.sources:
            return self.sources[name]
        if not NAME.fullmatch(name):
            raise BuildError(f"{name!r} is no package name")
        query = urllib.parse.urlencode({"arg[]": name})
        info = json.loads(fetch_url(f"{SITE}/rpc/v5/info?{query}", 1 << 20))
        found = [item for item in info.get("results", []) if item.get("Name") == name]
        if not found:
            return None
        base = found[0].get("PackageBase", "")
        if not NAME.fullmatch(base):
            raise BuildError(f"the AUR sent a broken answer for {name}")
        if not (self.root / "build" / base).exists():
            archive = self.work / "snapshot.tar.gz"
            url = f"{SITE}/cgit/aur.git/snapshot/{urllib.parse.quote(base)}.tar.gz"
            archive.write_bytes(fetch_url(url, 64 << 20))
            with tarfile.open(archive) as tar:
                tar.extractall(self.root / "build", filter="data")
        srcinfo = self.root / "build" / base / ".SRCINFO"
        if not srcinfo.is_file():
            raise BuildError(f"the AUR snapshot of {base} has no .SRCINFO")
        source = parse_srcinfo(srcinfo.read_text(encoding="utf-8", errors="replace"), name)
        if source.base != base:
            raise BuildError(f"the AUR snapshot of {base} belongs to {source.base}")
        self.sources[name] = source
        return source

    def build(self, source: Source, packages: list[str], arch: list[str]) -> list[Path]:
        print(f"==> {source.base}", file=sys.stderr, flush=True)
        if arch and not self.pacman("-S", "--needed", "--asdeps", *arch):
            raise BuildError(f"pacman cannot install what {source.base} needs")
        # The name of a package cannot start with a dot.
        out = self.root / "build/.out"
        folders = [self.root / "build" / source.base, self.root / "build/.home", out]
        for folder in folders[1:]:
            folder.mkdir()
        subprocess.run(["chown", "-R", f"{BUILDER}:{BUILDER}", *folders], check=True)
        # --nodeps: the packages are there. pacman cannot run as this user.
        # --skippgpcheck: the guest has no keys of the authors. The checksums still hold.
        script = ('cd "/build/$1" && exec makepkg --nodeps --nocheck --skippgpcheck --noconfirm')
        # The kernel ends every process of the build together with makepkg. The build sees no other one.
        command = ["unshare", "--pid", "--fork", f"--mount-proc={self.root / 'proc'}",
                   "chroot", f"--userspec={BUILDER}:{BUILDER}", self.root, "/usr/bin/env", "-i",
                   "HOME=/build/.home", "USER=cranos-build", "LANG=C.UTF-8", "TERM=dumb",
                   "PATH=/usr/local/bin:/usr/bin:/usr/bin/core_perl", "/bin/bash", "-c", script,
                   "makepkg", source.base]
        done = subprocess.run(command, stdin=subprocess.DEVNULL, stdout=sys.stderr, stderr=sys.stderr)
        if done.returncode != 0:
            raise BuildError(f"makepkg cannot build {source.base} (status {done.returncode})")
        built = {}
        for file in sorted(out.iterdir()):
            if ".pkg.tar" in file.name and file.is_file() and not file.is_symlink():
                name = self.package_name(file)
                if name in packages:
                    # The build script chose the old file name.
                    built[name] = shutil.move(file, self.work / "packages" / f"{name}.pkg.tar")
        if missing := [name for name in packages if name not in built]:
            raise BuildError(f"the build of {source.base} made no package {missing[0]}")
        # Sources can take more space than the packages. The next build must not find a file of this one.
        subprocess.run(["find", *(self.root / name for name in ("build", "tmp", "var/tmp")), "-xdev",
                        "-user", str(BUILDER), "-delete"], check=True)
        return [built[name] for name in packages]

    def package_name(self, file: Path) -> str:
        """Ask pacman, because it installs the file later. A package can contain more than one name."""
        done = subprocess.run(self.pacman_command("-Qpq", file), stdout=subprocess.PIPE, stderr=sys.stderr,
                              text=True)
        return done.stdout.strip()

    def run(self, wanted: list[str]) -> list[Path]:
        (self.work / "packages").mkdir(parents=True)
        self.prepare()
        files = []
        builds = plan(wanted, self.fetch, self.official)
        for index, (source, packages, arch) in enumerate(builds):
            made = self.build(source, packages, arch)
            files += made
            # A later build can need this package.
            if index + 1 < len(builds) and not self.pacman("-U", "--asdeps", *made):
                raise BuildError(f"pacman cannot install {source.base} for the next build")
        return files

    def clean(self):
        """Free the memory of the build root. Keep it when a mount of the guest is still in it."""
        for mount in reversed(self.mounts):
            if subprocess.run(["umount", "-l", mount], stderr=sys.stderr).returncode != 0:
                return
        shutil.rmtree(self.root, ignore_errors=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, required=True, help="new folder for the build root")
    parser.add_argument("--config", type=Path, required=True, help="pacman.conf for the build root")
    parser.add_argument("--cache", type=Path, required=True, help="folder for the Arch packages")
    parser.add_argument("packages", nargs="+")
    args = parser.parse_args()
    builder = Builder(args.work, args.config, args.cache)
    try:
        files = builder.run(args.packages)
    except (BuildError, OSError, ValueError, tarfile.TarError, subprocess.CalledProcessError) as error:
        sys.exit(f"AUR: {error}")
    finally:
        builder.clean()
    print("\n".join(map(str, files)))


if __name__ == "__main__":
    main()
