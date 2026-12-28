#!/usr/bin/env python3
"""Package an Arch Linux or AUR GUI application as a standalone isolated CranOS
Linux container image and LINUX.CFG catalog entry.

Supports the unified App Installer mirror/sysroot path (`--mirror`, `--mirrorlist`,
or `--sysroot`) with zero host Arch package dependency. Copying packages from an
installed host Arch filesystem (`/`) is retained for tests only (`--from-host-for-tests`).

Each packaged application receives its own read-only ext4 image (<image>.img)
with zero host home/credential files. Optional --web, --venus, --home, --ram,
and --vcpus flags grant explicit capabilities per container.
"""
import argparse
import os
from pathlib import Path
import platform
import re
import shlex
import shutil
import stat
import subprocess
import sys
import tempfile
from typing import NamedTuple

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import build as linux_build
import image_packages
import mirror_sysroot

IDENT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,47}$")
HOME_ID_RE = re.compile(r"^[0-9A-Fa-f]{32}$")
FIELD_CODE_RE = re.compile(r"%[fFuUdDnNickvm]")
# Stands in a command at the place of the file or the link. No Exec line can contain this character.
TARGET = "\0"
MIME_RE = re.compile(r"[a-z0-9][a-z0-9!#$&^_.+-]{0,63}/[a-z0-9][a-z0-9!#$&^_.+-]{0,63}")
MAX_TYPES = 512

# Host paths and docs/headers that must never leak into a guest application image.
EXCLUDED_PREFIXES = (
    "/boot/",
    "/dev/",
    "/etc/",
    "/home/",
    "/proc/",
    "/root/",
    "/run/",
    "/sys/",
    "/tmp/",
    "/var/",
    "/usr/include/",
    "/usr/lib/firmware/",
    "/usr/lib/initcpio/",
    "/usr/lib/modules/",
    "/usr/lib/systemd/",
    "/usr/share/bash-completion/",
    "/usr/share/doc/",
    "/usr/share/fish/",
    "/usr/share/gir-1.0/",
    "/usr/share/gtk-doc/",
    "/usr/share/help/",
    "/usr/share/info/",
    "/usr/share/licenses/",
    "/usr/share/locale/",
    "/usr/share/man/",
    "/usr/share/vala/",
    "/usr/share/zsh/",
)

# Host-only system packages that add bloat or are provided by CranOS's guest init/kernel.
SKIP_DEP_PACKAGES = set(mirror_sysroot.SKIP_DEP_PACKAGES)


def sanitize_ident(raw: str, *, fallback: str = "app") -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_-]+", "_", raw.strip()).strip("_-")
    if not cleaned or not cleaned[0].isalnum():
        cleaned = f"{fallback}_{cleaned}" if cleaned else fallback
    return cleaned[:48]


def sanitize_label(raw: str, *, fallback: str = "Linux App") -> str:
    cleaned = " ".join(ch for ch in raw.strip().split())
    cleaned = "".join(ch for ch in cleaned if 32 <= ord(ch) < 127)
    cleaned = cleaned.strip()[:36].strip()
    return cleaned or fallback


class DesktopApp(NamedTuple):
    """An application of a package. `argv` can contain TARGET. `types` are its MIME types."""
    label: str
    argv: list[str]
    types: list[str]
    icon: str = ""


class Member(NamedTuple):
    """A program of an image. `types` is None for a program that takes no file."""
    program: str
    argv: list[str]
    x11: bool
    types: list[str] | None
    icon: str = ""


def parse_desktop_entry(text: str, *, allow_terminal: bool = False,
                        allow_hidden: bool = False) -> dict[str, str] | None:
    """Parse the [Desktop Entry] section of a freedesktop .desktop file."""
    in_entry = False
    entry: dict[str, str] = {}
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("[") and line.endswith("]"):
            if in_entry:
                break
            in_entry = line == "[Desktop Entry]"
            continue
        if not in_entry or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip()
        # Keep only unlocalized keys (ignore Name[ru]=..., Comment[de]=...).
        if "[" not in key and key not in entry:
            entry[key] = value.strip()
    if not entry:
        return None
    if entry.get("Type", "Application") != "Application":
        return None
    if entry.get("NoDisplay", "").lower() == "true" and not allow_hidden:
        return None
    if entry.get("Hidden", "").lower() == "true":
        return None
    if not allow_terminal and entry.get("Terminal", "").lower() == "true":
        return None
    if not entry.get("Exec"):
        return None
    return entry


def parse_desktop_exec(exec_value: str, *, keep_target: bool = False) -> list[str]:
    """Split a freedesktop Exec= value into argv tokens, stripping field codes.

    `keep_target` puts TARGET at the place of the first %f, %F, %u or %U.
    """
    if any(ord(c) < 32 for c in exec_value):
        raise ValueError("Exec command contains control characters")
    argv: list[str] = []
    for tok in shlex.split(exec_value):
        expanded = ""
        # The pairs keep the "f" of "%%f". It is a percent sign and a letter.
        for part in re.findall(r"%.|[^%]+|%", tok):
            if part == "%%":
                expanded += "%"
            elif part in ("%f", "%F", "%u", "%U"):
                if keep_target:
                    expanded += TARGET
                    keep_target = False
            elif not FIELD_CODE_RE.fullmatch(part):
                expanded += part
        if expanded:
            argv.append(expanded)
    if not argv or argv[0] == TARGET:
        raise ValueError("Exec command has no executable after stripping field codes")
    return argv


def parse_mime_types(value: str) -> list[str]:
    """Return the valid types of a MimeType= value without repetition."""
    types = [t.strip().lower() for t in value.split(";")]
    return list(dict.fromkeys(t for t in types if MIME_RE.fullmatch(t)))[:MAX_TYPES]


def discover_desktop_app(
    owned_files: list[str],
    *,
    root: Path = Path("/"),
    terminal_argv: list[str] | None = None,
) -> DesktopApp | None:
    """Find the first visible GUI (or terminal-wrapped) .desktop entry among owned files."""
    candidates = sorted(
        f for f in owned_files
        if f.startswith("/usr/share/applications/") and f.endswith(".desktop")
    )
    for rel in candidates:
        path = root / rel.lstrip("/")
        if not path.is_file():
            continue
        parsed = parse_desktop_entry(
            path.read_text(encoding="utf-8", errors="replace"),
            allow_terminal=bool(terminal_argv),
        )
        if not parsed:
            continue
        argv = parse_desktop_exec(parsed["Exec"], keep_target=True)
        label = sanitize_label(parsed.get("Name", Path(argv[0]).name))
        # A package can have one entry for each kind of document, all with the same executable.
        types = parsed.get("MimeType", "")
        for other in candidates:
            if other == rel or not (root / other.lstrip("/")).is_file():
                continue
            entry = parse_desktop_entry(
                (root / other.lstrip("/")).read_text(encoding="utf-8", errors="replace"),
                allow_terminal=True, allow_hidden=True,
            )
            if entry and entry.get("MimeType"):
                try:
                    same = parse_desktop_exec(entry["Exec"])[0] == argv[0]
                except ValueError:
                    continue
                if same:
                    types += ";" + entry["MimeType"]
        if parsed.get("Terminal", "").lower() == "true" and terminal_argv:
            argv = [*terminal_argv, *argv]
        return DesktopApp(label, argv, parse_mime_types(types), parsed.get("Icon", ""))
    return None


def parse_shared_member(spec: str) -> tuple[str, list[str], bool]:
    """Parse `--member <prog>[:x11]=<command>` for shared multi-app containers."""
    if "=" not in spec:
        raise ValueError(f"member must have form <program>[:x11]=<command>: {spec!r}")
    lhs, cmd = spec.split("=", 1)
    x11 = False
    if lhs.endswith(":x11"):
        x11 = True
        prog = lhs[:-4]
    else:
        prog = lhs
    prog = prog.strip()
    if not IDENT_RE.fullmatch(prog) or prog == "shared":
        raise ValueError(f"invalid shared member program identifier: {prog!r}")
    argv = parse_desktop_exec(cmd.strip(), keep_target=True)
    return prog, argv, x11


def resolve_executable(argv: list[str], *, root: Path = Path("/")) -> list[str]:
    """Resolve bare command names against /usr/bin inside the build root."""
    cmd = argv[0]
    if cmd.startswith("/"):
        return argv
    for prefix in ("/usr/bin/", "/usr/local/bin/", "/bin/"):
        if (root / (prefix + cmd).lstrip("/")).exists():
            return [prefix + cmd, *argv[1:]]
    return ["/usr/bin/" + cmd, *argv[1:]]


def is_allowed_package_path(path_str: str) -> bool:
    if not path_str.startswith("/") or path_str.endswith("/"):
        return False
    norm = os.path.normpath(path_str)
    if norm == "/" or not norm.startswith("/"):
        return False
    if ".." in Path(norm).parts:
        return False
    return not any(norm == p.rstrip("/") or norm.startswith(p) for p in EXCLUDED_PREFIXES)


def strip_dep_constraint(dep: str) -> str:
    return re.split(r"[<>=:]", dep.strip(), maxsplit=1)[0].strip()


def parse_pacman_qi_db(text: str) -> tuple[dict[str, list[str]], dict[str, list[str]]]:
    """Parse `pacman -Qi` output (single or full DB) into (depends_map, provides_map)."""
    depends_map: dict[str, list[str]] = {}
    provides_map: dict[str, list[str]] = {}
    current_name: str | None = None
    field: str | None = None
    for line in text.splitlines():
        if not line.strip():
            current_name = None
            field = None
            continue
        if not line.startswith(" ") and ":" in line:
            key, _, rhs = line.partition(":")
            key = key.strip()
            field = key
            if key == "Name":
                current_name = rhs.strip()
                depends_map.setdefault(current_name, [])
                continue
            parts = rhs.split()
        elif line.startswith(" ") and field in ("Depends On", "Provides"):
            parts = line.split()
        else:
            field = None
            continue
        if not current_name:
            continue
        if field == "Depends On":
            for item in parts:
                if item == "None":
                    continue
                name = strip_dep_constraint(item)
                if name and not name.endswith(".so"):
                    depends_map[current_name].append(name)
        elif field == "Provides":
            for item in parts:
                if item == "None":
                    continue
                prov = strip_dep_constraint(item)
                if prov and not prov.endswith(".so"):
                    providers = provides_map.setdefault(prov, [])
                    if current_name not in providers:
                        providers.append(current_name)
    for providers in provides_map.values():
        providers.sort()
    return depends_map, provides_map


def parse_pacman_qi_depends(text: str) -> list[str]:
    """Extract Depends On package names from `pacman -Qi` output."""
    depends_map, _ = parse_pacman_qi_db(text)
    if depends_map:
        return next(iter(depends_map.values()))
    deps: list[str] = []
    collecting = False
    for line in text.splitlines():
        if line.startswith("Depends On"):
            collecting = True
            _, _, rhs = line.partition(":")
            parts = rhs.split()
        elif collecting and line.startswith(" "):
            parts = line.split()
        else:
            collecting = False
            continue
        for item in parts:
            if item == "None":
                continue
            name = strip_dep_constraint(item)
            if name and not name.endswith(".so"):
                deps.append(name)
    return deps


def parse_pacman_ql_files(text: str) -> list[str]:
    files: list[str] = []
    for line in text.splitlines():
        if " " not in line:
            continue
        _, path = line.split(" ", 1)
        path = path.strip()
        if path and not path.endswith("/"):
            files.append(path)
    return files


def is_elf_file(path: Path) -> bool:
    if not path.is_file():
        return False
    try:
        with path.open("rb") as f:
            return f.read(4) == b"\x7fELF"
    except OSError:
        return False


def install_keepassxc_native_messaging(tree: Path, *, proxy_path: str = "/usr/bin/keepassxc-proxy") -> None:
    """Install Chrome & Chromium KeePassXC-Browser Native Messaging manifests into a guest tree."""
    manifest = (
        "{\n"
        '  "allowed_origins": [\n'
        '    "chrome-extension://oboonakemofpalcgghocfoadofidjkkk/",\n'
        '    "chrome-extension://pdffhmdngciaglkoonimfcmckehcpafo/"\n'
        "  ],\n"
        '  "description": "KeePassXC integration with native messaging support",\n'
        '  "name": "org.keepassxc.keepassxc_browser",\n'
        f'  "path": "{proxy_path}",\n'
        '  "type": "stdio"\n'
        "}\n"
    )
    for rel in (
        "etc/opt/chrome/native-messaging-hosts/org.keepassxc.keepassxc_browser.json",
        "etc/chromium/native-messaging-hosts/org.keepassxc.keepassxc_browser.json",
    ):
        dst = tree / rel
        dst.parent.mkdir(parents=True, exist_ok=True)
        dst.write_text(manifest, encoding="utf-8")
        dst.chmod(0o644)


def render_app_script(argv: list[str]) -> str:
    """Write the start script of a program. A file or a link goes to the place of TARGET.

    A command without TARGET gets a file as its last argument.
    """
    if not argv:
        raise ValueError("application argv cannot be empty")
    for token in argv:
        if any(ord(c) < 32 and c != TARGET for c in token):
            raise ValueError("application argv contains control characters")
    plain = " ".join(shlex.quote(tok) for tok in argv if TARGET not in tok)

    def command(variable: str) -> str:
        if not any(TARGET in tok for tok in argv):
            return f'{plain} "${variable}"'
        return " ".join(
            f'"${variable}"'.join(shlex.quote(part) if part else "" for part in tok.split(TARGET))
            if TARGET in tok else shlex.quote(tok)
            for tok in argv
        )

    link = ""
    if any(TARGET in tok for tok in argv):
        link = (
            "if [[ -n ${CRANOS_OPEN_URL:-} ]]; then\n"
            f"    exec {command('CRANOS_OPEN_URL')}\n"
            "fi\n"
        )
    return (
        "#!/bin/bash\n"
        "set -euo pipefail\n"
        "if [[ -n ${CRANOS_OPEN_FILE:-} && -r $CRANOS_OPEN_FILE ]]; then\n"
        f"    exec {command('CRANOS_OPEN_FILE')}\n"
        "fi\n"
        f"{link}"
        f"exec {plain}\n"
    )


def format_catalog_entry(
    *,
    image: str,
    program: str,
    label: str,
    web: bool = False,
    audio: bool = False,
    vfs_ro: bool = False,
    render: str | None = None,
    home: str | None = None,
    ram: int | None = None,
    vcpus: int | None = None,
) -> str:
    if not IDENT_RE.fullmatch(image):
        raise ValueError(f"invalid image identifier: {image}")
    if not IDENT_RE.fullmatch(program):
        raise ValueError(f"invalid program identifier: {program}")
    label = sanitize_label(label)
    if not label or len(label) > 36:
        raise ValueError(f"invalid container label: {label!r}")
    spec = program
    if web:
        spec += "+web"
    if audio:
        spec += "+audio"
    if vfs_ro:
        spec += "+vfs=ro"
    if ram is not None:
        if ram % 2 or not 256 <= ram <= 8192:
            raise ValueError("--ram needs an even MiB value from 256 through 8192")
        spec += f"+ram={ram}"
    if vcpus is not None:
        if not 1 <= vcpus <= 8:
            raise ValueError("--vcpus needs a value from 1 through 8")
        spec += f"+vcpus={vcpus}"
    if render:
        if render not in ("venus", "direct"):
            raise ValueError(f"unsupported render mode: {render}")
        spec += f"+render={render}"
    if home:
        if not HOME_ID_RE.fullmatch(home) or int(home, 16) == 0:
            raise ValueError("home requires a nonzero 32-digit hex volume ID")
        spec += f"+home={home.lower()}"
    return f"{image} {spec} {label}\n"


def _split_catalog_row(row: str) -> tuple[str, str, str]:
    """Split a LINUX.CFG row matching cranos-runtime's ASCII space + trim_start parsing."""
    line = row.strip()
    if " " not in line:
        raise ValueError(f"malformed catalog row: {row!r}")
    image, rest = line.split(" ", 1)
    rest = rest.lstrip()
    if " " not in rest:
        raise ValueError(f"malformed catalog row: {row!r}")
    spec, label = rest.split(" ", 1)
    label = label.strip()
    if not image or not spec or not label:
        raise ValueError(f"malformed catalog row: {row!r}")
    return image, spec, label


def _entry_identity(row: str) -> tuple[str, str, str | None, bool, str | None, str, str | None]:
    image, spec, label = _split_catalog_row(row)
    parts = spec.split("+")
    program = parts[0]
    render = None
    vrbus = False
    openvr = None
    home = None
    for part in parts[1:]:
        if part == "vrbus":
            vrbus = True
        elif part.startswith("render="):
            render = part.split("=", 1)[1]
        elif part.startswith("openvr="):
            openvr = part.split("=", 1)[1]
        elif part.startswith("home="):
            home = part.split("=", 1)[1].lower()
    return image, program, render, vrbus, openvr, label, home


def _append_home_to_row(row: str, home: str) -> str:
    image, spec, label = _split_catalog_row(row)
    return f"{image} {spec}+home={home} {label}"


# CranOS gives the row after this line the saved home of its share group.
GROUP_HOME_LINE = "#group-home\n"
# The person switched off "Keep programs after a close" for the container of the row after this line.
NO_MEMORY_LINE = "#keep-memory=off\n"


def merge_catalog(
    existing_text: str,
    new_row: str,
    *,
    replace: bool = False,
    clear_home: bool = False,
) -> str:
    """Append (or replace) a container entry in a LINUX.CFG catalog, enforcing runtime invariants."""
    n_img, n_prog, n_ren, n_vrbus, n_ovr, n_lbl, n_home = _entry_identity(new_row)
    n_target = (n_img, n_prog, n_ren, n_vrbus, n_ovr)
    if clear_home and n_home is not None:
        raise ValueError("clear_home cannot be combined with an explicit home binding")

    parsed_existing: list[tuple[str, tuple[str, str, str | None, bool, str | None, str, str | None]]] = []
    mark = ""
    switch = ""
    switches: list[str] = []
    for raw in existing_text.splitlines():
        line = raw.strip()
        if line == GROUP_HOME_LINE.strip():
            mark = GROUP_HOME_LINE
        if line == NO_MEMORY_LINE.strip():
            switch = NO_MEMORY_LINE
        if not line or line.startswith("#"):
            continue
        parsed_existing.append((switch + mark + line, _entry_identity(line)))
        switches.append(switch)
        mark = switch = ""

    effective_row = " ".join(_split_catalog_row(new_row))
    effective_home = n_home
    replaced_index: int | None = None
    for idx, (_line, ident) in enumerate(parsed_existing):
        e_img, e_prog, e_ren, e_vrbus, e_ovr, _e_lbl, e_home = ident
        if (e_img, e_prog, e_ren, e_vrbus, e_ovr) == n_target:
            if not replace:
                raise ValueError(
                    f"catalog already contains {n_target} (pass --replace to update)"
                )
            if replaced_index is not None:
                raise ValueError(f"existing catalog has duplicate target {n_target}")
            replaced_index = idx
            if effective_home is None and e_home is not None and not clear_home:
                effective_home = e_home
                effective_row = _append_home_to_row(effective_row, e_home)

    rows: list[str] = []
    for idx, (line, ident) in enumerate(parsed_existing):
        if idx == replaced_index:
            rows.append(switches[idx] + effective_row)
            continue
        e_img, e_prog, _e_ren, _e_vrbus, _e_ovr, e_lbl, e_home = ident
        if e_img == n_img:
            raise ValueError(
                f"image {n_img!r} is already used by catalog entry {e_img}/{e_prog}; "
                "pass a distinct --image for a standalone container"
            )
        if e_lbl == n_lbl:
            raise ValueError(f"duplicate container label in catalog: {n_lbl!r}")
        if effective_home and e_home == effective_home and (e_img, e_prog) != (n_img, n_prog):
            raise ValueError(f"home volume {effective_home} is already bound to {e_img}/{e_prog}")
        rows.append(line)

    if replaced_index is None:
        rows.append(effective_row)
    if len(rows) > linux_build.MAX_CATALOG_ENTRIES:
        raise ValueError(f"Linux catalog exceeds {linux_build.MAX_CATALOG_ENTRIES} entries")
    merged = "".join(r + "\n" for r in rows)
    if len(merged.encode("utf-8")) > linux_build.MAX_CATALOG_BYTES:
        raise ValueError(f"Linux catalog exceeds {linux_build.MAX_CATALOG_BYTES} bytes")
    return merged


def resolve_symlink_target(rel_path: str, link_target: str) -> str:
    """Resolve a symlink target in container root coordinates without reading host state."""
    if link_target.startswith("/"):
        return os.path.normpath(link_target)
    return os.path.normpath(os.path.join(os.path.dirname(rel_path), link_target))


def symlink_chain_allowed(rel_path: str, *, host_root: Path = Path("/"), max_hops: int = 16) -> bool:
    """Verify every hop of a symlink chain stays inside allowed container paths."""
    current = rel_path
    for _ in range(max_hops):
        if not is_allowed_package_path(current):
            return False
        host_path = host_root / current.lstrip("/")
        if not host_path.is_symlink():
            return True
        current = resolve_symlink_target(current, os.readlink(host_path))
    return False


def copy_package_file(src: Path, dst_root: Path, rel_path: str, *, host_root: Path = Path("/")) -> bool:
    """Copy a regular file or preserve a safe symlink inside the container rootfs.

    Returns True if a file or symlink was materialized, False if skipped/rejected.
    """
    if not is_allowed_package_path(rel_path):
        return False
    target = dst_root / rel_path.lstrip("/")
    if target.exists() or target.is_symlink():
        return False
    if src.is_symlink():
        link_target = os.readlink(src)
        resolved = resolve_symlink_target(rel_path, link_target)
        if not is_allowed_package_path(resolved):
            return False
        if not symlink_chain_allowed(rel_path, host_root=host_root):
            return False
        target.parent.mkdir(parents=True, exist_ok=True)
        target.symlink_to(link_target)
        return True
    if src.is_file():
        st = src.stat()
        # Never copy setuid/setgid or root-only unreadable host helpers into an unprivileged guest.
        if st.st_mode & (stat.S_ISUID | stat.S_ISGID) or not os.access(src, os.R_OK):
            return False
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(src, target)
        target.chmod(0o755 if st.st_mode & 0o111 else 0o644)
        return True
    return False


def _run_pacman(cmd: list[str], *, runner=subprocess.check_output) -> str:
    env = {"PATH": "/usr/bin", "LC_ALL": "C"}
    if runner is subprocess.check_output:
        res = subprocess.run(cmd, text=True, env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        if res.returncode != 0:
            raise subprocess.CalledProcessError(res.returncode, cmd, output=res.stdout, stderr=res.stderr)
        return res.stdout
    return runner(cmd, text=True, env=env)


def _closure_from_maps(
    packages: list[str],
    depends_map: dict[str, list[str]],
    provides_map: dict[str, list[str]],
    *,
    location: str,
) -> list[str]:
    queue: list[str] = []
    for pkg in packages:
        if pkg in depends_map:
            queue.append(pkg)
        elif pkg in provides_map:
            queue.extend(provides_map[pkg])
        else:
            raise RuntimeError(f"Arch/AUR package is not installed {location}: {pkg}")

    visited: list[str] = []
    seen: set[str] = set()
    while queue:
        pkg = queue.pop(0)
        if pkg in seen or pkg in SKIP_DEP_PACKAGES or pkg not in depends_map:
            continue
        seen.add(pkg)
        visited.append(pkg)
        for dep in depends_map[pkg]:
            if dep in depends_map:
                if dep not in seen and dep not in SKIP_DEP_PACKAGES:
                    queue.append(dep)
            elif dep in provides_map:
                for provider in provides_map[dep]:
                    if provider not in seen and provider not in SKIP_DEP_PACKAGES:
                        queue.append(provider)
    return visited


def pacman_dependency_closure(
    packages: list[str],
    *,
    sysroot: Path | None = None,
    runner=subprocess.check_output,
) -> list[str]:
    """Compute transitive runtime package closure (including virtual Provides) from local pacman DB."""
    if (
        sysroot is not None
        and sysroot != Path("/")
        and runner is subprocess.check_output
        and (sysroot / "var/lib/pacman/local").is_dir()
    ):
        depends_map, provides_map, _ = mirror_sysroot.read_local_pacman_db(sysroot)
        return _closure_from_maps(packages, depends_map, provides_map, location=f"in sysroot {sysroot}")

    base_cmd = ["pacman"]
    if sysroot is not None and sysroot != Path("/"):
        base_cmd.extend(["--root", str(sysroot), "--dbpath", str(sysroot / "var/lib/pacman")])
    db_text = _run_pacman([*base_cmd, "-Qi"], runner=runner)
    depends_map, provides_map = parse_pacman_qi_db(db_text)
    return _closure_from_maps(packages, depends_map, provides_map, location="locally")


def collect_package_files(
    packages: list[str],
    *,
    include_deps: bool = True,
    sysroot: Path | None = None,
    runner=subprocess.check_output,
) -> tuple[list[str], list[str]]:
    """Return (primary_files, all_allowed_files) from installed Arch/AUR packages."""
    if (
        sysroot is not None
        and sysroot != Path("/")
        and runner is subprocess.check_output
        and (sysroot / "var/lib/pacman/local").is_dir()
    ):
        depends_map, provides_map, files_map = mirror_sysroot.read_local_pacman_db(sysroot)
        all_pkgs = (
            _closure_from_maps(packages, depends_map, provides_map, location=f"in sysroot {sysroot}")
            if include_deps
            else list(packages)
        )
        for req in packages:
            if req not in files_map and req not in provides_map:
                raise RuntimeError(f"Arch/AUR package is not installed in sysroot {sysroot}: {req}")
        primary_pkg = all_pkgs[0] if all_pkgs else packages[0]
        primary_files = [
            f for f in files_map.get(primary_pkg, ()) if is_allowed_package_path(f)
        ]
        seen: set[str] = set()
        all_files: list[str] = []
        for pkg in all_pkgs:
            for path in files_map.get(pkg, ()):
                if is_allowed_package_path(path) and path not in seen:
                    seen.add(path)
                    all_files.append(path)
        return primary_files, all_files

    base_cmd = ["pacman"]
    prefix = ""
    if sysroot is not None and sysroot != Path("/"):
        base_cmd.extend(["--root", str(sysroot), "--dbpath", str(sysroot / "var/lib/pacman")])
        prefix = str(sysroot).rstrip("/")
    def _strip_root(p: str) -> str:
        if prefix and p.startswith(prefix + "/"):
            return p[len(prefix):]
        return p
    all_pkgs = (
        pacman_dependency_closure(packages, sysroot=sysroot, runner=runner)
        if include_deps
        else list(packages)
    )
    primary_pkg = all_pkgs[0] if all_pkgs else packages[0]
    primary_ql = _run_pacman([*base_cmd, "-Ql", primary_pkg], runner=runner)
    primary_files = [
        _strip_root(f)
        for f in parse_pacman_ql_files(primary_ql)
        if is_allowed_package_path(_strip_root(f))
    ]
    seen: set[str] = set()
    all_files: list[str] = []
    if all_pkgs:
        ql = _run_pacman([*base_cmd, "-Ql", *all_pkgs], runner=runner)
        for raw_path in parse_pacman_ql_files(ql):
            path = _strip_root(raw_path)
            if is_allowed_package_path(path) and path not in seen:
                seen.add(path)
                all_files.append(path)
    return primary_files, all_files


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--packages", type=Path, metavar="FILE",
                        help="list from image_packages.py: every package becomes a part of one image "
                             "and starts its own application. The catalog row describes the last one")
    parser.add_argument("--pkg", action="append", metavar="ARCH_OR_AUR_PKG",
                        help="installed Arch or AUR package to containerize (repeatable for add-on packages)")
    parser.add_argument("--out", required=True, type=Path,
                        help="output directory for <image>.img and LINUX.CFG")
    parser.add_argument("--image", metavar="NAME",
                        help="standalone ext4 image basename (default: sanitized first --pkg name)")
    parser.add_argument("--program", metavar="NAME",
                        help="program entrypoint id in LINUX.CFG (default: sanitized executable name)")
    parser.add_argument("--exec", dest="exec_cmd", metavar="CMD",
                        help="explicit command to launch inside container (default: auto-detected from .desktop)")
    parser.add_argument("--terminal-emu", metavar="CMD",
                        help="terminal emulator wrapper (e.g. 'xterm -e') for Terminal=true apps such as ranger")
    parser.add_argument("--member", action="append", metavar="PROG[:x11]=CMD",
                        help="repeatable (2+) app entrypoints sharing one isolated D-Bus/X11/Wayland container")
    parser.add_argument("--label", metavar="LABEL",
                        help="display label in CranOS Containers menu (default: auto-detected from .desktop)")
    parser.add_argument("--x11", action="store_true",
                        help="force X11/Xwayland backend instead of headless Wayland")
    parser.add_argument("--no-deps", action="store_true",
                        help="copy only the listed --pkg files plus ldd shared libraries")
    parser.add_argument("--web", metavar="KERNEL_RELEASE",
                        help="grant public HTTP/HTTPS network access and include tun.ko for KERNEL_RELEASE")
    parser.add_argument("--audio", metavar="KERNEL_RELEASE",
                        help="grant speaker playback (+audio) and package snd-aloop for KERNEL_RELEASE")
    parser.add_argument("--vfs-ro", metavar="KERNEL_RELEASE",
                        help="mount CranOS host volumes read-only at /cranos via FUSE (+vfs=ro) and include fuse.ko")
    parser.add_argument("--venus", type=Path,
                        help="trusted Mesa vulkan-virtio directory for GPU-accelerated Venus + Zink")
    parser.add_argument("--venus-core-driver", type=Path,
                        help="trusted 64-bit Venus core driver for Wayland WebGPU (requires --venus)")
    parser.add_argument("--home", metavar="HEX32",
                        help="bind a persistent CRANVOL1 home volume UUID to this container")
    parser.add_argument("--ram", type=int, metavar="MIB",
                        help="guest RAM in even MiB (256..=8192)")
    parser.add_argument("--vcpus", type=int, choices=range(1, 9),
                        help="guest vCPU count (1..=8)")
    parser.add_argument("--merge-catalog", type=Path,
                        help="existing LINUX.CFG to merge the new container entry into")
    parser.add_argument("--replace", action="store_true",
                        help="replace an existing catalog row matching (image, program, render, vrbus, openvr)")
    parser.add_argument("--clear-home", action="store_true",
                        help="explicitly remove an existing saved home binding when used with --replace")
    parser.add_argument("--sysroot", type=Path, default=None,
                        help="isolated Arch sysroot containing staged packages (used by App Installer and mirror staging)")
    parser.add_argument("--mirror", action="append", default=[], metavar="URL",
                        help="Arch mirror URL template or local path (repeatable); stages packages into an isolated sysroot with zero host Arch dependency")
    parser.add_argument("--mirrorlist", type=Path,
                        help="pacman mirrorlist file for mirror-based sysroot staging")
    parser.add_argument("--repo", action="append", default=[], metavar="REPO",
                        help="repository name for --mirror/--mirrorlist (repeatable; default: core, extra)")
    parser.add_argument("--cache-dir", type=Path,
                        help="optional local package download cache for --mirror/--mirrorlist")
    parser.add_argument("--gpg-dir", type=Path,
                        help="trusted GnuPG home directory for verifying mirror package signatures")
    parser.add_argument("--verify-sig", action="store_true",
                        help="require valid trusted PGP signatures from --gpg-dir for mirror packages")
    parser.add_argument("--from-host-for-tests", action="store_true",
                        help="test-only: copy packages from the installed host Arch filesystem (/)")
    parser.add_argument("--prebuilt-dir", type=Path,
                        help="directory of precompiled CranOS guest helpers (x11, wl_headless, .ko) for headless packaging")
    args = parser.parse_args(argv)
    use_mirror = bool(args.mirror or args.mirrorlist)
    if use_mirror and args.sysroot is not None:
        parser.error("--mirror/--mirrorlist cannot be combined with --sysroot")
    if use_mirror and args.from_host_for_tests:
        parser.error("--mirror/--mirrorlist cannot be combined with --from-host-for-tests")
    if args.from_host_for_tests and args.sysroot is not None and args.sysroot != Path("/"):
        parser.error("--from-host-for-tests cannot be combined with a non-root --sysroot")
    if args.verify_sig and (not use_mirror or args.gpg_dir is None):
        parser.error("--verify-sig requires --mirror/--mirrorlist and --gpg-dir")
    if not use_mirror and (args.repo or args.cache_dir or args.gpg_dir):
        parser.error("--repo, --cache-dir, and --gpg-dir require --mirror or --mirrorlist")
    if args.mirrorlist is not None and not args.mirrorlist.is_file():
        parser.error(f"--mirrorlist file not found: {args.mirrorlist}")
    if args.venus_core_driver and not args.venus:
        parser.error("--venus-core-driver needs --venus")
    if args.ram is not None and (args.ram % 2 or not 256 <= args.ram <= 8192):
        parser.error("--ram needs an even MiB value from 256 through 8192")
    if args.home and (not HOME_ID_RE.fullmatch(args.home) or int(args.home, 16) == 0):
        parser.error("--home needs a nonzero 32-digit hex volume ID")
    if args.clear_home and args.home:
        parser.error("--clear-home cannot be combined with --home")
    if args.clear_home and not args.replace:
        parser.error("--clear-home requires --replace")
    if args.merge_catalog is not None and not args.merge_catalog.is_file():
        parser.error(f"--merge-catalog file not found: {args.merge_catalog}")
    if bool(args.packages) == bool(args.pkg):
        parser.error("pass either --pkg or --packages")
    if args.packages:
        if args.member or args.exec_cmd or args.program or args.no_deps:
            parser.error("--packages cannot be combined with --member, --exec, --program or --no-deps")
        args.packages = image_packages.parse(args.packages.read_text(encoding="utf-8"))
        args.pkg = list(args.packages)
    if args.member:
        if len(args.member) < 2:
            parser.error("--member requires at least two apps to form a shared container")
        if args.exec_cmd or args.program:
            parser.error("--member cannot be combined with --exec or --program")
        seen_members: set[str] = set()
        for spec in args.member:
            try:
                prog, _argv, _x11 = parse_shared_member(spec)
            except ValueError as err:
                parser.error(str(err))
            if prog in seen_members:
                parser.error(f"duplicate shared member program: {prog}")
            seen_members.add(prog)
    return args


def package_tool(sysroot: Path, name: str) -> list[str] | None:
    """The command for a tool of the packages in the image. A cache must fit the libraries beside it."""
    tool, loader = sysroot / "usr/bin" / name, sysroot / "usr/lib/ld-linux-x86-64.so.2"
    if sysroot != Path("/") and tool.is_file() and loader.is_file():
        return [str(loader), "--library-path", str(sysroot / "usr/lib"), str(tool)]
    host = shutil.which(name)
    return [host] if host else None


def look_caches(tree: Path, sysroot: Path) -> None:
    """Write the caches of the fonts and the icon themes. A program makes them again at each start without them.

    Pacman makes them with hooks, so no package lists them. A failure costs time at a start and nothing else.
    """
    written: list[Path] = []
    fonts = tree / "usr/share/fonts"
    tool = package_tool(sysroot, "fc-cache")
    if tool and fonts.is_dir() and (tree / "etc/fonts/fonts.conf").is_file():
        # A cache holds the time of its folder with nanoseconds. mkfs.ext4 can keep whole seconds.
        for folder in [fonts, *(p for p in fonts.rglob("*") if p.is_dir() and not p.is_symlink())]:
            when = int(folder.stat().st_mtime)
            os.utime(folder, (when, when))
        cache = tree / "usr/lib/fontconfig/cache"
        cache.mkdir(parents=True, exist_ok=True)
        if subprocess.run([*tool, "-f", "--sysroot", str(tree.resolve())], check=False).returncode:
            print("warning: the image has no font cache", file=sys.stderr)
        written += [cache.parent, cache, *cache.iterdir()]
    tool = package_tool(sysroot, "gtk-update-icon-cache")
    for index in sorted((tree / "usr/share/icons").glob("*/index.theme")) if tool else ():
        if subprocess.run([*tool, "-q", "-t", "-f", str(index.parent)], check=False).returncode:
            print(f"warning: the icon theme {index.parent.name} has no cache", file=sys.stderr)
        written += index.parent.glob("icon-theme.cache")
    # The programs run as another user than the builder.
    for path in written:
        path.chmod(0o755 if path.is_dir() else 0o644)


def finalize_runtime_caches(tree: Path, sysroot: Path = Path("/")) -> None:
    """Compile or copy post-install GLib/GDK/GTK runtime caches missing from `pacman -Ql`."""
    linux_build.Image(tree).window_buttons()
    schemas_dir = tree / "usr/share/glib-2.0/schemas"
    compiled_schemas = schemas_dir / "gschemas.compiled"
    if schemas_dir.is_dir() and not compiled_schemas.exists() and any(schemas_dir.glob("*.gschema.xml")):
        tool = shutil.which("glib-compile-schemas")
        if tool:
            subprocess.run([tool, str(schemas_dir)], check=False)
        if not compiled_schemas.exists():
            src_compiled = sysroot / "usr/share/glib-2.0/schemas/gschemas.compiled"
            if src_compiled.is_file():
                shutil.copy2(src_compiled, compiled_schemas)

    pixbuf_dir = tree / "usr/lib/gdk-pixbuf-2.0/2.10.0"
    loaders_dir = pixbuf_dir / "loaders"
    loaders_cache = pixbuf_dir / "loaders.cache"
    if loaders_dir.is_dir() and not loaders_cache.exists():
        tool = shutil.which("gdk-pixbuf-query-loaders")
        if tool:
            env = dict(os.environ)
            env["GDK_PIXBUF_MODULEDIR"] = str(loaders_dir)
            proc = subprocess.run([tool], env=env, capture_output=True, text=True, check=False)
            if proc.returncode == 0 and proc.stdout.strip():
                loaders_cache.write_text(proc.stdout.replace(str(tree), ""), encoding="utf-8")
        if not loaders_cache.exists():
            src_cache = sysroot / "usr/lib/gdk-pixbuf-2.0/2.10.0/loaders.cache"
            if src_cache.is_file():
                shutil.copy2(src_cache, loaders_cache)

    # gdk-pixbuf finds the type of every image through mime.cache. GTK 3 aborts without it,
    # because it cannot load its fallback icon. The cache must cover every package in this
    # image, so a copy from the builder host is not a valid substitute.
    mime_dir = tree / "usr/share/mime"
    if any((mime_dir / "packages").glob("*.xml")):
        tool = shutil.which("update-mime-database")
        if not tool:
            raise SystemExit("update-mime-database is missing. Install shared-mime-info on the builder.")
        env = dict(os.environ, PKGSYSTEM_ENABLE_FSYNC="0")
        proc = subprocess.run([tool, str(mime_dir)], env=env, check=False)
        cache = mime_dir / "mime.cache"
        if proc.returncode != 0 or not cache.is_file() or cache.stat().st_size == 0:
            raise SystemExit(f"update-mime-database failed with exit code {proc.returncode}")

    immodules_dir = tree / "usr/lib/gtk-3.0/3.0.0"
    immodules_cache = immodules_dir / "immodules.cache"
    if (immodules_dir / "immodules").is_dir() and not immodules_cache.exists():
        src_im = sysroot / "usr/lib/gtk-3.0/3.0.0/immodules.cache"
        if src_im.is_file():
            shutil.copy2(src_im, immodules_cache)

    look_caches(tree, sysroot)


def takes_files(argv: list[str]) -> bool:
    return any(TARGET in tok for tok in argv)


def package_members(listed, *, sysroot: Path, terminal_argv, x11: bool):
    """Return (members, packages, label of the last application) for a list of image_packages.py."""
    members: list[Member] = []
    packages: dict[str, tuple[str, str]] = {}
    label = ""
    for package, (source, program) in listed.items():
        files, _ = collect_package_files([package], include_deps=False, sysroot=sysroot)
        found = discover_desktop_app(files, root=sysroot, terminal_argv=terminal_argv)
        if found is None and (program or len(listed) == 1):
            raise SystemExit(f"The package {package} has no desktop application")
        label = ""
        if found:
            label = found.label
            argv = resolve_executable(found.argv, root=sysroot)
            if not (sysroot / argv[0].lstrip("/")).exists():
                raise SystemExit(f"Resolved executable does not exist: {argv[0]}")
            # A package update can rename its executable. The entry of the user keeps its program name.
            program = program or sanitize_ident(Path(argv[0]).name, fallback="app")
            if any(program == other.program for other in members):
                raise SystemExit(f"Two packages have a program with the name {program}")
            types = found.types if takes_files(argv) else None
            members.append(Member(program, argv, x11, types, found.icon))
        packages[package] = (source, program)
    return members, packages, label


def _build_container_from_sysroot(args, sysroot: Path, *, strict_sysroot: bool = False) -> tuple[Path, str]:
    prebuilt_dir = getattr(args, "prebuilt_dir", None)
    isolated = sysroot != Path("/")
    primary_files, all_files = collect_package_files(
        args.pkg, include_deps=not args.no_deps, sysroot=sysroot,
    )
    terminal_argv = parse_desktop_exec(args.terminal_emu) if args.terminal_emu else None
    members: list[Member] = []
    packages = getattr(args, "packages", None)
    if packages:
        members, packages, default_label = package_members(
            packages, sysroot=sysroot, terminal_argv=terminal_argv, x11=bool(args.x11))
        program_name = list(packages.values())[-1][1]
    elif args.member:
        for spec in args.member:
            prog, raw_argv, member_x11 = parse_shared_member(spec)
            resolved = resolve_executable(raw_argv, root=sysroot)
            member_bin = sysroot / resolved[0].lstrip("/")
            if not member_bin.exists():
                raise SystemExit(f"Resolved member executable does not exist: {resolved[0]}")
            # The builder of the image wrote this command. It got a file as its last argument before.
            icon = Path(resolved[0]).name
            members.append(Member(prog, resolved, member_x11 or bool(args.x11), [], icon))
        program_name = "shared"
        default_label = sanitize_label(" + ".join(m.program for m in members[:3]), fallback="Shared Apps")
    else:
        discovered = discover_desktop_app(primary_files, root=sysroot, terminal_argv=terminal_argv)
        types = discovered.types if discovered else []
        if args.exec_cmd:
            argv = parse_desktop_exec(args.exec_cmd, keep_target=True)
            if terminal_argv:
                argv = [*terminal_argv, *argv]
            default_label = sanitize_label(Path(argv[0]).name)
        elif discovered:
            default_label, argv = discovered.label, discovered.argv
            if not takes_files(argv):
                types = None
        else:
            raise SystemExit(
                f"No visible GUI .desktop entry found in package {args.pkg[0]!r}; pass --exec <command>"
            )
        argv = resolve_executable(argv, root=sysroot)
        entry_bin = sysroot / argv[0].lstrip("/")
        if not entry_bin.exists():
            raise SystemExit(f"Resolved executable does not exist: {argv[0]}")
        program_name = args.program or sanitize_ident(entry_bin.name, fallback="app")
        icon = discovered.icon if discovered else entry_bin.name
        members.append(Member(program_name, argv, bool(args.x11), types, icon))

    image_name = args.image or sanitize_ident(f"pkg_{args.pkg[0]}", fallback="pkg")
    label = sanitize_label(args.label or default_label)
    render_mode = "venus" if args.venus else None

    row = "" if not program_name else format_catalog_entry(
        image=image_name,
        program=program_name,
        label=label,
        web=bool(args.web),
        audio=bool(args.audio),
        vfs_ro=bool(args.vfs_ro),
        render=render_mode,
        home=args.home,
        ram=args.ram,
        vcpus=args.vcpus,
    )
    if args.merge_catalog is not None:
        if not args.merge_catalog.is_file():
            raise SystemExit(f"--merge-catalog file not found: {args.merge_catalog}")
        catalog_text = merge_catalog(
            args.merge_catalog.read_text(encoding="utf-8"),
            row,
            replace=args.replace,
            clear_home=args.clear_home,
        )
    else:
        catalog_text = row

    if args.out.exists():
        raise SystemExit(f"output directory already exists: {args.out}")

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as temporary:
        temp = Path(temporary)
        tree = temp / "tree"
        img = linux_build.Image(
            tree,
            prebuilt_dir=prebuilt_dir,
            sysroot=sysroot if isolated else None,
            strict_sysroot=strict_sysroot,
        )
        img.base(temp)
        if args.venus:
            img.gpu_graphics(temp)
            img.venus_graphics(temp, args.venus, args.venus_core_driver)
        if args.web:
            img.network(temp, args.web, None)
        if args.audio:
            img.audio(temp, args.audio)
        if args.vfs_ro:
            img.vfs_ro(temp, args.vfs_ro)
        for rel in all_files:
            src = sysroot / rel.lstrip("/")
            if src.exists() or src.is_symlink():
                copy_package_file(src, tree, rel, host_root=sysroot)
        # Ensure all dynamic libraries required by ELF entrypoints are present.
        for m_argv in (m.argv for m in members):
            m_bin = sysroot / m_argv[0].lstrip("/")
            if is_elf_file(m_bin):
                img.binary(str(m_bin), m_argv[0].lstrip("/"))
            elif m_bin.is_file():
                img.put(m_bin, m_argv[0].lstrip("/"))
        # Ensure standard X11 fonts for non-fontconfig X11 clients when present in the sysroot.
        for family in ("75dpi", "misc"):
            font_dir = sysroot / "usr/share/fonts" / family
            dst_font_dir = tree / "usr/share/fonts" / family
            if font_dir.is_dir() and not dst_font_dir.exists():
                shutil.copytree(font_dir, dst_font_dir)
        for member in members:
            img.write(f"apps/{member.program}.sh", render_app_script(member.argv))
            (tree / f"apps/{member.program}.sh").chmod(0o755)
            if member.x11:
                img.write(f"apps/{member.program}.x11", "")
            if member.types is not None:
                img.takes_files(member.program, member.types)
            img.icon(member.program, member.icon)
        if any("keepassxc" in p.lower() for p in args.pkg) or (tree / "usr/bin/keepassxc-proxy").exists():
            proxy_src = sysroot / "usr/bin/keepassxc-proxy"
            if proxy_src.is_file() and is_elf_file(proxy_src):
                img.binary(str(proxy_src), "usr/bin/keepassxc-proxy")
            install_keepassxc_native_messaging(tree)
        if packages:
            img.write(image_packages.NAME, image_packages.render(packages))
        elif len(members) >= 2:
            img.shared_session([m.program for m in members])
        finalize_runtime_caches(tree, sysroot=sysroot)
        img.open_links(temp)
        img.messages(temp)
        img.refresh_xkb_cache(temp)

        files_bytes = sum(p.stat().st_size for p in tree.rglob("*") if p.is_file() and not p.is_symlink())
        size = files_bytes + max(128 << 20, files_bytes // 6)
        result = temp / "output"
        result.mkdir()
        disk = result / f"{image_name}.img"
        with disk.open("xb") as f:
            f.truncate((size + (1 << 20) - 1) // (1 << 20) * (1 << 20))
        subprocess.run([str(linux_build.host_program("mkfs.ext4")), "-q", "-F", "-d", tree, disk], check=True)
        (result / "LINUX.CFG").write_text(catalog_text, encoding="utf-8")
        result.rename(args.out)
    return args.out / f"{image_name}.img", catalog_text


def build_container(args) -> tuple[Path, str]:
    mirrors = getattr(args, "mirror", None) or []
    mirrorlist = getattr(args, "mirrorlist", None)
    if mirrors or mirrorlist is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryDirectory(prefix="cranos-mirror-sysroot-", dir=args.out.parent) as tmp_root:
            staged = Path(tmp_root) / "sysroot"
            try:
                mirror_sysroot.stage_sysroot(
                    args.pkg,
                    staged,
                    mirrors=mirrors or None,
                    mirrorlist=mirrorlist,
                    repos=getattr(args, "repo", None) or mirror_sysroot.DEFAULT_REPOS,
                    include_deps=not args.no_deps,
                    cache_dir=getattr(args, "cache_dir", None),
                    verify_sig=bool(getattr(args, "verify_sig", False)),
                    gpg_dir=getattr(args, "gpg_dir", None),
                )
            except mirror_sysroot.MirrorSysrootError as err:
                raise SystemExit(str(err)) from err
            return _build_container_from_sysroot(args, staged, strict_sysroot=False)

    sysroot = getattr(args, "sysroot", None)
    if sysroot is None or sysroot == Path("/"):
        if not getattr(args, "from_host_for_tests", False):
            print(
                "note: copying installed host packages from / is for tests only; "
                "use the CranOS App Installer or pass --mirror / --sysroot "
                "(pass --from-host-for-tests to silence this note)",
                file=sys.stderr,
            )
        sysroot = Path("/")
    return _build_container_from_sysroot(args, sysroot, strict_sysroot=False)


def main():
    args = parse_args()
    if (platform.system(), platform.machine()) != ("Linux", "x86_64"):
        raise SystemExit("build on an x86_64 Linux machine (pass --mirror or --sysroot to avoid host Arch dependencies)")
    disk, _ = build_container(args)
    print(f"Wrote {args.out} with {disk.name} and LINUX.CFG")


if __name__ == "__main__":
    main()
