#!/usr/bin/env python3
"""Copy a trusted Windows Steam installation's package files into a fresh directory.

Never copy a prefix, a login or a Steam library. The installation manifest is
trusted input. Its checksums test file consistency, not publisher identity.
"""
import argparse
from pathlib import Path
import re
import shutil
import tempfile
import zlib

DIRECTORIES = {"bin", "clientui", "controller_base", "friends", "graphics", "public",
               "resource", "steam", "steamui", "tenfoot"}
SUFFIXES = {".css", ".crypt", ".dll", ".doc", ".exe", ".html", ".json", ".md5", ".signatures"}
INDEX = Path("package/steam_client_win64.installed")
WEBHELPER = Path("bin/cef/cef.win64/steamwebhelper.exe")


def source(root, name):
    path = root / name
    if path.resolve() != path or not path.is_file() or not path.is_relative_to(root):
        raise ValueError(f"Missing or indirect program file: {name}")
    return path


def program_path(text):
    name = Path(text.replace("\\", "/"))
    if not name.parts or name.is_absolute() or ".." in name.parts or ":" in text:
        raise ValueError("Invalid Steam package path")
    if name.parts[0].lower() not in DIRECTORIES and (len(name.parts) > 1 or name.suffix.lower() not in SUFFIXES):
        raise ValueError(f"Unexpected program file: {name}")
    return name


def matches(path, size, crc):
    if path.stat().st_size != size:
        return False
    digest = 0
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest = zlib.crc32(block, digest)
    return digest == crc


def install(root, out):
    root = root.resolve(strict=True)
    index = source(root, INDEX)
    if out.exists() or out.is_symlink() or out.resolve().is_relative_to(root):
        raise ValueError("Select a new output directory outside Steam")
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        tree = Path(tmp) / "Steam"
        (tree / "package").mkdir(parents=True)
        for name in (INDEX, INDEX.with_suffix(".manifest")):
            shutil.copyfile(source(root, name), tree / name)
        count = 0
        for row in index.read_text(encoding="utf-8").splitlines():
            if not row or row.startswith(("OSVER=", "VERSION=", "SHA1=")):
                continue
            path, meta = row.rsplit(",", 1)
            name = program_path(path)
            size, _, crc = map(int, meta.split(";"))
            dest = tree / name
            if size == -1:
                # Steam checks empty directories during its startup scan.
                dest.mkdir(parents=True, exist_ok=True)
                continue
            src = source(root, name)
            if name == WEBHELPER and not matches(src, size, crc):
                # CranVR retains the original Valve binary beside its Mac adapter.
                src = source(root, WEBHELPER.with_suffix(".basalt-original.exe"))
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dest)
            if not matches(dest, size, crc):
                raise ValueError(f"Steam installation changed: {name}")
            count += 1
        for name in ("steam.exe", "SteamUI.dll", WEBHELPER):
            if not (tree / name).is_file():
                raise ValueError(f"Incomplete Windows Steam package: {name}")
        tree.rename(out)
        print(f"Verified {count} Steam program files")


def install_game(manifest, steam):
    """Stage one explicitly selected game. Steam still owns licensing and launch."""
    app = re.fullmatch(r"appmanifest_([0-9]+)\.acf", manifest.name)
    if not app or manifest.is_symlink():
        raise ValueError("Specify one trusted Steam appmanifest file")
    data = manifest.read_text(encoding="utf-8")

    def field(key):
        values = re.findall(r'^\s*"' + key + r'"\s+"([^"\r\n]+)"\s*$', data, re.M)
        if len(values) != 1:
            raise ValueError(f"Invalid appmanifest field: {key}")
        return values[0]

    if field("appid") != app[1] or field("StateFlags") != "4":
        raise ValueError("Select a fully installed game with a matching app ID")
    name = field("installdir")
    if not re.fullmatch(r"[\w][\w .()_-]*", name):
        raise ValueError("Unsafe game directory")
    # Whitelist installation metadata. Omit owner IDs, launch paths and user options.
    metadata = ["appid", "Universe", "name", "StateFlags", "installdir", "SizeOnDisk", "buildid"]
    rows = ['"AppState"', '{']
    for key in metadata:
        rows.append(f'\t"{key}"\t\t"{field(key)}"')
    depots = re.search(r'"InstalledDepots"\s*\{((?:[^{}]|\{[^{}]*\})*)\}', data)
    if not depots or not re.fullmatch(r'(?:[\s{}]|"(?:\d+|manifest|size|dlcappid)")+', depots[1]):
        raise ValueError("Unrecognized depot metadata")
    rows += ['\t"InstalledDepots"', '\t{' + depots[1] + '}', '}']
    apps = steam / "steamapps"
    dest_dir = apps / "common" / name
    dest_manifest = apps / manifest.name
    if dest_manifest.exists() or dest_dir.exists():
        raise ValueError(f"Duplicate Steam game installation: {manifest.name} ({name})")
    if (apps / "common").is_dir() and any(
        existing.name.lower() == name.lower() for existing in (apps / "common").iterdir()
    ):
        raise ValueError(f"Colliding Steam game directory: {name}")
    source_dir = manifest.parent / "common" / name
    if (source_dir.parent.is_symlink() or source_dir.is_symlink() or not source_dir.is_dir()
            or any(f.is_symlink() or not (f.is_dir() or f.is_file()) for f in source_dir.rglob("*"))):
        raise ValueError("A game needs a regular directory without links")
    validate_unity_openvr_plugins(source_dir)
    shutil.copytree(source_dir, dest_dir)
    dest_manifest.write_text("\n".join(rows) + "\n", encoding="utf-8")


def validate_unity_openvr_plugins(game_dir):
    """Fail closed when a Unity OpenVR game is missing Plugins/.../openvr_api.dll.

    Without openvr_api.dll, Unity silently ignores vr-enabled=1 in boot.config and
    launches flat instead of initializing OpenComposite/SteamVR.
    """
    for data_dir in sorted(game_dir.iterdir()):
        if not data_dir.is_dir() or not data_dir.name.lower().endswith("_data"):
            continue
        boot_cfg = data_dir / "boot.config"
        if not boot_cfg.is_file():
            continue
        cfg_text = boot_cfg.read_text(encoding="utf-8", errors="ignore")
        vr_enabled = re.search(r"^\s*vr-enabled\s*=\s*1\s*$", cfg_text, re.M | re.I)
        vr_devices = re.search(r"^\s*vr-device-list\s*=\s*(.+)$", cfg_text, re.M | re.I)
        if not vr_enabled or not vr_devices or "openvr" not in vr_devices.group(1).lower():
            continue
        plugins_dir = data_dir / "Plugins"
        has_openvr = plugins_dir.is_dir() and any(
            p.is_file() and p.name.lower() == "openvr_api.dll"
            for p in plugins_dir.rglob("*")
        )
        if not has_openvr:
            raise ValueError(
                f"Unity OpenVR game '{game_dir.name}' declares vr-enabled=1/OpenVR in "
                f"{data_dir.name}/boot.config but is missing {data_dir.name}/Plugins/.../openvr_api.dll"
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("installation", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    install(args.installation, args.output)
