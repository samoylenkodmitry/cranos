#!/usr/bin/env python3
"""Query and download official Kiwix OpenZIM archives for a bootable CranOS USB drive.

Uses the live Kiwix OPDS v2 catalog (https://library.kiwix.org/catalog/v2/entries) so
monthly snapshot filenames stay current instead of pinning outdated URLs. Place the
downloaded `.zim` files in `/kiwix/` or `/zim/` on any mounted ext4 or NTFS volume
(auto-discovered by `crates/cranos-kernel/src/zim.rs`).
"""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
import urllib.parse
import urllib.request
import xml.etree.ElementTree as ET
from pathlib import Path

ATOM = {"a": "http://www.w3.org/2005/Atom"}
OPDS_BASE = "https://library.kiwix.org/catalog/v2/entries"

# Each entry: (query, required_filename_prefix, profile)
CATALOG_SPECS: list[tuple[str, str, str]] = [
    ("archlinux", "archlinux_en_all_", "compact"),
    ("gentoo", "gentoo_en_all_", "compact"),
    ("alpine", "alpinelinux_en_all_", "compact"),
    ("devdocs rust", "devdocs_en_rust_", "compact"),
    ("devdocs c", "devdocs_en_c_", "compact"),
    ("devdocs cpp", "devdocs_en_cpp_", "compact"),
    ("devdocs gcc", "devdocs_en_gcc_", "compact"),
    ("devdocs vulkan", "devdocs_en_vulkan_", "compact"),
    ("devdocs opengl", "devdocs_en_opengl_", "compact"),
    ("reverse", "reverseengineering.stackexchange.com_en_all_", "compact"),
    ("retrocomputing", "retrocomputing.stackexchange.com_en_all_", "compact"),
    ("freebsd", "unix.stackexchange.com_en_all_", "extended"),
    ("arduino", "arduino.stackexchange.com_en_all_", "extended"),
    ("hardware", "raspberrypi.stackexchange.com_en_all_", "extended"),
    ("electronics", "electronics.stackexchange.com_en_all_", "full"),
]

PROFILE_LEVEL = {"compact": 0, "extended": 1, "full": 2}


def resolve_latest(query: str, prefix: str, prefer_nopic: bool) -> tuple[str, str, int] | None:
    url = f"{OPDS_BASE}?q={urllib.parse.quote(query)}&lang=eng&count=12"
    req = urllib.request.Request(url, headers={"User-Agent": "cranos-fetch-zims/1"})
    with urllib.request.urlopen(req, timeout=20) as resp:
        root = ET.fromstring(resp.read())
    matches: list[tuple[int, str, str, int]] = []
    for entry in root.findall("a:entry", ATOM):
        for link in entry.findall("a:link", ATOM):
            if link.attrib.get("type") != "application/x-zim":
                continue
            href = link.attrib.get("href", "")
            direct = href.removesuffix(".meta4")
            fname = direct.rsplit("/", 1)[-1]
            if not fname.startswith(prefix):
                continue
            size = int(link.attrib.get("length", "0") or "0")
            rank = 0
            if prefer_nopic and "_nopic_" in fname:
                rank = 2
            elif not prefer_nopic and "_maxi_" in fname:
                rank = 2
            elif "_mini_" not in fname:
                rank = 1
            matches.append((rank, fname, direct, size))
    if not matches:
        return None
    matches.sort(key=lambda item: (item[0], item[1]), reverse=True)
    _, fname, direct, size = matches[0]
    return fname, direct, size


def download_file(url: str, dest: Path) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    subprocess.run(["curl", "-fL", "-C", "-", "-o", str(dest), url], check=True)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--profile",
        choices=("compact", "extended", "full"),
        default="compact",
        help="Archive bundle size tier (default: compact)",
    )
    ap.add_argument("--out", default="dist/kiwix", help="Destination directory for .zim files")
    ap.add_argument("--maxi", action="store_true", help="Prefer _maxi_ builds with images over _nopic_")
    ap.add_argument("--download", action="store_true", help="Download matched archives (default lists only)")
    args = ap.parse_args()

    max_level = PROFILE_LEVEL[args.profile]
    prefer_nopic = not args.maxi
    out_dir = Path(args.out)
    total_bytes = 0
    resolved: list[tuple[str, str, int]] = []

    for query, prefix, tier in CATALOG_SPECS:
        if PROFILE_LEVEL[tier] > max_level:
            continue
        item = resolve_latest(query, prefix, prefer_nopic)
        if item is None:
            print(f"[MISS] {prefix}* (query={query!r})", file=sys.stderr)
            continue
        fname, url, size = item
        total_bytes += size
        resolved.append(item)
        mib = size / (1024 * 1024)
        print(f"[{tier:8s}] {mib:7.1f} MiB  {fname}  {url}")

    print(f"Total: {len(resolved)} archive(s), {total_bytes / (1024 * 1024):.1f} MiB")
    if args.download:
        for fname, url, size in resolved:
            dest = out_dir / fname
            if dest.is_file() and size > 0 and dest.stat().st_size == size:
                print(f"[SKIP] {dest} already complete")
                continue
            print(f"[GET ] {fname} -> {dest}")
            download_file(url, dest)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
