#!/usr/bin/env python3
"""Pack upstream open hardware & driver source trees into a searchable OpenZIM v6 archive.

Official Kiwix feeds cover wikis, DevDocs, and Stack Exchange, but do not ship register-level
kernel drivers, bare-metal motherboard init, or GPU register headers. This script wraps those
upstream trees into a Zstd-compressed `.zim` archive with embedded Xapian full-text indexing
so CranOS's bare-metal `zim_search` and `zim_read` can jump straight from a live PCI, USB, or
ACPI `_HID` identifier to exact hardware definitions offline.

Requires either `python-libzim` (`pip install libzim`) or `zimwriterfs`, unless `--stage-only`
is passed to emit the intermediate HTML directory only.
"""

from __future__ import annotations

import argparse
import datetime as dt
import html
import os
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

SOURCE_EXTS = {
    ".c", ".h", ".rs", ".s", ".S", ".inc", ".asl", ".dsl", ".xml", ".json",
    ".rst", ".md", ".txt", ".ids", ".yaml", ".yml", ".def", ".tbl",
}
MAX_FILE_BYTES = 512 * 1024

LINUX_SUBDIRS = ("drivers", "include", "arch/x86", "sound/pci/hda", "Documentation")
COREBOOT_SUBDIRS = ("src/superio", "src/ec", "src/soc", "src/cpu", "src/southbridge", "src/northbridge")
NVIDIA_SUBDIRS = ("src/common/sdk/nvidia/inc", "src/nvidia/arch", "src/nvidia/generated")
MESA_SUBDIRS = ("src/amd/registers", "src/intel/genxml", "src/nouveau/headers")

UPSTREAM_REPOS = (
    ("linux", "https://github.com/torvalds/linux.git", LINUX_SUBDIRS),
    ("coreboot", "https://github.com/coreboot/coreboot.git", COREBOOT_SUBDIRS),
    ("nvidia-open", "https://github.com/NVIDIA/open-gpu-kernel-modules.git", NVIDIA_SUBDIRS),
    ("mesa", "https://gitlab.freedesktop.org/mesa/mesa.git", MESA_SUBDIRS),
)

PCI_PAIR_RE = re.compile(r"PCI_DEVICE(?:_SUB|_DATA)?\s*\(\s*0x([0-9a-fA-F]{4})\s*,\s*0x([0-9a-fA-F]{4})\s*[,)]")
USB_PAIR_RE = re.compile(r"(?:USB_DEVICE(?:_INFO|_AND_INTERFACE_INFO)?|HID_USB_DEVICE)\s*\(\s*0x([0-9a-fA-F]{4})\s*,\s*0x([0-9a-fA-F]{4})")
ACPI_HID_RE = re.compile(r'"((?:PNP|ACPI|INT|INTC|AMD|AMDI|SYNA|ELAN|MSFT|LEN|DELL|HPQ|ASUS|NVDA|REAL)[0-9A-F]{3,5})"')


def fetch_sparse_repo(dest: Path, url: str, subdirs: tuple[str, ...]) -> Path:
    if (dest / ".git").exists():
        print(f"[build_hw_corpus_zim] reusing {dest}", flush=True)
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    print(f"[build_hw_corpus_zim] sparse-cloning {url} -> {dest}", flush=True)
    subprocess.run(
        ["git", "clone", "--depth=1", "--filter=blob:none", "--no-checkout", "--single-branch", url, str(dest)],
        check=True,
    )
    subprocess.run(["git", "-C", str(dest), "sparse-checkout", "set", "--cone", *subdirs], check=True)
    subprocess.run(["git", "-C", str(dest), "checkout", "--quiet"], check=True)
    return dest


def extract_hw_tags(text: str, limit: int = 48) -> list[str]:
    tags: list[str] = []
    seen: set[str] = set()
    for pat, prefix in ((PCI_PAIR_RE, "pci"), (USB_PAIR_RE, "usb")):
        for m in pat.finditer(text):
            tok = f"{m.group(1).lower()}:{m.group(2).lower()}"
            if tok not in seen:
                seen.add(tok)
                tags.append(f"{prefix}:{tok} {tok}")
                if len(tags) >= limit:
                    return tags
    for m in ACPI_HID_RE.finditer(text):
        hid = m.group(1)
        if hid not in seen:
            seen.add(hid)
            tags.append(hid)
            if len(tags) >= limit:
                return tags
    return tags


def iter_tree_files(label: str, root: Path, subdirs: tuple[str, ...] | None):
    bases = [root / s for s in subdirs] if subdirs else [root]
    for base in bases:
        if not base.exists():
            continue
        if base.is_file():
            yield f"{label}/{base.name}", base
            continue
        for dirpath, dirnames, filenames in os.walk(base):
            dirnames[:] = sorted(d for d in dirnames if not d.startswith("."))
            for name in sorted(filenames):
                path = Path(dirpath) / name
                if path.suffix not in SOURCE_EXTS and path.name not in ("Kconfig", "README", "MAINTAINERS"):
                    continue
                try:
                    size = path.stat().st_size
                except OSError:
                    continue
                if size == 0 or size > MAX_FILE_BYTES:
                    continue
                rel = path.relative_to(root).as_posix()
                yield f"{label}/{rel}", path


def render_article(rel_path: str, text: str) -> tuple[str, str]:
    tags = extract_hw_tags(text)
    tag_line = " ".join(tags)
    title = rel_path if not tags else f"{rel_path} [{', '.join(t.split()[0] for t in tags[:6])}]"
    body = (
        "<!doctype html><html><head><meta charset=\"utf-8\">"
        f"<title>{html.escape(title)}</title></head><body>"
        f"<h1>{html.escape(rel_path)}</h1>"
        + (f"<p>Hardware IDs: {html.escape(tag_line)}</p>" if tag_line else "")
        + f"<pre>{html.escape(text)}</pre></body></html>"
    )
    return title, body


def write_with_libzim(
    entries: list[tuple[str, Path]], out_zim: Path, title: str, name: str, workers: int
) -> None:
    from libzim.writer import Creator, Hint, Item, StringProvider  # type: ignore

    class HtmlItem(Item):
        def __init__(self, path: str, item_title: str, content: str) -> None:
            super().__init__()
            self._path = path
            self._title = item_title
            self._content = content

        def get_path(self) -> str:
            return self._path

        def get_title(self) -> str:
            return self._title

        def get_mimetype(self) -> str:
            return "text/html"

        def get_contentprovider(self):
            return StringProvider(self._content)

        def get_hints(self):
            return {Hint.FRONT_ARTICLE: True}

    out_zim.parent.mkdir(parents=True, exist_ok=True)
    creator = (
        Creator(str(out_zim))
        .config_indexing(True, "eng")
        .config_clustersize(2 * 1024 * 1024)
        .config_nbworkers(max(1, workers))
    )
    with creator:
        creator.set_mainpath("index.html")
        creator.add_metadata("Name", name)
        creator.add_metadata("Title", title)
        creator.add_metadata("Language", "eng")
        creator.add_metadata("Creator", "CranOS build_hw_corpus_zim.py")
        creator.add_metadata("Publisher", "CranOS")
        creator.add_metadata("Date", dt.date.today().isoformat())
        creator.add_metadata("Description", "Offline hardware, chipset, firmware, GPU, and driver source corpus")
        index_links: list[str] = []
        total = len(entries)
        for idx, (rel_path, src) in enumerate(entries, 1):
            text = src.read_text(encoding="utf-8", errors="replace").replace("\x00", "")
            item_title, doc = render_article(rel_path, text)
            art_path = f"doc/{rel_path}.html"
            creator.add_item(HtmlItem(art_path, item_title, doc))
            if len(index_links) < 2000:
                index_links.append(f"<li><a href=\"{html.escape(art_path)}\">{html.escape(rel_path)}</a></li>")
            if idx % 10000 == 0 or idx == total:
                print(f"[build_hw_corpus_zim] queued {idx}/{total}", flush=True)
        index_html = (
            f"<!doctype html><html><head><meta charset=\"utf-8\"><title>{html.escape(title)}</title></head>"
            f"<body><h1>{html.escape(title)}</h1><p>{total} indexed source files.</p>"
            f"<ul>{''.join(index_links)}</ul></body></html>"
        )
        creator.add_item(HtmlItem("index.html", title, index_html))
        print("[build_hw_corpus_zim] finalizing Xapian index and ZIM clusters...", flush=True)


def stage_html(entries: list[tuple[str, Path]], stage_dir: Path, title: str) -> None:
    stage_dir.mkdir(parents=True, exist_ok=True)
    index_links: list[str] = []
    for rel_path, src in entries:
        text = src.read_text(encoding="utf-8", errors="replace")
        _, doc = render_article(rel_path, text)
        dest = stage_dir / "doc" / f"{rel_path}.html"
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(doc, encoding="utf-8")
        if len(index_links) < 2000:
            index_links.append(f"<li><a href=\"doc/{html.escape(rel_path)}.html\">{html.escape(rel_path)}</a></li>")
    (stage_dir / "index.html").write_text(
        f"<!doctype html><html><head><meta charset=\"utf-8\"><title>{html.escape(title)}</title></head>"
        f"<body><h1>{html.escape(title)}</h1><p>{len(entries)} indexed source files.</p>"
        f"<ul>{''.join(index_links)}</ul></body></html>",
        encoding="utf-8",
    )


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--linux", type=Path, help="Path to upstream Linux kernel checkout")
    ap.add_argument("--coreboot", type=Path, help="Path to upstream coreboot checkout")
    ap.add_argument("--nvidia-open", type=Path, help="Path to NVIDIA open-gpu-kernel-modules checkout")
    ap.add_argument("--mesa", type=Path, help="Path to upstream Mesa checkout")
    ap.add_argument("--fetch-dir", type=Path, help="Sparse-clone missing upstream repos (linux, coreboot, nvidia-open, mesa) under this directory")
    ap.add_argument("--workers", type=int, default=min(os.cpu_count() or 1, 8), help="libzim indexing/compression worker threads")
    ap.add_argument("--extra", action="append", default=[], help="Extra label=path tree (repeatable)")
    ap.add_argument("--name", default="cranos_hw_corpus_en", help="ZIM metadata Name")
    ap.add_argument("--title", default="CranOS Hardware & Driver Corpus", help="ZIM display Title")
    ap.add_argument("--out", type=Path, default=Path("dist/cranos_hw_corpus.zim"), help="Output .zim path")
    ap.add_argument("--stage-only", type=Path, help="Emit staged HTML directory without running libzim")
    args = ap.parse_args()

    roots = {
        "linux": args.linux,
        "coreboot": args.coreboot,
        "nvidia-open": args.nvidia_open,
        "mesa": args.mesa,
    }
    if args.fetch_dir is not None:
        for label, url, subdirs in UPSTREAM_REPOS:
            if roots[label] is None:
                roots[label] = fetch_sparse_repo(args.fetch_dir / label, url, subdirs)

    entries: list[tuple[str, Path]] = []
    for label, _, subdirs in UPSTREAM_REPOS:
        path = roots[label]
        if path is not None:
            entries.extend(iter_tree_files(label, path, subdirs))
    for spec in args.extra:
        if "=" not in spec:
            print(f"error: --extra must use label=path (got {spec!r})", file=sys.stderr)
            return 2
        label, raw = spec.split("=", 1)
        entries.extend(iter_tree_files(label.strip(), Path(raw), None))

    if not entries:
        print("error: no matching input files; pass at least one of --linux, --coreboot, --nvidia-open, --mesa, --extra", file=sys.stderr)
        return 2

    print(f"[build_hw_corpus_zim] collected {len(entries)} source/doc files")
    if args.stage_only is not None:
        stage_html(entries, args.stage_only, args.title)
        print(f"[build_hw_corpus_zim] staged HTML in {args.stage_only}")
        return 0

    try:
        import libzim  # noqa: F401
        write_with_libzim(entries, args.out, args.title, args.name, args.workers)
    except ImportError:
        zimwriterfs = shutil.which("zimwriterfs")
        if not zimwriterfs:
            print("error: install python-libzim (`pip install libzim`) or `zimwriterfs`, or use --stage-only", file=sys.stderr)
            return 1
        with tempfile.TemporaryDirectory(prefix="cranos_zim_") as tmp:
            stage = Path(tmp)
            stage_html(entries, stage, args.title)
            args.out.parent.mkdir(parents=True, exist_ok=True)
            subprocess.run(
                [
                    zimwriterfs,
                    "--welcome=index.html",
                    "--language=eng",
                    f"--name={args.name}",
                    f"--title={args.title}",
                    "--description=Offline hardware, chipset, firmware, GPU, and driver source corpus",
                    "--creator=CranOS",
                    "--publisher=CranOS",
                    str(stage),
                    str(args.out),
                ],
                check=True,
            )
    size_mib = args.out.stat().st_size / (1024 * 1024)
    print(f"[build_hw_corpus_zim] wrote {args.out} ({size_mib:.1f} MiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
