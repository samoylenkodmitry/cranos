#!/usr/bin/env python3
"""Packages a compact offline self-bootstrapping reference pack for CranOS's internal LLM.

Indexes:
- Public functions, structs, enums, and HTTP API routes across `crates/`
- Official Turing `0xC597` hardware methods (if `--clc597` header is passed)
- Optional Cranpose public entrypoints (if `--cranpose` repo path is passed)

Outputs a deterministic UTF-8 text bundle searchable via CranOS's offline BM25 index.
"""

import argparse
import os
import re
from pathlib import Path

PUB_RE = re.compile(r"^\s*pub(?:\(crate\))?\s+(?:unsafe\s+)?(?:async\s+)?(?:fn|struct|enum|trait|const)\s+[A-Za-z0-9_]+.*")
ROUTE_RE = re.compile(r'method\s*==\s*"(GET|POST)"\s*&&\s*path_base\s*==\s*"([^"]+)"')
MTHD_RE = re.compile(r"^#define\s+(NVC597_(?:SET|CLEAR|BEGIN|END|DRAW|WAIT|FLUSH|INVALIDATE)[A-Z0-9_]*)\s+(.+)$")


def index_rust_tree(root: Path, title: str, limit_per_file: int = 80) -> list[str]:
    lines = [f"# {title}\n"]
    rs_files = sorted(root.rglob("*.rs"))
    routes = []
    for path in rs_files:
        rel = path.relative_to(root).as_posix()
        try:
            src = path.read_text(encoding="utf-8", errors="replace").splitlines()
        except OSError:
            continue
        items = []
        for idx, line in enumerate(src, 1):
            rm = ROUTE_RE.search(line)
            if rm:
                routes.append(f"- `{rm.group(1)} {rm.group(2)}` ({rel}:{idx})")
            if PUB_RE.match(line) and len(items) < limit_per_file:
                clean = line.strip().rstrip("{").strip()
                items.append(f"  L{idx}: {clean}")
        if items:
            lines.append(f"## {rel} ({len(src)} lines)\n")
            lines.extend(f"{it}\n" for it in items)
    if routes:
        lines.insert(1, "## HTTP API Routes\n" + "\n".join(sorted(set(routes))) + "\n\n")
    return lines


def index_clc597(path: Path) -> list[str]:
    lines = ["\n# NVIDIA Turing 0xC597 (clc597.h) Key Methods\n"]
    for line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        m = MTHD_RE.match(line)
        if m:
            lines.append(f"{m.group(1)} = {m.group(2).strip()}\n")
    return lines


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", default="dist/cranos-bootstrap-docs.txt", help="Output bundle path")
    ap.add_argument("--clc597", default="", help="Optional path to NVIDIA clc597.h")
    ap.add_argument("--cranpose", default="", help="Optional path to Cranpose checkout")
    args = ap.parse_args()

    repo = Path(__file__).resolve().parent.parent
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)

    parts = [
        "# CranOS Offline Self-Bootstrap Reference Pack\n",
        "Architecture: pure bare-metal Type-1 UEFI host (no always-on Linux).\n",
        "Hardware discovery: find_tools exposes core + deferred tools (hw, storage, net, web, zim, system, ui, vm, audio, boot, custom). Built-ins include pci_list (dynamic pci.ids + bdf BAR/cap dump), usb_list (all xHCI root devices + HID ring counters via usb.ids), acpi_tables (audit + hex dump), hw_lookup (pci.ids/usb.ids). Raw self-authored bus tools run via CranScript (`run_script(arg='hw_docs')`) and persist to /esp/CRANOS.DAT via `register_tool`.\n",
        "Build/run/verify loop: write_file (/ram, up to 128 files x 256 KiB) -> vm_exec (disposable AMD SVM Linux micro-VM with rw CRWS0001 workspace disk at 0xD000_2000 IRQ 6; inputs in /work, outputs from /work/out) -> sandbox_elf (Ring-3 W^X ELF64) or boot_slots (UEFI kernel updates + /esp/EFI/cranos/LASTCRASH.TXT rollback log).\n",
        "Kernel updates preserve Recovery A. The loader debits each B trial on the boot ESP. Only a healthy matching trial can publish a new Stable copy.\n\n",
    ]
    compose_rt = repo / "crates" / "cranos-kernel" / "src" / "compose_rt.rs"
    if compose_rt.is_file():
        src_rt = compose_rt.read_text(encoding="utf-8", errors="replace")
        m_doc = re.search(r'const API_DOCS: &str = r#+"(.*?)"#+;', src_rt, re.S)
        if m_doc:
            parts.append("# Live Jetpack Compose Runtime API (`compose_app`)\n")
            parts.append(m_doc.group(1).strip() + "\n\n")
    cranscript = repo / "crates" / "cranos-kernel" / "src" / "cranscript.rs"
    if cranscript.is_file():
        src_cs = cranscript.read_text(encoding="utf-8", errors="replace")
        m_hw = re.search(r'pub const HW_PRIMITIVES_DOCS: &str = r#+"(.*?)"#+;', src_cs, re.S)
        if m_hw:
            parts.append("# CranScript Raw Hardware Primitives (`run_script(arg='hw_docs')`)\n")
            parts.append(m_hw.group(1).strip() + "\n\n")
    parts.extend(index_rust_tree(repo / "crates", "CranOS Crates Public Index"))
    if args.clc597 and os.path.isfile(args.clc597):
        parts.extend(index_clc597(Path(args.clc597)))
    if args.cranpose and os.path.isdir(args.cranpose):
        cp_lib = Path(args.cranpose) / "crates" / "cranpose" / "src"
        if cp_lib.is_dir():
            parts.extend(index_rust_tree(cp_lib, "Cranpose Root API Index", limit_per_file=40))

    text = "".join(parts)
    out.write_text(text, encoding="utf-8")
    print(f"[pack_bootstrap_docs] wrote {out} ({len(text)} bytes, {text.count(chr(10))} lines)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
