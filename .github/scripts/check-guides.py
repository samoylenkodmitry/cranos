"""Check the repository's local inline links and the entry points for architecture reviews."""
import re
import sys
from functools import cache
from pathlib import Path
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[2]
ARCHITECTURE = ROOT / "docs/architecture.md"
# A rewrite can remove both a cross-reference and its destination.
SECTIONS = ("the-container-model", "cold-power-on-test", "how-cranos-prepares-a-program",
            "implementation-gaps", "shared-gpu", "shared-gpu-verification")


def prose(path):
    """Skip fenced examples and preserve the source line numbers."""
    fence = None
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if fence:
            if fence.fullmatch(line):
                fence = None
        elif match := re.match(r"^ {0,3}(`{3,}|~{3,})", line):
            fence = re.compile(r" {0,3}" + match[1] + match[1][0] + r"*\s*")
        else:
            yield number, line


@cache
def anchors(path):
    """The guides use ATX headings with GitHub-style fragments."""
    found = set()
    for _, line in prose(path):
        if heading := re.match(r"^#{1,6} +(.+)", line):
            base = re.sub(r"[^\w -]", "", heading[1].strip().lower()).replace(" ", "-")
            slug, index = base, 0
            while slug in found:
                index += 1
                slug = f"{base}-{index}"
            found.add(slug)
    return found


def check():
    errors = []
    count = 0
    for path in (ROOT / "AGENTS.md", ROOT / "README.md", *sorted((ROOT / "docs").rglob("*.md"))):
        for number, line in prose(path):
            # Ignore literal link examples and allow titles after a destination.
            line = re.sub(r"(`+).*?\1", "", line)
            for link in re.findall(r"\]\(([^\s)]+)(?:\s+\"[^\"]*\")?\)", line):
                url = urlsplit(link)
                if url.scheme or url.netloc:
                    continue
                target = (path.parent / unquote(url.path)).resolve() if url.path else path
                count += 1
                if not target.is_relative_to(ROOT) or not target.exists():
                    errors.append(f"{path.relative_to(ROOT)}:{number}: missing target {link}")
                elif url.fragment and target.suffix == ".md" and unquote(url.fragment) not in anchors(target):
                    errors.append(f"{path.relative_to(ROOT)}:{number}: missing heading {link}")
    for section in SECTIONS:
        if section not in anchors(ARCHITECTURE):
            errors.append(f"docs/architecture.md: missing section #{section}")
    if errors:
        sys.exit("\n".join(errors))
    print(f"Checked {count} local links and {len(SECTIONS)} architecture sections")


if __name__ == "__main__":
    check()
