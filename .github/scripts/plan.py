#!/usr/bin/env python3
"""Choose the CI jobs of a pull request from its changed files.

The kernel, the applications and the boot tests do not read the folders in GUEST. The kernel holds
the guest tools, the Linux kernel of the guests and the Windows agent, so their sources select its jobs too.
An unknown file selects every job. A push to main always runs every job.
"""
import ast
import json
import os
import re
import subprocess
import sys
from functools import cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GUEST = ("docs/", "scripts/gpu_service/", "scripts/guest_kernel/test_", "scripts/guest_windows/",
         "scripts/linux_app/", "scripts/storage_service/", "scripts/venus_test/")
# A person starts this workflow by hand, so a change of it needs as few jobs as a document.
MANUAL = ".github/workflows/guest-test.yml"
GPU = ("scripts/gpu_service/", "scripts/venus_test/", ".github/")
BUILDER = ("scripts/linux_app/", ".github/")


@cache
def job_scripts():
    """Return each script that the other jobs run or name, also through other scripts."""
    workflow = (ROOT / ".github/workflows/cranos.yml").read_text()
    suites = (ROOT / ".github/scripts/kvm-boot-tests.sh").read_text()
    names = {f"test_{name}_boot" for name in re.findall(r"^\s*(?:queue_)?(?:boot|timed) (\w+)", suites, re.M)}
    # Every script change still runs the host job.
    before, rest = workflow.split("\n  host:\n")
    jobs = before + rest[rest.index("\n  boot:\n"):]
    todo = names | set(re.findall(r"\w+", jobs + suites))
    found = set()
    while todo:
        path = ROOT / "scripts" / f"{todo.pop()}.py"
        if path.stem not in found and path.is_file():
            found.add(path.stem)
            todo |= set(re.findall(r"\w+", path.read_text())) - found
    return found


@cache
def guest_tools():
    """Return each file that goes into the guest tools of the EFI."""
    folder = ROOT / "scripts/linux_app"
    builder = folder / "guest_tools.py"
    names = set(re.findall(r"[\w.]+", builder.read_text()))
    todo = {builder} | {folder / name for name in names | {f"{name}.c" for name in names}}
    found = set()
    while todo:
        path = todo.pop().resolve()
        if path not in found and path.is_file():
            found.add(path)
            source = path.read_text()
            if path.suffix == ".py":
                # Follow local imports at module load without executing the builder.
                for statement in ast.parse(source).body:
                    if isinstance(statement, ast.Import):
                        todo.update(path.with_name(f"{item.name}.py") for item in statement.names)
                    elif isinstance(statement, ast.ImportFrom) and statement.module:
                        todo.add(path.with_name(f"{statement.module}.py"))
            else:
                todo.update(path.parent / name for name in re.findall(r'^\s*#\s*include\s*"([^"]+)"', source, re.M))
    return {str(path.relative_to(ROOT)) for path in found}


def plan(files, draft=False):
    # Check the actual paths before mapping the manual workflow to a document.
    # An empty list also represents a main push or an incomplete GitHub response.
    if files and all(name in ("README.md", "AGENTS.md") or
                     (name.startswith("docs/") and name.endswith(".md")) for name in files):
        return dict.fromkeys(("host", "efi", "boot", "gpu", "builder"), False)
    files = ["README.md" if name == MANUAL else name for name in files]
    used, tools = job_scripts(), guest_tools()

    def guest_only(name):
        # The checkout cannot tell which removed or renamed files went into the previous EFI.
        if name.startswith(("scripts/linux_app/", "scripts/gpu_service/")) and not (ROOT / name).is_file():
            return False
        test = re.fullmatch(r"scripts/((?:test|capture)_\w+)\.py", name)
        # A removed script can no longer show which job used it.
        unused = test and test[1] not in used and (ROOT / name).is_file()
        return name not in tools and (name.startswith(GUEST) or name.endswith(".md") or bool(unused))

    def needs_builder(name):
        # A removed header under gpu_service may have been included by the guest tools.
        if name.startswith("scripts/gpu_service/") and not (ROOT / name).is_file():
            return True
        return name.startswith(BUILDER) or name in tools

    efi = not files or not all(map(guest_only, files))
    return {
        "host": True,
        "efi": efi,
        "boot": efi and not draft,
        "gpu": not files or any(f.startswith(GPU) for f in files),
        "builder": not files or any(map(needs_builder, files)),
    }


def self_test():
    guides = {"host": False, "efi": False, "boot": False, "gpu": False, "builder": False}
    host = {**guides, "host": True}
    kernel = {**host, "efi": True, "boot": True}
    every = {**kernel, "gpu": True, "builder": True}
    cases = [
        ([], every), (["crates/cranos-kernel/src/ui.rs"], kernel), (["scripts/new_folder/x.c"], kernel),
        (["scripts/test_network_boot.py"], kernel), (["scripts/test_task_boot.py"], kernel),
        (["tools/cranos-win-agent/src/main.rs"], kernel), (["scripts/make_usb_image.py"], kernel), (["scripts/test_freeze_build.py"], kernel), (["scripts/linux_guest.py"], kernel),
        (["scripts/test_removed_boot.py"], kernel), (["scripts/test_base_template_boot.py", "scripts/test_old_name.py"], kernel),
        (["scripts/capture_shared_gpu.py", "scripts/test_venus_evidence.py"], host),
        (["scripts/capture_venus_input.py", "scripts/capture_venus_scroll.py"], host),
        (["scripts/capture_removed.py"], kernel),
        (["scripts/capture_shared_gpu.py", "scripts/linux_guest.py"], kernel),
        (["scripts/linux_app/arch_pkg.py", "scripts/test_base_template_boot.py"], {**host, "builder": True}),
        (["scripts/linux_app/build_pkgbuilder.py"], {**host, "builder": True}),
        (["scripts/linux_app/pkgbuilder.sh"], {**host, "builder": True}),
        (["scripts/linux_app/launch.sh"], {**kernel, "builder": True}),
        (["scripts/linux_app/wl_headless.c"], {**kernel, "builder": True}),
        (["scripts/linux_app/open_file_stage.h"], {**kernel, "builder": True}),
        (["scripts/linux_app/guest_tools.py"], {**kernel, "builder": True}),
        (["scripts/linux_app/program_icon.py"], {**kernel, "builder": True}),
        (["scripts/linux_app/removed.h"], {**kernel, "builder": True}),
        (["scripts/linux_app/old.c", "scripts/linux_app/arch_pkg.py"], {**kernel, "builder": True}),
        (["scripts/gpu_service/removed.h"], every),
        (["scripts/gpu_service/display_frame.h"], every),
        (["scripts/linux_app/launch.sh", "crates/cranos-kernel/src/net.rs"], {**kernel, "builder": True}),
        (["scripts/guest_kernel/linux.config"], kernel), (["scripts/guest_kernel/build.py"], kernel),
        (["scripts/guest_kernel/fuse_old_page.patch"], kernel),
        (["scripts/guest_kernel/test_builder.py"], host),
        (["docs/audio.md", "README.md", "AGENTS.md"], guides),
        (["docs/architecture.md", "docs/windows.md"], guides),
        (["docs/example.py"], host), (["crates/cranos-runtime/README.md"], host),
        (["README.md", "scripts/test_venus_evidence.py"], host),
        (["docs/new.md", "crates/cranos-kernel/src/old.rs"], kernel),
        ([MANUAL], host), ([MANUAL, "docs/audio.md"], host),
        ([MANUAL, "crates/cranos-kernel/src/ui.rs"], kernel), ([".github/workflows/cranos.yml"], every),
        (["scripts/gpu_service/build.py"], {**host, "gpu": True}),
    ]
    for files, expected in cases:
        assert plan(files) == expected, (files, plan(files))
    assert plan(["crates/cranos-kernel/src/ui.rs"], draft=True) == {**kernel, "boot": False}


def main():
    self_test()
    files, draft = [], False
    if os.environ["GITHUB_EVENT_NAME"] == "pull_request":
        event = json.loads(Path(os.environ["GITHUB_EVENT_PATH"]).read_text())["pull_request"]
        reply = subprocess.run(
            ["gh", "api", "--paginate", f"repos/{os.environ['GITHUB_REPOSITORY']}/pulls/{event['number']}/files",
             "--jq", ".[] | [.filename, .previous_filename // empty] | @json"],
            check=True, capture_output=True, text=True).stdout
        rows = [json.loads(line) for line in reply.splitlines()]
        # GitHub lists at most 3000 files.
        files = [name for row in rows for name in row] if len(rows) == event["changed_files"] else []
        draft = event["draft"]
    result = plan(files, draft)
    print(result, f"{len(files)} files, draft={draft}")
    with open(os.environ["GITHUB_OUTPUT"], "a") as output:
        output.writelines(f"{key}={str(value).lower()}\n" for key, value in result.items())


if __name__ == "__main__":
    self_test() if sys.argv[1:] == ["--self-test"] else main()
