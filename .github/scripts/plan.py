#!/usr/bin/env python3
"""Choose the CI jobs of a pull request from its changed files.

The kernel, the applications and the boot tests do not read the folders in GUEST.
An unknown file selects every job. A push to main always runs every job.
"""
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
GUEST = ("docs/", "scripts/gpu_service/", "scripts/guest_kernel/", "scripts/guest_windows/",
         "scripts/linux_app/", "scripts/storage_service/", "scripts/venus_test/", "tools/cranos-win-agent/")
GPU = ("scripts/gpu_service/", "scripts/venus_test/", ".github/")


def job_scripts():
    """Return each script that the other jobs run or name, also through other scripts."""
    workflow = (ROOT / ".github/workflows/cranos.yml").read_text()
    suites = (ROOT / ".github/scripts/kvm-boot-tests.sh").read_text()
    names = {f"test_{name}_boot" for name in re.findall(r"^\s*(?:boot|timed) (\w+)", suites, re.M)}
    # The host job runs for every change.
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


def plan(files, draft=False):
    used = job_scripts()

    def guest_only(name):
        test = re.fullmatch(r"scripts/(test_\w+)\.py", name)
        # A removed script can no longer show which job used it.
        unused = test and test[1] not in used and (ROOT / name).is_file()
        return name.startswith(GUEST) or name.endswith(".md") or bool(unused)

    efi = not files or not all(map(guest_only, files))
    return {"efi": efi, "boot": efi and not draft, "gpu": not files or any(f.startswith(GPU) for f in files)}


def self_test():
    every = {"efi": True, "boot": True, "gpu": True}
    kernel = {"efi": True, "boot": True, "gpu": False}
    host = {"efi": False, "boot": False, "gpu": False}
    cases = [
        ([], every), (["crates/cranos-kernel/src/ui.rs"], kernel), (["scripts/new_folder/x.c"], kernel),
        (["scripts/test_network_boot.py"], kernel), (["scripts/test_task_boot.py"], kernel),
        (["scripts/make_usb_image.py"], kernel), (["scripts/test_freeze_build.py"], kernel), (["scripts/linux_guest.py"], kernel),
        (["scripts/test_removed_boot.py"], kernel), (["scripts/test_base_template_boot.py", "scripts/test_old_name.py"], kernel),
        (["scripts/linux_app/cranos_init.c", "scripts/test_base_template_boot.py"], host),
        (["scripts/linux_app/launch.sh", "crates/cranos-kernel/src/net.rs"], kernel),
        (["docs/audio.md", "README.md"], host), ([".github/workflows/cranos.yml"], every),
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
