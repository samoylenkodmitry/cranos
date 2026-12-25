#!/usr/bin/env python3
"""Verify that installing a second application into an existing container shares one home.

Two modes:
  --ui-only
      Fast non-nested KVM boot check for CI `desktop()`:
      - Selecting an unshared folder-home container in App Installer shows the shared-home note
        ("share one session and one home") and leaves Install enabled.
      - Selecting a legacy CRANVOL1 home-volume container blocks Install upfront with a
        home-volume reason, disables the Install button, and rejects POST /apps/install with 400.

  Full mode (--app-kernel + --storage-kernel, nested AMD SVM):
      - Boots CranOS with an unshared installer-built container `pkg_alpha`
        (`pkg_alpha alpha+home=dir:/vol0/cranos/homes/pkg_alpha Alpha`), a legacy home-volume
        container `pkg_legacy`, and a local mock `pkgbuilder.img` that outputs a two-app
        `pkg_alpha.img` (`alpha` + `beta` with `cranos_zygote` and `cran-group-home-v1`).
      - Confirms `pkg_legacy` is rejected with 400 ("home volume").
      - Installs `beta` into `pkg_alpha_alpha` via real `POST /apps/install` + builder VM. The data disk
        answers each read late during the install, and the desktop goes on.
      - Confirms `LINUX.CFG` promotes `pkg_alpha` to `+share=alpha` with `#group-home` so both
        `Alpha` and `Beta` share `/vol0/cranos/homes/pkg_alpha` and one container profile.
      - Launches `Alpha` (writes `$HOME/Downloads/vault.kdbx`), launches `Beta` while `Alpha` is
        still running (same shared guest VM + same `/tmp/home`), verifies `Beta` reads `Alpha`'s
        download and that no second home folder `/vol0/cranos/homes/pkg_alpha_beta` exists.
      - Quits the guest, launches `Beta` new, and verifies it still sees the file.
      - Reboots CranOS from the persisted ESP + data disk and confirms both entries still share
        `share_group == "alpha"` and `home_dir == "/vol0/cranos/homes/pkg_alpha"`.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import sys
import tempfile
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
sys.path.insert(0, str(SCRIPTS))
sys.path.insert(0, str(SCRIPTS / "linux_app"))

from cranos_ctl import CranosClient
from fault_disk import FaultDisk
from make_usb_image import build_image
from test_ext4_boot import build_gpt_ext4_disk
from test_installer_readiness_boot import (
    build_minimal_pkgbuilder_img,
    click_disabled_in_settings,
    open_installer,
    press_in_settings,
    scroll_to_control,
    wait,
    wait_selected,
)
from test_rust_app import Desktop
from test_task_boot import probe

LEGACY_HOME_UUID = "00112233445566778899aabbccddeeff"
ALPHA_HOME = "/vol0/cranos/homes/pkg_alpha"
ALPHA_DOWNLOAD = "downloaded-by-alpha-415\n"

# The disk answers each read this late during the install.
READ_SECONDS = 0.1
# The longest wait for a disk in one pass of the desktop. A full test computer can stop the emulator.
LONGEST_MS = 50

ALPHA_SCRIPT = """#!/bin/bash
set -euo pipefail
mkdir -p "$HOME/Downloads"
printf 'downloaded-by-alpha-415\\n' > "$HOME/Downloads/vault.kdbx"
printf 'alpha\\n' >> "$HOME/launches.log"
exec /usr/bin/xcalc -geometry 540x580+10+60
"""

BETA_SCRIPT = """#!/bin/bash
set -euo pipefail
if [[ -r "$HOME/Downloads/vault.kdbx" ]]; then
    printf 'seen:%s\\n' "$(cat "$HOME/Downloads/vault.kdbx")" > "$HOME/beta_saw.txt"
else
    printf 'MISSING\\n' > "$HOME/beta_saw.txt"
fi
printf 'beta\\n' >> "$HOME/launches.log"
exec /usr/bin/xcalc -geometry 540x580+560+60
"""

MOCK_PKGBUILDER_SCRIPT = """#!/bin/bash
set -euo pipefail
job_file="${CRANOS_OPEN_FILE:?missing CRANOS_OPEN_FILE}"
job_json="$(cat "$job_file")"
job_id="$(printf '%s' "$job_json" | sed -n 's/.*"job_id":\\([0-9][0-9]*\\).*/\\1/p')"
image="$(printf '%s' "$job_json" | sed -n 's/.*"image":"\\([^"]*\\)".*/\\1/p')"
package="$(printf '%s' "$job_json" | sed -n 's/.*"package":"\\([^"]*\\)".*/\\1/p')"
cp /mnt/payload/pkg_alpha.img "/host/pkgout/${image}.img"
printf '{"ok":true,"job_id":%s,"package":"%s","program":"beta","label":"Beta"}\\n' \
    "$job_id" "$package" > /host/pkgout/CRANINST.OK
sync
exit 0
"""


def select_installer_target(d: Desktop, label_substring: str) -> None:
    press_in_settings(d, "installer:target")
    item = wait(
        lambda: next(
            (c for c in d.controls() if label_substring in c["label"] and c["owner"] != "desktop:system"),
            None,
        ),
        lambda: (f"menu choice {label_substring!r} did not appear", d.controls()),
    )
    d.click(d.center(item))


def wait_target(d: Desktop, wanted: str) -> dict:
    def check():
        s = d.get("/apps/install/status")
        return s if s["options"]["target_container"] == wanted else None

    return wait(check, lambda: (f"target_container did not switch to {wanted}", d.get("/apps/install/status")))


def wait_install_done(d: Desktop, pauses: Pauses, timeout: float = 120.0) -> dict:
    def check():
        s = d.get("/apps/install/status")
        pauses.look()
        return s if s["installing"] is None else None

    return wait(check, lambda: ("mock install did not finish", d.get("/apps/install/status")), timeout=timeout)


class Pauses:
    """The longest pass of the desktop, and its longest wait for a disk, since the start of this look."""

    def __init__(self, d: Desktop):
        self.d, self.longest, self.disk = d, 0.0, 0.0
        d.get("/desktop/pause")

    def look(self) -> None:
        pause = self.d.get("/desktop/pause")
        self.longest = max(self.longest, pause["longest_us"] / 1000)
        self.disk = max(self.disk, pause["disk_us"] / 1000)


def cancel_at_start(d: Desktop, client: CranosClient, disk: FaultDisk) -> None:
    """Cancels an install that still reads its images. The first request gets an answer, and no builder starts."""
    before = d.get("/config")
    disk.slow = {"read": READ_SECONDS}
    with ThreadPoolExecutor(1) as pool:
        asked = pool.submit(client.post_json, "/apps/install", {"package": "gamma", "gpu": False, "audio": False})
        job = wait(lambda: d.get("/apps/install/status")["active_install"], "the install did not start")
        code, body = client.post_json("/apps/install/cancel", {"job_id": job["job_id"]})
        started = asked.result()
    disk.slow = {}
    message = "Cancelled install of 'gamma'"
    assert (code, json.loads(body).get("message")) == (200, message), (code, body, job)
    assert (started[0], json.loads(started[1]).get("error")) == (400, message), started
    status = d.get("/apps/install/status")
    assert status["installing"] is None and status["status"] == message, status
    assert d.get("/config")["catalog"] == before["catalog"]
    print("PASS a cancel ends an install that still reads its images", flush=True)


def exercise_ui_only(port: int) -> None:
    client = CranosClient("127.0.0.1", port)
    d = Desktop(client, None)

    open_installer(d)
    press_in_settings(d, "installer:get:keepassxc")
    wait_selected(d, "keepassxc")

    # Selecting an unshared folder-home container promises one shared session and home.
    select_installer_target(d, "Alpha Container")
    st = wait_target(d, "pkg_alpha_alpha")
    assert st["install_block_reason"] is None, st
    note = wait(
        lambda: next(
            (c["label"] for c in d.controls() if "share one session and one home" in c["label"]),
            None,
        ),
        lambda: ("expected shared-home target_note in UI", [c["label"] for c in d.controls()]),
    )
    assert "pkg_alpha.img" in note, note
    install_btn = scroll_to_control(d, "installer:install")
    assert install_btn["enabled"] is True, install_btn

    # Selecting a legacy CRANVOL1 home-volume container blocks upfront and rejects HTTP install.
    select_installer_target(d, "Legacy Container")
    st = wait_target(d, "pkg_legacy_legacy")
    reason = st["install_block_reason"] or ""
    assert "home volume" in reason, st
    click_disabled_in_settings(d, "installer:install")

    code, body = client.post_json(
        "/apps/install",
        {"package": "keepassxc", "target_container": "pkg_legacy_legacy", "gpu": False, "audio": False},
    )
    assert code == 400, (code, body)
    assert "home volume" in json.loads(body).get("error", ""), body
    print("PASS ui-only: shared-home note on unshared folder container, legacy volume blocked", flush=True)


def run_ui_only(efi: Path) -> None:
    with tempfile.TemporaryDirectory(prefix="cranos-shared-home-ui-") as directory:
        tmp = Path(directory)
        pkgbuilder_img = tmp / "pkgbuilder.img"
        build_minimal_pkgbuilder_img(pkgbuilder_img, ("cran-install-names-v1", "cran-install-list-v1"))
        disk = tmp / "data.img"
        build_gpt_ext4_disk(str(pkgbuilder_img), str(disk), str(tmp / "stage"))
        cfg = tmp / "LINUX.CFG"
        cfg.write_text(
            f"pkg_alpha alpha+home=dir:{ALPHA_HOME} Alpha\n"
            f"pkg_legacy legacy+home={LEGACY_HOME_UUID} Legacy\n",
            encoding="utf-8",
        )
        esp = tmp / "esp.img"
        build_image(
            str(efi),
            str(esp),
            None,
            extra_esp_files=[("LINUX.CFG", str(cfg))],
            net_cfg="ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3",
        )
        probe(tmp, esp, model_disk=disk, exercise=exercise_ui_only)


def build_app_image(out_img: Path, include_beta: bool, change=lambda img, temp: None) -> None:
    """`change` can put other programs into the image."""
    import build as linux_build

    out_img.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="cranos-sh-app-", dir=out_img.parent) as td:
        temp = Path(td)
        tree = temp / "tree"
        img = linux_build.Image(tree)
        img.base(temp)
        img.calculator()
        vfs_bin = temp / "vfs_ro"
        subprocess.run(
            ["cc", "-O2", "-Wall", "-Wextra", "-Werror", str(SCRIPTS / "linux_app/vfs_ro.c"), "-o", str(vfs_bin)],
            check=True,
        )
        img.binary(vfs_bin, "vfs_ro")
        for cmd in ("cat", "mkdir", "printf"):
            src = Path(f"/usr/bin/{cmd}")
            if src.exists():
                img.binary(str(src))
        img.write("etc/cran-vfs-ro-v1", "1\n")
        img.write("etc/cran-vfs-daemon-v1", "1\n")
        img.write("cran-packages-v1", "alpha\n" + ("beta\n" if include_beta else ""))

        (tree / "apps/alpha.sh").write_text(ALPHA_SCRIPT, encoding="utf-8")
        (tree / "apps/alpha.sh").chmod(0o755)
        shutil.copyfile(tree / "apps/calc.x11", tree / "apps/alpha.x11")

        if include_beta:
            (tree / "apps/beta.sh").write_text(BETA_SCRIPT, encoding="utf-8")
            (tree / "apps/beta.sh").chmod(0o755)
            shutil.copyfile(tree / "apps/calc.x11", tree / "apps/beta.x11")
        change(img, temp)

        files = sum(p.stat().st_size for p in tree.rglob("*") if p.is_file())
        size = files + max(32 << 20, files // 4)
        size = (size + (1 << 20) - 1) // (1 << 20) * (1 << 20)
        with out_img.open("xb") as f:
            f.truncate(size)
        subprocess.run(["mkfs.ext4", "-q", "-F", "-d", str(tree), str(out_img)], check=True)


def build_mock_pkgbuilder_image(out_img: Path, payload_img: Path) -> None:
    import build as linux_build

    out_img.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="cranos-sh-builder-", dir=out_img.parent) as td:
        temp = Path(td)
        tree = temp / "tree"
        img = linux_build.Image(tree)
        img.base(temp)
        for src_name, bin_name in (("vfs_ro.c", "vfs_ro"), ("net.c", "net")):
            dst = temp / bin_name
            subprocess.run(
                ["cc", "-O2", "-Wall", "-Wextra", "-Werror", str(SCRIPTS / "linux_app" / src_name), "-o", str(dst)],
                check=True,
            )
            img.binary(dst, bin_name)
        for cmd in ("cat", "cp", "sed", "sync"):
            img.binary(f"/usr/bin/{cmd}")
        img.write("etc/cran-vfs-ro-v1", "1\n")
        img.write("etc/cran-vfs-daemon-v1", "1\n")
        img.write("cran-install-names-v1", "1\n")
        img.write("cran-install-list-v1", "1\n")
        (tree / "payload").mkdir(parents=True, exist_ok=True)
        shutil.copyfile(payload_img, tree / "payload/pkg_alpha.img")
        (tree / "apps").mkdir(parents=True, exist_ok=True)
        (tree / "apps/pkgbuilder.sh").write_text(MOCK_PKGBUILDER_SCRIPT, encoding="utf-8")
        (tree / "apps/pkgbuilder.sh").chmod(0o755)

        files = sum(p.stat().st_size for p in tree.rglob("*") if p.is_file())
        size = files + max(32 << 20, files // 4)
        size = (size + (1 << 20) - 1) // (1 << 20) * (1 << 20)
        with out_img.open("xb") as f:
            f.truncate(size)
        subprocess.run(["mkfs.ext4", "-q", "-F", "-d", str(tree), str(out_img)], check=True)


def run_full(efi: Path, app_kernel: Path, storage_kernel: Path, capture: Path | None) -> None:
    from test_pooled_vfs_boot import (
        NET_CFG,
        build_data_disk,
        build_initrd,
        build_storage_initrd,
        live_bytes,
        start_entry,
        start_qemu,
        vfs,
        wait_app_released,
        wait_present,
        wait_storage_ready,
    )

    if capture is not None:
        capture.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(prefix="cranos-shared-home-full-") as directory:
        tmp = Path(directory)
        build_initrd(tmp / "CRANOSBL.CPO")
        build_storage_initrd(tmp / "STORAGE.CPO")
        pkg_v1 = tmp / "pkg_alpha_v1.img"
        pkg_v2 = tmp / "pkg_alpha_v2.img"
        pkgbuilder = tmp / "pkgbuilder.img"
        build_app_image(pkg_v1, include_beta=False)
        build_app_image(pkg_v2, include_beta=True)
        build_mock_pkgbuilder_image(pkgbuilder, pkg_v2)

        # Put pkg_alpha.img inside /cranos/images/ (installer-built image in storage-service).
        # build_data_disk adds >= 128 MiB of free ext4 space, plenty for publishing pkg_alpha.img.
        extra = tmp / "extra"
        (extra / "cranos/images").mkdir(parents=True)
        shutil.copyfile(pkg_v1, extra / "cranos/images/pkg_alpha.img")

        (tmp / "LINUX.CFG").write_text(
            f"pkg_alpha alpha+home=dir:{ALPHA_HOME} Alpha\n"
            f"pkg_legacy legacy+home={LEGACY_HOME_UUID} Legacy\n",
            encoding="utf-8",
        )
        esp = tmp / "esp.img"
        build_image(
            str(efi),
            str(esp),
            None,
            net_cfg=NET_CFG,
            extra_esp_files=[
                (name, str(tmp / name)) for name in ("LINUX.CFG", "CRANOSBL.CPO", "STORAGE.CPO")
            ],
        )
        data_disk = tmp / "data.img"
        build_data_disk(pkgbuilder, data_disk, tmp / "root", app_kernel, storage_kernel, extra=extra)

        def read_text(d: Desktop, path: str) -> str | None:
            reply = vfs(d, "read", path)
            return reply["text"] if reply.get("ok") else None

        # --- Boot 1: install beta into unshared pkg_alpha, run both, verify one shared home ---
        disk = FaultDisk(data_disk, tmp / "disk")
        proc, port, log = start_qemu(tmp, esp, disk.uri, cpus=6, memory_mib=14336)
        try:
            client = CranosClient("127.0.0.1", port)
            d = Desktop(client, capture or tmp)
            wait_storage_ready(d)

            cfg_before = d.get("/config")
            cat_before = {e["program"]: e for e in cfg_before["catalog"]}
            assert cat_before["alpha"]["share_group"] is None, cat_before["alpha"]
            assert cat_before["alpha"]["home_dir"] == ALPHA_HOME, cat_before["alpha"]

            # Negative control: legacy CRANVOL1 container must be rejected.
            code, body = client.post_json(
                "/apps/install",
                {"package": "beta", "target_container": "pkg_legacy_legacy", "gpu": False, "audio": False},
            )
            assert code == 400 and "home volume" in json.loads(body).get("error", ""), (code, body)

            # Real install of beta into unshared pkg_alpha container.
            pauses, reads, began = Pauses(d), disk.count["read"], time.monotonic()
            disk.slow = {"read": READ_SECONDS}
            code, body = client.post_json(
                "/apps/install",
                {"package": "beta", "target_container": "pkg_alpha_alpha", "gpu": False, "audio": False},
            )
            assert code == 200, (code, body)
            st = wait_install_done(d, pauses, timeout=400.0)
            pauses.look()
            disk.slow = {}
            assert st["error"] is None and st["status"].startswith("Installed"), st
            print(f"PASS install into unshared container: {st['status']}", flush=True)
            print(f"  the install took {time.monotonic() - began:.0f} s with {disk.count['read'] - reads} slow reads. The "
                  f"longest wait for the disk was {pauses.disk:.1f} ms, the longest pass {pauses.longest:.1f} ms", flush=True)
            assert pauses.disk < LONGEST_MS, pauses.disk
            print("PASS the desktop went on during an install from a slow disk", flush=True)

            # Verify catalog promotion and single shared profile.
            cfg_after = d.get("/config")
            cat_after = {e["program"]: e for e in cfg_after["catalog"]}
            assert "alpha" in cat_after and "beta" in cat_after, cat_after
            assert cat_after["alpha"]["share_group"] == "alpha", cat_after["alpha"]
            assert cat_after["beta"]["share_group"] == "alpha", cat_after["beta"]
            assert cat_after["alpha"]["home_dir"] == ALPHA_HOME, cat_after["alpha"]
            assert cat_after["beta"]["home_dir"] == ALPHA_HOME, cat_after["beta"]

            apps_view = d.get("/apps")
            alpha_profiles = [p for p in apps_view["profiles"] if p["image"] == "pkg_alpha"]
            assert len(alpha_profiles) == 1 and alpha_profiles[0]["shared"] is True, alpha_profiles

            cancel_at_start(d, client, disk)

            alpha_idx = cat_after["alpha"]["index"]
            beta_idx = cat_after["beta"]["index"]
            # Sample baseline after mock pkgbuilder exits so storage-service page-cache growth from
            # copying pkg_alpha.img is not mistaken for an unreleased app VM.
            idle = live_bytes(d)

            # Launch Alpha -> writes $HOME/Downloads/vault.kdbx.
            surface = start_entry(d, alpha_idx, saved=True)
            wait_present(d, surface, max_rtt_ms=5000)
            got_dl = wait(
                lambda: read_text(d, f"{ALPHA_HOME}/Downloads/vault.kdbx"),
                "Alpha did not write Downloads/vault.kdbx",
                timeout=30.0,
            )
            assert got_dl == ALPHA_DOWNLOAD, repr(got_dl)

            # Launch Beta while Alpha is running -> must join same guest (same surface) and read Alpha's download!
            d.post("/vr/desktop/grant", {})
            try:
                reply = d.post(
                    "/vr/menu/request",
                    {"action": "run", "id": "cranos.open", "subject": f"linux:{beta_idx}"},
                )
                assert reply.get("notice") == "Starting Beta (Saved)", reply
            finally:
                d.post("/vr/desktop/revoke", {})
            got_beta = wait(
                lambda: read_text(d, f"{ALPHA_HOME}/beta_saw.txt"),
                "Beta did not see Alpha's download in shared home",
                timeout=30.0,
            )
            assert got_beta == f"seen:{ALPHA_DOWNLOAD}", repr(got_beta)
            # Confirm Beta ran inside Alpha's existing shared guest rather than spawning a second session.
            sessions = d.get("/vm/window").get("sessions", [])
            assert [s["surface_id"] for s in sessions] == [surface], sessions

            # Confirm NO second home folder was created for beta.
            homes_dir = vfs(d, "readdir", "/vol0/cranos/homes")
            assert homes_dir.get("ok"), homes_dir
            home_names = sorted(e["name"] for e in homes_dir["entries"] if e["name"] not in (".", ".."))
            assert home_names == ["pkg_alpha"], home_names
            print(f"PASS concurrent launch shared one home: homes={home_names}, beta_saw={got_beta.strip()!r}", flush=True)

            # Quit the shared guest and verify Beta still reads Alpha's download on a fresh launch.
            d.post("/desktop", {"action": "quit", "app": "guest", "surface_id": surface})
            wait_app_released(d, idle)
            assert vfs(d, "unlink", f"{ALPHA_HOME}/beta_saw.txt").get("ok")
            surface2 = start_entry(d, beta_idx, saved=True)
            wait_present(d, surface2, max_rtt_ms=5000)
            got_beta2 = wait(
                lambda: read_text(d, f"{ALPHA_HOME}/beta_saw.txt"),
                "Beta after restart did not see Alpha's download",
                timeout=30.0,
            )
            assert got_beta2 == f"seen:{ALPHA_DOWNLOAD}", repr(got_beta2)
            d.post("/desktop", {"action": "quit", "app": "guest", "surface_id": surface2})
            wait_app_released(d, idle)
            print("PASS a new start after Quit still sees shared home", flush=True)
        finally:
            if capture is not None:
                shutil.copyfile(log, capture / "boot1-serial.log")
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
            disk.close()

        # --- Boot 2: cold reboot from persisted ESP LINUX.CFG (#group-home round-trip) ---
        proc2, port2, log2 = start_qemu(tmp, esp, data_disk, cpus=2, memory_mib=4096)
        try:
            d2 = Desktop(CranosClient("127.0.0.1", port2), capture or tmp)
            cfg_reboot = d2.get("/config")
            cat_reboot = {e["program"]: e for e in cfg_reboot["catalog"]}
            assert "alpha" in cat_reboot and "beta" in cat_reboot, cat_reboot
            assert cat_reboot["alpha"]["share_group"] == "alpha", cat_reboot["alpha"]
            assert cat_reboot["beta"]["share_group"] == "alpha", cat_reboot["beta"]
            assert cat_reboot["alpha"]["home_dir"] == ALPHA_HOME, cat_reboot["alpha"]
            assert cat_reboot["beta"]["home_dir"] == ALPHA_HOME, cat_reboot["beta"]
            print("PASS cold reboot preserved promoted #group-home catalog", flush=True)
        finally:
            if capture is not None:
                shutil.copyfile(log2, capture / "boot2-serial.log")
            proc2.terminate()
            try:
                proc2.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc2.kill()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--efi", type=Path, required=True)
    parser.add_argument("--ui-only", action="store_true", help="fast non-nested CI boot check")
    parser.add_argument("--app-kernel", type=Path)
    parser.add_argument("--storage-kernel", type=Path)
    parser.add_argument("--capture", type=Path)
    args = parser.parse_args()

    if args.ui_only:
        run_ui_only(args.efi)
    else:
        if not args.app_kernel or not args.storage_kernel:
            parser.error("full mode requires --app-kernel and --storage-kernel (or pass --ui-only)")
        run_full(args.efi, args.app_kernel, args.storage_kernel, args.capture)
    print("SHARED_CONTAINER_HOME_PASS", flush=True)


if __name__ == "__main__":
    main()
