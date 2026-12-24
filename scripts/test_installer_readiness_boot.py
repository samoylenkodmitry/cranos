#!/usr/bin/env python3
"""Verify App Installer upfront builder readiness, auto-discovery, capability gating, and cancel API.

Boot 1: Stale LINUX.CFG referencing pkgbuilder with no pkgbuilder.img on disk.
  - Verifies builder_available=false (catalog_missing_disk), upfront notice without internal vol0:,
    "Check Again" button visible, Install button disabled for a selected package, POST /apps/install -> 400,
    POST /apps/install/cancel -> 409, POST /apps/install/rescan -> 200.

Boot 2: No LINUX.CFG, GPT ext4 disk containing /cranos/pkgbuilder.img with names+list markers only
  (no AUR marker, no Venus driver).
  - Verifies auto-discovery (builder_available=true, auto_discovered=true, names=true, list=true,
    aur=false, venus=false, builder_notice=null), Official package (firefox) unblocked, AUR package
    (keepassxc-git) blocked upfront with an AUR reason and disabled Install button.

Boot 3: A builder with the AUR marker and a container with two programs.
  - An AUR package starts with a new container, also after a choice for another package. It joins the
    container only after a question with the names of both programs. "Use a New Container" takes the
    choice back.
"""
import argparse
import json
from pathlib import Path
import shutil
import subprocess
import tempfile
import time

from cranos_ctl import CranosClient
from make_usb_image import build_image
from test_ext4_boot import build_gpt_ext4_disk
from test_rust_app import Desktop
from test_task_boot import probe


def wait(check, message, timeout=20.0):
    end = time.monotonic() + timeout
    while not (value := check()):
        assert time.monotonic() < end, message() if callable(message) else message
        time.sleep(0.1)
    return value


def wait_selected(d: Desktop, pkg: str) -> dict:
    def check():
        s = d.get("/apps/install/status")
        return s if s.get("selected_pkg") == pkg else None

    return wait(check, lambda: (f"{pkg} not selected", d.get("/apps/install/status")))


def open_installer(d: Desktop):
    d.post("/desktop", {"action": "open", "app": "triage"})
    wait(lambda: d.controls(tag="settings:installer"), "settings sidebar did not appear")
    d.press(tag="settings:installer")
    wait(lambda: d.controls(tag="installer:query"), "installer page did not open")


def scroll_to_control(d: Desktop, tag: str) -> dict:
    def seen():
        return next(
            (c for c in d.controls(tag=tag) if c["reachable"] and c["h"] >= 14),
            None,
        )

    row = d.control(tag="settings:general")
    at = {"type": "mouse", "action": "wheel", "x": round(row["x"] + row["w"] + 100), "y": round(row["y"] + 200)}
    for delta in (12, 12) + (-2,) * 30:
        if seen() is not None:
            break
        d.post("/input", dict(at, delta=delta))
        time.sleep(0.15)
    prev = None
    ctrl = seen()
    while ctrl is not None and prev != (ctrl["x"], ctrl["y"]):
        prev = (ctrl["x"], ctrl["y"])
        time.sleep(0.1)
        ctrl = seen()
    assert ctrl is not None, f"control {tag!r} never became reachable"
    return ctrl


def press_in_settings(d: Desktop, tag: str):
    scroll_to_control(d, tag)
    d.press(tag=tag)


def click_disabled_in_settings(d: Desktop, tag: str) -> dict:
    ctrl = scroll_to_control(d, tag)
    assert ctrl["enabled"] is False, ctrl
    d.click(d.center(ctrl))
    return ctrl


def build_minimal_pkgbuilder_img(path: Path, markers: tuple[str, ...]) -> None:
    stage = path.parent / "pkgbuilder-root"
    if stage.exists():
        shutil.rmtree(stage)
    stage.mkdir(parents=True)
    for marker in markers:
        (stage / marker).write_text("1\n", encoding="utf-8")
    subprocess.check_call(["truncate", "-s", "4M", str(path)])
    subprocess.check_call(["mkfs.ext4", "-q", "-F", "-m", "0", "-d", str(stage), str(path)])


def exercise_stale_catalog(port: int):
    client = CranosClient("127.0.0.1", port)
    d = Desktop(client, None)

    st = d.get("/apps/install/status")
    assert st["builder_available"] is False, st
    assert st["builder_capabilities"]["presence"] == "catalog_missing_disk", st
    gone = "The file of App Installer is no longer on the disk."
    assert st["builder_notice"] == gone, st

    open_installer(d)
    rescan = d.control(tag="installer:rescan")
    assert rescan["enabled"] is True, rescan
    # The page names the file only behind "Details".
    def labels():
        return " ".join(c["label"] for c in d.controls(owner="desktop:system"))

    assert "pkgbuilder.img" not in labels(), labels()
    press_in_settings(d, "installer:details")
    end = time.monotonic() + 10
    while "LINUX.CFG names" not in labels():
        assert time.monotonic() < end, labels()
        time.sleep(0.1)
    assert "vol0:" not in labels(), labels()
    press_in_settings(d, "installer:details")

    press_in_settings(d, "installer:get:firefox")
    st = wait_selected(d, "firefox")
    assert st["install_block_reason"] == gone, st

    # Disabled Install button must ignore direct pointer clicks without firing a toast.
    click_disabled_in_settings(d, "installer:install")
    time.sleep(0.3)
    st_after = d.get("/apps/install/status")
    assert st_after["installing"] is None and st_after["error"] is None, st_after
    toast_labels = [c["label"] for c in d.controls() if gone in c["label"] and c["owner"] != "desktop:system"]
    assert not toast_labels, toast_labels

    code, body = client.post_json("/apps/install", {"package": "firefox"})
    assert code == 400, (code, body)
    err = json.loads(body).get("error", "")
    # A program that uses the API gets the name of the file.
    assert "pkgbuilder.img was not found" in err, body

    # Missing, malformed, or zero job_id must be rejected with 400 (never wildcard).
    for bad in ({}, {"job_id": 0}, {"job_id": "not-a-number"}, {"job_id": ""}):
        code, body = client.post_json("/apps/install/cancel", bad)
        assert code == 400, (bad, code, body)
        assert json.loads(body)["ok"] is False, (bad, body)

    # Valid non-zero job_id (integer or full-u64 decimal string) with no active install returns 409.
    for good in ({"job_id": 999}, {"job_id": "18446744073709551615"}):
        code, body = client.post_json("/apps/install/cancel", good)
        assert code == 409, (good, code, body)
        assert json.loads(body)["ok"] is False, (good, body)

    code, body = client.post_json("/apps/install/rescan", {})
    assert code == 200, (code, body)
    assert json.loads(body)["builder_available"] is False, body
    print("PASS stale-catalog boot: upfront notice, disabled Install, 400 install, 409 cancel", flush=True)


def exercise_autodiscovered_no_aur(port: int):
    client = CranosClient("127.0.0.1", port)
    d = Desktop(client, None)

    st = d.get("/apps/install/status")
    caps = st["builder_capabilities"]
    assert st["builder_available"] is True, st
    assert caps["presence"] == "ready", st
    assert caps["auto_discovered"] is True, st
    assert caps["names"] is True and caps["list"] is True, st
    assert caps["aur"] is False and caps["venus"] is False, st
    assert st["builder_notice"] is None, st

    open_installer(d)
    assert not d.controls(tag="installer:rescan"), "the notice about the file stays when the page is ready"

    # Official package is unblocked and Install button is enabled.
    press_in_settings(d, "installer:get:firefox")
    st = wait_selected(d, "firefox")
    assert st["install_block_reason"] is None, st
    install_btn = wait(
        lambda: [c for c in d.controls(tag="installer:install") if c["enabled"]],
        lambda: ("install button stayed disabled for official firefox", d.controls(tag="installer:install")),
    )[0]
    assert install_btn["enabled"] is True, install_btn

    # AUR package is blocked upfront because this builder lacks cran-install-aur-v1.
    press_in_settings(d, "installer:get:keepassxc-git")
    st = wait_selected(d, "keepassxc-git")
    reason = st["install_block_reason"] or ""
    assert "AUR" in reason, st
    install_btn = wait(
        lambda: [c for c in d.controls(tag="installer:install") if not c["enabled"]],
        lambda: ("install button stayed enabled for blocked AUR package", d.controls(tag="installer:install")),
    )[0]
    assert install_btn["enabled"] is False, install_btn

    # Disabled Install button must ignore direct pointer clicks for the blocked AUR package.
    click_disabled_in_settings(d, "installer:install")
    time.sleep(0.3)
    st_after = d.get("/apps/install/status")
    assert st_after["installing"] is None and st_after["error"] is None, st_after

    code, body = client.post_json("/apps/install/cancel", {"job_id": 999})
    assert code == 409, (code, body)
    print("PASS auto-discovered builder boot: capabilities probed, Official unblocked, AUR blocked", flush=True)


def choose_container(d: Desktop, name: str):
    press_in_settings(d, "installer:target")
    rows = wait(lambda: [c for c in d.controls(clickable=True) if c["tag"].startswith("choice:")], "no list of containers")
    found = [c for c in rows if c["label"] == name]
    assert len(found) == 1, (name, [c["label"] for c in rows])
    d.click(d.center(found[0]))
    wait(lambda: name in d.control(tag="installer:target")["label"], f"{name} was not chosen")


def exercise_container_choice(port: int):
    d = Desktop(CranosClient("127.0.0.1", port), None)

    def status():
        return d.get("/apps/install/status")

    def target():
        return status()["options"]["target_container"]

    open_installer(d)
    press_in_settings(d, "installer:get:vlc")
    wait_selected(d, "vlc")
    choose_container(d, "Firefox Container")
    container = target()
    assert container, status()
    press_in_settings(d, "installer:get:gimp")
    wait_selected(d, "gimp")
    assert target() == container, "an Arch package lost the choice"

    # The author of an AUR package can change each program of the image.
    press_in_settings(d, "installer:get:keepassxc-git")
    wait_selected(d, "keepassxc-git")
    assert target() is None, "an AUR package keeps the container of the package before"
    assert "New container" in d.control(tag="installer:target")["label"]

    def ask():
        choose_container(d, "Firefox Container")
        press_in_settings(d, "installer:install")
        wait(lambda: status()["options"]["asks_target"], "no question")
        text = "keepassxc-git from the AUR can change Firefox and KeePassXC. Install into Firefox Container?"
        wait(lambda: d.controls(label=text), lambda: ("no text", [c["label"] for c in d.controls()]))
        assert status()["installing"] is None and not d.controls(tag="installer:install"), status()

    ask()
    press_in_settings(d, "installer:new")
    wait(lambda: d.controls(tag="installer:install"), "the question stays")
    assert target() is None and not status()["options"]["asks_target"], status()

    # The install waits for the storage service without a second click. This computer has no files of the
    # service, so the wait ends with a reason, and the choice of the container ends with it.
    ask()
    press_in_settings(d, "installer:into")
    error = wait(lambda: status()["error"], lambda: ("the install gives no result", status()))
    assert error == "Cannot install 'keepassxc-git': the storage service did not start.", error
    assert status()["installing"] is None and not status()["options"]["asks_target"], status()
    assert target() is None, "the choice stays after a failed install"
    print("PASS container choice: new for the AUR, question, both answers, end of the wait for the service", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--efi", type=Path, required=True)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="cranos-inst-ready-") as directory:
        tmp = Path(directory)

        # Boot 1: stale LINUX.CFG referencing missing pkgbuilder.img.
        b1 = tmp / "stale"
        b1.mkdir()
        cfg = b1 / "LINUX.CFG"
        cfg.write_text("pkgbuilder pkgbuilder+web+ram=8192+vcpus=4 Arch Package Builder\n", encoding="utf-8")
        esp1 = b1 / "esp.img"
        build_image(
            str(args.efi),
            str(esp1),
            None,
            extra_esp_files=[("LINUX.CFG", str(cfg))],
            net_cfg="ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3",
        )
        probe(b1, esp1, exercise=exercise_stale_catalog)

        # Boot 2: auto-discovered pkgbuilder.img on ext4 data disk without LINUX.CFG (names+list only).
        b2 = tmp / "ready"
        b2.mkdir()
        pkgbuilder_img = b2 / "pkgbuilder.img"
        build_minimal_pkgbuilder_img(pkgbuilder_img, ("cran-install-names-v1", "cran-install-list-v1"))
        disk2 = b2 / "data.img"
        build_gpt_ext4_disk(str(pkgbuilder_img), str(disk2), str(b2 / "stage"))
        esp2 = b2 / "esp.img"
        build_image(
            str(args.efi),
            str(esp2),
            None,
            net_cfg="ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3",
        )
        probe(b2, esp2, model_disk=disk2, exercise=exercise_autodiscovered_no_aur)

        # Boot 3: two programs of one image. The image itself is not needed before an install.
        b3 = tmp / "choice"
        b3.mkdir()
        pkgbuilder_img = b3 / "pkgbuilder.img"
        build_minimal_pkgbuilder_img(
            pkgbuilder_img, ("cran-install-names-v1", "cran-install-list-v1", "cran-install-aur-v1"))
        disk3 = b3 / "data.img"
        build_gpt_ext4_disk(str(pkgbuilder_img), str(disk3), str(b3 / "stage"))
        cfg = b3 / "LINUX.CFG"
        cfg.write_text(
            "pkgbuilder pkgbuilder+web+ram=8192+vcpus=4 Arch Package Builder\n"
            "pkg_firefox firefox Firefox\n"
            "pkg_firefox keepassxc KeePassXC\n",
            encoding="utf-8",
        )
        esp3 = b3 / "esp.img"
        build_image(
            str(args.efi),
            str(esp3),
            None,
            extra_esp_files=[("LINUX.CFG", str(cfg))],
            net_cfg="ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3",
        )
        probe(b3, esp3, model_disk=disk3, exercise=exercise_container_choice)

    print("INSTALLER_READINESS_PASS", flush=True)


if __name__ == "__main__":
    main()
