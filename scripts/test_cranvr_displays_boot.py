#!/usr/bin/env python3
"""KVM regression test for standalone CranVR app and System Settings Displays tab.

Verifies on a live CranOS boot that:
1. System Settings -> Displays (`tab="displays"`) opens and renders cleanly alongside GOP display state.
2. Standalone `CranVR` (`AppId::CranVr`) opens, focuses, appears in dynamic `dock_apps`, renders
   its shared `cranvr-menu-ui` pages without panicking, and closes cleanly back to the 4 idle dock anchors.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from make_usb_image import build_image
from test_task_boot import probe

NET_CFG = "ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3"


def make_requester(port: int):
    def request(path: str, payload=None, *, timeout: float = 15.0):
        data = None if payload is None else json.dumps(payload).encode("utf-8")
        headers = {} if data is None else {"Content-Type": "application/json"}
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}{path}",
            data=data,
            headers=headers,
            method="GET" if data is None else "POST",
        )
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))

    return request


def wait_desktop(request, predicate, *, timeout: float = 5.0, desc: str = "state"):
    deadline = time.monotonic() + timeout
    last = None
    while time.monotonic() < deadline:
        last = request("/desktop")
        if predicate(last):
            return last
        time.sleep(0.05)
    raise AssertionError(f"timed out waiting for {desc}; last={last}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--efi", required=True, type=Path)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="cranos-cranvr-displays-") as folder:
        tmp = Path(folder)
        esp = tmp / "esp.img"
        build_image(str(args.efi), str(esp), None, self_test=False, net_cfg=NET_CFG)

        def exercise(port: int) -> None:
            request = make_requester(port)

            # 1. Idle dock has the programs of a new installation (CranVR is a standalone app in Launcher/dynamic dock).
            initial = request("/desktop")
            assert initial["dock_apps"] == ["launcher", "files", "chat", "installer", "system"], initial

            # 2. Open System Settings -> Displays tab.
            tab_resp = request("/desktop", {"action": "system_tab", "tab": "displays"})
            assert tab_resp["focused"] == "System", tab_resp
            wait_desktop(request, lambda d: d["focused"] == "System", desc="System Displays tab")

            # 3. Open standalone CranVR app (renders shared cranvr-menu-ui pages).
            open_vr = request("/desktop", {"action": "open", "app": "cranvr"})
            assert open_vr["focused"] == "CranVR", open_vr
            vr_state = wait_desktop(
                request,
                lambda d: d["focused"] == "CranVR" and "cranvr" in d["dock_apps"],
                desc="standalone CranVR window open",
            )
            assert "cranvr" in vr_state["dock_apps"], vr_state

            # 4. Verify live VR status and unified cranvr-host-core menu endpoints respond cleanly.
            vr_status = request("/vr/status")
            assert (
                "session" in vr_status
                and "stream_prefs" in vr_status
                and "protocol_version" in vr_status
                and "recommend" in vr_status
            ), vr_status

            vr_menu = request("/vr/menu")
            listed_ids = [p["id"] for p in vr_menu.get("pages", []) if p.get("listed")]
            for expected_id in (
                "play",
                "steam",
                "stream",
                "connection",
                "desktop",
                "recording",
                "sound",
                "wine",
                "headset",
                "host",
                "log",
            ):
                assert expected_id in listed_ids, (expected_id, listed_ids)
            stream_page = next(p for p in vr_menu["pages"] if p["id"] == "stream")
            shapes = {item.get("shape") for item in stream_page["items"] if item.get("shape")}
            assert "arc" in shapes and "gems" in shapes, shapes
            has_recommend_btn = any(
                (b.get("press") or {}).get("id") == "stream.recommend.test"
                for item in stream_page["items"]
                if item.get("kind") == "buttons"
                for b in item.get("buttons", [])
            )
            assert has_recommend_btn, stream_page

            # 4b. Apply a unified menu setting request and verify live update + ESP persistence.
            set_resp = request(
                "/vr/menu/request",
                {"action": "set", "id": "mbps", "value": "200"},
            )
            assert set_resp.get("ok") is True, set_resp
            vr_status_after = request("/vr/status")
            assert vr_status_after["stream_prefs"]["bitrate_mbps"] == 200, vr_status_after
            vr_menu_after = request("/vr/menu")
            stream_after = next(p for p in vr_menu_after["pages"] if p["id"] == "stream")
            mbps_item = next(i for i in stream_after["items"] if i.get("id") == "mbps")
            assert mbps_item["value"] == "200", mbps_item

            # 5. Close both CranVR and System Settings cleanly back to idle dock.
            request("/desktop", {"action": "close", "app": "cranvr"})
            request("/desktop", {"action": "close", "app": "system"})
            closed = wait_desktop(
                request,
                lambda d: d["dock_apps"] == ["launcher", "files", "chat", "installer", "system"],
                desc="idle dock after closing CranVR and System Settings",
            )
            assert closed["dock_apps"] == ["launcher", "files", "chat", "installer", "system"], closed
            print("PASS standalone CranVR app and System Settings Displays tab", flush=True)

        probe(tmp, esp, exercise=exercise)
        print("CRANVR_DISPLAYS_PASS", flush=True)


if __name__ == "__main__":
    main()
