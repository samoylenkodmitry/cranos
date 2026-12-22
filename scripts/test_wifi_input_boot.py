#!/usr/bin/env python3
"""KVM regression test for System Settings Wi-Fi SSID and passphrase text input.

Verifies on a live CranOS boot that typing into System Settings (`AppId::Triage`,
Network & Wi-Fi tab) SSID and Passphrase fields works via real input events
(including 'r'/'R', Backspace, Tab field toggle, Escape clear/exit without
closing System Settings, and second Escape closing System Settings) and never
leaks the plaintext passphrase into `/desktop` JSON.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
import urllib.request
from pathlib import Path
from urllib.error import HTTPError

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

    with tempfile.TemporaryDirectory(prefix="cranos-wifi-input-") as folder:
        tmp = Path(folder)
        esp = tmp / "esp.img"
        build_image(str(args.efi), str(esp), None, self_test=False, net_cfg=NET_CFG)

        def exercise(port: int) -> None:
            request = make_requester(port)

            # 1. Focus System Settings -> Network & Wi-Fi -> SSID field and type chars including 'r'/'R'.
            tab_resp = request(
                "/desktop",
                {"action": "system_tab", "tab": "network", "input": "wifi_ssid"},
            )
            assert tab_resp["focused"] == "System", tab_resp
            assert tab_resp["active_input"] == "wifi_ssid", tab_resp

            request("/input", {"type": "text", "text": "RouterR1x"})
            request("/input", {"type": "key", "code": "Backspace"})
            after_ssid = wait_desktop(
                request,
                lambda d: d["wifi_form"]["ssid"] == "RouterR1",
                desc="Wi-Fi SSID typing",
            )
            assert after_ssid["focused"] == "System", after_ssid

            # Exercise a full text request on this disposable form without submitting it.
            burst = "InitialX" + "AbC0" * 60 + "LastNine"
            assert len(burst) == 256
            request("/input", {"type": "text", "text": burst})
            expected = "RouterR1" + burst
            wait_desktop(request, lambda d: d["wifi_form"]["ssid"] == expected,
                         desc="all 256 characters in order")
            try:
                request("/input", {"type": "text", "text": burst + "X"})
            except HTTPError as err:
                assert err.code == 400 and b"text too long" in err.read()
            else:
                raise AssertionError("oversized text request succeeded")

            # 2. Tab switches cleanly from SSID to Passphrase.
            request("/input", {"type": "key", "code": "Tab"})
            after_tab = wait_desktop(
                request,
                lambda d: d["active_input"] == "wifi_passphrase",
                desc="Tab to Wi-Fi passphrase",
            )
            assert after_tab["focused"] == "System", after_tab
            assert after_tab["wifi_form"]["ssid"] == expected

            # 3. Type passphrase including 'R', Backspace once, verify length without leaking plaintext.
            secret = "pR0tect!9"
            request("/input", {"type": "text", "text": secret})
            request("/input", {"type": "key", "code": "Backspace"})
            after_pass = wait_desktop(
                request,
                lambda d: d["wifi_form"]["passphrase_len"] == len(secret) - 1,
                desc="Wi-Fi passphrase typing",
            )
            assert "pR0tect!" not in json.dumps(after_pass), "passphrase leaked into /desktop JSON"

            # 4. First Escape exits & clears passphrase without closing System Settings; second Escape closes it.
            request("/input", {"type": "key", "code": "Escape"})
            after_esc1 = wait_desktop(
                request,
                lambda d: d["active_input"] == "none" and d["wifi_form"]["passphrase_len"] == 0,
                desc="Escape clears passphrase input",
            )
            assert after_esc1["focused"] == "System", after_esc1

            request("/input", {"type": "key", "code": "Escape"})
            wait_desktop(
                request,
                lambda d: d["focused"] != "System",
                desc="second Escape closes System Settings",
            )
            print("PASS System Settings Wi-Fi SSID/Passphrase typing, Tab, Backspace, Escape", flush=True)

        probe(tmp, esp, exercise=exercise)
        print("WIFI_INPUT_PASS", flush=True)


if __name__ == "__main__":
    main()
