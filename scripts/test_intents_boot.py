#!/usr/bin/env python3
"""Verify CranOS typed MIME/verb intent routing, Files native binary/text preview,
secret-file rejection, and persistent user intent overrides across a cold reboot."""
import argparse
import json
from pathlib import Path
import struct
import tempfile
import urllib.error
import urllib.parse
import urllib.request

from cranos_ctl import CranosClient
from make_usb_image import build_image
from test_task_boot import probe


def make_minimal_png(width: int, height: int) -> bytes:
    ihdr_data = struct.pack(">IIBBBBB", width, height, 8, 6, 0, 0, 0)
    ihdr = struct.pack(">I", len(ihdr_data)) + b"IHDR" + ihdr_data + b"\x00\x00\x00\x00"
    iend = struct.pack(">I", 0) + b"IEND" + b"\xae\x42\x60\x82"
    return b"\x89PNG\r\n\x1a\n" + ihdr + iend


def get_json(port: int, path: str) -> tuple[int, dict]:
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}{path}", timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


def post_json(port: int, path: str, payload: dict) -> tuple[int, dict]:
    req = urllib.request.Request(
        f"http://127.0.0.1:{port}{path}",
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with urllib.request.urlopen(req, timeout=10) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as err:
        return err.code, json.loads(err.read().decode("utf-8"))


def exercise_boot1(port: int) -> None:
    client = CranosClient("127.0.0.1", port)

    # 1. Resolve source code, PNG image (with magic IHDR), and MP3 audio intents.
    q_rs = urllib.parse.quote("/esp0/EFI/cranos/HELLO.RS", safe="")
    code, res_rs = get_json(port, f"/intents?path={q_rs}")
    assert code == 200 and res_rs["ok"] is True, (code, res_rs)
    assert res_rs["media"] == "text/x-source", res_rs
    assert res_rs["verb"] == "view", res_rs
    assert res_rs["default"] == "native:files", res_rs
    assert res_rs["is_user_override"] is False, res_rs
    cand_targets = [c["target"] for c in res_rs["candidates"]]
    assert "native:editor" in cand_targets, cand_targets
    assert "container:venus/chrome+venus" in cand_targets, cand_targets
    assert not any("vrbs" in t for t in cand_targets), cand_targets

    q_png = urllib.parse.quote("/esp0/EFI/cranos/SAMPLE.PNG", safe="")
    code, res_png = get_json(port, f"/intents?path={q_png}")
    assert code == 200 and res_png["media"] == "image/png", (code, res_png)
    assert res_png["default"] == "native:files", res_png

    q_mp3 = urllib.parse.quote("/esp0/EFI/cranos/TRACK.MP3", safe="")
    code, res_mp3 = get_json(port, f"/intents?path={q_mp3}")
    assert code == 200 and res_mp3["media"] == "audio/mpeg", (code, res_mp3)
    assert res_mp3["verb"] == "play", res_mp3
    assert res_mp3["default"] == "container:music/audacious", res_mp3

    # 2. Dispatch native Files preview for binary PNG + explicit Code Studio override for .rs.
    code, opened_png = post_json(port, "/files/open", {"path": "/esp0/EFI/cranos/SAMPLE.PNG"})
    assert code == 200 and opened_png["ok"] is True, (code, opened_png)
    assert opened_png["target"] == "native:files", opened_png

    code, opened_rs = post_json(
        port,
        "/files/open",
        {"path": "/esp0/EFI/cranos/HELLO.RS", "target": "native:editor"},
    )
    assert code == 200 and opened_rs["ok"] is True, (code, opened_rs)
    assert opened_rs["target"] == "native:editor", opened_rs

    # 3. Secret credential files and traversal paths must always be denied.
    code, denied_secret = post_json(port, "/files/open", {"path": "/esp0/WIFI.DAT"})
    assert code == 400 and denied_secret.get("ok") is False, (code, denied_secret)
    code, denied_trav = post_json(port, "/files/open", {"path": "/esp0/../WIFI.DAT"})
    assert code == 400 and denied_trav.get("ok") is False, (code, denied_trav)

    # 4. Persist custom user defaults to /esp/CRANCFG.DAT.
    code, saved1 = post_json(
        port,
        "/intents/default",
        {"media": "image/png", "verb": "view", "target": "container:venus/chrome+venus"},
    )
    assert code == 200 and saved1["ok"] is True, (code, saved1)
    code, saved2 = post_json(
        port,
        "/intents/default",
        {"media": "text/x-source", "verb": "view", "target": "native:editor"},
    )
    assert code == 200 and saved2["ok"] is True, (code, saved2)

    code, res_png_after = get_json(port, f"/intents?path={q_png}")
    assert code == 200 and res_png_after["is_user_override"] is True, res_png_after
    assert res_png_after["default"] == "container:venus/chrome+venus", res_png_after

    # Render Files window to confirm UI draws cleanly with intent strip.
    code, _ = post_json(port, "/desktop", {"action": "open", "app": "files"})
    assert code == 200
    bmp = client.get("/screen.bmp?scale=1")[0]
    assert bmp[:2] == b"BM" and len(bmp) > 1024
    print("PASS Boot 1: MIME intent resolution, dispatch, secret rejection, and ESP persist", flush=True)


def exercise_boot2_persisted(port: int) -> None:
    q_png = urllib.parse.quote("/esp0/EFI/cranos/SAMPLE.PNG", safe="")
    code, res_png = get_json(port, f"/intents?path={q_png}")
    assert code == 200 and res_png["is_user_override"] is True, (code, res_png)
    assert res_png["default"] == "container:venus/chrome+venus", res_png

    q_rs = urllib.parse.quote("/esp0/EFI/cranos/HELLO.RS", safe="")
    code, res_rs = get_json(port, f"/intents?path={q_rs}")
    assert code == 200 and res_rs["is_user_override"] is True, (code, res_rs)
    assert res_rs["default"] == "native:editor", res_rs

    # Reset PNG custom binding and confirm immediate fallback to native preview.
    code, cleared = post_json(
        port,
        "/intents/default",
        {"media": "image/png", "verb": "view", "target": None},
    )
    assert code == 200 and cleared["ok"] is True, (code, cleared)
    code, res_png_reset = get_json(port, f"/intents?path={q_png}")
    assert code == 200 and res_png_reset["is_user_override"] is False, res_png_reset
    assert res_png_reset["default"] == "native:files", res_png_reset
    print("PASS Boot 2: persisted custom intent defaults survive cold reboot and reset cleanly", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--efi", required=True, type=Path)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="cranos-intents-") as directory:
        tmp = Path(directory)
        cfg_file = tmp / "LINUX.CFG"
        cfg_file.write_text(
            "venus chrome+web+render=venus Chrome\n"
            "music audacious Audacious\n"
            "vrbs steam+web+render=venus+nvenc+vrbus+openvr=opencomposite Beat Saber\n",
            encoding="utf-8",
        )
        hello_rs = tmp / "HELLO.RS"
        hello_rs.write_text("fn main() { println!(\"hello cranos\"); }\n", encoding="utf-8")
        sample_png = tmp / "SAMPLE.PNG"
        sample_png.write_bytes(make_minimal_png(1920, 1080))
        track_mp3 = tmp / "TRACK.MP3"
        track_mp3.write_bytes(b"ID3\x04\x00\x00\x00\x00\x00\x00")

        esp = tmp / "esp.img"
        build_image(
            str(args.efi),
            str(esp),
            None,
            extra_esp_files=[
                ("LINUX.CFG", str(cfg_file)),
                ("HELLO.RS", str(hello_rs)),
                ("SAMPLE.PNG", str(sample_png)),
                ("TRACK.MP3", str(track_mp3)),
            ],
            net_cfg="ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3",
        )

        b1 = tmp / "b1"
        b1.mkdir()
        probe(b1, esp, virtual_clock=True, exercise=exercise_boot1)

        b2 = tmp / "b2"
        b2.mkdir()
        probe(b2, esp, virtual_clock=True, exercise=exercise_boot2_persisted)


if __name__ == "__main__":
    main()
