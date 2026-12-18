#!/usr/bin/env python3
"""Verify persisted CranOS system configuration, GPT CRANVOL1 discovery,
per-container persistence defaults, VR stream/floor persistence across reboot,
and safe CRC32 fallback on corrupted /esp/CRANCFG.DAT."""
import argparse
import json
from pathlib import Path
import tempfile
import urllib.error
import urllib.request

from cranos_ctl import CranosClient
from make_guest_volume import create_gpt
from make_usb_image import build_image
from test_task_boot import probe


def post_raw(port, path, payload):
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


def exercise_boot1(port, home_id, capture):
    client = CranosClient("127.0.0.1", port)
    cfg = json.loads(client.get("/config")[0].decode("utf-8"))
    assert cfg["vr"]["runtime"] == "openxr", cfg["vr"]
    assert cfg["vr"]["fps"] == 120, cfg["vr"]
    assert cfg["vr"]["scale_pct"] == 100, cfg["vr"]
    assert cfg["vr"]["bitrate_mbps"] is None, cfg["vr"]
    assert cfg["vr"]["codec"] == "hevc", cfg["vr"]
    assert cfg["vr"]["predict_poses"] is False, cfg["vr"]
    assert cfg["vr"]["floor_offset_mm"] == 0, cfg["vr"]

    assert len(cfg["disks"]) >= 2, cfg["disks"]
    gpt_vols = [v for v in cfg["volumes"] if v["id"] == home_id]
    assert len(gpt_vols) == 1, cfg["volumes"]
    assert gpt_vols[0]["kind"] == "gpt" and gpt_vols[0]["gpt_part"] == 1, gpt_vols[0]
    assert gpt_vols[0]["duplicate"] is False and gpt_vols[0]["bound_apps"] == ["Calculator"], gpt_vols[0]

    assert len(cfg["catalog"]) == 2, cfg["catalog"]
    calc_row = cfg["catalog"][0]
    scratch_row = cfg["catalog"][1]
    assert calc_row["key"] == "desktop/calc" and calc_row["default_persistence"] == "saved", calc_row
    assert calc_row["boot_on_start"] is False, calc_row
    assert scratch_row["key"] == "desktop/notes" and scratch_row["default_persistence"] == "temporary", scratch_row
    assert cfg["boot_apps"] == [], cfg["boot_apps"]

    # Reject unknown fields and out-of-range values without mutating config.
    code, err = post_raw(port, "/config", {"unknown_field": 1})
    assert code == 400 and err.get("ok") is False, (code, err)
    code, err = post_raw(port, "/config", {"vr_fps": 60})
    assert code == 400 and err.get("ok") is False, (code, err)
    code, err = post_raw(port, "/config", {"vr_floor_offset_mm": 2500})
    assert code == 400 and err.get("ok") is False, (code, err)
    code, err = post_raw(port, "/config", {"boot_app": "builtin:files"})
    assert code == 400 and err.get("ok") is False, (code, err)
    code, err = post_raw(port, "/config", {"boot_app": "builtin:nope", "boot_on_start": True})
    assert code == 400 and err.get("ok") is False, (code, err)

    # Persist VR runtime/stream/floor settings + container persistence override to /esp/CRANCFG.DAT.
    code, updated = post_raw(
        port,
        "/config",
        {
            "vr_runtime": "steamvr",
            "vr_fps": 90,
            "vr_scale_pct": 85,
            "vr_bitrate_mbps": 100,
            "vr_codec": "h264",
            "vr_predict_poses": True,
            "vr_floor_offset_mm": -120,
            "container_key": "desktop/calc",
            "persistence": "temporary",
            "boot_app": "builtin:files",
            "boot_on_start": True,
        },
    )
    assert code == 200, (code, updated)
    assert updated["vr"]["runtime"] == "steamvr", updated["vr"]
    assert updated["vr"]["fps"] == 90, updated["vr"]
    assert updated["vr"]["scale_pct"] == 85, updated["vr"]
    assert updated["vr"]["bitrate_mbps"] == 100, updated["vr"]
    assert updated["vr"]["codec"] == "h264", updated["vr"]
    assert updated["vr"]["predict_poses"] is True, updated["vr"]
    assert updated["vr"]["floor_offset_mm"] == -120, updated["vr"]
    assert updated["catalog"][0]["default_persistence"] == "temporary", updated["catalog"][0]
    assert "builtin:files" in updated["boot_apps"], updated["boot_apps"]

    # Also enable boot-on-start for the catalog container and persist a stale override.
    code, with_boot_container = post_raw(
        port,
        "/config",
        {"boot_app": "container:desktop/calc", "boot_on_start": True},
    )
    assert code == 200, (code, with_boot_container)
    assert with_boot_container["catalog"][0]["boot_on_start"] is True, with_boot_container["catalog"][0]
    assert "container:desktop/calc" in with_boot_container["boot_apps"], with_boot_container["boot_apps"]

    code, with_stale = post_raw(
        port,
        "/config",
        {
            "container_key": "retired/app",
            "persistence": "temporary",
            "boot_app": "container:retired/app",
            "boot_on_start": True,
        },
    )
    assert code == 200, (code, with_stale)
    stale_rows = [p for p in with_stale["container_prefs"] if p["key"] == "retired/app"]
    assert len(stale_rows) == 1 and stale_rows[0]["in_catalog"] is False, stale_rows
    assert "container:retired/app" in with_stale["boot_apps"], with_stale["boot_apps"]

    # Live vr_host stream config must immediately reflect the persisted changes.
    vr_stream = json.loads(client.get("/vr/stream")[0].decode("utf-8"))
    prefs = vr_stream["stream_prefs"]
    assert prefs["fps"] == 90 and prefs["scale_pct"] == 85 and prefs["bitrate_mbps"] == 100, prefs
    assert prefs["codec"] == "h264" and prefs["predict_poses"] is True, prefs

    # Open System & Triage window and Guest launcher and confirm UI renders cleanly.
    code, _ = post_raw(port, "/desktop", {"action": "open", "app": "triage"})
    assert code == 200
    bmp = client.get("/screen.bmp?scale=1")[0]
    assert bmp[:2] == b"BM" and len(bmp) > 1024
    if capture is not None:
        capture.mkdir(parents=True, exist_ok=True)
        (capture / "system_storage.bmp").write_bytes(bmp)
    code, _ = post_raw(port, "/desktop", {"action": "open", "app": "guest"})
    assert code == 200
    gbmp = client.get("/screen.bmp?scale=1")[0]
    assert gbmp[:2] == b"BM" and len(gbmp) > 1024
    if capture is not None:
        (capture / "guest_apps.bmp").write_bytes(gbmp)
    code, _ = post_raw(port, "/desktop", {"action": "launcher"})
    assert code == 200
    lbmp = client.get("/screen.bmp?scale=1")[0]
    assert lbmp[:2] == b"BM" and len(lbmp) > 1024
    if capture is not None:
        (capture / "launcher_apps.bmp").write_bytes(lbmp)
    print("PASS Boot 1: GPT CRANVOL1 discovery, validation, live VR sync, and ESP persist", flush=True)


def exercise_boot2_persisted(port):
    client = CranosClient("127.0.0.1", port)
    cfg = json.loads(client.get("/config")[0].decode("utf-8"))
    assert cfg["vr"]["runtime"] == "steamvr", cfg["vr"]
    assert cfg["vr"]["fps"] == 90, cfg["vr"]
    assert cfg["vr"]["scale_pct"] == 85, cfg["vr"]
    assert cfg["vr"]["bitrate_mbps"] == 100, cfg["vr"]
    assert cfg["vr"]["codec"] == "h264", cfg["vr"]
    assert cfg["vr"]["predict_poses"] is True, cfg["vr"]
    assert cfg["vr"]["floor_offset_mm"] == -120, cfg["vr"]
    assert cfg["catalog"][0]["default_persistence"] == "temporary", cfg["catalog"][0]
    assert cfg["catalog"][0]["boot_on_start"] is True, cfg["catalog"][0]
    assert "builtin:files" in cfg["boot_apps"], cfg["boot_apps"]
    assert "container:desktop/calc" in cfg["boot_apps"], cfg["boot_apps"]
    assert "container:retired/app" in cfg["boot_apps"], cfg["boot_apps"]

    # Persisted built-in boot-on-start app (Files) must have auto-opened on boot.
    desktop = json.loads(client.get("/desktop")[0].decode("utf-8"))
    files_wins = [w for w in desktop.get("windows", []) if w.get("app") == "files"]
    assert files_wins and files_wins[0].get("open") is True, desktop

    vr_stream = json.loads(client.get("/vr/stream")[0].decode("utf-8"))
    prefs = vr_stream["stream_prefs"]
    assert prefs["fps"] == 90 and prefs["scale_pct"] == 85 and prefs["bitrate_mbps"] == 100, prefs
    assert prefs["codec"] == "h264" and prefs["predict_poses"] is True, prefs

    # Absent/unloaded container override & boot-on-start entries must survive reboot until cleared.
    stale_rows = [p for p in cfg["container_prefs"] if p["key"] == "retired/app"]
    assert len(stale_rows) == 1 and stale_rows[0]["in_catalog"] is False, stale_rows
    code, cleared = post_raw(
        port,
        "/config",
        {
            "container_key": "retired/app",
            "persistence": "default",
            "boot_app": "container:retired/app",
            "boot_on_start": False,
        },
    )
    assert code == 200, (code, cleared)
    assert not any(p["key"] == "retired/app" for p in cleared["container_prefs"]), cleared["container_prefs"]
    assert "container:retired/app" not in cleared["boot_apps"], cleared["boot_apps"]
    code, reset_calc = post_raw(
        port,
        "/config",
        {
            "container_key": "desktop/calc",
            "persistence": None,
            "boot_app": "container:desktop/calc",
            "boot_on_start": False,
        },
    )
    assert code == 200, (code, reset_calc)
    assert reset_calc["catalog"][0]["default_persistence"] == "saved", reset_calc["catalog"][0]
    assert reset_calc["catalog"][0]["override"] is None, reset_calc["catalog"][0]
    assert reset_calc["catalog"][0]["boot_on_start"] is False, reset_calc["catalog"][0]
    code, reset_files = post_raw(
        port,
        "/config",
        {"boot_app": "builtin:files", "boot_on_start": False},
    )
    assert code == 200 and reset_files["boot_apps"] == [], (code, reset_files)
    print("PASS Boot 2: Persisted VR + container + boot-on-start settings survived reboot, autostarted, and cleared", flush=True)


def exercise_boot3_corrupt_and_readonly_store(port):
    client = CranosClient("127.0.0.1", port)
    cfg = json.loads(client.get("/config")[0].decode("utf-8"))
    assert cfg["vr"]["runtime"] == "openxr", cfg["vr"]
    assert cfg["vr"]["fps"] == 120, cfg["vr"]
    assert cfg["vr"]["floor_offset_mm"] == 0, cfg["vr"]
    assert cfg["catalog"][0]["default_persistence"] == "saved", cfg["catalog"][0]

    # On a read-only/unavailable ESP, /vr/stream must keep live settings usable while surfacing a warning.
    code, stream_res = post_raw(port, "/vr/stream", {"fps": 72, "scale_pct": 70})
    assert code == 200 and stream_res.get("ok") is True, (code, stream_res)
    assert stream_res.get("persisted") is False, stream_res
    assert stream_res.get("persistence_warning"), stream_res
    assert "session only" in stream_res.get("message", ""), stream_res
    live = json.loads(client.get("/vr/stream")[0].decode("utf-8"))["stream_prefs"]
    assert live["fps"] == 72 and live["scale_pct"] == 70, live

    # Direct /config persistence fails cleanly without crashing when ESP is read-only.
    code, err = post_raw(port, "/config", {"vr_fps": 90})
    assert code == 400 and err.get("ok") is False, (code, err)
    print("PASS Boot 3: Corrupted CRANCFG.DAT fell back cleanly and read-only ESP surfaced session-only warning", flush=True)


def corrupt_crancfg_in_esp(esp_path: Path):
    data = bytearray(esp_path.read_bytes())
    needle = b"vr.runtime=steamvr"
    hits = 0
    pos = 0
    while True:
        idx = data.find(needle, pos)
        if idx < 0:
            break
        # Flip one payload byte inside every persisted CRANCFG copy without touching cranos.efi.
        data[idx] ^= 0x20
        hits += 1
        pos = idx + len(needle)
    assert hits >= 1, "persisted CRANCFG.DAT payload not found in ESP image after Boot 1"
    esp_path.write_bytes(data)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--efi", required=True, type=Path)
    parser.add_argument("--capture", type=Path, default=None)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory() as directory:
        tmp = Path(directory)
        gpt_disk = tmp / "home-gpt.img"
        home_id, _, _ = create_gpt(gpt_disk, [64], format_fs=False)[0]
        cfg_file = tmp / "LINUX.CFG"
        cfg_file.write_text(
            f"desktop calc+home={home_id} Calculator\n"
            "desktop notes Scratch Notes\n",
            encoding="utf-8",
        )
        esp = tmp / "esp.img"
        build_image(
            str(args.efi),
            str(esp),
            None,
            extra_esp_files=[("LINUX.CFG", str(cfg_file))],
            net_cfg="ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3",
        )

        b1 = tmp / "b1"
        b1.mkdir()
        probe(
            b1,
            esp,
            volumes=(gpt_disk,),
            virtual_clock=True,
            exercise=lambda port: exercise_boot1(port, home_id, args.capture),
        )

        b2 = tmp / "b2"
        b2.mkdir()
        probe(b2, esp, volumes=(gpt_disk,), virtual_clock=True, exercise=exercise_boot2_persisted)
        serial2 = (b2 / "serial.log").read_text(errors="replace")
        assert "[autostart] Opened built-in app files" in serial2, serial2[-1500:]
        assert "[autostart] Started container 'Calculator'" in serial2, serial2[-1500:]
        assert "[autostart] Container 'retired/app' not found in LINUX.CFG" in serial2, serial2[-1500:]

        corrupt_crancfg_in_esp(esp)
        b3 = tmp / "b3"
        b3.mkdir()
        probe(
            b3,
            esp,
            volumes=(gpt_disk,),
            virtual_clock=True,
            esp_readonly=True,
            exercise=exercise_boot3_corrupt_and_readonly_store,
        )
        serial3 = (b3 / "serial.log").read_text(errors="replace")
        assert "CRC32 mismatch" in serial3, serial3[-1200:]
        assert "Stream config applied for session only" in serial3, serial3[-1200:]


if __name__ == "__main__":
    main()
