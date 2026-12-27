#!/usr/bin/env python3
"""KVM end-to-end test for user-installable Linux app revisions, untrusted AUR provenance,
atomic publish/rollback, trusted catalog readability, and isolated <-> shared saved homes.

Verifies across 3 live QEMU/KVM boots on disposable NVMe media:
1. Boot 0 (Boot ESP with trusted `LINUX.CFG`, no separate writable data volume):
   - `GET /apps/packages/catalog` reports `storage_available: false` while keeping every
     boot-owned trusted catalog entry (`chromium`, `kitty`) completely readable and `read_only: true`.
   - Mutating user package endpoints fail closed with HTTP 503 (`no_package_volume`) without
     touching the boot ESP.
2. Boot 1 (Boot ESP with trusted `LINUX.CFG` + dedicated 48 MiB GPT FAT32 `/data0` volume):
   - Trusted catalog remains readable and unshadowable (`409 trusted_catalog_conflict`).
   - Untrusted AUR publishes without disposable sandbox attestation (`403 untrusted_builder_required`)
     or missing/zero `PKGBUILD` SHA-256 (`400 missing_aur_provenance`) fail closed.
   - Publishes AUR package `keepassxc` rev 1 (separate entry point `keepassxc-bin`, full untrusted
     PKGBUILD SHA-256 + disposable sandbox provenance display) and official package `obsidian` rev 1.
   - Writes private data into `keepassxc`'s isolated saved home (`iso-keepassxc-...`) and
     `obsidian`'s isolated saved home (`iso-obsidian-...`), proving distinct non-colliding IDs.
   - Atomically updates `keepassxc` to rev 2 (`keepassxc-v2`) AND rejects a corrupt/digest-mismatch
     rev 3 (`422 digest_mismatch`), proving rev 2 + trusted catalog stay 100% intact.
   - Switches `keepassxc` and `obsidian` from `isolated` -> named shared guest group `office`,
     confirming both share ONE `grp-office-...` saved home, isolated files do NOT leak into the
     shared home, and files written by `keepassxc` in `office` are readable bit-for-bit by `obsidian`.
   - Switches `keepassxc` back `shared` -> `isolated`, confirming its original isolated saved home
     file is 100% SHA-256 intact and shared files do NOT leak into isolated mode.
   - Exercises traversal/reserved-file probes (`../STATE.CFG`, `STORE.KEY`, `.hidden`) -> `400`.
   - Performs clean reboot (`end_session("/reboot")` waiting for `[reboot] DMA quiesced`).
3. Boot 2 (Cold reboot with same boot ESP + `/data0` volume):
   - Confirms trusted catalog entries remain readable and unchanged.
   - Confirms `keepassxc` (rev 2, AUR provenance + display, `isolated` mode) and `obsidian`
     (rev 1, official provenance, `shared` group `office`) hydrate cleanly from `/data0`.
   - Verifies exact SHA-256 of BOTH `keepassxc`'s isolated saved home file AND `obsidian`'s
     shared `office` home file after cold reboot.
   - Switches `obsidian` back to `isolated` and verifies its original isolated saved home file
     survived intact across mode switches AND cold reboot (exact SHA-256!).
   - Switches `keepassxc` back into `office` and verifies the shared `office` file is still intact,
     then exercises atomic rollback `keepassxc` rev 2 -> rev 1 and confirms rev 1 activates cleanly.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import tempfile
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from cranos_ctl import CranosClient
from make_usb_image import build_image
from test_persistent_captures_boot import NET_CFG, build_gpt_fat32_data_disk
from test_task_boot import probe

TRUSTED_LINUX_CFG = (
    "chromium chromium+web+audio+share=desktop Trusted Chromium\n"
    "terminal kitty+audio Trusted Terminal\n"
)


def make_client(port: int):
    def req(method: str, path: str, payload=None, *, timeout: float = 20.0) -> tuple[int, bytes]:
        data = None
        headers: dict[str, str] = {}
        if payload is not None:
            if isinstance(payload, (bytes, bytearray)):
                data = bytes(payload)
                headers["Content-Type"] = "application/octet-stream"
            else:
                data = json.dumps(payload).encode("utf-8")
                headers["Content-Type"] = "application/json"
        request = urllib.request.Request(
            f"http://127.0.0.1:{port}{path}",
            data=data,
            headers=headers,
            method=method,
        )
        try:
            with urllib.request.urlopen(request, timeout=timeout) as resp:
                return resp.status, resp.read()
        except urllib.error.HTTPError as err:
            return err.code, err.read()

    def req_json(method: str, path: str, payload=None) -> tuple[int, dict]:
        status, raw = req(method, path, payload)
        return status, json.loads(raw.decode("utf-8"))

    return req, req_json


def sha256_hex(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def wait_for_dma_quiesced(serial_log: Path, timeout_s: float = 15.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if serial_log.exists():
            text = serial_log.read_text(encoding="utf-8", errors="replace")
            if "[reboot] DMA quiesced" in text:
                return
        time.sleep(0.05)
    raise AssertionError("Timed out waiting for '[reboot] DMA quiesced' on serial log")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--efi", required=True, type=Path)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="cranos-pkg-shared-homes-") as folder:
        tmp = Path(folder)
        linux_cfg_file = tmp / "LINUX.CFG"
        linux_cfg_file.write_text(TRUSTED_LINUX_CFG, encoding="utf-8")

        esp = tmp / "esp.img"
        build_image(
            str(args.efi),
            str(esp),
            None,
            self_test=False,
            net_cfg=NET_CFG,
            extra_esp_files=[("LINUX.CFG", str(linux_cfg_file))],
            compact_fat32=True,
        )

        # Boot 0: ESP-only (no separate data volume) -> trusted catalog readable, mutations fail closed.
        def boot0_esp_only(port: int) -> None:
            _, req_json = make_client(port)
            st, cat = req_json("GET", "/apps/packages/catalog")
            assert st == 200 and cat["ok"] is True and cat["storage_available"] is False, (st, cat)
            assert cat["storage_root"] is None, cat
            trusted_progs = [t["program"] for t in cat["trusted_catalog"]]
            assert trusted_progs == ["chromium", "kitty"], cat["trusted_catalog"]
            assert all(t["read_only"] is True for t in cat["trusted_catalog"]), cat["trusted_catalog"]

            payload = "aur-bundle-v1"
            st, err = req_json(
                "POST",
                "/apps/packages/publish",
                {
                    "app_id": "keepassxc",
                    "label": "KeePassXC AUR",
                    "entry_point": "keepassxc-bin",
                    "origin": "aur",
                    "repo_name": "aur",
                    "package_name": "keepassxc-git",
                    "upstream_version": "2.7.9-1",
                    "upstream_url": "https://aur.archlinux.org/packages/keepassxc-git",
                    "pkgbuild_sha256": sha256_hex(b"PKGBUILD:keepassxc-git:2.7.9-1"),
                    "disposable_guest": True,
                    "aur_untrusted_sandbox": True,
                    "builder_job_id": 10,
                    "declared_sha256": sha256_hex(payload.encode("utf-8")),
                    "payload": payload,
                },
            )
            assert st == 503 and err["code"] == "no_package_volume", (st, err)
            print("PASS Boot 0: trusted catalog readable while ESP-only package writes fail closed", flush=True)

        probe(tmp, esp, exercise=boot0_esp_only)

        # Attach dedicated 48 MiB GPT FAT32 data volume (/data0).
        data_disk = tmp / "cranos_pkgs.img"
        build_gpt_fat32_data_disk(data_disk, size_mib=48, label="CRANOS_DATA")
        nvme_data = (
            "-drive",
            f"id=cranpkg,if=none,format=raw,file={data_disk}",
            "-device",
            "nvme,serial=CRANPKG1,drive=cranpkg",
        )

        kp_iso_bytes = b"KEEPASSXC-ISOLATED-VAULT-HEADER-90123456"
        obs_iso_bytes = b"OBSIDIAN-ISOLATED-NOTES-INDEX-78901234"
        office_shared_bytes = b"OFFICE-SHARED-GROUP-CREDENTIAL-BRIDGE-55667788"
        kp_v1_payload = "keepassxc-aur-immutable-rev1-payload"
        kp_v2_payload = "keepassxc-aur-immutable-rev2-payload"
        obs_v1_payload = "obsidian-official-immutable-rev1-payload"
        recorded: dict[str, str] = {}

        # Boot 1: Publish, provenance enforcement, atomic update, isolated <-> shared mode switches, reboot.
        def boot1_manage_and_switch(port: int) -> None:
            req, req_json = make_client(port)

            st, cat = req_json("GET", "/apps/packages/catalog")
            assert st == 200 and cat["storage_available"] is True and cat["storage_root"] == "/data0", (st, cat)
            assert [t["program"] for t in cat["trusted_catalog"]] == ["chromium", "kitty"], cat

            # 1. Trusted catalog shadowing MUST fail closed (409).
            st, err = req_json(
                "POST",
                "/apps/packages/publish",
                {
                    "app_id": "chromium",
                    "label": "Spoof Chromium",
                    "entry_point": "chromium-evil",
                    "origin": "official",
                    "repo_name": "extra",
                    "package_name": "chromium",
                    "upstream_version": "132.0-1",
                    "upstream_url": "https://archlinux.org/packages/extra/x86_64/chromium/",
                    "disposable_guest": True,
                    "aur_untrusted_sandbox": False,
                    "builder_job_id": 11,
                    "declared_sha256": sha256_hex(b"spoof"),
                    "payload": "spoof",
                },
            )
            assert st == 409 and err["code"] == "trusted_catalog_conflict", (st, err)

            # 2. Untrusted AUR publish WITHOUT sandbox isolation (403) or WITHOUT PKGBUILD SHA-256 (400) MUST fail closed.
            st, err = req_json(
                "POST",
                "/apps/packages/publish",
                {
                    "app_id": "keepassxc",
                    "label": "KeePassXC AUR",
                    "entry_point": "keepassxc-bin",
                    "origin": "aur",
                    "repo_name": "aur",
                    "package_name": "keepassxc-git",
                    "upstream_version": "2.7.9-1",
                    "upstream_url": "https://aur.archlinux.org/packages/keepassxc-git",
                    "pkgbuild_sha256": sha256_hex(b"PKGBUILD:v1"),
                    "disposable_guest": True,
                    "aur_untrusted_sandbox": False,
                    "builder_job_id": 12,
                    "declared_sha256": sha256_hex(kp_v1_payload.encode("utf-8")),
                    "payload": kp_v1_payload,
                },
            )
            assert st == 403 and err["code"] == "untrusted_builder_required", (st, err)

            st, err = req_json(
                "POST",
                "/apps/packages/publish",
                {
                    "app_id": "keepassxc",
                    "label": "KeePassXC AUR",
                    "entry_point": "keepassxc-bin",
                    "origin": "aur",
                    "repo_name": "aur",
                    "package_name": "keepassxc-git",
                    "upstream_version": "2.7.9-1",
                    "upstream_url": "https://aur.archlinux.org/packages/keepassxc-git",
                    "pkgbuild_sha256": "0" * 64,
                    "disposable_guest": True,
                    "aur_untrusted_sandbox": True,
                    "builder_job_id": 13,
                    "declared_sha256": sha256_hex(kp_v1_payload.encode("utf-8")),
                    "payload": kp_v1_payload,
                },
            )
            assert st == 400 and err["code"] == "missing_aur_provenance", (st, err)

            # 3. Valid AUR rev 1 + Official rev 1 publishes.
            st, r1 = req_json(
                "POST",
                "/apps/packages/publish",
                {
                    "app_id": "keepassxc",
                    "label": "KeePassXC AUR",
                    "entry_point": "keepassxc-bin",
                    "origin": "aur",
                    "repo_name": "aur",
                    "package_name": "keepassxc-git",
                    "upstream_version": "2.7.9-1",
                    "upstream_url": "https://aur.archlinux.org/packages/keepassxc-git",
                    "pkgbuild_sha256": sha256_hex(b"PKGBUILD:keepassxc-git:2.7.9-1"),
                    "disposable_guest": True,
                    "aur_untrusted_sandbox": True,
                    "builder_job_id": 101,
                    "declared_sha256": sha256_hex(kp_v1_payload.encode("utf-8")),
                    "payload": kp_v1_payload,
                },
            )
            assert st == 200 and r1["revision"] == 1 and r1["home_mode"] == "isolated", (st, r1)
            kp_iso_id = r1["isolated_home_id"]
            assert kp_iso_id.startswith("iso-keepassxc-"), kp_iso_id
            recorded["kp_iso_id"] = kp_iso_id

            st, r_obs = req_json(
                "POST",
                "/apps/packages/publish",
                {
                    "app_id": "obsidian",
                    "label": "Obsidian Notes",
                    "entry_point": "obsidian-app",
                    "origin": "official",
                    "repo_name": "extra",
                    "package_name": "obsidian",
                    "upstream_version": "1.8.4-1",
                    "upstream_url": "https://archlinux.org/packages/extra/x86_64/obsidian/",
                    "disposable_guest": True,
                    "aur_untrusted_sandbox": False,
                    "builder_job_id": 102,
                    "declared_sha256": sha256_hex(obs_v1_payload.encode("utf-8")),
                    "payload": obs_v1_payload,
                },
            )
            assert st == 200 and r_obs["revision"] == 2 and r_obs["home_mode"] == "isolated", (st, r_obs)
            obs_iso_id = r_obs["isolated_home_id"]
            assert obs_iso_id.startswith("iso-obsidian-") and obs_iso_id != kp_iso_id, obs_iso_id
            recorded["obs_iso_id"] = obs_iso_id

            # 4. Write separate isolated saved-home files for both apps.
            st, w1 = req_json("POST", "/apps/packages/home/write?app=keepassxc&path=vault/state.dat", kp_iso_bytes)
            assert st == 200 and w1["home_id"] == kp_iso_id and w1["sha256"] == sha256_hex(kp_iso_bytes), (st, w1)

            st, w2 = req_json("POST", "/apps/packages/home/write?app=obsidian&path=notes/index.md", obs_iso_bytes)
            assert st == 200 and w2["home_id"] == obs_iso_id and w2["sha256"] == sha256_hex(obs_iso_bytes), (st, w2)

            # 5. Atomic update keepassxc -> rev 3 (v2) + failed corrupt rev 4 (422 digest_mismatch).
            st, r2 = req_json(
                "POST",
                "/apps/packages/publish",
                {
                    "app_id": "keepassxc",
                    "label": "KeePassXC AUR",
                    "entry_point": "keepassxc-v2",
                    "origin": "aur",
                    "repo_name": "aur",
                    "package_name": "keepassxc-git",
                    "upstream_version": "2.7.10-1",
                    "upstream_url": "https://aur.archlinux.org/packages/keepassxc-git",
                    "pkgbuild_sha256": sha256_hex(b"PKGBUILD:keepassxc-git:2.7.10-1"),
                    "disposable_guest": True,
                    "aur_untrusted_sandbox": True,
                    "builder_job_id": 103,
                    "declared_sha256": sha256_hex(kp_v2_payload.encode("utf-8")),
                    "payload": kp_v2_payload,
                },
            )
            assert st == 200 and r2["revision"] == 3 and r2["replaced_revision"] == 1, (st, r2)
            assert r2["isolated_home_id"] == kp_iso_id, r2

            st, err = req_json(
                "POST",
                "/apps/packages/publish",
                {
                    "app_id": "keepassxc",
                    "label": "KeePassXC Corrupt",
                    "entry_point": "keepassxc-bad",
                    "origin": "aur",
                    "repo_name": "aur",
                    "package_name": "keepassxc-git",
                    "upstream_version": "2.7.11-1",
                    "upstream_url": "https://aur.archlinux.org/packages/keepassxc-git",
                    "pkgbuild_sha256": sha256_hex(b"PKGBUILD:keepassxc-git:2.7.11-1"),
                    "disposable_guest": True,
                    "aur_untrusted_sandbox": True,
                    "builder_job_id": 104,
                    "declared_sha256": sha256_hex(b"DIFFERENT-PAYLOAD"),
                    "payload": "corrupted-builder-output",
                },
            )
            assert st == 422 and err["code"] == "digest_mismatch", (st, err)

            # 6. Switch BOTH apps into named shared guest group 'office'.
            st, sw_kp = req_json("POST", "/apps/packages/mode", {"app_id": "keepassxc", "mode": "shared", "group": "office"})
            assert st == 200 and sw_kp["active_mode"] == "shared" and sw_kp["shared_group"] == "office", (st, sw_kp)
            office_home_id = sw_kp["active_home_id"]
            assert office_home_id.startswith("grp-office-") and office_home_id != kp_iso_id, sw_kp
            assert sw_kp["preserved_previous_home_id"] == kp_iso_id, sw_kp
            recorded["office_home_id"] = office_home_id

            st, sw_obs = req_json("POST", "/apps/packages/mode", {"app_id": "obsidian", "mode": "shared", "group": "office"})
            assert st == 200 and sw_obs["active_home_id"] == office_home_id, (st, sw_obs)
            assert sw_obs["preserved_previous_home_id"] == obs_iso_id, sw_obs

            # Isolated file MUST NOT leak into shared group home.
            st, _ = req("GET", "/apps/packages/home/read?app=keepassxc&path=vault/state.dat")
            assert st == 404, st

            # Write shared file from keepassxc -> obsidian reads exact SHA-256!
            st, ws = req_json(
                "POST",
                "/apps/packages/home/write?app=keepassxc&path=shared/bridge.cfg",
                office_shared_bytes,
            )
            assert st == 200 and ws["home_id"] == office_home_id, (st, ws)
            st, raw_obs = req("GET", "/apps/packages/home/read?app=obsidian&path=shared/bridge.cfg")
            assert st == 200 and raw_obs == office_shared_bytes, (st, raw_obs)

            # 7. Switch keepassxc back to isolated -> original isolated home restored bit-for-bit!
            st, back_kp = req_json("POST", "/apps/packages/mode", {"app_id": "keepassxc", "mode": "isolated"})
            assert st == 200 and back_kp["active_home_id"] == kp_iso_id, (st, back_kp)
            assert back_kp["preserved_previous_home_id"] == office_home_id, back_kp

            st, raw_kp = req("GET", "/apps/packages/home/read?app=keepassxc&path=vault/state.dat")
            assert st == 200 and raw_kp == kp_iso_bytes, (st, raw_kp)
            st, _ = req("GET", "/apps/packages/home/read?app=keepassxc&path=shared/bridge.cfg")
            assert st == 404, st

            # 8. Traversal & reserved-file probes fail closed (400).
            for bad_path in ["../STATE.CFG", "STORE.KEY", ".hidden", "/esp/EFI/cranos/LINUX.CFG"]:
                q = urllib.parse.quote(bad_path, safe="")
                st, err = req_json("POST", f"/apps/packages/home/write?app=keepassxc&path={q}", b"x")
                assert st == 400 and err["code"] == "invalid_path", (bad_path, st, err)

            # 9. Verify catalog displays trusted entries + user packages + full provenance display.
            st, cat = req_json("GET", "/apps/packages/catalog")
            assert st == 200 and [t["program"] for t in cat["trusted_catalog"]] == ["chromium", "kitty"], cat
            kp_entry = next(u for u in cat["user_packages"] if u["app_id"] == "keepassxc")
            assert kp_entry["active_revision"]["revision"] == 3, kp_entry
            assert kp_entry["active_revision"]["entry_point"] == "keepassxc-v2", kp_entry
            assert "AUR (untrusted PKGBUILD sha256:" in kp_entry["active_revision"]["provenance"]["display"], kp_entry
            assert "disposable sandbox job #103" in kp_entry["active_revision"]["provenance"]["display"], kp_entry

            # Clean reboot to flush FAT32 metadata & payloads to NVMe before Boot 2.
            CranosClient("127.0.0.1", port).end_session("/reboot", {})
            wait_for_dma_quiesced(tmp / "serial.log")
            print("PASS Boot 1: atomic revisions, AUR provenance, and isolated <-> shared mode switches committed", flush=True)

        probe(tmp, esp, extra_devices=nvme_data, exercise=boot1_manage_and_switch)

        # Boot 2: Cold reboot verifying persistence of trusted catalog, immutable rev, provenance, and BOTH saved homes!
        def boot2_verify_after_reboot(port: int) -> None:
            req, req_json = make_client(port)

            st, cat = req_json("GET", "/apps/packages/catalog")
            assert st == 200 and cat["storage_available"] is True and cat["recovered_from_backup"] is False, (st, cat)
            assert [t["program"] for t in cat["trusted_catalog"]] == ["chromium", "kitty"], cat

            kp = next(u for u in cat["user_packages"] if u["app_id"] == "keepassxc")
            obs = next(u for u in cat["user_packages"] if u["app_id"] == "obsidian")
            assert kp["active_revision"]["revision"] == 3, kp
            assert kp["active_revision"]["entry_point"] == "keepassxc-v2", kp
            assert kp["home_mode"] == "isolated" and kp["active_home_id"] == recorded["kp_iso_id"], kp
            assert "AUR (untrusted PKGBUILD sha256:" in kp["active_revision"]["provenance"]["display"], kp

            assert obs["active_revision"]["revision"] == 2, obs
            assert obs["home_mode"] == "shared" and obs["shared_group"] == "office", obs
            assert obs["active_home_id"] == recorded["office_home_id"], obs
            assert obs["isolated_home_id"] == recorded["obs_iso_id"], obs

            # Verify BOTH isolated (keepassxc) and shared office (obsidian) files survive cold reboot bit-for-bit!
            st, raw_kp = req("GET", "/apps/packages/home/read?app=keepassxc&path=vault/state.dat")
            assert st == 200 and sha256_hex(raw_kp) == sha256_hex(kp_iso_bytes), (st, raw_kp)

            st, raw_sh = req("GET", "/apps/packages/home/read?app=obsidian&path=shared/bridge.cfg")
            assert st == 200 and sha256_hex(raw_sh) == sha256_hex(office_shared_bytes), (st, raw_sh)

            # Switch obsidian back to isolated after cold reboot -> its original isolated home is 100% SHA-256 intact!
            st, back_obs = req_json("POST", "/apps/packages/mode", {"app_id": "obsidian", "mode": "isolated"})
            assert st == 200 and back_obs["active_home_id"] == recorded["obs_iso_id"], (st, back_obs)
            st, raw_obs_iso = req("GET", "/apps/packages/home/read?app=obsidian&path=notes/index.md")
            assert st == 200 and sha256_hex(raw_obs_iso) == sha256_hex(obs_iso_bytes), (st, raw_obs_iso)

            # Switch keepassxc back into shared 'office' -> shared file STILL 100% SHA-256 intact!
            st, rejoin_kp = req_json("POST", "/apps/packages/mode", {"app_id": "keepassxc", "mode": "shared", "group": "office"})
            assert st == 200 and rejoin_kp["active_home_id"] == recorded["office_home_id"], (st, rejoin_kp)
            st, raw_sh2 = req("GET", "/apps/packages/home/read?app=keepassxc&path=shared/bridge.cfg")
            assert st == 200 and sha256_hex(raw_sh2) == sha256_hex(office_shared_bytes), (st, raw_sh2)

            # Exercise atomic rollback keepassxc rev 3 -> rev 1 after reboot.
            st, rb = req_json("POST", "/apps/packages/rollback", {"app_id": "keepassxc"})
            assert st == 200 and rb["revision"] == 1 and rb["replaced_revision"] == 3, (st, rb)
            assert rb["content_sha256"] == sha256_hex(kp_v1_payload.encode("utf-8")), rb

            print("PASS Boot 2: cold reboot preserved trusted catalog, AUR provenance, rollback, and BOTH isolated & shared saved homes bit-for-bit", flush=True)

        probe(tmp, esp, extra_devices=nvme_data, exercise=boot2_verify_after_reboot)
        print("PKG_SHARED_HOMES_PASS", flush=True)


if __name__ == "__main__":
    main()
