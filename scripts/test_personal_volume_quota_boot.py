#!/usr/bin/env python3
"""KVM end-to-end test for CranOS separate personal-data volume, private namespaces, and quota recovery.

Verifies across 3 live QEMU/KVM boots on disposable raw NVMe media (never touching host personal files):
1. Boot 0 (ESP-only, no separate personal volume):
   - `/personal/status` reports `available: false`, `esp_isolated: true`, `root: null`.
   - Creating a private namespace or writing personal data fails closed with HTTP 503
     (`no_personal_volume`) — never falling back to the boot ESP.
2. Boot 1 (Boot ESP + dedicated `CRANOS_PERSONAL` GPT FAT32 NVMe data volume at `/data0`):
   - Personal data routes to `/data0`, while `/esp/CRANOS.DAT` and `/esp/Personal` stay absent
     (`/persist/save` routes `/ram/` user state to `/data0/Personal/CRANOS.DAT`).
   - Two distinct private namespaces (`notes` and `finance`) write committed files with verified SHA-256.
   - Cross-namespace read/write/list/delete/rename using `notes`'s capability token against `finance`
     fail closed with HTTP 403 (`cross_namespace_denied`), and path-traversal / ESP-escape probes
     (`../finance/budget.csv`, `sub/../../finance/budget.csv`, `/esp/EFI/cranos/CRANCFG.DAT`,
     `a\\..\\b`, `.hidden`) fail closed with HTTP 400 (`invalid_path`).
   - Per-namespace quota exhaustion (`notes` 16 KiB limit) returns HTTP 507 (`namespace_quota_exceeded`)
     while keeping committed files bit-for-bit intact (exact SHA-256) and sibling namespace `finance`
     fully operational.
   - Per-namespace file-count exhaustion returns HTTP 507 (`namespace_file_limit_exceeded`).
   - Whole-volume quota exhaustion (`40 KiB` cap across namespaces) returns HTTP 507
     (`volume_quota_exceeded`) without corrupting any namespace.
   - Reclaiming space via `POST /personal/delete` AND raising quotas via `POST /personal/quota`
     immediately restore writes with accurate byte accounting.
3. Boot 2 (Cold reboot with same separate personal volume):
   - Hydrates all 3 namespaces, persisted raised quotas (`QUOTA.CFG`), exact `used_bytes`, and
     exact `file_count` from `/data0`.
   - Rejects previous-boot capability tokens (`403 cross_namespace_denied`).
   - Reads back every committed file across all namespaces with 100% SHA-256 match, confirms the
     deleted file stays absent (`404`), confirms cross-namespace isolation still holds, and restores
     `/ram/` state from `/data0/Personal/CRANOS.DAT`.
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


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--efi", required=True, type=Path)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="cranos-personal-vol-") as folder:
        tmp = Path(folder)
        esp = tmp / "esp.img"
        build_image(
            str(args.efi),
            str(esp),
            None,
            self_test=False,
            net_cfg=NET_CFG,
            compact_fat32=True,
        )

        # Boot 0: ESP-only (no separate personal volume) -> personal volume MUST fail closed.
        def boot0_esp_only(port: int) -> None:
            _, req_json = make_client(port)
            st, info = req_json("GET", "/personal/status")
            assert st == 200 and info["available"] is False and info["esp_isolated"] is True, (st, info)
            assert info["root"] is None, info

            st, err = req_json("POST", "/personal/namespace", {"name": "notes", "quota_bytes": 16384})
            assert st == 503 and err["code"] == "no_personal_volume", (st, err)

            st, err = req_json(
                "POST",
                "/personal/write",
                {"ns": "notes", "token": "1", "path": "a.txt", "content": "must not hit esp"},
            )
            assert st == 503 and err["code"] == "no_personal_volume", (st, err)
            print("PASS Boot 0 refused personal-volume storage when only boot ESP is attached", flush=True)

        probe(tmp, esp, exercise=boot0_esp_only)

        # Create a disposable 48 MiB GPT FAT32 personal volume separate from the boot ESP.
        personal_disk = tmp / "cranos_personal.img"
        build_gpt_fat32_data_disk(personal_disk, size_mib=48, label="CRANOS_PERSONAL")
        nvme_personal = (
            "-drive",
            f"id=cranpers,if=none,format=raw,file={personal_disk}",
            "-device",
            "nvme,serial=CRANPERS1,drive=cranpers",
        )

        expected_files: dict[tuple[str, str], tuple[str, int]] = {}
        boot1_tokens: dict[str, str] = {}

        # Boot 1: Separate personal volume isolation, quota exhaustion, recovery & persistence.
        def boot1_personal_volume(port: int) -> None:
            req, req_json = make_client(port)

            st, info = req_json("GET", "/personal/status")
            assert st == 200 and info["available"] is True and info["esp_isolated"] is True, (st, info)
            assert info["root"] == "/data0", info

            # Verify /persist/save routes /ram user state to /data0/Personal/CRANOS.DAT (off boot ESP).
            st, ram_put = req_json("POST", "/ram/reload", {"path": "/ram/personal_note.cs", "content": "return 77;"})
            assert st == 200 and ram_put.get("ok") is True, (st, ram_put)
            st, ps = req_json("POST", "/persist/save", {})
            assert st == 200 and ps["ok"] is True and ps["path"] == "/data0/Personal/CRANOS.DAT", (st, ps)
            st, pstat = req_json("GET", "/persist/status")
            assert st == 200 and pstat["path"] == "/data0/Personal/CRANOS.DAT" and pstat["valid"] is True, (st, pstat)

            # Set whole-volume quota = 40960 B and provision two isolated namespaces.
            st, vq = req_json("POST", "/personal/quota", {"volume_quota_bytes": 40960})
            assert st == 200 and vq["volume_quota_bytes"] == 40960, (st, vq)

            st, ns_notes = req_json(
                "POST",
                "/personal/namespace",
                {"name": "notes", "quota_bytes": 16384, "max_files": 4},
            )
            assert st == 200 and ns_notes["root"] == "/data0" and ns_notes["quota_bytes"] == 16384, (st, ns_notes)
            tok_notes = ns_notes["token"]
            boot1_tokens["notes"] = tok_notes

            st, ns_fin = req_json(
                "POST",
                "/personal/namespace",
                {"name": "finance", "quota_bytes": 16384, "max_files": 4},
            )
            assert st == 200 and ns_fin["root"] == "/data0" and ns_fin["quota_bytes"] == 16384, (st, ns_fin)
            tok_fin = ns_fin["token"]
            boot1_tokens["finance"] = tok_fin
            assert tok_notes != tok_fin

            # Write committed files into both namespaces.
            diary_bytes = ("DIARY-LINE-" * 744).encode("ascii")  # 8184 B
            journal_bytes = ("JRNL-DATA-" * 820).encode("ascii")  # 8200 B -> total 16384 B (exact quota!)
            budget_bytes = b"quarter,net\nQ1,42000\nQ2,51000\n"

            st, w1 = req_json(
                "POST",
                f"/personal/write?ns=notes&token={tok_notes}&path=diary.txt",
                diary_bytes,
            )
            assert st == 200 and w1["full_path"] == "/data0/Personal/ns/notes/diary.txt", (st, w1)
            assert w1["used_bytes"] == len(diary_bytes), w1

            st, w2 = req_json(
                "POST",
                f"/personal/write?ns=notes&token={tok_notes}&path=sub/journal.txt",
                journal_bytes,
            )
            assert st == 200 and w2["used_bytes"] == 16384, (st, w2)

            st, w3 = req_json(
                "POST",
                f"/personal/write?ns=finance&token={tok_fin}&path=budget.csv",
                budget_bytes,
            )
            assert st == 200 and w3["full_path"] == "/data0/Personal/ns/finance/budget.csv", (st, w3)

            # 1. Cross-namespace isolation probes (notes token MUST NOT touch finance).
            st, body = req(
                "GET",
                f"/personal/read?ns=finance&handle_ns=notes&token={tok_notes}&path=budget.csv",
            )
            assert st == 403 and json.loads(body)["code"] == "cross_namespace_denied", (st, body)
            st, body = req("GET", f"/personal/read?ns=finance&token={tok_notes}&path=budget.csv")
            assert st == 403 and json.loads(body)["code"] == "cross_namespace_denied", (st, body)
            st, err = req_json("GET", f"/personal/list?ns=finance&handle_ns=notes&token={tok_notes}")
            assert st == 403 and err["code"] == "cross_namespace_denied", (st, err)
            st, err = req_json(
                "POST",
                f"/personal/write?ns=finance&handle_ns=notes&token={tok_notes}&path=budget.csv",
                b"tampered",
            )
            assert st == 403 and err["code"] == "cross_namespace_denied", (st, err)
            st, err = req_json(
                "POST",
                f"/personal/delete?ns=finance&handle_ns=notes&token={tok_notes}&path=budget.csv",
                {},
            )
            assert st == 403 and err["code"] == "cross_namespace_denied", (st, err)
            st, err = req_json(
                "POST",
                f"/personal/rename?ns=finance&handle_ns=notes&token={tok_notes}&from=budget.csv&to=stolen.csv",
                {},
            )
            assert st == 403 and err["code"] == "cross_namespace_denied", (st, err)

            # 2. Traversal & boot-ESP escape probes inside notes namespace.
            for bad_path in (
                "../finance/budget.csv",
                "sub/../../finance/budget.csv",
                "/data0/Personal/ns/finance/budget.csv",
                "/esp/EFI/cranos/CRANCFG.DAT",
                r"a\..\finance\budget.csv",
                ".hidden",
            ):
                q = urllib.parse.quote(bad_path, safe="")
                st, raw = req("GET", f"/personal/read?ns=notes&token={tok_notes}&path={q}")
                assert st == 400 and json.loads(raw)["code"] == "invalid_path", (bad_path, st, raw)
                st, err = req_json("POST", f"/personal/write?ns=notes&token={tok_notes}&path={q}", b"x")
                assert st == 400 and err["code"] == "invalid_path", (bad_path, st, err)

            # 3. Per-namespace quota exhaustion on notes (currently at exact 16384 / 16384 B).
            st, err = req_json(
                "POST",
                f"/personal/write?ns=notes&token={tok_notes}&path=overflow.txt",
                b"X",
            )
            assert st == 507 and err["code"] == "namespace_quota_exceeded", (st, err)
            assert err["used_bytes"] == 16384 and err["quota_bytes"] == 16384, err

            # Over-quota overwrite of existing committed file MUST preserve diary.txt intact!
            st, err = req_json(
                "POST",
                f"/personal/write?ns=notes&token={tok_notes}&path=diary.txt",
                diary_bytes + b"Z",
            )
            assert st == 507 and err["code"] == "namespace_quota_exceeded", (st, err)

            st, raw_diary = req("GET", f"/personal/read?ns=notes&token={tok_notes}&path=diary.txt")
            assert st == 200 and sha256_hex(raw_diary) == sha256_hex(diary_bytes), (st, len(raw_diary))
            st, raw_jrnl = req("GET", f"/personal/read?ns=notes&token={tok_notes}&path=sub/journal.txt")
            assert st == 200 and sha256_hex(raw_jrnl) == sha256_hex(journal_bytes), (st, len(raw_jrnl))

            # Sibling namespace finance continues operating cleanly while notes is exhausted!
            ledger_bytes = ("FIN-LEDGER-" * 1000).encode("ascii")  # 11000 B
            st, wf = req_json(
                "POST",
                f"/personal/write?ns=finance&token={tok_fin}&path=ledger.csv",
                ledger_bytes,
            )
            assert st == 200 and wf["used_bytes"] == len(budget_bytes) + len(ledger_bytes), (st, wf)

            # 4. Whole-volume quota exhaustion: volume used is 16384 + 11030 = 27414 / 40960 B.
            # Namespace media has its own 32768 B quota, so a 16000 B write fits media's quota
            # but exceeds the 40960 B whole-volume quota!
            st, ns_media = req_json(
                "POST",
                "/personal/namespace",
                {"name": "media", "quota_bytes": 32768, "max_files": 4},
            )
            assert st == 200, (st, ns_media)
            tok_media = ns_media["token"]
            clip_bytes = ("MEDIA-CLIP-" * 1455).encode("ascii")  # 16005 B
            st, err = req_json(
                "POST",
                f"/personal/write?ns=media&token={tok_media}&path=clip.dat",
                clip_bytes,
            )
            assert st == 507 and err["code"] == "volume_quota_exceeded", (st, err)

            # 5. Recovery path A: Delete sub/journal.txt in notes -> immediately unlocks writes!
            st, d_res = req_json(
                "POST",
                f"/personal/delete?ns=notes&token={tok_notes}&path=sub/journal.txt",
                {},
            )
            assert st == 200 and d_res["deleted"] is True and d_res["freed_bytes"] == len(journal_bytes), (st, d_res)
            assert d_res["used_bytes"] == len(diary_bytes), d_res

            recovered_bytes = b"recovered immediately after reclaiming quota!\n"
            st, wr = req_json(
                "POST",
                f"/personal/write?ns=notes&token={tok_notes}&path=recovered.txt",
                recovered_bytes,
            )
            assert st == 200 and wr["used_bytes"] == len(diary_bytes) + len(recovered_bytes), (st, wr)

            # Verify file-count quota exhaustion (notes max_files=4: currently 2 files; add 2 more, 5th fails).
            st, _ = req_json("POST", f"/personal/write?ns=notes&token={tok_notes}&path=f3.txt", b"3")
            assert st == 200
            st, _ = req_json("POST", f"/personal/write?ns=notes&token={tok_notes}&path=f4.txt", b"4")
            assert st == 200
            st, err = req_json("POST", f"/personal/write?ns=notes&token={tok_notes}&path=f5.txt", b"5")
            assert st == 507 and err["code"] == "namespace_file_limit_exceeded", (st, err)
            st, _ = req_json("POST", f"/personal/delete?ns=notes&token={tok_notes}&path=f3.txt", {})
            assert st == 200
            st, _ = req_json("POST", f"/personal/delete?ns=notes&token={tok_notes}&path=f4.txt", {})
            assert st == 200

            # 6. Recovery path B: Raise notes quota (32768 B) + volume quota (65536 B) -> larger writes succeed!
            st, rq = req_json(
                "POST",
                "/personal/quota",
                {"ns": "notes", "quota_bytes": 32768, "volume_quota_bytes": 65536},
            )
            assert st == 200 and rq["quota_bytes"] == 32768 and rq["volume_quota_bytes"] == 65536, (st, rq)

            expanded_bytes = ("EXPANDED-" * 1500).encode("ascii")  # 13500 B -> notes total ~21730 B > old 16384!
            st, we = req_json(
                "POST",
                f"/personal/write?ns=notes&token={tok_notes}&path=expanded.dat",
                expanded_bytes,
            )
            assert st == 200 and we["quota_bytes"] == 32768, (st, we)

            st, wm = req_json(
                "POST",
                f"/personal/write?ns=media&token={tok_media}&path=clip.dat",
                clip_bytes,
            )
            assert st == 200, (st, wm)

            # Intra-namespace rename in finance works and preserves bytes.
            st, rn = req_json(
                "POST",
                f"/personal/rename?ns=finance&token={tok_fin}&from=budget.csv&to=budget_final.csv",
                {},
            )
            assert st == 200 and rn["renamed"] is True, (st, rn)

            expected_files[("notes", "diary.txt")] = (sha256_hex(diary_bytes), len(diary_bytes))
            expected_files[("notes", "recovered.txt")] = (sha256_hex(recovered_bytes), len(recovered_bytes))
            expected_files[("notes", "expanded.dat")] = (sha256_hex(expanded_bytes), len(expanded_bytes))
            expected_files[("finance", "budget_final.csv")] = (sha256_hex(budget_bytes), len(budget_bytes))
            expected_files[("finance", "ledger.csv")] = (sha256_hex(ledger_bytes), len(ledger_bytes))
            expected_files[("media", "clip.dat")] = (sha256_hex(clip_bytes), len(clip_bytes))

            # Clean reboot flushes queued /data0/Personal/CRANOS.DAT before power-off.
            done = CranosClient("127.0.0.1", port).end_session("/reboot", {})
            assert done["done"], done
            deadline = time.monotonic() + 30.0
            log_path = tmp / "serial.log"
            while "[reboot] DMA quiesced" not in log_path.read_text(errors="replace"):
                assert time.monotonic() < deadline, "clean reboot did not quiesce DMA"
                time.sleep(0.05)
            print(
                "PASS Boot 1 isolated private namespaces, enforced per-ns/file/volume quotas, and recovered cleanly",
                flush=True,
            )

        probe(tmp, esp, extra_devices=nvme_personal, exercise=boot1_personal_volume)

        # Raw block-device check: ZERO personal data bytes leaked onto the boot ESP image,
        # while all personal payloads and QUOTA.CFG landed exclusively on the separate personal volume!
        esp_raw = esp.read_bytes()
        pers_raw = personal_disk.read_bytes()
        for marker in (b"CRPV001", b"DIARY-LINE-", b"FIN-LEDGER-", b"MEDIA-CLIP-", b"personal_note.cs"):
            assert marker not in esp_raw, f"personal marker {marker!r} leaked onto boot ESP!"
            assert marker in pers_raw, f"personal marker {marker!r} missing from personal volume!"
        print("PASS Raw image check confirmed zero personal data bytes on boot ESP and full residency on personal volume", flush=True)

        # Boot 2: Cold reboot hydration verifies all files, raised quotas, isolation, and /persist/load!
        def boot2_reboot_verify(port: int) -> None:
            req, req_json = make_client(port)

            st, info = req_json("GET", "/personal/status")
            assert st == 200 and info["available"] is True and info["root"] == "/data0", (st, info)
            assert info["volume_quota_bytes"] == 65536, info
            total_expected = sum(sz for _, sz in expected_files.values())
            assert info["volume_used_bytes"] == total_expected, (info["volume_used_bytes"], total_expected)

            by_ns = {n["name"]: n for n in info["namespaces"]}
            assert set(by_ns.keys()) == {"notes", "finance", "media"}, by_ns
            assert by_ns["notes"]["quota_bytes"] == 32768 and by_ns["notes"]["file_count"] == 3, by_ns["notes"]
            assert by_ns["finance"]["quota_bytes"] == 16384 and by_ns["finance"]["file_count"] == 2, by_ns["finance"]
            assert by_ns["media"]["quota_bytes"] == 32768 and by_ns["media"]["file_count"] == 1, by_ns["media"]

            # Stale previous-boot capability tokens MUST be rejected!
            st, raw = req(
                "GET",
                f"/personal/read?ns=notes&token={boot1_tokens['notes']}&path=diary.txt",
            )
            assert st == 403 and json.loads(raw)["code"] == "cross_namespace_denied", (st, raw)

            # Open fresh post-reboot handles and verify every committed file SHA-256 bit-for-bit!
            tokens = {}
            for name in ("notes", "finance", "media"):
                st, ns_obj = req_json("POST", "/personal/namespace", {"name": name})
                assert st == 200, (name, st, ns_obj)
                tokens[name] = ns_obj["token"]

            for (ns_name, rel_path), (want_sha, want_len) in expected_files.items():
                st, raw = req("GET", f"/personal/read?ns={ns_name}&token={tokens[ns_name]}&path={rel_path}")
                assert st == 200 and len(raw) == want_len and sha256_hex(raw) == want_sha, (
                    ns_name,
                    rel_path,
                    st,
                    len(raw),
                    want_len,
                )

            # Deleted file stays gone across cold reboot.
            st, raw = req("GET", f"/personal/read?ns=notes&token={tokens['notes']}&path=sub/journal.txt")
            assert st == 404 and json.loads(raw)["code"] == "file_not_found", (st, raw)

            # Cross-namespace isolation still enforced post-reboot.
            st, raw = req(
                "GET",
                f"/personal/read?ns=finance&handle_ns=notes&token={tokens['notes']}&path=ledger.csv",
            )
            assert st == 403 and json.loads(raw)["code"] == "cross_namespace_denied", (st, raw)

            # Persisted /ram state restores from /data0/Personal/CRANOS.DAT (never /esp/CRANOS.DAT).
            st, pl = req_json("POST", "/persist/load", {})
            assert st == 200 and pl["ok"] is True and pl["path"] == "/data0/Personal/CRANOS.DAT", (st, pl)
            print(
                f"PASS Boot 2 hydrated 3 namespaces, persisted raised quotas, and verified all {len(expected_files)} files SHA-256 after cold reboot",
                flush=True,
            )

        probe(tmp, esp, extra_devices=nvme_personal, exercise=boot2_reboot_verify)
        print("PERSONAL_VOLUME_QUOTA_PASS", flush=True)


if __name__ == "__main__":
    main()
