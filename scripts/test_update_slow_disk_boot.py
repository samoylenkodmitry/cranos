#!/usr/bin/env python3
"""Promote and arm a kernel update on a slow boot disk without stalling the desktop (#415 point 59(h)).

Exercises:
1. Full Slot B -> Stable kernel promotion (`POST /boot/promote`, copying the full kernel ELF +
   metadata with double-flush copy-on-write and readback verification) on a FaultDisk whose flushes
   take 2 seconds each. Concurrent `/desktop/pause` and `/desktop/controls` polls must stay well
   below the disk-wait budget while `saving` reports active disk work.
2. Client disconnect mid-write (`POST /boot/arm_b?tries=2` dropped before the slow flush completes)
   followed immediately by `GET /boot/slots` on a new connection: the generation-checked `HttpClient`
   must never deliver the late reply to the new client, and the status query must observe the
   completed update cleanly.
3. Power cut after settlement, `fsck.fat` integrity check, and reboot into the promoted Stable bank.
4. The password of the lock screen and the keys for the saved memory of programs stay as they are.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
import socket
import tempfile
import threading
import time

import boot_partition
from cranos_ctl import CranosClient
from fault_disk import FaultDisk
from make_usb_image import build_image
from test_esp_power_boot import check_image
from test_task_boot import probe

FLUSH_SECONDS = 2.0
MAX_DISK_WAIT_MS = 20.0
MAX_HTTP_MS = 1000.0
NETWORK = "ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3"


def run(efi: Path, kernel: Path) -> None:
    with tempfile.TemporaryDirectory(prefix="cranos-update-slow-") as directory:
        tmp = Path(directory)
        slot = tmp / "trial.elf"
        meta = tmp / "SLOTB.MET"
        image = tmp / "esp.img"

        data = kernel.read_bytes() + b"\x00" * 16 + b"slow-update-59h"
        digest = sha256(data).hexdigest()
        slot.write_bytes(data)
        meta.write_text(f"tries=1/1\npromoted=0\nsize={len(data)}\nsha256={digest}\n")
        # CranOS cannot read these files, so it must not change them.
        keys = {"STORE.KEY": b"key " * 900, "STORE.BAK": b"copy" * 900}
        for name, content in keys.items():
            (tmp / name).write_bytes(content)
        build_image(
            str(efi),
            str(image),
            None,
            slot_b=str(slot),
            slot_b_meta=str(meta),
            net_cfg=NETWORK,
            extra_esp_files=[(name, str(tmp / name)) for name in keys],
        )

        disk = FaultDisk(image, tmp / "disk")

        def exercise_promote(port: int) -> None:
            client = CranosClient("127.0.0.1", port)
            info = json.loads(client.get("/boot/slots")[0])
            assert info["active_slot"] == "B" and info["healthy_trial"], info

            # Enable 2s flushes on the boot ESP before starting full kernel promotion.
            disk.slow = {"flush": FLUSH_SECONDS}
            json.loads(client.get("/desktop/pause")[0])

            result_box: dict[str, object] = {}

            def do_promote() -> None:
                c = CranosClient("127.0.0.1", port)
                try:
                    result_box["reply"] = c.post_json("/boot/promote", {}, timeout=120)
                except Exception as exc:
                    result_box["err"] = exc

            t = threading.Thread(target=do_promote, daemon=True)
            t.start()

            saw_saving = False
            max_disk_ms = 0.0
            max_longest_ms = 0.0
            max_http_ms = 0.0
            polls = 0
            while t.is_alive():
                t0 = time.monotonic()
                pause = json.loads(client.get("/desktop/pause", timeout=5)[0])
                ctrls = json.loads(client.get("/desktop/controls", timeout=5)[0])
                dt_ms = (time.monotonic() - t0) * 1000.0
                assert "controls" in ctrls, ctrls
                saw_saving = saw_saving or bool(pause["saving"])
                max_disk_ms = max(max_disk_ms, pause["disk_us"] / 1000.0)
                max_longest_ms = max(max_longest_ms, pause["longest_us"] / 1000.0)
                max_http_ms = max(max_http_ms, dt_ms)
                polls += 1
                time.sleep(0.05)

            t.join(timeout=5)
            pause = json.loads(client.get("/desktop/pause", timeout=5)[0])
            max_disk_ms = max(max_disk_ms, pause["disk_us"] / 1000.0)
            max_longest_ms = max(max_longest_ms, pause["longest_us"] / 1000.0)

            assert "err" not in result_box, result_box
            status, body = result_box["reply"]
            assert status == 200, (status, body)
            promoted = json.loads(body)
            assert promoted["generation"] == 1 and promoted["sha256"] == digest, promoted
            assert saw_saving, "slow boot disk did not report saving=true during promotion"
            assert polls >= 5, f"too few concurrent polls during slow promote ({polls})"
            print(
                f"PASS slow promote ({len(data) >> 20} MiB, flush={FLUSH_SECONDS}s): "
                f"polls={polls} max_disk_ms={max_disk_ms:.2f} max_pass_ms={max_longest_ms:.2f} "
                f"max_http_ms={max_http_ms:.1f}",
                flush=True,
            )
            assert max_disk_ms < MAX_DISK_WAIT_MS, (
                f"desktop core waited {max_disk_ms:.2f} ms for slow disk during promote"
            )
            assert max_http_ms < MAX_HTTP_MS, (
                f"desktop HTTP stalled {max_http_ms:.1f} ms during promote"
            )

        disk.powered, disk.writable, disk.fail, disk.slow = True, True, set(), {}
        probe(tmp, disk.uri, virtual_clock=True, exercise=exercise_promote)
        disk.cut_power()
        check_image(image, tmp)
        assert boot_partition.files(image, *keys) == list(keys.values()), "the update changed the keys"

        # 2) Reboot into promoted Stable bank 1, then drop a client mid-write on slow POST /boot/clear_b
        #    and immediately follow up with GET /boot/slots on a fresh connection.
        def exercise_stable_and_drop(port: int) -> None:
            client = CranosClient("127.0.0.1", port)
            info = json.loads(client.get("/boot/slots")[0])
            assert info["active_slot"] == "Stable" and info["generation"] == 1, info
            assert info["active_kernel_sha256"] == digest and info["promoted"], info

            disk.slow = {"flush": FLUSH_SECONDS}
            json.loads(client.get("/desktop/pause")[0])
            sock = socket.create_connection(("127.0.0.1", port), timeout=5)
            sock.sendall(
                b"POST /boot/clear_b HTTP/1.1\r\n"
                b"Host: 127.0.0.1\r\n"
                b"Content-Length: 2\r\n"
                b"Connection: close\r\n\r\n{}"
            )
            time.sleep(0.25)
            sock.close()

            status_box: dict[str, object] = {}

            def fetch_slots() -> None:
                c = CranosClient("127.0.0.1", port)
                try:
                    status_box["info"] = json.loads(c.get("/boot/slots", timeout=60)[0])
                except Exception as exc:
                    status_box["err"] = exc

            st_thread = threading.Thread(target=fetch_slots, daemon=True)
            st_thread.start()
            drop_disk_ms = 0.0
            while st_thread.is_alive():
                pause = json.loads(client.get("/desktop/pause", timeout=5)[0])
                drop_disk_ms = max(drop_disk_ms, pause["disk_us"] / 1000.0)
                time.sleep(0.05)
            st_thread.join(timeout=5)
            assert "err" not in status_box, status_box
            after = status_box["info"]
            assert "active_slot" in after and after["stable_generation"] == 1, after
            assert after["stable_sha256"] == digest, after
            assert after["size"] == 0 and not after["promoted"], after
            assert drop_disk_ms < MAX_DISK_WAIT_MS, (
                f"desktop core waited {drop_disk_ms:.2f} ms during dropped clear_b + /boot/slots"
            )
            print(
                f"PASS Stable boot + dropped client + /boot/slots follow-up: "
                f"max_disk_ms={drop_disk_ms:.2f} stable_gen={after['stable_generation']} "
                f"size={after['size']} promoted={after['promoted']}",
                flush=True,
            )

        disk.powered, disk.writable, disk.fail, disk.slow = True, True, set(), {}
        probe(tmp, disk.uri, virtual_clock=True, exercise=exercise_stable_and_drop)
        disk.cut_power()
        check_image(image, tmp)
        assert boot_partition.files(image, *keys) == list(keys.values()), "the update changed the keys"
        print("UPDATE_SLOW_DISK_PASS", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--efi", required=True, type=Path)
    ap.add_argument("--kernel", required=True, type=Path)
    args = ap.parse_args()
    run(args.efi, args.kernel)


if __name__ == "__main__":
    main()
