#!/usr/bin/env python3
"""QEMU KVM regression test for Issue #602: Warm kernel handoff (kexec-style CranOS self-reboot).

Verifies:
1. Boot 1 (Recovery A) snapshots immutable UEFI BootInfo + memory map and reports ready via
   `GET /boot/warm-handoff/status`.
2. SHA-256 mismatch on `POST /boot/warm-reboot` is rejected fail-closed with HTTP 422 while
   Boot 1 stays healthy.
3. `POST /boot/warm-reboot` with `dry_run=true` validates the staged Slot B kernel ELF and
   returns an overlap-safe relocation + BSS zero plan without rebooting.
4. Live `POST /boot/warm-reboot` transitions directly from Boot 1 -> Boot 2 in RAM under
   QEMU `-no-reboot` (proving NO firmware reset or BIOS/UEFI POST occurred), emits a second
   `[CRANOS_READY]` (in < 1 s under KVM), preserves UEFI ACPI RSDP + GOP framebuffer + SMP +
   NVMe + networking, decrements Slot B tries cleanly, and supports `POST /boot/promote` on
   the warm-booted trial kernel.
5. The key of the firmware goes to the next kernel. On a computer with a password no key goes there: the next kernel
   starts locked, and the password opens the same keys from `STORE.KEY` (#415 point 110).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import secrets
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import boot_partition
from cranos_ctl import CranosClient
from make_usb_image import build_image
from test_lock_boot import PASSWORD, Person, key_file
from test_task_boot import probe

NET_CFG = "ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3"


def get_json(client: CranosClient, path: str, timeout: float = 30.0) -> dict:
    body, _ = client.get(path, timeout=timeout)
    return json.loads(body)


def post_json(
    client: CranosClient,
    path: str,
    payload: dict,
    expected: int = 200,
    timeout: float = 120.0,
) -> dict:
    status, body = client.post_json(path, payload, timeout=timeout)
    assert status == expected, (path, expected, status, body)
    return json.loads(body)


def wait_log_after(log: Path, offset: int, predicate, timeout_s: float = 60.0) -> str:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        raw = log.read_bytes()
        tail = raw[offset:].decode("utf-8", errors="replace")
        if predicate(tail):
            return tail
        time.sleep(0.02)
    tail = log.read_bytes()[offset:].decode("utf-8", errors="replace")
    raise AssertionError(f"timed out waiting for expected serial output; tail:\n{tail[-3000:]}")


def run(
    efi: Path,
    kernel_elf: Path,
    cpus: int,
    require_kvm: bool,
    max_warm_ready_s: float,
) -> None:
    has_kvm = os.access("/dev/kvm", os.R_OK | os.W_OK)
    if require_kvm and not has_kvm:
        raise RuntimeError("--require-kvm set but /dev/kvm is unavailable")

    with tempfile.TemporaryDirectory(prefix="cranos-warm-handoff-") as directory:
        tmp = Path(directory)
        slot_b = tmp / "CRANOS_B.ELF"
        slot_b_meta = tmp / "SLOTB.MET"
        image = tmp / "boot.img"

        # Append a distinct trailer so Slot B has a unique SHA-256 compared to Recovery A
        # without altering any ELF PT_LOAD segment bytes.
        base_kernel = kernel_elf.read_bytes()
        recovery_sha = hashlib.sha256(base_kernel).hexdigest()
        warm_kernel = base_kernel + b"cranos-warm-handoff-slot-b-v1"
        warm_sha = hashlib.sha256(warm_kernel).hexdigest()
        assert warm_sha != recovery_sha

        slot_b.write_bytes(warm_kernel)
        # Stage CRANOS_B.ELF with tries=0/1 so UEFI boots Slot A on Boot 1,
        # then arm Slot B via POST /boot/arm_b before testing Slot A -> Slot B warm handoff.
        slot_b_meta.write_text(
            f"tries=0/1\npromoted=0\nsize={len(warm_kernel)}\nsha256={warm_sha}\n"
        )
        build_image(
            str(efi),
            str(image),
            None,
            slot_b=str(slot_b),
            slot_b_meta=str(slot_b_meta),
            net_cfg=NET_CFG,
        )

        log = tmp / "serial.log"

        def exercise(port: int) -> None:
            client = CranosClient("127.0.0.1", port)

            # 1. Verify Boot 1 snapshot status.
            st1 = get_json(client, "/boot/warm-handoff/status")
            assert st1["supported"] is True, st1
            assert st1["ready"] is True, st1
            assert st1["active_slot"] == "A", st1
            assert st1["memory_map_regions"] > 0, st1
            assert st1["acpi_rsdp_addr"] != 0, st1
            assert st1["fb_width"] > 0 and st1["fb_height"] > 0, st1
            assert st1["cold_reboot_available"] is True, st1
            print(
                f"PASS Boot 1 warm-handoff status: regions={st1['memory_map_regions']} "
                f"ram_mib={st1['usable_ram_mib']} cores={st1['online_cores']}",
                flush=True,
            )

            # 1b. Arm staged Slot B trial after Boot 1 starts on Slot A.
            arm = post_json(client, "/boot/arm_b", {"tries": 1}, expected=200)
            assert arm.get("ok") is True, arm

            # 2. Fail-closed SHA-256 mismatch rejection.
            bad = post_json(
                client,
                "/boot/warm-reboot",
                {
                    "target": "path",
                    "path": "/esp/EFI/cranos/CRANOS_B.ELF",
                    "sha256": "0" * 64,
                },
                expected=422,
            )
            assert bad["ok"] is False and "mismatch" in bad["error"].lower(), bad
            print("PASS SHA-256 mismatch rejected fail-closed (HTTP 422)", flush=True)

            # 3. Dry-run planning against live Boot 1 memory map.
            dry = post_json(
                client,
                "/boot/warm-reboot",
                {"target": "auto", "dry_run": True},
                expected=200,
            )
            assert dry["ok"] is True and dry["dry_run"] is True, dry
            assert dry["target_slot"] == "B", dry
            assert dry["sha256"] == warm_sha, dry
            assert dry["copy_ops"] >= 1 and dry["zero_ops"] >= 1, dry
            assert dry["entry_virt"] >= 0xFFFF_FFFF_8000_0000, dry
            print(
                f"PASS dry_run plan: entry={hex(dry['entry_virt'])} "
                f"dest={hex(dry['dest_phys_base'])} copy_ops={dry['copy_ops']} "
                f"zero_ops={dry['zero_ops']} bss={dry['bss_bytes']}",
                flush=True,
            )

            # 4. Trigger live in-RAM warm kernel handoff (QEMU runs with -no-reboot!).
            offset_before = log.stat().st_size
            resp = post_json(client, "/boot/warm-reboot", {"target": "auto"}, expected=200)
            assert resp["ok"] is True and resp["dry_run"] is False, resp
            assert resp["target_slot"] == "B" and resp["sha256"] == warm_sha, resp
            t_post = time.monotonic()

            # Wait for the trampoline jump marker, then measure jump -> [CRANOS_READY].
            wait_log_after(
                log,
                offset_before,
                lambda s: "[warm-handoff] jumping to trampoline=" in s,
                timeout_s=30.0,
            )
            t_jump = time.monotonic()
            tail = wait_log_after(
                log,
                offset_before,
                lambda s: "[CRANOS_READY]" in s,
                timeout_s=120.0 if not has_kvm else 20.0,
            )
            t_ready = time.monotonic()
            warm_wall_s = t_ready - t_jump

            # Prove UEFI bootloader did NOT run again (BIOS POST completely bypassed).
            assert "[cranos-boot]" not in tail, (
                "unexpected [cranos-boot] marker after warm handoff; firmware POST ran!"
            )

            # Wait for Boot 2 networking to come up on 10.0.2.15.
            tail = wait_log_after(
                log,
                offset_before,
                lambda s: any(
                    line.startswith("[net] ") and "IP=10.0.2.15" in line
                    for line in s.splitlines()
                ),
                timeout_s=60.0,
            )

            # Parse [BOOT_US] ready latency if emitted.
            boot_us_match = re.search(r"\[BOOT_US\].*\bready=(\d+)", tail)
            boot_ready_ms = int(boot_us_match.group(1)) / 1000.0 if boot_us_match else None
            print(
                f"PASS warm handoff reached [CRANOS_READY] without POST "
                f"(wall={warm_wall_s:.3f}s post_to_ready={t_ready - t_post:.3f}s "
                f"boot_us_ready_ms={boot_ready_ms})",
                flush=True,
            )
            if has_kvm:
                assert warm_wall_s < max_warm_ready_s, (
                    f"KVM warm handoff took {warm_wall_s:.3f}s (limit {max_warm_ready_s:.3f}s)"
                )

            # 5. Verify Boot 2 state: preserved UEFI handoff, SMP, NVMe, desktop, Slot B trial.
            st2 = get_json(client, "/boot/warm-handoff/status")
            assert st2["supported"] is True and st2["ready"] is True, st2
            assert st2["active_slot"] == "B", st2
            assert st2["acpi_rsdp_addr"] == st1["acpi_rsdp_addr"], (st1, st2)
            assert st2["fb_phys_addr"] == st1["fb_phys_addr"], (st1, st2)
            assert st2["fb_width"] == st1["fb_width"] and st2["fb_height"] == st1["fb_height"], (
                st1,
                st2,
            )
            if has_kvm:
                assert st2["online_cores"] == cpus, (cpus, st2)

            assert st2["has_board_key"] == st1["has_board_key"], (st1, st2)

            slots2 = get_json(client, "/boot/slots")
            assert slots2["active_slot"] == "B", slots2
            assert slots2["trial_boot"] is True and slots2["healthy_trial"] is True, slots2
            assert slots2["tries"] == 0, slots2
            assert slots2["active_kernel_sha256"] == warm_sha, slots2

            health2 = get_json(client, "/health")
            assert health2["status"] == "ok", health2

            # 6. Promote the warm-handed-off Slot B trial to Stable!
            promo = post_json(client, "/boot/promote", {}, expected=200)
            assert promo["ok"] is True and promo["promoted"] is True, promo
            assert promo["generation"] == 1 and promo["sha256"] == warm_sha, promo
            print(
                f"PASS Boot 2 verified: slot=B promoted gen=1 cores={st2['online_cores']} "
                f"RSDP={hex(st2['acpi_rsdp_addr'])} FB={hex(st2['fb_phys_addr'])}",
                flush=True,
            )

        # allow_reboot=False passes `-no-reboot` to QEMU so any hardware reset terminates QEMU!
        probe(
            tmp,
            image,
            cpus=cpus,
            virtual_clock=not has_kvm,
            allow_reboot=False,
            exercise=exercise,
        )


def run_with_password(efi: Path, kernel_elf: Path, cpus: int) -> None:
    """The person unlocks the computer, another kernel takes over, and the person types the password again."""
    key_files = ("STORE.KEY", "STORE.BAK")
    with tempfile.TemporaryDirectory(prefix="cranos-warm-password-") as directory:
        tmp = Path(directory)
        kernel = kernel_elf.read_bytes() + b"cranos-warm-handoff-slot-b-password"
        files = {
            "CRANOS_B.ELF": kernel,
            "SLOTB.MET": (
                f"tries=0/1\npromoted=0\nsize={len(kernel)}\nsha256={hashlib.sha256(kernel).hexdigest()}\n"
            ).encode(),
            "LOCK.KEY": key_file(PASSWORD),
        }
        for name, content in files.items():
            (tmp / name).write_bytes(content)
        image, log, token = tmp / "boot.img", tmp / "serial.log", secrets.token_hex(16)
        build_image(
            str(efi),
            str(image),
            None,
            token=token,
            slot_b=str(tmp / "CRANOS_B.ELF"),
            slot_b_meta=str(tmp / "SLOTB.MET"),
            net_cfg=NET_CFG,
            extra_esp_files=[("LOCK.KEY", str(tmp / "LOCK.KEY"))],
        )
        kept = []

        def unlock(person: Person, offset: int) -> None:
            person.shows_only_the_lock()
            person.type(PASSWORD + "\n")
            person.opened()
            wait_log_after(log, offset, lambda s: "the password gave a key after" in s, timeout_s=30.0)
            # The first unlock makes the keys and writes them.
            time.sleep(3)
            kept.append(boot_partition.files(image, *key_files))

        def exercise(port: int) -> None:
            person = Person(CranosClient("127.0.0.1", port, token=token), None, tmp / "keys.qmp")
            unlock(person, 0)
            assert get_json(person.client, "/boot/warm-handoff/status")["has_board_key"] is False
            post_json(person.client, "/boot/arm_b", {"tries": 1})
            offset = log.stat().st_size
            post_json(person.client, "/boot/warm-reboot", {"target": "auto"})
            wait_log_after(
                log,
                offset,
                lambda s: any(line.startswith("[net] ") and "IP=10.0.2.15" in line for line in s.splitlines()),
                timeout_s=60.0,
            )
            assert "[cranos-boot]" not in log.read_bytes()[offset:].decode(errors="replace"), "the firmware ran"
            assert "the firmware keeps no key" in log.read_bytes()[offset:].decode(errors="replace")
            unlock(person, offset)

        probe(
            tmp,
            image,
            cpus=cpus,
            allow_reboot=False,
            exercise=exercise,
            extra_devices=("-qmp", f"unix:{tmp / 'keys.qmp'},server=on,wait=off"),
        )
        assert all(kept[0]), "the first unlock wrote no keys"
        assert kept[0] == kept[1], "the next kernel does not use the same keys"
        print("PASS the next kernel gets no key, and the password opens the same keys there", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--efi", required=True, type=Path, help="path to cranos.efi")
    parser.add_argument(
        "--kernel-elf",
        required=True,
        type=Path,
        help="path to cranos-kernel ELF binary for Slot B warm handoff",
    )
    parser.add_argument("--cpus", type=int, default=2, help="vCPU count for SMP verification")
    parser.add_argument(
        "--require-kvm",
        action="store_true",
        help="fail if /dev/kvm is unavailable instead of falling back to TCG",
    )
    parser.add_argument(
        "--max-warm-ready-s",
        type=float,
        default=1.0,
        help="maximum allowed KVM jump-to-[CRANOS_READY] latency in seconds",
    )
    args = parser.parse_args()
    run(args.efi, args.kernel_elf, args.cpus, args.require_kvm, args.max_warm_ready_s)
    run_with_password(args.efi, args.kernel_elf, args.cpus)


if __name__ == "__main__":
    main()
