#!/usr/bin/env python3
"""Boot a trial kernel and verify rollback after an incomplete update."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import mmap
import os
import shutil
import struct
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic, sleep

from cranos_ctl import CranosClient
from make_usb_image import build_image
from test_boot_timing import check
from test_migration_boot import fill
from test_task_boot import MODEL, probe

NETWORK = "ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3"
WDT_DEVICES = ("-device", "i6300esb,id=wdt0", "-watchdog-action", "reset")
HUNG_KERNEL_BANNER = b"[hung-kernel] entering infinite halt\n"


def build_hung_kernel_elf(total_size: int = 256 * 1024) -> bytes:
    """Build a valid x86-64 higher-half ELF64 kernel that prints a COM1 marker then halts forever."""
    assert total_size >= 256 * 1024
    entry = 0xFFFFFFFF80000000
    # mov edx, 0x3f8; [mov al, <byte>; out dx, al]*; cli; hlt; jmp -3
    code = bytearray(b"\xba\xf8\x03\x00\x00")
    for ch in HUNG_KERNEL_BANNER:
        code.extend((0xB0, ch, 0xEE))
    code.extend(b"\xfa\xf4\xeb\xfc")
    assert len(code) <= 0x1000

    ehdr = struct.pack(
        "<16sHHIQQQIHHHHHH",
        b"\x7fELF\x02\x01\x01" + b"\x00" * 9,
        2,          # ET_EXEC
        0x3E,       # EM_X86_64
        1,          # EV_CURRENT
        entry,
        64,         # e_phoff
        0,          # e_shoff
        0,          # e_flags
        64,         # e_ehsize
        56,         # e_phentsize
        1,          # e_phnum
        0,          # e_shentsize
        0,          # e_shnum
        0,          # e_shstrndx
    )
    phdr = struct.pack(
        "<IIQQQQQQ",
        1,          # PT_LOAD
        5,          # PF_R | PF_X
        0x1000,     # p_offset
        entry,      # p_vaddr
        entry,      # p_paddr
        0x1000,     # p_filesz
        0x1000,     # p_memsz
        0x1000,     # p_align
    )
    img = bytearray(total_size)
    img[0:64] = ehdr
    img[64:120] = phdr
    img[0x1000:0x1000 + len(code)] = code
    return bytes(img)


def run(efi, kernel, app, truncated):
    with TemporaryDirectory() as directory:
        tmp = Path(directory)
        slot = tmp / "trial.elf"
        image = tmp / "boot.img"
        meta = tmp / "SLOTB.MET"
        manifest = tmp / "APPS.TXT"
        manifest.write_text("PACE.ELF Frames\n")
        # Keep the metadata consistent so a partial image reaches the ELF
        # loader. A checksum failure exercises a different rollback path.
        data = kernel.read_bytes()
        if truncated:
            data = data[:256 * 1024]
        slot.write_bytes(data)
        meta.write_text(f"tries=1\npromoted=0\nsize={len(data)}\nsha256={sha256(data).hexdigest()}\n")
        build_image(str(efi), str(image), None, slot_b=str(slot), slot_b_meta=str(meta),
                    extra_esp_files=[("APPS.TXT", str(manifest)), ("PACE.ELF", str(app))],
                    net_cfg=NETWORK)
        log = tmp / "serial.log"
        probe(tmp, image, virtual_clock=True, exercise=lambda port: check(port, log))
        text = log.read_text(errors="replace")
        assert "Booting verified Slot B" in text
        if truncated:
            assert "Slot B ELF failed" in text and "[boot] Active slot=A" in text
        else:
            assert "[boot] Active slot=B watchdog=120s" in text
        print("PASS", "rollback to A" if truncated else "trial B", "launcher and process")


def post(client, route, expected=200, **body):
    start = monotonic()
    status, result = client.post_json(route, body, timeout=120)
    assert status == expected, (route, expected, status, result)
    if route == "/boot/promote" and status == 200:
        print(f"Promotion took {monotonic()-start:.3f} s", flush=True)
    return json.loads(result)


def boot(tmp, image, check_boot, readonly=False, volumes=(), extra_devices=(), allow_reboot=False,
         fast_forward_idle=True):
    def exercise(port):
        client = CranosClient("127.0.0.1", port)
        info = json.loads(client.get("/boot/slots")[0])
        check_boot(client, info)

    probe(tmp, image, virtual_clock=True, esp_readonly=readonly, exercise=exercise,
          volumes=volumes, extra_devices=extra_devices, allow_reboot=allow_reboot,
          fast_forward_idle=fast_forward_idle)


def expect(info, slot, generation, digest, tries=0, trial=False):
    wanted = dict(active_slot=slot, generation=generation, active_kernel_sha256=digest,
                  tries=tries, trial_boot=trial, healthy_trial=trial)
    assert all(info.get(k) == v for k, v in wanted.items()), (wanted, info)
    print("PASS", slot, "generation", generation, "tries", tries, "trial", trial, flush=True)


def locate(image, needle):
    # Only the initial, contiguous fixture uses fixed offsets. Locate the
    # trailer before the kernel copies it into any stable banks.
    with image.open("rb") as f, mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ) as disk:
        offset = disk.find(needle)
        assert offset >= 0 and disk.find(needle, offset + 1) == -1
        return offset


def inject(image, offset, data):
    with image.open("r+b", buffering=0) as f:
        f.seek(offset)
        assert f.write(data) == len(data)
        os.fsync(f.fileno())


def transactions(efi, kernel):
    with TemporaryDirectory() as directory:
        tmp = Path(directory)
        slot, meta, image = (tmp / name for name in ("trial.elf", "SLOTB.MET", "boot.img"))
        # The trailers change the file digest without changing executable code.
        code = kernel.read_bytes()
        first, second, third = [b"cranos-test-generation-" + bytes([i]) for i in range(3)]
        recovery, one, two = [sha256(code + s).hexdigest() for s in (b"", first, second)]
        slot.write_bytes(code + first)
        size = slot.stat().st_size
        meta.write_text(f"tries=0\npromoted=0\nsize={size}\nsha256={one}\n")
        build_image(str(efi), str(image), None, slot_b=str(slot), slot_b_meta=str(meta),
                    net_cfg=NETWORK)
        offset = locate(image, first)

        def arm(client, info):
            post(client, "/boot/promote", 422)
            expect(info, "A", 0, recovery)
            post(client, "/boot/arm_b?tries=2")

        boot(tmp, image, arm)
        boot(tmp, image, lambda c, i: expect(i, "A", 0, recovery, 2), readonly=True)

        def promote_first(client, info):
            expect(info, "B", 1, one, 1, True)
            inject(image, offset, second)
            post(client, "/boot/promote", 422)
            inject(image, offset, first)
            assert post(client, "/boot/promote")["generation"] == 1
            post(client, "/boot/promote", 422)
            print("PASS changed image and duplicate promotion rejected", flush=True)

        boot(tmp, image, promote_first)
        # Residual tries cannot relaunch a committed image. Restaging B must
        # leave Stable intact if the next attempt fails.
        def arm_next(client, info):
            expect(info, "Stable", 1, one)
            assert post(client, "/boot/arm_b")["sha256"] == two

        inject(image, offset, second)
        boot(tmp, image, arm_next)
        boot(tmp, image, lambda c, i: expect(i, "Stable", 1, one, 1), readonly=True)

        def corrupt(client, info):
            expect(info, "B", 2, two, 0, True)
            path = "/esp/EFI/cranos/SLOTB.MET"
            changed = f"tries=1\npromoted=0\nsize={size}\nsha256={two}\n"
            post(client, "/esp/write", path=path, content=changed, confirm=True)
            post(client, "/boot/promote", 422)
            post(client, "/esp/write", path=path, content=changed + "tries=1\n", confirm=True)

        boot(tmp, image, corrupt)
        boot(tmp, image, arm_next)

        def promote_second(client, info):
            expect(info, "B", 2, two, 0, True)
            assert post(client, "/boot/promote")["generation"] == 2

        boot(tmp, image, promote_second)
        inject(image, offset, third)

        def stable_two(client, info):
            expect(info, "Stable", 2, two)
            post(client, "/boot/arm_b")

        def full(client, info):
            expect(info, "B", 3, sha256(code + third).hexdigest(), 0, True)
            error = post(client, "/boot/promote", 422)
            assert "free clusters" in error["error"], error

        boot(tmp, image, stable_two)
        with image.open("r+b") as f, mmap.mmap(f.fileno(), 0) as disk:
            fill(disk)
            disk.flush()
        boot(tmp, image, full)
        boot(tmp, image, lambda c, i: expect(i, "Stable", 2, two))
        # Simulate a torn final commit record. The older bank must survive.
        record = locate(image, b"CRANST01" + (2).to_bytes(8, "little"))
        inject(image, record + 8, b"\x03")

        boot(tmp, image, lambda c, i: expect(i, "Stable", 1, one))
        print("PASS two promotions, failed third trial and damaged commit rollback")


def compatibility(efi, kernel):
    with TemporaryDirectory() as directory:
        tmp = Path(directory)
        slot, meta, image = (tmp / name for name in ("trial.elf", "SLOTB.MET", "boot.img"))
        data = kernel.read_bytes() + b"legacy"
        slot.write_bytes(data)
        digest = sha256(data).hexdigest()

        def fixture(promoted, model=None):
            meta.write_text(f"tries={1-promoted}\npromoted={promoted}\nsize={len(data)}\nsha256={digest}\n")
            build_image(str(efi), str(image), None, slot_b=str(slot), slot_b_meta=str(meta),
                        boot_model=model, net_cfg=NETWORK)

        def migrate(client, info):
            expect(info, "B", 0, digest)
            assert info["promoted"]
            post(client, "/boot/promote", 422)
            post(client, "/boot/arm_b")

        fixture(1)
        offset = locate(image, data[-128:])
        boot(tmp, image, migrate)
        inject(image, offset + 127, b"x")
        def clear(client, info):
            expect(info, "Stable", 1, digest)
            post(client, "/boot/clear_b")

        boot(tmp, image, clear)
        boot(tmp, image, lambda c, i: expect(i, "A", 0, sha256(kernel.read_bytes()).hexdigest()))
        print("PASS legacy B survives its first managed update", flush=True)

        def unhealthy(client, info):
            assert info["active_slot"] == "B" and info["trial_boot"], info
            assert not info["healthy_trial"], info
            post(client, "/boot/promote", 422)

        fixture(0, MODEL)
        boot(tmp, image, unhealthy)
        assert "[MODEL_RECOVERY]" in (tmp / "serial.log").read_text(errors="replace")
        print("PASS startup failure withholds promotion", flush=True)

        def ambiguous(client, info):
            post(client, "/boot/arm_b", 422)
            post(client, "/boot/clear_b", 500)
            unhealthy(client, info)

        fixture(0)
        clone = tmp / "clone.img"
        shutil.copyfile(image, clone)
        boot(tmp, image, ambiguous, volumes=(clone,))
        print("PASS duplicated partition ID refuses slot writes", flush=True)


def boundary(efi, kernel):
    with TemporaryDirectory() as directory:
        tmp = Path(directory)
        slot, meta, image = (tmp / name for name in ("trial.elf", "SLOTB.MET", "boot.img"))
        limit = 128 * 1024 * 1024
        data = kernel.read_bytes().ljust(limit, b"\0")
        digest = sha256(data).hexdigest()
        slot.write_bytes(data)
        meta.write_text(f"tries=1\npromoted=0\nsize={limit}\nsha256={digest}\n")
        build_image(str(efi), str(image), None, slot_b=str(slot), slot_b_meta=str(meta),
                    net_cfg=NETWORK)

        def promote(client, info):
            expect(info, "B", 1, digest, 0, True)
            assert post(client, "/boot/promote")["size"] == limit

        boot(tmp, image, promote)
        boot(tmp, image, lambda c, i: expect(i, "Stable", 1, digest))
        print("PASS 128 MiB candidate, promotion and stable boot")


def watchdog_rollback(efi, kernel):
    """Prove a hung Ring-0 candidate kernel is rescued by real Intel 6300ESB hardware watchdog reset."""
    with TemporaryDirectory() as directory:
        tmp = Path(directory)
        slot, meta, image = (tmp / name for name in ("hung.elf", "SLOTB.MET", "boot.img"))
        hung = build_hung_kernel_elf()
        recovery = sha256(kernel.read_bytes()).hexdigest()
        slot.write_bytes(hung)
        meta.write_text(
            f"tries=1/1\npromoted=0\nsize={len(hung)}\nsha256={sha256(hung).hexdigest()}\n"
        )
        build_image(
            str(efi),
            str(image),
            None,
            slot_b=str(slot),
            slot_b_meta=str(meta),
            trial_watchdog=5,
            net_cfg=NETWORK,
        )

        def after_hw_reset(client, info):
            expect(info, "A", 0, recovery, tries=0, trial=False)
            assert info["hw_watchdog"] == "i6300esb", info
            assert info["hw_watchdog_bdf"] is not None, info
            assert info["hw_watchdog_fired_prev"] is True, info
            # Non-trial Recovery A with no explicit ESP watchdog disarms i6300esb immediately.
            assert info["hw_watchdog_armed"] is False, info
            assert info["watchdog_secs"] == 0, info
            assert info["explicit_watchdog_secs"] == 0, info
            assert info["trial_watchdog_secs"] == 0, info

        boot(tmp, image, after_hw_reset, extra_devices=WDT_DEVICES, allow_reboot=True)
        text = (tmp / "serial.log").read_text(errors="replace")
        markers = [
            "Booting verified Slot B",
            "[cranos-boot] Slot B trial safety watchdog armed: 5s",
            "[cranos-boot] Hardware watchdog i6300esb armed: 5s",
            HUNG_KERNEL_BANNER.decode("ascii").strip(),
            "[cranos-boot] Hardware watchdog i6300esb: previous timeout reset detected",
            "[boot] Active slot=A",
        ]
        pos = -1
        for marker in markers:
            nxt = text.find(marker, pos + 1)
            assert nxt > pos, (marker, text[-2000:])
            pos = nxt

        def after_clean_reboot(client, info):
            expect(info, "A", 0, recovery, tries=0, trial=False)
            assert info["hw_watchdog"] == "i6300esb", info
            assert info["hw_watchdog_fired_prev"] is False, info
            assert info["hw_watchdog_armed"] is False, info

        boot(tmp, image, after_clean_reboot, extra_devices=WDT_DEVICES)
        print("PASS hardware watchdog (i6300esb) rescued hung Ring-0 candidate -> Recovery A + latch cleared", flush=True)


def watchdog_explicit_policy(efi, kernel):
    """Verify explicit ESP watchdog keeps 20 s minimum clamp and survives Slot B promotion."""
    with TemporaryDirectory() as directory:
        tmp = Path(directory)
        slot, meta, image = (tmp / name for name in ("cand.elf", "SLOTB.MET", "boot.img"))
        data = kernel.read_bytes() + b"explicit-wdt-policy-check"
        digest = sha256(data).hexdigest()
        slot.write_bytes(data)
        meta.write_text(f"tries=1/1\npromoted=0\nsize={len(data)}\nsha256={digest}\n")
        # Pass low explicit watchdog=5 (must clamp to 20s) + distinct trial_watchdog=8s.
        build_image(
            str(efi),
            str(image),
            None,
            slot_b=str(slot),
            slot_b_meta=str(meta),
            watchdog=5,
            trial_watchdog=8,
            net_cfg=NETWORK,
        )

        def verify_promote_keeps_explicit(client, info):
            expect(info, "B", 1, digest, tries=0, trial=True)
            assert info["explicit_watchdog_secs"] == 20, info
            assert info["trial_watchdog_secs"] == 8, info
            assert info["watchdog_secs"] == 8, info
            assert info["hw_watchdog"] == "i6300esb", info
            assert info["hw_watchdog_armed"] is True, info
            assert info["hw_watchdog_timeout_secs"] == 8, info
            # Wait >1s to prove active hardware watchdog petting during trial.
            deadline = monotonic() + 3.0
            latest = info
            while monotonic() < deadline and latest["hw_watchdog_pets"] < 1:
                sleep(0.2)
                latest = json.loads(client.get("/boot/slots")[0])
            assert latest["hw_watchdog_pets"] >= 1, latest

            promoted = post(client, "/boot/promote")
            assert promoted["generation"] == 1 and promoted["sha256"] == digest, promoted
            after = json.loads(client.get("/boot/slots")[0])
            # Trial timer ended, explicit 20s hardware & software unattended watchdog preserved!
            assert after["explicit_watchdog_secs"] == 20, after
            assert after["trial_watchdog_secs"] == 0, after
            assert after["watchdog_secs"] == 20, after
            assert after["hw_watchdog_armed"] is True, after
            assert after["hw_watchdog_timeout_secs"] == 20, after

        # The host must reach /boot/slots before the guest idle timeout.
        # Keep both short watchdogs active while the host schedules its requests.
        boot(tmp, image, verify_promote_keeps_explicit, extra_devices=WDT_DEVICES,
             fast_forward_idle=False)
        # Next boot into Stable Gen 1 still honors explicit 20s watchdog (and ignores TRIALWDT).
        def verify_stable_explicit(client, info):
            expect(info, "Stable", 1, digest, tries=0, trial=False)
            assert info["explicit_watchdog_secs"] == 20, info
            assert info["trial_watchdog_secs"] == 0, info
            assert info["watchdog_secs"] == 20, info
            assert info["hw_watchdog_armed"] is True, info
            assert info["hw_watchdog_timeout_secs"] == 20, info

        boot(tmp, image, verify_stable_explicit, extra_devices=WDT_DEVICES,
             fast_forward_idle=False)
        print("PASS explicit ESP watchdog preserved 20s clamp and stayed armed across Slot B promotion", flush=True)


def ten_consecutive_generations(efi, kernel):
    """Stage 5 gate: 10 consecutive trial boots & promotions + ELF-fail, hw-watchdog, & torn-commit rollbacks."""
    with TemporaryDirectory() as directory:
        tmp = Path(directory)
        slot, meta, image = (tmp / name for name in ("trial.elf", "SLOTB.MET", "boot.img"))
        code = kernel.read_bytes()
        recovery = sha256(code).hexdigest()

        def trailer_for(gen: int) -> bytes:
            raw = f"cranos-stage5-gen-{gen:02d}-sentinel!!".encode("ascii")
            assert len(raw) == 31
            return raw + b"\n"

        t0 = trailer_for(0)
        initial = code + t0
        slot.write_bytes(initial)
        meta.write_text(
            f"tries=0/0\npromoted=0\nsize={len(initial)}\nsha256={sha256(initial).hexdigest()}\n"
        )
        build_image(str(efi), str(image), None, slot_b=str(slot), slot_b_meta=str(meta),
                    net_cfg=NETWORK)

        trailer_offset = locate(image, t0)
        elf_start_offset = trailer_offset - len(code)
        with image.open("rb") as f:
            f.seek(elf_start_offset)
            assert f.read(len(initial)) == initial

        digests = {0: recovery}
        for gen in range(1, 11):
            tr = trailer_for(gen)
            dig = sha256(code + tr).hexdigest()
            digests[gen] = dig
            inject(image, trailer_offset, tr)

            prev_slot = "A" if gen == 1 else "Stable"
            prev_gen = gen - 1
            prev_dig = digests[prev_gen]

            def arm_gen(client, info, _ps=prev_slot, _pg=prev_gen, _pd=prev_dig, _dig=dig):
                expect(info, _ps, _pg, _pd, tries=0, trial=False)
                assert info["hw_watchdog"] == "i6300esb", info
                assert info["hw_watchdog_armed"] is False, info
                assert info["hw_watchdog_fired_prev"] is False, info
                armed = post(client, "/boot/arm_b")
                assert armed["sha256"] == _dig, armed

            boot(tmp, image, arm_gen, extra_devices=WDT_DEVICES)

            def verify_and_promote(client, info, _g=gen, _dig=dig):
                expect(info, "B", _g, _dig, tries=0, trial=True)
                assert info["watchdog_secs"] == 120, info
                assert info["explicit_watchdog_secs"] == 0, info
                assert info["trial_watchdog_secs"] == 120, info
                assert info["hw_watchdog"] == "i6300esb", info
                assert info["hw_watchdog_armed"] is True, info
                assert info["hw_watchdog_timeout_secs"] == 120, info
                assert info["hw_watchdog_fired_prev"] is False, info
                if _g == 1:
                    deadline = monotonic() + 3.0
                    latest = info
                    while monotonic() < deadline and latest["hw_watchdog_pets"] < 1:
                        sleep(0.2)
                        latest = json.loads(client.get("/boot/slots")[0])
                    assert latest["hw_watchdog_pets"] >= 1, latest
                promoted = post(client, "/boot/promote")
                assert promoted["generation"] == _g and promoted["sha256"] == _dig, promoted
                after = json.loads(client.get("/boot/slots")[0])
                assert after["hw_watchdog_armed"] is False, after
                assert after["hw_watchdog_timeout_secs"] == 0, after
                assert after["watchdog_secs"] == 0, after
                assert after["trial_watchdog_secs"] == 0, after

            boot(tmp, image, verify_and_promote, extra_devices=WDT_DEVICES)

        # Confirm Stable Gen 10 boots cleanly.
        boot(
            tmp,
            image,
            lambda c, i: expect(i, "Stable", 10, digests[10], tries=0, trial=False),
            extra_devices=WDT_DEVICES,
        )
        print("PASS 10/10 consecutive trial boots and promotions (gen 1..=10) with i6300esb arm/pet/disarm", flush=True)

        # Injected boot failure after Gen 10: bad ELF PHDR (zero loadable segments) signed & armed -> rollback to Stable Gen 10.
        bad_elf = bytearray(len(initial))
        bad_elf[0:64] = build_hung_kernel_elf(len(initial))[0:64]
        # Set e_phnum = 0 so boot_slots::describe accepts ELF magic/machine/size but cranos-boot ELF loader fails.
        struct.pack_into("<H", bad_elf, 56, 0)
        inject(image, elf_start_offset, bytes(bad_elf))
        bad_digest = sha256(bad_elf).hexdigest()

        def arm_bad(client, info):
            expect(info, "Stable", 10, digests[10])
            armed = post(client, "/boot/arm_b")
            assert armed["sha256"] == bad_digest, armed

        boot(tmp, image, arm_bad, extra_devices=WDT_DEVICES)
        boot(
            tmp,
            image,
            lambda c, i: expect(i, "Stable", 10, digests[10], tries=0, trial=False),
            extra_devices=WDT_DEVICES,
        )
        bad_log = (tmp / "serial.log").read_text(errors="replace")
        assert "Booting verified Slot B" in bad_log and "Slot B ELF failed" in bad_log, bad_log[-1500:]
        print("PASS Gen 11 injected ELF failure rolled back cleanly to Stable Gen 10", flush=True)

        # Injected hung Ring-0 Gen 11 kernel -> real i6300esb 5s hardware reset -> rollback to Stable Gen 10.
        hung_gen11 = build_hung_kernel_elf(len(initial))
        hung_digest = sha256(hung_gen11).hexdigest()
        inject(image, elf_start_offset, hung_gen11)

        def arm_hung(client, info):
            expect(info, "Stable", 10, digests[10])
            post(client, "/esp/write", path="/esp/EFI/cranos/TRIALWDT", content="5\n", confirm=True)
            armed = post(client, "/boot/arm_b")
            assert armed["sha256"] == hung_digest, armed

        boot(tmp, image, arm_hung, extra_devices=WDT_DEVICES)

        def after_gen11_wdt(client, info):
            expect(info, "Stable", 10, digests[10], tries=0, trial=False)
            assert info["hw_watchdog"] == "i6300esb", info
            assert info["hw_watchdog_fired_prev"] is True, info
            assert info["hw_watchdog_armed"] is False, info
            assert info["watchdog_secs"] == 0, info
            post(client, "/esp/write", path="/esp/EFI/cranos/TRIALWDT", content="0\n", confirm=True)

        boot(tmp, image, after_gen11_wdt, extra_devices=WDT_DEVICES, allow_reboot=True)
        wdt_log = (tmp / "serial.log").read_text(errors="replace")
        assert HUNG_KERNEL_BANNER.decode("ascii").strip() in wdt_log, wdt_log[-1500:]
        assert "previous timeout reset detected" in wdt_log, wdt_log[-1500:]
        print("PASS Gen 11 hung Ring-0 kernel rescued by i6300esb hardware reset -> Stable Gen 10", flush=True)

        # Clean reboot verifies latch cleared; then corrupt Stable Gen 10 commit record -> fallback to Stable Gen 9.
        def check_latch_clear(client, info):
            expect(info, "Stable", 10, digests[10])
            assert info["hw_watchdog_fired_prev"] is False and info["hw_watchdog_armed"] is False, info

        boot(tmp, image, check_latch_clear, extra_devices=WDT_DEVICES)
        rec10 = locate(image, b"CRANST01" + (10).to_bytes(8, "little"))
        inject(image, rec10 + 8, b"\x0b")
        boot(
            tmp,
            image,
            lambda c, i: expect(i, "Stable", 9, digests[9], tries=0, trial=False),
            extra_devices=WDT_DEVICES,
        )
        print("PASS torn Gen 10 commit rolled back cleanly to preserved Stable Gen 9", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("--efi", "--kernel", "--app"):
        parser.add_argument(flag, required=True, type=Path)
    parser.add_argument("--boundary", action="store_true", help="also test a 128 MiB candidate")
    parser.add_argument(
        "--ten-gen",
        action="store_true",
        help="run 10 consecutive trial boots/promotions plus ELF, hw-watchdog, and torn-commit rollbacks",
    )
    selection = parser.add_mutually_exclusive_group()
    selection.add_argument(
        "--group", choices=("all", "updates", "compatibility"), default="all",
        help="split the default boot cases across CI jobs (default: all)",
    )
    selection.add_argument(
        "--ten-gen-only",
        action="store_true",
        help="run ONLY the 10-consecutive-generations + rollback matrix",
    )
    args = parser.parse_args()
    if args.ten_gen_only:
        ten_consecutive_generations(args.efi, args.kernel)
    else:
        if args.group in ("all", "updates"):
            update_tasks = (
                lambda: transactions(args.efi, args.kernel),
                lambda: watchdog_rollback(args.efi, args.kernel),
                lambda: watchdog_explicit_policy(args.efi, args.kernel),
                lambda: run(args.efi, args.kernel, args.app, False),
                lambda: run(args.efi, args.kernel, args.app, True),
            )
            with ThreadPoolExecutor(max_workers=2) as pool:
                for fut in [pool.submit(fn) for fn in update_tasks]:
                    fut.result()
        if args.group in ("all", "compatibility"):
            compatibility(args.efi, args.kernel)
        if args.ten_gen:
            ten_consecutive_generations(args.efi, args.kernel)
        if args.boundary:
            boundary(args.efi, args.kernel)
