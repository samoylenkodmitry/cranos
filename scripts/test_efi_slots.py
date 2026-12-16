#!/usr/bin/env python3
"""Boot a trial kernel and verify rollback after an incomplete update."""
import argparse
import json
import mmap
import os
import shutil
from hashlib import sha256
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

from cranos_ctl import CranosClient
from make_usb_image import build_image
from test_boot_timing import check
from test_migration_boot import fill
from test_task_boot import MODEL, probe

NETWORK = "ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3"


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


def boot(tmp, image, check_boot, readonly=False, volumes=()):
    def exercise(port):
        client = CranosClient("127.0.0.1", port)
        info = json.loads(client.get("/boot/slots")[0])
        check_boot(client, info)

    probe(tmp, image, virtual_clock=True, esp_readonly=readonly, exercise=exercise, volumes=volumes)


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


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for flag in ("--efi", "--kernel", "--app"):
        parser.add_argument(flag, required=True, type=Path)
    parser.add_argument("--boundary", action="store_true", help="also test a 128 MiB candidate")
    args = parser.parse_args()
    for truncated in (False, True):
        run(args.efi, args.kernel, args.app, truncated)
    transactions(args.efi, args.kernel)
    compatibility(args.efi, args.kernel)
    if args.boundary:
        boundary(args.efi, args.kernel)
