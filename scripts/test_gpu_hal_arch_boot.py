#!/usr/bin/env python3
"""Live QEMU/KVM gate verifying NVIDIA Turing/Ampere/Ada GSP-RM 570.144 HAL class tables and QMD v03_00."""
import argparse
import json
import tempfile
from pathlib import Path

from cranos_ctl import CranosClient
from make_usb_image import build_image
from test_task_boot import probe


def exercise(port: int) -> None:
    client = CranosClient("127.0.0.1", port)

    raw_hal, _ = client.get("/gpu/hal")
    hal = json.loads(raw_hal.decode())
    assert hal.get("gsp_rm_version") == "570.144", hal

    code, raw_self = client.post_json("/gpu/hal/arch_selftest", {})
    assert code == 200, (code, raw_self)
    res = json.loads(raw_self)
    assert res["ok"] is True, res
    assert res["gsp_rm_version"] == "570.144", res
    assert res["hal_self_check_ok"] is True, res
    assert res["boot0_decode_ok"] is True, res
    assert res["firmware_profiles_ok"] is True, res
    assert res["class_tables_ok"] is True, res
    assert res["sm86_qmd_v03_00_ok"] is True, res
    assert res["sm89_qmd_v03_00_ok"] is True, res
    assert res["sm75_rejected_v03_00"] is True, res
    assert res["sm75_compute"] == "0xc5c0", res
    assert res["sm86_compute"] == "0xc7c0", res
    assert res["sm89_compute"] == "0xc9c0", res
    assert res["sm86_pcas_method"] == "0x02c0", res
    assert res["sm89_pcas_method"] == "0x02c0", res

    print(
        f"PASS gpu_hal multi-arch gate: gsp={res['gsp_rm_version']} "
        f"sm75={res['sm75_compute']} sm86={res['sm86_compute']} sm89={res['sm89_compute']} "
        f"qmd_v03_00=(sm86:{res['sm86_qmd_v03_00_ok']},sm89:{res['sm89_qmd_v03_00_ok']})",
        flush=True,
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--efi", required=True, type=Path)
    args = p.parse_args()
    with tempfile.TemporaryDirectory(prefix="cranos-gpu-hal-arch-") as d:
        tmp = Path(d)
        image = tmp / "esp.img"
        build_image(
            str(args.efi),
            str(image),
            None,
            net_cfg="ip=10.0.2.15 mask=255.255.255.0 gw=10.0.2.2 dns=10.0.2.3",
        )
        probe(tmp, image, exercise=exercise)


if __name__ == "__main__":
    main()
