#!/usr/bin/env python3
"""Live QEMU/KVM + C ICD host-loopback gate for clean-room paravirtual Vulkan-over-vsock (PVVK v1)."""
import argparse
import json
import subprocess
import tempfile
from pathlib import Path

from cranos_ctl import CranosClient
from make_usb_image import build_image
from test_task_boot import probe

REPO_ROOT = Path(__file__).resolve().parent.parent


def run_c_icd_host_test(tmp: Path) -> str:
    src = REPO_ROOT / "scripts" / "cranos_pv_vk_icd.c"
    manifest = REPO_ROOT / "scripts" / "cranos_pv_vk_icd.json"
    icd_json = json.loads(manifest.read_text())
    assert icd_json["ICD"]["api_version"] == "1.0.0", icd_json

    exe = tmp / "cranos_pv_vk_icd_test"
    subprocess.run(
        ["cc", "-O2", "-Wall", "-Wextra", "-Werror", str(src), "-o", str(exe)],
        check=True,
    )
    out = subprocess.check_output([str(exe), "--host-test"], text=True).strip()
    assert "CRANOS_PV_VK_ICD_HOST_TEST_OK" in out, out
    return out


def exercise(port: int) -> None:
    client = CranosClient("127.0.0.1", port)

    raw_st, _ = client.get("/vulkan/pv_vsock/status")
    st = json.loads(raw_st.decode())
    assert st["ok"] is True, st
    assert st["protocol"] == "PVVK", st
    assert st["version"] == 1, st
    assert st["vsock_host_cid"] == 2, st
    assert st["vsock_port"] == 0x564B, st
    assert st["coexists_with_llm"] is True, st
    assert st["gpu_leased_to_vm"] is False, st

    code, raw_self = client.post_json("/vulkan/pv_vsock/selftest", {})
    assert code == 200, (code, raw_self)
    res = json.loads(raw_self)
    assert res["ok"] is True, res
    assert res["protocol"] == "PVVK", res
    assert res["sessions_opened"] == 2, res
    assert res["frames_dispatched"] == 2, res
    assert res["commands_executed"] == 16, res
    assert res["presents_completed"] == 1, res
    assert res["quota_denials"] == 1, res
    assert res["sharing_yield_frames"] >= 1, res
    assert res["vram_reclaimed_ok"] is True, res
    assert res["live_objects_after"] == 0, res
    assert res["shm_ring_ok"] is True, res
    assert res["overlay9p_ok"] is True, res

    print(
        f"PASS pv_vulkan_vsock KVM gate: port=0x{res['vsock_port']:x} "
        f"sessions={res['sessions_opened']} cmds={res['commands_executed']} "
        f"presents={res['presents_completed']} quota_denials={res['quota_denials']} "
        f"reclaimed={res['vram_reclaimed_ok']} shm={res['shm_ring_ok']} "
        f"overlay9p={res['overlay9p_ok']}",
        flush=True,
    )


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--efi", type=Path, help="Path to CranOS EFI image for live KVM boot check")
    p.add_argument("--host-only", action="store_true", help="Run only the C ICD host loopback check")
    args = p.parse_args()
    with tempfile.TemporaryDirectory(prefix="cranos-pv-vk-") as d:
        tmp = Path(d)
        c_out = run_c_icd_host_test(tmp)
        print(f"PASS C ICD loopback: {c_out}", flush=True)
        if args.host_only:
            return
        if args.efi is None:
            p.error("--efi is required unless --host-only is set")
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
