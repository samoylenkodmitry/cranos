#!/usr/bin/env python3
"""KVM end-to-end test verifying CranOS's unified Ring-3 VMM guest profile registry
and in-kernel deterministic selftest (Issue #2 Line 102):

1. `GET /vmm/profiles` reports all 5 profiles (`linux`, `windows_x86_64`,
   `android_legacy`, `macos`, `ios`) with live Windows OVMF/ACPI/APIC/PCI +
   single-window agent metadata, legacy Android Binder/HWC/ARM-translation bounds,
   and `macos`/`ios` permanently enforced as `remote_stream_only`
   (`remote_only: true`, `local_launch_allowed: false`).
2. `POST /vmm/profiles/selftest` runs inside bare-metal CranOS under QEMU/KVM and
   proves:
   - Android Binder IPC mediation (capability-scoped registration/lookup/transact,
     parcel overflow denial, cross-context handle forgery denial, death-recipient
     delivery, and `0` leaked handles on teardown).
   - Android HWC 2/3 display layer composition (bottom-to-top Z-order lowering into
     CranOS `QuadCompositeUniform`, protected-layer preservation + downgrade denial,
     invalid-geometry denial, and `0` leaked buffer slots on teardown).
   - ARM-to-x86-64 ELF translation validation (`arm64-v8a` 16 KiB compat + `armeabi-v7a`
     admitted; W+X segments, executable stack, non-ARM machine, and relaxed W^X policy
     denied fail-closed).
   - Unified Windows x86-64 OVMF + ACPI/APIC/PCI + `win_agent_proto` contract parity.
   - `macos` and `ios` local VM launch fail-closed (`RemoteOnly`).
   - Zero VM arena leak (`arena_bytes_delta == 0`) across consecutive invocations.
"""

from __future__ import annotations

import argparse
import json
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

from make_usb_image import build_image
from test_persistent_captures_boot import NET_CFG
from test_task_boot import probe


def make_json_client(port: int):
    def req_json(method: str, path: str, payload=None, *, timeout: float = 15.0) -> tuple[int, dict]:
        data = None
        headers: dict[str, str] = {}
        if payload is not None:
            data = json.dumps(payload).encode("utf-8")
            headers["Content-Type"] = "application/json"
        req = urllib.request.Request(
            f"http://127.0.0.1:{port}{path}",
            data=data,
            headers=headers,
            method=method,
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return resp.status, json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as err:
            return err.code, json.loads(err.read().decode("utf-8"))

    return req_json


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--efi", required=True, type=Path)
    args = parser.parse_args()

    with tempfile.TemporaryDirectory(prefix="cranos-vmm-profiles-") as folder:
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

        def verify_vmm_profiles(port: int) -> None:
            req_json = make_json_client(port)

            # 1. Query live /vmm/profiles before running selftest.
            st, info = req_json("GET", "/vmm/profiles")
            assert st == 200 and info["ok"] is True, (st, info)
            assert info["selftest_runs"] == 0, info
            assert info["last_selftest_passed"] is None, info
            assert info["hardware_virt_backend"] in ("amd_svm", "intel_vtx", "none"), info

            by_id = {p["id"]: p for p in info["profiles"]}
            assert set(by_id.keys()) == {
                "linux",
                "windows_x86_64",
                "android_legacy",
                "macos",
                "ios",
            }, by_id

            # Linux container profile.
            linux = by_id["linux"]
            assert linux["execution_mode"] == "local_ring3_vmm", linux
            assert linux["remote_only"] is False and linux["local_launch_allowed"] is True, linux
            assert linux["requires_ovmf"] is False, linux

            # Unified Windows x86-64 OVMF + ACPI/APIC/PCI + single-window agent profile.
            win = by_id["windows_x86_64"]
            assert win["execution_mode"] == "local_ring3_vmm", win
            assert win["remote_only"] is False and win["local_launch_allowed"] is True, win
            assert win["requires_ovmf"] is True, win
            wdet = win["windows"]
            assert wdet["ovmf_acpi_apic_pci_live"] is True, wdet
            assert wdet["agent_proto_version"] == 1, wdet
            assert wdet["agent_tcp_port"] == 47701, wdet
            assert wdet["host_file_grants_enabled"] is False, wdet
            assert wdet["acpi_ecam_base"] == 0xE0000000, wdet
            assert wdet["acpi_sci_irq"] == 9, wdet
            assert wdet["default_vcpus"] >= 1 and wdet["max_vcpus"] >= wdet["default_vcpus"], wdet

            # Legacy Android Binder + HWC + ARM translation profile.
            android = by_id["android_legacy"]
            assert android["execution_mode"] == "local_ring3_vmm", android
            assert android["remote_only"] is False and android["local_launch_allowed"] is True, android
            assert android["display_transport"] == "hwc_v3_quad_compositor", android
            adet = android["android"]
            assert adet["max_binder_parcel_bytes"] == 65536, adet
            assert adet["max_binder_handles"] == 64, adet
            assert adet["max_hwc_layers"] == 32, adet
            assert adet["max_hwc_buffer_slots"] == 64, adet
            assert adet["native_bridge"] == "libndk_translation.so", adet
            assert adet["page_compat"] == "16k_compat", adet
            assert adet["enforce_guest_wx"] is True, adet
            assert adet["forbid_ring0_relaxation"] is True, adet
            assert adet["arm64_enabled"] is True and adet["armv7_enabled"] is True, adet

            # macOS & iOS must remain strictly remote-only.
            for apple_id in ("macos", "ios"):
                ap = by_id[apple_id]
                assert ap["execution_mode"] == "remote_stream_only", ap
                assert ap["remote_only"] is True, ap
                assert ap["local_launch_allowed"] is False, ap
                assert ap["default_ram_mib"] == 0, ap
                assert ap["display_transport"] == "crnw_v1_lan_stream", ap

            # 2. Execute live in-kernel selftest twice consecutively and verify 0 leaks.
            t0 = time.monotonic()
            for expected_run in (1, 2):
                st, rep = req_json("POST", "/vmm/profiles/selftest", {})
                assert st == 200 and rep["ok"] is True and rep["passed"] is True, (st, rep)
                assert rep["selftest_runs"] == expected_run, rep
                assert rep["binder_ops_ok"] is True, rep
                assert rep["binder_overflow_denied"] is True, rep
                assert rep["binder_cross_context_denied"] is True, rep
                assert rep["binder_cap_denied"] is True, rep
                assert rep["binder_death_notified"] == 1, rep
                assert rep["binder_leaked_handles"] == 0, rep
                assert rep["hwc_layers_composited"] == 2, rep
                assert rep["hwc_z_order_verified"] is True, rep
                assert rep["hwc_protected_preserved"] is True, rep
                assert rep["hwc_invalid_geometry_denied"] is True, rep
                assert rep["hwc_leaked_slots"] == 0, rep
                assert rep["arm64_elf_admitted"] is True, rep
                assert rep["armv7_elf_admitted"] is True, rep
                assert rep["arm_wx_denied"] is True, rep
                assert rep["arm_bad_machine_denied"] is True, rep
                assert rep["arm_policy_relaxation_denied"] is True, rep
                assert rep["windows_profile_parity_ok"] is True, rep
                assert rep["windows_ovmf_acpi_apic_pci_live"] is True, rep
                assert rep["macos_local_launch_denied"] is True, rep
                assert rep["ios_local_launch_denied"] is True, rep
                assert rep["arena_bytes_delta"] == 0, rep

            # 3. Verify GET /vmm/profiles now reflects selftest_runs == 2 & last_selftest_passed == true.
            st, info2 = req_json("GET", "/vmm/profiles")
            assert st == 200 and info2["selftest_runs"] == 2 and info2["last_selftest_passed"] is True, info2

            st, health = req_json("GET", "/health")
            elapsed_ms = (time.monotonic() - t0) * 1000.0
            assert st == 200 and health["status"] == "ok", (st, health)
            print(
                f"PASS live KVM VMM guest profiles verified: virt={info['hardware_virt_backend']}, "
                f"profiles=5 (linux/windows_x86_64/android_legacy/macos-remote/ios-remote), "
                f"binder_leaks=0, hwc_leaks=0, arena_delta=0, 2x_selftest={elapsed_ms:.1f}ms",
                flush=True,
            )

        probe(tmp, esp, exercise=verify_vmm_profiles)
        print("VMM_GUEST_PROFILES_BOOT_PASS", flush=True)


if __name__ == "__main__":
    main()
