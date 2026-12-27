#!/usr/bin/env python3
"""Boot CranOS under QEMU Q35 + OVMF and verify Intel VT-x / EPT probing and 64-bit guest execution.

Verifies:
1. `GET /vm/virt/status` reports structured CPU vendor, active virtualization backend, AMD-V SVM
   capabilities, and Intel VT-x / EPT capability flags without `#GP` faults.
2. `POST /vm/vtx_probe`:
   - When Intel VT-x + EPT are exposed (e.g. Intel KVM host with `-enable-kvm -cpu host,+vmx`),
     executes the isolated 64-bit guest probe (`CPUID`, `"VTX_OK"` to COM1 `0x3F8`, `VMCALL(1, 42)`,
     `HLT`) and asserts HTTP 200 with `ok == True`, `io_out == "VTX_OK"`, `vmcall_arg == 42`,
     `cpuid_exits >= 1`, and `halted == True`.
   - When Intel VT-x is unavailable (AMD host, TCG, or KVM without nested VMX), asserts clean HTTP
     501 fallback (`supported == False`, `ok == False`, `"Intel VT-x unavailable:"` in `error`)
     with zero kernel faults (`GET /health` remains `"status": "ok"`).
"""
import argparse
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import tempfile
import time

from cranos_ctl import CranosClient
from make_usb_image import build_image
from test_task_boot import ovmf_paths


def wait_http_json(client: CranosClient, path: str, *, timeout: float = 45.0) -> dict:
    deadline = time.monotonic() + timeout
    last_err: Exception | None = None
    while time.monotonic() < deadline:
        try:
            body, _ = client.get(path)
            return json.loads(body.decode("utf-8"))
        except Exception as err:
            last_err = err
            client.close()
            time.sleep(0.1)
    raise AssertionError(f"Timed out waiting for GET {path}: {last_err}")


def host_has_intel_kvm_vmx() -> bool:
    if not os.access("/dev/kvm", os.R_OK | os.W_OK):
        return False
    try:
        cpuinfo = Path("/proc/cpuinfo").read_text(errors="replace")
    except OSError:
        return False
    return ("GenuineIntel" in cpuinfo) and (" vmx" in cpuinfo or "\tvmx" in cpuinfo)


def find_ovmf_4m_path() -> str | None:
    for cand in (
        "/usr/share/edk2/x64/OVMF.4m.fd",
        "/usr/share/edk2-ovmf/x64/OVMF.4m.fd",
        "/usr/share/OVMF/OVMF.fd",
        "/usr/share/edk2/x64/OVMF.fd",
    ):
        if os.path.isfile(cand):
            return cand
    return None


def run_test(
    efi: Path,
    cpus: int,
    memory_mib: int,
    force_tcg: bool,
    require_vtx: bool,
) -> None:
    with tempfile.TemporaryDirectory(prefix="cranos-vtx-boot-") as raw_dir:
        tmp = Path(raw_dir)
        image = tmp / "esp.img"
        ovmf_guest_fw = find_ovmf_4m_path()
        extra_esp = [("OVMF.fd", ovmf_guest_fw)] if ovmf_guest_fw else None
        build_image(str(efi), str(image), None, extra_esp_files=extra_esp)
        code, template = ovmf_paths()
        variables = tmp / "vars.fd"
        shutil.copyfile(template, variables)
        log = tmp / "serial.log"
        log.write_text("")

        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            http_port = sock.getsockname()[1]

        use_kvm = (not force_tcg) and os.access("/dev/kvm", os.R_OK | os.W_OK)
        if use_kvm and host_has_intel_kvm_vmx():
            accel = ["-enable-kvm", "-cpu", "host,+vmx"]
        elif use_kvm:
            accel = ["-enable-kvm", "-cpu", "host"]
        else:
            accel = ["-cpu", "max"]

        cmd = [
            "qemu-system-x86_64",
            "-machine", "q35",
            *accel,
            "-m", str(memory_mib),
            "-smp", str(cpus),
            "-drive", f"if=pflash,format=raw,readonly=on,file={code}",
            "-drive", f"if=pflash,format=raw,file={variables}",
            "-drive", f"id=esp,if=none,format=raw,file={image}",
            "-device", "nvme,drive=esp,serial=VTXTEST",
            "-netdev", f"user,id=n,restrict=on,hostfwd=tcp:127.0.0.1:{http_port}-:8080",
            "-device", "e1000,netdev=n,id=ethernet,bus=pcie.0",
            "-vga", "std",
            "-display", "none",
            "-serial", f"file:{log}",
            "-monitor", "none",
        ]

        proc = subprocess.Popen(cmd)
        client = CranosClient("127.0.0.1", http_port)
        try:
            health0 = wait_http_json(client, "/health", timeout=60.0)
            assert health0.get("status") == "ok", health0

            virt = wait_http_json(client, "/vm/virt/status", timeout=15.0)
            print("Virtualization status:", json.dumps(virt), flush=True)
            for key in ("cpu_vendor", "active_backend", "hardware_virt_ready", "svm", "vtx"):
                assert key in virt, f"missing {key!r} in /vm/virt/status: {virt}"
            vtx_supported = bool(virt["vtx"]["supported"])
            if require_vtx:
                assert vtx_supported, f"--require-vtx set but VT-x unavailable: {virt}"

            http_code, raw_probe = client.post_json("/vm/vtx_probe", {})
            probe = json.loads(raw_probe)
            print(f"POST /vm/vtx_probe -> HTTP {http_code}: {json.dumps(probe)}", flush=True)

            if vtx_supported:
                assert http_code == 200, (http_code, probe)
                assert probe["supported"] is True, probe
                assert probe["ok"] is True, probe
                assert probe["halted"] is True, probe
                assert probe["cpuid_exits"] >= 1, probe
                assert probe["io_out"] == "VTX_OK", probe
                assert probe["vmcall_arg"] == 42, probe
                assert probe["exits"] >= 8, probe
                assert probe["vm_error"] is None, probe
                assert probe["error"] is None, probe
                print(
                    f"PASS Intel VT-x/EPT live 64-bit guest probe: exits={probe['exits']} "
                    f"cpuid_exits={probe['cpuid_exits']} io_out={probe['io_out']!r} "
                    f"vmcall_arg={probe['vmcall_arg']}",
                    flush=True,
                )
            else:
                assert http_code == 501, (http_code, probe)
                assert probe["supported"] is False, probe
                assert probe["ok"] is False, probe
                assert probe["exits"] == 0, probe
                assert isinstance(probe["error"], str) and probe["error"].startswith(
                    "Intel VT-x unavailable:"
                ), probe
                print(
                    f"PASS Intel VT-x non-VMX graceful fallback (HTTP 501): {probe['error']}",
                    flush=True,
                )

            # Verify POST /vm/vtx_snapshot_probe (MMIO decode + IRQ-window injection + CoW fork).
            snap_code, raw_snap = client.post_json("/vm/vtx_snapshot_probe", {})
            snap_resp = json.loads(raw_snap)
            print(
                f"POST /vm/vtx_snapshot_probe -> HTTP {snap_code}: {json.dumps(snap_resp)}",
                flush=True,
            )
            if vtx_supported:
                assert snap_code == 200, (snap_code, snap_resp)
                assert snap_resp["supported"] is True, snap_resp
                assert snap_resp["ok"] is True, snap_resp
                assert snap_resp["mmio_writes"] == 1, snap_resp
                assert snap_resp["mmio_reads"] == 1, snap_resp
                assert snap_resp["mmio_readback"] == (0x12345678 ^ 0xA5A55A5A), snap_resp
                assert snap_resp["irq_window_exits"] >= 1, snap_resp
                assert snap_resp["irqs_injected"] == 1, snap_resp
                assert snap_resp["guest_irq_count"] == 1, snap_resp
                assert snap_resp["snapshot_crc_ok"] is True, snap_resp
                assert snap_resp["cow_faults"] >= 1, snap_resp
                assert snap_resp["base_marker_preserved"] is True, snap_resp
                assert snap_resp["fork_marker_mutated"] is True, snap_resp
                assert snap_resp["halted"] is True, snap_resp
                assert snap_resp["arena_bytes_after"] == 0, snap_resp
                print(
                    f"PASS Intel VT-x MMIO + IRQ-window + CoW snapshot fork: "
                    f"mmio=(w={snap_resp['mmio_writes']},r={snap_resp['mmio_reads']}) "
                    f"irq_win={snap_resp['irq_window_exits']} guest_irqs={snap_resp['guest_irq_count']} "
                    f"snap={snap_resp['snapshot_bytes']}B cow_faults={snap_resp['cow_faults']} "
                    f"vpids=({snap_resp['base_vpid']},{snap_resp['fork_vpid']})",
                    flush=True,
                )
            else:
                assert snap_code == 501, (snap_code, snap_resp)
                assert snap_resp["supported"] is False, snap_resp
                assert snap_resp["ok"] is False, snap_resp
                assert isinstance(snap_resp["error"], str) and snap_resp["error"].startswith(
                    "Intel VT-x unavailable:"
                ), snap_resp
                print(
                    f"PASS Intel VT-x snapshot probe non-VMX graceful fallback (HTTP 501): "
                    f"{snap_resp['error']}",
                    flush=True,
                )

            # Verify POST /vm/vtx_device_probe (PCI config + BAR0 MMIO + IOAPIC/LAPIC/PIT IRQs).
            dev_code, raw_dev = client.post_json("/vm/vtx_device_probe", {})
            dev_resp = json.loads(raw_dev)
            print(
                f"POST /vm/vtx_device_probe -> HTTP {dev_code}: {json.dumps(dev_resp)}",
                flush=True,
            )
            if vtx_supported:
                assert dev_code == 200, (dev_code, dev_resp)
                assert dev_resp["supported"] is True, dev_resp
                assert dev_resp["ok"] is True, dev_resp
                assert dev_resp["pci_vendor_device"] == 0x00101B36, dev_resp
                assert dev_resp["pci_bar0"] == 0xC2000000, dev_resp
                assert dev_resp["bar0_xor_readback"] == (0x13572468 ^ 0x5A5AA5A5), dev_resp
                assert dev_resp["pci_irq_count"] == 1, dev_resp
                assert dev_resp["lapic_timer_irq_count"] == 1, dev_resp
                assert dev_resp["pit_irq_count"] == 1, dev_resp
                assert dev_resp["lapic_eois"] >= 3, dev_resp
                assert dev_resp["device_snapshot_crc_ok"] is True, dev_resp
                assert dev_resp["halted"] is True, dev_resp
                assert dev_resp["arena_bytes_after"] == 0, dev_resp
                print(
                    f"PASS Intel VT-x multi-device bus probe: "
                    f"pci=0x{dev_resp['pci_vendor_device']:08x} bar0=0x{dev_resp['pci_bar0']:08x} "
                    f"irqs=(pci={dev_resp['pci_irq_count']},lapic={dev_resp['lapic_timer_irq_count']},"
                    f"pit={dev_resp['pit_irq_count']}) eois={dev_resp['lapic_eois']} "
                    f"snap={dev_resp['device_snapshot_bytes']}B vpid={dev_resp['vpid']}",
                    flush=True,
                )
            else:
                assert dev_code == 501, (dev_code, dev_resp)
                assert dev_resp["supported"] is False, dev_resp
                assert dev_resp["ok"] is False, dev_resp
                assert isinstance(dev_resp["error"], str) and dev_resp["error"].startswith(
                    "Intel VT-x unavailable:"
                ), dev_resp
                print(
                    f"PASS Intel VT-x device probe non-VMX graceful fallback (HTTP 501): "
                    f"{dev_resp['error']}",
                    flush=True,
                )

            # Verify POST /vm/vtx_virtio_probe (modern virtio-mmio v2 blk + ring DMA + GSI 5 IRQ).
            vio_code, raw_vio = client.post_json("/vm/vtx_virtio_probe", {})
            vio_resp = json.loads(raw_vio)
            print(
                f"POST /vm/vtx_virtio_probe -> HTTP {vio_code}: {json.dumps(vio_resp)}",
                flush=True,
            )
            if vtx_supported:
                assert vio_code == 200, (vio_code, vio_resp)
                assert vio_resp["supported"] is True, vio_resp
                assert vio_resp["ok"] is True, vio_resp
                assert vio_resp["mmio_magic"] == 0x74726976, vio_resp
                assert vio_resp["mmio_version"] == 2, vio_resp
                assert vio_resp["mmio_device_id"] == 2, vio_resp
                assert vio_resp["capacity_sectors"] == 16, vio_resp
                assert vio_resp["write_status"] == 0, vio_resp
                assert vio_resp["read_sec2_status"] == 0, vio_resp
                assert vio_resp["read_sec0_status"] == 0, vio_resp
                assert vio_resp["sector2_full_match"] is True, vio_resp
                assert vio_resp["sector0_magic_match"] is True, vio_resp
                assert vio_resp["used_idx"] == 3, vio_resp
                assert vio_resp["guest_irq_count"] == 2, vio_resp
                assert vio_resp["lapic_eois"] >= 2, vio_resp
                assert vio_resp["sectors_written"] == 1, vio_resp
                assert vio_resp["sectors_read"] == 2, vio_resp
                assert vio_resp["dirty_sectors"] == [2], vio_resp
                assert vio_resp["virtio_snapshot_crc_ok"] is True, vio_resp
                assert vio_resp["halted"] is True, vio_resp
                assert vio_resp["arena_bytes_after"] == 0, vio_resp
                print(
                    f"PASS Intel VT-x virtio-mmio v2 block probe: cap={vio_resp['capacity_sectors']}s "
                    f"wr={vio_resp['sectors_written']} rd={vio_resp['sectors_read']} "
                    f"used_idx={vio_resp['used_idx']} irqs={vio_resp['guest_irq_count']} "
                    f"snap={vio_resp['virtio_snapshot_bytes']}B vpid={vio_resp['vpid']}",
                    flush=True,
                )
            else:
                assert vio_code == 501, (vio_code, vio_resp)
                assert vio_resp["supported"] is False, vio_resp
                assert vio_resp["ok"] is False, vio_resp
                assert isinstance(vio_resp["error"], str) and vio_resp["error"].startswith(
                    "Intel VT-x unavailable:"
                ), vio_resp
                print(
                    f"PASS Intel VT-x virtio probe non-VMX graceful fallback (HTTP 501): "
                    f"{vio_resp['error']}",
                    flush=True,
                )

            # Verify POST /vm/vtx_smp_probe (2-vCPU shared-EPT INIT/SIPI + bidirectional IPI).
            smp_code, raw_smp = client.post_json("/vm/vtx_smp_probe", {})
            smp_resp = json.loads(raw_smp)
            print(
                f"POST /vm/vtx_smp_probe -> HTTP {smp_code}: {json.dumps(smp_resp)}",
                flush=True,
            )
            if vtx_supported:
                assert smp_code == 200, (smp_code, smp_resp)
                assert smp_resp["supported"] is True, smp_resp
                assert smp_resp["ok"] is True, smp_resp
                assert smp_resp["bsp_mailbox"] == 0xC4A00001, smp_resp
                assert smp_resp["ap_echo"] == 0xC4A00001, smp_resp
                assert smp_resp["ap_reply"] == 0xC4A0BEEF, smp_resp
                assert smp_resp["bsp_ipi_count"] == 1, smp_resp
                assert smp_resp["ap_sipi_vector"] == 0x08, smp_resp
                assert smp_resp["ap_startup_gpa"] == 0x8000, smp_resp
                assert smp_resp["bsp_eois"] >= 1, smp_resp
                assert smp_resp["smp_snapshot_crc_ok"] is True, smp_resp
                assert smp_resp["bsp_halted"] is True, smp_resp
                assert smp_resp["ap_halted"] is True, smp_resp
                assert smp_resp["arena_bytes_after"] == 0, smp_resp
                print(
                    f"PASS Intel VT-x 2-vCPU shared-EPT SMP INIT/SIPI + IPI: "
                    f"vpids=({smp_resp['bsp_vpid']},{smp_resp['ap_vpid']}) "
                    f"exits=({smp_resp['bsp_exits']},{smp_resp['ap_exits']}) "
                    f"ap_reply=0x{smp_resp['ap_reply']:08x} ipis={smp_resp['bsp_ipi_count']} "
                    f"snap={smp_resp['smp_snapshot_bytes']}B",
                    flush=True,
                )
            else:
                assert smp_code == 501, (smp_code, smp_resp)
                assert smp_resp["supported"] is False, smp_resp
                assert smp_resp["ok"] is False, smp_resp
                assert isinstance(smp_resp["error"], str) and smp_resp["error"].startswith(
                    "Intel VT-x unavailable:"
                ), smp_resp
                print(
                    f"PASS Intel VT-x SMP probe non-VMX graceful fallback (HTTP 501): "
                    f"{smp_resp['error']}",
                    flush=True,
                )

            # Verify POST /vm/vtx_boot_linux boots through virtio-blk discovery & Ring-3 /init.
            linux_code, raw_linux = client.post_json("/vm/vtx_boot_linux?max_exits=200000", {})
            linux_resp = json.loads(raw_linux)
            print(
                f"POST /vm/vtx_boot_linux -> HTTP {linux_code}: {json.dumps(linux_resp)}",
                flush=True,
            )
            if vtx_supported:
                assert linux_resp["supported"] is True, linux_resp
                assert linux_code in (200, 422), (linux_code, linux_resp)
                if linux_code == 200:
                    assert linux_resp["ok"] is True, linux_resp
                    assert linux_resp["arena_bytes_after"] == 0, linux_resp
                    assert "Linux version" in linux_resp["serial"], linux_resp["serial"][:300]
                    assert linux_resp.get("virtio_blk_detected") is True, linux_resp["serial"][-1500:]
                    assert linux_resp.get("userspace_reached") is True, linux_resp["serial"][-1500:]
                    assert linux_resp.get("halted") is True, linux_resp
                    if virt["vtx"]["vpid"]:
                        assert linux_resp["vpid"] >= 1, linux_resp
                    if linux_resp["ept_ad_enabled"]:
                        assert linux_resp["dirty_bytes"] > 0, linux_resp
                    print(
                        f"PASS Intel VT-x Linux userspace + virtio-blk boot: "
                        f"exits={linux_resp['exits']} intr_exits={linux_resp['intr_exits']} "
                        f"vpid={linux_resp['vpid']} virtio_reqs={linux_resp.get('virtio_requests_ok')} "
                        f"dirty_bytes={linux_resp['dirty_bytes']} "
                        f"serial_len={linux_resp['serial_len']}",
                        flush=True,
                    )
            else:
                assert linux_code == 501, (linux_code, linux_resp)
                assert linux_resp["supported"] is False, linux_resp
                assert linux_resp["ok"] is False, linux_resp
                assert isinstance(linux_resp["error"], str) and linux_resp["error"].startswith(
                    "Intel VT-x unavailable:"
                ), linux_resp
                print(
                    f"PASS Intel VT-x Linux boot non-VMX graceful fallback (HTTP 501): "
                    f"{linux_resp['error']}",
                    flush=True,
                )

            # Verify POST /vm/vtx_zygote_probe (Ring-3 Linux checkpoint + dual-clone EPT CoW fork).
            zyg_code, raw_zyg = client.post_json("/vm/vtx_zygote_probe", {})
            zyg_resp = json.loads(raw_zyg)
            print(
                f"POST /vm/vtx_zygote_probe -> HTTP {zyg_code}: {json.dumps(zyg_resp)}",
                flush=True,
            )
            if vtx_supported:
                assert zyg_resp["supported"] is True, zyg_resp
                assert zyg_code in (200, 422), (zyg_code, zyg_resp)
                if zyg_code == 200:
                    assert zyg_resp["ok"] is True, zyg_resp
                    assert zyg_resp["checkpoint_cpl"] == 3, zyg_resp
                    assert zyg_resp["checkpoint_banner_seen"] is True, zyg_resp
                    assert zyg_resp["snapshot_crc_ok"] is True, zyg_resp
                    assert zyg_resp["clone_a_cpl"] == 3, zyg_resp
                    assert zyg_resp["clone_b_cpl"] == 3, zyg_resp
                    assert zyg_resp["clone_a_cow_pages"] >= 1, zyg_resp
                    assert zyg_resp["clone_b_cow_pages"] >= 1, zyg_resp
                    assert zyg_resp["clone_a_mutated"] == (0x5A594730 ^ 0x41414141), zyg_resp
                    assert zyg_resp["clone_b_mutated"] == (0x5A594730 ^ 0x42424242), zyg_resp
                    assert "CRANOS_VTX_CLONE_OK=41414141:1b180671" in zyg_resp["clone_a_serial"], zyg_resp
                    assert "CRANOS_VTX_CLONE_OK=42424242:181b0572" in zyg_resp["clone_b_serial"], zyg_resp
                    assert zyg_resp["base_sentinel_preserved"] is True, zyg_resp
                    assert zyg_resp["clone_b_observed_base_sentinel"] is True, zyg_resp
                    assert zyg_resp["clone_a_isolated_from_b"] is True, zyg_resp
                    assert zyg_resp["distinct_vpids"] is True, zyg_resp
                    assert zyg_resp["clone_a_resume_us"] < 50_000, zyg_resp
                    assert zyg_resp["clone_b_resume_us"] < 50_000, zyg_resp
                    assert zyg_resp["arena_bytes_after"] == 0, zyg_resp
                    print(
                        f"PASS Intel VT-x Ring-3 Linux zygote dual-clone CoW fork: "
                        f"boot_us={zyg_resp['boot_to_checkpoint_us']} "
                        f"clone_a=({zyg_resp['clone_a_resume_us']}us,{zyg_resp['clone_a_cow_pages']}p,vpid={zyg_resp['clone_a_vpid']}) "
                        f"clone_b=({zyg_resp['clone_b_resume_us']}us,{zyg_resp['clone_b_cow_pages']}p,vpid={zyg_resp['clone_b_vpid']}) "
                        f"snap={zyg_resp['snapshot_bytes']}B",
                        flush=True,
                    )
            else:
                assert zyg_code == 501, (zyg_code, zyg_resp)
                assert zyg_resp["supported"] is False, zyg_resp
                assert zyg_resp["ok"] is False, zyg_resp
                assert isinstance(zyg_resp["error"], str) and zyg_resp["error"].startswith(
                    "Intel VT-x unavailable:"
                ), zyg_resp
                print(
                    f"PASS Intel VT-x zygote probe non-VMX graceful fallback (HTTP 501): "
                    f"{zyg_resp['error']}",
                    flush=True,
                )

            # Verify POST /vm/vtx_net_fb_probe (VirtIO-Net loopback + guest framebuffer present).
            nf_code, raw_nf = client.post_json("/vm/vtx_net_fb_probe", {})
            nf_resp = json.loads(raw_nf)
            print(
                f"POST /vm/vtx_net_fb_probe -> HTTP {nf_code}: {json.dumps(nf_resp)}",
                flush=True,
            )
            if vtx_supported:
                assert nf_code == 200, (nf_code, nf_resp)
                assert nf_resp["supported"] is True, nf_resp
                assert nf_resp["ok"] is True, nf_resp
                assert nf_resp["tx_frames"] == 1, nf_resp
                assert nf_resp["rx_frames"] == 1, nf_resp
                assert nf_resp["rx_payload_match"] is True, nf_resp
                assert nf_resp["guest_rx_irqs"] == 1, nf_resp
                assert nf_resp["fb_presents"] == 1, nf_resp
                assert nf_resp["fb_crc32_match"] is True, nf_resp
                assert nf_resp["fb_nonzero_pixels"] == 64 * 32, nf_resp
                assert nf_resp["net_snapshot_crc_ok"] is True, nf_resp
                assert nf_resp["halted"] is True, nf_resp
                assert nf_resp["arena_bytes_after"] == 0, nf_resp
                print(
                    f"PASS Intel VT-x VirtIO-Net + Guest FB probe: "
                    f"mac={nf_resp['guest_mac']} tx={nf_resp['tx_frames']} rx={nf_resp['rx_frames']} "
                    f"irqs={nf_resp['guest_rx_irqs']} fb={nf_resp['fb_width']}x{nf_resp['fb_height']} "
                    f"crc=0x{nf_resp['fb_crc32']:08x} snap={nf_resp['net_snapshot_bytes']}B "
                    f"vpid={nf_resp['vpid']}",
                    flush=True,
                )
            else:
                assert nf_code == 501, (nf_code, nf_resp)
                assert nf_resp["supported"] is False, nf_resp
                assert nf_resp["ok"] is False, nf_resp
                assert isinstance(nf_resp["error"], str) and nf_resp["error"].startswith(
                    "Intel VT-x unavailable:"
                ), nf_resp
                print(
                    f"PASS Intel VT-x net+fb probe non-VMX graceful fallback (HTTP 501): "
                    f"{nf_resp['error']}",
                    flush=True,
                )

            # Verify POST /vm/vtx_container_probe (live Linux 6.18.65 multi-plane container + CoW fork).
            ctr_code, raw_ctr = client.post_json("/vm/vtx_container_probe", {})
            ctr_resp = json.loads(raw_ctr)
            print(
                f"POST /vm/vtx_container_probe -> HTTP {ctr_code}: {json.dumps(ctr_resp)}",
                flush=True,
            )
            if vtx_supported:
                assert ctr_resp["supported"] is True, ctr_resp
                assert ctr_code in (200, 422), (ctr_code, ctr_resp)
                if ctr_code == 200:
                    assert ctr_resp["ok"] is True, ctr_resp
                    assert ctr_resp["checkpoint_cpl"] == 3, ctr_resp
                    assert ctr_resp["clone_cpl"] == 3, ctr_resp
                    assert ctr_resp["ready_banner_seen"] is True, ctr_resp
                    assert ctr_resp["virtio_blk_requests_ok"] >= 1, ctr_resp
                    assert ctr_resp["block_magic"] == 0x4B53494454524956, ctr_resp
                    assert ctr_resp["virtio_net_mmio_probed"] is True, ctr_resp
                    assert ctr_resp["virtio_input_mmio_probed"] is True, ctr_resp
                    assert ctr_resp["udp_tx_count"] >= 1, ctr_resp
                    assert ctr_resp["udp_rx_count"] >= 1, ctr_resp
                    assert ctr_resp["udp_ack_match"] is True, ctr_resp
                    assert ctr_resp["base_fb_presents"] >= 1, ctr_resp
                    assert ctr_resp["base_fb_nonzero"] == 64 * 32, ctr_resp
                    assert ctr_resp["clone_fb_presents"] >= 1, ctr_resp
                    assert ctr_resp["clone_fb_crc32"] != ctr_resp["base_fb_crc32"], ctr_resp
                    assert ctr_resp["zygote_snapshot_crc_ok"] is True, ctr_resp
                    assert ctr_resp["input_snapshot_crc_ok"] is True, ctr_resp
                    assert ctr_resp["net_snapshot_crc_ok"] is True, ctr_resp
                    assert ctr_resp["distinct_vpids"] is True, ctr_resp
                    assert ctr_resp["clone_cow_pages"] >= 3, ctr_resp
                    assert ctr_resp["base_sentinel_preserved"] is True, ctr_resp
                    assert "CRANOS_VTX_CONTAINER_CLONE_OK" in ctr_resp["clone_serial"], ctr_resp
                    assert ctr_resp["clone_resume_us"] < 50_000, ctr_resp
                    assert ctr_resp["arena_bytes_after"] == 0, ctr_resp
                    print(
                        f"PASS Intel VT-x live Linux 6.18.65 5-plane container + CoW fork: "
                        f"boot_us={ctr_resp['boot_to_checkpoint_us']} "
                        f"clone_resume_us={ctr_resp['clone_resume_us']} "
                        f"cow_pages={ctr_resp['clone_cow_pages']} "
                        f"blk_reqs={ctr_resp['virtio_blk_requests_ok']} "
                        f"udp=(tx={ctr_resp['udp_tx_count']},rx={ctr_resp['udp_rx_count']}) "
                        f"fb=(0x{ctr_resp['base_fb_crc32']:08x}->0x{ctr_resp['clone_fb_crc32']:08x}) "
                        f"vpids=({ctr_resp['base_vpid']},{ctr_resp['clone_vpid']})",
                        flush=True,
                    )
            else:
                assert ctr_code == 501, (ctr_code, ctr_resp)
                assert ctr_resp["supported"] is False, ctr_resp
                assert ctr_resp["ok"] is False, ctr_resp
                assert isinstance(ctr_resp["error"], str) and ctr_resp["error"].startswith(
                    "Intel VT-x unavailable:"
                ), ctr_resp
                print(
                    f"PASS Intel VT-x container probe non-VMX graceful fallback (HTTP 501): "
                    f"{ctr_resp['error']}",
                    flush=True,
                )

            # Verify POST /vm/vtx_pool_probe (concurrent dual-container CoW pool + VirtIO-FS + NAT).
            pool_code, raw_pool = client.post_json("/vm/vtx_pool_probe", {})
            pool_resp = json.loads(raw_pool)
            print(
                f"POST /vm/vtx_pool_probe -> HTTP {pool_code}: {json.dumps(pool_resp)}",
                flush=True,
            )
            if vtx_supported:
                assert pool_resp["supported"] is True, pool_resp
                assert pool_code in (200, 422), (pool_code, pool_resp)
                if pool_code == 200:
                    assert pool_resp["ok"] is True, pool_resp
                    assert pool_resp["checkpoint_cpl"] == 3, pool_resp
                    assert pool_resp["a_cpl"] == 3 and pool_resp["b_cpl"] == 3, pool_resp
                    assert pool_resp["virtio_fs_mmio_probed"] is True, pool_resp
                    assert pool_resp["a_quanta"] >= 3 and pool_resp["b_quanta"] >= 5, pool_resp
                    assert pool_resp["a_destroyed_while_b_active"] is True, pool_resp
                    assert pool_resp["b_quanta_after_a_destroyed"] >= 1, pool_resp
                    assert pool_resp["b_post_teardown_fs_ok"] is True, pool_resp
                    assert pool_resp["a_secret"] == int.from_bytes(b"SECRET_A", "little"), pool_resp
                    assert pool_resp["b_secret"] == int.from_bytes(b"SECRET_B", "little"), pool_resp
                    assert pool_resp["a_sibling_status"] == 13, pool_resp
                    assert pool_resp["a_traversal_status"] == 13, pool_resp
                    assert pool_resp["b_sibling_status"] == 13, pool_resp
                    assert pool_resp["b_traversal_status"] == 13, pool_resp
                    assert pool_resp["a_udp_ack"] == int.from_bytes(b"ACK_A\x00\x00\x00", "little"), pool_resp
                    assert pool_resp["b_udp_ack"] == int.from_bytes(b"ACK_B\x00\x00\x00", "little"), pool_resp
                    assert pool_resp["nat_tx_routed"] == 2 and pool_resp["nat_rx_delivered"] == 2, pool_resp
                    assert pool_resp["a_fb_crc32"] != pool_resp["b_fb_crc32"], pool_resp
                    assert pool_resp["a_cow_pages"] >= 3 and pool_resp["b_cow_pages"] >= 3, pool_resp
                    assert pool_resp["fs_a_snapshot_crc_ok"] is True, pool_resp
                    assert pool_resp["fs_b_snapshot_crc_ok"] is True, pool_resp
                    assert pool_resp["base_sentinel_preserved"] is True, pool_resp
                    assert "CRANOS_VTX_POOL_DUAL_OK" in pool_resp["b_serial"], pool_resp
                    assert pool_resp["active_slots_after"] == 0, pool_resp
                    assert pool_resp["arena_bytes_after"] == 0, pool_resp
                    assert pool_resp["a_fork_us"] < 50_000 and pool_resp["b_fork_us"] < 50_000, pool_resp
                    print(
                        f"PASS Intel VT-x live dual-container CoW pool + VirtIO-FS + NAT: "
                        f"boot_us={pool_resp['boot_to_checkpoint_us']} "
                        f"fork_us=(A:{pool_resp['a_fork_us']},B:{pool_resp['b_fork_us']}) "
                        f"quanta=(A:{pool_resp['a_quanta']},B:{pool_resp['b_quanta']},B_after_A:{pool_resp['b_quanta_after_a_destroyed']}) "
                        f"fb=(A:0x{pool_resp['a_fb_crc32']:08x},B:0x{pool_resp['b_fb_crc32']:08x}) "
                        f"vpids=(base:{pool_resp['base_vpid']},A:{pool_resp['a_vpid']},B:{pool_resp['b_vpid']})",
                        flush=True,
                    )
            else:
                assert pool_code == 501, (pool_code, pool_resp)
                assert pool_resp["supported"] is False, pool_resp
                assert pool_resp["ok"] is False, pool_resp
                assert isinstance(pool_resp["error"], str) and pool_resp["error"].startswith(
                    "Intel VT-x unavailable:"
                ), pool_resp
                print(
                    f"PASS Intel VT-x pool probe non-VMX graceful fallback (HTTP 501): "
                    f"{pool_resp['error']}",
                    flush=True,
                )

            # Verify POST /vm/vtx_mp_snd_probe (simultaneous dual-core AP VMX + VirtIO-Snd + Mixer).
            mp_code, raw_mp = client.post_json("/vm/vtx_mp_snd_probe", {})
            mp_resp = json.loads(raw_mp)
            print(
                f"POST /vm/vtx_mp_snd_probe -> HTTP {mp_code}: {json.dumps(mp_resp)}",
                flush=True,
            )
            if vtx_supported:
                assert mp_resp["supported"] is True, mp_resp
                assert mp_code in (200, 422), (mp_code, mp_resp)
                if mp_code == 200:
                    assert mp_resp["ok"] is True, mp_resp
                    assert mp_resp["checkpoint_cpl"] == 3, mp_resp
                    assert mp_resp["a_cpl"] == 3 and mp_resp["b_cpl"] == 3, mp_resp
                    assert mp_resp["lapic_id_a"] != mp_resp["lapic_id_b"], mp_resp
                    assert mp_resp["both_in_vmx_simultaneously"] is True, mp_resp
                    assert mp_resp["virtio_snd_mmio_probed"] is True, mp_resp
                    assert mp_resp["a_snd_status"] == 0x8000, mp_resp
                    assert mp_resp["b_snd_status"] == 0x8000, mp_resp
                    assert mp_resp["a_pcm_crc32"] != mp_resp["b_pcm_crc32"], mp_resp
                    assert mp_resp["snd_a_snapshot_crc_ok"] is True, mp_resp
                    assert mp_resp["snd_b_snapshot_crc_ok"] is True, mp_resp
                    assert mp_resp["mixed_peak"] == 19000, mp_resp
                    assert mp_resp["mixed_crc32"] != mp_resp["a_pcm_crc32"], mp_resp
                    assert mp_resp["mixed_crc32"] != mp_resp["b_pcm_crc32"], mp_resp
                    assert mp_resp["mixer_underruns"] == 0, mp_resp
                    assert mp_resp["a_cow_pages"] >= 2 and mp_resp["b_cow_pages"] >= 2, mp_resp
                    assert "CRANOS_VTX_MP_A_OK" in mp_resp["a_serial"], mp_resp
                    assert "CRANOS_VTX_MP_B_OK" in mp_resp["b_serial"], mp_resp
                    assert mp_resp["base_sentinel_preserved"] is True, mp_resp
                    assert mp_resp["arena_bytes_after"] == 0, mp_resp
                    print(
                        f"PASS Intel VT-x live multi-core parallel VMX + VirtIO-Snd + Mixer: "
                        f"dual_ap={mp_resp['dual_ap_mode']} cores=(apic {mp_resp['lapic_id_a']} || apic {mp_resp['lapic_id_b']}) "
                        f"fork_us=(A:{mp_resp['a_fork_us']},B:{mp_resp['b_fork_us']}) "
                        f"exec_us=(A:{mp_resp['a_exec_us']},B:{mp_resp['b_exec_us']}) "
                        f"pcm_crc=(A:0x{mp_resp['a_pcm_crc32']:08x},B:0x{mp_resp['b_pcm_crc32']:08x},mix:0x{mp_resp['mixed_crc32']:08x}) "
                        f"peak={mp_resp['mixed_peak']} underruns={mp_resp['mixer_underruns']} "
                        f"vpids=(base:{mp_resp['base_vpid']},A:{mp_resp['a_vpid']},B:{mp_resp['b_vpid']})",
                        flush=True,
                    )
            else:
                assert mp_code == 501, (mp_code, mp_resp)
                assert mp_resp["supported"] is False, mp_resp
                assert mp_resp["ok"] is False, mp_resp
                assert isinstance(mp_resp["error"], str) and mp_resp["error"].startswith(
                    "Intel VT-x unavailable:"
                ), mp_resp
                print(
                    f"PASS Intel VT-x MP audio probe non-VMX graceful fallback (HTTP 501): "
                    f"{mp_resp['error']}",
                    flush=True,
                )

            # Verify POST /vm/vtx_gpu_snap_probe (VirtIO-GPU 2D/Capset + CRNVTXP1 cold-reload).
            gs_code, raw_gs = client.post_json("/vm/vtx_gpu_snap_probe", {})
            gs_resp = json.loads(raw_gs)
            print(
                f"POST /vm/vtx_gpu_snap_probe -> HTTP {gs_code}: {json.dumps(gs_resp)}",
                flush=True,
            )
            if vtx_supported:
                assert gs_resp["supported"] is True, gs_resp
                assert gs_code in (200, 422), (gs_code, gs_resp)
                if gs_code == 200:
                    assert gs_resp["ok"] is True, gs_resp
                    assert gs_resp["checkpoint_cpl"] == 3, gs_resp
                    assert gs_resp["reload_cpl"] == 3, gs_resp
                    assert gs_resp["base_banner_seen"] is True, gs_resp
                    assert gs_resp["virtio_gpu_mmio_probed"] is True, gs_resp
                    assert gs_resp["capsets_verified"] is True, gs_resp
                    assert gs_resp["crc_base"] != 0, gs_resp
                    assert gs_resp["crc_reloaded"] != 0, gs_resp
                    assert gs_resp["crc_reloaded"] != gs_resp["crc_base"], gs_resp
                    assert gs_resp["gpu_flush_count"] >= 2, gs_resp
                    assert gs_resp["gpu_snapshot_crc_ok"] is True, gs_resp
                    assert gs_resp["persisted_bytes"] > 0, gs_resp
                    assert gs_resp["zero_pages_elided"] > 0, gs_resp
                    assert gs_resp["lz4_pages"] > 0, gs_resp
                    assert gs_resp["arena_bytes_mid"] == 0, gs_resp
                    assert gs_resp["reload_cow_pages"] >= 3, gs_resp
                    assert "CRANOS_VTX_GPU_RELOAD_OK" in gs_resp["reload_serial"], gs_resp
                    assert gs_resp["reload_sentinel_preserved"] is True, gs_resp
                    assert gs_resp["arena_bytes_after"] == 0, gs_resp
                    print(
                        f"PASS Intel VT-x live VirtIO-GPU + CRNVTXP1 cold-reload Zygote: "
                        f"boot_us={gs_resp['boot_to_checkpoint_us']} persist_us={gs_resp['persist_us']} "
                        f"reload_ram_us={gs_resp['cold_reload_ram_us']} fork_us={gs_resp['reload_fork_us']} "
                        f"exec_us={gs_resp['reload_exec_us']} persisted={gs_resp['persisted_bytes']}B "
                        f"zero_elided={gs_resp['zero_pages_elided']}/{gs_resp['total_pages']} "
                        f"lz4_pages={gs_resp['lz4_pages']} drm_init={gs_resp['linux_drm_initialized']} "
                        f"crc=(base:0x{gs_resp['crc_base']:08x},reload:0x{gs_resp['crc_reloaded']:08x}) "
                        f"arena_mid={gs_resp['arena_bytes_mid']} arena_after={gs_resp['arena_bytes_after']}",
                        flush=True,
                    )
            else:
                assert gs_code == 501, (gs_code, gs_resp)
                assert gs_resp["supported"] is False, gs_resp
                assert gs_resp["ok"] is False, gs_resp
                assert isinstance(gs_resp["error"], str) and gs_resp["error"].startswith(
                    "Intel VT-x unavailable:"
                ), gs_resp
                print(
                    f"PASS Intel VT-x GPU cold-reload probe non-VMX graceful fallback (HTTP 501): "
                    f"{gs_resp['error']}",
                    flush=True,
                )

            # Verify POST /vm/vtx_smp_huge_probe (simultaneous dual-core shared-EPT SMP + 2 MiB EPT hugepage lazy CoW).
            sh_code, raw_sh = client.post_json("/vm/vtx_smp_huge_probe", {})
            sh_resp = json.loads(raw_sh)
            print(
                f"POST /vm/vtx_smp_huge_probe -> HTTP {sh_code}: {json.dumps(sh_resp)}",
                flush=True,
            )
            if vtx_supported:
                assert sh_resp["supported"] is True, sh_resp
                assert sh_code in (200, 422), (sh_code, sh_resp)
                if sh_code == 200:
                    assert sh_resp["ok"] is True, sh_resp
                    assert sh_resp["vcpu0_host_apic"] != sh_resp["vcpu1_host_apic"], sh_resp
                    assert sh_resp["both_in_vmx_simultaneously"] is True, sh_resp
                    assert sh_resp["init_sipi_booted"] is True, sh_resp
                    assert sh_resp["sipi_ignored_count"] >= 1, sh_resp
                    assert sh_resp["ap_realmode_magic"] == 0x534D5031, sh_resp
                    assert sh_resp["shared_atomic_counter"] == 2000, sh_resp
                    assert sh_resp["ipi_0_to_1"] == 4 and sh_resp["ipi_1_to_0"] == 4, sh_resp
                    assert sh_resp["smp_snapshot_crc_ok"] is True, sh_resp
                    assert sh_resp["huge_2m_pages_base"] == 64, sh_resp
                    assert sh_resp["ept_table_pages_base"] == 3, sh_resp
                    assert sh_resp["leaf_reduction_factor"] == 512, sh_resp
                    assert sh_resp["huge_2m_pages_before_cow"] == 64, sh_resp
                    assert sh_resp["clone_a_lazy_splits_2m_to_4k"] > 0, sh_resp
                    assert (
                        sh_resp["clone_a_cow_4k_pages"]
                        > sh_resp["clone_a_lazy_splits_2m_to_4k"]
                    ), sh_resp
                    assert sh_resp["clone_a_huge_2m_preserved"] > 0, sh_resp
                    assert (
                        sh_resp["clone_a_huge_2m_preserved"]
                        + sh_resp["clone_a_lazy_splits_2m_to_4k"]
                        == 64
                    ), sh_resp
                    assert sh_resp["clone_b_lazy_splits_2m_to_4k"] > 0, sh_resp
                    assert sh_resp["clone_b_huge_2m_preserved"] > 0, sh_resp
                    assert sh_resp["clones_isolated"] is True, sh_resp
                    assert sh_resp["arena_bytes_after"] == 0, sh_resp
                    print(
                        f"PASS Intel VT-x live simultaneous dual-AP SMP + 2 MiB EPT hugepage lazy CoW: "
                        f"cores=(apic {sh_resp['vcpu0_host_apic']} || apic {sh_resp['vcpu1_host_apic']}) "
                        f"smp_us={sh_resp['smp_wall_us']} lock_xadd={sh_resp['shared_atomic_counter']} "
                        f"ipis=(0->1:{sh_resp['ipi_0_to_1']},1->0:{sh_resp['ipi_1_to_0']}) "
                        f"sipi_ignored={sh_resp['sipi_ignored_count']} "
                        f"huge2m=(base:{sh_resp['huge_2m_pages_base']},tables:{sh_resp['ept_table_pages_base']},512x) "
                        f"clone_a=(splits:{sh_resp['clone_a_lazy_splits_2m_to_4k']},cow4k:{sh_resp['clone_a_cow_4k_pages']},kept2m:{sh_resp['clone_a_huge_2m_preserved']},us:{sh_resp['clone_a_resume_us']}) "
                        f"clone_b=(splits:{sh_resp['clone_b_lazy_splits_2m_to_4k']},cow4k:{sh_resp['clone_b_cow_4k_pages']},kept2m:{sh_resp['clone_b_huge_2m_preserved']},us:{sh_resp['clone_b_resume_us']}) "
                        f"arena_after={sh_resp['arena_bytes_after']}",
                        flush=True,
                    )
            else:
                assert sh_code == 501, (sh_code, sh_resp)
                assert sh_resp["supported"] is False, sh_resp
                assert sh_resp["ok"] is False, sh_resp
                assert isinstance(sh_resp["error"], str) and sh_resp["error"].startswith(
                    "Intel VT-x unavailable:"
                ), sh_resp
                print(
                    f"PASS Intel VT-x SMP+Hugepage probe non-VMX graceful fallback (HTTP 501): "
                    f"{sh_resp['error']}",
                    flush=True,
                )

            # Verify POST /vm/vtx_pci_smp_linux_probe (2-vCPU Linux 6.18.65 SMP + ACPI/IOAPIC/PCIe ECAM + VirtIO-Balloon 16 MiB reclaim).
            psb_code, raw_psb = client.post_json("/vm/vtx_pci_smp_linux_probe", {})
            psb_resp = json.loads(raw_psb)
            print(
                f"POST /vm/vtx_pci_smp_linux_probe -> HTTP {psb_code}: {json.dumps(psb_resp)}",
                flush=True,
            )
            if vtx_supported:
                assert psb_resp["supported"] is True, psb_resp
                assert psb_code in (200, 422), (psb_code, psb_resp)
                if psb_code == 200:
                    assert psb_resp["ok"] is True, psb_resp
                    assert psb_resp["vcpu0_host_apic"] != psb_resp["vcpu1_host_apic"], psb_resp
                    assert psb_resp["both_in_vmx_simultaneously"] is True, psb_resp
                    assert psb_resp["online_cpus_text"].strip() == "0-1", psb_resp
                    assert psb_resp["observed_cpu0"] == 0, psb_resp
                    assert psb_resp["observed_cpu1"] == 1, psb_resp
                    assert psb_resp["observed_cpu_back"] == 0, psb_resp
                    assert psb_resp["smp_banner_seen"] is True, psb_resp
                    assert psb_resp["acpi_verified"] is True, psb_resp
                    assert psb_resp["ioapic_verified"] is True, psb_resp
                    assert psb_resp["pcie_ecam_verified"] is True, psb_resp
                    assert psb_resp["balloon_mmio_probed"] is True, psb_resp
                    assert psb_resp["balloon_snapshot_crc_ok"] is True, psb_resp
                    assert psb_resp["reclaimed_pages"] >= 4096, psb_resp
                    assert psb_resp["reclaimed_2m_chunks"] >= 8, psb_resp
                    assert psb_resp["lazy_unmap_splits"] >= 1, psb_resp
                    assert (
                        psb_resp["arena_bytes_before_inflate"]
                        - psb_resp["arena_bytes_after_inflate"]
                        >= 16 * 1024 * 1024
                    ), psb_resp
                    assert (
                        psb_resp["arena_bytes_after_deflate"]
                        == psb_resp["arena_bytes_before_inflate"]
                    ), psb_resp
                    assert psb_resp["deflate_writeback_ok"] is True, psb_resp
                    assert psb_resp["arena_bytes_after"] == 0, psb_resp
                    print(
                        f"PASS Intel VT-x live 2-vCPU Linux 6.18.65 SMP + ACPI/IOAPIC/PCIe ECAM + VirtIO-Balloon reclaim: "
                        f"cores=(apic {psb_resp['vcpu0_host_apic']} || apic {psb_resp['vcpu1_host_apic']}) "
                        f"boot_us={psb_resp['linux_smp_boot_us']} online={psb_resp['online_cpus_text'].strip()!r} "
                        f"migrate=({psb_resp['observed_cpu0']}->{psb_resp['observed_cpu1']}->{psb_resp['observed_cpu_back']}) "
                        f"balloon_drv={psb_resp['linux_balloon_driver_ok']} "
                        f"reclaimed={psb_resp['reclaimed_pages']}p/{psb_resp['arena_reclaimed_bytes']}B "
                        f"splits={psb_resp['lazy_unmap_splits']} arena=({psb_resp['arena_bytes_before_inflate']}->"
                        f"{psb_resp['arena_bytes_after_inflate']}->{psb_resp['arena_bytes_after_deflate']}->{psb_resp['arena_bytes_after']})",
                        flush=True,
                    )
            else:
                assert psb_code == 501, (psb_code, psb_resp)
                assert psb_resp["supported"] is False, psb_resp
                assert psb_resp["ok"] is False, psb_resp
                assert isinstance(psb_resp["error"], str) and psb_resp["error"].startswith(
                    "Intel VT-x unavailable:"
                ), psb_resp
                print(
                    f"PASS Intel VT-x PCI/SMP/Balloon probe non-VMX graceful fallback (HTTP 501): "
                    f"{psb_resp['error']}",
                    flush=True,
                )

            # Verify POST /vm/vtx_uefi_ovmf_probe (Unrestricted-Guest 16->32->64 UEFI reset vector,
            # fw_cfg, CMOS/RTC, ACPI PM Timer, PCIe NVMe + MSI, Bochs VBE GOP, CRNVTXU1 CoW fork).
            uefi_code, raw_uefi = client.post_json("/vm/vtx_uefi_ovmf_probe", {})
            uefi_resp = json.loads(raw_uefi)
            print(
                f"POST /vm/vtx_uefi_ovmf_probe -> HTTP {uefi_code}: {json.dumps(uefi_resp)}",
                flush=True,
            )
            if vtx_supported:
                assert uefi_code == 200, (uefi_code, uefi_resp)
                assert uefi_resp["supported"] is True, uefi_resp
                assert uefi_resp["ok"] is True, uefi_resp
                assert uefi_resp["reset_cs_base"] == 0xFFFF_0000, uefi_resp
                assert uefi_resp["reset_rip"] == 0xFFF0, uefi_resp
                assert uefi_resp["unrestricted_guest"] is True, uefi_resp
                assert uefi_resp["transitioned_16_to_32_to_64"] is True, uefi_resp
                assert uefi_resp["fw_cfg_verified"] is True, uefi_resp
                assert uefi_resp["cmos_rtc_verified"] is True, uefi_resp
                assert uefi_resp["pm_timer_monotonic"] is True, uefi_resp
                assert uefi_resp["pcie_nvme_probed"] is True, uefi_resp
                assert uefi_resp["nvme_msi_delivered"] is True, uefi_resp
                assert uefi_resp["nvme_msi_count_base"] >= 4, uefi_resp
                assert uefi_resp["nvme_msi_count_clone"] > uefi_resp["nvme_msi_count_base"], uefi_resp
                assert uefi_resp["nvme_sector_crc_ok"] is True, uefi_resp
                assert uefi_resp["nvme_clone_sector_crc_ok"] is True, uefi_resp
                assert uefi_resp["bochs_gop_enabled"] is True, uefi_resp
                assert uefi_resp["gop_frame1_crc"] != 0, uefi_resp
                assert uefi_resp["gop_frame2_crc"] != 0, uefi_resp
                assert uefi_resp["gop_frame1_crc"] != uefi_resp["gop_frame2_crc"], uefi_resp
                assert uefi_resp["base_frame1_preserved"] is True, uefi_resp
                assert uefi_resp["snapshot_crc_ok"] is True, uefi_resp
                assert uefi_resp["uefi_cow_fork_us"] < 1000, uefi_resp
                assert uefi_resp["clone_cow_4k_pages"] > 0, uefi_resp
                assert uefi_resp["clone_isolated"] is True, uefi_resp
                assert uefi_resp["arena_bytes_after"] == 0, uefi_resp
                print(
                    f"PASS Intel VT-x live 16->32->64 UEFI reset vector + fw_cfg + CMOS/PM + PCIe NVMe/MSI + Bochs GOP + CoW fork: "
                    f"boot_us={uefi_resp['uefi_boot_us']} fork_us={uefi_resp['uefi_cow_fork_us']} "
                    f"msi=(base:{uefi_resp['nvme_msi_count_base']},clone:{uefi_resp['nvme_msi_count_clone']}) "
                    f"gop=({uefi_resp['gop_width']}x{uefi_resp['gop_height']} "
                    f"f1:0x{uefi_resp['gop_frame1_crc']:08x} f2:0x{uefi_resp['gop_frame2_crc']:08x}) "
                    f"cow_4k={uefi_resp['clone_cow_4k_pages']} lazy_splits={uefi_resp['clone_lazy_splits_2m_to_4k']} "
                    f"snap={uefi_resp['snapshot_bytes']}B vpids=(base:{uefi_resp['base_vpid']},clone:{uefi_resp['clone_vpid']}) "
                    f"arena_after={uefi_resp['arena_bytes_after']}",
                    flush=True,
                )
            else:
                assert uefi_code == 501, (uefi_code, uefi_resp)
                assert uefi_resp["supported"] is False, uefi_resp
                assert uefi_resp["ok"] is False, uefi_resp
                assert isinstance(uefi_resp["error"], str) and uefi_resp["error"].startswith(
                    "Intel VT-x unavailable:"
                ), uefi_resp
                print(
                    f"PASS Intel VT-x UEFI/OVMF probe non-VMX graceful fallback (HTTP 501): "
                    f"{uefi_resp['error']}",
                    flush=True,
                )

            # Verify POST /vm/vtx_ovmf_platform_probe (PE32+ BOOTX64.EFI + PCIe xHCI HID Tablet +
            # PCIe E1000 NIC + CRNVTXW1 sub-ms CoW fork + live unmodified EDK2 OVMF.4m.fd boot!).
            plat_code, raw_plat = client.post_json("/vm/vtx_ovmf_platform_probe", {})
            plat_resp = json.loads(raw_plat)
            print(
                f"POST /vm/vtx_ovmf_platform_probe -> HTTP {plat_code}: {json.dumps(plat_resp)}",
                flush=True,
            )
            if vtx_supported:
                assert plat_code == 200, (plat_code, plat_resp)
                assert plat_resp["supported"] is True, plat_resp
                assert plat_resp["ok"] is True, plat_resp
                assert plat_resp["pe32_bootx64_loaded_from_nvme"] is True, plat_resp
                assert plat_resp["xhci_tablet_probed"] is True, plat_resp
                assert plat_resp["xhci_base_msi_ok"] is True, plat_resp
                assert plat_resp["xhci_clone_msi_ok"] is True, plat_resp
                assert plat_resp["xhci_coords_distinct"] is True, plat_resp
                assert plat_resp["e1000_probed"] is True, plat_resp
                assert plat_resp["e1000_tx_crc_ok"] is True, plat_resp
                assert plat_resp["e1000_rx_crc_ok"] is True, plat_resp
                assert plat_resp["e1000_clone_tx_rx_ok"] is True, plat_resp
                assert plat_resp["e1000_msi_delivered"] is True, plat_resp
                assert plat_resp["gop_frame1_crc"] != 0, plat_resp
                assert plat_resp["gop_frame2_crc"] != 0, plat_resp
                assert plat_resp["gop_frame1_crc"] != plat_resp["gop_frame2_crc"], plat_resp
                assert plat_resp["base_frame1_preserved"] is True, plat_resp
                assert plat_resp["clone_nvme_write_isolated"] is True, plat_resp
                assert plat_resp["snapshot_crc_ok"] is True, plat_resp
                assert plat_resp["cow_fork_us"] < 1000, plat_resp
                assert plat_resp["clone_cow_4k_pages"] > 0, plat_resp
                assert plat_resp["clone_isolated"] is True, plat_resp
                if ovmf_guest_fw is not None:
                    assert plat_resp["ovmf_present"] is True, plat_resp
                    assert plat_resp["ovmf_bootx64_executed"] is True, plat_resp
                    assert plat_resp["ovmf_efi_signature_ok"] is True, plat_resp
                    assert plat_resp["ovmf_debugcon_marker_seen"] is True, plat_resp
                    assert plat_resp["ovmf_nvme_reads"] > 0, plat_resp
                assert plat_resp["arena_bytes_after"] == 0, plat_resp
                print(
                    f"PASS Intel VT-x Phase 17 OVMF + PE32+ BOOTX64.EFI + PCIe xHCI/E1000 + CRNVTXW1 CoW fork: "
                    f"stage_a_boot_us={plat_resp['stage_a_boot_us']} fork_us={plat_resp['cow_fork_us']} "
                    f"xhci=(base:{plat_resp['xhci_base_coords']},clone:{plat_resp['xhci_clone_coords']}) "
                    f"e1000_msi=({plat_resp['e1000_msi_base']},{plat_resp['e1000_msi_clone']}) "
                    f"ovmf=(present:{plat_resp['ovmf_present']},bootx64:{plat_resp['ovmf_bootx64_executed']},"
                    f"us:{plat_resp['ovmf_boot_us']},exits:{plat_resp['ovmf_exits']},"
                    f"nvme_reads:{plat_resp['ovmf_nvme_reads']}) "
                    f"snap={plat_resp['snapshot_bytes']}B arena_after={plat_resp['arena_bytes_after']}",
                    flush=True,
                )
            else:
                assert plat_code == 501, (plat_code, plat_resp)
                assert plat_resp["supported"] is False, plat_resp
                assert plat_resp["ok"] is False, plat_resp
                assert isinstance(plat_resp["error"], str) and plat_resp["error"].startswith(
                    "Intel VT-x unavailable:"
                ), plat_resp
                print(
                    f"PASS Intel VT-x Phase 17 platform probe non-VMX graceful fallback (HTTP 501): "
                    f"{plat_resp['error']}",
                    flush=True,
                )

            # Verify POST /vm/vtx_ovmf_zygote_probe (Real 2-vCPU OVMF.4m.fd persistent CRNVTXW2
            # cold-reload -> destroy to 0 B -> sub-ms dual CoW clones + win_agent_proto round-trip!).
            z2_code, raw_z2 = client.post_json("/vm/vtx_ovmf_zygote_probe", {})
            z2_resp = json.loads(raw_z2)
            print(
                f"POST /vm/vtx_ovmf_zygote_probe -> HTTP {z2_code}: {json.dumps(z2_resp)}",
                flush=True,
            )
            if vtx_supported:
                assert z2_code == 200, (z2_code, z2_resp)
                assert z2_resp["supported"] is True, z2_resp
                assert z2_resp["ok"] is True, z2_resp
                if ovmf_guest_fw is not None:
                    assert z2_resp["ovmf_present"] is True, z2_resp
                    assert z2_resp["ovmf_smp_2vcpu_verified"] is True, z2_resp
                    assert z2_resp["ap_sipi_wakeups"] >= 1, z2_resp
                    assert z2_resp["ap_exits"] >= 1, z2_resp
                    assert z2_resp["vcpu0_host_apic"] != z2_resp["vcpu1_host_apic"], z2_resp
                    assert z2_resp["both_in_vmx_simultaneously"] is True, z2_resp
                    assert z2_resp["persisted_vcpus"] >= 2, z2_resp
                assert z2_resp["agent_handshake_ok"] is True, z2_resp
                assert z2_resp["persist_bundle_bytes"] > 0, z2_resp
                assert z2_resp["persist_compression_ratio_x100"] >= 200, z2_resp
                assert z2_resp["header_verify_noalloc_ok"] is True, z2_resp
                assert z2_resp["arena_bytes_mid"] == 0, z2_resp
                assert z2_resp["cow_fork_a_us"] < 1000, z2_resp
                assert z2_resp["cow_fork_b_us"] < 1000, z2_resp
                assert z2_resp["clone_a_agent_ok"] is True, z2_resp
                assert z2_resp["clone_b_agent_ok"] is True, z2_resp
                assert z2_resp["clone_agent_frames_distinct"] is True, z2_resp
                assert z2_resp["clone_xhci_coords_distinct"] is True, z2_resp
                assert z2_resp["clone_e1000_frames_distinct"] is True, z2_resp
                assert z2_resp["clone_nvme_isolated"] is True, z2_resp
                assert z2_resp["gop_crc_base"] != z2_resp["gop_crc_a"], z2_resp
                assert z2_resp["gop_crc_base"] != z2_resp["gop_crc_b"], z2_resp
                assert z2_resp["gop_crc_a"] != z2_resp["gop_crc_b"], z2_resp
                assert z2_resp["base_preserved"] is True, z2_resp
                assert z2_resp["clones_isolated"] is True, z2_resp
                assert z2_resp["arena_bytes_after"] == 0, z2_resp
                print(
                    f"PASS Intel VT-x Phase 18 2-vCPU OVMF.4m.fd persistent CRNVTXW2 + dual CoW clones + win_agent_proto: "
                    f"cores=(apic {z2_resp['vcpu0_host_apic']} || apic {z2_resp['vcpu1_host_apic']}) "
                    f"ap=(sipi:{z2_resp['ap_sipi_wakeups']},exits:{z2_resp['ap_exits']}) "
                    f"boot_us={z2_resp['ovmf_boot_us']} persist=({z2_resp['persist_bundle_bytes']}B,"
                    f"{z2_resp['persist_compression_ratio_x100']/100:.2f}x) "
                    f"reload_us={z2_resp['cold_reload_us']} "
                    f"forks=(A:{z2_resp['cow_fork_a_us']}us,B:{z2_resp['cow_fork_b_us']}us) "
                    f"pids=({z2_resp['clone_a_pid']},{z2_resp['clone_b_pid']}) "
                    f"gop=(base:0x{z2_resp['gop_crc_base']:08x},A:0x{z2_resp['gop_crc_a']:08x},B:0x{z2_resp['gop_crc_b']:08x}) "
                    f"arena=(mid:{z2_resp['arena_bytes_mid']},after:{z2_resp['arena_bytes_after']})",
                    flush=True,
                )
            else:
                assert z2_code == 501, (z2_code, z2_resp)
                assert z2_resp["supported"] is False, z2_resp
                assert z2_resp["ok"] is False, z2_resp
                assert isinstance(z2_resp["error"], str) and z2_resp["error"].startswith(
                    "Intel VT-x unavailable:"
                ), z2_resp
                print(
                    f"PASS Intel VT-x Phase 18 OVMF Zygote probe non-VMX graceful fallback (HTTP 501): "
                    f"{z2_resp['error']}",
                    flush=True,
                )

            # Verify POST /vm/vtx_virtio_dual_os_probe (Phase 19: 4-vCPU simultaneous SMP + remote
            # MSI-X + VirtIO-PCI Modern 1AF4:1042/1041/1050 + concurrent Dual-OS Linux+Windows!).
            p19_code, raw_p19 = client.post_json("/vm/vtx_virtio_dual_os_probe", {})
            p19_resp = json.loads(raw_p19)
            print(
                f"POST /vm/vtx_virtio_dual_os_probe -> HTTP {p19_code}: {json.dumps(p19_resp)}",
                flush=True,
            )
            if vtx_supported:
                assert p19_code == 200, (p19_code, p19_resp)
                assert p19_resp["supported"] is True, p19_resp
                assert p19_resp["ok"] is True, p19_resp
                assert p19_resp["smp4_all_in_vmx_simultaneously"] is True, p19_resp
                assert p19_resp["smp4_apics_distinct"] is True, p19_resp
                assert len(set(p19_resp["smp4_host_apics"])) == 4, p19_resp
                assert p19_resp["smp4_alive_mask"] == 0xF, p19_resp
                assert p19_resp["smp4_atomic_counter"] == 2000, p19_resp
                assert p19_resp["smp4_ring_ipis"] == [2, 2, 2, 2], p19_resp
                assert p19_resp["smp4_remote_msix_vcpu2"] == 1, p19_resp
                assert p19_resp["vmod_ecam_discovered"] is True, p19_resp
                assert p19_resp["vmod_msix_deliveries_base"] >= 7, p19_resp
                assert p19_resp["vmod_snapshot_bytes"] > 0, p19_resp
                assert p19_resp["vmod_snapshot_crc_ok"] is True, p19_resp
                assert p19_resp["vmod_cow_fork_a_us"] < 1000, p19_resp
                assert p19_resp["vmod_cow_fork_b_us"] < 1000, p19_resp
                assert p19_resp["vmod_blk_isolated"] is True, p19_resp
                assert p19_resp["vmod_net_isolated"] is True, p19_resp
                assert p19_resp["vmod_gpu_crc_base"] != p19_resp["vmod_gpu_crc_a"], p19_resp
                assert p19_resp["vmod_gpu_crc_base"] != p19_resp["vmod_gpu_crc_b"], p19_resp
                assert p19_resp["vmod_gpu_crc_a"] != p19_resp["vmod_gpu_crc_b"], p19_resp
                assert p19_resp["vmod_base_preserved"] is True, p19_resp
                assert p19_resp["dual_os_simultaneous"] is True, p19_resp
                assert p19_resp["dual_os_strictly_isolated"] is True, p19_resp
                assert p19_resp["linux_host_apic"] != p19_resp["windows_host_apic"], p19_resp
                assert p19_resp["linux_vpid"] != p19_resp["windows_vpid"], p19_resp
                assert p19_resp["linux_eptp"] != p19_resp["windows_eptp"], p19_resp
                assert p19_resp["linux_clone_ok"] is True, p19_resp
                assert p19_resp["windows_clone_ok"] is True, p19_resp
                assert p19_resp["linux_base_preserved"] is True, p19_resp
                assert p19_resp["windows_base_preserved"] is True, p19_resp
                assert p19_resp["linux_fb_crc32"] != p19_resp["windows_fb_crc32"], p19_resp
                assert p19_resp["arena_bytes_after"] == 0, p19_resp
                print(
                    f"PASS Intel VT-x Phase 19 VirtIO-PCI Modern + 4-vCPU SMP + Concurrent Dual-OS: "
                    f"smp4_apics={p19_resp['smp4_host_apics']} smp4_us={p19_resp['smp4_wall_us']} "
                    f"atomics={p19_resp['smp4_atomic_counter']} ring_ipis={p19_resp['smp4_ring_ipis']} "
                    f"remote_msix={p19_resp['smp4_remote_msix_vcpu2']} "
                    f"vmod_msix={p19_resp['vmod_msix_deliveries_base']} "
                    f"vmod_forks=(A:{p19_resp['vmod_cow_fork_a_us']}us,B:{p19_resp['vmod_cow_fork_b_us']}us) "
                    f"dual_os=(linux_apic:{p19_resp['linux_host_apic']}/vpid:{p19_resp['linux_vpid']} || "
                    f"win_apic:{p19_resp['windows_host_apic']}/vpid:{p19_resp['windows_vpid']}, "
                    f"win_ovmf={p19_resp['windows_ovmf_present']}, win_pid={p19_resp['windows_pid']}) "
                    f"arena_after={p19_resp['arena_bytes_after']}",
                    flush=True,
                )
            else:
                assert p19_code == 501, (p19_code, p19_resp)
                assert p19_resp["supported"] is False, p19_resp
                assert p19_resp["ok"] is False, p19_resp
                assert isinstance(p19_resp["error"], str) and p19_resp["error"].startswith(
                    "Intel VT-x unavailable:"
                ), p19_resp
                print(
                    f"PASS Intel VT-x Phase 19 VirtIO-Modern + Dual-OS probe non-VMX graceful fallback (HTTP 501): "
                    f"{p19_resp['error']}",
                    flush=True,
                )

            # Verify POST /vm/vtx_linux_zygote_probe (Phase 20: Real Linux 6.18 2-vCPU SMP +
            # VirtIO-Console 1AF4:1043 + VirtIO-FS Grant Portal 1AF4:105A + CRNVTXL2 persist ->
            # destroy 0 B -> cold reload -> concurrent dual sub-ms CoW clones on separate APs!).
            p20_code, raw_p20 = client.post_json("/vm/vtx_linux_zygote_probe", {})
            p20_resp = json.loads(raw_p20)
            print(
                f"POST /vm/vtx_linux_zygote_probe -> HTTP {p20_code}: {json.dumps(p20_resp)}",
                flush=True,
            )
            if vtx_supported:
                assert p20_code == 200, (p20_code, p20_resp)
                assert p20_resp["supported"] is True, p20_resp
                assert p20_resp["ok"] is True, p20_resp
                if p20_resp["real_linux_present"]:
                    assert p20_resp["vcpu_count"] >= 2, p20_resp
                    assert p20_resp["vcpu0_host_apic"] != p20_resp["vcpu1_host_apic"], p20_resp
                    assert p20_resp["both_boot_vcpus_in_vmx"] is True, p20_resp
                    assert "Linux version 6.18" in p20_resp["kernel_version"], p20_resp
                    assert p20_resp["online_cpus"].strip() == "0-1", p20_resp
                    assert p20_resp["observed_cpu0"] == 0, p20_resp
                    assert p20_resp["observed_cpu1"] == 1, p20_resp
                    assert p20_resp["observed_cpu_back"] == 0, p20_resp
                assert p20_resp["ready_banner_seen"] is True, p20_resp
                assert p20_resp["ecam_5dev_discovered"] is True, p20_resp
                assert p20_resp["base_console_ok"] is True, p20_resp
                assert p20_resp["base_portal_ok"] is True, p20_resp
                assert p20_resp["base_portal_traversal_blocked"] is True, p20_resp
                assert p20_resp["persist_bundle_bytes"] > 0, p20_resp
                assert p20_resp["persist_compression_ratio_x100"] >= 200, p20_resp
                assert p20_resp["header_verify_noalloc_ok"] is True, p20_resp
                assert p20_resp["arena_bytes_mid"] == 0, p20_resp
                assert p20_resp["clones_in_vmx_simultaneously"] is True, p20_resp
                assert p20_resp["clone_a_host_apic"] != p20_resp["clone_b_host_apic"], p20_resp
                assert p20_resp["clone_a_vpid"] != p20_resp["clone_b_vpid"], p20_resp
                assert p20_resp["clone_a_eptp"] != p20_resp["clone_b_eptp"], p20_resp
                assert p20_resp["cow_fork_a_us"] < 1000, p20_resp
                assert p20_resp["cow_fork_b_us"] < 1000, p20_resp
                assert p20_resp["clone_a_ok"] is True, p20_resp
                assert p20_resp["clone_b_ok"] is True, p20_resp
                assert p20_resp["clone_console_distinct"] is True, p20_resp
                assert p20_resp["clone_portal_isolated"] is True, p20_resp
                assert p20_resp["clone_blk_isolated"] is True, p20_resp
                assert p20_resp["clone_net_isolated"] is True, p20_resp
                assert p20_resp["clone_gpu_distinct"] is True, p20_resp
                assert p20_resp["base_preserved"] is True, p20_resp
                assert p20_resp["arena_bytes_after"] == 0, p20_resp
                print(
                    f"PASS Intel VT-x Phase 20 Real Linux 6.18 2-vCPU SMP + CRNVTXL2 + Concurrent Dual CoW Clones: "
                    f"real_linux={p20_resp['real_linux_present']} online='{p20_resp['online_cpus']}' "
                    f"boot_cores=(apic {p20_resp['vcpu0_host_apic']} || apic {p20_resp['vcpu1_host_apic']}) "
                    f"boot_us={p20_resp['boot_us']} persist=({p20_resp['persist_bundle_bytes']}B,"
                    f"{p20_resp['persist_compression_ratio_x100']/100:.2f}x) "
                    f"reload_us={p20_resp['cold_reload_us']} "
                    f"clones=(apic {p20_resp['clone_a_host_apic']}:{p20_resp['cow_fork_a_us']}us || "
                    f"apic {p20_resp['clone_b_host_apic']}:{p20_resp['cow_fork_b_us']}us) "
                    f"gpu=(base:0x{p20_resp['gpu_crc_base']:08x},A:0x{p20_resp['gpu_crc_a']:08x},B:0x{p20_resp['gpu_crc_b']:08x}) "
                    f"arena=(mid:{p20_resp['arena_bytes_mid']},after:{p20_resp['arena_bytes_after']})",
                    flush=True,
                )
            else:
                assert p20_code == 501, (p20_code, p20_resp)
                assert p20_resp["supported"] is False, p20_resp
                assert p20_resp["ok"] is False, p20_resp
                assert isinstance(p20_resp["error"], str) and p20_resp["error"].startswith(
                    "Intel VT-x unavailable:"
                ), p20_resp
                print(
                    f"PASS Intel VT-x Phase 20 Linux Zygote probe non-VMX graceful fallback (HTTP 501): "
                    f"{p20_resp['error']}",
                    flush=True,
                )

            # Verify POST /vm/vtx_media_balloon_probe (Phase 21: 8-device VirtIO-PCI Modern bus
            # Input 1AF4:1052 + Sound 1AF4:1059 + Dynamic Balloon 1AF4:1045 + cold-reloaded
            # CRNVTXL2 || CRNVTXW2 + adversarial crash-isolated Rogue Clone C reclaim!).
            p21_code, raw_p21 = client.post_json("/vm/vtx_media_balloon_probe", {})
            p21_resp = json.loads(raw_p21)
            print(
                f"POST /vm/vtx_media_balloon_probe -> HTTP {p21_code}: {json.dumps(p21_resp)}",
                flush=True,
            )
            if vtx_supported:
                assert p21_code == 200, (p21_code, p21_resp)
                assert p21_resp["supported"] is True, p21_resp
                assert p21_resp["ok"] is True, p21_resp
                assert p21_resp["ecam_8dev_discovered"] is True, p21_resp
                assert p21_resp["input_events_delivered"] >= 4, p21_resp
                assert p21_resp["input_msix_deliveries"] >= 1, p21_resp
                assert p21_resp["sound_pcm_frames_played"] >= 1, p21_resp
                assert p21_resp["sound_pcm_crc32"] != 0, p21_resp
                assert p21_resp["sound_underruns"] == 0, p21_resp
                assert p21_resp["sound_msix_deliveries"] >= 5, p21_resp
                assert p21_resp["balloon_inflated_pages"] >= 2048, p21_resp
                assert p21_resp["balloon_reclaimed_2m_chunks"] >= 4, p21_resp
                assert p21_resp["balloon_arena_reclaimed_bytes"] >= 8 * 1024 * 1024, p21_resp
                assert p21_resp["balloon_arena_restored_ok"] is True, p21_resp
                assert p21_resp["balloon_deflate_writeback_ok"] is True, p21_resp
                assert p21_resp["balloon_stats_ok"] is True, p21_resp
                assert p21_resp["balloon_hostile_pfns_rejected"] >= 3, p21_resp
                assert p21_resp["crnvtxb1_verify_noalloc_ok"] is True, p21_resp
                assert p21_resp["crnvtxb1_roundtrip_ok"] is True, p21_resp
                assert p21_resp["arena_bytes_mid"] == 0, p21_resp
                assert p21_resp["linux_crnvtxl2_reloaded"] is True, p21_resp
                assert p21_resp["ovmf_crnvtxw2_reloaded"] is True, p21_resp
                assert p21_resp["dual_reloaded_simultaneous"] is True, p21_resp
                assert p21_resp["linux_host_apic"] != p21_resp["ovmf_host_apic"], p21_resp
                assert p21_resp["linux_vpid"] != p21_resp["ovmf_vpid"], p21_resp
                assert p21_resp["linux_eptp"] != p21_resp["ovmf_eptp"], p21_resp
                assert p21_resp["linux_cow_fork_us"] < 1000, p21_resp
                assert p21_resp["ovmf_cow_fork_us"] < 1000, p21_resp
                assert p21_resp["linux_clone_ok"] is True, p21_resp
                assert p21_resp["ovmf_clone_ok"] is True, p21_resp
                assert p21_resp["linux_base_preserved"] is True, p21_resp
                assert p21_resp["ovmf_base_preserved"] is True, p21_resp
                assert p21_resp["rogue_triple_fault_trapped"] is True, p21_resp
                assert p21_resp["rogue_ept_violation_trapped"] is True, p21_resp
                assert p21_resp["rogue_dma_attack_blocked"] is True, p21_resp
                assert (
                    p21_resp["rogue_arena_reclaimed_bytes"]
                    == p21_resp["rogue_arena_peak_delta"]
                ), p21_resp
                assert p21_resp["survivor_linux_healthy_after_crash"] is True, p21_resp
                assert p21_resp["survivor_ovmf_healthy_after_crash"] is True, p21_resp
                assert p21_resp["arena_bytes_after"] == 0, p21_resp
                print(
                    f"PASS Intel VT-x Phase 21 8-Device VirtIO Modern + Dynamic Balloon + "
                    f"Cold-Reloaded Dual-OS + Crash-Isolated Reclaim: "
                    f"input={p21_resp['input_events_delivered']}ev "
                    f"sound=0x{p21_resp['sound_pcm_crc32']:08x} "
                    f"balloon=({p21_resp['balloon_inflated_pages']}p,"
                    f"{p21_resp['balloon_arena_reclaimed_bytes']//(1024*1024)}MiB reclaimed) "
                    f"dual=(linux_apic:{p21_resp['linux_host_apic']}/{p21_resp['linux_cow_fork_us']}us || "
                    f"ovmf_apic:{p21_resp['ovmf_host_apic']}/{p21_resp['ovmf_cow_fork_us']}us) "
                    f"rogue=(tf:True,ept:True,dma:True,reclaimed:{p21_resp['rogue_arena_reclaimed_bytes']//(1024*1024)}MiB) "
                    f"arena=(mid:{p21_resp['arena_bytes_mid']},after:{p21_resp['arena_bytes_after']})",
                    flush=True,
                )
            else:
                assert p21_code == 501, (p21_code, p21_resp)
                assert p21_resp["supported"] is False, p21_resp
                assert p21_resp["ok"] is False, p21_resp
                assert isinstance(p21_resp["error"], str) and p21_resp["error"].startswith(
                    "Intel VT-x unavailable:"
                ), p21_resp
                print(
                    f"PASS Intel VT-x Phase 21 Media+Balloon+Isolation probe non-VMX graceful fallback (HTTP 501): "
                    f"{p21_resp['error']}",
                    flush=True,
                )

            # Verify POST /vm/vtx_venus_v2_nested_probe (Phase 22: VirtIO-GPU Venus 3D fence ring +
            # Real Linux 6.18.65 VMCALL Zygote/V2 multi-window bridge + 2-level App Re-Snapshot
            # Base -> Child A -> CRNVTXL2 -> Destroy 0 B -> Cold-Reload -> Grandchildren A1 || A2!).
            p22_code, raw_p22 = client.post_json("/vm/vtx_venus_v2_nested_probe", {})
            p22_resp = json.loads(raw_p22)
            print(
                f"POST /vm/vtx_venus_v2_nested_probe -> HTTP {p22_code}: {json.dumps(p22_resp)}",
                flush=True,
            )
            if vtx_supported:
                assert p22_code == 200, (p22_code, p22_resp)
                assert p22_resp["supported"] is True, p22_resp
                assert p22_resp["ok"] is True, p22_resp
                assert p22_resp["zygote_hello_ok"] is True, p22_resp
                assert p22_resp["zygote_spawn_roundtrip_ok"] is True, p22_resp
                assert p22_resp["wmv2_probe_ok"] is True, p22_resp
                assert p22_resp["child_a_win_count"] >= 2, p22_resp
                assert p22_resp["child_a_win1_crc"] != 0, p22_resp
                assert p22_resp["child_a_win2_crc"] != 0, p22_resp
                assert p22_resp["child_a_win1_crc"] != p22_resp["child_a_win2_crc"], p22_resp
                assert p22_resp["child_a_targeted_input_ok"] is True, p22_resp
                assert p22_resp["child_a_venus_capset_ok"] is True, p22_resp
                assert p22_resp["child_a_venus_fence"] == 1, p22_resp
                assert p22_resp["child_a_venus_crc"] != 0, p22_resp
                assert p22_resp["child_a_venus_msix"] >= 1, p22_resp
                assert p22_resp["sha256_distinct"] is True, p22_resp
                assert p22_resp["child_a_lineage_gen"] == 1, p22_resp
                assert p22_resp["child_a_parent_sha_matches_base"] is True, p22_resp
                assert p22_resp["child_a_crnvtxl2_noalloc_ok"] is True, p22_resp
                assert p22_resp["child_a_crnvtx22_noalloc_ok"] is True, p22_resp
                assert p22_resp["arena_bytes_mid"] == 0, p22_resp
                assert p22_resp["a1_ok"] is True, p22_resp
                assert p22_resp["a2_ok"] is True, p22_resp
                assert p22_resp["a1_host_apic"] != p22_resp["a2_host_apic"], p22_resp
                assert p22_resp["a1_vpid"] != p22_resp["a2_vpid"], p22_resp
                assert p22_resp["a1_eptp"] != p22_resp["a2_eptp"], p22_resp
                assert p22_resp["a1_fork_us"] < 1000, p22_resp
                assert p22_resp["a2_fork_us"] < 1000, p22_resp
                assert p22_resp["grandchildren_simultaneous"] is True, p22_resp
                assert p22_resp["a1_inherited_child_a"] is True, p22_resp
                assert p22_resp["a2_inherited_child_a"] is True, p22_resp
                assert p22_resp["a1_win1_crc"] != p22_resp["a2_win1_crc"], p22_resp
                assert p22_resp["a1_win2_crc"] != p22_resp["a2_win2_crc"], p22_resp
                assert p22_resp["a1_win1_crc"] != p22_resp["child_a_win1_crc"], p22_resp
                assert p22_resp["a2_win1_crc"] != p22_resp["child_a_win1_crc"], p22_resp
                assert p22_resp["a1_venus_fence"] > p22_resp["child_a_venus_fence"], p22_resp
                assert p22_resp["a2_venus_fence"] > p22_resp["child_a_venus_fence"], p22_resp
                assert p22_resp["a1_venus_fence"] != p22_resp["a2_venus_fence"], p22_resp
                assert p22_resp["a1_venus_crc"] != p22_resp["a2_venus_crc"], p22_resp
                assert p22_resp["a1_venus_msix"] >= 1, p22_resp
                assert p22_resp["a2_venus_msix"] >= 1, p22_resp
                assert p22_resp["base_snapshot_preserved"] is True, p22_resp
                assert p22_resp["child_a_snapshot_preserved"] is True, p22_resp
                assert p22_resp["arena_bytes_after"] == 0, p22_resp
                print(
                    f"PASS Intel VT-x Phase 22 Venus 3D + VMCALL Zygote/V2 Multi-Window + "
                    f"2-Level App Re-Snapshot: real_linux={p22_resp['real_linux_present']} "
                    f"lineage=(base:{p22_resp['base_sha256_prefix']}->childA:{p22_resp['child_a_sha256_prefix']}) "
                    f"childA=(wins:{p22_resp['child_a_win_count']},venus_f:{p22_resp['child_a_venus_fence']},reload:{p22_resp['child_a_reload_us']}us) "
                    f"gc=(A1:apic {p22_resp['a1_host_apic']}/{p22_resp['a1_fork_us']}us/f{p22_resp['a1_venus_fence']} || "
                    f"A2:apic {p22_resp['a2_host_apic']}/{p22_resp['a2_fork_us']}us/f{p22_resp['a2_venus_fence']}) "
                    f"arena=(mid:{p22_resp['arena_bytes_mid']},after:{p22_resp['arena_bytes_after']})",
                    flush=True,
                )
            else:
                assert p22_code == 501, (p22_code, p22_resp)
                assert p22_resp["supported"] is False, p22_resp
                assert p22_resp["ok"] is False, p22_resp
                assert isinstance(p22_resp["error"], str) and p22_resp["error"].startswith(
                    "Intel VT-x unavailable:"
                ), p22_resp
                print(
                    f"PASS Intel VT-x Phase 22 Venus+V2+Multi-Gen probe non-VMX graceful fallback (HTTP 501): "
                    f"{p22_resp['error']}",
                    flush=True,
                )

            # Verify POST /vm/vtx_host_services_dualos_probe (Phase 23: Full Host-Services VMCALL
            # Suite [Storage/Clipboard/Intent/CranVR-Audio] + Dynamic 4 MiB Balloon Transfer +
            # Simultaneous Real Linux 6.18.65 || Real 2-vCPU OVMF + Live Rogue Fault-Isolation!).
            p23_code, raw_p23 = client.post_json("/vm/vtx_host_services_dualos_probe", {})
            p23_resp = json.loads(raw_p23)
            print(
                f"POST /vm/vtx_host_services_dualos_probe -> HTTP {p23_code}: {json.dumps(p23_resp)}",
                flush=True,
            )
            if vtx_supported:
                assert p23_code == 200, (p23_code, p23_resp)
                assert p23_resp["supported"] is True, p23_resp
                assert p23_resp["ok"] is True, p23_resp
                assert p23_resp["balloon_transfer_bytes"] >= 4 * 1024 * 1024, p23_resp
                assert p23_resp["balloon_transfer_conserved_ok"] is True, p23_resp
                assert p23_resp["sound_pcm_crc32"] != 0, p23_resp
                assert p23_resp["input_events_delivered"] >= 4, p23_resp
                assert p23_resp["storage_claim_write_read_ok"] is True, p23_resp
                assert p23_resp["storage_rename_fsync_receipt"] != 0, p23_resp
                assert p23_resp["storage_traversal_denied"] is True, p23_resp
                assert p23_resp["clipboard_copy_ok"] is True, p23_resp
                assert p23_resp["clipboard_manual_denied_ok"] is True, p23_resp
                assert p23_resp["clipboard_approved_paste_ok"] is True, p23_resp
                assert p23_resp["intent_delivered_to_ovmf_ok"] is True, p23_resp
                assert p23_resp["vr_frame_seq"] >= 1, p23_resp
                assert p23_resp["vr_venus_fence"] >= 1, p23_resp
                assert p23_resp["vr_av_skew_us"] <= 8_000, p23_resp
                assert p23_resp["vr_left_crc"] != 0, p23_resp
                assert p23_resp["vr_right_crc"] != 0, p23_resp
                assert p23_resp["vr_left_crc"] != p23_resp["vr_right_crc"], p23_resp
                assert p23_resp["crnvtxh2_noalloc_ok"] is True, p23_resp
                assert p23_resp["arena_bytes_mid"] == 0, p23_resp
                assert p23_resp["dual_os_simultaneous"] is True, p23_resp
                assert p23_resp["linux_host_apic"] != p23_resp["ovmf_host_apic"], p23_resp
                assert p23_resp["linux_vpid"] != p23_resp["ovmf_vpid"], p23_resp
                assert p23_resp["linux_eptp"] != p23_resp["ovmf_eptp"], p23_resp
                assert p23_resp["linux_win_count"] >= 2, p23_resp
                assert p23_resp["linux_ok"] is True, p23_resp
                assert p23_resp["ovmf_ok"] is True, p23_resp
                assert p23_resp["ovmf_pid"] == 4001, p23_resp
                assert p23_resp["rogue_malformed_vmcalls_rejected"] >= 4, p23_resp
                assert p23_resp["rogue_triple_fault_trapped"] is True, p23_resp
                assert p23_resp["rogue_ept_violation_trapped"] is True, p23_resp
                assert p23_resp["rogue_locks_revoked"] >= 1, p23_resp
                assert p23_resp["rogue_arena_peak_delta"] >= 2 * 1024 * 1024, p23_resp
                assert (
                    p23_resp["rogue_arena_reclaimed_bytes"]
                    == p23_resp["rogue_arena_peak_delta"]
                ), p23_resp
                assert p23_resp["linux_base_preserved"] is True, p23_resp
                assert p23_resp["ovmf_base_preserved"] is True, p23_resp
                assert p23_resp["arena_bytes_after"] == 0, p23_resp
                print(
                    f"PASS Intel VT-x Phase 23 Full Host-Services VMCALL Suite + Dual-OS + "
                    f"Fault-Isolated Reclaim: real_linux={p23_resp['real_linux_present']} "
                    f"ovmf={p23_resp['ovmf_present']} "
                    f"balloon={p23_resp['balloon_transfer_bytes']//(1024*1024)}MiB/{p23_resp['balloon_transfer_us']}us "
                    f"vr=(f{p23_resp['vr_venus_fence']},skew:{p23_resp['vr_av_skew_us']}us,"
                    f"L:0x{p23_resp['vr_left_crc']:08x}/R:0x{p23_resp['vr_right_crc']:08x}) "
                    f"dual=(linux:apic {p23_resp['linux_host_apic']}/{p23_resp['linux_fork_us']}us || "
                    f"ovmf:apic {p23_resp['ovmf_host_apic']}/{p23_resp['ovmf_fork_us']}us,intent:True) "
                    f"rogue=(rej:{p23_resp['rogue_malformed_vmcalls_rejected']},locks_rev:{p23_resp['rogue_locks_revoked']},"
                    f"reclaimed:{p23_resp['rogue_arena_reclaimed_bytes']//(1024*1024)}MiB) "
                    f"arena=(mid:{p23_resp['arena_bytes_mid']},after:{p23_resp['arena_bytes_after']})",
                    flush=True,
                )
            else:
                assert p23_code == 501, (p23_code, p23_resp)
                assert p23_resp["supported"] is False, p23_resp
                assert p23_resp["ok"] is False, p23_resp
                assert isinstance(p23_resp["error"], str) and p23_resp["error"].startswith(
                    "Intel VT-x unavailable:"
                ), p23_resp
                print(
                    f"PASS Intel VT-x Phase 23 Host-Services+Dual-OS probe non-VMX graceful fallback (HTTP 501): "
                    f"{p23_resp['error']}",
                    flush=True,
                )

            # Verify POST /vm/vtx_vtd_pci_lifecycle_probe (Phase 24: VT-d SLPT/IRTE PCI Passthrough
            # Mediation + AEAD-Sealed CRNVTX24 Lifecycle + 4-Container Simultaneous Dual-OS +
            # Fail-Closed S3 Quiesce/FLR/Cold-Resume!).
            p24_code, raw_p24 = client.post_json("/vm/vtx_vtd_pci_lifecycle_probe", {})
            p24_resp = json.loads(raw_p24)
            print(
                f"POST /vm/vtx_vtd_pci_lifecycle_probe -> HTTP {p24_code}: {json.dumps(p24_resp)}",
                flush=True,
            )
            if vtx_supported:
                assert p24_code == 200, (p24_code, p24_resp)
                assert p24_resp["supported"] is True, p24_resp
                assert p24_resp["ok"] is True, p24_resp
                assert p24_resp["arena_bytes_mid"] == 0, p24_resp
                assert p24_resp["quota_overrun_rejected"] is True, p24_resp
                assert p24_resp["vtd_attach_ok"] is True, p24_resp
                assert p24_resp["vtd_dma_ok"] is True, p24_resp
                assert p24_resp["vtd_irte_msi_ok"] is True, p24_resp
                assert p24_resp["vtd_rogue_dma_rejected"] >= 2, p24_resp
                assert p24_resp["vtd_forged_irte_rejected"] >= 2, p24_resp
                assert p24_resp["all_4_simultaneous"] is True, p24_resp
                assert len(set(p24_resp["host_apics"])) == 4, p24_resp
                assert len(set(p24_resp["vpids"])) == 4, p24_resp
                assert len(set(p24_resp["eptps"])) == 4, p24_resp
                assert p24_resp["linux1_ok"] is True, p24_resp
                assert p24_resp["linux2_ok"] is True, p24_resp
                assert p24_resp["ovmf1_ok"] is True, p24_resp
                assert p24_resp["ovmf2_ok"] is True, p24_resp
                assert p24_resp["ovmf1_pid"] == 4001, p24_resp
                assert p24_resp["ovmf2_pid"] == 4002, p24_resp
                assert p24_resp["s3_refused_with_live_dma"] is True, p24_resp
                assert p24_resp["flr_detach_ok"] is True, p24_resp
                assert p24_resp["post_flr_dma_rejected"] is True, p24_resp
                assert p24_resp["crnvtx24_bytes"] > 96, p24_resp
                assert p24_resp["crnvtx24_header_noalloc_ok"] is True, p24_resp
                assert p24_resp["crnvtx24_tamper_rejected"] is True, p24_resp
                assert p24_resp["crnvtx24_rollback_rejected"] is True, p24_resp
                assert p24_resp["arena_bytes_s3_cold"] == 0, p24_resp
                assert p24_resp["s3_resumed_containers"] == 4, p24_resp
                assert p24_resp["post_s3_linux_ok"] is True, p24_resp
                assert p24_resp["post_s3_ovmf_ok"] is True, p24_resp
                assert p24_resp["vtd_active_domains_after"] == 0, p24_resp
                assert p24_resp["vtd_active_devices_after"] == 0, p24_resp
                assert p24_resp["arena_bytes_after"] == 0, p24_resp
                print(
                    f"PASS Intel VT-x Phase 24 VT-d SLPT/IRTE + AEAD CRNVTX24 + 4-Container S3 Lifecycle: "
                    f"real_linux={p24_resp['real_linux_present']} ovmf={p24_resp['ovmf_present']} "
                    f"4x_sim=(apics:{p24_resp['host_apics']},forks:[{p24_resp['linux1_fork_us']},{p24_resp['linux2_fork_us']},{p24_resp['ovmf1_fork_us']},{p24_resp['ovmf2_fork_us']}]us) "
                    f"vtd=(rogue_dma:{p24_resp['vtd_rogue_dma_rejected']},forged_irte:{p24_resp['vtd_forged_irte_rejected']},flr:True) "
                    f"crnvtx24=({p24_resp['crnvtx24_bytes']}B,seal:{p24_resp['crnvtx24_seal_us']}us,resume:{p24_resp['crnvtx24_resume_us']}us,s3_cold:0B,resumed:4) "
                    f"arena=(mid:{p24_resp['arena_bytes_mid']},s3:{p24_resp['arena_bytes_s3_cold']},after:{p24_resp['arena_bytes_after']})",
                    flush=True,
                )
            else:
                assert p24_code == 501, (p24_code, p24_resp)
                assert p24_resp["supported"] is False, p24_resp
                assert p24_resp["ok"] is False, p24_resp
                assert isinstance(p24_resp["error"], str) and p24_resp["error"].startswith(
                    "Intel VT-x unavailable:"
                ), p24_resp
                print(
                    f"PASS Intel VT-x Phase 24 VT-d/PCI/Sealed-S3 probe non-VMX graceful fallback (HTTP 501): "
                    f"{p24_resp['error']}",
                    flush=True,
                )

            # Verify POST /vm/vtx_ipc_build_budget_probe (Phase 25: Cross-Container Capability IPC,
            # 3-Generation CRNVTX25 Transactional Rollback, & 60 Hz / Track-F 100x Worker Cancel!).
            p25_code, raw_p25 = client.post_json("/vm/vtx_ipc_build_budget_probe", {})
            p25_resp = json.loads(raw_p25)
            print(
                f"POST /vm/vtx_ipc_build_budget_probe -> HTTP {p25_code}: {json.dumps(p25_resp)}",
                flush=True,
            )
            if vtx_supported:
                assert p25_code == 200, (p25_code, p25_resp)
                assert p25_resp["supported"] is True, p25_resp
                assert p25_resp["ok"] is True, p25_resp
                assert p25_resp["arena_bytes_mid"] == 0, p25_resp
                assert p25_resp["all_3_simultaneous"] is True, p25_resp
                assert (
                    len(
                        {
                            p25_resp["interactive_host_apic"],
                            p25_resp["ovmf_host_apic"],
                            p25_resp["worker_host_apic"],
                        }
                    )
                    == 3
                ), p25_resp
                assert p25_resp["interactive_vpid"] != p25_resp["ovmf_vpid"], p25_resp
                assert p25_resp["interactive_ok"] is True, p25_resp
                assert p25_resp["ovmf_ok"] is True, p25_resp
                assert p25_resp["ovmf_pid"] == 4001, p25_resp
                assert 0 < p25_resp["interactive_p99_us"] < 16_600, p25_resp
                assert p25_resp["interactive_budget_violations"] == 0, p25_resp
                assert p25_resp["ipc_transfers_ok"] >= 2, p25_resp
                assert p25_resp["ipc_artifact_receipt_ok"] is True, p25_resp
                assert p25_resp["ipc_rogue_rejected"] >= 3, p25_resp
                assert p25_resp["ipc_revoked_rejected"] is True, p25_resp
                assert p25_resp["rollback_promotions_ok"] >= 1, p25_resp
                assert p25_resp["rollback_candidate_reverted_ok"] is True, p25_resp
                assert p25_resp["rollback_recovery_immutable_ok"] is True, p25_resp
                assert p25_resp["rollback_anti_rollback_ok"] is True, p25_resp
                assert p25_resp["crnvtx25_receipt_noalloc_ok"] is True, p25_resp
                assert p25_resp["crnvtx25_tamper_rejected"] is True, p25_resp
                assert p25_resp["worker_crash_trapped"] is True, p25_resp
                assert p25_resp["worker_cancel_cycles_ok"] >= 100, p25_resp
                assert p25_resp["max_worker_cancel_us"] < 100_000, p25_resp
                assert p25_resp["starvation_blocked"] >= 2, p25_resp
                assert p25_resp["leaked_pages"] == 0, p25_resp
                assert p25_resp["leaked_handles"] == 0, p25_resp
                assert p25_resp["leaked_grants"] == 0, p25_resp
                assert p25_resp["arena_bytes_after"] == 0, p25_resp
                print(
                    f"PASS Intel VT-x Phase 25 Capability IPC + 3-Gen CRNVTX25 Rollback + "
                    f"60Hz/Track-F 100x Worker Cancel: real_linux={p25_resp['real_linux_present']} "
                    f"ovmf={p25_resp['ovmf_present']} 3x_sim=(apics:[{p25_resp['interactive_host_apic']},"
                    f"{p25_resp['ovmf_host_apic']},{p25_resp['worker_host_apic']}]) "
                    f"p99={p25_resp['interactive_p99_us']}us(<16.6ms) "
                    f"ipc=(ok:{p25_resp['ipc_transfers_ok']},rogue_rej:{p25_resp['ipc_rogue_rejected']},rev_rej:True) "
                    f"worker=(crash_trapped:True,cancels:{p25_resp['worker_cancel_cycles_ok']},max:{p25_resp['max_worker_cancel_us']}us,"
                    f"leaks:0p/0h/0g) arena=(mid:{p25_resp['arena_bytes_mid']},after:{p25_resp['arena_bytes_after']})",
                    flush=True,
                )
            else:
                assert p25_code == 501, (p25_code, p25_resp)
                assert p25_resp["supported"] is False, p25_resp
                assert p25_resp["ok"] is False, p25_resp
                assert isinstance(p25_resp["error"], str) and p25_resp["error"].startswith(
                    "Intel VT-x unavailable:"
                ), p25_resp
                print(
                    f"PASS Intel VT-x Phase 25 IPC/Rollback/Worker-Budget probe non-VMX graceful fallback (HTTP 501): "
                    f"{p25_resp['error']}",
                    flush=True,
                )

            # 25. Intel VT-x Phase 26: Track-F Reproducible A->B->C Bootstrap Chain (CRNVTX26) +
            #     Fault-Injected Isolated Native Peripheral Driver Sandbox on Live 4-Core Intel Silicon!
            p26_code, raw_p26 = client.post_json("/vm/vtx_bootstrap_driver_sandbox_probe", {})
            p26_resp = json.loads(raw_p26)
            print(
                f"POST /vm/vtx_bootstrap_driver_sandbox_probe -> HTTP {p26_code}: {json.dumps(p26_resp, sort_keys=True)}",
                flush=True,
            )
            if vtx_supported:
                assert p26_code == 200, (p26_code, p26_resp)
                assert p26_resp["supported"] is True, p26_resp
                assert p26_resp["ok"] is True, p26_resp
                assert p26_resp["error"] is None, p26_resp
                assert p26_resp["arena_bytes_mid"] == 0, p26_resp
                assert p26_resp["all_4_simultaneous"] is True, p26_resp
                p26_apics = [
                    p26_resp["interactive_host_apic"],
                    p26_resp["ovmf_host_apic"],
                    p26_resp["bootstrap_host_apic"],
                    p26_resp["driver_host_apic"],
                ]
                assert len(set(p26_apics)) == 4, p26_resp
                assert p26_resp["interactive_vpid"] > 0, p26_resp
                assert p26_resp["ovmf_vpid"] > 0, p26_resp
                assert p26_resp["interactive_vpid"] != p26_resp["ovmf_vpid"], p26_resp
                assert p26_resp["interactive_ok"] is True, p26_resp
                assert p26_resp["ovmf_ok"] is True, p26_resp
                assert p26_resp["ovmf_pid"] == 4001, p26_resp
                assert 0 < p26_resp["interactive_p99_us"] < 16_600, p26_resp
                assert p26_resp["interactive_budget_violations"] == 0, p26_resp
                assert p26_resp["clean_builds_identical"] >= 3, p26_resp
                assert p26_resp["stage_b_eq_c"] is True, p26_resp
                assert p26_resp["distinct_provenance_verified"] is True, p26_resp
                assert p26_resp["drift_rejected"] is True, p26_resp
                assert p26_resp["tamper_rejected"] is True, p26_resp
                assert p26_resp["crnvtx26_receipt_ok"] is True, p26_resp
                assert p26_resp["crnvtx26_tamper_rejected"] is True, p26_resp
                assert p26_resp["driver_profiles_tested"] >= 3, p26_resp
                assert p26_resp["valid_driver_ops_ok"] >= 300, p26_resp
                assert p26_resp["invalid_probes_rejected"] >= 1000, p26_resp
                assert p26_resp["unauthorized_accesses"] == 0, p26_resp
                assert p26_resp["fault_recoveries_ok"] >= 100, p26_resp
                assert p26_resp["driver_crash_trapped"] is True, p26_resp
                assert p26_resp["leaked_grants"] == 0, p26_resp
                assert p26_resp["leaked_dma_pages"] == 0, p26_resp
                assert p26_resp["arena_bytes_after"] == 0, p26_resp
                print(
                    f"PASS Intel VT-x Phase 26 Track-F A->B->C Bootstrap (CRNVTX26) + "
                    f"Fault-Injected Driver Sandbox: real_linux={p26_resp['real_linux_present']} "
                    f"ovmf={p26_resp['ovmf_present']} 4x_sim=(apics:{p26_apics}) "
                    f"p99={p26_resp['interactive_p99_us']}us(<16.6ms) "
                    f"repro=(builds:{p26_resp['clean_builds_identical']},B==C:True,drift_rej:True,rcpt_ok:True) "
                    f"drv=(profiles:{p26_resp['driver_profiles_tested']},valid:{p26_resp['valid_driver_ops_ok']},"
                    f"invalid_rej:{p26_resp['invalid_probes_rejected']},breaches:0,"
                    f"recoveries:{p26_resp['fault_recoveries_ok']},crash_trapped:True,"
                    f"leaks:0g/0p) arena=(mid:{p26_resp['arena_bytes_mid']},after:{p26_resp['arena_bytes_after']})",
                    flush=True,
                )
            else:
                assert p26_code == 501, (p26_code, p26_resp)
                assert p26_resp["supported"] is False, p26_resp
                assert p26_resp["ok"] is False, p26_resp
                assert isinstance(p26_resp["error"], str) and p26_resp["error"].startswith(
                    "Intel VT-x unavailable:"
                ), p26_resp
                print(
                    f"PASS Intel VT-x Phase 26 Bootstrap/Driver-Sandbox probe non-VMX graceful fallback (HTTP 501): "
                    f"{p26_resp['error']}",
                    flush=True,
                )

            # 26. Intel VT-x Phase 27: 4-Core Shared-GPU Time-Sliced Arbiter, Calibrated Dual-Sensor
            #     Thermal Governor & Capability-Gated Capture Ring (CRNVTX27) on Live Intel Silicon!
            p27_code, raw_p27 = client.post_json("/vm/vtx_gpu_shared_arbiter_capture_probe", {})
            p27_resp = json.loads(raw_p27)
            print(
                f"POST /vm/vtx_gpu_shared_arbiter_capture_probe -> HTTP {p27_code}: {json.dumps(p27_resp, sort_keys=True)}",
                flush=True,
            )
            if vtx_supported:
                assert p27_code == 200, (p27_code, p27_resp)
                assert p27_resp["supported"] is True, p27_resp
                assert p27_resp["ok"] is True, p27_resp
                assert p27_resp["error"] is None, p27_resp
                assert p27_resp["arena_bytes_mid"] == 0, p27_resp
                assert p27_resp["all_4_simultaneous"] is True, p27_resp
                p27_apics = [
                    p27_resp["interactive_host_apic"],
                    p27_resp["ovmf_host_apic"],
                    p27_resp["thermal_llm_host_apic"],
                    p27_resp["capture_fault_host_apic"],
                ]
                assert len(set(p27_apics)) == 4, p27_resp
                assert p27_resp["interactive_vpid"] > 0, p27_resp
                assert p27_resp["ovmf_vpid"] > 0, p27_resp
                assert p27_resp["interactive_vpid"] != p27_resp["ovmf_vpid"], p27_resp
                assert p27_resp["interactive_ok"] is True, p27_resp
                assert p27_resp["ovmf_ok"] is True, p27_resp
                assert p27_resp["ovmf_pid"] == 4001, p27_resp
                assert 0 < p27_resp["interactive_p99_us"] < 16_600, p27_resp
                assert p27_resp["interactive_budget_violations"] == 0, p27_resp
                assert p27_resp["display_frames_ok"] >= 60, p27_resp
                assert p27_resp["vr_frames_ok"] >= 90, p27_resp
                assert p27_resp["llm_quanta_ok"] >= 60, p27_resp
                assert p27_resp["llm_preemptions"] >= 10, p27_resp
                assert p27_resp["thermal_pauses_ge_1s"] == 0, p27_resp
                assert 0 < p27_resp["max_calibrated_c_tenths"] <= 890, p27_resp
                assert p27_resp["min_work_share_bps"] < 10_000, p27_resp
                assert p27_resp["max_work_share_bps"] == 10_000, p27_resp
                assert p27_resp["active_pacing_verified"] is True, p27_resp
                assert p27_resp["thermal_invalid_rejected"] >= 4, p27_resp
                assert p27_resp["crnvtx27_receipt_ok"] is True, p27_resp
                assert p27_resp["crnvtx27_tamper_rejected"] is True, p27_resp
                assert p27_resp["valid_captures_ok"] >= 300, p27_resp
                assert p27_resp["invalid_probes_rejected"] >= 1000, p27_resp
                assert p27_resp["unauthorized_accesses"] == 0, p27_resp
                assert p27_resp["gpu_fault_recoveries_ok"] >= 100, p27_resp
                assert p27_resp["gpu_crash_trapped"] is True, p27_resp
                assert p27_resp["leaked_vram_handles"] == 0, p27_resp
                assert p27_resp["leaked_capture_grants"] == 0, p27_resp
                assert p27_resp["arena_bytes_after"] == 0, p27_resp
                print(
                    f"PASS Intel VT-x Phase 27 Shared-GPU Arbiter + Dual-Sensor Thermal + Capture Ring (CRNVTX27): "
                    f"real_linux={p27_resp['real_linux_present']} ovmf={p27_resp['ovmf_present']} "
                    f"4x_sim=(apics:{p27_apics}) p99={p27_resp['interactive_p99_us']}us(<16.6ms) "
                    f"gpu=(disp:{p27_resp['display_frames_ok']},vr:{p27_resp['vr_frames_ok']},"
                    f"llm:{p27_resp['llm_quanta_ok']},preempt:{p27_resp['llm_preemptions']}) "
                    f"thermal=(max:{p27_resp['max_calibrated_c_tenths']/10:.1f}C,pauses>=1s:0,"
                    f"bps:{p27_resp['min_work_share_bps']}..{p27_resp['max_work_share_bps']},rcpt:True) "
                    f"cap=(valid:{p27_resp['valid_captures_ok']},rej:{p27_resp['invalid_probes_rejected']},"
                    f"breaches:0,recoveries:{p27_resp['gpu_fault_recoveries_ok']},crash:True,"
                    f"leaks:0v/0c) arena=(mid:{p27_resp['arena_bytes_mid']},after:{p27_resp['arena_bytes_after']})",
                    flush=True,
                )
            else:
                assert p27_code == 501, (p27_code, p27_resp)
                assert p27_resp["supported"] is False, p27_resp
                assert p27_resp["ok"] is False, p27_resp
                assert isinstance(p27_resp["error"], str) and p27_resp["error"].startswith(
                    "Intel VT-x unavailable:"
                ), p27_resp
                print(
                    f"PASS Intel VT-x Phase 27 Shared-GPU/Thermal/Capture probe non-VMX graceful fallback (HTTP 501): "
                    f"{p27_resp['error']}",
                    flush=True,
                )

            # 27. Intel VT-x Phase 28: 4-Core Multi-Window Container Routing, Manual-Approval
            #     Clipboard & File-Intent Broker, and Multi-Container Audio/Hotkey Hub (CRNVTX28)!
            p28_code, raw_p28 = client.post_json(
                "/vm/vtx_multiwindow_clipboard_intent_audio_probe", {}
            )
            p28_resp = json.loads(raw_p28)
            print(
                f"POST /vm/vtx_multiwindow_clipboard_intent_audio_probe -> HTTP {p28_code}: {json.dumps(p28_resp, sort_keys=True)}",
                flush=True,
            )
            if vtx_supported:
                assert p28_code == 200, (p28_code, p28_resp)
                assert p28_resp["supported"] is True, p28_resp
                assert p28_resp["ok"] is True, p28_resp
                assert p28_resp["error"] is None, p28_resp
                assert p28_resp["arena_bytes_mid"] == 0, p28_resp
                assert p28_resp["all_4_simultaneous"] is True, p28_resp
                p28_apics = [
                    p28_resp["interactive_host_apic"],
                    p28_resp["ovmf_host_apic"],
                    p28_resp["broker_host_apic"],
                    p28_resp["audio_hotkey_host_apic"],
                ]
                assert len(set(p28_apics)) == 4, p28_resp
                assert p28_resp["interactive_vpid"] > 0, p28_resp
                assert p28_resp["ovmf_vpid"] > 0, p28_resp
                assert p28_resp["interactive_vpid"] != p28_resp["ovmf_vpid"], p28_resp
                assert p28_resp["interactive_ok"] is True, p28_resp
                assert p28_resp["ovmf_ok"] is True, p28_resp
                assert p28_resp["ovmf_pid"] == 4001, p28_resp
                assert 0 < p28_resp["interactive_p99_us"] < 16_600, p28_resp
                assert p28_resp["interactive_budget_violations"] == 0, p28_resp
                assert p28_resp["windows_routed_ok"] >= 120, p28_resp
                assert p28_resp["damage_commits_ok"] >= 60, p28_resp
                assert p28_resp["cross_window_leaks"] == 0, p28_resp
                assert p28_resp["leaked_window_slots"] == 0, p28_resp
                assert p28_resp["clipboard_approved_ok"] >= 60, p28_resp
                assert p28_resp["intents_approved_ok"] >= 120, p28_resp
                assert p28_resp["invalid_probes_rejected"] >= 1000, p28_resp
                assert p28_resp["unauthorized_accesses"] == 0, p28_resp
                assert p28_resp["leaked_mount_grants"] == 0, p28_resp
                assert p28_resp["crnvtx28_receipt_ok"] is True, p28_resp
                assert p28_resp["crnvtx28_tamper_rejected"] is True, p28_resp
                assert p28_resp["audio_frames_mixed"] >= 240, p28_resp
                assert p28_resp["audio_fault_recoveries_ok"] >= 100, p28_resp
                assert p28_resp["audio_crash_trapped"] is True, p28_resp
                assert p28_resp["leaked_audio_handles"] == 0, p28_resp
                assert p28_resp["host_hotkeys_routed"] >= 10, p28_resp
                assert p28_resp["hotkey_hijacks_rejected"] >= 60, p28_resp
                assert p28_resp["arena_bytes_after"] == 0, p28_resp
                print(
                    f"PASS Intel VT-x Phase 28 Multi-Window + Clipboard/Intent + Audio/Hotkey (CRNVTX28): "
                    f"real_linux={p28_resp['real_linux_present']} ovmf={p28_resp['ovmf_present']} "
                    f"4x_sim=(apics:{p28_apics}) p99={p28_resp['interactive_p99_us']}us(<16.6ms) "
                    f"win=(routed:{p28_resp['windows_routed_ok']},dmg:{p28_resp['damage_commits_ok']},leaks:0/0) "
                    f"broker=(clip:{p28_resp['clipboard_approved_ok']},intents:{p28_resp['intents_approved_ok']},"
                    f"rej:{p28_resp['invalid_probes_rejected']},breaches:0,rcpt:True) "
                    f"audio=(mixed:{p28_resp['audio_frames_mixed']},rec:{p28_resp['audio_fault_recoveries_ok']},"
                    f"crash:True,leaks:0,hk_rej:{p28_resp['hotkey_hijacks_rejected']}) "
                    f"arena=(mid:{p28_resp['arena_bytes_mid']},after:{p28_resp['arena_bytes_after']})",
                    flush=True,
                )
            else:
                assert p28_code == 501, (p28_code, p28_resp)
                assert p28_resp["supported"] is False, p28_resp
                assert p28_resp["ok"] is False, p28_resp
                assert isinstance(p28_resp["error"], str) and p28_resp["error"].startswith(
                    "Intel VT-x unavailable:"
                ), p28_resp
                print(
                    f"PASS Intel VT-x Phase 28 Multi-Window/Clipboard/Audio probe non-VMX graceful fallback (HTTP 501): "
                    f"{p28_resp['error']}",
                    flush=True,
                )

            # 28. Intel VT-x Phase 29: 4-Core Dual-Transport 120 Hz XR Federation, Dynamic-Quota
            #     Linux+Windows Zygote CoW Fork Engine & Shared-Heatsink Power Arbiter (CRNVTX29)!
            p29_code, raw_p29 = client.post_json("/vm/vtx_vr_zygote_dual_workload_probe", {})
            p29_resp = json.loads(raw_p29)
            print(
                f"POST /vm/vtx_vr_zygote_dual_workload_probe -> HTTP {p29_code}: {json.dumps(p29_resp, sort_keys=True)}",
                flush=True,
            )
            if vtx_supported:
                assert p29_code == 200, (p29_code, p29_resp)
                assert p29_resp["supported"] is True, p29_resp
                assert p29_resp["ok"] is True, p29_resp
                assert p29_resp["error"] is None, p29_resp
                assert p29_resp["arena_bytes_mid"] == 0, p29_resp
                assert p29_resp["all_4_simultaneous"] is True, p29_resp
                p29_apics = [
                    p29_resp["interactive_host_apic"],
                    p29_resp["ovmf_host_apic"],
                    p29_resp["zygote_cow_host_apic"],
                    p29_resp["xr_power_host_apic"],
                ]
                assert len(set(p29_apics)) == 4, p29_resp
                assert p29_resp["interactive_vpid"] > 0, p29_resp
                assert p29_resp["ovmf_vpid"] > 0, p29_resp
                assert p29_resp["interactive_vpid"] != p29_resp["ovmf_vpid"], p29_resp
                assert p29_resp["interactive_ok"] is True, p29_resp
                assert p29_resp["ovmf_ok"] is True, p29_resp
                assert p29_resp["ovmf_pid"] == 4001, p29_resp
                assert 0 < p29_resp["interactive_p99_us"] < 8_333, p29_resp
                assert p29_resp["interactive_budget_violations"] == 0, p29_resp
                assert p29_resp["stereo_frames_120hz_ok"] >= 120, p29_resp
                assert p29_resp["dropped_120hz_frames"] == 0, p29_resp
                assert p29_resp["eye_captures_ok"] >= 60, p29_resp
                assert p29_resp["flat_capture_rejected"] is True, p29_resp
                assert p29_resp["single_controller_clicks_ok"] >= 60, p29_resp
                assert p29_resp["cross_host_surface_leaks"] == 0, p29_resp
                assert p29_resp["leaked_lifted_windows"] == 0, p29_resp
                assert p29_resp["cow_fork_teardown_cycles_ok"] >= 100, p29_resp
                assert p29_resp["cow_invalid_probes_rejected"] >= 1000, p29_resp
                assert p29_resp["cow_unauthorized_accesses"] == 0, p29_resp
                assert p29_resp["leaked_cow_pages"] == 0, p29_resp
                assert p29_resp["crnvtx29_receipt_ok"] is True, p29_resp
                assert p29_resp["crnvtx29_tamper_rejected"] is True, p29_resp
                assert p29_resp["co_resident_steps_ok"] >= 120, p29_resp
                assert p29_resp["total_reclaimed_cpu_mw"] > 0, p29_resp
                assert p29_resp["max_package_mw"] > 0, p29_resp
                assert p29_resp["llm_unscheduled_stalls"] == 0, p29_resp
                assert p29_resp["wattage_breaches"] == 0, p29_resp
                assert p29_resp["power_fault_recoveries_ok"] >= 100, p29_resp
                assert p29_resp["xr_crash_trapped"] is True, p29_resp
                assert p29_resp["leaked_power_leases"] == 0, p29_resp
                assert p29_resp["arena_bytes_after"] == 0, p29_resp
                print(
                    f"PASS Intel VT-x Phase 29 Dual-Transport 120Hz XR + Zygote CoW + Power Arbiter (CRNVTX29): "
                    f"real_linux={p29_resp['real_linux_present']} ovmf={p29_resp['ovmf_present']} "
                    f"4x_sim=(apics:{p29_apics}) p99={p29_resp['interactive_p99_us']}us(<8.33ms) "
                    f"xr=(120hz:{p29_resp['stereo_frames_120hz_ok']},eye_cap:{p29_resp['eye_captures_ok']},"
                    f"flat_rej:True,clicks:{p29_resp['single_controller_clicks_ok']},leaks:0/0) "
                    f"cow=(cycles:{p29_resp['cow_fork_teardown_cycles_ok']},rej:{p29_resp['cow_invalid_probes_rejected']},"
                    f"breaches:0,leaks:0,rcpt:True) "
                    f"pwr=(steps:{p29_resp['co_resident_steps_ok']},reclaimed_mw:{p29_resp['total_reclaimed_cpu_mw']},"
                    f"max_mw:{p29_resp['max_package_mw']},rec:{p29_resp['power_fault_recoveries_ok']},"
                    f"crash:True,leaks:0) arena=(mid:{p29_resp['arena_bytes_mid']},after:{p29_resp['arena_bytes_after']})",
                    flush=True,
                )
            else:
                assert p29_code == 501, (p29_code, p29_resp)
                assert p29_resp["supported"] is False, p29_resp
                assert p29_resp["ok"] is False, p29_resp
                assert isinstance(p29_resp["error"], str) and p29_resp["error"].startswith(
                    "Intel VT-x unavailable:"
                ), p29_resp
                print(
                    f"PASS Intel VT-x Phase 29 XR/Zygote/Power probe non-VMX graceful fallback (HTTP 501): "
                    f"{p29_resp['error']}",
                    flush=True,
                )

            # 29. Intel VT-x Phase 30: Track-F Autonomous Offline LLM Driver Loop, 3-Generation
            #     Transactional Kernel Updates, and Multi-Source App / Declarative Tray / CSD
            #     Registry (CRNVTX30)!
            p30_code, raw_p30 = client.post_json("/vm/vtx_autonomous_loop_updates_tray_probe", {})
            p30_resp = json.loads(raw_p30)
            print(
                f"POST /vm/vtx_autonomous_loop_updates_tray_probe -> HTTP {p30_code}: {json.dumps(p30_resp, sort_keys=True)}",
                flush=True,
            )
            if vtx_supported:
                assert p30_code == 200, (p30_code, p30_resp)
                assert p30_resp["supported"] is True, p30_resp
                assert p30_resp["ok"] is True, p30_resp
                assert p30_resp["error"] is None, p30_resp
                assert p30_resp["arena_bytes_mid"] == 0, p30_resp
                assert p30_resp["all_4_simultaneous"] is True, p30_resp
                p30_apics = [
                    p30_resp["interactive_host_apic"],
                    p30_resp["ovmf_host_apic"],
                    p30_resp["autonomous_loop_host_apic"],
                    p30_resp["kernel_update_host_apic"],
                ]
                assert len(set(p30_apics)) == 4, p30_resp
                assert p30_resp["interactive_vpid"] > 0, p30_resp
                assert p30_resp["ovmf_vpid"] > 0, p30_resp
                assert p30_resp["interactive_vpid"] != p30_resp["ovmf_vpid"], p30_resp
                assert p30_resp["interactive_ok"] is True, p30_resp
                assert p30_resp["ovmf_ok"] is True, p30_resp
                assert p30_resp["ovmf_pid"] == 4001, p30_resp
                assert 0 < p30_resp["interactive_p99_us"] < 8_333, p30_resp
                assert p30_resp["interactive_budget_violations"] == 0, p30_resp
                assert p30_resp["network_disabled"] is True, p30_resp
                assert p30_resp["linux_builder_launches"] == 0, p30_resp
                assert p30_resp["autonomous_tasks_ok"] >= 10, p30_resp
                assert p30_resp["post_reboot_persisted_ok"] >= 10, p30_resp
                assert p30_resp["invalid_probes_rejected"] >= 1000, p30_resp
                assert p30_resp["unauthorized_accesses"] == 0, p30_resp
                assert p30_resp["crnvtx30_receipt_ok"] is True, p30_resp
                assert p30_resp["crnvtx30_tamper_rejected"] is True, p30_resp
                assert p30_resp["consecutive_promotions_ok"] >= 10, p30_resp
                assert p30_resp["torn_write_rollbacks_ok"] >= 50, p30_resp
                assert p30_resp["watchdog_rollbacks_ok"] >= 50, p30_resp
                assert p30_resp["recovery_immutable"] is True, p30_resp
                assert p30_resp["lost_stable_slots"] == 0, p30_resp
                assert p30_resp["update_crash_trapped"] is True, p30_resp
                assert p30_resp["tray_invocations_ok"] >= 60, p30_resp
                assert p30_resp["csd_negotiations_ok"] >= 3, p30_resp
                assert p30_resp["tray_spoofs_rejected"] >= 20, p30_resp
                assert p30_resp["csd_escalations_rejected"] >= 10, p30_resp
                assert p30_resp["leaked_app_slots"] == 0, p30_resp
                assert p30_resp["leaked_tray_slots"] == 0, p30_resp
                assert p30_resp["arena_bytes_after"] == 0, p30_resp
                print(
                    f"PASS Intel VT-x Phase 30 Track-F Autonomous Loop + 3-Gen Updates + App/Tray/CSD (CRNVTX30): "
                    f"real_linux={p30_resp['real_linux_present']} ovmf={p30_resp['ovmf_present']} "
                    f"4x_sim=(apics:{p30_apics}) p99={p30_resp['interactive_p99_us']}us(<8.33ms) "
                    f"auto=(tasks:{p30_resp['autonomous_tasks_ok']},reboot:{p30_resp['post_reboot_persisted_ok']},"
                    f"net_off:True,builders:0,rej:{p30_resp['invalid_probes_rejected']},breaches:0,rcpt:True) "
                    f"upd=(promos:{p30_resp['consecutive_promotions_ok']},torn:{p30_resp['torn_write_rollbacks_ok']},"
                    f"wd:{p30_resp['watchdog_rollbacks_ok']},rec_imm:True,lost:0,crash:True) "
                    f"tray=(inv:{p30_resp['tray_invocations_ok']},csd:{p30_resp['csd_negotiations_ok']},"
                    f"spoof_rej:{p30_resp['tray_spoofs_rejected']},csd_rej:{p30_resp['csd_escalations_rejected']},"
                    f"leaks:0/0) arena=(mid:{p30_resp['arena_bytes_mid']},after:{p30_resp['arena_bytes_after']})",
                    flush=True,
                )
            else:
                assert p30_code == 501, (p30_code, p30_resp)
                assert p30_resp["supported"] is False, p30_resp
                assert p30_resp["ok"] is False, p30_resp
                assert isinstance(p30_resp["error"], str) and p30_resp["error"].startswith(
                    "Intel VT-x unavailable:"
                ), p30_resp
                print(
                    f"PASS Intel VT-x Phase 30 Autonomous/Updates/Tray probe non-VMX graceful fallback (HTTP 501): "
                    f"{p30_resp['error']}",
                    flush=True,
                )

            # 30. Intel VT-x Phase 31: Multi-Display Independent EDID Modeset, Multi-FS Direct-Bind
            #     VFS Router & Container Boot-Exit / Post-Fork Secret Gate (CRNVTX31)!
            p31_code, raw_p31 = client.post_json("/vm/vtx_multidisplay_vfs_bootgate_probe", {})
            p31_resp = json.loads(raw_p31)
            print(
                f"POST /vm/vtx_multidisplay_vfs_bootgate_probe -> HTTP {p31_code}: {json.dumps(p31_resp, sort_keys=True)}",
                flush=True,
            )
            if vtx_supported:
                assert p31_code == 200, (p31_code, p31_resp)
                assert p31_resp["supported"] is True, p31_resp
                assert p31_resp["ok"] is True, p31_resp
                assert p31_resp["error"] is None, p31_resp
                assert p31_resp["arena_bytes_mid"] == 0, p31_resp
                assert p31_resp["all_4_simultaneous"] is True, p31_resp
                p31_apics = [
                    p31_resp["interactive_host_apic"],
                    p31_resp["ovmf_host_apic"],
                    p31_resp["vfs_host_apic"],
                    p31_resp["bootgate_host_apic"],
                ]
                assert len(set(p31_apics)) == 4, p31_resp
                assert p31_resp["interactive_vpid"] > 0, p31_resp
                assert p31_resp["ovmf_vpid"] > 0, p31_resp
                assert p31_resp["interactive_vpid"] != p31_resp["ovmf_vpid"], p31_resp
                assert p31_resp["interactive_ok"] is True, p31_resp
                assert p31_resp["ovmf_ok"] is True, p31_resp
                assert p31_resp["ovmf_pid"] == 4001, p31_resp
                assert 0 < p31_resp["interactive_p99_us"] < 8_333, p31_resp
                assert p31_resp["interactive_budget_violations"] == 0, p31_resp
                assert p31_resp["edp_refresh_hz"] >= 144, p31_resp
                assert p31_resp["hdmi_width"] >= 3840, p31_resp
                assert p31_resp["hdmi_refresh_hz"] >= 60, p31_resp
                assert p31_resp["clone_downgrade_rejected"] is True, p31_resp
                assert p31_resp["hotplug_cycles_ok"] >= 100, p31_resp
                assert p31_resp["modeset_rollbacks_ok"] >= 10, p31_resp
                assert p31_resp["display_prefix_json_ok"] is True, p31_resp
                assert p31_resp["leaked_scanouts"] == 0, p31_resp
                assert p31_resp["staging_copy_bytes"] == 0, p31_resp
                assert p31_resp["mount_cycles_ok"] >= 100, p31_resp
                assert p31_resp["direct_io_ops_ok"] >= 100, p31_resp
                assert p31_resp["byte_lock_conflicts_rejected"] >= 10, p31_resp
                assert p31_resp["vfs_invalid_probes_rejected"] >= 1000, p31_resp
                assert p31_resp["vfs_unauthorized_accesses"] == 0, p31_resp
                assert p31_resp["dot_and_regular_entries_ok"] is True, p31_resp
                assert p31_resp["leaked_vfs_handles"] == 0, p31_resp
                assert p31_resp["leaked_vfs_locks"] == 0, p31_resp
                assert p31_resp["fork_secret_cycles_ok"] >= 100, p31_resp
                assert p31_resp["secret_collisions"] == 0, p31_resp
                assert p31_resp["stale_cookie_replays_rejected"] >= 100, p31_resp
                assert 0 < p31_resp["max_helper_spawns"] <= 4, p31_resp
                assert 0 < p31_resp["max_cpuid_exits"] < 1500, p31_resp
                assert p31_resp["serial_io_exits"] == 0, p31_resp
                assert p31_resp["leaked_secret_slots"] == 0, p31_resp
                assert p31_resp["crnvtx31_receipt_ok"] is True, p31_resp
                assert p31_resp["crnvtx31_tamper_rejected"] is True, p31_resp
                assert p31_resp["arena_bytes_after"] == 0, p31_resp
                print(
                    f"PASS Intel VT-x Phase 31 Multi-Display EDID + Direct-Bind VFS + Boot/Secret Gate (CRNVTX31): "
                    f"real_linux={p31_resp['real_linux_present']} ovmf={p31_resp['ovmf_present']} "
                    f"4x_sim=(apics:{p31_apics}) p99={p31_resp['interactive_p99_us']}us(<8.33ms) "
                    f"disp=(edp:{p31_resp['edp_refresh_hz']}Hz,hdmi:{p31_resp['hdmi_width']}@{p31_resp['hdmi_refresh_hz']}Hz,"
                    f"hp:{p31_resp['hotplug_cycles_ok']},rb:{p31_resp['modeset_rollbacks_ok']},leaks:0) "
                    f"vfs=(stage:0B,mnt:{p31_resp['mount_cycles_ok']},io:{p31_resp['direct_io_ops_ok']},"
                    f"lk_rej:{p31_resp['byte_lock_conflicts_rejected']},rej:{p31_resp['vfs_invalid_probes_rejected']},"
                    f"dots:True,leaks:0/0,rcpt:True) "
                    f"gate=(forks:{p31_resp['fork_secret_cycles_ok']},col:0,stale_rej:{p31_resp['stale_cookie_replays_rejected']},"
                    f"helpers:{p31_resp['max_helper_spawns']},cpuid:{p31_resp['max_cpuid_exits']},ser:0,leaks:0) "
                    f"arena=(mid:{p31_resp['arena_bytes_mid']},after:{p31_resp['arena_bytes_after']})",
                    flush=True,
                )
            else:
                assert p31_code == 501, (p31_code, p31_resp)
                assert p31_resp["supported"] is False, p31_resp
                assert p31_resp["ok"] is False, p31_resp
                assert isinstance(p31_resp["error"], str) and p31_resp["error"].startswith(
                    "Intel VT-x unavailable:"
                ), p31_resp
                print(
                    f"PASS Intel VT-x Phase 31 Multi-Display/VFS/BootGate probe non-VMX graceful fallback (HTTP 501): "
                    f"{p31_resp['error']}",
                    flush=True,
                )

            # 31. Intel VT-x Phase 32: 32-Thread Dedicated-AP P-State/Boost & core_idle Gate,
            #     Multi-Guest Storage Read-Path Spin-Poll Guard & Pre-Warmed Display Server Fork
            #     + Secret/Font/<25ms Click SLA (CRNVTX32)!
            p32_code, raw_p32 = client.post_json("/vm/vtx_idle_power_warm_display_probe", {})
            p32_resp = json.loads(raw_p32)
            print(
                f"POST /vm/vtx_idle_power_warm_display_probe -> HTTP {p32_code}: {json.dumps(p32_resp, sort_keys=True)}",
                flush=True,
            )
            if vtx_supported:
                assert p32_code == 200, (p32_code, p32_resp)
                assert p32_resp["supported"] is True, p32_resp
                assert p32_resp["ok"] is True, p32_resp
                assert p32_resp["error"] is None, p32_resp
                assert p32_resp["arena_bytes_mid"] == 0, p32_resp
                assert p32_resp["all_4_simultaneous"] is True, p32_resp
                p32_apics = [
                    p32_resp["power_host_apic"],
                    p32_resp["ovmf_storage_host_apic"],
                    p32_resp["warm_display_host_apic"],
                    p32_resp["linux_interactive_host_apic"],
                ]
                assert len(set(p32_apics)) == 4, p32_resp
                assert p32_resp["interactive_vpid"] > 0, p32_resp
                assert p32_resp["ovmf_vpid"] > 0, p32_resp
                assert p32_resp["interactive_vpid"] != p32_resp["ovmf_vpid"], p32_resp
                assert p32_resp["interactive_ok"] is True, p32_resp
                assert p32_resp["ovmf_ok"] is True, p32_resp
                assert p32_resp["ovmf_pid"] == 4001, p32_resp
                assert 0 < p32_resp["interactive_p99_us"] < 8_333, p32_resp
                assert p32_resp["interactive_budget_violations"] == 0, p32_resp
                assert p32_resp["logical_threads_audited"] == 32, p32_resp
                assert p32_resp["power_transitions_ok"] >= 100, p32_resp
                assert p32_resp["dedicated_reconciles_ok"] >= 100, p32_resp
                assert p32_resp["live_stale_pstate_cores"] == 0, p32_resp
                assert p32_resp["parked_smt_wake_storms"] == 0, p32_resp
                assert p32_resp["parked_smt_attempts_blocked"] >= 100, p32_resp
                assert p32_resp["max_idle_delta_mw"] <= 1_500, p32_resp
                assert p32_resp["storage_reads_ok"] >= 100, p32_resp
                assert 0 < p32_resp["max_hypercalls_per_read"] <= 4, p32_resp
                assert p32_resp["spin_poll_storms_rejected"] >= 50, p32_resp
                assert p32_resp["leaked_storage_guests"] == 0, p32_resp
                assert p32_resp["warm_fork_cycles_ok"] >= 100, p32_resp
                assert p32_resp["legacy_self_launched_ok"] >= 10, p32_resp
                assert p32_resp["secret_collisions"] == 0, p32_resp
                assert p32_resp["stale_cookie_replays_rejected"] >= 100, p32_resp
                assert p32_resp["missing_font_frames"] == 0, p32_resp
                assert p32_resp["missing_font_frames_blocked"] >= 20, p32_resp
                assert 0 < p32_resp["max_prepared_click_us"] < 25_000, p32_resp
                assert p32_resp["total_click_disk_reads"] == 0, p32_resp
                assert p32_resp["leaked_warm_slots"] == 0, p32_resp
                assert p32_resp["total_invalid_probes_rejected"] >= 1000, p32_resp
                assert p32_resp["prefix_json_preserved_ok"] is True, p32_resp
                assert p32_resp["crnvtx32_receipt_ok"] is True, p32_resp
                assert p32_resp["crnvtx32_tamper_rejected"] is True, p32_resp
                assert p32_resp["arena_bytes_after"] == 0, p32_resp
                print(
                    f"PASS Intel VT-x Phase 32 32-Thread Idle-Power + Storage Spin-Poll Guard + Warm Display Fork (CRNVTX32): "
                    f"real_linux={p32_resp['real_linux_present']} ovmf={p32_resp['ovmf_present']} "
                    f"4x_sim=(apics:{p32_apics}) p99={p32_resp['interactive_p99_us']}us(<8.33ms) "
                    f"pwr=(thr:32,trans:{p32_resp['power_transitions_ok']},rec:{p32_resp['dedicated_reconciles_ok']},"
                    f"stale:0,smt_blk:{p32_resp['parked_smt_attempts_blocked']},delta:{p32_resp['max_idle_delta_mw']}mW) "
                    f"stor=(rd:{p32_resp['storage_reads_ok']},hc:{p32_resp['max_hypercalls_per_read']}<=4,"
                    f"storms_rej:{p32_resp['spin_poll_storms_rejected']},leaks:0) "
                    f"warm=(forks:{p32_resp['warm_fork_cycles_ok']},legacy:{p32_resp['legacy_self_launched_ok']},"
                    f"col:0,stale_rej:{p32_resp['stale_cookie_replays_rejected']},font_blk:{p32_resp['missing_font_frames_blocked']},"
                    f"click:{p32_resp['max_prepared_click_us']}us<25ms,disk:0,leaks:0) "
                    f"rej={p32_resp['total_invalid_probes_rejected']} prefix=True rcpt=True "
                    f"arena=(mid:{p32_resp['arena_bytes_mid']},after:{p32_resp['arena_bytes_after']})",
                    flush=True,
                )
            else:
                assert p32_code == 501, (p32_code, p32_resp)
                assert p32_resp["supported"] is False, p32_resp
                assert p32_resp["ok"] is False, p32_resp
                assert isinstance(p32_resp["error"], str) and p32_resp["error"].startswith(
                    "Intel VT-x unavailable:"
                ), p32_resp
                print(
                    f"PASS Intel VT-x Phase 32 Idle-Power/Storage/WarmDisplay probe non-VMX graceful fallback (HTTP 501): "
                    f"{p32_resp['error']}",
                    flush=True,
                )

            # 32. Intel VT-x Phase 33: Live 32-Thread Sleep & pstate_ctl Ordering Gate,
            #     Short-Wait Zero-Copy Storage Reply Gate & Warm Desktop Auto-Prep Isolation
            #     (CRNVTX33)!
            p33_code, raw_p33 = client.post_json("/vm/vtx_live_sleep_zerocopy_autoprep_probe", {})
            p33_resp = json.loads(raw_p33)
            print(
                f"POST /vm/vtx_live_sleep_zerocopy_autoprep_probe -> HTTP {p33_code}: {json.dumps(p33_resp, sort_keys=True)}",
                flush=True,
            )
            if vtx_supported:
                assert p33_code == 200, (p33_code, p33_resp)
                assert p33_resp["supported"] is True, p33_resp
                assert p33_resp["ok"] is True, p33_resp
                assert p33_resp["error"] is None, p33_resp
                assert p33_resp["arena_bytes_mid"] == 0, p33_resp
                assert p33_resp["all_4_simultaneous"] is True, p33_resp
                p33_apics = [
                    p33_resp["live_sleep_host_apic"],
                    p33_resp["ovmf_storage_host_apic"],
                    p33_resp["autoprep_host_apic"],
                    p33_resp["linux_interactive_host_apic"],
                ]
                assert len(set(p33_apics)) == 4, p33_resp
                assert p33_resp["interactive_vpid"] > 0, p33_resp
                assert p33_resp["ovmf_vpid"] > 0, p33_resp
                assert p33_resp["interactive_vpid"] != p33_resp["ovmf_vpid"], p33_resp
                assert p33_resp["interactive_ok"] is True, p33_resp
                assert p33_resp["ovmf_ok"] is True, p33_resp
                assert p33_resp["ovmf_pid"] == 4001, p33_resp
                assert 0 < p33_resp["interactive_p99_us"] < 8_333, p33_resp
                assert p33_resp["interactive_budget_violations"] == 0, p33_resp
                assert p33_resp["ordered_parallel_wakes_ok"] >= 100, p33_resp
                assert p33_resp["idle_reconciliations_ok"] >= 100, p33_resp
                assert p33_resp["live_pstate_drifts_now"] == 0, p33_resp
                assert p33_resp["unordered_wake_rejects"] >= 50, p33_resp
                assert p33_resp["silent_spin_loops_rejected"] >= 50, p33_resp
                assert p33_resp["pstate_ctl_drifts_rejected"] >= 50, p33_resp
                assert p33_resp["stale_pstate_domain_holds_rejected"] >= 50, p33_resp
                assert p33_resp["zero_copy_replies_ok"] >= 100, p33_resp
                assert 0 < p33_resp["max_poll_wait_us"] <= 16, p33_resp
                assert p33_resp["spurious_timer_naps_accepted"] == 0, p33_resp
                assert p33_resp["spurious_timer_naps_rejected"] >= 50, p33_resp
                assert p33_resp["wait_budget_overruns_rejected"] >= 50, p33_resp
                assert p33_resp["partial_truncations_rejected"] >= 50, p33_resp
                assert p33_resp["extra_copy_bytes_total"] == 0, p33_resp
                assert p33_resp["autoprep_cycles_ok"] >= 100, p33_resp
                assert p33_resp["prepared_clicks_ok"] >= 100, p33_resp
                assert p33_resp["leaked_background_sessions"] == 0, p33_resp
                assert p33_resp["foreground_collisions"] == 0, p33_resp
                assert p33_resp["foreground_contentions_blocked"] >= 50, p33_resp
                assert p33_resp["unowned_leak_attempts_blocked"] >= 50, p33_resp
                assert p33_resp["click_regressions_rejected"] >= 100, p33_resp
                assert 0 < p33_resp["max_click_guest_runs"] <= 400, p33_resp
                assert 0 < p33_resp["max_click_latency_us"] < 25_000, p33_resp
                assert p33_resp["total_click_disk_reads"] == 0, p33_resp
                assert p33_resp["leaked_user_sessions"] == 0, p33_resp
                assert p33_resp["leaked_autoprep_slots"] == 0, p33_resp
                assert p33_resp["total_invalid_probes_rejected"] >= 1000, p33_resp
                assert p33_resp["prefix_json_preserved_ok"] is True, p33_resp
                assert p33_resp["crnvtx33_receipt_ok"] is True, p33_resp
                assert p33_resp["crnvtx33_tamper_rejected"] is True, p33_resp
                assert p33_resp["arena_bytes_after"] == 0, p33_resp
                print(
                    f"PASS Intel VT-x Phase 33 Live 32-Thread Sleep + Zero-Copy Storage + Warm Auto-Prep (CRNVTX33): "
                    f"real_linux={p33_resp['real_linux_present']} ovmf={p33_resp['ovmf_present']} "
                    f"4x_sim=(apics:{p33_apics}) p99={p33_resp['interactive_p99_us']}us(<8.33ms) "
                    f"slp=(wakes:{p33_resp['ordered_parallel_wakes_ok']},idle:{p33_resp['idle_reconciliations_ok']},"
                    f"drift:0,spin_rej:{p33_resp['silent_spin_loops_rejected']},ctl_rej:{p33_resp['pstate_ctl_drifts_rejected']}) "
                    f"stor=(zc:{p33_resp['zero_copy_replies_ok']},wait:{p33_resp['max_poll_wait_us']}us<=16,"
                    f"naps:0/{p33_resp['spurious_timer_naps_rejected']},extra:0B) "
                    f"ap=(cyc:{p33_resp['autoprep_cycles_ok']},clicks:{p33_resp['prepared_clicks_ok']},"
                    f"runs:{p33_resp['max_click_guest_runs']}<=400,lat:{p33_resp['max_click_latency_us']}us<25ms,"
                    f"disk:0,leaks:0/0/0) rej={p33_resp['total_invalid_probes_rejected']} prefix=True rcpt=True "
                    f"arena=(mid:{p33_resp['arena_bytes_mid']},after:{p33_resp['arena_bytes_after']})",
                    flush=True,
                )
            else:
                assert p33_code == 501, (p33_code, p33_resp)
                assert p33_resp["supported"] is False, p33_resp
                assert p33_resp["ok"] is False, p33_resp
                assert isinstance(p33_resp["error"], str) and p33_resp["error"].startswith(
                    "Intel VT-x unavailable:"
                ), p33_resp
                print(
                    f"PASS Intel VT-x Phase 33 LiveSleep/ZeroCopy/AutoPrep probe non-VMX graceful fallback (HTTP 501): "
                    f"{p33_resp['error']}",
                    flush=True,
                )

            # 33. Intel VT-x Phase 34: Direct virtio-blk Core-0 Bypass & Abrupt-Eject UI Safety,
            #     GLX Discovery Trim & 3D/VR Multisample Gate & GPU L1/P8 Idle Power Gate (CRNVTX34)!
            p34_code, raw_p34 = client.post_json("/vm/vtx_direct_blk_eject_glx_gpuidle_probe", {})
            p34_resp = json.loads(raw_p34)
            print(
                f"POST /vm/vtx_direct_blk_eject_glx_gpuidle_probe -> HTTP {p34_code}: {json.dumps(p34_resp, sort_keys=True)}",
                flush=True,
            )
            if vtx_supported:
                assert p34_code == 200, (p34_code, p34_resp)
                assert p34_resp["supported"] is True, p34_resp
                assert p34_resp["ok"] is True, p34_resp
                assert p34_resp["error"] is None, p34_resp
                assert p34_resp["arena_bytes_mid"] == 0, p34_resp
                assert p34_resp["all_4_simultaneous"] is True, p34_resp
                p34_apics = [
                    p34_resp["blk_eject_host_apic"],
                    p34_resp["ovmf_glx_host_apic"],
                    p34_resp["gpuidle_host_apic"],
                    p34_resp["linux_interactive_host_apic"],
                ]
                assert len(set(p34_apics)) == 4, p34_resp
                assert p34_resp["interactive_vpid"] > 0, p34_resp
                assert p34_resp["ovmf_vpid"] > 0, p34_resp
                assert p34_resp["interactive_vpid"] != p34_resp["ovmf_vpid"], p34_resp
                assert p34_resp["interactive_ok"] is True, p34_resp
                assert p34_resp["ovmf_ok"] is True, p34_resp
                assert p34_resp["ovmf_pid"] == 4001, p34_resp
                assert 0 < p34_resp["interactive_p99_us"] < 8_333, p34_resp
                assert p34_resp["interactive_budget_violations"] == 0, p34_resp
                assert p34_resp["direct_blk_reads_ok"] >= 100, p34_resp
                assert p34_resp["total_core0_wait_saved_us"] > 0, p34_resp
                assert p34_resp["core0_wakeups_accepted"] == 0, p34_resp
                assert p34_resp["core0_wakeup_violations_rejected"] >= 80, p34_resp
                assert p34_resp["abrupt_ejects_handled_ok"] >= 50, p34_resp
                assert p34_resp["revoked_inflight_grants"] >= 50, p34_resp
                assert 0 < p34_resp["max_eject_desktop_stall_us"] <= 50_000, p34_resp
                assert p34_resp["desktop_hangs_rejected"] >= 80, p34_resp
                assert p34_resp["leaked_inflight_blk_reqs"] == 0, p34_resp
                assert p34_resp["trimmed_2d_starts_ok"] >= 100, p34_resp
                assert p34_resp["multisample_3d_contexts_ok"] >= 60, p34_resp
                assert p34_resp["total_2d_shader_paged_kib"] == 0, p34_resp
                assert p34_resp["broken_multisample_contexts"] == 0, p34_resp
                assert p34_resp["shader_bloat_rejects"] >= 80, p34_resp
                assert p34_resp["broken_multisample_rejects"] >= 80, p34_resp
                assert p34_resp["gpu_teardowns_ok"] >= 100, p34_resp
                assert p34_resp["max_gpu_idle_delta_mw"] <= 1_500, p34_resp
                assert p34_resp["stray_lease_rejects"] >= 60, p34_resp
                assert p34_resp["lingering_boost_rejects"] >= 60, p34_resp
                assert p34_resp["non_l1_p8_rejects"] >= 60, p34_resp
                assert p34_resp["idle_creep_rejects"] >= 100, p34_resp
                assert p34_resp["leaked_vram_leases"] == 0, p34_resp
                assert p34_resp["total_invalid_probes_rejected"] >= 1000, p34_resp
                assert p34_resp["prefix_json_preserved_ok"] is True, p34_resp
                assert p34_resp["crnvtx34_receipt_ok"] is True, p34_resp
                assert p34_resp["crnvtx34_tamper_rejected"] is True, p34_resp
                assert p34_resp["arena_bytes_after"] == 0, p34_resp
                print(
                    f"PASS Intel VT-x Phase 34 Direct-Blk Bypass/Eject + GLX Trim/3D + GPU L1/P8 Idle (CRNVTX34): "
                    f"real_linux={p34_resp['real_linux_present']} ovmf={p34_resp['ovmf_present']} "
                    f"4x_sim=(apics:{p34_apics}) p99={p34_resp['interactive_p99_us']}us(<8.33ms) "
                    f"blk=(rd:{p34_resp['direct_blk_reads_ok']},c0_wake:0,saved:{p34_resp['total_core0_wait_saved_us']}us,"
                    f"ejects:{p34_resp['abrupt_ejects_handled_ok']},stall:{p34_resp['max_eject_desktop_stall_us']}us<=50ms,leaks:0) "
                    f"glx=(2d:{p34_resp['trimmed_2d_starts_ok']}/0KiB,3d_ms:{p34_resp['multisample_3d_contexts_ok']}/0brk) "
                    f"gpu=(td:{p34_resp['gpu_teardowns_ok']},delta:{p34_resp['max_gpu_idle_delta_mw']}mW<=1500,"
                    f"creep_rej:{p34_resp['idle_creep_rejects']},leaks:0) "
                    f"rej={p34_resp['total_invalid_probes_rejected']} prefix=True rcpt=True "
                    f"arena=(mid:{p34_resp['arena_bytes_mid']},after:{p34_resp['arena_bytes_after']})",
                    flush=True,
                )
            else:
                assert p34_code == 501, (p34_code, p34_resp)
                assert p34_resp["supported"] is False, p34_resp
                assert p34_resp["ok"] is False, p34_resp
                assert isinstance(p34_resp["error"], str) and p34_resp["error"].startswith(
                    "Intel VT-x unavailable:"
                ), p34_resp
                print(
                    f"PASS Intel VT-x Phase 34 DirectBlk/Eject/GLX/GpuIdle probe non-VMX graceful fallback (HTTP 501): "
                    f"{p34_resp['error']}",
                    flush=True,
                )

            # 34. Intel VT-x Phase 35: Drained vCPU Pool AP Reaping & Dekker CC6/HLT Handback Sleep,
            #     Warm Guest Start Wait-Budget Decomposition & Non-Blocking Files-Window Hibernation
            #     Probe Isolation (CRNVTX35)!
            p35_code, raw_p35 = client.post_json("/vm/vtx_ap_handback_wait_hiber_probe", {})
            p35_resp = json.loads(raw_p35)
            print(
                f"POST /vm/vtx_ap_handback_wait_hiber_probe -> HTTP {p35_code}: {json.dumps(p35_resp, sort_keys=True)}",
                flush=True,
            )
            if vtx_supported:
                assert p35_code == 200, (p35_code, p35_resp)
                assert p35_resp["supported"] is True, p35_resp
                assert p35_resp["ok"] is True, p35_resp
                assert p35_resp["error"] is None, p35_resp
                assert p35_resp["arena_bytes_mid"] == 0, p35_resp
                assert p35_resp["all_4_simultaneous"] is True, p35_resp
                p35_apics = [
                    p35_resp["handback_host_apic"],
                    p35_resp["ovmf_wait_host_apic"],
                    p35_resp["hiber_host_apic"],
                    p35_resp["linux_interactive_host_apic"],
                ]
                assert len(set(p35_apics)) == 4, p35_resp
                assert p35_resp["interactive_vpid"] > 0, p35_resp
                assert p35_resp["ovmf_vpid"] > 0, p35_resp
                assert p35_resp["interactive_vpid"] != p35_resp["ovmf_vpid"], p35_resp
                assert p35_resp["interactive_ok"] is True, p35_resp
                assert p35_resp["ovmf_ok"] is True, p35_resp
                assert p35_resp["ovmf_pid"] == 4001, p35_resp
                assert 0 < p35_resp["interactive_p99_us"] < 8_333, p35_resp
                assert p35_resp["interactive_budget_violations"] == 0, p35_resp
                assert p35_resp["reaped_aps_ok"] >= 120, p35_resp
                assert p35_resp["dekker_wakes_ok"] == p35_resp["reaped_aps_ok"], p35_resp
                assert p35_resp["pstate_reconciled_aps"] == p35_resp["reaped_aps_ok"], p35_resp
                assert p35_resp["max_awake_handback_spin_aps"] == 0, p35_resp
                assert p35_resp["max_post_handback_idle_delta_mw"] <= 1_500, p35_resp
                assert p35_resp["unreleased_spin_rejects"] >= 80, p35_resp
                assert p35_resp["dekker_wake_miss_rejects"] >= 80, p35_resp
                assert p35_resp["stale_pstate_rejects"] >= 80, p35_resp
                assert p35_resp["idle_power_jump_rejects"] >= 80, p35_resp
                assert p35_resp["leaked_unreaped_aps"] == 0, p35_resp
                assert p35_resp["warm_starts_audited_ok"] >= 120, p35_resp
                assert 0 < p35_resp["max_desktop_core_wait_us"] <= 12_000, p35_resp
                assert 0 < p35_resp["max_unattributed_guest_wait_us"] <= 220_000, p35_resp
                assert p35_resp["desktop_wait_budget_rejects"] >= 80, p35_resp
                assert p35_resp["unattributed_stall_rejects"] >= 80, p35_resp
                assert p35_resp["forged_negative_wait_rejects"] >= 80, p35_resp
                assert p35_resp["unaccounted_gap_rejects"] >= 80, p35_resp
                assert p35_resp["hiber_probes_ok"] >= 120, p35_resp
                assert p35_resp["hiber_eject_cleanups_ok"] >= 60, p35_resp
                assert p35_resp["revoked_pending_hiber_probes"] >= 60, p35_resp
                assert 0 < p35_resp["max_hiber_desktop_stall_us"] <= 5_000, p35_resp
                assert p35_resp["non_windows_disk_rejects"] >= 160, p35_resp
                assert p35_resp["sync_desktop_stall_rejects"] >= 160, p35_resp
                assert p35_resp["leaked_pending_hiber_probes"] == 0, p35_resp
                assert p35_resp["total_invalid_probes_rejected"] >= 1000, p35_resp
                assert p35_resp["prefix_json_preserved_ok"] is True, p35_resp
                assert p35_resp["crnvtx35_receipt_ok"] is True, p35_resp
                assert p35_resp["crnvtx35_tamper_rejected"] is True, p35_resp
                assert p35_resp["arena_bytes_after"] == 0, p35_resp
                print(
                    f"PASS Intel VT-x Phase 35 AP Handback CC6/Dekker + Warm Wait Decomp + Hiber Probe Isolation (CRNVTX35): "
                    f"real_linux={p35_resp['real_linux_present']} ovmf={p35_resp['ovmf_present']} "
                    f"4x_sim=(apics:{p35_apics}) p99={p35_resp['interactive_p99_us']}us(<8.33ms) "
                    f"reap=(ok:{p35_resp['reaped_aps_ok']},spin:0,delta:{p35_resp['max_post_handback_idle_delta_mw']}mW<=1500,leaks:0) "
                    f"wait=(ok:{p35_resp['warm_starts_audited_ok']},desk:{p35_resp['max_desktop_core_wait_us']}us<=12ms,"
                    f"unattr:{p35_resp['max_unattributed_guest_wait_us']}us<=220ms) "
                    f"hiber=(ok:{p35_resp['hiber_probes_ok']},ejects:{p35_resp['hiber_eject_cleanups_ok']},"
                    f"stall:{p35_resp['max_hiber_desktop_stall_us']}us<=5ms,leaks:0) "
                    f"rej={p35_resp['total_invalid_probes_rejected']} prefix=True rcpt=True "
                    f"arena=(mid:{p35_resp['arena_bytes_mid']},after:{p35_resp['arena_bytes_after']})",
                    flush=True,
                )
            else:
                assert p35_code == 501, (p35_code, p35_resp)
                assert p35_resp["supported"] is False, p35_resp
                assert p35_resp["ok"] is False, p35_resp
                assert isinstance(p35_resp["error"], str) and p35_resp["error"].startswith(
                    "Intel VT-x unavailable:"
                ), p35_resp
                print(
                    f"PASS Intel VT-x Phase 35 AP Handback/Wait/Hiber probe non-VMX graceful fallback (HTTP 501): "
                    f"{p35_resp['error']}",
                    flush=True,
                )

            # 35. Intel VT-x Phase 36: Guest Startup Coalesced Idle-Wait & RCU Mount Grace-Period Gate,
            #     Container Fontconfig & Icon Cache Pre-Build Gate & Resident Service-VM Tickless Idle
            #     Wakeup Budget Gate (CRNVTX36)!
            p36_code, raw_p36 = client.post_json("/vm/vtx_rcu_wait_cache_wake_probe", {})
            p36_resp = json.loads(raw_p36)
            print(
                f"POST /vm/vtx_rcu_wait_cache_wake_probe -> HTTP {p36_code}: {json.dumps(p36_resp, sort_keys=True)}",
                flush=True,
            )
            if vtx_supported:
                assert p36_code == 200, (p36_code, p36_resp)
                assert p36_resp["supported"] is True, p36_resp
                assert p36_resp["ok"] is True, p36_resp
                assert p36_resp["error"] is None, p36_resp
                assert p36_resp["arena_bytes_mid"] == 0, p36_resp
                assert p36_resp["all_4_simultaneous"] is True, p36_resp
                p36_apics = [
                    p36_resp["rcu_wait_host_apic"],
                    p36_resp["ovmf_cache_host_apic"],
                    p36_resp["tickless_host_apic"],
                    p36_resp["linux_interactive_host_apic"],
                ]
                assert len(set(p36_apics)) == 4, p36_resp
                assert p36_resp["interactive_vpid"] > 0, p36_resp
                assert p36_resp["ovmf_vpid"] > 0, p36_resp
                assert p36_resp["interactive_vpid"] != p36_resp["ovmf_vpid"], p36_resp
                assert p36_resp["interactive_ok"] is True, p36_resp
                assert p36_resp["ovmf_ok"] is True, p36_resp
                assert p36_resp["ovmf_pid"] == 4001, p36_resp
                assert 0 < p36_resp["interactive_p99_us"] < 8_333, p36_resp
                assert p36_resp["interactive_budget_violations"] == 0, p36_resp
                assert p36_resp["launches_verified_ok"] >= 120, p36_resp
                assert p36_resp["coalesced_merges_ok"] >= 120, p36_resp
                assert 0 < p36_resp["max_coalesced_stall_us"] <= 30_000, p36_resp
                assert 0 < p36_resp["max_launch_total_idle_wait_us"] <= 80_000, p36_resp
                assert p36_resp["fragmentation_bypass_rejects"] >= 80, p36_resp
                assert p36_resp["unexpedited_rcu_stall_rejects"] >= 160, p36_resp
                assert p36_resp["missing_attribution_rejects"] >= 80, p36_resp
                assert p36_resp["total_idle_budget_rejects"] >= 80, p36_resp
                assert p36_resp["leaked_open_launches"] == 0, p36_resp
                assert p36_resp["cached_starts_verified_ok"] >= 120, p36_resp
                assert 0 < p36_resp["max_font_count_accepted"] <= 128, p36_resp
                assert 0 < p36_resp["max_font_scan_us"] <= 15_000, p36_resp
                assert p36_resp["stale_font_cache_rejects"] >= 80, p36_resp
                assert p36_resp["missing_icon_cache_rejects"] >= 80, p36_resp
                assert p36_resp["host_font_leak_rejects"] >= 160, p36_resp
                assert p36_resp["scan_spike_rejects"] >= 80, p36_resp
                assert p36_resp["gpu_service_audits_ok"] >= 80, p36_resp
                assert p36_resp["storage_service_audits_ok"] >= 80, p36_resp
                assert 0 < p36_resp["max_resident_wake_hz_tenths"] <= 150, p36_resp
                assert 9_900 <= p36_resp["min_cc6_residency_bps"] <= 10_000, p36_resp
                assert p36_resp["poll_storm_rejects"] >= 80, p36_resp
                assert p36_resp["residency_drop_rejects"] >= 80, p36_resp
                assert p36_resp["stale_pstate_rejects"] >= 80, p36_resp
                assert p36_resp["unretired_timer_rejects"] >= 80, p36_resp
                assert p36_resp["total_invalid_probes_rejected"] >= 1000, p36_resp
                assert p36_resp["prefix_json_preserved_ok"] is True, p36_resp
                assert p36_resp["crnvtx36_receipt_ok"] is True, p36_resp
                assert p36_resp["crnvtx36_tamper_rejected"] is True, p36_resp
                assert p36_resp["arena_bytes_after"] == 0, p36_resp
                print(
                    f"PASS Intel VT-x Phase 36 RCU Coalesced Wait + Font/Icon Cache + Resident Tickless (CRNVTX36): "
                    f"real_linux={p36_resp['real_linux_present']} ovmf={p36_resp['ovmf_present']} "
                    f"4x_sim=(apics:{p36_apics}) p99={p36_resp['interactive_p99_us']}us(<8.33ms) "
                    f"rcu=(ok:{p36_resp['launches_verified_ok']},merges:{p36_resp['coalesced_merges_ok']},"
                    f"stall:{p36_resp['max_coalesced_stall_us']}us<=30ms,tot:{p36_resp['max_launch_total_idle_wait_us']}us<=80ms,leaks:0) "
                    f"cache=(ok:{p36_resp['cached_starts_verified_ok']},fonts:{p36_resp['max_font_count_accepted']}<=128,"
                    f"scan:{p36_resp['max_font_scan_us']}us<=15ms) "
                    f"tick=(gpu:{p36_resp['gpu_service_audits_ok']},stor:{p36_resp['storage_service_audits_ok']},"
                    f"hz:{p36_resp['max_resident_wake_hz_tenths']/10:.1f}<=15.0,cc6:{p36_resp['min_cc6_residency_bps']/100:.2f}%>=99%) "
                    f"rej={p36_resp['total_invalid_probes_rejected']} prefix=True rcpt=True "
                    f"arena=(mid:{p36_resp['arena_bytes_mid']},after:{p36_resp['arena_bytes_after']})",
                    flush=True,
                )
            else:
                assert p36_code == 501, (p36_code, p36_resp)
                assert p36_resp["supported"] is False, p36_resp
                assert p36_resp["ok"] is False, p36_resp
                assert isinstance(p36_resp["error"], str) and p36_resp["error"].startswith(
                    "Intel VT-x unavailable:"
                ), p36_resp
                print(
                    f"PASS Intel VT-x Phase 36 RCU/Cache/Tickless probe non-VMX graceful fallback (HTTP 501): "
                    f"{p36_resp['error']}",
                    flush=True,
                )

            # 36. Intel VT-x Phase 37: wl_headless/GPU-Service vk_init Wait Attribution & Warm-Card
            #     Acceleration, Stored Linux Cmdline Identity Parity (rcupdate.rcu_expedited=1) &
            #     Multi-Protocol Cross-Container Launch Isolation (CRNVTX37)!
            p37_code, raw_p37 = client.post_json("/vm/vtx_vkinit_cmdline_id_multiprotocol_probe", {})
            p37_resp = json.loads(raw_p37)
            print(
                f"POST /vm/vtx_vkinit_cmdline_id_multiprotocol_probe -> HTTP {p37_code}: {json.dumps(p37_resp, sort_keys=True)}",
                flush=True,
            )
            if vtx_supported:
                assert p37_code == 200, (p37_code, p37_resp)
                assert p37_resp["supported"] is True, p37_resp
                assert p37_resp["ok"] is True, p37_resp
                assert p37_resp["error"] is None, p37_resp
                assert p37_resp["vtx_rcu_expedited_parity_ok"] is True, p37_resp
                assert p37_resp["arena_bytes_mid"] == 0, p37_resp
                assert p37_resp["all_4_simultaneous"] is True, p37_resp
                p37_apics = [
                    p37_resp["vkinit_host_apic"],
                    p37_resp["ovmf_cmdline_host_apic"],
                    p37_resp["multiprotocol_host_apic"],
                    p37_resp["linux_interactive_host_apic"],
                ]
                assert len(set(p37_apics)) == 4, p37_resp
                assert p37_resp["interactive_vpid"] > 0, p37_resp
                assert p37_resp["ovmf_vpid"] > 0, p37_resp
                assert p37_resp["interactive_vpid"] != p37_resp["ovmf_vpid"], p37_resp
                assert p37_resp["interactive_ok"] is True, p37_resp
                assert p37_resp["ovmf_ok"] is True, p37_resp
                assert p37_resp["ovmf_pid"] == 4001, p37_resp
                assert 0 < p37_resp["interactive_p99_us"] < 8_333, p37_resp
                assert p37_resp["interactive_budget_violations"] == 0, p37_resp
                assert p37_resp["cold_vk_starts_ok"] >= 40, p37_resp
                assert p37_resp["warm_vk_starts_ok"] >= 80, p37_resp
                assert p37_resp["x11_direct_starts_ok"] >= 80, p37_resp
                assert 0 < p37_resp["max_cold_vk_wait_us"] <= 220_000, p37_resp
                assert 0 < p37_resp["max_warm_vk_wait_us"] <= 140_000, p37_resp
                assert p37_resp["max_warm_vk_wait_us"] < p37_resp["max_cold_vk_wait_us"], p37_resp
                assert p37_resp["max_x11_vk_stall_us"] == 0, p37_resp
                assert p37_resp["unattributed_stall_rejects"] >= 80, p37_resp
                assert p37_resp["warm_regression_rejects"] >= 80, p37_resp
                assert p37_resp["misattributed_wait_rejects"] >= 160, p37_resp
                assert p37_resp["cold_overrun_rejects"] >= 80, p37_resp
                assert p37_resp["identity_hits_ok"] >= 80, p37_resp
                assert p37_resp["invalidation_recaptures_ok"] >= 80, p37_resp
                assert p37_resp["cmdline_blind_collision_rejects"] >= 160, p37_resp
                assert p37_resp["stale_reuse_rejects"] >= 80, p37_resp
                assert p37_resp["forged_rcu_zero_rejects"] >= 80, p37_resp
                assert p37_resp["wayland_launches_ok"] >= 60, p37_resp
                assert p37_resp["x11_launches_ok"] >= 60, p37_resp
                assert p37_resp["windows_uefi_launches_ok"] >= 60, p37_resp
                assert p37_resp["surface_routes_verified_ok"] >= 180, p37_resp
                assert p37_resp["clean_teardowns_ok"] >= 180, p37_resp
                assert 0 < p37_resp["max_desktop_read_wait_us"] <= 15_000, p37_resp
                assert p37_resp["surface_bleed_rejects"] >= 160, p37_resp
                assert p37_resp["gpu_lease_rejects"] >= 160, p37_resp
                assert p37_resp["read_starvation_rejects"] >= 80, p37_resp
                assert p37_resp["leaked_containers"] == 0, p37_resp
                assert p37_resp["leaked_gpu_leases"] == 0, p37_resp
                assert p37_resp["total_invalid_probes_rejected"] >= 1000, p37_resp
                assert p37_resp["prefix_json_preserved_ok"] is True, p37_resp
                assert p37_resp["crnvtx37_receipt_ok"] is True, p37_resp
                assert p37_resp["crnvtx37_tamper_rejected"] is True, p37_resp
                assert p37_resp["arena_bytes_after"] == 0, p37_resp
                print(
                    f"PASS Intel VT-x Phase 37 vk_init Warm-Card + RCU Cmdline ID Parity + Multi-Protocol Isolation (CRNVTX37): "
                    f"real_linux={p37_resp['real_linux_present']} ovmf={p37_resp['ovmf_present']} "
                    f"rcu_parity={p37_resp['vtx_rcu_expedited_parity_ok']} "
                    f"4x_sim=(apics:{p37_apics}) p99={p37_resp['interactive_p99_us']}us(<8.33ms) "
                    f"vk=(cold:{p37_resp['cold_vk_starts_ok']}/{p37_resp['max_cold_vk_wait_us']}us,"
                    f"warm:{p37_resp['warm_vk_starts_ok']}/{p37_resp['max_warm_vk_wait_us']}us<=140ms,"
                    f"x11:{p37_resp['x11_direct_starts_ok']}/0us) "
                    f"id=(hits:{p37_resp['identity_hits_ok']},recap:{p37_resp['invalidation_recaptures_ok']}) "
                    f"mp=(wl:{p37_resp['wayland_launches_ok']},x11:{p37_resp['x11_launches_ok']},"
                    f"win:{p37_resp['windows_uefi_launches_ok']},rd:{p37_resp['max_desktop_read_wait_us']}us<=15ms,leaks:0/0) "
                    f"rej={p37_resp['total_invalid_probes_rejected']} prefix=True rcpt=True "
                    f"arena=(mid:{p37_resp['arena_bytes_mid']},after:{p37_resp['arena_bytes_after']})",
                    flush=True,
                )
            else:
                assert p37_code == 501, (p37_code, p37_resp)
                assert p37_resp["supported"] is False, p37_resp
                assert p37_resp["ok"] is False, p37_resp
                assert isinstance(p37_resp["error"], str) and p37_resp["error"].startswith(
                    "Intel VT-x unavailable:"
                ), p37_resp
                print(
                    f"PASS Intel VT-x Phase 37 vk_init/CmdlineID/MultiProto probe non-VMX graceful fallback (HTTP 501): "
                    f"{p37_resp['error']}",
                    flush=True,
                )

            # 37. Intel VT-x Phase 38: Async Wayland Display Socket & Parallel Background Vulkan Init,
            #     Warm Vulkan Instance Standby & Last-Client Teardown, Expedited RCU + Post-Workload
            #     Zero-Awake-AP Gate & Real Intel Start-Wait Attribution Parity (CRNVTX38)!
            p38_code, raw_p38 = client.post_json("/vm/vtx_async_wl_warm_vk_idle_ap_probe", {})
            p38_resp = json.loads(raw_p38)
            print(
                f"POST /vm/vtx_async_wl_warm_vk_idle_ap_probe -> HTTP {p38_code}: {json.dumps(p38_resp, sort_keys=True)}",
                flush=True,
            )
            if vtx_supported:
                assert p38_code == 200, (p38_code, p38_resp)
                assert p38_resp["supported"] is True, p38_resp
                assert p38_resp["ok"] is True, p38_resp
                assert p38_resp["error"] is None, p38_resp
                assert p38_resp["vtx_start_wait_parity_ok"] is True, p38_resp
                assert p38_resp["arena_bytes_mid"] == 0, p38_resp
                assert p38_resp["all_4_simultaneous"] is True, p38_resp
                p38_apics = [
                    p38_resp["async_wl_host_apic"],
                    p38_resp["ovmf_warm_vk_host_apic"],
                    p38_resp["rcu_idle_ap_host_apic"],
                    p38_resp["linux_interactive_host_apic"],
                ]
                assert len(set(p38_apics)) == 4, p38_resp
                assert p38_resp["interactive_vpid"] > 0, p38_resp
                assert p38_resp["ovmf_vpid"] > 0, p38_resp
                assert p38_resp["interactive_vpid"] != p38_resp["ovmf_vpid"], p38_resp
                assert p38_resp["interactive_ok"] is True, p38_resp
                assert p38_resp["ovmf_ok"] is True, p38_resp
                assert p38_resp["ovmf_pid"] == 4001, p38_resp
                assert 0 < p38_resp["interactive_p99_us"] < 8_330, p38_resp
                assert p38_resp["interactive_budget_violations"] == 0, p38_resp
                assert p38_resp["async_sessions_opened_ok"] >= 120, p38_resp
                assert p38_resp["shm_fast_paints_ok"] >= 120, p38_resp
                assert p38_resp["gpu_queries_synchronized_ok"] >= 120, p38_resp
                assert p38_resp["failed_card_exit1_ok"] >= 40, p38_resp
                assert 0 < p38_resp["max_wl_socket_open_us"] <= 2_000, p38_resp
                assert p38_resp["shm_blocked_rejects"] >= 80, p38_resp
                assert p38_resp["premature_gpu_format_rejects"] >= 80, p38_resp
                assert p38_resp["leaked_socket_or_thread_rejects"] >= 80, p38_resp
                assert p38_resp["leaked_async_sockets"] == 0, p38_resp
                assert p38_resp["warm_vk_instances_ok"] >= 120, p38_resp
                assert p38_resp["last_client_teardowns_ok"] >= 80, p38_resp
                assert 0 < p38_resp["max_warm_vk_instance_us"] <= 15_000, p38_resp
                assert p38_resp["min_cold_vk_instance_us"] >= 140_000, p38_resp
                assert p38_resp["max_warm_vk_instance_us"] < p38_resp["min_cold_vk_instance_us"], p38_resp
                assert 0 < p38_resp["max_standby_rss_kib"] <= 32_768, p38_resp
                assert p38_resp["standby_procs_at_rest"] == 0, p38_resp
                assert p38_resp["warm_cold_regression_rejects"] >= 80, p38_resp
                assert p38_resp["standby_rss_overrun_rejects"] >= 80, p38_resp
                assert p38_resp["leaked_standby_proc_rejects"] >= 80, p38_resp
                assert p38_resp["post_workload_ap_audits_ok"] >= 160, p38_resp
                assert p38_resp["auto_recaptures_ok"] >= 80, p38_resp
                assert 0 < p38_resp["max_first_read_us"] <= 12_000, p38_resp
                assert 0 < p38_resp["max_rcu_mount_wait_us"] <= 8_000, p38_resp
                assert p38_resp["awake_idle_aps_after_exit"] == 0, p38_resp
                assert p38_resp["pstate_ctl_mismatch_count"] == 0, p38_resp
                assert p38_resp["stale_cmdline_reuse_rejects"] >= 80, p38_resp
                assert p38_resp["awake_ap_rejects"] >= 80, p38_resp
                assert p38_resp["p0_stuck_rejects"] >= 80, p38_resp
                assert p38_resp["total_invalid_probes_rejected"] >= 1200, p38_resp
                assert p38_resp["prefix_json_preserved_ok"] is True, p38_resp
                assert p38_resp["crnvtx38_receipt_ok"] is True, p38_resp
                assert p38_resp["crnvtx38_tamper_rejected"] is True, p38_resp
                assert p38_resp["arena_bytes_after"] == 0, p38_resp
                print(
                    f"PASS Intel VT-x Phase 38 Async WL Socket + Warm VK Standby + Zero-Awake-AP Gate (CRNVTX38): "
                    f"real_linux={p38_resp['real_linux_present']} ovmf={p38_resp['ovmf_present']} "
                    f"sw_parity={p38_resp['vtx_start_wait_parity_ok']} "
                    f"4x_sim=(apics:{p38_apics}) p99={p38_resp['interactive_p99_us']}us(<8.33ms) "
                    f"wl=(ok:{p38_resp['async_sessions_opened_ok']},sock:{p38_resp['max_wl_socket_open_us']}us<=2ms,"
                    f"exit1:{p38_resp['failed_card_exit1_ok']},leaks:0) "
                    f"vk=(warm:{p38_resp['warm_vk_instances_ok']}/{p38_resp['max_warm_vk_instance_us']}us<=15ms,"
                    f"cold>={p38_resp['min_cold_vk_instance_us']}us,rss:{p38_resp['max_standby_rss_kib']}KiB<=32MiB,rest:0) "
                    f"rcu_ap=(ok:{p38_resp['post_workload_ap_audits_ok']},recap:{p38_resp['auto_recaptures_ok']},"
                    f"rd:{p38_resp['max_first_read_us']}us<=12ms,mnt:{p38_resp['max_rcu_mount_wait_us']}us<=8ms,awake:0,mis:0) "
                    f"rej={p38_resp['total_invalid_probes_rejected']} prefix=True rcpt=True "
                    f"arena=(mid:{p38_resp['arena_bytes_mid']},after:{p38_resp['arena_bytes_after']})",
                    flush=True,
                )
            else:
                assert p38_code == 501, (p38_code, p38_resp)
                assert p38_resp["supported"] is False, p38_resp
                assert p38_resp["ok"] is False, p38_resp
                assert isinstance(p38_resp["error"], str) and p38_resp["error"].startswith(
                    "Intel VT-x unavailable:"
                ), p38_resp
                print(
                    f"PASS Intel VT-x Phase 38 AsyncWL/WarmVK/IdleAP probe non-VMX graceful fallback (HTTP 501): "
                    f"{p38_resp['error']}",
                    flush=True,
                )

            # 38. Intel VT-x Phase 39: First-Start Coalesced Read-Ahead Hint, One-Shot GPU Driver
            #     Warm-Up, 64 MiB Memory-Return & Multi-Boot Hint Resilience Gate + Real Intel
            #     Block-Hint Coalescing Parity (CRNVTX39)!
            p39_code, raw_p39 = client.post_json("/vm/vtx_readahead_hint_driver_warmup_probe", {})
            p39_resp = json.loads(raw_p39)
            print(
                f"POST /vm/vtx_readahead_hint_driver_warmup_probe -> HTTP {p39_code}: {json.dumps(p39_resp, sort_keys=True)}",
                flush=True,
            )
            if vtx_supported:
                assert p39_code == 200, (p39_code, p39_resp)
                assert p39_resp["supported"] is True, p39_resp
                assert p39_resp["ok"] is True, p39_resp
                assert p39_resp["error"] is None, p39_resp
                assert p39_resp["vtx_readahead_parity_ok"] is True, p39_resp
                assert p39_resp["arena_bytes_mid"] == 0, p39_resp
                assert p39_resp["all_4_simultaneous"] is True, p39_resp
                p39_apics = [
                    p39_resp["readahead_hint_host_apic"],
                    p39_resp["ovmf_driver_warmup_host_apic"],
                    p39_resp["second_boot_recapture_host_apic"],
                    p39_resp["linux_interactive_host_apic"],
                ]
                assert len(set(p39_apics)) == 4, p39_resp
                assert p39_resp["interactive_vpid"] > 0, p39_resp
                assert p39_resp["ovmf_vpid"] > 0, p39_resp
                assert p39_resp["interactive_vpid"] != p39_resp["ovmf_vpid"], p39_resp
                assert p39_resp["interactive_ok"] is True, p39_resp
                assert p39_resp["ovmf_ok"] is True, p39_resp
                assert p39_resp["ovmf_pid"] == 4001, p39_resp
                assert 0 < p39_resp["interactive_p99_us"] < 8_330, p39_resp
                assert p39_resp["interactive_budget_violations"] == 0, p39_resp
                assert p39_resp["pieces_staged_ok"] >= 120, p39_resp
                assert p39_resp["backpressure_pauses_ok"] >= 40, p39_resp
                assert p39_resp["readahead_hit_reads"] >= 120, p39_resp
                assert p39_resp["readahead_miss_reads"] >= 60, p39_resp
                assert p39_resp["ram_returns_ok"] >= 40, p39_resp
                assert 0 < p39_resp["max_piece_bytes"] <= 1_048_576, p39_resp
                assert 0 < p39_resp["peak_prefetch_bytes"] <= 67_108_864, p39_resp
                assert p39_resp["unreturned_prefetch_bytes"] == 0, p39_resp
                assert p39_resp["unread_eviction_rejects"] >= 80, p39_resp
                assert p39_resp["stale_hint_byte_rejects"] >= 80, p39_resp
                assert p39_resp["miss_starvation_rejects"] >= 80, p39_resp
                assert p39_resp["cap_overrun_rejects"] >= 160, p39_resp
                assert p39_resp["warmups_verified_ok"] >= 120, p39_resp
                assert 0 < p39_resp["max_first_gpu_after_warmup_us"] <= 165_000, p39_resp
                assert p39_resp["min_cold_gpu_baseline_us"] >= 280_000, p39_resp
                assert (
                    p39_resp["max_first_gpu_after_warmup_us"]
                    < p39_resp["min_cold_gpu_baseline_us"]
                ), p39_resp
                assert p39_resp["standby_procs_at_rest"] == 0, p39_resp
                assert p39_resp["leaked_warmup_proc_rejects"] >= 160, p39_resp
                assert p39_resp["card_awake_rejects"] >= 80, p39_resp
                assert p39_resp["cold_regression_rejects"] >= 160, p39_resp
                assert p39_resp["second_boot_hits_ok"] >= 60, p39_resp
                assert p39_resp["image_replacement_fallbacks_ok"] >= 60, p39_resp
                assert p39_resp["early_exit_reclaims_ok"] >= 60, p39_resp
                assert p39_resp["corrupt_list_recoveries_ok"] >= 60, p39_resp
                assert p39_resp["leaked_prefetch_ram_bytes"] == 0, p39_resp
                assert p39_resp["cross_image_poison_rejects"] >= 160, p39_resp
                assert p39_resp["early_exit_leak_rejects"] >= 80, p39_resp
                assert p39_resp["corrupt_list_fail_rejects"] >= 160, p39_resp
                assert p39_resp["total_invalid_probes_rejected"] >= 1280, p39_resp
                assert p39_resp["prefix_json_preserved_ok"] is True, p39_resp
                assert p39_resp["crnvtx39_receipt_ok"] is True, p39_resp
                assert p39_resp["crnvtx39_tamper_rejected"] is True, p39_resp
                assert p39_resp["arena_bytes_after"] == 0, p39_resp
                print(
                    f"PASS Intel VT-x Phase 39 Read-Ahead Hint + One-Shot Warmup + 64 MiB Return Gate (CRNVTX39): "
                    f"real_linux={p39_resp['real_linux_present']} ovmf={p39_resp['ovmf_present']} "
                    f"rh_parity={p39_resp['vtx_readahead_parity_ok']} "
                    f"4x_sim=(apics:{p39_apics}) p99={p39_resp['interactive_p99_us']}us(<8.33ms) "
                    f"hint=(staged:{p39_resp['pieces_staged_ok']},pause:{p39_resp['backpressure_pauses_ok']},"
                    f"hits:{p39_resp['readahead_hit_reads']},miss:{p39_resp['readahead_miss_reads']},"
                    f"piece:{p39_resp['max_piece_bytes']}B<=1MiB,peak:{p39_resp['peak_prefetch_bytes']}B<=64MiB,unret:0) "
                    f"wu=(ok:{p39_resp['warmups_verified_ok']},{p39_resp['max_first_gpu_after_warmup_us']}us<=165ms,"
                    f"cold>={p39_resp['min_cold_gpu_baseline_us']}us,standby:0) "
                    f"res=(b2:{p39_resp['second_boot_hits_ok']},repl:{p39_resp['image_replacement_fallbacks_ok']},"
                    f"early:{p39_resp['early_exit_reclaims_ok']},corrupt:{p39_resp['corrupt_list_recoveries_ok']},leak:0) "
                    f"rej={p39_resp['total_invalid_probes_rejected']} prefix=True rcpt=True "
                    f"arena=(mid:{p39_resp['arena_bytes_mid']},after:{p39_resp['arena_bytes_after']})",
                    flush=True,
                )
            else:
                assert p39_code == 501, (p39_code, p39_resp)
                assert p39_resp["supported"] is False, p39_resp
                assert p39_resp["ok"] is False, p39_resp
                assert isinstance(p39_resp["error"], str) and p39_resp["error"].startswith(
                    "Intel VT-x unavailable:"
                ), p39_resp
                print(
                    f"PASS Intel VT-x Phase 39 ReadAhead/Warmup/Resilience probe non-VMX graceful fallback (HTTP 501): "
                    f"{p39_resp['error']}",
                    flush=True,
                )

            # 39. Intel VT-x Phase 40: Halted-AP 100 ms Idle-Wake Ceiling (<= 30 Hz, 0 Missed Doorbells)
            #     + Encrypted Stored-Guest Early `start_pages` Persistence (<= 5,000 First-Start CoW Faults)
            #     + Multi-Boot Resilience & Live Intel `vtx.rs` Parity (CRNVTX40)!
            p40_code, raw_p40 = client.post_json("/vm/vtx_halted_sleep_start_pages_probe", {})
            p40_resp = json.loads(raw_p40)
            print(
                f"POST /vm/vtx_halted_sleep_start_pages_probe -> HTTP {p40_code}: {json.dumps(p40_resp, sort_keys=True)}",
                flush=True,
            )
            if vtx_supported:
                assert p40_code == 200, (p40_code, p40_resp)
                assert p40_resp["supported"] is True, p40_resp
                assert p40_resp["ok"] is True, p40_resp
                assert p40_resp["error"] is None, p40_resp
                assert p40_resp["vtx_phase40_parity_ok"] is True, p40_resp
                assert p40_resp["arena_bytes_mid"] == 0, p40_resp
                assert p40_resp["all_4_simultaneous"] is True, p40_resp
                p40_apics = [
                    p40_resp["halted_sleep_host_apic"],
                    p40_resp["ovmf_start_pages_host_apic"],
                    p40_resp["resilience_host_apic"],
                    p40_resp["linux_interactive_host_apic"],
                ]
                assert len(set(p40_apics)) == 4, p40_resp
                assert p40_resp["interactive_vpid"] > 0, p40_resp
                assert p40_resp["ovmf_vpid"] > 0, p40_resp
                assert p40_resp["interactive_vpid"] != p40_resp["ovmf_vpid"], p40_resp
                assert p40_resp["interactive_ok"] is True, p40_resp
                assert p40_resp["ovmf_ok"] is True, p40_resp
                assert p40_resp["ovmf_pid"] == 4001, p40_resp
                assert 0 < p40_resp["interactive_p99_us"] < 8_330, p40_resp
                assert p40_resp["interactive_budget_violations"] == 0, p40_resp
                assert p40_resp["sleep_decisions_ok"] >= 120, p40_resp
                assert p40_resp["clamped_deadline_ok"] >= 60, p40_resp
                assert p40_resp["doorbell_trials_ok"] >= 40, p40_resp
                assert p40_resp["total_doorbells_delivered"] >= 4_000, p40_resp
                assert 0 < p40_resp["max_idle_wake_hz"] <= 30, p40_resp
                assert 0 < p40_resp["max_wake_latency_us"] <= 1_500, p40_resp
                assert p40_resp["missed_doorbells"] == 0, p40_resp
                assert p40_resp["legacy_16ms_rejects"] >= 80, p40_resp
                assert p40_resp["missed_deadline_rejects"] >= 80, p40_resp
                assert p40_resp["wake_hz_rejects"] >= 80, p40_resp
                assert p40_resp["missed_doorbell_rejects"] >= 160, p40_resp
                assert p40_resp["gui_captures_ok"] >= 40, p40_resp
                assert p40_resp["headless_captures_ok"] >= 40, p40_resp
                assert p40_resp["early_close_captures_ok"] >= 40, p40_resp
                assert p40_resp["hysteresis_skips_ok"] >= 60, p40_resp
                assert p40_resp["hysteresis_rewrites_ok"] >= 60, p40_resp
                assert p40_resp["sidecar_aead_ok"] is True, p40_resp
                assert p40_resp["sidecar_tamper_rejected"] is True, p40_resp
                assert p40_resp["cow_audits_ok"] >= 80, p40_resp
                assert 0 < p40_resp["max_first_start_cow_faults"] <= 5_000, p40_resp
                assert p40_resp["min_cold_cow_faults"] >= 38_000, p40_resp
                assert (
                    p40_resp["max_first_start_cow_faults"]
                    < p40_resp["min_cold_cow_faults"]
                ), p40_resp
                assert 0 < p40_resp["max_assisted_lock_wait_us"] <= 12_000, p40_resp
                assert p40_resp["min_cold_lock_wait_us"] >= 85_000, p40_resp
                assert p40_resp["leaked_guest_ram_bytes"] == 0, p40_resp
                assert p40_resp["trigger_timing_rejects"] >= 160, p40_resp
                assert p40_resp["hysteresis_rejects"] >= 160, p40_resp
                assert p40_resp["cow_or_lock_rejects"] >= 160, p40_resp
                assert p40_resp["corrupt_sidecar_fallbacks_ok"] >= 60, p40_resp
                assert p40_resp["ro_storage_nonblocking_ok"] >= 60, p40_resp
                assert p40_resp["image_replaced_invalidations_ok"] >= 60, p40_resp
                assert p40_resp["s3_shutdown_wakes_ok"] >= 60, p40_resp
                assert p40_resp["leaked_pages_or_grants"] == 0, p40_resp
                assert p40_resp["launch_blocked_rejects"] >= 160, p40_resp
                assert p40_resp["stale_sidecar_rejects"] >= 80, p40_resp
                assert p40_resp["s3_masked_wake_rejects"] >= 80, p40_resp
                assert p40_resp["leak_rejects"] >= 80, p40_resp
                assert p40_resp["total_invalid_probes_rejected"] >= 1280, p40_resp
                assert p40_resp["prefix_json_preserved_ok"] is True, p40_resp
                assert p40_resp["crnvtx40_receipt_ok"] is True, p40_resp
                assert p40_resp["crnvtx40_tamper_rejected"] is True, p40_resp
                assert p40_resp["arena_bytes_after"] == 0, p40_resp
                print(
                    f"PASS Intel VT-x Phase 40 Halted-AP 100ms Sleep + Encrypted start_pages Gate (CRNVTX40): "
                    f"real_linux={p40_resp['real_linux_present']} ovmf={p40_resp['ovmf_present']} "
                    f"p40_parity={p40_resp['vtx_phase40_parity_ok']} "
                    f"4x_sim=(apics:{p40_apics}) p99={p40_resp['interactive_p99_us']}us(<8.33ms) "
                    f"sleep=(ok:{p40_resp['sleep_decisions_ok']},clamp:{p40_resp['clamped_deadline_ok']},"
                    f"trials:{p40_resp['doorbell_trials_ok']},db:{p40_resp['total_doorbells_delivered']},"
                    f"hz:{p40_resp['max_idle_wake_hz']}<=30,lat:{p40_resp['max_wake_latency_us']}us<=1.5ms,missed:0) "
                    f"sp=(gui:{p40_resp['gui_captures_ok']},hl:{p40_resp['headless_captures_ok']},"
                    f"ec:{p40_resp['early_close_captures_ok']},skip:{p40_resp['hysteresis_skips_ok']},"
                    f"rw:{p40_resp['hysteresis_rewrites_ok']},cow:{p40_resp['max_first_start_cow_faults']}<=5000,"
                    f"cold>={p40_resp['min_cold_cow_faults']},lk:{p40_resp['max_assisted_lock_wait_us']}us<=12ms,ram_leak:0) "
                    f"res=(corrupt:{p40_resp['corrupt_sidecar_fallbacks_ok']},ro:{p40_resp['ro_storage_nonblocking_ok']},"
                    f"repl:{p40_resp['image_replaced_invalidations_ok']},s3:{p40_resp['s3_shutdown_wakes_ok']},leaks:0) "
                    f"rej={p40_resp['total_invalid_probes_rejected']} prefix=True rcpt=True "
                    f"arena=(mid:{p40_resp['arena_bytes_mid']},after:{p40_resp['arena_bytes_after']})",
                    flush=True,
                )
            else:
                assert p40_code == 501, (p40_code, p40_resp)
                assert p40_resp["supported"] is False, p40_resp
                assert p40_resp["ok"] is False, p40_resp
                assert isinstance(p40_resp["error"], str) and p40_resp["error"].startswith(
                    "Intel VT-x unavailable:"
                ), p40_resp
                print(
                    f"PASS Intel VT-x Phase 40 HaltedSleep/StartPages probe non-VMX graceful fallback (HTTP 501): "
                    f"{p40_resp['error']}",
                    flush=True,
                )

            # Confirm kernel stayed completely healthy with zero #GP/fault side effects.
            health1 = wait_http_json(client, "/health", timeout=15.0)
            assert health1.get("status") == "ok", health1
        except Exception:
            tail = log.read_text(errors="replace")[-3000:]
            print("=== CranOS serial log tail ===\n" + tail, flush=True)
            raise
        finally:
            client.close()
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except subprocess.TimeoutExpired:
                    proc.kill()


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--efi", required=True, type=Path, help="Path to built CranOS UEFI BOOTX64.EFI")
    parser.add_argument("--cpus", type=int, default=4, help="Guest vCPU count")
    parser.add_argument("--memory-mib", type=int, default=4096, help="Guest RAM in MiB")
    parser.add_argument("--force-tcg", action="store_true", help="Force QEMU TCG even when /dev/kvm is present")
    parser.add_argument(
        "--require-vtx",
        action="store_true",
        help="Fail if Intel VT-x/EPT is not exposed inside the QEMU guest",
    )
    args = parser.parse_args()
    run_test(args.efi, args.cpus, args.memory_mib, args.force_tcg, args.require_vtx)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
