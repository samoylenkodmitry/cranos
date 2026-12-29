#!/usr/bin/env python3
"""Live nested-VMX QEMU/KVM UEFI proof for Intel VT-x/EPT on-demand guest execution (#2).

Verifies live inside CranOS:
  1. `GET /vm/virt/status`: hardware CPU vendor, active backend selection (`"vtx"` on Intel VMX
     hosts), and zero MSR `#GP` faults (`msr_read_faulted == False`).
  2. Unified `POST /vm/probe`: automatically dispatches to Ring-0 Intel VT-x/EPT on Intel hosts
     (`ok == True`, `io_out == "VTX_OK"`, `vmcall_arg == 42`, `halted == True`), or fails closed
     gracefully with HTTP 501 on hosts without nested VMX/SVM.
  3. `POST /vm/vtx_ondemand_guest`: executes TWO consecutive on-demand 64-bit Intel VT-x/EPT
     guests (verifying clean relaunch and 0-byte arena leakage between launches) plus an
     intentional unmapped-GPA (`0x400000`) hardware EPT violation fault-containment guest
     (`fault_trapped == True`, `fault_io_out == "FLT"`, `leaked_bytes == 0`).
  4. Standard `POST /vm/boot_linux`: auto-dispatched to Intel VT-x/EPT on Intel hosts — verifies
     malformed image rejection (HTTP 422, 0 leaks) and, when the embedded Linux kernel is present,
     boots Linux 6.18 TWICE consecutively through Ring-0 Intel VT-x/EPT + VirtIO-Blk into Ring-3
     `/init` (`CRANOS_VTX_USERSPACE_OK`, `arena_bytes_after == 0`).
  5. Host stability: `GET /health` remains `"status": "ok"` and `vm_arena_used_bytes == 0`.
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


def host_has_nested_intel_vmx() -> bool:
    if not os.access("/dev/kvm", os.R_OK | os.W_OK):
        return False
    try:
        cpuinfo = Path("/proc/cpuinfo").read_text(errors="replace")
    except OSError:
        return False
    if "GenuineIntel" not in cpuinfo or (" vmx" not in cpuinfo and "\tvmx" not in cpuinfo):
        return False
    nested_path = Path("/sys/module/kvm_intel/parameters/nested")
    if nested_path.is_file():
        val = nested_path.read_text(errors="replace").strip()
        if val not in ("Y", "1"):
            return False
    return True


def run_test(
    efi: Path,
    cpus: int,
    memory_mib: int,
    force_tcg: bool,
    require_vtx: bool,
    require_linux: bool,
) -> None:
    with tempfile.TemporaryDirectory(prefix="cranos-intel-vtx-") as raw_dir:
        tmp = Path(raw_dir)
        image = tmp / "esp.img"
        build_image(str(efi), str(image), None)
        code, template = ovmf_paths()
        variables = tmp / "vars.fd"
        shutil.copyfile(template, variables)
        log = tmp / "serial.log"
        log.write_text("")

        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            http_port = sock.getsockname()[1]

        use_kvm = (not force_tcg) and os.access("/dev/kvm", os.R_OK | os.W_OK)
        nested_vmx = use_kvm and host_has_nested_intel_vmx()
        if nested_vmx:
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
            "-device", "nvme,drive=esp,serial=VTXGATE",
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

            # [1/5] Hardware virtualization capability & backend selection probe.
            virt = wait_http_json(client, "/vm/virt/status", timeout=15.0)
            assert virt["vtx"]["msr_read_faulted"] is False, virt
            vtx_ready = bool(virt["vtx"]["supported"])
            if require_vtx or nested_vmx:
                assert vtx_ready, f"Expected Intel VT-x/EPT ready on nested-VMX host: {virt}"
                assert virt["active_backend"] == "vtx", virt
                assert virt["hardware_virt_ready"] is True, virt
                assert virt["vtx"]["is_intel"] is True, virt
                assert virt["vtx"]["vmx_cpuid"] is True, virt
                assert virt["vtx"]["ept"] is True and virt["vtx"]["ept_4level"] is True, virt
                assert virt["vtx"]["invept"] is True and virt["vtx"]["vpid"] is True, virt
                print(
                    f"[1/5] PASS /vm/virt/status Intel VT-x/EPT ready "
                    f"(backend={virt['active_backend']}, vmcs_rev={virt['vtx']['vmcs_revision_id']}, "
                    f"ept_ad={virt['vtx']['ept_ad']}, ug={virt['vtx']['unrestricted_guest']})",
                    flush=True,
                )
            else:
                print(
                    f"[1/5] PASS /vm/virt/status non-VMX host detected cleanly "
                    f"(vendor={virt['cpu_vendor']}, backend={virt['active_backend']}, msr_faulted=False)",
                    flush=True,
                )

            # [2/5] Standard unified POST /vm/probe auto-dispatches to Intel VT-x/EPT on Intel hosts.
            probe_code, raw_probe = client.post_json("/vm/probe", {}, timeout=60)
            probe_resp = json.loads(raw_probe)
            if vtx_ready:
                assert probe_code == 200 and probe_resp["ok"] is True, (probe_code, probe_resp)
                assert probe_resp["io_out"] == "VTX_OK", probe_resp
                assert probe_resp["vmcall_arg"] == 42, probe_resp
                assert probe_resp["halted"] is True, probe_resp
                print(
                    f"[2/5] PASS unified POST /vm/probe auto-dispatched to Intel VT-x/EPT "
                    f"(exits={probe_resp['exits']}, io_out={probe_resp['io_out']!r}, vmcall={probe_resp['vmcall_arg']})",
                    flush=True,
                )
            elif not virt["svm"]["ready"]:
                assert probe_code == 501 and probe_resp["ok"] is False, (probe_code, probe_resp)
                print(
                    f"[2/5] PASS POST /vm/probe fail-closed HTTP 501 on non-virt host",
                    flush=True,
                )
            else:
                assert probe_code == 200 and probe_resp.get("ok"), (probe_code, probe_resp)
                print("[2/5] PASS POST /vm/probe via AMD SVM", flush=True)

            # [3/5] Consecutive on-demand launches + hardware EPT violation fault containment.
            od_code, raw_od = client.post_json("/vm/vtx_ondemand_guest", {}, timeout=60)
            od = json.loads(raw_od)
            if vtx_ready:
                assert od_code == 200 and od["ok"] is True, (od_code, od)
                assert od["run1_ok"] is True and od["run1_io_out"] == "VTX_OK", od
                assert od["run2_ok"] is True and od["run2_io_out"] == "VTX_OK", od
                assert od["fault_trapped"] is True, od
                assert od["fault_gpa"] == 0x0040_0000, od
                assert od["fault_io_out"] == "FLT", od
                assert od["arena_bytes_after_run1"] == 0, od
                assert od["arena_bytes_after_run2"] == 0, od
                assert od["arena_bytes_after_fault"] == 0, od
                assert od["leaked_bytes"] == 0, od
                print(
                    f"[3/5] PASS POST /vm/vtx_ondemand_guest (2 consecutive launches + "
                    f"EPT violation trapped at 0x{od['fault_gpa']:x}, leaks=0)",
                    flush=True,
                )
            else:
                assert od_code == 501 and od["supported"] is False and od["ok"] is False, (od_code, od)
                assert od["arena_bytes_after"] == 0, od
                print(
                    f"[3/5] PASS POST /vm/vtx_ondemand_guest fail-closed HTTP 501 ({od['error']})",
                    flush=True,
                )

            # [4/5] Standard on-demand Linux guest launch via POST /vm/boot_linux on Intel VT-x/EPT.
            if vtx_ready:
                bad_code, bad_raw = client.post_json(
                    "/vm/boot_linux?path=esp:MISSING_KERNEL.BIN", {}, timeout=30
                )
                bad_resp = json.loads(bad_raw)
                assert bad_code == 422 and bad_resp["ok"] is False, (bad_code, bad_resp)
                assert bad_resp["arena_bytes_after"] == 0, bad_resp

                for run_idx in (1, 2):
                    lx_code, lx_raw = client.post_json(
                        "/vm/boot_linux?mem_mib=128&max_exits=300000", {}, timeout=120
                    )
                    lx = json.loads(lx_raw)
                    if lx_code == 422 and "No Linux kernel" in str(lx.get("error", "")):
                        assert not require_linux, f"--require-linux set but EFI has no Linux kernel: {lx}"
                        print(
                            "[4/5] PASS POST /vm/boot_linux fail-closed without embedded Linux kernel (leaks=0)",
                            flush=True,
                        )
                        break
                    assert lx_code == 200 and lx["ok"] is True, (run_idx, lx_code, lx)
                    assert "Linux version" in lx["serial"], lx
                    # Without these registers Linux maps shared card memory uncached.
                    assert "MTRRs disabled" not in lx["serial"], lx
                    assert lx["virtio_blk_detected"] is True, lx
                    assert lx["userspace_reached"] is True, lx
                    assert "CRANOS_VTX_USERSPACE_OK" in lx["serial"], lx
                    assert lx["arena_bytes_after"] == 0, lx
                    print(
                        f"[4/5] PASS POST /vm/boot_linux run #{run_idx} on Intel VT-x/EPT "
                        f"(vpid={lx['vpid']}, exits={lx['exits']}, virtio_reqs={lx['virtio_requests_ok']}, "
                        f"userspace=True, arena_after=0)",
                        flush=True,
                    )
            else:
                bad_code, bad_raw = client.post_json("/vm/vtx_boot_linux", {}, timeout=30)
                bad_resp = json.loads(bad_raw)
                assert bad_code == 501 and bad_resp["supported"] is False, (bad_code, bad_resp)
                print("[4/5] PASS POST /vm/vtx_boot_linux fail-closed HTTP 501 on non-VMX host", flush=True)

            # [5/5] Host health & zero leaked VM arena pages after all launches and faults.
            health1 = wait_http_json(client, "/health", timeout=15.0)
            vm_st = wait_http_json(client, "/vm/status", timeout=15.0)
            assert health1.get("status") == "ok", health1
            assert vm_st.get("vm_arena_used_bytes", 0) == 0, vm_st
            print(
                "[5/5] PASS CranOS host healthy after Intel VT-x/EPT on-demand guest cycles "
                "(vm_arena_used_bytes=0)",
                flush=True,
            )
        except Exception:
            tail = log.read_text(errors="replace")[-3000:]
            print("=== CranOS serial log tail ===\n" + tail, flush=True)
            raise
        finally:
            client.close()
            proc.terminate()
            try:
                proc.wait(timeout=10)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=5)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--efi", required=True, type=Path)
    parser.add_argument("--cpus", type=int, default=2)
    parser.add_argument("--memory-mib", type=int, default=4096)
    parser.add_argument("--tcg", action="store_true")
    parser.add_argument("--require-vtx", action="store_true")
    parser.add_argument("--require-linux", action="store_true")
    args = parser.parse_args()
    run_test(
        args.efi,
        args.cpus,
        args.memory_mib,
        args.tcg,
        args.require_vtx,
        args.require_linux,
    )


if __name__ == "__main__":
    main()
