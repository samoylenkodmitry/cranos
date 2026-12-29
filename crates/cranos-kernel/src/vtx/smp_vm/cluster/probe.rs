use crate::mem;
use alloc::format;
use alloc::string::String;
use cranos_runtime::vtx_ept::{EptMemoryType, EptPermissions, EptPlan, EptRangeRequest};
use cranos_runtime::vtx_smp::{
    VTX_SMP_AP_REPLY_VAL, VTX_SMP_AP_SIPI_VECTOR, VTX_SMP_BSP_MAILBOX_VAL, VTX_SMP_MAILBOX_GPA,
    VTX_SMP_RAM_BYTES, VtxSmpCoordinator, VtxSmpSnapshot, populate_vtx_smp_probe_ram,
    smp_probe_bsp_state,
};

use super::super::super::ept::{EptTable, GuestRam2M};
use super::super::super::vmx_ops::{VTX_PROBE_LOCK, probe};
use super::state::VtxSmpCluster;

/// Runs the live 2-vCPU shared-EPT Intel VT-x SMP probe (`POST /vm/vtx_smp_probe`), proving
/// LAPIC `INIT`/`SIPI(0x08)` Unrestricted-Guest AP bring-up, 16-bit -> 64-bit trampoline,
/// shared-EPT mailbox exchange, bidirectional fixed-vector IPI `0x61` delivery + EOI, and
/// `CRNVTXM1` cluster snapshot CRC32 round-trip.
///
/// On AMD or non-VMX hosts, fails closed with HTTP `501 Not Implemented` without `#GP`.
pub fn run_vtx_smp_probe() -> (&'static str, String) {
    let _guard = VTX_PROBE_LOCK.lock();
    let probe_info = probe();
    if !probe_info.is_ready() {
        let reason = probe_info
            .unavailable_reason()
            .unwrap_or("Intel VT-x unavailable");
        let body = format_smp_probe_err(false, format!("Intel VT-x unavailable: {reason}"));
        return ("501 Not Implemented", body);
    }
    let Some(caps) = probe_info.caps else {
        let body = format_smp_probe_err(
            false,
            String::from("Intel VT-x unavailable: capability snapshot missing"),
        );
        return ("501 Not Implemented", body);
    };

    let mut ram = match GuestRam2M::new() {
        Ok(r) => r,
        Err(err) => {
            return ("500 Internal Server Error", format_smp_probe_err(true, err));
        }
    };
    if let Err(err) = populate_vtx_smp_probe_ram(ram.as_mut_slice()) {
        return (
            "500 Internal Server Error",
            format_smp_probe_err(true, format!("populate SMP probe RAM failed: {err:?}")),
        );
    }

    let ept_plan = match EptPlan::from_ranges(
        &[EptRangeRequest {
            guest_gpa: 0,
            host_hpa: ram.phys_addr(),
            size: VTX_SMP_RAM_BYTES as u64,
            memory_type: EptMemoryType::WriteBack,
            permissions: EptPermissions::RWX,
            ignore_pat: false,
        }],
        caps.ept_2m_pages,
        caps.ept_execute_only,
    ) {
        Ok(p) => p,
        Err(err) => {
            return (
                "500 Internal Server Error",
                format_smp_probe_err(true, format!("SMP EPT plan failed: {err:?}")),
            );
        }
    };
    let ept = match EptTable::from_plan(&caps, &ept_plan) {
        Ok(t) => t,
        Err(err) => {
            return ("500 Internal Server Error", format_smp_probe_err(true, err));
        }
    };
    let bsp_state = match smp_probe_bsp_state(&caps) {
        Ok(s) => s,
        Err(err) => {
            return (
                "500 Internal Server Error",
                format_smp_probe_err(true, format!("SMP BSP guest state failed: {err:?}")),
            );
        }
    };

    let (
        t,
        bsp_vpid,
        ap_vpid,
        bsp_exits,
        ap_exits,
        bsp_halted,
        ap_halted,
        bsp_eois,
        ap_sipi_vec,
        ap_startup_gpa,
        captured_snap,
    ) = {
        let mut cluster = match VtxSmpCluster::new(caps, ept, bsp_state) {
            Ok(c) => c,
            Err(err) => {
                return ("500 Internal Server Error", format_smp_probe_err(true, err));
            }
        };
        let t = cluster.run_smp_probe_loop(256);
        let snap = cluster.coordinator.capture_snapshot();
        let ap_slot = cluster.coordinator.vcpu(1);
        (
            t,
            cluster.vcpus[0].vpid,
            cluster.vcpus[1].vpid,
            cluster.vcpus[0].exits,
            cluster.vcpus[1].exits,
            cluster.vcpus[0].permanently_halted,
            cluster.vcpus[1].permanently_halted,
            cluster.vcpus[0].bus.stats().lapic_eois,
            ap_slot.and_then(|s| s.startup_vector),
            ap_slot.and_then(|s| s.startup_gpa),
            snap,
        )
        // `cluster` drops here, cleanly executing `invvpid` + `vmclear` for both VMCSs -> `vmxoff`.
    };

    let encoded_snap = captured_snap.encode();
    let (snap_crc_ok, snap_err) = match VtxSmpSnapshot::decode(&encoded_snap) {
        Ok(decoded) => {
            let mut restored = VtxSmpCoordinator::new(1).unwrap_or_else(|_| {
                VtxSmpCoordinator::new(1).expect("1-vCPU coordinator always valid")
            });
            match restored.restore_snapshot(&decoded) {
                Ok(()) => (decoded == captured_snap, None),
                Err(err) => (false, Some(format!("CRNVTXM1 restore failed: {err:?}"))),
            }
        }
        Err(err) => (false, Some(format!("CRNVTXM1 decode failed: {err:?}"))),
    };

    let ram_bytes = ram.as_mut_slice();
    let read_mb_u64 = |off: usize| -> u64 {
        let base = (VTX_SMP_MAILBOX_GPA as usize) + off;
        u64::from_le_bytes(ram_bytes[base..base + 8].try_into().unwrap_or([0; 8]))
    };
    let bsp_mailbox = read_mb_u64(0x00);
    let ap_echo = read_mb_u64(0x08);
    let ap_reply = read_mb_u64(0x10);
    let bsp_ipi_count = read_mb_u64(0x18);
    let arena_bytes_after = mem::vm_arena_used_bytes();

    let mailbox_ok = bsp_mailbox == VTX_SMP_BSP_MAILBOX_VAL
        && ap_echo == VTX_SMP_BSP_MAILBOX_VAL
        && ap_reply == VTX_SMP_AP_REPLY_VAL
        && t.report_ap_echo == Some(VTX_SMP_BSP_MAILBOX_VAL)
        && t.report_ap_reply == Some(VTX_SMP_AP_REPLY_VAL);
    let smp_ok = bsp_ipi_count == 1
        && t.report_ipi_count == Some(1)
        && bsp_eois >= 1
        && ap_sipi_vec == Some(VTX_SMP_AP_SIPI_VECTOR)
        && ap_startup_gpa == Some(u64::from(VTX_SMP_AP_SIPI_VECTOR) << 12)
        && bsp_halted
        && ap_halted
        && (bsp_vpid == 0 || bsp_vpid != ap_vpid);
    let ok = t.error.is_none() && snap_err.is_none() && snap_crc_ok && mailbox_ok && smp_ok;

    let error: Option<String> = t.error.or(snap_err).or_else(|| {
        (!ok).then(|| {
            format!(
                "SMP probe mismatch: mailbox_ok={mailbox_ok} smp_ok={smp_ok} crc={snap_crc_ok} bsp_halted={bsp_halted} ap_halted={ap_halted} ap_reply={ap_reply:#x} ipis={bsp_ipi_count} eois={bsp_eois}"
            )
        })
    });

    let mut out = serde_json::json!({
        "supported": true,
        "ok": ok,
        "bsp_vpid": bsp_vpid,
        "ap_vpid": ap_vpid,
        "bsp_exits": bsp_exits,
        "ap_exits": ap_exits,
        "vmcs_switches": t.vmcs_switches,
        "intr_exits": t.intr_exits,
        "bsp_mailbox": bsp_mailbox,
        "ap_echo": ap_echo,
        "ap_reply": ap_reply,
        "bsp_ipi_count": bsp_ipi_count,
        "bsp_eois": bsp_eois,
        "ap_sipi_vector": ap_sipi_vec,
        "ap_startup_gpa": ap_startup_gpa,
        "bsp_halted": bsp_halted,
        "ap_halted": ap_halted,
        "smp_snapshot_bytes": encoded_snap.len(),
        "smp_snapshot_crc_ok": snap_crc_ok,
        "arena_bytes_after": arena_bytes_after,
        "vm_error": t.vm_error,
        "error": error,
    })
    .to_string();
    out.push('\n');
    (
        if ok {
            "200 OK"
        } else {
            "500 Internal Server Error"
        },
        out,
    )
}

fn format_smp_probe_err(supported: bool, error: String) -> String {
    let mut out = serde_json::json!({
        "supported": supported,
        "ok": false,
        "bsp_mailbox": 0,
        "ap_echo": 0,
        "ap_reply": 0,
        "bsp_ipi_count": 0,
        "bsp_eois": 0,
        "bsp_halted": false,
        "ap_halted": false,
        "smp_snapshot_crc_ok": false,
        "arena_bytes_after": mem::vm_arena_used_bytes(),
        "error": error,
    })
    .to_string();
    out.push('\n');
    out
}
