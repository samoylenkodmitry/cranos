//! Pure Intel MultiProcessor Specification 1.4 (`_MP_` + `PCMP`) table builder
//! for multi-vCPU AMD `SVM` Linux micro-VMs.
//!
//! Linux's `default_find_smp_config()` scans `0x000F_0000..0x0010_0000` (BIOS ROM
//! area, outside usable E820 RAM) even when booted with `acpi=off noapic`, allowing
//! clean multi-vCPU bringup without ACPI AML or an IO-APIC.

use alloc::vec::Vec;

/// Guest physical address of the 16-byte `_MP_` floating pointer structure.
pub const MP_FP_GPA: u64 = 0x000F_0000;
/// Guest physical address of the `PCMP` configuration table header + entries.
pub const MP_CFG_GPA: u64 = 0x000F_0100;
/// Default guest Local APIC physical base advertised in the MP table.
pub const GUEST_LAPIC_BASE: u32 = 0xFEE0_0000;
/// Maximum vCPUs supported per SMP micro-VM.
pub const MAX_VM_VCPUS: usize = 8;
/// Maximum vCPUs reserved for the shared GPU-service micro-VM (`cranos_gpu_service` +
/// per-client `virglrenderer` + `cranos_nvenc_worker` running in parallel without preemption).
pub const GPU_SERVICE_MAX_VCPUS: usize = 3;

/// Chooses the dedicated physical AP count for the shared GPU-service micro-VM so high-core
/// systems give Venus renderers, NVENC, and the supervisor parallel cores while preserving
/// ample AP capacity for concurrent multi-vCPU app guests (e.g. 6–8 vCPU VR games).
pub const fn gpu_service_vcpu_count(available_aps: usize) -> usize {
    if available_aps >= 10 {
        GPU_SERVICE_MAX_VCPUS
    } else if available_aps >= 4 {
        2
    } else {
        1
    }
}

/// Clamps a requested guest vCPU count against the host's available physical APs.
/// Always leaves at least 1 core (BSP) for CranOS desktop/network/storage.
pub fn clamp_vcpu_count(requested: usize, available_aps: usize) -> usize {
    if requested <= 1 || available_aps == 0 {
        return 1;
    }
    requested.min(MAX_VM_VCPUS).min(available_aps).max(1)
}

/// Encoded Intel MP 1.4 tables ready to copy to [`MP_FP_GPA`] and [`MP_CFG_GPA`].
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct MpTables {
    pub floating_pointer: [u8; 16],
    pub config_table: Vec<u8>,
}

fn checksum_byte(bytes: &[u8]) -> u8 {
    let sum = bytes.iter().fold(0u8, |acc, &b| acc.wrapping_add(b));
    0u8.wrapping_sub(sum)
}

/// Builds an Intel MP 1.4 floating pointer + `PCMP` configuration table advertising
/// `vcpu_count` (`1..=MAX_VM_VCPUS`) processors with APIC IDs `0..vcpu_count`.
pub fn build_mp_tables(
    vcpu_count: usize,
    cpu_signature: u32,
    cpu_features: u32,
) -> Result<MpTables, &'static str> {
    if vcpu_count == 0 || vcpu_count > MAX_VM_VCPUS {
        return Err("invalid MP table vCPU count");
    }

    // PCMP header (44 B) + N processor entries (20 B each) + 1 ISA bus entry (8 B).
    let entry_count = (vcpu_count + 1) as u16;
    let total_len = 44 + vcpu_count * 20 + 8;
    let mut cfg = Vec::with_capacity(total_len);

    cfg.extend_from_slice(b"PCMP");
    cfg.extend_from_slice(&(total_len as u16).to_le_bytes());
    cfg.push(4); // Spec rev 1.4
    cfg.push(0); // Checksum placeholder (byte 7)
    cfg.extend_from_slice(b"CRANOS  "); // OEM ID (8 bytes)
    cfg.extend_from_slice(b"AMD-SVM-SMP "); // Product ID (12 bytes)
    cfg.extend_from_slice(&0u32.to_le_bytes()); // OEM table pointer
    cfg.extend_from_slice(&0u16.to_le_bytes()); // OEM table size
    cfg.extend_from_slice(&entry_count.to_le_bytes());
    cfg.extend_from_slice(&GUEST_LAPIC_BASE.to_le_bytes());
    cfg.extend_from_slice(&0u16.to_le_bytes()); // Extended table length
    cfg.push(0); // Extended table checksum
    cfg.push(0); // Reserved
    debug_assert_eq!(cfg.len(), 44);

    for vcpu in 0..vcpu_count {
        cfg.push(0); // Entry type 0 = Processor
        cfg.push(vcpu as u8); // Local APIC ID
        cfg.push(0x14); // Local APIC version (integrated xAPIC)
        let flags = 0x01 | if vcpu == 0 { 0x02 } else { 0 }; // EN | (BP for vCPU 0)
        cfg.push(flags);
        cfg.extend_from_slice(&cpu_signature.to_le_bytes());
        cfg.extend_from_slice(&cpu_features.to_le_bytes());
        cfg.extend_from_slice(&[0u8; 8]); // Reserved
    }

    // Entry type 1 = Bus (ID 0, "ISA   ").
    cfg.push(1);
    cfg.push(0);
    cfg.extend_from_slice(b"ISA   ");

    debug_assert_eq!(cfg.len(), total_len);
    cfg[7] = checksum_byte(&cfg);

    let mut fp = [0u8; 16];
    fp[0..4].copy_from_slice(b"_MP_");
    fp[4..8].copy_from_slice(&(MP_CFG_GPA as u32).to_le_bytes());
    fp[8] = 1; // Length in 16-byte paragraphs
    fp[9] = 4; // Spec rev 1.4
    fp[10] = 0; // Checksum placeholder
    // Feature bytes 11..16 = 0: MP config table present, PIC / Virtual Wire mode.
    fp[10] = checksum_byte(&fp);

    Ok(MpTables {
        floating_pointer: fp,
        config_table: cfg,
    })
}
