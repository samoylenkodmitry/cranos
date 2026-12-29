use crate::ring0;
use alloc::format;
use alloc::string::String;
use cranos_runtime::npt_plan::PAGE_4K;
use cranos_runtime::vtx_ept::VtxLinuxBootPlan;
use cranos_runtime::vtx_pci_smp_linux::{VTX_PCIE_ECAM_BASE, VtxAcpiTables};

use super::SparseVmFramesGuard;

pub(in crate::vtx) fn populate_linux_plan_into_sparse(
    plan: &VtxLinuxBootPlan,
    bzimage: &[u8],
    initrd: &[u8],
    cmdline: &str,
    sparse: &SparseVmFramesGuard,
    vcpu_count: usize,
) -> Result<(), String> {
    let write_u64 = |gpa: u64, val: u64| sparse.write_gpa(gpa, &val.to_le_bytes());
    let write_u32 = |gpa: u64, val: u32| sparse.write_gpa(gpa, &val.to_le_bytes());
    let write_u16 = |gpa: u64, val: u16| sparse.write_gpa(gpa, &val.to_le_bytes());

    // 4-level guest identity page tables mapping [0, 4 GiB) via 2 MiB leaf PDEs.
    write_u64(plan.pml4_gpa, plan.pdpt_gpa | 0x3);
    for gib in 0u64..4 {
        let pd_gpa = plan.pd_base_gpa + gib * PAGE_4K;
        write_u64(plan.pdpt_gpa + gib * 8, pd_gpa | 0x3);
        for pde_idx in 0u64..512 {
            let phys = (gib << 30) | (pde_idx << 21);
            write_u64(pd_gpa + pde_idx * 8, phys | 0x83);
        }
    }

    // 64-bit guest GDT: Null, Code64 (0x08), Data64 (0x10), Busy TSS (0x18..0x20).
    let tss_limit = 0x67u64;
    let tss_low = (tss_limit & 0xFFFF)
        | ((plan.tss_gpa & 0x00FF_FFFF) << 16)
        | (0x8Bu64 << 40)
        | (((tss_limit >> 16) & 0xF) << 48)
        | (((plan.tss_gpa >> 24) & 0xFF) << 56);
    let tss_high = plan.tss_gpa >> 32;
    write_u64(plan.gdt_gpa, 0);
    write_u64(plan.gdt_gpa + 8, 0x00AF_9B00_0000_FFFF);
    write_u64(plan.gdt_gpa + 16, 0x00CF_9300_0000_FFFF);
    write_u64(plan.gdt_gpa + 24, tss_low);
    write_u64(plan.gdt_gpa + 32, tss_high);
    write_u16(plan.tss_gpa + 102, 0x0068);

    // Linux `boot_params` zero-page.
    let bp = plan.boot_params_gpa;
    sparse.write_gpa(bp + 0x1F1, &bzimage[0x1F1..plan.hdr_copy_end]);
    sparse.write_gpa(bp + 0x210, &[0xFF]);
    let mut lf = [0u8; 1];
    sparse.read_gpa(bp + 0x211, &mut lf);
    sparse.write_gpa(bp + 0x211, &[lf[0] | 0x80]);
    write_u16(bp + 0x224, 0xFE00);
    write_u32(bp + 0x228, plan.cmdline_gpa as u32);
    sparse.write_gpa(bp + 0x1E8, &[plan.e820.len() as u8]);
    for (i, entry) in plan.e820.iter().enumerate() {
        let off = bp + 0x2D0 + (i as u64) * 20;
        write_u64(off, entry.addr);
        write_u64(off + 8, entry.size);
        write_u32(off + 16, entry.kind);
    }

    // Command line, kernel payload, initrd.
    sparse.write_gpa(plan.cmdline_gpa, cmdline.as_bytes());
    sparse.write_gpa(plan.cmdline_gpa + cmdline.len() as u64, &[0]);
    if !sparse.write_gpa(
        plan.kernel_load_gpa,
        &bzimage[plan.payload_offset..plan.payload_offset + plan.payload_len],
    ) {
        return Err(String::from("failed writing Linux payload to sparse RAM"));
    }
    if let Some(initrd_gpa) = plan.initrd_gpa {
        if !sparse.write_gpa(initrd_gpa, initrd) {
            return Err(String::from("failed writing initrd to sparse RAM"));
        }
        write_u32(bp + 0x218, initrd_gpa as u32);
        write_u32(bp + 0x21C, initrd.len() as u32);
        write_u32(bp + 0x0C0, (initrd_gpa >> 32) as u32);
        write_u32(bp + 0x0C4, (initrd.len() as u64 >> 32) as u32);
    }

    // Place Intel MP 1.4 tables at 0x000F_0000 so Linux CONFIG_X86_MPPARSE discovers all vCPUs!
    let leaf1 = ring0::cpuid_read(1, 0);
    let mp = cranos_runtime::mp_table::build_mp_tables(vcpu_count, leaf1.0, leaf1.3 | (1 << 9))
        .map_err(|err| format!("build_mp_tables failed: {err}"))?;
    sparse.write_gpa(cranos_runtime::mp_table::MP_FP_GPA, &mp.floating_pointer);
    sparse.write_gpa(cranos_runtime::mp_table::MP_CFG_GPA, &mp.config_table);

    // Place ACPI 2.0 RSDP/XSDT/FADT/MADT/MCFG at 0x000E_0000 for UEFI/PCIe readiness!
    let acpi = VtxAcpiTables::build(vcpu_count as u8, VTX_PCIE_ECAM_BASE)
        .ok_or_else(|| String::from("VtxAcpiTables::build failed"))?;
    if !acpi.write_to_guest(|gpa, src| sparse.write_gpa(gpa, src)) {
        return Err(String::from("failed writing ACPI 2.0 tables to sparse RAM"));
    }
    Ok(())
}
