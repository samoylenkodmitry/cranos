use alloc::string::String;
use core::arch::x86_64::{__cpuid, __cpuid_count};

use cranos_runtime::stbridge_vfs_iommu_hotpath::{
    McaBankSample, push_mca_bank_line, push_mca_footer, write_mca_header_into,
};

use crate::ring0;

fn is_amd_cpu() -> bool {
    let leaf0 = __cpuid(0);
    let mut vendor = [0u8; 12];
    vendor[0..4].copy_from_slice(&leaf0.ebx.to_le_bytes());
    vendor[4..8].copy_from_slice(&leaf0.edx.to_le_bytes());
    vendor[8..12].copy_from_slice(&leaf0.ecx.to_le_bytes());
    &vendor == b"AuthenticAMD"
}

/// Reads CPU Machine Check Architecture (MCA / AMD SMCA) MSR banks with fault trapping.
/// Returns `(formatted_report, valid_fault_banks, uncorrected_banks)`.
pub fn mca_report() -> (String, usize, usize) {
    let leaf1 = __cpuid(1);
    let has_mce = (leaf1.edx & (1 << 7)) != 0;
    let has_mca = (leaf1.edx & (1 << 14)) != 0;
    if !has_mce || !has_mca {
        return (String::from("MCA: not supported by CPU"), 0, 0);
    }

    let Ok(mcg_cap) = ring0::safe_rdmsr(0x179) else {
        return (String::from("MCA: IA32_MCG_CAP unreadable"), 0, 0);
    };
    let mcg_status = ring0::safe_rdmsr(0x17A).unwrap_or(0);
    let bank_count = ((mcg_cap & 0xFF) as usize).min(32);

    let amd = is_amd_cpu();
    let has_smca = amd && {
        let ext_max = __cpuid(0x8000_0000).eax;
        ext_max >= 0x8000_0007 && (__cpuid_count(0x8000_0007, 0).ebx & 1) != 0
    };

    let mut out = String::with_capacity(512);
    let arch_label = if has_smca {
        "AMD SMCA"
    } else if amd {
        "AMD MCA"
    } else {
        "Intel/x86 MCA"
    };
    write_mca_header_into(bank_count, arch_label, mcg_cap, mcg_status, &mut out);
    let mut valid_cnt = 0usize;
    let mut uc_cnt = 0usize;
    let mut active_lines = 0usize;

    for bank in 0..bank_count {
        let (st_msr, addr_msr, misc_msr) = if has_smca {
            let base = 0xC000_2000u32 + (bank as u32) * 0x10;
            (base + 1, base + 2, base + 3)
        } else {
            let base = 0x0400u32 + (bank as u32) * 4;
            (base + 1, base + 2, base + 3)
        };
        let Ok(st) = ring0::safe_rdmsr(st_msr) else {
            continue;
        };
        let valid = (st & (1u64 << 63)) != 0;
        if !valid {
            continue;
        }
        valid_cnt += 1;
        let uc = (st & (1u64 << 61)) != 0;
        let miscv = (st & (1u64 << 59)) != 0;
        let addrv = (st & (1u64 << 58)) != 0;
        if uc {
            uc_cnt += 1;
        }
        let addr_val = if addrv {
            ring0::safe_rdmsr(addr_msr).unwrap_or(0)
        } else {
            0
        };
        let misc_val = if miscv {
            ring0::safe_rdmsr(misc_msr).unwrap_or(0)
        } else {
            0
        };
        push_mca_bank_line(
            McaBankSample {
                bank,
                status: st,
                addr: addr_val,
                misc: misc_val,
            },
            &mut out,
        );
        active_lines += 1;
    }

    push_mca_footer(active_lines, valid_cnt, uc_cnt, &mut out);
    (out, valid_cnt, uc_cnt)
}
