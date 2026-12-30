//! Host integration tests for `cranos-x86`: ACPI table parsers (RSDP, XSDT/RSDT, FADT,
//! MCFG, MADT, WDAT, DMAR, IVRS), AMD-Vi & Intel VT-d IOMMU codecs, PCI BAR/cap helpers,
//! x86-64 GDT/TSS/IDT encoders, and CPUID/CR0/CR4 register decoders.

use cranos_x86::acpi::{
    FADT_RESET_REG_SUP, FadtResetReg, FirmwareBootTimes, McfgAllocation, RSDP_SIGNATURE,
    SDT_HEADER_LEN, WdatTable, parse_boot_times, parse_dmar, parse_fadt_dsdt_addr,
    parse_fadt_reset_reg, parse_fpdt, parse_ivrs_first_ivhd,
    parse_madt_bytes, parse_mcfg_segment0, parse_rsdp, parse_rsdt_entries, parse_sdt_header,
    parse_xsdt_entries, verify_acpi_checksum,
};
use cranos_x86::descriptors::{
    GDT_KERNEL_CODE64, GDT_KERNEL_DATA64, GDT_USER_CODE64, GDT_USER_DATA64, KERNEL_CS, KERNEL_DS,
    TSS_SELECTOR, TaskStateSegment, USER_CS, USER_DS, aligned_stack_top, build_standard_gdt,
    encode_tss_descriptor,
};
use cranos_x86::idt::{
    ExceptionFrame, FaultInfo, IDT_GATE_INTERRUPT_DPL0, IDT_GATE_INTERRUPT_DPL3, IdtEntry,
    exception_name,
};
use cranos_x86::iommu::{
    AMD_CMD_COMPL_WAIT, AMD_CMD_INV_DEV_ENTRY, AMD_CMD_INV_IOMMU_PAGES, AMD_RING_BYTES,
    VTD_CCMD_CIRG_GLOBAL, VTD_CCMD_ICC, VTD_IOTLB_DRAIN_READS, VTD_IOTLB_DRAIN_WRITES,
    VTD_IOTLB_IIRG_GLOBAL, VTD_IOTLB_IVT, amd_cmd_tail_next, amd_event_ring_count,
    amd_event_ring_entry_offset, decode_active_bdf, encode_active_bdf, encode_amd_compl_wait,
    encode_amd_dev_table_reg, encode_amd_inv_all_pages, encode_amd_inv_dev_entry,
    encode_amd_ring_base_reg, encode_vtd_global_context_inv, encode_vtd_global_iotlb_inv,
    encode_vtd_rtaddr_legacy, vtd_frcd_is_fault_valid, vtd_frcd_matches_devid,
};
use cranos_x86::pci::{
    PCI_CAP_ID_MSI, PCI_CAP_ID_MSIX, PCI_CAP_ID_PCIE, PciBarKindErr, classify_mmio_bar_lo,
    compute_mmio_bar_size, decode_mmio_bar_base, decode_pci_target_regs, find_cap_in_cfg_header,
    is_upper_half_of_64bit_bar, pci_cfg_word_extract, pci_cfg_word_merge,
    validate_mmio_bar_geometry,
};
use cranos_x86::regs::{
    CR0_EM, CR0_MP, CR0_TS, CR4_OSFXSR, CR4_OSXMMEXCPT, CR4_OSXSAVE, CpuidRaw, XCR0_X87_SSE_AVX,
    decode_cpu_features, enable_simd_cr0, enable_simd_cr4,
};

fn build_acpi_table(sig: &[u8; 4], revision: u8, body: &[u8]) -> Vec<u8> {
    let total = SDT_HEADER_LEN + body.len();
    let mut t = vec![0u8; total];
    t[0..4].copy_from_slice(sig);
    t[4..8].copy_from_slice(&(total as u32).to_le_bytes());
    t[8] = revision;
    t[10..16].copy_from_slice(b"CRANOS");
    t[16..24].copy_from_slice(b"CRANX86 ");
    t[SDT_HEADER_LEN..].copy_from_slice(body);
    let sum: u8 = t.iter().fold(0u8, |a, &b| a.wrapping_add(b));
    t[9] = 0u8.wrapping_sub(sum);
    t
}

#[test]
fn acpi_rsdp_xsdt_rsdt_fadt_mcfg_and_madt_parsing_and_fail_closed() {
    // 1. RSDP v2 + invalid signature rejection.
    let mut rsdp = [0u8; 36];
    rsdp[0..8].copy_from_slice(&RSDP_SIGNATURE);
    rsdp[9..15].copy_from_slice(b"CRANOS");
    rsdp[15] = 2;
    rsdp[16..20].copy_from_slice(&0x1000_0000u32.to_le_bytes());
    rsdp[24..32].copy_from_slice(&0x2000_0000u64.to_le_bytes());
    let parsed_rsdp = parse_rsdp(&rsdp).expect("valid RSDP v2");
    assert_eq!(parsed_rsdp.revision, 2);
    assert_eq!(parsed_rsdp.rsdt_addr, 0x1000_0000);
    assert_eq!(parsed_rsdp.xsdt_addr, 0x2000_0000);
    assert_eq!(parse_rsdp(&rsdp[..12]), None);
    rsdp[0] = b'X';
    assert_eq!(parse_rsdp(&rsdp), None);

    // 2. XSDT & RSDT entry lists (skipping zero entries).
    let mut xsdt_body = Vec::new();
    xsdt_body.extend_from_slice(&0x0000_1111_2222_3333u64.to_le_bytes());
    xsdt_body.extend_from_slice(&0u64.to_le_bytes());
    xsdt_body.extend_from_slice(&0x0000_4444_5555_6666u64.to_le_bytes());
    let xsdt = build_acpi_table(b"XSDT", 1, &xsdt_body);
    assert!(verify_acpi_checksum(&xsdt));
    assert_eq!(
        parse_xsdt_entries(&xsdt, 64),
        vec![0x0000_1111_2222_3333, 0x0000_4444_5555_6666]
    );
    let mut rsdt_body = Vec::new();
    rsdt_body.extend_from_slice(&0x7F00_1000u32.to_le_bytes());
    rsdt_body.extend_from_slice(&0u32.to_le_bytes());
    let rsdt = build_acpi_table(b"RSDT", 1, &rsdt_body);
    assert_eq!(parse_rsdt_entries(&rsdt, 64), vec![0x7F00_1000]);

    // 3. FADT DSDT (X_DSDT preferred) and RESET_REG (I/O + PCI bus 0 + corrupted checksum rejected).
    let mut fadt_body = vec![0u8; 160 - SDT_HEADER_LEN];
    // DSDT at offset 40, X_DSDT at offset 140
    fadt_body[40 - SDT_HEADER_LEN..44 - SDT_HEADER_LEN]
        .copy_from_slice(&0x7E00_0000u32.to_le_bytes());
    fadt_body[140 - SDT_HEADER_LEN..148 - SDT_HEADER_LEN]
        .copy_from_slice(&0x0000_0001_0000_0000u64.to_le_bytes());
    // FLAGS at offset 112: RESET_REG_SUP
    fadt_body[112 - SDT_HEADER_LEN..116 - SDT_HEADER_LEN]
        .copy_from_slice(&FADT_RESET_REG_SUP.to_le_bytes());
    // RESET_REG GAS at offset 116..128 + RESET_VALUE at 128
    fadt_body[116 - SDT_HEADER_LEN] = 1; // System I/O
    fadt_body[117 - SDT_HEADER_LEN] = 8; // bit_width = 8
    fadt_body[118 - SDT_HEADER_LEN] = 0; // bit_offset = 0
    fadt_body[120 - SDT_HEADER_LEN..128 - SDT_HEADER_LEN].copy_from_slice(&0x0CF9u64.to_le_bytes());
    fadt_body[128 - SDT_HEADER_LEN] = 0x06;
    let mut fadt = build_acpi_table(b"FACP", 6, &fadt_body);
    assert_eq!(parse_fadt_dsdt_addr(&fadt), Some(0x0000_0001_0000_0000));
    let reset = parse_fadt_reset_reg(&fadt).expect("FADT RESET_REG");
    assert_eq!(
        reset,
        FadtResetReg {
            space: 1,
            addr: 0x0CF9,
            value: 0x06,
        }
    );
    // Corrupt checksum -> both fail closed.
    fadt[9] ^= 1;
    assert_eq!(parse_fadt_dsdt_addr(&fadt), None);
    assert_eq!(parse_fadt_reset_reg(&fadt), None);

    // PCI bus-0 GAS address decoding
    let pci_reset = FadtResetReg {
        space: 2,
        addr: (0x1Fu64 << 32) | (0x03u64 << 16) | 0x44,
        value: 0x0F,
    };
    assert_eq!(pci_reset.decode_pci_bus0(), (0x1F, 0x03, 0x44));

    // 4. MCFG segment-0 ECAM parsing.
    let mut mcfg_body = vec![0u8; 8 + 16];
    mcfg_body[8..16].copy_from_slice(&0xB000_0000u64.to_le_bytes());
    mcfg_body[16..18].copy_from_slice(&0u16.to_le_bytes());
    mcfg_body[18] = 0;
    mcfg_body[19] = 63;
    let mcfg = build_acpi_table(b"MCFG", 1, &mcfg_body);
    assert_eq!(
        parse_mcfg_segment0(&mcfg),
        Some(McfgAllocation {
            ecam_base: 0xB000_0000,
            segment: 0,
            start_bus: 0,
            end_bus: 63,
        })
    );
    assert_eq!(parse_sdt_header(&mcfg).unwrap().signature, *b"MCFG");

    // 5. MADT with Local APIC, disabled CPU, 64-bit LAPIC override, and x2APIC entries.
    let mut madt_body = Vec::new();
    madt_body.extend_from_slice(&0xFEE0_0000u32.to_le_bytes());
    madt_body.extend_from_slice(&1u32.to_le_bytes()); // PCAT_COMPAT
    // Type 0: enabled APIC 0
    madt_body.extend_from_slice(&[0, 8, 0, 0, 1, 0, 0, 0]);
    // Type 0: disabled APIC 1 (flags = 0 -> skipped)
    madt_body.extend_from_slice(&[0, 8, 1, 1, 0, 0, 0, 0]);
    // Type 0: online-capable APIC 2 (flags = 2 -> included)
    madt_body.extend_from_slice(&[0, 8, 2, 2, 2, 0, 0, 0]);
    // Type 5: 64-bit Local APIC address override
    madt_body.extend_from_slice(&[5, 12, 0, 0]);
    madt_body.extend_from_slice(&0x0000_0000_FED0_1000u64.to_le_bytes());
    // Type 9: x2APIC ID 256 (enabled)
    madt_body.extend_from_slice(&[9, 16, 0, 0]);
    madt_body.extend_from_slice(&256u32.to_le_bytes());
    madt_body.extend_from_slice(&1u32.to_le_bytes());
    madt_body.extend_from_slice(&0u32.to_le_bytes());
    let madt = build_acpi_table(b"APIC", 4, &madt_body);
    let parsed_madt = parse_madt_bytes(&madt).expect("valid MADT");
    assert_eq!(parsed_madt.lapic_addr, 0xFED0_1000);
    assert_eq!(parsed_madt.apic_ids, vec![0, 2, 256]);
}

#[test]
fn firmware_boot_times_come_from_the_basic_record_only() {
    let record = |kind: u16, body: &[u8]| {
        let mut out = kind.to_le_bytes().to_vec();
        out.extend([body.len() as u8 + 4, 1]);
        out.extend(body);
        out
    };
    // Another record comes first. The table of the resume from sleep has the kind 1.
    let pointer = |address: u64| [&[0; 4][..], &address.to_le_bytes()].concat();
    let table = |address| {
        let records = [record(1, &pointer(7)), record(0, &pointer(address))].concat();
        build_acpi_table(b"FPDT", 1, &records)
    };
    assert_eq!(parse_fpdt(&table(0x7a00_1000)), Some(0x7a00_1000));
    assert_eq!(parse_fpdt(&table(0)), None);
    assert_eq!(parse_fpdt(&build_acpi_table(b"FPDT", 1, &record(1, &pointer(7)))), None);
    assert_eq!(parse_fpdt(&build_acpi_table(b"FPDT", 1, &[0, 0, 0, 0])), None);

    let times = |values: [u64; 5]| {
        let mut body = vec![0; 4];
        values.iter().for_each(|v| body.extend(v.to_le_bytes()));
        let records = [record(0x1010, &[0; 9]), record(2, &body)].concat();
        let mut out = b"FBPT".to_vec();
        out.extend((records.len() as u32 + 8).to_le_bytes());
        out.extend(records);
        out
    };
    let good = times([1, 17_133_437_970, 17_485_676_770, 3, 4]);
    let expected = FirmwareBootTimes { load: 17_133_437_970, start: 17_485_676_770 };
    assert_eq!(parse_boot_times(&good), Some(expected));
    // The kernel reads more bytes than the table has.
    assert_eq!(parse_boot_times(&[&good[..], &[0xff; 99]].concat()), Some(expected));
    for end in 0..good.len() {
        assert_eq!(parse_boot_times(&good[..end]), None, "cut after {end} bytes");
    }
    assert_eq!(parse_boot_times(&times([1, 0, 0, 0, 0])), None);
    assert_eq!(parse_boot_times(&times([1, 9, 8, 0, 0])), None);
    assert_eq!(parse_boot_times(&[0xff; 256]), None);
}

#[test]
fn acpi_dmar_ivrs_wdat_and_iommu_codecs() {
    // 1. Intel VT-d DMAR table parse with one INCLUDE_PCI_ALL DRHD.
    let mut dmar_body = Vec::new();
    dmar_body.push(38); // host_addr_width = 39 bits (38 + 1)
    dmar_body.push(0); // flags
    dmar_body.extend_from_slice(&[0u8; 10]); // reserved
    // DRHD remapping struct (type=0, len=16, flags=1 INCLUDE_PCI_ALL, seg=0, reg_base=0xFED9_0000)
    dmar_body.extend_from_slice(&0u16.to_le_bytes());
    dmar_body.extend_from_slice(&16u16.to_le_bytes());
    dmar_body.push(1);
    dmar_body.push(0);
    dmar_body.extend_from_slice(&0u16.to_le_bytes());
    dmar_body.extend_from_slice(&0xFED9_0000u64.to_le_bytes());
    let dmar = build_acpi_table(b"DMAR", 1, &dmar_body);
    let parsed_dmar = parse_dmar(&dmar).expect("valid DMAR");
    assert_eq!(parsed_dmar.host_addr_width, 39);
    assert_eq!(parsed_dmar.drhds.len(), 1);
    assert_eq!(parsed_dmar.drhds[0].register_base, 0xFED9_0000);
    assert!(parsed_dmar.drhds[0].include_pci_all);

    // 2. AMD-Vi IVRS first IVHD parse (type 0x10).
    let mut ivrs_body = Vec::new();
    // IVinfo (bits 21:15 = va_size 48, bits 14:8 = pa_size 48, bit 0 = EFRSup)
    let ivinfo: u32 = (48 << 15) | (48 << 8) | 1;
    ivrs_body.extend_from_slice(&ivinfo.to_le_bytes());
    ivrs_body.extend_from_slice(&0u64.to_le_bytes());
    // IVHD block (type 0x10, flags 0, length 24, devid 0x0002, cap_off 0x40, mmio 0xFED8_0000)
    ivrs_body.push(0x10);
    ivrs_body.push(0);
    ivrs_body.extend_from_slice(&24u16.to_le_bytes());
    ivrs_body.extend_from_slice(&0x0002u16.to_le_bytes());
    ivrs_body.extend_from_slice(&0x0040u16.to_le_bytes());
    ivrs_body.extend_from_slice(&0xFED8_0000u64.to_le_bytes());
    ivrs_body.extend_from_slice(&0u16.to_le_bytes()); // seg
    ivrs_body.extend_from_slice(&0u16.to_le_bytes()); // iommu_info
    ivrs_body.extend_from_slice(&0u32.to_le_bytes()); // feature_reporting
    let ivrs = build_acpi_table(b"IVRS", 2, &ivrs_body);
    let ivhd = parse_ivrs_first_ivhd(&ivrs).expect("valid IVRS IVHD");
    assert_eq!(ivhd.mmio_base, 0xFED8_0000);
    assert_eq!(ivhd.cap_off, 0x40);
    assert_eq!(ivhd.iommu_bdf, (0, 0, 2));
    assert!(ivhd.efr_supported);

    // 3. WDAT table rejection of malformed/truncated buffers.
    assert!(WdatTable::parse(&[0u8; 32]).is_none());

    // 4. AMD-Vi command ring & event ring codecs.
    assert_eq!(encode_amd_dev_table_reg(0x0020_0000), 0x0020_0000 | 0x1FF);
    assert_eq!(
        encode_amd_ring_base_reg(0x0040_0000),
        0x0040_0000 | (0x9u64 << 56)
    );
    let inv_dev = encode_amd_inv_dev_entry(0x0108);
    assert_eq!(inv_dev[0], 0x0108);
    assert_eq!(inv_dev[1] >> 28, AMD_CMD_INV_DEV_ENTRY);

    let inv_pg = encode_amd_inv_all_pages(2);
    assert_eq!(inv_pg[1] >> 28, AMD_CMD_INV_IOMMU_PAGES);
    assert_eq!(inv_pg[1] & 0xFFFF, 2);

    let wait = encode_amd_compl_wait(0x0000_0001_0000_2000, 0xDEAD_BEEF_CAFE_BABE);
    assert_eq!(wait[0], 0x0000_2001);
    assert_eq!(wait[1], (AMD_CMD_COMPL_WAIT << 28) | 1);
    assert_eq!(wait[2], 0xCAFE_BABE);
    assert_eq!(wait[3], 0xDEAD_BEEF);

    assert_eq!(amd_cmd_tail_next((AMD_RING_BYTES as u32) - 16), 0);
    assert_eq!(amd_event_ring_count(0x1FF0, 0x0010), 2);
    assert_eq!(amd_event_ring_entry_offset(0x1FF0, 1), 0x0000);

    // 5. Intel VT-d command / fault / active-BDF codecs.
    assert_eq!(
        encode_vtd_global_iotlb_inv(true, true),
        VTD_IOTLB_IVT | VTD_IOTLB_IIRG_GLOBAL | VTD_IOTLB_DRAIN_WRITES | VTD_IOTLB_DRAIN_READS
    );
    assert_eq!(
        encode_vtd_global_context_inv(),
        VTD_CCMD_ICC | VTD_CCMD_CIRG_GLOBAL
    );
    assert_eq!(encode_vtd_rtaddr_legacy(0x1234_5FFF), 0x1234_5000);
    let frcd = [0, 0, 0x0000_0308, (1u32 << 31) | 0x05];
    assert!(vtd_frcd_is_fault_valid(frcd));
    assert!(vtd_frcd_matches_devid(frcd, 0x0308));
    assert!(!vtd_frcd_matches_devid([0, 0, 0x0308, 1u32 << 31], 0x0308));
    assert!(!vtd_frcd_matches_devid([0, 0, 0x0308, 0], 0x0308));

    let tag = encode_active_bdf((3u16 << 8) | (5u16 << 3) | 2);
    assert_eq!(decode_active_bdf(tag), Some((3, 5, 2)));
    assert_eq!(decode_active_bdf(0), None);
}

#[test]
fn pci_bar_sizing_cap_walk_and_x86_descriptor_idt_reg_codecs() {
    // 1. PCI BAR classification, 64-bit upper-half detection, size math, and geometry validation.
    assert_eq!(classify_mmio_bar_lo(0, 0xFE00_0000), Ok(false));
    assert_eq!(classify_mmio_bar_lo(0, 0xFE00_0004), Ok(true));
    assert_eq!(
        classify_mmio_bar_lo(0, 0x0000_C001),
        Err(PciBarKindErr::IoSpace)
    );
    assert_eq!(
        classify_mmio_bar_lo(5, 0xFE00_0004),
        Err(PciBarKindErr::WideOutOfRange)
    );
    assert_eq!(
        classify_mmio_bar_lo(0, 0xFE00_0006),
        Err(PciBarKindErr::UnsupportedType(3))
    );
    assert!(is_upper_half_of_64bit_bar(&[0xFE00_0004]));
    assert!(!is_upper_half_of_64bit_bar(&[0xFE00_0004, 0x0000_0001]));

    let base64 = decode_mmio_bar_base(0xFE00_0004, 0x0000_0010, true);
    assert_eq!(base64, 0x0000_0010_FE00_0000);
    let size64 = compute_mmio_bar_size(true, 0xFFE0_0004, 0xFFFF_FFFF).unwrap();
    assert_eq!(size64, 2 * 1024 * 1024);
    assert!(validate_mmio_bar_geometry(base64, size64));
    assert!(!validate_mmio_bar_geometry(base64 + 4096, size64)); // misaligned
    assert_eq!(compute_mmio_bar_size(false, 0xFFFF_F000, 0), Some(4096));
    assert_eq!(compute_mmio_bar_size(false, 0x0000_0000, 0), None);

    // Word merge/extract & PCI cap walk inside 256-byte header.
    let dword = pci_cfg_word_merge(0x1234_5678, 0x06, 0xABCD);
    assert_eq!(dword, 0xABCD_5678);
    assert_eq!(pci_cfg_word_extract(dword, 0x06), 0xABCD);
    assert_eq!(pci_cfg_word_extract(dword, 0x04), 0x5678);

    let mut cfg = [0u8; 256];
    cfg[0x06] = 1 << 4; // Status.CapList = 1
    cfg[0x34] = 0x50;
    cfg[0x50] = PCI_CAP_ID_MSI;
    cfg[0x51] = 0x70;
    cfg[0x70] = PCI_CAP_ID_PCIE;
    cfg[0x71] = 0x90;
    cfg[0x90] = PCI_CAP_ID_MSIX;
    cfg[0x91] = 0x00;
    assert_eq!(find_cap_in_cfg_header(&cfg, PCI_CAP_ID_MSI), Some(0x50));
    assert_eq!(find_cap_in_cfg_header(&cfg, PCI_CAP_ID_PCIE), Some(0x70));
    assert_eq!(find_cap_in_cfg_header(&cfg, PCI_CAP_ID_MSIX), Some(0x90));
    assert_eq!(find_cap_in_cfg_header(&cfg, 0x01), None);

    let target = decode_pci_target_regs(1, 0, 0, 0x11E8_1234, 0x00FF_0000, true).unwrap();
    assert_eq!(
        (target.vendor, target.device, target.class_code),
        (0x1234, 0x11E8, 0x00)
    );
    assert!(decode_pci_target_regs(0, 0, 0, 0xFFFF_FFFF, 0, false).is_none());

    // 2. GDT / TSS descriptor encoding & stack alignment.
    assert_eq!(core::mem::size_of::<TaskStateSegment>(), 104);
    assert_eq!(
        (KERNEL_CS, KERNEL_DS, TSS_SELECTOR, USER_DS, USER_CS),
        (0x08, 0x10, 0x18, 0x2B, 0x33)
    );
    let tss_addr = 0xFFFF_8000_1234_5678u64;
    let gdt = build_standard_gdt(tss_addr);
    assert_eq!(gdt[0], 0);
    assert_eq!(gdt[1], GDT_KERNEL_CODE64);
    assert_eq!(gdt[2], GDT_KERNEL_DATA64);
    assert_eq!((gdt[3], gdt[4]), encode_tss_descriptor(tss_addr, 103));
    assert_eq!(gdt[5], GDT_USER_DATA64);
    assert_eq!(gdt[6], GDT_USER_CODE64);
    assert_eq!(aligned_stack_top(0x1005, 32 * 1024), 0x9000);

    // 3. IDT gate round-trip & FaultInfo formatting.
    let handler = 0xFFFF_FFFF_8012_3456u64;
    let k_gate = IdtEntry::interrupt_gate(KERNEL_CS, handler, 1);
    assert_eq!(k_gate.handler_addr(), handler);
    assert_eq!(k_gate.type_attr, IDT_GATE_INTERRUPT_DPL0);
    let u_gate = IdtEntry::user_interrupt_gate(KERNEL_CS, handler, 0);
    assert_eq!(u_gate.handler_addr(), handler);
    assert_eq!(u_gate.type_attr, IDT_GATE_INTERRUPT_DPL3);
    assert_eq!(core::mem::size_of::<ExceptionFrame>(), 22 * 8);
    assert_eq!(exception_name(14), "#PF Page Fault");
    let fault = FaultInfo {
        vector: 13,
        error_code: 0x18,
        rip: 0x401000,
        ..Default::default()
    };
    assert_eq!(fault.vector_name(), "#GP General Protection Fault");
    assert!(fault.format_short().contains("#GP"));

    // 4. CPUID / CR0 / CR4 register decoders.
    let mut brand_bytes = [0u8; 48];
    brand_bytes[..18].copy_from_slice(b"CranOS Virtual CPU");
    let mk = |off: usize| CpuidRaw {
        eax: u32::from_le_bytes(brand_bytes[off..off + 4].try_into().unwrap()),
        ebx: u32::from_le_bytes(brand_bytes[off + 4..off + 8].try_into().unwrap()),
        ecx: u32::from_le_bytes(brand_bytes[off + 8..off + 12].try_into().unwrap()),
        edx: u32::from_le_bytes(brand_bytes[off + 12..off + 16].try_into().unwrap()),
    };
    let leaf1 = CpuidRaw {
        eax: 0,
        ebx: 0,
        ecx: (1 << 27) | (1 << 12) | (1 << 29),
        edx: 1 << 16,
    };
    let leaf7_0 = CpuidRaw {
        ebx: 1 << 5,
        ..Default::default()
    };
    let leaf7_1 = CpuidRaw {
        eax: 1 << 4,
        ..Default::default()
    };
    let feats = decode_cpu_features(
        leaf1,
        leaf7_0,
        leaf7_1,
        Some([mk(0), mk(16), mk(32)]),
        Some(XCR0_X87_SSE_AVX),
    );
    assert_eq!(feats.brand_str(), "CranOS Virtual CPU");
    assert!(feats.avx2 && feats.fma && feats.f16c && feats.avx_vnni && feats.pat);

    // Without XCR0 AVX bit, AVX2/FMA/F16C/VNNI all report false while PAT stays true.
    let no_avx = decode_cpu_features(leaf1, leaf7_0, leaf7_1, None, Some(0x1));
    assert!(!no_avx.avx2 && !no_avx.fma && !no_avx.f16c && !no_avx.avx_vnni && no_avx.pat);

    let cr0 = enable_simd_cr0(CR0_EM | CR0_TS);
    assert_eq!(cr0, CR0_MP);
    assert_eq!(
        enable_simd_cr4(0, true),
        CR4_OSFXSR | CR4_OSXMMEXCPT | CR4_OSXSAVE
    );
    assert_eq!(enable_simd_cr4(0, false), CR4_OSFXSR | CR4_OSXMMEXCPT);
}
