use cranos_runtime::pci_passthrough::AccessWidth;
use cranos_runtime::uefi_mmio::{
    MAX_REP_MMIO_CHUNK, UefiMmioBus, UefiMmioContext, UefiMmioOp, emulate_uefi_mmio,
};
use cranos_runtime::virtual_xhci::VirtualXhci;

struct MockMmioBus {
    ram: Vec<u8>,
    mmio_base: u64,
    mmio_regs: Vec<u8>,
    mmio_ops: Vec<UefiMmioOp>,
    page_map: Vec<(u64, u64)>,
    unmapped_va_pages: Vec<u64>,
}

impl MockMmioBus {
    fn new(mmio_base: u64, mmio_size: usize, ram_size: usize) -> Self {
        Self {
            ram: vec![0u8; ram_size],
            mmio_base,
            mmio_regs: vec![0u8; mmio_size],
            mmio_ops: Vec::new(),
            page_map: Vec::new(),
            unmapped_va_pages: Vec::new(),
        }
    }

    fn map_page(&mut self, va_page: u64, pa_page: u64) {
        self.page_map.push((va_page & !0xFFF, pa_page & !0xFFF));
    }

    fn unmap_page(&mut self, va_page: u64) {
        self.unmapped_va_pages.push(va_page & !0xFFF);
    }

    fn read_ram_bytes(&self, pa: u64, len: usize) -> &[u8] {
        &self.ram[pa as usize..pa as usize + len]
    }
}

impl UefiMmioBus for MockMmioBus {
    fn mmio(&mut self, op: UefiMmioOp) -> Option<u64> {
        self.mmio_ops.push(op);
        match op {
            UefiMmioOp::Read(gpa, width) => {
                let off = gpa.checked_sub(self.mmio_base)? as usize;
                let n = match width {
                    AccessWidth::Byte => 1,
                    AccessWidth::Word => 2,
                    AccessWidth::Dword => 4,
                };
                if off + n > self.mmio_regs.len() {
                    return None;
                }
                let mut raw = [0u8; 8];
                raw[..n].copy_from_slice(&self.mmio_regs[off..off + n]);
                Some(u64::from_le_bytes(raw))
            }
            UefiMmioOp::Read64(gpa) => {
                let off = gpa.checked_sub(self.mmio_base)? as usize;
                if off + 8 > self.mmio_regs.len() {
                    return None;
                }
                let mut raw = [0u8; 8];
                raw.copy_from_slice(&self.mmio_regs[off..off + 8]);
                Some(u64::from_le_bytes(raw))
            }
            UefiMmioOp::Write(gpa, width, val) => {
                let off = gpa.checked_sub(self.mmio_base)? as usize;
                let n = match width {
                    AccessWidth::Byte => 1,
                    AccessWidth::Word => 2,
                    AccessWidth::Dword => 4,
                };
                if off + n > self.mmio_regs.len() {
                    return None;
                }
                let raw = val.to_le_bytes();
                self.mmio_regs[off..off + n].copy_from_slice(&raw[..n]);
                Some(0)
            }
            UefiMmioOp::Write64(gpa, val) => {
                let off = gpa.checked_sub(self.mmio_base)? as usize;
                if off + 8 > self.mmio_regs.len() {
                    return None;
                }
                self.mmio_regs[off..off + 8].copy_from_slice(&val.to_le_bytes());
                Some(0)
            }
        }
    }

    fn translate_gva(&self, gva: u64) -> Option<u64> {
        let page = gva & !0xFFF;
        if self.unmapped_va_pages.contains(&page) {
            return None;
        }
        let off = gva & 0xFFF;
        for &(vp, pp) in &self.page_map {
            if vp == page {
                return Some(pp | off);
            }
        }
        Some(gva)
    }

    fn read_ram_linear(&mut self, gva: u64, dst: &mut [u8]) -> bool {
        let mut off = 0usize;
        while off < dst.len() {
            let cur_va = gva.wrapping_add(off as u64);
            let chunk = (4096 - ((cur_va as usize) & 0xFFF)).min(dst.len() - off);
            let Some(pa) = self.translate_gva(cur_va) else {
                return false;
            };
            let s = pa as usize;
            if s.checked_add(chunk).is_none_or(|e| e > self.ram.len()) {
                return false;
            }
            dst[off..off + chunk].copy_from_slice(&self.ram[s..s + chunk]);
            off += chunk;
        }
        true
    }

    fn can_write_ram_linear(&self, gva: u64, len: usize) -> bool {
        let mut off = 0usize;
        while off < len {
            let cur_va = gva.wrapping_add(off as u64);
            let chunk = (4096 - ((cur_va as usize) & 0xFFF)).min(len - off);
            let Some(pa) = self.translate_gva(cur_va) else {
                return false;
            };
            let s = pa as usize;
            if s.checked_add(chunk).is_none_or(|e| e > self.ram.len()) {
                return false;
            }
            off += chunk;
        }
        true
    }

    fn write_ram_linear(&mut self, gva: u64, src: &[u8]) -> bool {
        if !self.can_write_ram_linear(gva, src.len()) {
            return false;
        }
        let mut off = 0usize;
        while off < src.len() {
            let cur_va = gva.wrapping_add(off as u64);
            let chunk = (4096 - ((cur_va as usize) & 0xFFF)).min(src.len() - off);
            let Some(pa) = self.translate_gva(cur_va) else {
                return false;
            };
            let s = pa as usize;
            self.ram[s..s + chunk].copy_from_slice(&src[off..off + chunk]);
            off += chunk;
        }
        true
    }
}

fn pad15(bytes: &[u8]) -> [u8; 15] {
    let mut out = [0u8; 15];
    out[..bytes.len()].copy_from_slice(bytes);
    out
}

#[test]
fn rep_movsd_reads_xhci_xecp_capabilities_into_discontiguous_ram_pages() {
    // Exact instruction Windows 11 `USBXHCI.SYS` executed on bare-metal hardware:
    // `f3 a5 48 8b` (`REP MOVSD`) at `GPA = 0x7_FFFF_8020` (xHCI BAR0 `0x7_FFFF_8000` + `0x20`).
    const XHCI_BAR: u64 = 0x7_FFFF_8000;
    const XHCI_VA: u64 = 0xFFFF_F806_8000_0000;
    const DST_VA: u64 = 0xFFFF_B000_0000_1FF8; // crosses 4 KiB page boundary after 8 bytes!

    let xhci = VirtualXhci::new();
    let mut bus = MockMmioBus::new(XHCI_BAR, 0x4000, 0x20000);
    for off in (0..0x40u64).step_by(4) {
        let dw = xhci.read32(off, 0).to_le_bytes();
        bus.mmio_regs[off as usize..off as usize + 4].copy_from_slice(&dw);
    }
    bus.map_page(XHCI_VA, XHCI_BAR);
    // Map two discontiguous physical RAM frames for the kernel destination buffer:
    bus.map_page(0xFFFF_B000_0000_1000, 0x4000);
    bus.map_page(0xFFFF_B000_0000_2000, 0xB000);

    let mut regs = [0u64; 16];
    regs[1] = 8; // RCX = 8 dwords (USB 2.0 cap + USB 3.0 cap = 32 bytes at BAR0 + 0x20..0x40)
    regs[6] = XHCI_VA + 0x20; // RSI
    regs[7] = DST_VA; // RDI

    let ctx = UefiMmioContext {
        long_mode: true,
        cs_default_32: false,
        gpa: XHCI_BAR + 0x20,
        is_write: false,
        rflags: 0x202,
        ..UefiMmioContext::default()
    };
    let code = pad15(&[0xF3, 0xA5, 0x48, 0x8B]);
    let len = emulate_uefi_mmio(&code, &ctx, &mut regs, &mut bus);
    assert_eq!(len, Some(2));
    assert_eq!(regs[1], 0, "RCX must reach 0");
    assert_eq!(regs[6], XHCI_VA + 0x40, "RSI must advance by 32");
    assert_eq!(regs[7], DST_VA + 32, "RDI must advance by 32");

    // First 8 bytes landed at PA 0x4FF8..0x5000 (USB 2.0 CapID=2 + "USB ").
    let first8 = bus.read_ram_bytes(0x4FF8, 8);
    assert_eq!(
        u32::from_le_bytes(first8[0..4].try_into().unwrap()),
        xhci.read32(0x20, 0)
    );
    assert_eq!(&first8[4..8], b"USB ");
    // Remaining 24 bytes landed at discontiguous PA 0xB000..0xB018 (Port 1 + USB 3.0 cap!).
    let next24 = bus.read_ram_bytes(0xB000, 24);
    assert_eq!(
        u32::from_le_bytes(next24[0..4].try_into().unwrap()),
        xhci.read32(0x28, 0)
    );
    assert_eq!(
        u32::from_le_bytes(next24[8..12].try_into().unwrap()),
        xhci.read32(0x30, 0)
    );
    assert_eq!(&next24[12..16], b"USB ");
    assert_eq!(
        u32::from_le_bytes(next24[16..20].try_into().unwrap()),
        xhci.read32(0x38, 0)
    );
}

#[test]
fn rep_movs_supports_all_widths_both_directions_df1_zero_count_and_chunking() {
    const MMIO: u64 = 0xC102_0000;
    let mut bus = MockMmioBus::new(MMIO, 0x4000, 0x20000);

    // 1. RAM -> MMIO (is_write = true) across B / W (both prefix orders) / D / Q!
    bus.ram[0x1000..0x1010].copy_from_slice(&(0..16u8).map(|i| 0xA0 + i).collect::<Vec<_>>());
    let cases: &[(&[u8], u64, u64, usize)] = &[
        (&[0xF3, 0xA4], 5, 5, 2),        // REP MOVSB (5 bytes)
        (&[0x66, 0xF3, 0xA5], 3, 6, 3),  // 66 F3 MOVSW (3 words)
        (&[0xF3, 0x66, 0xA5], 3, 6, 3),  // F3 66 MOVSW (3 words)
        (&[0xF3, 0xA5], 2, 8, 2),        // REP MOVSD (2 dwords)
        (&[0xF3, 0x48, 0xA5], 2, 16, 3), // REP MOVSQ (2 qwords)
    ];
    for &(insn, count, bytes, expected_len) in cases {
        bus.mmio_regs.fill(0);
        let mut regs = [0u64; 16];
        regs[1] = count;
        regs[6] = 0x1000; // RAM src
        regs[7] = MMIO; // MMIO dst
        let ctx = UefiMmioContext {
            long_mode: true,
            gpa: MMIO,
            is_write: true,
            ..UefiMmioContext::default()
        };
        assert_eq!(
            emulate_uefi_mmio(&pad15(insn), &ctx, &mut regs, &mut bus),
            Some(expected_len as u64)
        );
        assert_eq!(regs[1], 0);
        assert_eq!(regs[6], 0x1000 + bytes);
        assert_eq!(regs[7], MMIO + bytes);
        assert_eq!(
            &bus.mmio_regs[..bytes as usize],
            &bus.ram[0x1000..0x1000 + bytes as usize]
        );
    }

    // 2. DF = 1 (reverse direction) MMIO -> RAM copy of 3 dwords from MMIO+0x18 down to MMIO+0x10.
    for i in 0..16u8 {
        bus.mmio_regs[0x10 + usize::from(i)] = 0x30 + i;
    }
    let mut regs = [0u64; 16];
    regs[1] = 3;
    regs[6] = MMIO + 0x18;
    regs[7] = 0x2008;
    let ctx_df = UefiMmioContext {
        long_mode: true,
        gpa: MMIO + 0x18,
        is_write: false,
        rflags: 1 << 10, // DF = 1
        ..UefiMmioContext::default()
    };
    assert_eq!(
        emulate_uefi_mmio(&pad15(&[0xF3, 0xA5]), &ctx_df, &mut regs, &mut bus),
        Some(2)
    );
    assert_eq!(regs[1], 0);
    assert_eq!(regs[6], MMIO + 0x0C);
    assert_eq!(regs[7], 0x1FFC);
    assert_eq!(&bus.ram[0x2000..0x200C], &bus.mmio_regs[0x10..0x1C]);

    // 3. RCX == 0 -> pure no-op, advances RIP without touching MMIO!
    bus.mmio_ops.clear();
    let mut regs0 = [0u64; 16];
    regs0[1] = 0;
    regs0[6] = MMIO;
    regs0[7] = 0x3000;
    let ctx0 = UefiMmioContext {
        long_mode: true,
        gpa: MMIO,
        is_write: false,
        ..UefiMmioContext::default()
    };
    assert_eq!(
        emulate_uefi_mmio(&pad15(&[0xF3, 0xA5]), &ctx0, &mut regs0, &mut bus),
        Some(2)
    );
    assert!(bus.mmio_ops.is_empty());

    // 4. Chunking past MAX_REP_MMIO_CHUNK (1024): RCX = 1500 executes 1024 -> returns Some(0),
    //    then resumes at updated RSI/RDI/RCX and completes remaining 476 -> returns Some(2)!
    for (i, slot) in bus.mmio_regs[..1500].iter_mut().enumerate() {
        *slot = (i & 0xFF) as u8;
    }
    let mut regs_big = [0u64; 16];
    regs_big[1] = 1500;
    regs_big[6] = MMIO;
    regs_big[7] = 0x4000;
    let ctx_big = UefiMmioContext {
        long_mode: true,
        gpa: MMIO,
        is_write: false,
        ..UefiMmioContext::default()
    };
    assert_eq!(
        emulate_uefi_mmio(&pad15(&[0xF3, 0xA4]), &ctx_big, &mut regs_big, &mut bus),
        Some(0)
    );
    assert_eq!(regs_big[1], 1500 - MAX_REP_MMIO_CHUNK);
    assert_eq!(regs_big[6], MMIO + MAX_REP_MMIO_CHUNK);
    assert_eq!(regs_big[7], 0x4000 + MAX_REP_MMIO_CHUNK);

    let ctx_big2 = UefiMmioContext {
        gpa: regs_big[6],
        ..ctx_big
    };
    assert_eq!(
        emulate_uefi_mmio(&pad15(&[0xF3, 0xA4]), &ctx_big2, &mut regs_big, &mut bus),
        Some(2)
    );
    assert_eq!(regs_big[1], 0);
    assert_eq!(&bus.ram[0x4000..0x4000 + 1500], &bus.mmio_regs[..1500]);

    // 5. Partial progress before an unmapped page boundary returns Some(0) with exact RSI/RDI/RCX;
    //    unmapped page on the very first iteration returns None!
    let mut bus_pf = MockMmioBus::new(MMIO, 0x4000, 0x10000);
    bus_pf.unmap_page(0x6000);
    let mut regs_pf = [0u64; 16];
    regs_pf[1] = 4;
    regs_pf[6] = MMIO;
    regs_pf[7] = 0x5FF8; // 2 dwords fit before unmapped 0x6000!
    assert_eq!(
        emulate_uefi_mmio(&pad15(&[0xF3, 0xA5]), &ctx0, &mut regs_pf, &mut bus_pf),
        Some(0),
        "partial REP MOVSD before unmapped page must yield Some(0) at faulting element"
    );
    assert_eq!(regs_pf[1], 2);
    assert_eq!(regs_pf[6], MMIO + 8);
    assert_eq!(regs_pf[7], 0x6000);
    // Re-entering on the unmapped page itself (done == 0) must return None!
    let ctx_pf2 = UefiMmioContext {
        gpa: regs_pf[6],
        ..ctx0
    };
    assert_eq!(
        emulate_uefi_mmio(&pad15(&[0xF3, 0xA5]), &ctx_pf2, &mut regs_pf, &mut bus_pf),
        None
    );

    // 6. Split-page destination atomicity: MMIO -> RAM, F3 A5, count=2, dst=0x1FFA where VA
    //    page 0x1000 -> PA 0x6000 and VA page 0x2000 is absent!
    //    Element 0 (0x1FFA..0x1FFE) writes [1,2,3,4]; Element 1 (0x1FFE..0x2002) straddles absent
    //    page 0x2000, so it MUST abort BEFORE reading the second MMIO register AND BEFORE writing
    //    either half ([1,2,3,4,0,0] at 0x6FFA..0x7000, exactly 1 MMIO read, RCX=1, RDI=0x1FFE)!
    let mut bus_split = MockMmioBus::new(MMIO, 0x4000, 0x10000);
    bus_split.mmio_regs[0..8].copy_from_slice(&[1, 2, 3, 4, 5, 6, 7, 8]);
    bus_split.map_page(0x1000, 0x6000);
    bus_split.unmap_page(0x2000);
    let mut regs_split = [0u64; 16];
    regs_split[1] = 2;
    regs_split[6] = MMIO;
    regs_split[7] = 0x1FFA;
    assert_eq!(
        emulate_uefi_mmio(
            &pad15(&[0xF3, 0xA5]),
            &ctx0,
            &mut regs_split,
            &mut bus_split
        ),
        Some(0)
    );
    assert_eq!(regs_split[1], 1, "second element must remain pending");
    assert_eq!(regs_split[6], MMIO + 4);
    assert_eq!(regs_split[7], 0x1FFE);
    assert_eq!(
        bus_split.mmio_ops.len(),
        1,
        "must not issue a side-effecting second MMIO read when split destination is unmapped"
    );
    assert_eq!(
        bus_split.read_ram_bytes(0x6FFA, 6),
        &[1, 2, 3, 4, 0, 0],
        "must not partially write the first half of the interrupted split dword"
    );

    // Mirror RAM -> MMIO split-page source atomicity: count=2, src=0x1FFA -> absent 0x2000 must
    // emit only ONE MMIO write!
    let mut bus_split_w = MockMmioBus::new(MMIO, 0x4000, 0x10000);
    bus_split_w.ram[0x6FFA..0x7000].copy_from_slice(&[1, 2, 3, 4, 5, 6]);
    bus_split_w.map_page(0x1000, 0x6000);
    bus_split_w.unmap_page(0x2000);
    let mut regs_split_w = [0u64; 16];
    regs_split_w[1] = 2;
    regs_split_w[6] = 0x1FFA;
    regs_split_w[7] = MMIO;
    let ctx_w = UefiMmioContext {
        long_mode: true,
        gpa: MMIO,
        is_write: true,
        ..UefiMmioContext::default()
    };
    assert_eq!(
        emulate_uefi_mmio(
            &pad15(&[0xF3, 0xA5]),
            &ctx_w,
            &mut regs_split_w,
            &mut bus_split_w
        ),
        Some(0)
    );
    assert_eq!(regs_split_w[1], 1);
    assert_eq!(regs_split_w[6], 0x1FFE);
    assert_eq!(regs_split_w[7], MMIO + 4);
    assert_eq!(bus_split_w.mmio_ops.len(), 1);
    assert_eq!(&bus_split_w.mmio_regs[0..8], &[1, 2, 3, 4, 0, 0, 0, 0]);
}

#[test]
fn lods_stos_real_mode_and_scalar_mmio_instructions_remain_exact() {
    const MMIO: u64 = 0xC102_0000;
    let mut bus = MockMmioBus::new(MMIO, 0x4000, 0x10000);

    // 1. LODSD & REP LODSQ
    bus.mmio_regs[0x00..0x04].copy_from_slice(&0xDEAD_BEEFu32.to_le_bytes());
    bus.mmio_regs[0x08..0x10].copy_from_slice(&0x1122_3344_5566_7788u64.to_le_bytes());
    let mut regs = [0u64; 16];
    regs[6] = MMIO;
    let ctx = UefiMmioContext {
        long_mode: true,
        gpa: MMIO,
        ..UefiMmioContext::default()
    };
    assert_eq!(
        emulate_uefi_mmio(&pad15(&[0xAD]), &ctx, &mut regs, &mut bus),
        Some(1)
    );
    assert_eq!(regs[0], 0xDEAD_BEEF);
    assert_eq!(regs[6], MMIO + 4);

    regs[1] = 2;
    regs[6] = MMIO;
    assert_eq!(
        emulate_uefi_mmio(&pad15(&[0xF3, 0x48, 0xAD]), &ctx, &mut regs, &mut bus),
        Some(3)
    );
    assert_eq!(regs[0], 0x1122_3344_5566_7788);
    assert_eq!(regs[1], 0);
    assert_eq!(regs[6], MMIO + 16);

    // 2. 16-bit Real Mode REP STOSW preserves upper 48 bits of RDI/RCX and uses ES base!
    let mut regs16 = [0u64; 16];
    regs16[0] = 0x5A5A;
    regs16[1] = 0xFFFF_0000_0000_0003; // CX = 3
    regs16[7] = 0xAAAA_0000_0000_0020; // DI = 0x20
    let ctx16 = UefiMmioContext {
        long_mode: false,
        cs_default_32: false,
        gpa: MMIO + 0x20,
        is_write: true,
        es_base: MMIO,
        ..UefiMmioContext::default()
    };
    assert_eq!(
        emulate_uefi_mmio(&pad15(&[0xF3, 0xAB]), &ctx16, &mut regs16, &mut bus),
        Some(2)
    );
    assert_eq!(regs16[1], 0xFFFF_0000_0000_0000);
    assert_eq!(regs16[7], 0xAAAA_0000_0000_0026);
    assert_eq!(&bus.mmio_regs[0x20..0x26], &[0x5A; 6]);
}
