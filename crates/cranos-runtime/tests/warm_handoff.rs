use cranos_boot_info::bad_memory;
use cranos_boot_info::{KERNEL_VIRT_BASE, MemoryKind, MemoryRegion};
use cranos_runtime::warm_handoff::{
    CopyDirection, ElfKind, HandoffConstraints, PAGE_SIZE, PhysRange, WarmHandoffError,
    compute_sha256, format_sha256_hex, parse_sha256_hex, plan_warm_handoff,
    reserve_regions_in_memory_map, simulate_relocation, validate_elf_image,
};

const PT_LOAD: u32 = 1;
const PF_X: u32 = 1 << 0;
const PF_W: u32 = 1 << 1;
const PF_R: u32 = 1 << 2;
const ET_EXEC: u16 = 2;
const ET_DYN: u16 = 3;
const EM_X86_64: u16 = 62;

struct SegSpec<'a> {
    flags: u32,
    vaddr: u64,
    paddr: u64,
    memsz: u64,
    data: &'a [u8],
    align: u64,
}

fn build_elf(e_type: u16, entry: u64, segs: &[SegSpec<'_>]) -> Vec<u8> {
    let ehdr_size = 64usize;
    let phdr_size = 56usize;
    let phoff = ehdr_size as u64;
    let mut payload_offset = (ehdr_size + segs.len() * phdr_size + 0xFFF) & !0xFFF;

    let mut offsets = Vec::with_capacity(segs.len());
    for seg in segs {
        if seg.data.is_empty() {
            offsets.push(0usize);
        } else {
            let off = payload_offset;
            offsets.push(off);
            payload_offset = (payload_offset + seg.data.len() + 0xFFF) & !0xFFF;
        }
    }

    let mut img = vec![0u8; payload_offset.max(0x2000)];
    img[0..4].copy_from_slice(b"\x7FELF");
    img[4] = 2; // ELFCLASS64
    img[5] = 1; // ELFDATA2LSB
    img[6] = 1; // EV_CURRENT
    img[16..18].copy_from_slice(&e_type.to_le_bytes());
    img[18..20].copy_from_slice(&EM_X86_64.to_le_bytes());
    img[20..24].copy_from_slice(&1u32.to_le_bytes());
    img[24..32].copy_from_slice(&entry.to_le_bytes());
    img[32..40].copy_from_slice(&phoff.to_le_bytes());
    img[52..54].copy_from_slice(&(ehdr_size as u16).to_le_bytes());
    img[54..56].copy_from_slice(&(phdr_size as u16).to_le_bytes());
    img[56..58].copy_from_slice(&(segs.len() as u16).to_le_bytes());

    for (i, seg) in segs.iter().enumerate() {
        let ph = ehdr_size + i * phdr_size;
        let off = offsets[i] as u64;
        img[ph..ph + 4].copy_from_slice(&PT_LOAD.to_le_bytes());
        img[ph + 4..ph + 8].copy_from_slice(&seg.flags.to_le_bytes());
        img[ph + 8..ph + 16].copy_from_slice(&off.to_le_bytes());
        img[ph + 16..ph + 24].copy_from_slice(&seg.vaddr.to_le_bytes());
        img[ph + 24..ph + 32].copy_from_slice(&seg.paddr.to_le_bytes());
        img[ph + 32..ph + 40].copy_from_slice(&(seg.data.len() as u64).to_le_bytes());
        img[ph + 40..ph + 48].copy_from_slice(&seg.memsz.to_le_bytes());
        img[ph + 48..ph + 56].copy_from_slice(&seg.align.to_le_bytes());
        if !seg.data.is_empty() {
            img[offsets[i]..offsets[i] + seg.data.len()].copy_from_slice(seg.data);
        }
    }
    img
}

fn region(start: u64, len: u64, kind: MemoryKind) -> MemoryRegion {
    MemoryRegion {
        start,
        len,
        kind,
        note: 0,
    }
}

fn sample_memory_map() -> Vec<MemoryRegion> {
    vec![
        region(0x0000_0000, 0x000A_0000, MemoryKind::Usable),
        region(0x0010_0000, 0x0010_0000, MemoryKind::Reserved),
        // 64 MiB conventional RAM starting at 2 MiB
        region(0x0020_0000, 0x0400_0000, MemoryKind::Usable),
        // ACPI reclaimable window at 66 MiB
        region(0x0420_0000, 0x0010_0000, MemoryKind::AcpiReclaimable),
        // Existing Boot 1 loader/kernel memory
        region(0x0430_0000, 0x0200_0000, MemoryKind::Kernel),
        // Another 128 MiB usable conventional RAM
        region(0x0630_0000, 0x0800_0000, MemoryKind::Usable),
        // GOP framebuffer MMIO
        region(0x8000_0000, 0x0100_0000, MemoryKind::Mmio),
    ]
}

#[test]
fn valid_higher_half_cranos_kernel_elf_plans_and_zeroes_bss() {
    let text = vec![0x90u8; 0x2400];
    let rodata = b"CranOS-warm-handoff-rodata".to_vec();
    let data = vec![0xA5u8; 0x1200];
    let elf = build_elf(
        ET_EXEC,
        KERNEL_VIRT_BASE + 0x100,
        &[
            SegSpec {
                flags: PF_R | PF_X,
                vaddr: KERNEL_VIRT_BASE,
                paddr: KERNEL_VIRT_BASE,
                memsz: 0x3000,
                data: &text,
                align: PAGE_SIZE,
            },
            SegSpec {
                flags: PF_R,
                vaddr: KERNEL_VIRT_BASE + 0x3000,
                paddr: KERNEL_VIRT_BASE + 0x3000,
                memsz: rodata.len() as u64,
                data: &rodata,
                align: PAGE_SIZE,
            },
            SegSpec {
                flags: PF_R | PF_W,
                vaddr: KERNEL_VIRT_BASE + 0x4000,
                paddr: KERNEL_VIRT_BASE + 0x4000,
                memsz: 0x5000, // 0x1200 data + 0x3E00 BSS
                data: &data,
                align: PAGE_SIZE,
            },
            SegSpec {
                flags: PF_R | PF_W,
                vaddr: KERNEL_VIRT_BASE + 0x9000,
                paddr: KERNEL_VIRT_BASE + 0x9000,
                memsz: 0x4000, // pure BSS (filesz == 0)
                data: &[],
                align: PAGE_SIZE,
            },
        ],
    );
    let digest = compute_sha256(&elf);
    assert_eq!(parse_sha256_hex(&format_sha256_hex(&digest)), Some(digest));

    let summary = validate_elf_image(&elf, digest).expect("valid ELF summary");
    assert_eq!(summary.elf_kind, ElfKind::Exec);
    assert_eq!(summary.entry_virt, KERNEL_VIRT_BASE + 0x100);
    assert_eq!(summary.segment_count, 4);
    assert_eq!(summary.image_size, 0xD000);
    assert_eq!(summary.total_bss_bytes, 0xC00 + 0x3E00 + 0x4000);

    let mmap = sample_memory_map();
    let mut constraints = HandoffConstraints::new(
        &mmap,
        PhysRange::new(0x0020_0000, PAGE_SIZE),
        PhysRange::new(0x0020_1000, PAGE_SIZE),
        0x0100_0000,
    );
    constraints.framebuffer = Some(PhysRange::new(0x8000_0000, 0x0080_0000));
    constraints.acpi_rsdp_phys = 0x0420_0040;
    constraints.target_phys_base = Some(0x0040_0000);

    let plan = plan_warm_handoff(&elf, digest, &constraints).expect("valid warm handoff plan");
    assert_eq!(plan.elf_kind, ElfKind::Exec);
    assert_eq!(plan.dest_phys_base, 0x0040_0000);
    assert_eq!(plan.dest_phys_end, 0x0040_D000);
    assert_eq!(plan.image_size, 0xD000);
    assert_eq!(plan.copy_ops.len(), 3); // pure BSS segment has no CopyOp
    assert_eq!(plan.zero_ops.len(), 3); // text tail, data BSS, pure BSS
    assert_eq!(plan.total_bss_bytes(), 0xC00 + 0x3E00 + 0x4000);

    // Simulate relocation into dirty RAM filled with 0xCC and verify bytes + zeroed BSS.
    let ram_base = 0x0040_0000u64;
    let mut ram = vec![0xCCu8; 0x00D0_0000];
    let src_off = (0x0100_0000u64 - ram_base) as usize;
    ram[src_off..src_off + elf.len()].copy_from_slice(&elf);

    simulate_relocation(&mut ram, ram_base, &plan).expect("simulation succeeds");
    assert_eq!(&ram[0..0x2400], text.as_slice());
    assert!(ram[0x2400..0x3000].iter().all(|&b| b == 0));
    assert_eq!(&ram[0x3000..0x3000 + rodata.len()], rodata.as_slice());
    assert_eq!(&ram[0x4000..0x5200], data.as_slice());
    assert!(ram[0x5200..0x9000].iter().all(|&b| b == 0));
    assert!(ram[0x9000..0xD000].iter().all(|&b| b == 0));
}

#[test]
fn valid_pie_elf_auto_places_avoiding_hazards_and_source() {
    let code = vec![0xC3u8; 0x1000];
    let data = vec![0x5Au8; 0x800];
    let elf = build_elf(
        ET_DYN,
        0x0040,
        &[
            SegSpec {
                flags: PF_R | PF_X,
                vaddr: 0x0000,
                paddr: 0x0000,
                memsz: 0x1000,
                data: &code,
                align: PAGE_SIZE,
            },
            SegSpec {
                flags: PF_R | PF_W,
                vaddr: 0x1000,
                paddr: 0x1000,
                memsz: 0x3000,
                data: &data,
                align: PAGE_SIZE,
            },
        ],
    );
    let digest = compute_sha256(&elf);
    let mmap = sample_memory_map();
    // Place trampoline, BootInfo, and source ELF right at the start of usable RAM so auto-placement
    // must skip past all of them.
    let mut constraints = HandoffConstraints::new(
        &mmap,
        PhysRange::new(0x0020_0000, PAGE_SIZE),
        PhysRange::new(0x0020_1000, PAGE_SIZE),
        0x0020_2000,
    );
    let reserved = [PhysRange::new(0x0020_2000, 0x0001_0000)];
    constraints.reserved_ranges = &reserved;

    let plan = plan_warm_handoff(&elf, digest, &constraints).expect("PIE auto-placement succeeds");
    assert_eq!(plan.elf_kind, ElfKind::Pie);
    assert_eq!(plan.entry_virt, KERNEL_VIRT_BASE + 0x0040);
    assert_eq!(plan.virt_base, KERNEL_VIRT_BASE);
    assert_eq!(plan.image_size, 0x4000);
    assert!(plan.dest_phys_base >= 0x0021_2000);
}

#[test]
fn sha256_mismatch_is_rejected_fail_closed() {
    let elf = build_elf(
        ET_EXEC,
        KERNEL_VIRT_BASE,
        &[SegSpec {
            flags: PF_R | PF_X,
            vaddr: KERNEL_VIRT_BASE,
            paddr: KERNEL_VIRT_BASE,
            memsz: 0x1000,
            data: &[0x90; 0x100],
            align: PAGE_SIZE,
        }],
    );
    let mut wrong_digest = compute_sha256(&elf);
    wrong_digest[31] ^= 0x01;

    let mmap = sample_memory_map();
    let constraints = HandoffConstraints::new(
        &mmap,
        PhysRange::new(0x0020_0000, PAGE_SIZE),
        PhysRange::new(0x0020_1000, PAGE_SIZE),
        0x0100_0000,
    );
    let err = plan_warm_handoff(&elf, wrong_digest, &constraints).unwrap_err();
    assert!(
        matches!(err, WarmHandoffError::DigestMismatch { .. }),
        "{err:?}"
    );
}

#[test]
fn overlapping_virtual_and_physical_segments_are_rejected() {
    // Virtual overlap
    let elf_voverlap = build_elf(
        ET_EXEC,
        KERNEL_VIRT_BASE,
        &[
            SegSpec {
                flags: PF_R | PF_X,
                vaddr: KERNEL_VIRT_BASE,
                paddr: KERNEL_VIRT_BASE,
                memsz: 0x3000,
                data: &[0x90; 0x1000],
                align: PAGE_SIZE,
            },
            SegSpec {
                flags: PF_R | PF_W,
                vaddr: KERNEL_VIRT_BASE + 0x2000,
                paddr: KERNEL_VIRT_BASE + 0x4000,
                memsz: 0x2000,
                data: &[0x11; 0x1000],
                align: PAGE_SIZE,
            },
        ],
    );
    let mmap = sample_memory_map();
    let constraints = HandoffConstraints::new(
        &mmap,
        PhysRange::new(0x0020_0000, PAGE_SIZE),
        PhysRange::new(0x0020_1000, PAGE_SIZE),
        0x0100_0000,
    );
    let err =
        plan_warm_handoff(&elf_voverlap, compute_sha256(&elf_voverlap), &constraints).unwrap_err();
    assert!(
        matches!(
            err,
            WarmHandoffError::OverlappingVirtualSegments {
                first: 0,
                second: 1
            }
        ),
        "{err:?}"
    );

    // Physical overlap with disjoint virtual addresses
    let elf_poverlap = build_elf(
        ET_EXEC,
        KERNEL_VIRT_BASE,
        &[
            SegSpec {
                flags: PF_R | PF_X,
                vaddr: KERNEL_VIRT_BASE,
                paddr: 0x0040_0000,
                memsz: 0x3000,
                data: &[0x90; 0x1000],
                align: PAGE_SIZE,
            },
            SegSpec {
                flags: PF_R | PF_W,
                vaddr: KERNEL_VIRT_BASE + 0x4000,
                paddr: 0x0040_2000,
                memsz: 0x2000,
                data: &[0x22; 0x1000],
                align: PAGE_SIZE,
            },
        ],
    );
    let err =
        plan_warm_handoff(&elf_poverlap, compute_sha256(&elf_poverlap), &constraints).unwrap_err();
    assert!(
        matches!(
            err,
            WarmHandoffError::OverlappingPhysicalSegments {
                first: 0,
                second: 1
            }
        ),
        "{err:?}"
    );
}

#[test]
fn trampoline_boot_info_framebuffer_acpi_and_bad_memory_collisions_are_rejected() {
    let make_fixed = |paddr: u64| {
        let elf = build_elf(
            ET_EXEC,
            KERNEL_VIRT_BASE,
            &[SegSpec {
                flags: PF_R | PF_X,
                vaddr: KERNEL_VIRT_BASE,
                paddr,
                memsz: 0x2000,
                data: &[0x90; 0x1000],
                align: PAGE_SIZE,
            }],
        );
        let sha = compute_sha256(&elf);
        (elf, sha)
    };

    let mut mmap = sample_memory_map();
    // Mark a bad-memory region inside RAM at 0x0050_0000
    mmap.push(MemoryRegion {
        start: 0x0050_0000,
        len: PAGE_SIZE,
        kind: MemoryKind::Kernel,
        note: bad_memory::NOTE,
    });

    let mut constraints = HandoffConstraints::new(
        &mmap,
        PhysRange::new(0x0030_0000, PAGE_SIZE),
        PhysRange::new(0x0031_0000, PAGE_SIZE),
        0x0100_0000,
    );
    constraints.framebuffer = Some(PhysRange::new(0x8000_0000, 0x0080_0000));
    constraints.acpi_rsdp_phys = 0x0420_0000;
    let reserved = [PhysRange::new(0x0032_0000, 0x4000)];
    constraints.reserved_ranges = &reserved;

    // 1. Trampoline collision
    let (elf, sha) = make_fixed(0x002F_F000);
    let err = plan_warm_handoff(&elf, sha, &constraints).unwrap_err();
    assert!(
        matches!(err, WarmHandoffError::CollidesWithTrampoline { .. }),
        "{err:?}"
    );

    // 2. BootInfo collision
    let (elf, sha) = make_fixed(0x0031_0000);
    let err = plan_warm_handoff(&elf, sha, &constraints).unwrap_err();
    assert!(
        matches!(err, WarmHandoffError::CollidesWithBootInfo { .. }),
        "{err:?}"
    );

    // 3. Framebuffer collision
    let (elf, sha) = make_fixed(0x8000_0000);
    let err = plan_warm_handoff(&elf, sha, &constraints).unwrap_err();
    assert!(
        matches!(err, WarmHandoffError::CollidesWithFramebuffer { .. }),
        "{err:?}"
    );

    // 4. ACPI collision
    let (elf, sha) = make_fixed(0x0420_0000);
    let err = plan_warm_handoff(&elf, sha, &constraints).unwrap_err();
    assert!(
        matches!(err, WarmHandoffError::CollidesWithAcpi { .. }),
        "{err:?}"
    );

    // 5. Reserved handoff range collision
    let (elf, sha) = make_fixed(0x0032_1000);
    let err = plan_warm_handoff(&elf, sha, &constraints).unwrap_err();
    assert!(
        matches!(err, WarmHandoffError::CollidesWithReserved { .. }),
        "{err:?}"
    );

    // 6. Outside usable RAM (lands in Boot 1 Kernel region 0x0430_0000)
    let (elf, sha) = make_fixed(0x0430_0000);
    let err = plan_warm_handoff(&elf, sha, &constraints).unwrap_err();
    assert!(
        matches!(err, WarmHandoffError::OutsideUsableRam { .. }),
        "{err:?}"
    );

    // 7. Below minimum physical base (< 2 MiB)
    let (elf, sha) = make_fixed(0x0001_0000);
    let err = plan_warm_handoff(&elf, sha, &constraints).unwrap_err();
    assert!(
        matches!(err, WarmHandoffError::DestinationBelowMinPhys { .. }),
        "{err:?}"
    );
}

#[test]
fn malformed_truncated_and_wx_elfs_fail_closed() {
    let mmap = sample_memory_map();
    let constraints = HandoffConstraints::new(
        &mmap,
        PhysRange::new(0x0020_0000, PAGE_SIZE),
        PhysRange::new(0x0020_1000, PAGE_SIZE),
        0x0100_0000,
    );

    // Too small
    let tiny = b"\x7FELF";
    assert!(matches!(
        plan_warm_handoff(tiny, compute_sha256(tiny), &constraints),
        Err(WarmHandoffError::ElfTooSmall { .. })
    ));

    // Truncated segment payload
    let valid = build_elf(
        ET_EXEC,
        KERNEL_VIRT_BASE,
        &[SegSpec {
            flags: PF_R | PF_X,
            vaddr: KERNEL_VIRT_BASE,
            paddr: KERNEL_VIRT_BASE,
            memsz: 0x2000,
            data: &[0x90; 0x1500],
            align: PAGE_SIZE,
        }],
    );
    let truncated = &valid[..0x1800];
    assert!(matches!(
        plan_warm_handoff(truncated, compute_sha256(truncated), &constraints),
        Err(WarmHandoffError::SegmentOutOfBounds { .. })
    ));

    // W^X violation (PF_W | PF_X)
    let wx = build_elf(
        ET_EXEC,
        KERNEL_VIRT_BASE,
        &[SegSpec {
            flags: PF_R | PF_W | PF_X,
            vaddr: KERNEL_VIRT_BASE,
            paddr: KERNEL_VIRT_BASE,
            memsz: 0x1000,
            data: &[0x90; 0x100],
            align: PAGE_SIZE,
        }],
    );
    assert!(matches!(
        plan_warm_handoff(&wx, compute_sha256(&wx), &constraints),
        Err(WarmHandoffError::SegmentWriteExecuteViolation { index: 0 })
    ));

    // Entry in BSS (past filesz)
    let entry_in_bss = build_elf(
        ET_EXEC,
        KERNEL_VIRT_BASE + 0x1800,
        &[SegSpec {
            flags: PF_R | PF_X,
            vaddr: KERNEL_VIRT_BASE,
            paddr: KERNEL_VIRT_BASE,
            memsz: 0x2000,
            data: &[0x90; 0x100],
            align: PAGE_SIZE,
        }],
    );
    assert!(matches!(
        plan_warm_handoff(&entry_in_bss, compute_sha256(&entry_in_bss), &constraints),
        Err(WarmHandoffError::EntryOutsideExecutableSegment { .. })
    ));

    // p_filesz > p_memsz
    let mut bad_sz = valid.clone();
    bad_sz[64 + 40..64 + 48].copy_from_slice(&0x100u64.to_le_bytes());
    assert!(matches!(
        plan_warm_handoff(&bad_sz, compute_sha256(&bad_sz), &constraints),
        Err(WarmHandoffError::SegmentFileExceedsMem { index: 0, .. })
    ));
}

#[test]
fn overlap_safe_relocation_orders_dependencies_and_uses_backward_copy() {
    // Two segments where destination shifts UP by 0x1000 relative to source:
    //   src0 = base + 0x1000 (len 0x2000 -> [base+0x1000 .. base+0x3000))
    //   src1 = base + 0x3000 (len 0x2000 -> [base+0x3000 .. base+0x5000))
    //   dst0 = base + 0x2000 (overlaps tail of src0 AND head of src1? Let's overlap src0 & src1!)
    //   dst1 = base + 0x4000 (overlaps tail of src1 -> Backward copy!)
    // Because dst0=[+0x2000..+0x4000) overlaps src1=[+0x3000..+0x5000), seg 1 MUST copy BEFORE seg 0,
    // AND both seg 1 and seg 0 overlap their own tails so BOTH must use CopyDirection::Backward!
    let seg0_bytes: Vec<u8> = (0..0x2000).map(|i| ((i * 7 + 1) & 0xFF) as u8).collect();
    let seg1_bytes: Vec<u8> = (0..0x2000).map(|i| ((i * 13 + 5) & 0xFF) as u8).collect();
    let elf = build_elf(
        ET_EXEC,
        KERNEL_VIRT_BASE,
        &[
            SegSpec {
                flags: PF_R | PF_X,
                vaddr: KERNEL_VIRT_BASE,
                paddr: KERNEL_VIRT_BASE,
                memsz: 0x2000,
                data: &seg0_bytes,
                align: PAGE_SIZE,
            },
            SegSpec {
                flags: PF_R | PF_W,
                vaddr: KERNEL_VIRT_BASE + 0x2000,
                paddr: KERNEL_VIRT_BASE + 0x2000,
                memsz: 0x3000, // +0x1000 BSS tail
                data: &seg1_bytes,
                align: PAGE_SIZE,
            },
        ],
    );
    let sha = compute_sha256(&elf);
    let mmap = sample_memory_map();
    let base = 0x0040_0000u64;
    let mut constraints = HandoffConstraints::new(
        &mmap,
        PhysRange::new(0x0020_0000, PAGE_SIZE),
        PhysRange::new(0x0020_1000, PAGE_SIZE),
        base,
    );
    // Shift destination up by +0x2000 so dst0 = base+0x2000 (overlaps src0=base+0x1000..+0x3000 and
    // src1=base+0x3000..+0x5000), dst1 = base+0x4000 (overlaps src1=base+0x3000..+0x5000)!
    constraints.target_phys_base = Some(base + 0x2000);

    let plan = plan_warm_handoff(&elf, sha, &constraints).expect("acyclic overlapping plan");
    assert_eq!(plan.copy_ops.len(), 2);
    // Segment 1 MUST execute before segment 0 so dst0 doesn't clobber src1!
    assert_eq!(plan.copy_ops[0].segment_index, 1);
    assert_eq!(plan.copy_ops[0].direction, CopyDirection::Backward);
    assert_eq!(plan.copy_ops[1].segment_index, 0);
    assert_eq!(plan.copy_ops[1].direction, CopyDirection::Backward);

    // Run byte-for-byte simulation in-place over the single RAM buffer!
    let mut ram = vec![0xEEu8; 0x1_0000];
    ram[0..elf.len()].copy_from_slice(&elf);
    simulate_relocation(&mut ram, base, &plan).expect("in-place overlapping relocation succeeds");
    assert_eq!(&ram[0x2000..0x4000], seg0_bytes.as_slice());
    assert_eq!(&ram[0x4000..0x6000], seg1_bytes.as_slice());
    assert!(ram[0x6000..0x7000].iter().all(|&b| b == 0));
}

#[test]
fn relocation_cycle_is_rejected_fail_closed() {
    // Segment 0 lives at file offset 0x1000..0x2000, placed at physical base + 0x2000..0x3000.
    // Segment 1 lives at file offset 0x2000..0x3000, placed at physical base + 0x1000..0x2000.
    // Each segment's destination is the other segment's source -> 2-cycle!
    let base = 0x0040_0000u64;
    let elf = build_elf(
        ET_EXEC,
        KERNEL_VIRT_BASE,
        &[
            SegSpec {
                flags: PF_R | PF_X,
                vaddr: KERNEL_VIRT_BASE,
                paddr: base + 0x2000,
                memsz: 0x1000,
                data: &[0x90; 0x1000],
                align: PAGE_SIZE,
            },
            SegSpec {
                flags: PF_R | PF_W,
                vaddr: KERNEL_VIRT_BASE + 0x1000,
                paddr: base + 0x1000,
                memsz: 0x1000,
                data: &[0x55; 0x1000],
                align: PAGE_SIZE,
            },
        ],
    );
    let sha = compute_sha256(&elf);
    let mmap = sample_memory_map();
    let constraints = HandoffConstraints::new(
        &mmap,
        PhysRange::new(0x0020_0000, PAGE_SIZE),
        PhysRange::new(0x0020_1000, PAGE_SIZE),
        base,
    );
    let err = plan_warm_handoff(&elf, sha, &constraints).unwrap_err();
    assert!(
        matches!(err, WarmHandoffError::RelocationCycle { .. }),
        "{err:?}"
    );
}

#[test]
fn reserve_regions_splits_usable_memory_preserving_non_usable_and_bad_pages() {
    let base_map = vec![
        region(0x0020_0000, 0x0100_0000, MemoryKind::Usable),
        MemoryRegion {
            start: 0x0120_0000,
            len: PAGE_SIZE,
            kind: MemoryKind::Kernel,
            note: bad_memory::NOTE,
        },
        region(0x0120_1000, 0x000F_F000, MemoryKind::AcpiReclaimable),
    ];
    let claimed = [
        PhysRange::new(0x0040_0000, 0x0010_0000),
        PhysRange::new(0x0080_0000, 0x0001_0000),
    ];
    let updated =
        reserve_regions_in_memory_map(&base_map, &claimed, 64).expect("memory map split succeeds");
    let summary: Vec<(u64, u64, MemoryKind, u32)> = updated
        .iter()
        .map(|r| (r.start, r.len, r.kind, r.note))
        .collect();
    assert_eq!(
        summary,
        vec![
            (0x0020_0000, 0x0020_0000, MemoryKind::Usable, 0),
            (0x0040_0000, 0x0010_0000, MemoryKind::Kernel, 0),
            (0x0050_0000, 0x0030_0000, MemoryKind::Usable, 0),
            (0x0080_0000, 0x0001_0000, MemoryKind::Kernel, 0),
            (0x0081_0000, 0x009F_0000, MemoryKind::Usable, 0),
            (0x0120_0000, PAGE_SIZE, MemoryKind::Kernel, bad_memory::NOTE),
            (0x0120_1000, 0x000F_F000, MemoryKind::AcpiReclaimable, 0),
        ]
    );

    // Reject reserving over bad memory / ACPI
    let err =
        reserve_regions_in_memory_map(&base_map, &[PhysRange::new(0x0120_0000, PAGE_SIZE)], 64)
            .unwrap_err();
    assert!(
        matches!(err, WarmHandoffError::OutsideUsableRam { .. }),
        "{err:?}"
    );

    // Reject memory map overflow
    let err = reserve_regions_in_memory_map(&base_map, &claimed, 4).unwrap_err();
    assert!(
        matches!(err, WarmHandoffError::MemoryMapOverflow { .. }),
        "{err:?}"
    );
}

#[test]
fn non_load_program_headers_and_board_key_transfer_work_cleanly() {
    // Build an ELF mirroring cranos-kernel's 4 PT_LOAD segments plus PT_TLS, PT_GNU_RELRO, PT_GNU_STACK.
    let mut elf = build_elf(
        ET_EXEC,
        KERNEL_VIRT_BASE,
        &[
            SegSpec {
                flags: PF_R | PF_X,
                vaddr: KERNEL_VIRT_BASE,
                paddr: KERNEL_VIRT_BASE,
                memsz: 0x1D75,
                data: &[0x90; 0x1D75],
                align: PAGE_SIZE,
            },
            SegSpec {
                flags: PF_R,
                vaddr: KERNEL_VIRT_BASE + 0x2000,
                paddr: KERNEL_VIRT_BASE + 0x2000,
                memsz: 0x0420,
                data: &[0x42; 0x0420],
                align: PAGE_SIZE,
            },
            SegSpec {
                flags: PF_R | PF_W,
                vaddr: KERNEL_VIRT_BASE + 0x3000,
                paddr: KERNEL_VIRT_BASE + 0x3000,
                memsz: 0x0D90,
                data: &[0x77; 0x0D90],
                align: PAGE_SIZE,
            },
            SegSpec {
                flags: PF_R | PF_W,
                vaddr: KERNEL_VIRT_BASE + 0x4000,
                paddr: KERNEL_VIRT_BASE + 0x4000,
                memsz: 0x36F8,
                data: &[],
                align: PAGE_SIZE,
            },
        ],
    );
    // Append a PT_TLS (7) and PT_GNU_STACK (0x6474e551) entry in the program header table.
    // Our builder places payloads at offset >= 0x1000, leaving room after the 4 phdrs (64 + 4*56 = 288).
    let ph4 = 64 + 4 * 56;
    let ph5 = 64 + 5 * 56;
    elf[56..58].copy_from_slice(&6u16.to_le_bytes()); // e_phnum = 6
    elf[ph4..ph4 + 4].copy_from_slice(&7u32.to_le_bytes()); // PT_TLS
    elf[ph4 + 4..ph4 + 8].copy_from_slice(&PF_R.to_le_bytes());
    elf[ph5..ph5 + 4].copy_from_slice(&0x6474_E551u32.to_le_bytes()); // PT_GNU_STACK
    elf[ph5 + 4..ph5 + 8].copy_from_slice(&(PF_R | PF_W).to_le_bytes());

    let sha = compute_sha256(&elf);
    let mmap = sample_memory_map();
    let constraints = HandoffConstraints::new(
        &mmap,
        PhysRange::new(0x0020_0000, PAGE_SIZE),
        PhysRange::new(0x0020_1000, PAGE_SIZE),
        0x0100_0000,
    );
    let plan =
        plan_warm_handoff(&elf, sha, &constraints).expect("4-LOAD + PT_TLS ELF plans cleanly");
    assert_eq!(plan.segments.len(), 4);
    assert_eq!(plan.copy_ops.len(), 3);
    assert_eq!(plan.zero_ops.len(), 1);
    assert_eq!(plan.zero_ops[0].len, 0x36F8);
    assert_eq!(plan.image_size, 0x8000);

    // Verify BoardKey::place + Key::take_raw move the secret once and zero the source.
    let id = [0x11u8; 16];
    let mut secret = [0xA5u8; 32];
    let mut key = cranos_runtime::sealed::Key::take(&mut secret);
    assert_eq!(secret, [0u8; 32]);
    let mut raw = key.take_raw();
    assert_eq!(raw, [0xA5u8; 32]);
    assert_eq!(key.take_raw(), [0u8; 32]);

    let mut board_key = cranos_boot_info::board_key::BoardKey::NONE;
    board_key.place(id, &mut raw);
    assert_eq!(raw, [0u8; 32]);
    let (taken_id, taken_secret) = board_key.take().expect("placed board key is readable once");
    assert_eq!(taken_id, id);
    assert_eq!(taken_secret, [0xA5u8; 32]);
    assert!(board_key.take().is_none());
}
