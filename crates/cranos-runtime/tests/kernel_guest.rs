use cranos_boot_info::{
    BOOT_INFO_MAGIC, BootInfo, CANDIDATE_GUEST_OK_VMMCALL, CANDIDATE_GUEST_PANIC_VMMCALL,
    CANDIDATE_GUEST_SLOT, KERNEL_STACK_TOP, KERNEL_VIRT_BASE, MemoryKind, MemoryRegion,
};
use cranos_runtime::kernel_guest::{
    BOOT_INFO_GPA, CandidateGuestVerdict, FB_GPA, KERNEL_PHYS_GPA, KERNEL_STACK_BOTTOM,
    MEMORY_MAP_GPA, PML4_GPA, STACK_PHYS_GPA, VMEXIT_EXCP_DF, VMEXIT_HLT, VMEXIT_SHUTDOWN,
    VMEXIT_VMMCALL, evaluate_candidate_exit, plan_candidate_kernel, populate_guest_memory,
    translate_va,
};

fn build_synthetic_elf(segments: &[(u64, u32, &[u8], u64)], entry_va: u64) -> Vec<u8> {
    let ehdr_size = 64usize;
    let phdr_size = 56usize;
    let ph_table_end = ehdr_size + segments.len() * phdr_size;
    let data_start = (ph_table_end + 4095) & !4095;

    let mut blob = vec![0u8; data_start];
    let mut offsets = Vec::with_capacity(segments.len());
    for &(_va, _flags, data, _memsz) in segments {
        let off = blob.len();
        blob.extend_from_slice(data);
        offsets.push(off as u64);
    }

    // ELF64 header
    blob[0..4].copy_from_slice(&[0x7F, b'E', b'L', b'F']);
    blob[4] = 2; // ELFCLASS64
    blob[5] = 1; // ELFDATA2LSB
    blob[6] = 1; // EV_CURRENT
    blob[16..18].copy_from_slice(&2u16.to_le_bytes()); // ET_EXEC
    blob[18..20].copy_from_slice(&0x3Eu16.to_le_bytes()); // EM_X86_64
    blob[20..24].copy_from_slice(&1u32.to_le_bytes());
    blob[24..32].copy_from_slice(&entry_va.to_le_bytes());
    blob[32..40].copy_from_slice(&(ehdr_size as u64).to_le_bytes());
    blob[52..54].copy_from_slice(&(ehdr_size as u16).to_le_bytes());
    blob[54..56].copy_from_slice(&(phdr_size as u16).to_le_bytes());
    blob[56..58].copy_from_slice(&(segments.len() as u16).to_le_bytes());

    for (i, &(va, flags, data, memsz)) in segments.iter().enumerate() {
        let base = ehdr_size + i * phdr_size;
        blob[base..base + 4].copy_from_slice(&1u32.to_le_bytes()); // PT_LOAD
        blob[base + 4..base + 8].copy_from_slice(&flags.to_le_bytes());
        blob[base + 8..base + 16].copy_from_slice(&offsets[i].to_le_bytes());
        blob[base + 16..base + 24].copy_from_slice(&va.to_le_bytes());
        blob[base + 24..base + 32].copy_from_slice(&va.to_le_bytes());
        blob[base + 32..base + 40].copy_from_slice(&(data.len() as u64).to_le_bytes());
        blob[base + 40..base + 48].copy_from_slice(&memsz.to_le_bytes());
        blob[base + 48..base + 56].copy_from_slice(&4096u64.to_le_bytes());
    }
    blob
}

#[test]
fn higher_half_elf_maps_kernel_stack_guard_and_boot_info() {
    let text = [0x90u8, 0x48, 0xB8, 0xF0, 0x00, 0xA0, 0xC4, 0x0F, 0x01, 0xD9];
    let data = [0xDE, 0xAD, 0xBE, 0xEF];
    let entry_va = KERNEL_VIRT_BASE + 0x1000;
    let data_va = KERNEL_VIRT_BASE + 0x4000;
    let elf = build_synthetic_elf(
        &[
            (entry_va, 5, &text, 0x2000), // PF_R | PF_X
            (data_va, 6, &data, 0x3000),  // PF_R | PF_W + BSS tail
        ],
        entry_va,
    );

    let plan = plan_candidate_kernel(&elf).expect("valid higher-half ELF should plan");
    assert_eq!(plan.virt_base, entry_va);
    assert_eq!(plan.entry_va, entry_va);
    assert_eq!(plan.stack_top_va, KERNEL_STACK_TOP - 8);
    assert_eq!(plan.image_size, 0x6000);
    assert!(plan.mem_mib >= 64);
    assert!(plan.usable_bytes >= (48 << 20));

    let mut guest_ram = vec![0u8; plan.mem_mib << 20];
    populate_guest_memory(&plan, &elf, &mut guest_ram).expect("guest memory should populate");

    // Verify low identity mapping (BootInfo + framebuffer)
    assert_eq!(
        translate_va(&guest_ram, PML4_GPA, BOOT_INFO_GPA),
        Some(BOOT_INFO_GPA)
    );
    assert_eq!(translate_va(&guest_ram, PML4_GPA, FB_GPA), Some(FB_GPA));

    // Verify higher-half code and data/BSS translation and payload bytes
    let entry_pa = translate_va(&guest_ram, PML4_GPA, entry_va).expect("entry mapped");
    assert_eq!(entry_pa, KERNEL_PHYS_GPA);
    assert_eq!(
        &guest_ram[entry_pa as usize..entry_pa as usize + text.len()],
        &text
    );

    let data_pa = translate_va(&guest_ram, PML4_GPA, data_va).expect("data mapped");
    assert_eq!(data_pa, KERNEL_PHYS_GPA + (data_va - plan.virt_base));
    assert_eq!(
        &guest_ram[data_pa as usize..data_pa as usize + data.len()],
        &data
    );
    // BSS tail must be zero-filled.
    let bss_pa = translate_va(&guest_ram, PML4_GPA, data_va + 0x2000).expect("bss mapped");
    assert_eq!(guest_ram[bss_pa as usize], 0);

    // Verify stack mapping and unmapped guard page directly below stack bottom.
    let stack_top_pa =
        translate_va(&guest_ram, PML4_GPA, KERNEL_STACK_TOP - 8).expect("stack top mapped");
    assert_eq!(
        stack_top_pa,
        STACK_PHYS_GPA + (KERNEL_STACK_TOP - KERNEL_STACK_BOTTOM) - 8
    );
    assert_eq!(
        translate_va(&guest_ram, PML4_GPA, KERNEL_STACK_BOTTOM - 4096),
        None,
        "stack guard page must stay unmapped"
    );

    // Verify BootInfo matches real cranos-boot-info::BootInfo layout byte-for-byte.
    let boot_info = unsafe {
        guest_ram
            .as_ptr()
            .add(BOOT_INFO_GPA as usize)
            .cast::<BootInfo>()
            .read_unaligned()
    };
    assert_eq!(boot_info.magic, BOOT_INFO_MAGIC);
    assert_eq!(boot_info.active_slot, CANDIDATE_GUEST_SLOT);
    assert_eq!(boot_info.pml4_phys_addr, PML4_GPA);
    assert_eq!(boot_info.kernel_phys_base, KERNEL_PHYS_GPA);
    assert_eq!(boot_info.kernel_size, plan.image_size as u64);
    assert_eq!(boot_info.fb.phys_addr, FB_GPA);
    assert_eq!(boot_info.memory_map_ptr, MEMORY_MAP_GPA);
    assert_eq!(boot_info.memory_map_len, 3);

    let usable = unsafe {
        guest_ram
            .as_ptr()
            .add(MEMORY_MAP_GPA as usize + 2 * core::mem::size_of::<MemoryRegion>())
            .cast::<MemoryRegion>()
            .read_unaligned()
    };
    assert_eq!(usable.kind, MemoryKind::Usable);
    assert_eq!(usable.start, plan.usable_start_gpa);
    assert_eq!(usable.len, plan.usable_bytes);
}

#[test]
fn malformed_low_address_non_exec_and_overlapping_elves_are_rejected() {
    // Low-half segment must be rejected.
    let low_elf = build_synthetic_elf(&[(0x0010_0000, 5, &[0xF4], 0x1000)], 0x0010_0000);
    assert!(plan_candidate_kernel(&low_elf).is_err());

    // Entry point outside PF_X segment must be rejected.
    let non_exec = build_synthetic_elf(
        &[(KERNEL_VIRT_BASE + 0x1000, 4, &[0xF4], 0x1000)],
        KERNEL_VIRT_BASE + 0x1000,
    );
    assert!(plan_candidate_kernel(&non_exec).is_err());

    // Overlapping PT_LOAD segments must be rejected.
    let overlap = build_synthetic_elf(
        &[
            (KERNEL_VIRT_BASE + 0x1000, 5, &[0x90], 0x2000),
            (KERNEL_VIRT_BASE + 0x2000, 6, &[0x00], 0x2000),
        ],
        KERNEL_VIRT_BASE + 0x1000,
    );
    assert!(plan_candidate_kernel(&overlap).is_err());

    // Segment colliding with stack guard page must be rejected.
    let guard_hit = build_synthetic_elf(
        &[(KERNEL_STACK_BOTTOM - 0x1000, 5, &[0x90], 0x2000)],
        KERNEL_STACK_BOTTOM - 0x1000,
    );
    assert!(plan_candidate_kernel(&guard_hit).is_err());
}

#[test]
fn candidate_exit_verdicts_classify_pass_panic_fault_timeout_and_leak() {
    assert_eq!(
        evaluate_candidate_exit(
            VMEXIT_VMMCALL,
            CANDIDATE_GUEST_OK_VMMCALL,
            "[CANDIDATE_GUEST_OK] ram_mib=64\n",
            false,
            true,
        ),
        CandidateGuestVerdict::Passed { marker_seen: true }
    );
    assert!(matches!(
        evaluate_candidate_exit(
            VMEXIT_VMMCALL,
            CANDIDATE_GUEST_PANIC_VMMCALL,
            "CRANOS CANDIDATE PANIC",
            false,
            true,
        ),
        CandidateGuestVerdict::Failed { .. }
    ));
    assert!(matches!(
        evaluate_candidate_exit(VMEXIT_SHUTDOWN, 0, "", false, true),
        CandidateGuestVerdict::Failed { .. }
    ));
    assert!(matches!(
        evaluate_candidate_exit(VMEXIT_EXCP_DF, 0, "", false, true),
        CandidateGuestVerdict::Failed { .. }
    ));
    assert!(matches!(
        evaluate_candidate_exit(VMEXIT_HLT, 0, "", false, true),
        CandidateGuestVerdict::Failed { .. }
    ));
    assert!(matches!(
        evaluate_candidate_exit(VMEXIT_VMMCALL, CANDIDATE_GUEST_OK_VMMCALL, "", true, true),
        CandidateGuestVerdict::Failed { .. }
    ));
    assert!(matches!(
        evaluate_candidate_exit(VMEXIT_VMMCALL, CANDIDATE_GUEST_OK_VMMCALL, "", false, false),
        CandidateGuestVerdict::Failed { .. }
    ));
}
