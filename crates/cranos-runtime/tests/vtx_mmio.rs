use cranos_runtime::vtx_ept::*;
use cranos_runtime::vtx_mmio::*;

fn realistic_intel_caps() -> VmxCapabilities {
    let ctl = |must1: u32, may1: u32| (u64::from(may1) << 32) | u64::from(must1);
    VmxCapabilities::from_msrs(VmxMsrSnapshot {
        feature_control: FEATURE_CONTROL_LOCK | FEATURE_CONTROL_VMXON_OUTSIDE_SMX,
        vmx_basic: 4u64 | (4096u64 << 32) | (6u64 << 50) | (1u64 << 55),
        pinbased_ctls: ctl(0x0000_0016, 0x0000_007F),
        procbased_ctls: ctl(0x0401_E172, 0xFFF9_FFFE),
        procbased_ctls2: ctl(
            0,
            PROC2_ENABLE_EPT
                | PROC2_ENABLE_VPID
                | PROC2_UNRESTRICTED_GUEST
                | PROC2_ENABLE_RDTSCP
                | PROC2_ENABLE_INVPCID,
        ),
        exit_ctls: ctl(0x0003_6DFF, 0x007F_FFFF),
        entry_ctls: ctl(0x0000_11FF, 0x0000_FFFF),
        ept_vpid_cap: EPT_CAP_EXECUTE_ONLY
            | EPT_CAP_PAGE_WALK_4
            | EPT_CAP_MEMORY_TYPE_UC
            | EPT_CAP_MEMORY_TYPE_WB
            | EPT_CAP_2M_PAGES
            | EPT_CAP_1G_PAGES
            | EPT_CAP_INVEPT
            | EPT_CAP_AD_FLAGS
            | EPT_CAP_INVEPT_SINGLE_CONTEXT
            | EPT_CAP_INVEPT_ALL_CONTEXT
            | EPT_CAP_INVVPID
            | EPT_CAP_INVVPID_SINGLE_CONTEXT
            | EPT_CAP_INVVPID_ALL_CONTEXT,
        cr0_fixed0: CR0_PE | CR0_NE | CR0_PG,
        cr0_fixed1: 0xFFFF_FFFF,
        cr4_fixed0: CR4_VMXE,
        cr4_fixed1: 0x0037_FFFF,
    })
    .unwrap()
}

#[test]
fn decodes_x86_64_mmio_loads_stores_movzx_rex_sib_and_rip_relative() {
    // 1. 32-bit store: `mov dword ptr [rbx], eax` => `89 03`
    let m = decode_mmio_insn(&[0x89, 0x03]).unwrap();
    assert!(m.is_write);
    assert_eq!(m.width, MmioWidth::Dword4);
    assert_eq!(m.reg, Some(MmioReg::Rax));
    assert_eq!(m.insn_len, 2);
    assert_eq!(extract_mmio_store(0xFFFF_1234_5678, &m), 0x1234_5678);

    // 2. 32-bit load with disp8: `mov ecx, dword ptr [rbx + 4]` => `8B 4B 04`
    let m = decode_mmio_insn(&[0x8B, 0x4B, 0x04]).unwrap();
    assert!(!m.is_write);
    assert_eq!(m.width, MmioWidth::Dword4);
    assert_eq!(m.dest_width, MmioWidth::Dword4);
    assert_eq!(m.reg, Some(MmioReg::Rcx));
    assert_eq!(m.insn_len, 3);
    // 32-bit load zeroes upper 32 bits of 64-bit GPR.
    assert_eq!(
        apply_mmio_load(0xFFFF_FFFF_0000_0000, 0xDEAD_BEEF, &m),
        0xDEAD_BEEF
    );

    // 3. 64-bit load with REX.W + REX.R + SIB + disp32: `mov r12, [r8 + r9*4 + 0x100]`
    // REX = 0x4F (W=1, R=1, X=1, B=1), op=0x8B, ModRM=0xA4 (mod=2, reg=4->r12, rm=4=SIB), SIB=0x88, disp32=0x100
    let m = decode_mmio_insn(&[0x4F, 0x8B, 0xA4, 0x88, 0x00, 0x01, 0x00, 0x00]).unwrap();
    assert!(!m.is_write);
    assert_eq!(m.width, MmioWidth::Qword8);
    assert_eq!(m.reg, Some(MmioReg::R12));
    assert_eq!(m.insn_len, 8);
    assert_eq!(
        apply_mmio_load(0, 0x0123_4567_89AB_CDEF, &m),
        0x0123_4567_89AB_CDEF
    );

    // 4. 16-bit store with 0x66 prefix + RIP-relative disp32: `mov word ptr [rip + 0x20], r10w`
    // 66 44 89 15 20 00 00 00 (REX.R=1 -> reg=2+8=r10, mod=0, rm=5 -> RIP+disp32)
    let m = decode_mmio_insn(&[0x66, 0x44, 0x89, 0x15, 0x20, 0x00, 0x00, 0x00]).unwrap();
    assert!(m.is_write);
    assert_eq!(m.width, MmioWidth::Word2);
    assert_eq!(m.reg, Some(MmioReg::R10));
    assert_eq!(m.insn_len, 8);

    // 5. 8-bit load & store: `mov al, [rsi]` (`8A 06`) and `mov [rdi], r8b` (`44 88 07`)
    let m8l = decode_mmio_insn(&[0x8A, 0x06]).unwrap();
    assert!(!m8l.is_write && m8l.width == MmioWidth::Byte1 && m8l.reg == Some(MmioReg::Rax));
    assert_eq!(
        apply_mmio_load(0x1122_3344_5566_7700, 0xAA, &m8l),
        0x1122_3344_5566_77AA
    );
    let m8s = decode_mmio_insn(&[0x44, 0x88, 0x07]).unwrap();
    assert!(m8s.is_write && m8s.width == MmioWidth::Byte1 && m8s.reg == Some(MmioReg::R8));
    assert_eq!(m8s.insn_len, 3);

    // 6. Immediate stores: 8-bit (`C6 00 5A`), 16-bit (`66 C7 40 08 34 12`), 64-bit sign-ext (`48 C7 00 FE FF FF FF`)
    let imm8 = decode_mmio_insn(&[0xC6, 0x00, 0x5A]).unwrap();
    assert!(imm8.is_write && imm8.width == MmioWidth::Byte1 && imm8.imm == Some(0x5A));
    assert_eq!(imm8.insn_len, 3);
    assert_eq!(extract_mmio_store(0, &imm8), 0x5A);

    let imm16 = decode_mmio_insn(&[0x66, 0xC7, 0x40, 0x08, 0x34, 0x12]).unwrap();
    assert!(imm16.is_write && imm16.width == MmioWidth::Word2 && imm16.imm == Some(0x1234));
    assert_eq!(imm16.insn_len, 6);

    let imm64 = decode_mmio_insn(&[0x48, 0xC7, 0x00, 0xFE, 0xFF, 0xFF, 0xFF]).unwrap();
    assert!(imm64.is_write && imm64.width == MmioWidth::Qword8);
    assert_eq!(imm64.imm, Some(0xFFFF_FFFF_FFFF_FFFE));
    assert_eq!(imm64.insn_len, 7);

    // 7. MOVZX 8->32 (`0F B6 02`), 8->64 (`4C 0F B6 3B` -> r15), 16->16 (`66 0F B7 00`), 16->32 (`0F B7 4A 0C`)
    let zx8 = decode_mmio_insn(&[0x0F, 0xB6, 0x02]).unwrap();
    assert!(!zx8.is_write && zx8.zero_extend && zx8.width == MmioWidth::Byte1);
    assert_eq!(zx8.dest_width, MmioWidth::Dword4);
    assert_eq!(apply_mmio_load(u64::MAX, 0xFF88, &zx8), 0x88);

    let zx8_64 = decode_mmio_insn(&[0x4C, 0x0F, 0xB6, 0x3B]).unwrap();
    assert_eq!(zx8_64.reg, Some(MmioReg::R15));
    assert_eq!(zx8_64.width, MmioWidth::Byte1);
    assert_eq!(zx8_64.dest_width, MmioWidth::Qword8);
    assert_eq!(apply_mmio_load(u64::MAX, 0xAB, &zx8_64), 0xAB);

    let zx16_16 = decode_mmio_insn(&[0x66, 0x0F, 0xB7, 0x00]).unwrap();
    assert_eq!(zx16_16.width, MmioWidth::Word2);
    assert_eq!(zx16_16.dest_width, MmioWidth::Word2);
    assert_eq!(
        apply_mmio_load(0xABCD_EF01_2345_0000, 0x7788, &zx16_16),
        0xABCD_EF01_2345_7788
    );

    let zx16_32 = decode_mmio_insn(&[0x0F, 0xB7, 0x4A, 0x0C]).unwrap();
    assert_eq!(zx16_32.reg, Some(MmioReg::Rcx));
    assert_eq!(zx16_32.insn_len, 4);

    // 8. Fail-closed rejections: empty, truncated, reg-to-reg, LOCK/REP, unsupported opcode, bad /ext, AH/BH.
    assert_eq!(decode_mmio_insn(&[]), Err(MmioDecodeError::Empty));
    assert_eq!(decode_mmio_insn(&[0x48]), Err(MmioDecodeError::Truncated));
    assert_eq!(
        decode_mmio_insn(&[0x8B, 0x4B]),
        Err(MmioDecodeError::Truncated)
    );
    assert_eq!(
        decode_mmio_insn(&[0x89, 0xC0]),
        Err(MmioDecodeError::RegisterOperandNotMemory)
    );
    assert_eq!(
        decode_mmio_insn(&[0xF0, 0x89, 0x03]),
        Err(MmioDecodeError::UnsupportedPrefix(0xF0))
    );
    assert_eq!(
        decode_mmio_insn(&[0x90]),
        Err(MmioDecodeError::UnsupportedOpcode(0x90))
    );
    assert_eq!(
        decode_mmio_insn(&[0x0F, 0xA2]),
        Err(MmioDecodeError::UnsupportedTwoByteOpcode(0xA2))
    );
    assert_eq!(
        decode_mmio_insn(&[0xC7, 0x08, 0, 0, 0, 0]),
        Err(MmioDecodeError::UnsupportedModRmExtension(1))
    );
    assert_eq!(
        decode_mmio_insn(&[0x88, 0x20]), // AH without REX
        Err(MmioDecodeError::LegacyHighByteRegUnsupported)
    );
}

#[test]
fn vtx_irq_injector_enforces_priority_window_deferral_and_churn() {
    let mut inj = VtxIrqInjector::new();
    assert!(!inj.has_pending());
    assert_eq!(inj.pending_count(), 0);
    assert_eq!(
        inj.enqueue_external_irq(14),
        Err(VtxIrqError::ReservedExceptionVector(14))
    );

    let open = GuestIrqWindowState {
        guest_rflags: RFLAGS_IF_BIT | 0x2,
        interruptibility_state: 0,
        activity_state: 0,
    };
    let if_closed = GuestIrqWindowState {
        guest_rflags: 0x2,
        interruptibility_state: 0,
        activity_state: 0,
    };
    let sti_shadow = GuestIrqWindowState {
        guest_rflags: RFLAGS_IF_BIT | 0x2,
        interruptibility_state: INTR_BLOCK_STI,
        activity_state: 0,
    };
    let nmi_blocked = GuestIrqWindowState {
        guest_rflags: RFLAGS_IF_BIT | 0x2,
        interruptibility_state: INTR_BLOCK_NMI,
        activity_state: 0,
    };

    assert_eq!(inj.next_action(open), IrqInjectAction::None);

    // Enqueue vectors 0x40 and 0x55 while IF=0 -> defers via RequestInterruptWindow.
    assert_eq!(inj.enqueue_external_irq(0x40), Ok(true));
    assert_eq!(inj.enqueue_external_irq(0x40), Ok(false)); // coalesced
    assert_eq!(inj.enqueue_external_irq(0x55), Ok(true));
    assert_eq!(inj.pending_count(), 2);
    assert_eq!(
        inj.next_action(if_closed),
        IrqInjectAction::RequestInterruptWindow
    );
    assert_eq!(
        inj.next_action(sti_shadow),
        IrqInjectAction::RequestInterruptWindow
    );

    // Enqueue NMI -> NMI takes priority over external IRQs, and respects NMI blocking.
    assert!(inj.enqueue_nmi());
    assert_eq!(
        inj.next_action(nmi_blocked),
        IrqInjectAction::RequestNmiWindow
    );
    let act = inj.next_action(open);
    assert_eq!(
        act,
        IrqInjectAction::Inject {
            info: VmEntryIntrInfo::nmi(),
            more_pending_window_bits: PROC_INTERRUPT_WINDOW_EXITING,
        }
    );
    assert_eq!(VmEntryIntrInfo::nmi().encode(), 0x8000_0202);
    assert_eq!(
        VmEntryIntrInfo::decode(0x8000_0202),
        Some(VmEntryIntrInfo::nmi())
    );

    // Next two open windows drain highest-priority external vector first (0x55 then 0x40).
    let act1 = inj.next_action(open);
    let expected_55 = VmEntryIntrInfo::external_irq(0x55).unwrap();
    assert_eq!(expected_55.encode(), 0x8000_0055);
    assert_eq!(
        act1,
        IrqInjectAction::Inject {
            info: expected_55,
            more_pending_window_bits: PROC_INTERRUPT_WINDOW_EXITING,
        }
    );

    // Simulate aborted VM-entry delivery re-queueing 0x55 cleanly without dropping it.
    inj.requeue_aborted_injection(expected_55);
    assert_eq!(
        inj.next_action(open),
        IrqInjectAction::Inject {
            info: expected_55,
            more_pending_window_bits: PROC_INTERRUPT_WINDOW_EXITING,
        }
    );

    assert_eq!(
        inj.next_action(open),
        IrqInjectAction::Inject {
            info: VmEntryIntrInfo::external_irq(0x40).unwrap(),
            more_pending_window_bits: 0,
        }
    );
    assert_eq!(inj.next_action(open), IrqInjectAction::None);

    // 100-cycle queue churn verifies zero drops or stale state.
    for cycle in 0u8..100 {
        let vec = 32 + (cycle % 200);
        assert_eq!(inj.enqueue_external_irq(vec), Ok(true));
        assert_eq!(
            inj.next_action(if_closed),
            IrqInjectAction::RequestInterruptWindow
        );
        match inj.next_action(open) {
            IrqInjectAction::Inject {
                info,
                more_pending_window_bits: 0,
            } => assert_eq!(info.vector, vec),
            other => panic!("unexpected action on cycle {cycle}: {other:?}"),
        }
    }
    assert!(!inj.has_pending());
}

#[test]
fn vtx_snapshot_crnvtxs1_roundtrips_detects_crc_tamper_and_builds_probe_ram() {
    // Standard IEEE 802.3 CRC32 check vector.
    assert_eq!(crc32_ieee(b"123456789"), 0xCBF4_3926);

    let caps = realistic_intel_caps();
    let vmcs_guest = snapshot_probe_guest_state(&caps).expect("valid snapshot probe guest state");
    assert_eq!(vmcs_guest.idtr_base, VTX_SNAP_IDT_GPA);
    assert_eq!(vmcs_guest.idtr_limit, 0x0FFF);

    let base_snap = VtxGuestSnapshot {
        guest_ram_bytes: VTX_SNAP_RAM_BYTES as u64,
        state: VtxSnapshotGuestState {
            mode: vmcs_guest.mode,
            regs: VtxArchRegs {
                rax: 0x1111_2222_3333_4444,
                rbx: VTX_SNAP_MMIO_GPA,
                rcx: VTX_SNAP_MMIO_EXPECTED_READ as u64,
                rdx: 0x99,
                rsi: 0xAA,
                rdi: 0x45,
                rbp: 0xBB,
                r8: 8,
                r9: 9,
                r10: 10,
                r11: 11,
                r12: 12,
                r13: 13,
                r14: 14,
                r15: 15,
            },
            rip: VTX_SNAP_CODE_GPA + 64,
            rsp: VTX_SNAP_STACK_TOP_GPA,
            rflags: 0x2,
            cr0: vmcs_guest.cr0,
            cr3: vmcs_guest.cr3,
            cr4: vmcs_guest.cr4,
            dr7: vmcs_guest.dr7,
            ia32_debugctl: vmcs_guest.ia32_debugctl,
            ia32_pat: vmcs_guest.ia32_pat,
            ia32_efer: vmcs_guest.ia32_efer,
            sysenter_cs: 0,
            sysenter_esp: 0,
            sysenter_eip: 0,
            es: vmcs_guest.es,
            cs: vmcs_guest.cs,
            ss: vmcs_guest.ss,
            ds: vmcs_guest.ds,
            fs: vmcs_guest.fs,
            gs: vmcs_guest.gs,
            ldtr: vmcs_guest.ldtr,
            tr: vmcs_guest.tr,
            gdtr_base: vmcs_guest.gdtr_base,
            gdtr_limit: vmcs_guest.gdtr_limit,
            idtr_base: vmcs_guest.idtr_base,
            idtr_limit: vmcs_guest.idtr_limit,
            activity_state: 0,
            interruptibility_state: 0,
            pending_irqs: [0, 1u64 << 5, 0, 0],
            pending_nmi: false,
        },
        dirty_4k_gpas: vec![VTX_SNAP_SCRATCH_GPA],
        dirty_2m_gpas: vec![0],
    };

    let encoded = base_snap.encode();
    assert_eq!(&encoded[0..8], &VTX_SNAPSHOT_MAGIC);
    let decoded = VtxGuestSnapshot::decode(&encoded).expect("valid CRNVTXS1 roundtrip");
    assert_eq!(decoded, base_snap);
    assert_eq!(decoded.state.to_vmcs_guest_state().validate(&caps), Ok(()));

    // Flipping any payload byte fails closed with ChecksumMismatch.
    let mut tampered = encoded.clone();
    tampered[28] ^= 0x01;
    assert!(matches!(
        VtxGuestSnapshot::decode(&tampered),
        Err(VtxSnapshotError::ChecksumMismatch { .. })
    ));

    // Corrupt magic or truncated buffer fails closed.
    let mut bad_magic = encoded.clone();
    bad_magic[0] = b'X';
    assert_eq!(
        VtxGuestSnapshot::decode(&bad_magic),
        Err(VtxSnapshotError::InvalidMagic)
    );
    assert_eq!(
        VtxGuestSnapshot::decode(&encoded[..10]),
        Err(VtxSnapshotError::TooShort)
    );

    // CoW fork dirty-page diff isolates only newly dirtied pages.
    let mut fork_snap = base_snap.clone();
    fork_snap.dirty_4k_gpas.push(0x0002_0000);
    let diff = base_snap.diff_dirty_pages(&fork_snap);
    assert_eq!(diff.new_dirty_4k_gpas, vec![0x0002_0000]);
    assert!(diff.new_dirty_2m_gpas.is_empty());
    assert_eq!(diff.total_new_dirty_bytes(), 4096);

    // Verify guest snapshot probe RAM layout (4-GiB guest page tables, IDT gate 0x45, code & ISR).
    let mut ram = vec![0u8; VTX_SNAP_RAM_BYTES];
    populate_vtx_snapshot_probe_ram(&mut ram).unwrap();
    let gate_off = (VTX_SNAP_IDT_GPA as usize) + (VTX_SNAP_IRQ_VECTOR as usize) * 16;
    assert_eq!(
        u16::from_le_bytes(ram[gate_off..gate_off + 2].try_into().unwrap()),
        (VTX_SNAP_ISR_GPA & 0xFFFF) as u16
    );
    assert_eq!(ram[gate_off + 5], 0x8E);
    // Verify MMIO instructions embedded in VTX_SNAP_GUEST_CODE decode cleanly!
    let mmio_wr = decode_mmio_insn(&VTX_SNAP_GUEST_CODE[10..]).unwrap();
    assert!(
        mmio_wr.is_write && mmio_wr.width == MmioWidth::Dword4 && mmio_wr.reg == Some(MmioReg::Rax)
    );
    assert_eq!(mmio_wr.insn_len, 2);
    let mmio_rd = decode_mmio_insn(&VTX_SNAP_GUEST_CODE[12..]).unwrap();
    assert!(
        !mmio_rd.is_write
            && mmio_rd.width == MmioWidth::Dword4
            && mmio_rd.reg == Some(MmioReg::Rcx)
    );
    assert_eq!(mmio_rd.insn_len, 3);
}
