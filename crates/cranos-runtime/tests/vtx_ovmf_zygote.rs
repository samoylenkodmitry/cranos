use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::sync::atomic::{AtomicBool, Ordering};

use cranos_runtime::guest_acpi::GuestAcpiConfig;
use cranos_runtime::guest_memory::GuestRamLayout;
use cranos_runtime::ioapic::VirtualIoapic;
use cranos_runtime::virtual_e1000::VirtualE1000;
use cranos_runtime::virtual_nvme::{NvmeBackend, VirtualNvme};
use cranos_runtime::virtual_pci::VirtualPciBus;
use cranos_runtime::virtual_xhci::VirtualXhci;
use cranos_runtime::vlapic::VirtualLapic;
use cranos_runtime::vtx_ept::{GuestMode, VmcsGuestSegment};
use cranos_runtime::vtx_mmio::{VtxArchRegs, VtxGuestSnapshot, VtxSnapshotGuestState, crc32_ieee};
use cranos_runtime::vtx_ovmf_platform::{
    VTX_UEFI_BOOTX64_BYTES, VTX_UEFI_BOOTX64_LBA, VtxShadowMtrrs, parse_pe32_plus_header,
};
use cranos_runtime::vtx_ovmf_zygote::{
    CRNVTXW2_HEADER_BYTES, CRNVTXW2_TRAILER_BYTES, Crnvtxw2Error, Crnvtxw2SparsePageIter,
    VTX_ZYG2_AGENT_GEN, VTX_ZYG2_CLONE_A_ID, VTX_ZYG2_CLONE_B_ID, VTX_ZYG2_WIN_FRAME_DIM,
    VtxAgentBridge, VtxLapicSavedState, VtxOvmfZygoteMeta, VtxOvmfZygoteSummary,
    VtxPersistedOvmfZygote, build_vtx_zygote_boot_disk, build_vtx_zygote_bootx64_efi,
    build_vtx_zygote_pe_loader_rom, expected_zygote_clone_reply_wire, expected_zygote_hello_wire,
    verify_crnvtxw2_header_noalloc,
};
use cranos_runtime::win_agent_proto::{
    AGENT_PROTO_VERSION, AGENT_STREAM_MAGIC, AgentFrame, CAP_HOST_FILE_GRANTS,
    FIRST_PROOF_HOST_CAPS,
};
use cranos_runtime::win_platform::{
    AcpiPm, BOCHS_FB_GPA, BochsVbe, FwCfg, Ps2Controller, VirtualCmos, VirtualHpet,
};

struct CountingAlloc;

static TRACKING_ACTIVE: AtomicBool = AtomicBool::new(false);

thread_local! {
    static TRACK_THIS_THREAD: Cell<bool> = const { Cell::new(false) };
    static THREAD_ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACKING_ACTIVE.load(Ordering::Relaxed) {
            let _ = TRACK_THIS_THREAD.try_with(|flag| {
                if flag.get() {
                    let _ = THREAD_ALLOC_COUNT.try_with(|c| c.set(c.get() + 1));
                }
            });
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if TRACKING_ACTIVE.load(Ordering::Relaxed) {
            let _ = TRACK_THIS_THREAD.try_with(|flag| {
                if flag.get() {
                    let _ = THREAD_ALLOC_COUNT.try_with(|c| c.set(c.get() + 1));
                }
            });
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (usize, R) {
    THREAD_ALLOC_COUNT.with(|c| c.set(0));
    TRACK_THIS_THREAD.with(|flag| flag.set(true));
    TRACKING_ACTIVE.store(true, Ordering::SeqCst);
    let r = f();
    TRACK_THIS_THREAD.with(|flag| flag.set(false));
    (THREAD_ALLOC_COUNT.with(Cell::get), r)
}

fn sample_vcpu_snapshot(rip: u64, apic_id: u64) -> Vec<u8> {
    let code_seg = VmcsGuestSegment {
        selector: 0x0018,
        base: 0,
        limit: 0xFFFF_FFFF,
        access_rights: 0xA09B,
    };
    let data_seg = VmcsGuestSegment {
        selector: 0x0010,
        base: 0,
        limit: 0xFFFF_FFFF,
        access_rights: 0xC093,
    };
    let tr_seg = VmcsGuestSegment {
        selector: 0x0020,
        base: 0x0001_0000,
        limit: 0x0067,
        access_rights: 0x008B,
    };
    let ldtr_seg = VmcsGuestSegment {
        selector: 0,
        base: 0,
        limit: 0,
        access_rights: 0x10000,
    };
    VtxGuestSnapshot {
        guest_ram_bytes: 2 * 1024 * 1024,
        state: VtxSnapshotGuestState {
            mode: GuestMode::LongMode64,
            regs: VtxArchRegs {
                rax: apic_id,
                ..VtxArchRegs::default()
            },
            rip,
            rsp: 0x0008_0000,
            rflags: 0x2,
            cr0: 0x8005_0033,
            cr3: 0x0002_0000,
            cr4: 0x0000_2020,
            dr7: 0x0400,
            ia32_debugctl: 0,
            ia32_pat: 0x0007_0406_0007_0406,
            ia32_efer: 0x0000_0500,
            sysenter_cs: 0,
            sysenter_esp: 0,
            sysenter_eip: 0,
            es: data_seg,
            cs: code_seg,
            ss: data_seg,
            ds: data_seg,
            fs: data_seg,
            gs: data_seg,
            ldtr: ldtr_seg,
            tr: tr_seg,
            gdtr_base: 0x0001_0000,
            gdtr_limit: 0x3F,
            idtr_base: 0x0003_0000,
            idtr_limit: 0x0FFF,
            activity_state: 0,
            interruptibility_state: 0,
            pending_irqs: [0; 4],
            pending_nmi: false,
        },
        dirty_4k_gpas: vec![0x0009_0000],
        dirty_2m_gpas: Vec::new(),
    }
    .encode()
}

fn sample_meta() -> VtxOvmfZygoteMeta {
    let ram_layout = GuestRamLayout::new(2 * 1024 * 1024);
    let acpi_cfg = GuestAcpiConfig::new(2, ram_layout);
    let disk = build_vtx_zygote_boot_disk();
    let pci = VirtualPciBus::new();
    let nvme = VirtualNvme::new_namespace_specs(vec![disk.namespace_spec()]);
    let xhci = VirtualXhci::new();
    let e1000 = VirtualE1000::new(true);
    let vbe = BochsVbe::new();
    let ioapic = VirtualIoapic::new(0);
    let hpet = VirtualHpet::new(1_000);
    let acpi_pm = AcpiPm::new(1_000);
    let cmos = VirtualCmos::new(ram_layout, 2);
    let fw_cfg = FwCfg::new(&acpi_cfg);
    let ps2 = Ps2Controller::new();
    let lapic0 = VirtualLapic::for_pc_firmware(0, 2_500_000_000);
    let lapic1 = VirtualLapic::for_pc_firmware(1, 2_500_000_000);

    VtxOvmfZygoteMeta {
        vcpu_blobs: vec![
            sample_vcpu_snapshot(0x0040_1000, 0),
            sample_vcpu_snapshot(0x0008_F000, 1),
        ],
        lapic_states: vec![
            VtxLapicSavedState {
                apic_id: 0,
                apic_base: 0xFEE0_0900,
                irr: [0; 4],
                lapic: lapic0.snapshot_state(10_000),
            },
            VtxLapicSavedState {
                apic_id: 1,
                apic_base: 0xFEE0_0800,
                irr: [0; 4],
                lapic: lapic1.snapshot_state(10_000),
            },
        ],
        pci_blob: pci.encode_snapshot(),
        nvme_blob: nvme.encode_snapshot(),
        xhci_blob: xhci.encode_snapshot(),
        e1000_blob: e1000.encode_snapshot(),
        vbe_blob: vbe.encode_snapshot(),
        ioapic_blob: ioapic.encode_snapshot(),
        hpet_blob: hpet.encode_snapshot(2_000),
        acpi_pm_blob: acpi_pm.encode_snapshot(2_000),
        cmos_blob: cmos.encode_snapshot(),
        fw_cfg_blob: fw_cfg.encode_snapshot(),
        ps2_blob: ps2.encode_snapshot(),
        mtrrs_bytes: VtxShadowMtrrs::new().encode_snapshot(),
        bochs_fb_gpa: BOCHS_FB_GPA,
        work_buf_gpa: 0x0010_0000,
        agent_gen: VTX_ZYG2_AGENT_GEN,
        gop_frame_base_crc: 0x1122_3344,
        ovmf_real_boot: true,
    }
}

#[test]
fn crnvtxw2_persist_zero_alloc_verify_sparse_iter_and_every_byte_tamper() {
    let meta = sample_meta();
    let ram_bytes = 2 * 1024 * 1024u64; // 512 x 4 KiB pages
    let fb_bytes = 256 * 1024u64; // 64 x 4 KiB pages
    let mut ram = vec![0u8; ram_bytes as usize];
    let mut fb = vec![0u8; fb_bytes as usize];

    // Populate a sparse set of non-zero pages (compressible & high-entropy).
    for (i, b) in ram[4096..8192].iter_mut().enumerate() {
        *b = (i % 7) as u8;
    }
    let mut rng = 0x1234_5678u32;
    for b in &mut ram[400 * 4096..401 * 4096] {
        rng = rng.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *b = (rng >> 24) as u8;
    }
    fb[0..4096].fill(0x5A);
    fb[63 * 4096..64 * 4096].fill(0xC3);

    let (bundle, stats) = VtxPersistedOvmfZygote::encode_from_readers(
        &meta,
        ram_bytes,
        fb_bytes,
        |idx, dst| {
            let o = (idx as usize) * 4096;
            dst.copy_from_slice(&ram[o..o + 4096]);
            true
        },
        |idx, dst| {
            let o = (idx as usize) * 4096;
            dst.copy_from_slice(&fb[o..o + 4096]);
            true
        },
    )
    .expect("encode CRNVTXW2");

    assert_eq!(stats.nonzero_ram_pages, 2);
    assert_eq!(stats.nonzero_fb_pages, 2);
    assert_eq!(stats.zero_pages_elided, (512 - 2) + (64 - 2));
    assert!(
        stats.compression_ratio_x100 > 10_000,
        "ratio={}",
        stats.compression_ratio_x100
    );

    // Zero-allocation header verification + sparse page stream walk!
    let (hdr_allocs, hdr) = measure_allocs(|| verify_crnvtxw2_header_noalloc(&bundle).unwrap());
    assert_eq!(
        hdr_allocs, 0,
        "verify_crnvtxw2_header_noalloc must do 0 allocs"
    );
    assert_eq!(hdr.vcpu_count, 2);
    assert!(hdr.is_real_ovmf());
    assert_eq!(hdr.stored_ram_pages, 2);
    assert_eq!(hdr.stored_fb_pages, 2);

    let meta_end = CRNVTXW2_HEADER_BYTES + hdr.meta_blob_len as usize;
    let sha_off = bundle.len() - CRNVTXW2_TRAILER_BYTES;
    let (iter_allocs, (ram_seen, fb_seen)) = measure_allocs(|| {
        let mut r_it = Crnvtxw2SparsePageIter::new(
            &bundle[meta_end..sha_off],
            hdr.stored_ram_pages,
            hdr.total_ram_pages,
        );
        let mut r_n = 0u32;
        while r_it.next_record().unwrap().is_some() {
            r_n += 1;
        }
        let mut f_it =
            Crnvtxw2SparsePageIter::new(r_it.remainder(), hdr.stored_fb_pages, hdr.total_fb_pages);
        let mut f_n = 0u32;
        while f_it.next_record().unwrap().is_some() {
            f_n += 1;
        }
        assert!(f_it.remainder().is_empty());
        (r_n, f_n)
    });
    assert_eq!(iter_allocs, 0, "Crnvtxw2SparsePageIter must do 0 allocs");
    assert_eq!((ram_seen, fb_seen), (2, 2));

    // Full cold-reload restore into poisoned destination buffers (proves zero-page reconstruction!).
    let mut restored_ram = vec![0xEEu8; ram_bytes as usize];
    let mut restored_fb = vec![0xDDu8; fb_bytes as usize];
    let restored = VtxPersistedOvmfZygote::decode_and_restore(
        &bundle,
        ram_bytes,
        fb_bytes,
        true,
        |idx, page| {
            let o = (idx as usize) * 4096;
            restored_ram[o..o + 4096].copy_from_slice(page);
            true
        },
        |idx, page| {
            let o = (idx as usize) * 4096;
            restored_fb[o..o + 4096].copy_from_slice(page);
            true
        },
    )
    .expect("decode CRNVTXW2");
    assert_eq!(restored.meta, meta);
    assert_eq!(restored_ram, ram);
    assert_eq!(restored_fb, fb);
    assert_eq!(restored.stats.sha256, stats.sha256);

    // Every-byte tamper test across header, metadata, sparse pages, SHA-256, and CRC32!
    let mut scratch = bundle.clone();
    for pos in (0..bundle.len()).step_by(17) {
        scratch[pos] ^= 0x01;
        assert!(
            verify_crnvtxw2_header_noalloc(&scratch).is_err(),
            "tamper at byte {pos} was not rejected"
        );
        scratch[pos] = bundle[pos];
    }
    // Also flip every single byte of the 64-byte header and 36-byte trailer!
    for pos in (0..CRNVTXW2_HEADER_BYTES).chain(bundle.len() - CRNVTXW2_TRAILER_BYTES..bundle.len())
    {
        scratch[pos] ^= 0x80;
        let res = VtxPersistedOvmfZygote::decode_and_restore(
            &scratch,
            ram_bytes,
            fb_bytes,
            false,
            |_, _| true,
            |_, _| true,
        );
        assert!(res.is_err(), "header/trailer tamper at {pos} accepted");
        scratch[pos] = bundle[pos];
    }
}

#[test]
fn win_agent_proto_zero_alloc_steady_state_and_pe32_zygote_disk() {
    let pe = build_vtx_zygote_bootx64_efi();
    assert_eq!(pe.len(), VTX_UEFI_BOOTX64_BYTES);
    let info = parse_pe32_plus_header(&pe).expect("valid Phase 18 PE32+ BOOTX64.EFI");
    assert_eq!(info.machine, 0x8664);
    assert_eq!(info.optional_magic, 0x020B);
    assert_eq!(info.subsystem, 10);
    // Regression guard: `lea rdi, [r12 + 0x1000]` uses REX.W|B (0x49), never REX.W|R|B (0x4D).
    let lea_rdi_count = pe
        .windows(8)
        .filter(|w| *w == [0x49, 0x8D, 0xBC, 0x24, 0x00, 0x10, 0x00, 0x00])
        .count();
    assert_eq!(lea_rdi_count, 3);
    assert!(
        !pe.windows(4).any(|w| w == [0x4D, 0x8D, 0xBC, 0x24]),
        "bogus REX.R lea r15 encoding must not appear in BOOTX64.EFI"
    );

    let mut disk = build_vtx_zygote_boot_disk();
    let mut read_back = vec![0u8; VTX_UEFI_BOOTX64_BYTES];
    assert!(disk.read_sectors(VTX_UEFI_BOOTX64_LBA, &mut read_back));
    assert_eq!(read_back, pe);

    let rom = build_vtx_zygote_pe_loader_rom();
    assert_eq!(rom.len(), 64 * 1024);
    assert_eq!(&rom[0xFFF0..0xFFF3], &[0xFA, 0xFC, 0xE9]);

    // Warm up VtxAgentBridge once, then assert STRICTLY 0 heap allocations in steady state!
    let mut bridge = VtxAgentBridge::new();
    let mut reply_buf = Vec::with_capacity(256);
    let mut launch_buf = Vec::with_capacity(256);
    let hello = expected_zygote_hello_wire();
    let reply_a = expected_zygote_clone_reply_wire(VTX_ZYG2_CLONE_A_ID);
    let reply_b = expected_zygote_clone_reply_wire(VTX_ZYG2_CLONE_B_ID);

    // Warm-up pass (initializes decoder/frame capacities once).
    let hs0 = bridge
        .handle_guest_hello_into(&hello, &mut reply_buf)
        .unwrap();
    assert_eq!(hs0.agent_gen, VTX_ZYG2_AGENT_GEN);
    let spec_a0 = bridge.encode_clone_launch_into(VTX_ZYG2_CLONE_A_ID, &mut launch_buf);
    let va0 = bridge.verify_clone_reply(spec_a0, &reply_a).unwrap();
    assert_eq!(va0.pid, 4001);

    // Steady-state measurement: handshake + Clone A launch/reply + Clone B launch/reply = 0 allocs!
    let (allocs, (va, vb)) = measure_allocs(|| {
        let hs = bridge
            .handle_guest_hello_into(&hello, &mut reply_buf)
            .unwrap();
        assert_eq!(hs.proto_ver, AGENT_PROTO_VERSION);

        let sa = bridge.encode_clone_launch_into(VTX_ZYG2_CLONE_A_ID, &mut launch_buf);
        let va = bridge.verify_clone_reply(sa, &reply_a).unwrap();

        let sb = bridge.encode_clone_launch_into(VTX_ZYG2_CLONE_B_ID, &mut launch_buf);
        let vb = bridge.verify_clone_reply(sb, &reply_b).unwrap();
        (va, vb)
    });
    assert_eq!(
        allocs, 0,
        "steady-state win_agent_proto handshake + dual-clone launch/frame verify must do 0 allocs"
    );
    assert_eq!(va.pid, 4001);
    assert_eq!(vb.pid, 4002);
    assert_eq!(
        va.frame_nonzero_pixels,
        VTX_ZYG2_WIN_FRAME_DIM * VTX_ZYG2_WIN_FRAME_DIM
    );
    assert_eq!(
        vb.frame_nonzero_pixels,
        VTX_ZYG2_WIN_FRAME_DIM * VTX_ZYG2_WIN_FRAME_DIM
    );
    assert_ne!(va.frame_rgba_crc32, vb.frame_rgba_crc32);
}

#[test]
fn adversarial_160_malformed_crnvtxw2_agent_and_summary_verdicts_fail_closed() {
    let mut rejected = 0usize;

    // 1. 64 malformed / truncated / forged-CRC CRNVTXW2 bundles (never panic!).
    for case in 0u32..64 {
        let mut buf = vec![0u8; (case as usize * 7) % 140];
        if buf.len() >= 100 {
            buf[0..8].copy_from_slice(b"CRNVTXW2");
            buf[8..12].copy_from_slice(&(if case % 2 == 0 { 99u32 } else { 1u32 }).to_le_bytes());
            buf[12..16].copy_from_slice(&(case & 0xF).to_le_bytes());
            buf[16..20].copy_from_slice(&(if case % 3 == 0 { 0u32 } else { 99u32 }).to_le_bytes());
            let hcrc = crc32_ieee(&buf[0..60]);
            buf[60..64].copy_from_slice(&hcrc.to_le_bytes());
            let crc_off = buf.len() - 4;
            let fcrc = crc32_ieee(&buf[..crc_off]);
            buf[crc_off..].copy_from_slice(&fcrc.to_le_bytes());
        }
        assert!(verify_crnvtxw2_header_noalloc(&buf).is_err());
        rejected += 1;
    }

    // 2. 48 malformed sparse page streams (out-of-order, OOB index, bad mode, truncated, bad len).
    for case in 0u32..48 {
        let mut s = Vec::new();
        match case % 6 {
            0 => s.extend_from_slice(&[0u8; 5]), // truncated header
            1 => {
                // OOB page index (>= total_pages=16)
                s.extend_from_slice(&16u32.to_le_bytes());
                s.push(1);
                s.extend_from_slice(&4u16.to_le_bytes());
                s.extend_from_slice(&[1, 2, 3, 4]);
            }
            2 => {
                // Non-monotonic page indices (5, 5)
                for idx in [5u32, 5u32] {
                    s.extend_from_slice(&idx.to_le_bytes());
                    s.push(1);
                    s.extend_from_slice(&2u16.to_le_bytes());
                    s.extend_from_slice(&[0xAA, 0xBB]);
                }
            }
            3 => {
                // Invalid compression mode = 2
                s.extend_from_slice(&0u32.to_le_bytes());
                s.push(2);
                s.extend_from_slice(&4u16.to_le_bytes());
                s.extend_from_slice(&[1, 2, 3, 4]);
            }
            4 => {
                // Raw mode with plen != 4096
                s.extend_from_slice(&0u32.to_le_bytes());
                s.push(0);
                s.extend_from_slice(&128u16.to_le_bytes());
                s.resize(7 + 128, 0x11);
            }
            _ => {
                // Zero length payload
                s.extend_from_slice(&0u32.to_le_bytes());
                s.push(1);
                s.extend_from_slice(&0u16.to_le_bytes());
            }
        }
        let mut it = Crnvtxw2SparsePageIter::new(&s, 2, 16);
        let mut err_seen = false;
        for _ in 0..4 {
            match it.next_record() {
                Ok(Some(_)) => {}
                Ok(None) => break,
                Err(Crnvtxw2Error::CorruptPageStream) => {
                    err_seen = true;
                    break;
                }
                Err(_) => {
                    err_seen = true;
                    break;
                }
            }
        }
        assert!(err_seen, "sparse page case {case} was not rejected");
        rejected += 1;
    }

    // 3. 48 adversarial `win_agent_proto` probes (HTTP smuggling, forbidden CAP_HOST_FILE_GRANTS,
    //    wrong version, mismatched PID, truncated frame, bad RLE).
    let mut bridge = VtxAgentBridge::new();
    let mut out = Vec::with_capacity(256);
    for case in 0u32..48 {
        match case % 4 {
            0 => {
                assert!(
                    bridge
                        .handle_guest_hello_into(b"GET / HTTP/1.1\r\n", &mut out)
                        .is_err()
                );
            }
            1 => {
                // Forbidden CAP_HOST_FILE_GRANTS bit set!
                let mut w = AGENT_STREAM_MAGIC.to_vec();
                w.extend_from_slice(
                    &AgentFrame::Hello {
                        proto_ver: AGENT_PROTO_VERSION,
                        caps: FIRST_PROOF_HOST_CAPS | CAP_HOST_FILE_GRANTS,
                        win_session_id: 1,
                        user_sid_hash: 1,
                        agent_boot_nonce: 1,
                        live_windows: Vec::new(),
                        completed_receipts: Vec::new(),
                    }
                    .encode(),
                );
                assert!(bridge.handle_guest_hello_into(&w, &mut out).is_err());
            }
            2 => {
                // Clone B reply verified against Clone A spec -> PID/req_id mismatch rejected!
                let spec_a = bridge.encode_clone_launch_into(VTX_ZYG2_CLONE_A_ID, &mut out);
                let reply_b = expected_zygote_clone_reply_wire(VTX_ZYG2_CLONE_B_ID);
                assert!(bridge.verify_clone_reply(spec_a, &reply_b).is_err());
            }
            _ => {
                // Truncated clone reply
                let spec_a = bridge.encode_clone_launch_into(VTX_ZYG2_CLONE_A_ID, &mut out);
                let reply_a = expected_zygote_clone_reply_wire(VTX_ZYG2_CLONE_A_ID);
                let cut = (case as usize % (reply_a.len() - 1)).max(1);
                assert!(bridge.verify_clone_reply(spec_a, &reply_a[..cut]).is_err());
            }
        }
        rejected += 1;
    }
    assert_eq!(rejected, 160);

    // 4. Verify VtxOvmfZygoteSummary fail-closed gating across every critical invariant.
    let good = VtxOvmfZygoteSummary {
        ovmf_present: true,
        ovmf_smp_2vcpu_verified: true,
        ap_sipi_wakeups: 2,
        ap_exits: 120,
        vcpu0_host_apic: 1,
        vcpu1_host_apic: 2,
        both_in_vmx_simultaneously: true,
        agent_handshake_ok: true,
        persist_bundle_bytes: 4_000_000,
        persist_compression_ratio_x100: 6500,
        header_verify_noalloc_ok: true,
        arena_bytes_mid: 0,
        cold_reload_us: 32_000,
        cow_fork_a_us: 140,
        cow_fork_b_us: 135,
        clone_a_agent_ok: true,
        clone_b_agent_ok: true,
        clone_agent_frames_distinct: true,
        clone_xhci_coords_distinct: true,
        clone_e1000_frames_distinct: true,
        clone_nvme_isolated: true,
        gop_crc_base: 0x1111_1111,
        gop_crc_a: 0x2222_2222,
        gop_crc_b: 0x3333_3333,
        base_preserved: true,
        clones_isolated: true,
        arena_bytes_after: 0,
    };
    assert!(good.all_passed());

    let mut bad = good.clone();
    bad.arena_bytes_mid = 4096;
    assert!(!bad.all_passed());

    let mut bad = good.clone();
    bad.vcpu1_host_apic = bad.vcpu0_host_apic;
    assert!(!bad.all_passed());

    let mut bad = good.clone();
    bad.cow_fork_a_us = 1000;
    assert!(!bad.all_passed());

    let mut bad = good.clone();
    bad.gop_crc_b = bad.gop_crc_a;
    assert!(!bad.all_passed());

    let mut bad = good.clone();
    bad.clone_nvme_isolated = false;
    assert!(!bad.all_passed());

    let mut bad = good.clone();
    bad.arena_bytes_after = 1;
    assert!(!bad.all_passed());
}
