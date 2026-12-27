use std::collections::BTreeMap;
use std::sync::Arc;

use cranos_runtime::guest_acpi::GuestAcpiConfig;
use cranos_runtime::guest_eth::{GUEST_MAC, GuestEthBridge};
use cranos_runtime::guest_memory::GuestRamLayout;
use cranos_runtime::ioapic::VirtualIoapic;
use cranos_runtime::virtual_e1000::VirtualE1000;
use cranos_runtime::virtual_nvme::{
    COW_PAGE_BYTES, CowOverlay, FrozenCowLayer, LayeredCowOverlay, NvmeNamespaceSpec, VirtualNvme,
};
use cranos_runtime::virtual_pci::VirtualPciBus;
use cranos_runtime::virtual_xhci::VirtualXhci;
use cranos_runtime::vlapic::VirtualLapic;
use cranos_runtime::win_platform::{
    AcpiPm, BOCHS_FB_GPA, BochsVbe, FwCfg, HV_X64_MSR_GUEST_OS_ID, HV_X64_MSR_TIME_REF_COUNT,
    HyperVState, Ps2Controller, RtcUtc, VirtualCmos, VirtualHpet,
};
use cranos_runtime::win_snapshot::{
    BinReader, BinWriter, TemplateOrigin, WIN_DISK_HEADER_BYTES, WIN_GUEST_LAYOUT_VERSION,
    WIN_NONCE_KIND_COW, WIN_NONCE_KIND_FB, WIN_NONCE_KIND_MANIFEST, WIN_NONCE_KIND_RAM,
    WIN_STORE_DATA_OFFSET, WIN_STORE_INDEX_BYTES, WIN_VMCB_SAVE_BYTES, WinChunkDesc,
    WinClockAnchor, WinCloneAllocator, WinCowPageDesc, WinDiskHeader, WinSnapshotBlockDevice,
    WinSnapshotError, WinSnapshotManifest, WinSnapshotPayload, WinSnapshotStore,
    WinSourceFingerprint, WinStoreCipher, WinStoreIndex, WinStoreKeyHeader, WinStoreSlot,
    WinVcpuState, decode_disk_header, decode_manifest, decode_store_index, encode_disk_header,
    encode_manifest, encode_store_index, newest_store_index, sha256_bytes, win_block_nonce,
};

struct MemBlockDevice {
    data: Vec<u8>,
    flushes: u64,
    writes_remaining: Option<usize>,
}

fn test_encrypted_key_header() -> WinStoreKeyHeader {
    WinStoreKeyHeader {
        cipher: WinStoreCipher::Aes256GcmKeyWrap,
        key_id: [0x1A; 16],
        reserved: [0u8; 32],
        wrap_nonce: [0x3C; 12],
        wrapped_key: [0x4D; 48],
    }
}

impl MemBlockDevice {
    fn new(bytes: usize) -> Self {
        Self {
            data: vec![0u8; bytes],
            flushes: 0,
            writes_remaining: None,
        }
    }
}

impl WinSnapshotBlockDevice for MemBlockDevice {
    fn capacity_bytes(&self) -> u64 {
        self.data.len() as u64
    }

    fn read_at(&self, offset: u64, dst: &mut [u8]) -> Result<(), &'static str> {
        assert_eq!(
            offset % 4096,
            0,
            "WinSnapshotStore read offset must be 4 KiB-aligned"
        );
        assert_eq!(
            dst.len() % 4096,
            0,
            "WinSnapshotStore read length must be 4 KiB-aligned"
        );
        let start = offset as usize;
        let end = start.checked_add(dst.len()).ok_or("read overflow")?;
        if end > self.data.len() {
            return Err("read out of bounds");
        }
        dst.copy_from_slice(&self.data[start..end]);
        Ok(())
    }

    fn write_at(&mut self, offset: u64, src: &[u8]) -> Result<(), &'static str> {
        assert_eq!(
            offset % 4096,
            0,
            "WinSnapshotStore write offset must be 4 KiB-aligned"
        );
        assert_eq!(
            src.len() % 4096,
            0,
            "WinSnapshotStore write length must be 4 KiB-aligned"
        );
        if let Some(rem) = self.writes_remaining.as_mut() {
            if *rem == 0 {
                return Err("injected write failure");
            }
            *rem -= 1;
        }
        let start = offset as usize;
        let end = start.checked_add(src.len()).ok_or("write overflow")?;
        if end > self.data.len() {
            return Err("write out of bounds");
        }
        self.data[start..end].copy_from_slice(src);
        Ok(())
    }

    fn flush(&mut self) -> Result<(), &'static str> {
        self.flushes += 1;
        Ok(())
    }
}

fn clean_source() -> WinSourceFingerprint {
    WinSourceFingerprint {
        firmware_sha256: sha256_bytes(b"ovmf-test-image-v1"),
        disk_rev_tag: String::from("len=134465208832:hdr=0123456789abcdef"),
        total_sectors: 262_627_361,
        mem_mib: 4096,
        guest_layout_version: WIN_GUEST_LAYOUT_VERSION,
        origin: TemplateOrigin::CleanManagedImage,
    }
}

fn sample_manifest(source: WinSourceFingerprint) -> WinSnapshotManifest {
    let ram_layout = GuestRamLayout::new(4096 << 20);
    let acpi_cfg = GuestAcpiConfig::new(1, ram_layout);
    let capture_boot_ns = 10_000_000_000u64;
    let capture_now_ns = 210_000_000_000u64; // 200 s uptime at capture
    let tsc_hz = 3_500_000_000u64;

    let mut pci = VirtualPciBus::new();
    pci.write_cf8(0x8000_1804);
    let mut vbe = BochsVbe::new();
    vbe.write_index(0x1);
    vbe.write_data(1280);
    vbe.write_index(0x2);
    vbe.write_data(720);
    vbe.write_index(0x3);
    vbe.write_data(32);
    vbe.write_index(0x4);
    vbe.write_data(0x41);

    let nvme = VirtualNvme::new_namespace_specs(vec![NvmeNamespaceSpec::from_identity(
        source.total_sectors,
        b"clean-win11-base",
    )]);
    let xhci = VirtualXhci::new();
    let e1000 = VirtualE1000::new(true);
    let eth_bridge = GuestEthBridge::new(GUEST_MAC);
    let mut ioapic = VirtualIoapic::new(0);
    ioapic.write32(0x00, 0x12);
    ioapic.write32(0x10, 0x0000_0041);

    let mut lapic = VirtualLapic::new(0, tsc_hz);
    lapic.set_x2apic(true);
    let lapic_snap = lapic.snapshot_state(700_000_000_000);

    let mut hpet = VirtualHpet::new(capture_boot_ns);
    hpet.write64(0x010, 1, capture_boot_ns); // enable main counter
    let mut acpi_pm = AcpiPm::new(capture_boot_ns);
    acpi_pm.write_offset(0x02, 1 << 8); // enable power button SCI
    let mut cmos = VirtualCmos::new(ram_layout, 1);
    cmos.write_index(0x0B);
    cmos.write_data(0x06); // 24h binary mode
    let mut hyperv = HyperVState::new(capture_boot_ns, tsc_hz);
    hyperv.write_msr(HV_X64_MSR_GUEST_OS_ID, 0x0001_040A_0000_58B1);
    let mut ps2 = Ps2Controller::new();
    ps2.push_evdev_key(30, true); // held key before capture must NOT leak into clones
    let mut fw_cfg = FwCfg::new(&acpi_cfg);
    fw_cfg.write_selector(0x0019);

    // Populate raw 0xC00 VMCB save area including SYSENTER_CS/ESP/EIP offsets (0x228..0x240).
    let mut vmcb_save = vec![0u8; WIN_VMCB_SAVE_BYTES];
    vmcb_save[0x228..0x230].copy_from_slice(&0x0010u64.to_le_bytes()); // SYSENTER_CS
    vmcb_save[0x230..0x238].copy_from_slice(&0xFFFF_F800_0010_0000u64.to_le_bytes()); // SYSENTER_ESP
    vmcb_save[0x238..0x240].copy_from_slice(&0xFFFF_F800_0020_1234u64.to_le_bytes()); // SYSENTER_EIP
    vmcb_save[0x178..0x180].copy_from_slice(&0xFFFF_F800_1234_5678u64.to_le_bytes()); // RIP

    // Exercise public BinWriter/BinReader for kernel-private legacy_misc_blob (PIC/PIT/A20/MTRRs).
    let mut misc_w = BinWriter::new();
    misc_w.put_u8(0x02); // A20 enabled
    misc_w.put_u64(0x0000_0000_0000_0800); // MTRR_DEF_TYPE
    let legacy_misc_blob = misc_w.into_vec();

    WinSnapshotManifest {
        source,
        clock: WinClockAnchor {
            guest_tsc: 700_000_000_000,
            guest_elapsed_ns: capture_now_ns - capture_boot_ns,
            tsc_hz,
        },
        vcpu: WinVcpuState {
            rax: 0xDEAD_BEEF,
            rbx: 0x1122_3344,
            rsp: 0xFFFF_F800_0001_8000,
            vmcb_save,
            xcr0: 0x7,
            xsave: vec![0xA5; 576],
            tsc_aux: 0,
            spec_ctrl: 1,
            apic_base_msr: 0xFEE0_0D00,
            lapic_irr: [0, 1 << 5, 0, 0],
            halted: true,
            ..WinVcpuState::default()
        },
        lapic: lapic_snap,
        bochs_fb_gpa: BOCHS_FB_GPA,
        fw_varstore: vec![0x5A; 4096],
        pci_blob: pci.encode_snapshot(),
        vbe_blob: vbe.encode_snapshot(),
        nvme_blob: nvme.encode_snapshot(),
        xhci_blob: xhci.encode_snapshot(),
        e1000_blob: e1000.encode_snapshot(),
        eth_bridge_blob: eth_bridge.encode_snapshot(),
        ioapic_blob: ioapic.encode_snapshot(),
        hpet_blob: hpet.encode_snapshot(capture_now_ns),
        acpi_pm_blob: acpi_pm.encode_snapshot(capture_now_ns),
        cmos_blob: cmos.encode_snapshot(),
        hyperv_blob: hyperv.encode_snapshot(capture_now_ns),
        ps2_blob: ps2.encode_snapshot(),
        fw_cfg_blob: fw_cfg.encode_snapshot(),
        legacy_misc_blob,
        ram_chunks: vec![
            WinChunkDesc {
                chunk_idx: 0,
                gpa: 0,
                byte_len: 8192,
                sha256: [0; 32],
            },
            WinChunkDesc {
                chunk_idx: 4,
                gpa: 4 * 0x20_0000,
                byte_len: 8192,
                sha256: [0; 32],
            },
        ],
        fb_chunks: vec![WinChunkDesc {
            chunk_idx: 0,
            gpa: BOCHS_FB_GPA,
            byte_len: 4096,
            sha256: [0; 32],
        }],
        cow_pages: Vec::new(),
    }
}

#[test]
fn all_uefi_windows_devices_and_manifest_roundtrip_with_cold_boot_clock_rebase() {
    let manifest = sample_manifest(clean_source());
    let encoded = encode_manifest(&manifest).unwrap();
    let decoded = decode_manifest(&encoded).unwrap();
    assert_eq!(decoded, manifest);
    assert_eq!(decoded.vcpu.vmcb_save.len(), WIN_VMCB_SAVE_BYTES);
    assert_eq!(
        u64::from_le_bytes(decoded.vcpu.vmcb_save[0x238..0x240].try_into().unwrap()),
        0xFFFF_F800_0020_1234
    );

    // Public BinReader decodes kernel legacy_misc_blob cleanly.
    let mut misc_r = BinReader::new(&decoded.legacy_misc_blob);
    assert_eq!(misc_r.remaining(), 9);
    assert_eq!(misc_r.take_u8().unwrap(), 0x02);
    assert_eq!(misc_r.take_u64().unwrap(), 0x0800);
    misc_r.finish().unwrap();

    // Simulate cold power-on restore at only 54 ms host uptime (much smaller than 200 s capture!).
    let restore_now_ns = 54_000_000u64;
    let restore_host_tsc = 189_000_000u64;
    let tsc_offset = decoded.clock.rebased_tsc_offset(restore_host_tsc);
    assert_eq!(restore_host_tsc.wrapping_add(tsc_offset), 700_000_000_000);

    // Hyper-V TIME_REF_COUNT must continue seamlessly from 200 s (2_000_000_000 * 100ns) forward.
    let hv =
        HyperVState::decode_snapshot(&decoded.hyperv_blob, restore_now_ns, 3_500_000_000).unwrap();
    assert_eq!(
        hv.read_msr(HV_X64_MSR_GUEST_OS_ID, 0, restore_now_ns),
        Some(0x0001_040A_0000_58B1)
    );
    assert_eq!(
        hv.read_msr(HV_X64_MSR_TIME_REF_COUNT, 0, restore_now_ns),
        Some(2_000_000_000)
    );
    assert_eq!(
        hv.read_msr(HV_X64_MSR_TIME_REF_COUNT, 0, restore_now_ns + 500_000_000),
        Some(2_005_000_000)
    );

    // ACPI PM timer must also continue smoothly from 200 s forward and preserve power-button SCI.
    let acpi = AcpiPm::decode_snapshot(&decoded.acpi_pm_blob, restore_now_ns).unwrap();
    assert!(acpi.power_button_enabled());
    let pm_t0 = acpi.read_offset(0x08, restore_now_ns);
    let pm_t1 = acpi.read_offset(0x08, restore_now_ns + 1_000_000_000);
    assert_ne!(pm_t0, pm_t1);

    // HPET main counter (10 MHz) must resume at 2_000_000_000 ticks and advance monotonically.
    let hpet = VirtualHpet::decode_snapshot(&decoded.hpet_blob, restore_now_ns).unwrap();
    assert_eq!(hpet.main_counter(restore_now_ns), 2_000_000_000);
    assert_eq!(hpet.main_counter(restore_now_ns + 1_000_000), 2_000_010_000);

    // CMOS preserves binary mode while answering live wall-clock time on restore.
    let mut cmos = VirtualCmos::decode_snapshot(&decoded.cmos_blob).unwrap();
    cmos.write_index(0x09);
    assert_eq!(
        cmos.read_data(RtcUtc {
            year: 2027,
            month: 1,
            day: 15,
            hour: 9,
            minute: 30,
            second: 5
        }),
        27
    );

    // Every remaining Q35/UEFI device decodes cleanly and preserves its configured state.
    let pci = VirtualPciBus::decode_snapshot(&decoded.pci_blob).unwrap();
    assert_eq!(pci.read_cf8(), 0x8000_1804);
    let vbe = BochsVbe::decode_snapshot(&decoded.vbe_blob).unwrap();
    assert_eq!(
        (vbe.xres, vbe.yres, vbe.bpp, vbe.enable),
        (1280, 720, 32, 0x41)
    );
    let nvme = VirtualNvme::decode_snapshot(&decoded.nvme_blob).unwrap();
    assert_eq!(nvme.encode_snapshot(), decoded.nvme_blob);
    let xhci = VirtualXhci::decode_snapshot(&decoded.xhci_blob).unwrap();
    assert_eq!(xhci.encode_snapshot(), decoded.xhci_blob);
    let e1000 = VirtualE1000::decode_snapshot(&decoded.e1000_blob).unwrap();
    assert!(e1000.link_up());
    let eth = GuestEthBridge::decode_snapshot(&decoded.eth_bridge_blob).unwrap();
    assert_eq!(eth.guest_mac(), GUEST_MAC);
    let mut ioapic = VirtualIoapic::decode_snapshot(&decoded.ioapic_blob).unwrap();
    ioapic.write32(0x00, 0x12);
    assert_eq!(ioapic.read32(0x10), 0x0000_0041);
    let ps2 = Ps2Controller::decode_snapshot(&decoded.ps2_blob).unwrap();
    assert_eq!(ps2.read_status() & 1, 0); // held pre-capture key was cleared cleanly
    let mut fw_cfg = FwCfg::new(&GuestAcpiConfig::new(1, GuestRamLayout::new(4096 << 20)));
    fw_cfg.apply_snapshot(&decoded.fw_cfg_blob).unwrap();
    assert_eq!(fw_cfg.encode_snapshot(), decoded.fw_cfg_blob);
}

#[test]
fn provenance_and_encryption_key_header_gate_personal_windows_snapshots() {
    let mut personal_src = clean_source();
    personal_src.origin = TemplateOrigin::OwnerPersonalWindows;
    assert!(!personal_src.origin.may_share_as_common_base());
    assert!(personal_src.origin.requires_encryption_at_rest());
    assert!(clean_source().origin.may_share_as_common_base());
    assert!(!clean_source().origin.requires_encryption_at_rest());

    // RAM-only provenance gating: OwnerPersonalWindows rejects shared-template use, rejects
    // CleanManagedImage mismatch, and allows isolated owner-private clones in RAM.
    assert_eq!(
        personal_src
            .validate_for_restore(&personal_src, true)
            .unwrap_err(),
        WinSnapshotError::NotShareableTemplate
    );
    assert_eq!(
        personal_src
            .validate_for_restore(&clean_source(), false)
            .unwrap_err(),
        WinSnapshotError::OriginPolicyRejected
    );
    personal_src
        .validate_for_restore(&personal_src, false)
        .unwrap();

    // Open-store WinSnapshotStore MUST refuse writing OwnerPersonalWindows fail-closed (point 110).
    let mut dev = MemBlockDevice::new((WIN_STORE_DATA_OFFSET as usize) + 512 * 1024);
    let payload = WinSnapshotPayload {
        manifest: sample_manifest(personal_src.clone()),
        ram_chunks: vec![vec![0x11; 8192], vec![0x22; 8192]],
        fb_chunks: vec![vec![0x33; 4096]],
        base_cow_layers: BTreeMap::new(),
    };
    assert_eq!(
        WinSnapshotStore::write_all(&mut dev, payload).unwrap_err(),
        WinSnapshotError::EncryptionRequired
    );

    // Point-110 109-byte WinStoreKeyHeader + 165-byte CRANWDSK header + 4 KiB CRANWIDX roundtrip.
    assert_eq!(WIN_DISK_HEADER_BYTES, 165);
    let enc_hdr = test_encrypted_key_header();
    enc_hdr.validate().unwrap();
    let disk_hdr = WinDiskHeader {
        version: 1,
        manifest_len: 4096,
        manifest_sha256: [
            0xAB, 0xCD, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0xEF, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
            0, 0, 0, 0, 0, 0,
        ],
        total_len: 32 * 1024,
        key_header: enc_hdr,
    };
    let encoded_disk_hdr = encode_disk_header(&disk_hdr).unwrap();
    assert_eq!(decode_disk_header(&encoded_disk_hdr).unwrap(), disk_hdr);

    // Non-zero reserved bytes or zero wrapped_key fail closed in WinStoreKeyHeader.
    let mut bad_reserved = enc_hdr;
    bad_reserved.reserved[0] = 1;
    assert!(bad_reserved.validate().is_err());
    let mut bad_empty_key = enc_hdr;
    bad_empty_key.wrapped_key = [0u8; 48];
    assert!(bad_empty_key.validate().is_err());

    // Open-store restore_clone MUST refuse an encrypted CRANWIDX slot fail-closed (must go through sealed.rs).
    let enc_idx = WinStoreIndex {
        generation: 7,
        active: Some(WinStoreSlot {
            half: 0,
            offset: WIN_STORE_DATA_OFFSET,
            byte_len: 32 * 1024,
            manifest_sha256: disk_hdr.manifest_sha256,
            key_header: enc_hdr,
        }),
    };
    let bank = encode_store_index(&enc_idx);
    assert_eq!(decode_store_index(&bank).unwrap(), enc_idx);
    dev.write_at(0, &bank).unwrap();
    let mut alloc = WinCloneAllocator::default();
    assert_eq!(
        WinSnapshotStore::restore_clone(&dev, &personal_src, false, &mut alloc).unwrap_err(),
        WinSnapshotError::EncryptionRequired
    );

    // Big-endian per-block AEAD nonce wire contract (kind: u32 || index: u64).
    assert_eq!(
        win_block_nonce(WIN_NONCE_KIND_MANIFEST, 0),
        [0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 0, 0]
    );
    assert_eq!(
        win_block_nonce(WIN_NONCE_KIND_RAM, 5),
        [0, 0, 0, 2, 0, 0, 0, 0, 0, 0, 0, 5]
    );
    assert_eq!(
        win_block_nonce(WIN_NONCE_KIND_FB, 7),
        [0, 0, 0, 3, 0, 0, 0, 0, 0, 0, 0, 7]
    );
    assert_eq!(
        win_block_nonce(WIN_NONCE_KIND_COW, 0x0102_0304_0506_0708),
        [0, 0, 0, 4, 1, 2, 3, 4, 5, 6, 7, 8]
    );
}

#[test]
fn two_sequential_restores_isolate_ram_slab_cow_deltas_and_identities_while_preserving_source() {
    // 1. Read-only source image (32 KiB = 8 pages) whose SHA-256 must stay immutable throughout.
    let mut source_disk = vec![0u8; 8 * COW_PAGE_BYTES];
    for (i, b) in source_disk.iter_mut().enumerate() {
        *b = (i.wrapping_mul(17).wrapping_add(3)) as u8;
    }
    let orig_source_sha = sha256_bytes(&source_disk);
    let read_source = |off: u64, dst: &mut [u8]| -> bool {
        let start = off as usize;
        dst.copy_from_slice(&source_disk[start..start + dst.len()]);
        true
    };

    // 2. Base cold boot writes dirty boot state into CowOverlay on pages 1 & 3, then zero-copy
    //    transfers ownership of its slabs directly into FrozenCowLayer via `into_frozen()`.
    let mut base_boot_cow = CowOverlay::new(64);
    assert!(base_boot_cow.write_range(COW_PAGE_BYTES as u64, &[0xB1; 512], read_source));
    assert!(base_boot_cow.write_range(
        (3 * COW_PAGE_BYTES + 1024) as u64,
        &[0xB3; 1024],
        read_source
    ));
    let expected_slab_bytes = base_boot_cow.slab_bytes();
    let frozen: FrozenCowLayer = base_boot_cow.into_frozen();
    assert_eq!(frozen.page_count(), 2);
    assert_eq!(frozen.slab_bytes(), expected_slab_bytes);
    assert_eq!(frozen.slab_count(), 1);
    // Verify iterator constructor roundtrip preserves identical page contents.
    let rebuilt = FrozenCowLayer::from_pages(frozen.pages().map(|(idx, p)| (idx, *p)));
    assert_eq!(rebuilt, frozen);

    let mut base_cow_layers = BTreeMap::new();
    base_cow_layers.insert(1u32, Arc::new(frozen));

    let src = clean_source();
    let mut store_dev = MemBlockDevice::new((WIN_STORE_DATA_OFFSET as usize) + 512 * 1024);
    WinSnapshotStore::write_all(
        &mut store_dev,
        WinSnapshotPayload {
            manifest: sample_manifest(src.clone()),
            ram_chunks: vec![vec![0xAA; 8192], vec![0xBB; 8192]],
            fb_chunks: vec![vec![0xCC; 4096]],
            base_cow_layers,
        },
    )
    .unwrap();

    let mut clone_alloc = WinCloneAllocator::new(100, 500);

    // 3. Clone 1 restores from disk, mutates its RAM and private disk delta (overwriting base page
    //    1, writing a clean page 5, and partially editing base page 3), then exits.
    let id1 = {
        let mut clone1 =
            WinSnapshotStore::restore_clone(&store_dev, &src, true, &mut clone_alloc).unwrap();
        let base_layer1 = Arc::clone(clone1.base_cow_layers.get(&1).unwrap());
        let mut disk1 = LayeredCowOverlay::new(base_layer1, 64);

        clone1.ram_chunks[0].2[0..16].fill(0xFE);
        assert!(disk1.write_range(COW_PAGE_BYTES as u64, &[0xC1; 512], read_source));
        assert!(disk1.write_range(
            (3 * COW_PAGE_BYTES + 2048) as u64,
            &[0xC3; 512],
            read_source
        ));
        assert!(disk1.write_range((5 * COW_PAGE_BYTES) as u64, &[0xC5; 512], read_source));
        assert_eq!(disk1.private_page_count(), 3);

        let mut verify1 = [0u8; 512];
        assert!(disk1.read_range(COW_PAGE_BYTES as u64, &mut verify1, read_source));
        assert_eq!(verify1, [0xC1; 512]);
        assert!(disk1.read_range(
            (3 * COW_PAGE_BYTES + 1024) as u64,
            &mut verify1,
            read_source
        ));
        assert_eq!(verify1, [0xB3; 512]); // untouched slice of base page 3 preserved
        assert!(disk1.read_range(
            (3 * COW_PAGE_BYTES + 2048) as u64,
            &mut verify1,
            read_source
        ));
        assert_eq!(verify1, [0xC3; 512]);
        // Zero-copy extraction of private overlay preserves all 3 clone-private dirty pages.
        let frozen_private = disk1.into_private().into_frozen();
        assert_eq!(frozen_private.page_count(), 3);
        clone1.identity
    };

    // 4. Clone 2 restores sequentially from the EXACT SAME saved disk snapshot.
    let clone2 = WinSnapshotStore::restore_clone(&store_dev, &src, true, &mut clone_alloc).unwrap();
    assert_ne!(clone2.identity.session_id, id1.session_id);
    assert_ne!(clone2.identity.clone_seq, id1.clone_seq);
    assert_ne!(clone2.identity.overlay_id, id1.overlay_id);
    assert_ne!(clone2.identity.guest_mac, id1.guest_mac);
    // RAM matches clean base (zero Clone 1 mutation).
    assert_eq!(clone2.ram_chunks[0].2, vec![0xAA; 8192]);
    assert_eq!(clone2.ram_chunks[1].2, vec![0xBB; 8192]);

    let base_layer2 = Arc::clone(clone2.base_cow_layers.get(&1).unwrap());
    let disk2 = LayeredCowOverlay::new(base_layer2, 64);
    assert_eq!(disk2.private_page_count(), 0);
    assert_eq!(disk2.base_page_count(), 2);

    // Base page 1 shows base boot bytes (0xB1), NOT Clone 1's 0xC1.
    let mut check = [0u8; 512];
    assert!(disk2.read_range(COW_PAGE_BYTES as u64, &mut check, read_source));
    assert_eq!(check, [0xB1; 512]);
    // Base page 3 at +2048 shows original source bytes, NOT Clone 1's 0xC3.
    assert!(disk2.read_range((3 * COW_PAGE_BYTES + 2048) as u64, &mut check, read_source));
    assert_eq!(
        check,
        &source_disk[3 * COW_PAGE_BYTES + 2048..3 * COW_PAGE_BYTES + 2560]
    );
    // Clean page 5 shows original source bytes, NOT Clone 1's 0xC5.
    assert!(disk2.read_range((5 * COW_PAGE_BYTES) as u64, &mut check, read_source));
    assert_eq!(
        check,
        &source_disk[5 * COW_PAGE_BYTES..5 * COW_PAGE_BYTES + 512]
    );

    // Source image remained 100% immutable byte-for-byte.
    assert_eq!(sha256_bytes(&source_disk), orig_source_sha);
}

#[test]
fn cancelled_replacement_write_preserves_prior_valid_base_snapshot() {
    let src = clean_source();
    let mut store_dev = MemBlockDevice::new((WIN_STORE_DATA_OFFSET as usize) + 512 * 1024);

    // Commit Generation 1 (Half 0, Bank A).
    WinSnapshotStore::write_all(
        &mut store_dev,
        WinSnapshotPayload {
            manifest: sample_manifest(src.clone()),
            ram_chunks: vec![vec![0x10; 8192], vec![0x11; 8192]],
            fb_chunks: vec![vec![0x12; 4096]],
            base_cow_layers: BTreeMap::new(),
        },
    )
    .unwrap();

    // Start writing Generation 2 (Half 1, Bank B), write header + first RAM chunk, then CANCEL.
    let mut job = WinSnapshotStore::begin_write(
        &store_dev,
        WinSnapshotPayload {
            manifest: sample_manifest(src.clone()),
            ram_chunks: vec![vec![0x20; 8192], vec![0x21; 8192]],
            fb_chunks: vec![vec![0x22; 4096]],
            base_cow_layers: BTreeMap::new(),
        },
    )
    .unwrap();
    assert!(!job.step(&mut store_dev).unwrap()); // Header written to Half 1
    assert!(!job.step(&mut store_dev).unwrap()); // First RAM chunk written to Half 1
    job.cancel();
    assert_eq!(
        job.step(&mut store_dev).unwrap_err(),
        WinSnapshotError::Cancelled
    );

    // Generation 1 must still restore intact from Half 0 / Bank A!
    let mut alloc = WinCloneAllocator::default();
    let restored1 = WinSnapshotStore::restore_clone(&store_dev, &src, true, &mut alloc).unwrap();
    assert_eq!(restored1.ram_chunks[0].2, vec![0x10; 8192]);
    assert_eq!(restored1.fb_chunks[0].2, vec![0x12; 4096]);

    // Completing Generation 2 advances atomically to Half 1 / Bank B.
    WinSnapshotStore::write_all(
        &mut store_dev,
        WinSnapshotPayload {
            manifest: sample_manifest(src.clone()),
            ram_chunks: vec![vec![0x20; 8192], vec![0x21; 8192]],
            fb_chunks: vec![vec![0x22; 4096]],
            base_cow_layers: BTreeMap::new(),
        },
    )
    .unwrap();
    let restored2 = WinSnapshotStore::restore_clone(&store_dev, &src, true, &mut alloc).unwrap();
    assert_eq!(restored2.ram_chunks[0].2, vec![0x20; 8192]);
    assert_eq!(restored2.fb_chunks[0].2, vec![0x22; 4096]);

    // Corrupting Bank B falls back cleanly to intact Bank A (Generation 1).
    store_dev.data[WIN_STORE_INDEX_BYTES + 16] ^= 0xFF;
    let mut bank_a = [0u8; WIN_STORE_INDEX_BYTES];
    let mut bank_b = [0u8; WIN_STORE_INDEX_BYTES];
    bank_a.copy_from_slice(&store_dev.data[..WIN_STORE_INDEX_BYTES]);
    bank_b.copy_from_slice(&store_dev.data[WIN_STORE_INDEX_BYTES..2 * WIN_STORE_INDEX_BYTES]);
    let (picked_bank, picked_idx) = newest_store_index(&bank_a, &bank_b).unwrap();
    assert_eq!((picked_bank, picked_idx.generation), (0, 1));
    let fallback = WinSnapshotStore::restore_clone(&store_dev, &src, true, &mut alloc).unwrap();
    assert_eq!(fallback.ram_chunks[0].2, vec![0x10; 8192]);
}

#[test]
fn incompatible_source_corrupted_chunks_and_io_failures_fail_closed() {
    let src = clean_source();
    let mut store_dev = MemBlockDevice::new((WIN_STORE_DATA_OFFSET as usize) + 512 * 1024);
    let mut base_cow_layers = BTreeMap::new();
    base_cow_layers.insert(
        1u32,
        Arc::new(FrozenCowLayer::from_pages([(2u64, [0x88; COW_PAGE_BYTES])])),
    );
    WinSnapshotStore::write_all(
        &mut store_dev,
        WinSnapshotPayload {
            manifest: sample_manifest(src.clone()),
            ram_chunks: vec![vec![0x55; 8192], vec![0x66; 8192]],
            fb_chunks: vec![vec![0x77; 4096]],
            base_cow_layers,
        },
    )
    .unwrap();

    let mut alloc = WinCloneAllocator::default();

    let mut wrong_fw = src.clone();
    wrong_fw.firmware_sha256[0] ^= 1;
    assert_eq!(
        WinSnapshotStore::restore_clone(&store_dev, &wrong_fw, true, &mut alloc).unwrap_err(),
        WinSnapshotError::FirmwareMismatch
    );

    let mut wrong_rev = src.clone();
    wrong_rev.disk_rev_tag = String::from("len=134465208832:hdr=ffffffffffffffff");
    assert_eq!(
        WinSnapshotStore::restore_clone(&store_dev, &wrong_rev, true, &mut alloc).unwrap_err(),
        WinSnapshotError::DiskRevisionMismatch
    );

    let mut wrong_sectors = src.clone();
    wrong_sectors.total_sectors += 8;
    assert_eq!(
        WinSnapshotStore::restore_clone(&store_dev, &wrong_sectors, true, &mut alloc).unwrap_err(),
        WinSnapshotError::DiskSizeMismatch
    );

    let mut wrong_mem = src.clone();
    wrong_mem.mem_mib = 8192;
    assert_eq!(
        WinSnapshotStore::restore_clone(&store_dev, &wrong_mem, true, &mut alloc).unwrap_err(),
        WinSnapshotError::MemorySizeMismatch
    );

    let mut wrong_layout = src.clone();
    wrong_layout.guest_layout_version += 1;
    assert_eq!(
        WinSnapshotStore::restore_clone(&store_dev, &wrong_layout, true, &mut alloc).unwrap_err(),
        WinSnapshotError::LayoutVersionMismatch
    );

    // Flip 1 bit in the stored frozen CoW page (last 4 KiB of active slot) -> checksum rejection.
    let (_, idx) = WinSnapshotStore::read_index(&store_dev).unwrap().unwrap();
    let slot = idx.active.unwrap();
    let cow_off = (slot.offset + slot.byte_len - COW_PAGE_BYTES as u64) as usize;
    store_dev.data[cow_off] ^= 0x01;
    assert_eq!(
        WinSnapshotStore::restore_clone(&store_dev, &src, true, &mut alloc).unwrap_err(),
        WinSnapshotError::ChecksumMismatch("frozen CoW page")
    );
    store_dev.data[cow_off] ^= 0x01;

    // Flip 1 bit in the stored FB chunk -> checksum rejection.
    let fb_off = cow_off - 4096;
    store_dev.data[fb_off] ^= 0x01;
    assert_eq!(
        WinSnapshotStore::restore_clone(&store_dev, &src, true, &mut alloc).unwrap_err(),
        WinSnapshotError::ChecksumMismatch("framebuffer chunk")
    );
    store_dev.data[fb_off] ^= 0x01;

    // Flip 1 bit in the second RAM chunk -> checksum rejection.
    let ram_off = fb_off - 8192;
    store_dev.data[ram_off] ^= 0x01;
    assert_eq!(
        WinSnapshotStore::restore_clone(&store_dev, &src, true, &mut alloc).unwrap_err(),
        WinSnapshotError::ChecksumMismatch("RAM chunk")
    );
    store_dev.data[ram_off] ^= 0x01;

    // Mid-stream I/O error permanently fails the replacement write job and keeps Generation 1 safe.
    let mut job = WinSnapshotStore::begin_write(
        &store_dev,
        WinSnapshotPayload {
            manifest: sample_manifest(src.clone()),
            ram_chunks: vec![vec![0x91; 8192], vec![0x92; 8192]],
            fb_chunks: vec![vec![0x93; 4096]],
            base_cow_layers: BTreeMap::new(),
        },
    )
    .unwrap();
    store_dev.writes_remaining = Some(1); // Header succeeds, first RAM chunk fails
    assert!(!job.step(&mut store_dev).unwrap());
    assert_eq!(
        job.step(&mut store_dev).unwrap_err(),
        WinSnapshotError::BlockIo("injected write failure")
    );
    store_dev.writes_remaining = None;
    assert!(matches!(
        job.step(&mut store_dev),
        Err(WinSnapshotError::BlockIo(_))
    ));
    let still_ok = WinSnapshotStore::restore_clone(&store_dev, &src, true, &mut alloc).unwrap();
    assert_eq!(still_ok.ram_chunks[0].2, vec![0x55; 8192]);

    // Invalid manifest invariants fail closed on encode.
    let mut bad_chunk = sample_manifest(src.clone());
    bad_chunk.ram_chunks[0].byte_len = 123; // unaligned
    assert!(matches!(
        encode_manifest(&bad_chunk),
        Err(WinSnapshotError::Codec(_))
    ));

    let mut bad_vmcb = sample_manifest(src.clone());
    bad_vmcb.vcpu.vmcb_save.pop();
    assert!(matches!(
        encode_manifest(&bad_vmcb),
        Err(WinSnapshotError::Codec(_))
    ));

    let mut bad_nsid = sample_manifest(src.clone());
    bad_nsid.cow_pages = vec![WinCowPageDesc {
        nsid: 0,
        page_idx: 0,
        sha256: [0; 32],
    }];
    assert!(matches!(
        encode_manifest(&bad_nsid),
        Err(WinSnapshotError::Codec(_))
    ));
    bad_nsid.cow_pages.clear();
    bad_nsid.source.mem_mib = 0;
    assert!(matches!(
        encode_manifest(&bad_nsid),
        Err(WinSnapshotError::Codec(_))
    ));

    // Zero RAM/vCPU CMOS blob fails closed.
    let zero_cmos = VirtualCmos::new(GuestRamLayout::new(0), 0).encode_snapshot();
    assert!(VirtualCmos::decode_snapshot(&zero_cmos).is_err());
}

#[test]
fn clone_allocator_macs_stay_unique_across_seeds_and_duplicate_or_overlapping_tables_fail_closed() {
    // Distinct session seeds within a 2^32 window produce distinct guest MACs, live-MAC avoidance
    // skips collisions across 2^32 wrap, and saturating at u64::MAX returns None instead of reuse.
    let mut alloc_a = WinCloneAllocator::new(100, 500);
    let mut alloc_b = WinCloneAllocator::new(200, 600);
    let first_a = alloc_a.allocate();
    let first_b = alloc_b.allocate();
    assert_ne!(first_a.guest_mac, first_b.guest_mac);
    assert_ne!(first_a.session_id, first_b.session_id);
    let second_a = alloc_a.allocate();
    assert_ne!(first_a.guest_mac, second_a.guest_mac);

    let mut wrapped = WinCloneAllocator::new((1u64 << 32) + 100, 1);
    let avoided = wrapped
        .try_allocate_avoiding(|mac| mac == first_a.guest_mac)
        .unwrap();
    assert_ne!(avoided.guest_mac, first_a.guest_mac);

    let mut maxed = WinCloneAllocator::new(u64::MAX, 1);
    assert_eq!(maxed.try_allocate().unwrap().session_id, u64::MAX);
    assert_eq!(maxed.try_allocate(), None);

    let src = clean_source();

    // 1. Duplicate chunk_idx in RAM and FB fail closed on encode.
    let mut dup_ram = sample_manifest(src.clone());
    dup_ram.ram_chunks[1].chunk_idx = dup_ram.ram_chunks[0].chunk_idx;
    assert_eq!(
        encode_manifest(&dup_ram).unwrap_err(),
        WinSnapshotError::Codec("duplicate chunk_idx in Windows snapshot manifest")
    );

    let mut dup_fb = sample_manifest(src.clone());
    dup_fb.fb_chunks.push(WinChunkDesc {
        chunk_idx: 0,
        gpa: BOCHS_FB_GPA + 4096,
        byte_len: 4096,
        sha256: [0; 32],
    });
    assert_eq!(
        encode_manifest(&dup_fb).unwrap_err(),
        WinSnapshotError::Codec("duplicate chunk_idx in Windows snapshot manifest")
    );

    // 2. Overlapping GPA ranges in RAM and FB fail closed on encode.
    let mut overlap_ram = sample_manifest(src.clone());
    overlap_ram.ram_chunks[1].gpa = 4096; // overlaps [0, 8192)
    assert_eq!(
        encode_manifest(&overlap_ram).unwrap_err(),
        WinSnapshotError::Codec("overlapping GPA range in Windows snapshot manifest")
    );

    let mut overlap_fb = sample_manifest(src.clone());
    overlap_fb.fb_chunks.push(WinChunkDesc {
        chunk_idx: 1,
        gpa: BOCHS_FB_GPA + 2048, // overlaps [BOCHS_FB_GPA, BOCHS_FB_GPA + 4096)
        byte_len: 4096,
        sha256: [0; 32],
    });
    assert_eq!(
        encode_manifest(&overlap_fb).unwrap_err(),
        WinSnapshotError::Codec("overlapping GPA range in Windows snapshot manifest")
    );

    // 3. Duplicate (nsid, page_idx) in CoW layer fails closed on encode.
    let mut dup_cow = sample_manifest(src.clone());
    dup_cow.cow_pages = vec![
        WinCowPageDesc {
            nsid: 1,
            page_idx: 7,
            sha256: [0x11; 32],
        },
        WinCowPageDesc {
            nsid: 1,
            page_idx: 7,
            sha256: [0x22; 32],
        },
    ];
    assert_eq!(
        encode_manifest(&dup_cow).unwrap_err(),
        WinSnapshotError::Codec("duplicate (nsid, page_idx) in Windows CoW layer")
    );

    // 4. Decode-side verification: mutate a valid encoded CRANWIN1 wire buffer directly so
    //    decode_manifest is proven to reject duplicate chunk_idx, overlapping GPA, and duplicate
    //    (nsid, page_idx) even when constructed externally.
    let mut valid = sample_manifest(src);
    valid.fb_chunks.push(WinChunkDesc {
        chunk_idx: 1,
        gpa: BOCHS_FB_GPA + 4096,
        byte_len: 4096,
        sha256: [0; 32],
    });
    valid.cow_pages = vec![
        WinCowPageDesc {
            nsid: 1,
            page_idx: 2,
            sha256: [0x11; 32],
        },
        WinCowPageDesc {
            nsid: 1,
            page_idx: 5,
            sha256: [0x22; 32],
        },
    ];
    let wire = encode_manifest(&valid).unwrap();
    // Tail layout: ram(4 + 2*48) + fb(4 + 2*48) + cow(4 + 2*44) = 292 bytes.
    let cow_tail = 4 + 2 * 44;
    let fb_tail = 4 + 2 * 48;
    let ram1_off = wire.len() - cow_tail - fb_tail - 48;
    let fb1_off = wire.len() - cow_tail - 48;
    let cow1_off = wire.len() - 44;

    let mut bad_wire_dup_ram = wire.clone();
    bad_wire_dup_ram[ram1_off..ram1_off + 4].copy_from_slice(&0u32.to_le_bytes());
    assert_eq!(
        decode_manifest(&bad_wire_dup_ram).unwrap_err(),
        WinSnapshotError::Codec("duplicate chunk_idx in Windows snapshot manifest")
    );

    let mut bad_wire_overlap_ram = wire.clone();
    bad_wire_overlap_ram[ram1_off + 4..ram1_off + 12].copy_from_slice(&4096u64.to_le_bytes());
    assert_eq!(
        decode_manifest(&bad_wire_overlap_ram).unwrap_err(),
        WinSnapshotError::Codec("overlapping GPA range in Windows snapshot manifest")
    );

    let mut bad_wire_overlap_fb = wire.clone();
    bad_wire_overlap_fb[fb1_off + 4..fb1_off + 12]
        .copy_from_slice(&(BOCHS_FB_GPA + 2048).to_le_bytes());
    assert_eq!(
        decode_manifest(&bad_wire_overlap_fb).unwrap_err(),
        WinSnapshotError::Codec("overlapping GPA range in Windows snapshot manifest")
    );

    let mut bad_wire_dup_cow = wire;
    bad_wire_dup_cow[cow1_off + 4..cow1_off + 12].copy_from_slice(&2u64.to_le_bytes());
    assert_eq!(
        decode_manifest(&bad_wire_dup_cow).unwrap_err(),
        WinSnapshotError::Codec("duplicate (nsid, page_idx) in Windows CoW layer")
    );
}

#[test]
fn the_changed_pages_of_a_disk_come_back_from_their_ranges() {
    use cranos_runtime::virtual_nvme::{CowBudget, CowRun, LayerBuilder};
    let page = |fill: u8| [fill; 4096];
    let mut overlay = CowOverlay::new_shared();
    let mut budget = CowBudget::new(1000, 0);
    for (at, fill) in [(3u64, 3), (4, 4), (5, 5), (6, 6), (900, 9), (1 << 33, 1)] {
        assert!(overlay.write_range(at * 4096, &page(fill), |_, _| true));
    }
    overlay.drop_range(4 * 4096, 2 * 4096, &mut budget);
    let layer = overlay.into_frozen();
    let runs = layer.runs();
    let run = |first, pages, dropped| CowRun {
        first,
        pages,
        dropped,
    };
    assert_eq!(
        runs,
        [
            run(3, 1, false),
            run(4, 2, true),
            run(6, 1, false),
            run(900, 1, false),
            run(1 << 33, 1, false)
        ]
    );
    let places = layer.places();
    assert_eq!(
        places
            .iter()
            .map(|place| layer.page_at(*place)[0])
            .collect::<Vec<_>>(),
        [3, 6, 9, 1]
    );

    let mut again = LayerBuilder::new(runs.clone());
    assert_eq!(again.pages(), 4);
    for place in &places {
        assert!(again.add(layer.page_at(*place)));
    }
    assert!(!again.add(&page(0)), "a page too many");
    let again = again.finish().unwrap();
    assert!(again == layer && again.runs() == runs);
    // The dropped page hides the disk below it.
    let mut read = page(0xFF);
    assert!(again.read_range(5 * 4096, &mut read, |_, _| panic!(
        "the disk below has old bytes"
    )));
    assert_eq!(read, page(0));

    let mut short = LayerBuilder::new(runs);
    assert!((0..3).all(|number| short.add(layer.page_at(places[number]))));
    assert!(short.finish().is_none(), "a page is missing");
}

#[test]
fn the_record_of_the_stored_windows_comes_back_from_the_disk() {
    use cranos_runtime::guest_apics::Start;
    use cranos_runtime::guest_tcp::LocalTcpServer;
    use cranos_runtime::virtual_nvme::CowRun;
    use cranos_runtime::vlapic::VirtualLapic;
    use cranos_runtime::win_snapshot::{StoredProcessor, StoredWindows};
    let record = StoredWindows {
        processor: [4; 32],
        manifest: sample_manifest(clean_source()),
        others: vec![],
        network_card: true,
        agent: Some(LocalTcpServer::new(47701)),
        disks: vec![
            vec![
                CowRun {
                    first: 5,
                    pages: 2,
                    dropped: true,
                },
                CowRun {
                    first: 7,
                    pages: 1,
                    dropped: false,
                },
            ],
            vec![],
        ],
    };
    let bytes = record.encode().unwrap();
    let again = StoredWindows::decode(&bytes).unwrap();
    assert_eq!(
        (again.processor, &again.manifest, again.network_card),
        (record.processor, &record.manifest, true)
    );
    assert_eq!((again.agent.is_some(), &again.disks), (true, &record.disks));
    for len in (0..bytes.len()).step_by(7) {
        assert!(StoredWindows::decode(&bytes[..len]).is_err(), "{len}");
    }
    // Two ranges with the same page would lose one of the pages.
    let wrong = vec![
        CowRun {
            first: 5,
            pages: 3,
            dropped: false,
        },
        CowRun {
            first: 7,
            pages: 1,
            dropped: false,
        },
    ];
    assert!(
        StoredWindows {
            disks: vec![wrong],
            ..record.clone()
        }
        .encode()
        .is_err()
    );

    // An older CranOS reads the copy of one processor. It refuses more of them by the version and prepares Windows again.
    assert_eq!(
        (bytes[..4].to_vec(), again.others.len()),
        (vec![1, 0, 0, 0], 0)
    );
    let one = |start, nmi, page| {
        let manifest = sample_manifest(clean_source());
        let mut lapic = VirtualLapic::new(1, 3_000_000_000).snapshot_state(0);
        lapic.timer_init = 7000 + page as u32;
        let mut registers = manifest.vcpu;
        (registers.rbx, registers.lapic_irr[1], registers.halted) = (page, 1 << 7, nmi);
        registers.vmcb_save[100] = page as u8;
        StoredProcessor {
            registers,
            lapic,
            mtrrs: vec![3; 40],
            start,
            nmi,
            assist_page: page << 12,
        }
    };
    for others in [
        vec![one(Start::Runs, true, 9)],
        vec![one(Start::Waits, false, 1), one(Start::At(0x9A), false, 2)],
    ] {
        let more = StoredWindows {
            others: others.clone(),
            ..record.clone()
        };
        let bytes = more.encode().unwrap();
        assert_eq!(bytes[..4], [2, 0, 0, 0]);
        let again = StoredWindows::decode(&bytes).unwrap();
        assert_eq!(
            (&again.others, &again.manifest, &again.disks),
            (&others, &record.manifest, &record.disks)
        );
        for len in (0..bytes.len()).step_by(7) {
            assert!(StoredWindows::decode(&bytes[..len]).is_err(), "{len}");
        }
        // The state of the start stands 10 bytes before the end: its kind, its page, the NMI and the page of Hyper-V.
        let mut wrong = bytes;
        let at = wrong.len() - 11;
        wrong[at] = 3;
        assert!(StoredWindows::decode(&wrong).is_err());
    }
    let mut damaged = one(Start::Runs, false, 0);
    damaged.registers.vmcb_save.pop();
    for others in [vec![damaged], vec![one(Start::Runs, false, 0); 64]] {
        assert!(
            StoredWindows {
                others,
                ..record.clone()
            }
            .encode()
            .is_err()
        );
    }
}

#[test]
fn a_changed_device_has_a_new_version() {
    let record = encode_manifest(&sample_manifest(clean_source())).unwrap();
    let sum: String = sha256_bytes(&record)[..8]
        .iter()
        .map(|byte| format!("{byte:02x}"))
        .collect();
    assert_eq!(
        (WIN_GUEST_LAYOUT_VERSION, sum.as_str()),
        (1, "0620bc4e55d001f5")
    );
}
