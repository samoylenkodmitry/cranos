use core::alloc::{GlobalAlloc, Layout};
use core::cell::Cell;
use core::sync::atomic::{AtomicBool, Ordering};
use std::alloc::System;
use std::hint::black_box;
use std::sync::Mutex;
use std::time::Instant;

use cranos_runtime::driver_sdk::{
    DRIVER_ABI_VERSION, DeviceMatch, DriverCapability, DriverLaunchMode, DriverManifest,
    DriverRegistry, GRANT_INFO_WIRE_LEN, GrantInfoEntry, GrantTable, HidQueue, HidReport,
    MAX_DRIVER_GRANTS, MAX_DRIVER_RECEIPTS, MAX_DRIVER_STORE_BYTES, MAX_HID_QUEUE,
    PCI_DMA_BUF_HDR_LEN, PCI_MMIO_REQ_WIRE_LEN, PciDmaBufHeader, PciDmaInfo, PciMmioReq,
    USB_IFACE_DESC_HDR_LEN, UsbBulkReqHeader, UsbControlReqHeader, UsbEndpointDesc,
    UsbInterfaceDesc, driver_elf_filename, truncate_utf8_bytes, validate_usb_control_setup,
};
use cranos_runtime::iommu_domain::{
    BootDisplayEvidence, DriverMsiSlotTable, MSI_CTRL_64BIT, MSI_CTRL_PVM, PAGE_SIZE_2M,
    PCI_CAP_ID_MSI, PciDeviceTarget, PciFunctionReservationTable, PciMmioBarInfo, ReadWindow,
    is_io_page_fault_for, parse_pci_interrupt_capability, validate_driver_pci_target,
    validate_driver_pci_target_with_boot_display, vtd_frcd_matches_devid,
};
use cranos_runtime::worker::{EACCES, EINVAL};

struct CountingAlloc;

static COUNT_ACTIVE: AtomicBool = AtomicBool::new(false);

std::thread_local! {
    static TRACK_STATE: Cell<(bool, usize, usize)> = const { Cell::new((false, 0, 0)) };
}

static ALLOC_LOCK: Mutex<()> = Mutex::new(());

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNT_ACTIVE.load(Ordering::Relaxed) {
            TRACK_STATE.with(|s| {
                let (active, calls, bytes) = s.get();
                if active {
                    s.set((true, calls + 1, bytes + layout.size()));
                }
            });
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if COUNT_ACTIVE.load(Ordering::Relaxed) {
            TRACK_STATE.with(|s| {
                let (active, calls, bytes) = s.get();
                if active {
                    s.set((true, calls + 1, bytes + new_size));
                }
            });
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL_COUNTING_ALLOC: CountingAlloc = CountingAlloc;

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize) {
    let _guard = ALLOC_LOCK.lock().unwrap_or_else(|e| e.into_inner());
    TRACK_STATE.with(|s| s.set((true, 0, 0)));
    COUNT_ACTIVE.store(true, Ordering::Relaxed);
    let res = f();
    COUNT_ACTIVE.store(false, Ordering::Relaxed);
    let (_, calls, bytes) = TRACK_STATE.with(|s| {
        let prev = s.get();
        s.set((false, 0, 0));
        prev
    });
    (res, calls, bytes)
}

fn make_pci_cfg_with_msi() -> [u8; 256] {
    let mut cfg = [0u8; 256];
    cfg[0..2].copy_from_slice(&0x8086u16.to_le_bytes());
    cfg[2..4].copy_from_slice(&0x100Eu16.to_le_bytes());
    cfg[6..8].copy_from_slice(&(1u16 << 4).to_le_bytes());
    cfg[0x34] = 0x40;
    for i in 0..7u8 {
        let off = usize::from(0x40 + i * 0x10);
        cfg[off] = 0x09;
        cfg[off + 1] = 0x40 + (i + 1) * 0x10;
    }
    let msi = 0xB0usize;
    cfg[msi] = PCI_CAP_ID_MSI;
    cfg[msi + 1] = 0;
    cfg[msi + 2..msi + 4].copy_from_slice(&(MSI_CTRL_64BIT | MSI_CTRL_PVM).to_le_bytes());
    cfg
}

fn make_manifest(idx: u32) -> DriverManifest {
    DriverManifest {
        name: format!("drv-net-{idx}"),
        abi_version: DRIVER_ABI_VERSION,
        revision: 2,
        rollback_revision: Some(1),
        source_sha256: Some([0x11u8.wrapping_add(idx as u8); 32]),
        elf_sha256: [0x42u8.wrapping_add(idx as u8); 32],
        device: DeviceMatch::Pci {
            vendor_id: 0x8086,
            device_id: 0x100E + idx as u16,
        },
        capabilities: vec![
            DriverCapability::PciMmio {
                bus: 1,
                dev: idx as u8,
                func: 0,
                bar_index: 0,
                max_bytes: 0x1_0000,
                allow_write: true,
            },
            DriverCapability::PciDma {
                bus: 1,
                dev: idx as u8,
                func: 0,
                max_dma_bytes: 64 * 1024,
                iommu_required: true,
            },
            DriverCapability::PciIrq {
                bus: 1,
                dev: idx as u8,
                func: 0,
            },
        ],
        dma_budget_bytes: 64 * 1024,
        launch_mode: DriverLaunchMode::Service,
    }
}

#[test]
fn parity_and_1200_adversarial_probes_iommu_and_driver_sdk() {
    // 1. PciFunctionReservationTable sorted/packed parity & arbitrary invalid tuple edge cases.
    let mut resv = PciFunctionReservationTable::new();
    let sample_bdfs = [
        (10, 1, 0),
        (0, 2, 0),
        (255, 255, 255),
        (0, 2, 1),
        (3, 19, 4),
    ];
    for &b in &sample_bdfs {
        resv.try_reserve(b, false).unwrap();
        assert!(resv.is_reserved(b));
        assert!(resv.try_reserve(b, false).is_err());
    }
    resv.release((0, 2, 1));
    assert!(!resv.is_reserved((0, 2, 1)));
    resv.quarantine((3, 19, 4));
    assert!(!resv.is_reserved((3, 19, 4)));
    assert!(resv.is_quarantined((3, 19, 4)));
    assert!(resv.try_reserve((3, 19, 4), false).is_err());
    assert!(resv.try_reserve((4, 0, 0), true).is_err());

    // 2. validate_driver_pci_target_with_boot_display across BAR permutations.
    let vgpu = PciDeviceTarget {
        bus: 2,
        dev: 0,
        func: 0,
        vendor: 0x1AF4,
        device: 0x1050,
        class_code: 0x03,
        subclass: 0x80,
        prog_if: 0,
        flr_supported: true,
    };
    let boot = BootDisplayEvidence {
        gop_fb_phys: 0xE000_0000,
        gop_fb_bytes: 0x0080_0000,
        gop_in_ram: false,
    };
    let host_bar = PciMmioBarInfo {
        bus: 0,
        dev: 2,
        func: 0,
        is_display: true,
        mem_enabled: true,
        is_64: true,
        bar_base: 0xDF00_0000,
        bar_size: Some(0x0200_0000),
    };
    let lower_bar = PciMmioBarInfo {
        bus: 5,
        dev: 0,
        func: 0,
        is_display: false,
        mem_enabled: true,
        is_64: false,
        bar_base: 0x9000_0000,
        bar_size: Some(0x0010_0000),
    };
    assert!(
        validate_driver_pci_target_with_boot_display(vgpu, &[], boot, &[host_bar, lower_bar])
            .is_ok()
    );
    assert!(
        validate_driver_pci_target_with_boot_display(vgpu, &[], boot, &[lower_bar, host_bar])
            .is_ok()
    );
    let split_bar = PciMmioBarInfo {
        bus: 6,
        dev: 0,
        func: 0,
        is_display: false,
        mem_enabled: true,
        is_64: true,
        bar_base: 0xE040_0000,
        bar_size: Some(0x1000),
    };
    let err_split =
        validate_driver_pci_target_with_boot_display(vgpu, &[], boot, &[host_bar, split_bar])
            .unwrap_err();
    assert!(err_split.contains("intervening PCI BAR"));
    assert!(validate_driver_pci_target(vgpu, &[]).is_err());

    // 3. GrantTable bitmask/generation parity + encode_active_grants_into vs encode_active_grants.
    let mut grants = GrantTable::default();
    let mut handles = Vec::new();
    for i in 0..MAX_DRIVER_GRANTS {
        let h = grants
            .grant(DriverCapability::PciMmio {
                bus: 1,
                dev: i as u8,
                func: 0,
                bar_index: 0,
                max_bytes: 4096,
                allow_write: i % 2 == 0,
            })
            .unwrap();
        handles.push(h);
    }
    assert_eq!(grants.active_count(), MAX_DRIVER_GRANTS);
    assert!(
        grants
            .grant(DriverCapability::PciIrq {
                bus: 1,
                dev: 0,
                func: 0
            })
            .is_err()
    );
    assert!(grants.revoke(handles[5]));
    assert!(!grants.revoke(handles[5]));
    assert_eq!(grants.active_count(), MAX_DRIVER_GRANTS - 1);
    let h_new = grants
        .grant(DriverCapability::PciDma {
            bus: 1,
            dev: 5,
            func: 0,
            max_dma_bytes: 8192,
            iommu_required: true,
        })
        .unwrap();
    assert_eq!(h_new.slot(), handles[5].slot());
    assert_ne!(h_new.generation(), handles[5].generation());

    let expected_wire = grants.encode_active_grants();
    let mut scratch_grants = [0u8; MAX_DRIVER_GRANTS * GRANT_INFO_WIRE_LEN];
    assert_eq!(
        grants.encode_active_grants_into(&mut scratch_grants[..expected_wire.len() - 1]),
        None
    );
    let n_grants = grants
        .encode_active_grants_into(&mut scratch_grants)
        .unwrap();
    assert_eq!(&scratch_grants[..n_grants], expected_wire.as_slice());

    // 4. HidQueue ring wrap, wildcard & middle pop ordering parity.
    let mut hid = HidQueue::new();
    for i in 0..(MAX_HID_QUEUE + 5) {
        hid.push(HidReport::new(0x1000, i as u16, 0, &[i as u8]));
    }
    assert_eq!(hid.len(), MAX_HID_QUEUE);
    assert_eq!(hid.dropped, 5);
    assert_eq!(hid.peek_matching(0, 5, 0).unwrap().bytes[0], 5);
    // Remove middle, front, tail cleanly.
    assert_eq!(hid.pop_matching(0x1000, 12, 0).unwrap().bytes[0], 12);
    assert_eq!(hid.pop_matching(0x1000, 5, 0).unwrap().bytes[0], 5);
    assert_eq!(
        hid.pop_matching(0x1000, (MAX_HID_QUEUE + 4) as u16, 0)
            .unwrap()
            .bytes[0],
        (MAX_HID_QUEUE + 4) as u8
    );
    assert_eq!(hid.len(), MAX_HID_QUEUE - 3);

    // 5. UsbInterfaceDesc encode_into == encode & driver_elf_filename/truncate_utf8_bytes parity.
    let iface = UsbInterfaceDesc {
        vendor_id: 0x10C4,
        product_id: 0xEA60,
        interface: 0,
        class: 0xFF,
        subclass: 0,
        protocol: 0,
        speed: 3,
        device_interface_count: 1,
        endpoints: vec![
            UsbEndpointDesc {
                ep_addr: 0x81,
                attrs: 2,
                mps: 512,
                burst: 0,
                interval: 0,
            },
            UsbEndpointDesc {
                ep_addr: 0x02,
                attrs: 2,
                mps: 512,
                burst: 0,
                interval: 0,
            },
        ],
    };
    let iface_vec = iface.encode();
    let mut iface_buf = [0u8; 64];
    assert_eq!(
        iface.encode_into(&mut iface_buf[..USB_IFACE_DESC_HDR_LEN]),
        None
    );
    let iface_n = iface.encode_into(&mut iface_buf).unwrap();
    assert_eq!(&iface_buf[..iface_n], iface_vec.as_slice());
    assert_eq!(
        UsbInterfaceDesc::decode(&iface_buf[..iface_n]).unwrap(),
        iface
    );
    let mut digest = [0u8; 32];
    digest[..4].copy_from_slice(&[0xDE, 0xAD, 0x07, 0xAF]);
    assert_eq!(driver_elf_filename(&digest), "DEAD07AF.DRV");
    assert_eq!(truncate_utf8_bytes("ab🦀cd", 4), "ab");

    // 6. DriverRegistry encode_into == encode + bit-flip tamper rejection + 1,200 adversarial probes.
    let mut reg = DriverRegistry::new();
    for i in 1..=3u32 {
        let mut m = make_manifest(i);
        m.revision = 1;
        m.rollback_revision = None;
        reg.record_trial(&m, true, true, None, String::from("ok"))
            .unwrap();
        reg.install(m, true).unwrap();
    }
    let reg_vec = reg.encode().unwrap();
    let mut reg_buf = vec![0u8; MAX_DRIVER_STORE_BYTES];
    assert_eq!(
        reg.encode_into(&mut reg_buf[..reg_vec.len() - 1]),
        Err("driver store output buffer too small")
    );
    let reg_n = reg.encode_into(&mut reg_buf).unwrap();
    assert_eq!(&reg_buf[..reg_n], reg_vec.as_slice());
    let decoded_reg = DriverRegistry::decode(&reg_buf[..reg_n]).unwrap();
    assert_eq!(decoded_reg.receipts(), reg.receipts());

    // 1,200+ adversarial probes against GrantTable, MSI capabilities, USB setup, and CRNDRV03 tamper.
    for probe in 0u64..1200 {
        match probe % 6 {
            0 => {
                // Forged / stale handle probe
                assert_eq!(
                    grants.check_pci_mmio_read(
                        handles[5],
                        PciMmioReq {
                            offset: 0,
                            width: 4,
                            value: 0
                        }
                    ),
                    Err(EACCES)
                );
                assert_eq!(grants.authorize_irq_target(handles[0]), Err(EACCES));
            }
            1 => {
                // Out-of-bounds or unaligned MMIO / read-only MMIO write probe
                let ro_h = handles[1];
                assert_eq!(
                    grants.check_pci_mmio_write(
                        ro_h,
                        PciMmioReq {
                            offset: 0,
                            width: 4,
                            value: 1
                        }
                    ),
                    Err(EACCES)
                );
                assert_eq!(
                    grants.check_pci_mmio_read(
                        ro_h,
                        PciMmioReq {
                            offset: 4096,
                            width: 4,
                            value: 0
                        }
                    ),
                    Err(EACCES)
                );
                assert_eq!(
                    grants.check_pci_mmio_read(
                        ro_h,
                        PciMmioReq {
                            offset: 1,
                            width: 4,
                            value: 0
                        }
                    ),
                    Err(EACCES)
                );
            }
            2 => {
                // Wrong BDF / missing IOMMU / zero or over-limit DMA copy probe
                assert_eq!(grants.authorize_dma_for_bdf(h_new, 4096, None), Err(EACCES));
                assert_eq!(
                    grants.authorize_dma_for_bdf(h_new, 4096, Some((2, 5, 0))),
                    Err(EACCES)
                );
                assert_eq!(
                    grants.check_pci_dma_copy(h_new, 8192, 64, Some((1, 5, 0))),
                    Err(EACCES)
                );
            }
            3 => {
                // PCI BAR / ROM config address probe
                let bar_off = ((probe / 6) % 7) as u32 * 4 + 0x10;
                let off = if bar_off == 0x28 { 0x30 } else { bar_off };
                assert_eq!(grants.check_pci_cfg_read(handles[0], off), Err(EACCES));
            }
            4 => {
                // Forbidden SET_ADDRESS / SET_CONFIGURATION USB EP0 probe
                let bad_setup = [0x00, 0x09, 1, 0, 0, 0, 0, 0];
                assert_eq!(
                    validate_usb_control_setup(bad_setup, 0, &[0x81, 0x02], 2),
                    Err(EACCES)
                );
                let bad_len = [0x80, 0x06, 0, 1, 0, 0, 0x00, 0x10];
                assert_eq!(
                    validate_usb_control_setup(bad_len, 0, &[0x81, 0x02], 1),
                    Err(EINVAL)
                );
            }
            _ => {
                // CRNDRV03 single-byte CRC tamper rejection
                let idx = (probe as usize / 6) % reg_n;
                reg_buf[idx] ^= 0x01;
                assert!(DriverRegistry::decode(&reg_buf[..reg_n]).is_err());
                reg_buf[idx] ^= 0x01;
            }
        }
    }
    let _ = MAX_DRIVER_RECEIPTS;
}

#[test]
fn zero_alloc_hotpath_10k_iommu_domain_cycles() {
    let mut resv = PciFunctionReservationTable::new();
    for i in 0..256usize {
        let b = (i >> 5) as u8;
        let d = (i & 31) as u8;
        resv.try_reserve((b, d, 0), false).unwrap();
        resv.quarantine((b + 8, d, 1));
    }
    // Pre-warm 1 churn slot capacity once, matching active session capacity.
    resv.try_reserve((20, 0, 0), false).unwrap();
    resv.release((20, 0, 0));

    let vgpu = PciDeviceTarget {
        bus: 2,
        dev: 0,
        func: 0,
        vendor: 0x1AF4,
        device: 0x1050,
        class_code: 0x03,
        subclass: 0x80,
        prog_if: 0,
        flr_supported: true,
    };
    let boot = BootDisplayEvidence {
        gop_fb_phys: 0xE000_0000,
        gop_fb_bytes: 0x0080_0000,
        gop_in_ram: false,
    };
    let mut bars = Vec::with_capacity(16);
    for i in 0..16u8 {
        bars.push(PciMmioBarInfo {
            bus: if i == 15 { 0 } else { i },
            dev: 2,
            func: 0,
            is_display: i == 15,
            mem_enabled: true,
            is_64: true,
            bar_base: if i == 15 {
                0xE000_0000
            } else {
                0x9000_0000 + u64::from(i) * 0x0100_0000
            },
            bar_size: Some(0x0200_0000),
        });
    }
    let claimed = [(0, 1, 0), (0, 3, 0), (1, 0, 0), (4, 0, 0)];
    let cfg = make_pci_cfg_with_msi();
    let mut msi_slots = DriverMsiSlotTable::new();
    let evt = [0x0700u32, 0x2u32 << 28, 0, 0];
    let frcd = [0, 0, 0x0700u32, (1u32 << 31) | 0x05];

    let ((), calls, bytes) = measure_allocs(|| {
        for i in 0..10_000u64 {
            let check_bdf = ((i >> 5) as u8 & 7, (i & 31) as u8, 0);
            assert!(resv.is_reserved(check_bdf));
            assert!(resv.is_quarantined((check_bdf.0 + 8, check_bdf.1, 1)));
            resv.try_reserve((20, (i & 31) as u8, 0), false).unwrap();
            resv.release((20, (i & 31) as u8, 0));

            validate_driver_pci_target_with_boot_display(vgpu, &claimed, boot, &bars).unwrap();
            assert!(parse_pci_interrupt_capability(&cfg).is_ok());

            let rw = ReadWindow::new(0x1_0000_0000, (PAGE_SIZE_2M as u64) * 4).unwrap();
            assert_eq!(rw.entries().count(), 4);
            assert!(is_io_page_fault_for(evt, 0x0700));
            assert!(vtd_frcd_matches_devid(frcd, 0x0700));

            let slot = msi_slots.try_allocate((3, 0, 0)).unwrap();
            assert!(msi_slots.release(slot, (3, 0, 0)));
        }
    });
    assert_eq!(
        (calls, bytes),
        (0, 0),
        "expected zero heap allocations in iommu_domain steady-state hot path, got {calls} calls ({bytes} bytes)"
    );
}

#[test]
fn zero_alloc_hotpath_10k_driver_sdk_cycles() {
    let mut grants = GrantTable::default();
    let h_mmio = grants
        .grant(DriverCapability::PciMmio {
            bus: 1,
            dev: 0,
            func: 0,
            bar_index: 0,
            max_bytes: 0x1_0000,
            allow_write: true,
        })
        .unwrap();
    let h_dma = grants
        .grant(DriverCapability::PciDma {
            bus: 1,
            dev: 0,
            func: 0,
            max_dma_bytes: 64 * 1024,
            iommu_required: true,
        })
        .unwrap();
    let h_irq = grants
        .grant(DriverCapability::PciIrq {
            bus: 1,
            dev: 0,
            func: 0,
        })
        .unwrap();
    let h_usb = grants
        .grant_with_instance(
            DriverCapability::UsbInterface {
                vendor_id: 0x10C4,
                product_id: 0xEA60,
                interface: 0,
                allow_control: true,
                allow_bulk: true,
            },
            Some(9),
        )
        .unwrap();

    let mut reg = DriverRegistry::new();
    for i in 1..=4u32 {
        let mut m = make_manifest(i);
        m.revision = 1;
        m.rollback_revision = None;
        reg.record_trial(&m, true, true, None, String::from("ok"))
            .unwrap();
        reg.install(m, true).unwrap();
    }

    let iface = UsbInterfaceDesc {
        vendor_id: 0x10C4,
        product_id: 0xEA60,
        interface: 0,
        class: 0xFF,
        subclass: 0,
        protocol: 0,
        speed: 3,
        device_interface_count: 1,
        endpoints: vec![
            UsbEndpointDesc {
                ep_addr: 0x81,
                attrs: 2,
                mps: 512,
                burst: 0,
                interval: 0,
            },
            UsbEndpointDesc {
                ep_addr: 0x02,
                attrs: 2,
                mps: 512,
                burst: 0,
                interval: 0,
            },
        ],
    };

    let mut raw_mmio = [0u8; PCI_MMIO_REQ_WIRE_LEN];
    raw_mmio[4] = 4;
    let mut raw_dma_buf = [0u8; PCI_DMA_BUF_HDR_LEN];
    raw_dma_buf[4..8].copy_from_slice(&4096u32.to_le_bytes());
    let mut info_scratch = [0u8; MAX_DRIVER_GRANTS * GRANT_INFO_WIRE_LEN];
    let mut iface_scratch = [0u8; 128];
    let mut reg_scratch = vec![0u8; MAX_DRIVER_STORE_BYTES];
    let dma_info = PciDmaInfo {
        iova_base: 0x0001_0000,
        mapped_bytes: 65536,
        bdf_devid: 0x0100,
        flags: 1,
    };
    let ctrl_hdr = UsbControlReqHeader::new(0xC1, 0x01, 0, 0, 8, 10).encode();
    let bulk_hdr = UsbBulkReqHeader {
        ep_addr: 0x81,
        timeout_ms: 10,
    }
    .encode();

    // Note HidQueue::new() is cold (not pre-warmed!) — inline fixed ring must do 0 allocs!
    let mut hid = HidQueue::new();
    for k in 0..8u16 {
        hid.push(HidReport::new(0x046D, 0xC500 + k, 0, &[k as u8]));
    }
    let hid_rep = HidReport::new(0x1234, 0x5678, 1, &[1, 2, 3, 4]);
    let hid_wire = hid_rep.encode();

    let ((), calls, bytes) = measure_allocs(|| {
        for i in 0..10_000u64 {
            let mmio = PciMmioReq::decode(&raw_mmio).unwrap();
            assert_eq!(grants.check_pci_mmio_read(h_mmio, mmio), Ok((1, 0, 0, 0)));
            assert_eq!(grants.check_pci_mmio_write(h_mmio, mmio), Ok((1, 0, 0, 0)));
            assert_eq!(grants.check_pci_cfg_read(h_mmio, 0x34), Ok((1, 0, 0)));

            let dbuf = PciDmaBufHeader::decode(&raw_dma_buf).unwrap();
            assert_eq!(
                grants.authorize_dma_for_bdf(h_dma, dbuf.len as usize, Some((1, 0, 0))),
                Ok((1, 0, 0))
            );
            assert_eq!(
                grants.check_pci_dma_copy(
                    h_dma,
                    dbuf.offset as usize,
                    dbuf.len as usize,
                    Some((1, 0, 0))
                ),
                Ok((1, 0, 0))
            );
            assert!(grants.check_pci_dma_info(h_dma, Some((1, 0, 0))).is_ok());
            assert!(grants.authorize_irq_target(h_irq).is_ok());
            assert!(grants.check_usb_bulk(h_usb).is_ok());

            let ch = UsbControlReqHeader::decode(&ctrl_hdr).unwrap();
            assert!(validate_usb_control_setup(ch.setup, 0, &[0x81, 0x02], 1).is_ok());
            assert!(UsbBulkReqHeader::decode(&bulk_hdr).is_some());
            assert!(PciDmaInfo::decode(&dma_info.encode()).is_some());

            let rep = HidReport::decode(&hid_wire).unwrap();
            hid.push(rep);
            assert!(hid.pop_matching(0x1234, 0x5678, 1).is_some());

            assert!(
                grants
                    .encode_active_grants_into(&mut info_scratch)
                    .is_some()
            );
            assert!(iface.encode_into(&mut iface_scratch).is_some());

            if i % 100 == 0 {
                assert!(reg.encode_into(&mut reg_scratch).is_ok());
            }
        }
    });
    assert_eq!(
        (calls, bytes),
        (0, 0),
        "expected zero heap allocations in driver_sdk steady-state hot path, got {calls} calls ({bytes} bytes)"
    );
}

#[test]
#[ignore]
fn bench_iommu_and_driver_sdk_hotpath() {
    // 1. PciFunctionReservationTable (64 and 256 populated entries, 100k ops)
    for count in [64usize, 256usize] {
        let mut tbl = PciFunctionReservationTable::new();
        for i in 0..count {
            let b = (i >> 5) as u8;
            let d = (i & 31) as u8;
            tbl.try_reserve((b, d, 0), false).unwrap();
            tbl.quarantine((b + 8, d, 1));
        }
        let target = (((count / 2) >> 5) as u8, ((count / 2) & 31) as u8, 0);
        let q_target = (target.0 + 8, target.1, 1);
        let mut churn = (20u8, 0u8, 0u8);
        let iters = 100_000u64;
        let t = Instant::now();
        for i in 0..iters {
            black_box(tbl.is_reserved(black_box(target)));
            black_box(tbl.is_quarantined(black_box(q_target)));
            churn.1 = (i & 31) as u8;
            tbl.try_reserve(churn, false).unwrap();
            tbl.release(churn);
        }
        let dt = t.elapsed().as_secs_f64();
        println!(
            "BENCH iommu_resv_{count}_100k: ns/iter={:.2}",
            (dt * 1e9) / (iters as f64)
        );
    }

    // 2. validate_driver_pci_target_with_boot_display across 16 PCI BARs (100k)
    let target = PciDeviceTarget {
        bus: 2,
        dev: 0,
        func: 0,
        vendor: 0x1AF4,
        device: 0x1050,
        class_code: 0x03,
        subclass: 0x80,
        prog_if: 0,
        flr_supported: true,
    };
    let claimed = [
        (0, 1, 0),
        (0, 2, 0),
        (0, 3, 0),
        (0, 4, 0),
        (1, 0, 0),
        (1, 0, 1),
        (3, 0, 0),
        (4, 0, 0),
    ];
    let boot = BootDisplayEvidence {
        gop_fb_phys: 0xE000_0000,
        gop_fb_bytes: 0x0080_0000,
        gop_in_ram: false,
    };
    let mut bars = Vec::with_capacity(16);
    for i in 0..16u8 {
        bars.push(PciMmioBarInfo {
            bus: if i == 15 { 0 } else { i },
            dev: 2,
            func: 0,
            is_display: i == 15,
            mem_enabled: true,
            is_64: true,
            bar_base: if i == 15 {
                0xE000_0000
            } else {
                0x9000_0000 + u64::from(i) * 0x0100_0000
            },
            bar_size: Some(0x0200_0000),
        });
    }
    let iters = 100_000u64;
    let t2 = Instant::now();
    for _ in 0..iters {
        validate_driver_pci_target_with_boot_display(
            black_box(target),
            black_box(&claimed),
            black_box(boot),
            black_box(&bars),
        )
        .unwrap();
    }
    let dt2 = t2.elapsed().as_secs_f64();
    println!(
        "BENCH iommu_boot_display_bar_check_100k: ns/call={:.2}",
        (dt2 * 1e9) / (iters as f64)
    );

    // 3. parse_pci_interrupt_capability (100k)
    let cfg = make_pci_cfg_with_msi();
    let t3 = Instant::now();
    for _ in 0..iters {
        black_box(parse_pci_interrupt_capability(black_box(&cfg)).unwrap());
    }
    let dt3 = t3.elapsed().as_secs_f64();
    println!(
        "BENCH iommu_pci_cap_parse_100k: ns/call={:.2}",
        (dt3 * 1e9) / (iters as f64)
    );

    // 4. GrantTable MMIO + DMA + IRQ + wire decode/encode (100k)
    let mut grants = GrantTable::default();
    let h_mmio = grants
        .grant(DriverCapability::PciMmio {
            bus: 1,
            dev: 0,
            func: 0,
            bar_index: 0,
            max_bytes: 0x1_0000,
            allow_write: true,
        })
        .unwrap();
    let h_dma = grants
        .grant(DriverCapability::PciDma {
            bus: 1,
            dev: 0,
            func: 0,
            max_dma_bytes: 64 * 1024,
            iommu_required: true,
        })
        .unwrap();
    let h_irq = grants
        .grant(DriverCapability::PciIrq {
            bus: 1,
            dev: 0,
            func: 0,
        })
        .unwrap();
    let h_usb = grants
        .grant_with_instance(
            DriverCapability::UsbInterface {
                vendor_id: 0x10C4,
                product_id: 0xEA60,
                interface: 0,
                allow_control: true,
                allow_bulk: true,
            },
            Some(9),
        )
        .unwrap();
    let mut raw_mmio_ok = [0u8; PCI_MMIO_REQ_WIRE_LEN];
    raw_mmio_ok[4] = 4;
    let mut raw_dma_buf = [0u8; PCI_DMA_BUF_HDR_LEN];
    raw_dma_buf[4..8].copy_from_slice(&4096u32.to_le_bytes());

    let t4 = Instant::now();
    for _ in 0..iters {
        let req = PciMmioReq::decode(black_box(&raw_mmio_ok)).unwrap();
        black_box(grants.check_pci_mmio_read(h_mmio, req).unwrap());
        black_box(grants.check_pci_mmio_write(h_mmio, req).unwrap());
        let d_hdr = PciDmaBufHeader::decode(black_box(&raw_dma_buf)).unwrap();
        black_box(
            grants
                .authorize_dma_for_bdf(h_dma, d_hdr.len as usize, Some((1, 0, 0)))
                .unwrap(),
        );
        black_box(
            grants
                .check_pci_dma_copy(
                    h_dma,
                    d_hdr.offset as usize,
                    d_hdr.len as usize,
                    Some((1, 0, 0)),
                )
                .unwrap(),
        );
        black_box(grants.authorize_irq_target(h_irq).unwrap());
        black_box(grants.check_usb_bulk(h_usb).unwrap());
        let info = GrantInfoEntry::from_capability(
            h_mmio,
            DriverCapability::PciIrq {
                bus: 1,
                dev: 0,
                func: 0,
            },
        );
        black_box(GrantInfoEntry::decode(&info.encode()).unwrap());
    }
    let dt4 = t4.elapsed().as_secs_f64();
    println!(
        "BENCH driver_grant_mmio_dma_irq_100k: ns/iter={:.2}",
        (dt4 * 1e9) / (iters as f64)
    );

    // 5. HidQueue push + pop_matching (100k)
    let mut hid = HidQueue::new();
    for i in 0..16u16 {
        hid.push(HidReport::new(0x046D, 0xC500 + i, 0, &[1, 2, 3, 4]));
    }
    let match_rep = HidReport::new(0x1234, 0x5678, 1, &[9, 8, 7, 6]);
    let t5 = Instant::now();
    for _ in 0..iters {
        hid.push(match_rep);
        black_box(hid.pop_matching(0x1234, 0x5678, 1).unwrap());
    }
    let dt5 = t5.elapsed().as_secs_f64();
    println!(
        "BENCH driver_hid_queue_100k: ns/iter={:.2}",
        (dt5 * 1e9) / (iters as f64)
    );

    // 6. GrantTable::encode_active_grants vs encode_active_grants_into across full 16 grants (50k)
    let mut full_grants = GrantTable::default();
    for idx in 0..16u8 {
        full_grants
            .grant(DriverCapability::PciMmio {
                bus: 1,
                dev: idx,
                func: 0,
                bar_index: 0,
                max_bytes: 4096,
                allow_write: true,
            })
            .unwrap();
    }
    let t6 = Instant::now();
    for _ in 0..50_000u64 {
        black_box(full_grants.encode_active_grants());
    }
    let dt6 = t6.elapsed().as_secs_f64();
    println!(
        "BENCH driver_encode_active_grants_50k: ns/call={:.2}",
        (dt6 * 1e9) / 50_000.0
    );

    let mut grants_scratch = [0u8; MAX_DRIVER_GRANTS * GRANT_INFO_WIRE_LEN];
    let t6z = Instant::now();
    for _ in 0..50_000u64 {
        black_box(
            full_grants
                .encode_active_grants_into(black_box(&mut grants_scratch))
                .unwrap(),
        );
    }
    let dt6z = t6z.elapsed().as_secs_f64();
    println!(
        "BENCH driver_encode_active_grants_50k_zeroalloc: ns/call={:.2}",
        (dt6z * 1e9) / 50_000.0
    );

    // 7. DriverRegistry::encode + decode (10k) and zero-alloc encode_into (10k)
    let mut reg = DriverRegistry::new();
    for i in 1..=4u32 {
        let mut m1 = make_manifest(i);
        m1.revision = 1;
        m1.rollback_revision = None;
        reg.record_trial(&m1, true, true, None, String::from("ok"))
            .unwrap();
        reg.install(m1, true).unwrap();
        let m2 = make_manifest(i);
        reg.record_trial(&m2, true, true, None, String::from("ok-v2"))
            .unwrap();
        reg.install(m2, true).unwrap();
    }
    let reg_iters = 10_000u64;
    let t7 = Instant::now();
    for _ in 0..reg_iters {
        let blob = reg.encode().unwrap();
        black_box(DriverRegistry::decode(black_box(&blob)).unwrap());
    }
    let dt7 = t7.elapsed().as_secs_f64();
    println!(
        "BENCH driver_registry_codec_10k: ns/rt={:.2}",
        (dt7 * 1e9) / (reg_iters as f64)
    );

    let mut reg_scratch = vec![0u8; MAX_DRIVER_STORE_BYTES];
    let t7z = Instant::now();
    for _ in 0..reg_iters {
        let len = reg.encode_into(black_box(&mut reg_scratch)).unwrap();
        black_box(len);
    }
    let dt7z = t7z.elapsed().as_secs_f64();
    println!(
        "BENCH driver_registry_encode_10k_zeroalloc: ns/call={:.2}",
        (dt7z * 1e9) / (reg_iters as f64)
    );
}
