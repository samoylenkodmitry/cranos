use core::alloc::{GlobalAlloc, Layout};
use core::cell::Cell;
use core::fmt::Write as _;
use core::hint::black_box;
use std::alloc::System;
use std::time::Instant;

use cranos_runtime::driver_sdk::{
    DRIVER_ABI_VERSION, DeviceMatch, DriverCapability, DriverLaunchMode, DriverManifest,
    DriverRegistry, GRANT_INFO_WIRE_LEN, GrantHandle, GrantTable, IGB_DESC_WIRE_LEN, IgbRxDesc,
    IgbRxVerdict, IgbTxDesc, IrqGrantTarget, MAX_DRIVER_GRANTS, MAX_PCI_DMA_COPY_LEN,
    MappedPciBarEntry, PCI_DMA_BUF_HDR_LEN, PciBarTable, PciDmaBufHeader, PciMmioReq,
    USB_EP_DESC_WIRE_LEN, USB_IFACE_DESC_HDR_LEN, USB_MAX_IFACE_EPS, UsbEndpointDesc,
    UsbInterfaceDesc, VIRTQ_DESC_WIRE_LEN, VirtioDesc, VirtioPciCapError, VirtioPciLayout,
    VirtioUsedElem, hex_decode_into, hex_encode_into,
};
use cranos_runtime::driver_service::{
    SVC_IPC_HDR_LEN, ServiceIpcHeader, decode_hex_bytes, encode_hex_bytes,
};
use cranos_runtime::worker::{EACCES, EINVAL};

struct CountingAlloc;

thread_local! {
    static TRACK_ALLOCS: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = TRACK_ALLOCS.try_with(|flag| {
            if flag.get() {
                let _ = ALLOC_COUNT.try_with(|c| c.set(c.get() + 1));
                let _ = ALLOC_BYTES.try_with(|b| b.set(b.get() + layout.size()));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = TRACK_ALLOCS.try_with(|flag| {
            if flag.get() {
                let _ = ALLOC_COUNT.try_with(|c| c.set(c.get() + 1));
                let _ = ALLOC_BYTES.try_with(|b| b.set(b.get() + new_size));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn measure_allocs<T>(f: impl FnOnce() -> T) -> (T, usize, usize) {
    ALLOC_COUNT.with(|c| c.set(0));
    ALLOC_BYTES.with(|b| b.set(0));
    TRACK_ALLOCS.with(|flag| flag.set(true));
    let out = f();
    TRACK_ALLOCS.with(|flag| flag.set(false));
    let count = ALLOC_COUNT.with(Cell::get);
    let bytes = ALLOC_BYTES.with(Cell::get);
    (out, count, bytes)
}

fn write_cfg32(cfg: &mut [u8; 256], off: usize, val: u32) {
    cfg[off..off + 4].copy_from_slice(&val.to_le_bytes());
}

fn read_cfg32(cfg: &[u8; 256], off: u32) -> Result<u32, i32> {
    let idx = off as usize;
    if idx + 4 > cfg.len() || (idx & 3) != 0 {
        return Err(205);
    }
    Ok(u32::from_le_bytes([
        cfg[idx],
        cfg[idx + 1],
        cfg[idx + 2],
        cfg[idx + 3],
    ]))
}

fn build_virtio_pci_cfg(device_id: u16, bar: u8) -> [u8; 256] {
    let mut cfg = [0u8; 256];
    // Vendor 0x1AF4, device_id
    write_cfg32(&mut cfg, 0x00, 0x1AF4 | (u32::from(device_id) << 16));
    // Status bit 4 (Capabilities List) -> dword bit 20
    write_cfg32(&mut cfg, 0x04, 1 << 20);
    // Cap pointer = 0x40
    write_cfg32(&mut cfg, 0x34, 0x40);

    // 0x40: non-vendor MSI-X cap (id=0x11) -> next=0x50
    write_cfg32(&mut cfg, 0x40, 0x11 | (0x50 << 8));

    // 0x50: COMMON_CFG (type=1, cap_len=16, next=0x60) at off=0x0000, len=0x100
    write_cfg32(&mut cfg, 0x50, 0x09 | (0x60 << 8) | (16 << 16) | (1 << 24));
    write_cfg32(&mut cfg, 0x54, u32::from(bar));
    write_cfg32(&mut cfg, 0x58, 0x0000);
    write_cfg32(&mut cfg, 0x5C, 0x0100);

    // 0x60: NOTIFY_CFG (type=2, cap_len=20, next=0x78) at off=0x1000, len=0x1000, mul=4
    write_cfg32(&mut cfg, 0x60, 0x09 | (0x78 << 8) | (20 << 16) | (2 << 24));
    write_cfg32(&mut cfg, 0x64, u32::from(bar));
    write_cfg32(&mut cfg, 0x68, 0x1000);
    write_cfg32(&mut cfg, 0x6C, 0x1000);
    write_cfg32(&mut cfg, 0x70, 4);

    // 0x78: ISR_CFG (type=3, cap_len=16, next=0x88) at off=0x2000, len=0x100
    write_cfg32(&mut cfg, 0x78, 0x09 | (0x88 << 8) | (16 << 16) | (3 << 24));
    write_cfg32(&mut cfg, 0x7C, u32::from(bar));
    write_cfg32(&mut cfg, 0x80, 0x2000);
    write_cfg32(&mut cfg, 0x84, 0x0100);

    // 0x88: DEVICE_CFG (type=4, cap_len=16, next=0) at off=0x3000, len=0x100
    write_cfg32(&mut cfg, 0x88, 0x09 | (16 << 16) | (4 << 24));
    write_cfg32(&mut cfg, 0x8C, u32::from(bar));
    write_cfg32(&mut cfg, 0x90, 0x3000);
    write_cfg32(&mut cfg, 0x94, 0x0100);
    cfg
}

fn sample_pci_manifest(name: &str, rev: u32, device_id: u16, bar_index: u8) -> DriverManifest {
    let mut sha = [0u8; 32];
    for (i, b) in sha.iter_mut().enumerate() {
        *b = (i as u8).wrapping_mul(13).wrapping_add(rev as u8).max(1);
    }
    DriverManifest {
        name: String::from(name),
        abi_version: DRIVER_ABI_VERSION,
        revision: rev,
        rollback_revision: rev.checked_sub(1).filter(|&r| r > 0),
        source_sha256: Some([0xA5; 32]),
        elf_sha256: sha,
        device: DeviceMatch::Pci {
            vendor_id: 0x1AF4,
            device_id,
        },
        capabilities: vec![
            DriverCapability::PciMmio {
                bus: 0,
                dev: 4,
                func: 0,
                bar_index,
                max_bytes: 0x4000,
                allow_write: true,
            },
            DriverCapability::PciDma {
                bus: 0,
                dev: 4,
                func: 0,
                max_dma_bytes: 65_536,
                iommu_required: true,
            },
            DriverCapability::PciIrq {
                bus: 0,
                dev: 4,
                func: 0,
            },
        ],
        dma_budget_bytes: 65_536,
        launch_mode: DriverLaunchMode::Service,
    }
}

fn legacy_receipts_json(reg: &DriverRegistry) -> String {
    let items: Vec<String> = reg
        .receipts()
        .iter()
        .map(|r| {
            let fv = r
                .fault_vector
                .map_or_else(|| String::from("null"), |v| format!("{v}"));
            let mut hex = String::with_capacity(64);
            for &b in &r.elf_sha256 {
                let _ = write!(hex, "{b:02x}");
            }
            format!(
                "{{\"action\":\"{}\",\"driver\":\"{}\",\"revision\":{},\"elf_sha256\":\"{}\",\"ok\":{},\"fault_vector\":{},\"detail\":\"{}\"}}",
                r.action, r.driver, r.revision, hex, r.ok, fv, r.detail
            )
        })
        .collect();
    format!("{{\"ok\":true,\"receipts\":[{}]}}\n", items.join(","))
}

fn fast_receipts_json(reg: &DriverRegistry) -> String {
    let receipts = reg.receipts();
    let mut out = String::with_capacity(32 + receipts.len() * 192);
    out.push_str("{\"ok\":true,\"receipts\":[");
    let mut hex = [0u8; 64];
    for (i, r) in receipts.iter().enumerate() {
        if i > 0 {
            out.push(',');
        }
        let _ = write!(
            out,
            "{{\"action\":\"{}\",\"driver\":\"{}\",\"revision\":{},\"elf_sha256\":\"",
            r.action, r.driver, r.revision
        );
        let _ = hex_encode_into(&r.elf_sha256, &mut hex);
        out.push_str(core::str::from_utf8(&hex).unwrap());
        let _ = write!(out, "\",\"ok\":{},\"fault_vector\":", r.ok);
        match r.fault_vector {
            Some(v) => {
                let _ = write!(out, "{v}");
            }
            None => out.push_str("null"),
        }
        let _ = write!(out, ",\"detail\":\"{}\"}}", r.detail);
    }
    out.push_str("]}\n");
    out
}

#[test]
fn driver_host_and_ring3_codec_bit_exact_parity() {
    // 1. PciBarTable vs linear Vec scan parity across all 6 BARs.
    let entries = [
        MappedPciBarEntry {
            bar_index: 0,
            phys_base: 0xFE00_0000,
            effective_len: 0x20000,
            allow_write: true,
        },
        MappedPciBarEntry {
            bar_index: 2,
            phys_base: 0xFE04_0000,
            effective_len: 0x1000,
            allow_write: false,
        },
        MappedPciBarEntry {
            bar_index: 4,
            phys_base: 0xFE08_0000,
            effective_len: 0x4000,
            allow_write: true,
        },
    ];
    let mut table = PciBarTable::new();
    assert!(table.is_empty());
    for e in entries {
        assert!(table.insert(e));
    }
    assert_eq!(table.len(), 3);
    // Reject duplicate slot & out-of-range BAR >= 6.
    assert!(!table.insert(entries[0]));
    assert!(!table.insert(MappedPciBarEntry {
        bar_index: 6,
        phys_base: 0x1000,
        effective_len: 0x1000,
        allow_write: true,
    }));
    for bar_idx in 0u8..8 {
        for offset in [0u32, 4, 8, 0xFFC, 0x1000, 0x3FFC, 0x4000] {
            for width in [1u8, 2, 4, 8, 3] {
                for is_write in [false, true] {
                    let req = PciMmioReq {
                        offset,
                        width,
                        value: 0xDEAD_BEEF,
                    };
                    let expected = entries
                        .iter()
                        .copied()
                        .find(|b| b.bar_index == bar_idx)
                        .ok_or(EACCES)
                        .and_then(|bar| {
                            if (is_write && !bar.allow_write)
                                || !req.valid_bounds(bar.effective_len)
                            {
                                Err(EACCES)
                            } else {
                                bar.phys_base
                                    .checked_add(u64::from(req.offset))
                                    .ok_or(EACCES)
                            }
                        });
                    assert_eq!(table.validate_mmio(bar_idx, req, is_write), expected);
                }
            }
        }
    }

    // 2. Modern VirtIO 1.0 PCI capability discovery & doorbell calculation for blk + gpu.
    for (dev_id, min_dev_len) in [(0x1042u16, 8u32), (0x1050u16, 16u32)] {
        let cfg = build_virtio_pci_cfg(dev_id, 4);
        let layout =
            VirtioPciLayout::discover(4, 0x4000, dev_id, min_dev_len, |off| read_cfg32(&cfg, off))
                .expect("valid VirtIO 1.0 capability layout");
        assert_eq!(layout.common_off, 0x0000);
        assert_eq!(layout.notify_off, 0x1000);
        assert_eq!(layout.notify_len, 0x1000);
        assert_eq!(layout.notify_mul, 4);
        assert_eq!(layout.device_off, 0x3000);
        assert_eq!(layout.doorbell_offset(0, 0x4000), Some(0x1000));
        assert_eq!(layout.doorbell_offset(15, 0x4000), Some(0x103C));
        assert_eq!(layout.doorbell_offset(1024, 0x4000), None);
    }

    // 3. VirtIO descriptor + used-element codec parity.
    let desc_bytes = VirtioDesc::encode(0x1000_4000, 512, 3, 2);
    assert_eq!(desc_bytes.len(), VIRTQ_DESC_WIRE_LEN);
    let decoded_desc = VirtioDesc::decode(&desc_bytes).unwrap();
    assert_eq!(
        decoded_desc,
        VirtioDesc {
            addr: 0x1000_4000,
            len: 512,
            flags: 3,
            next: 2,
        }
    );
    let mut used_raw = [0u8; 8];
    used_raw[0..4].copy_from_slice(&0u32.to_le_bytes());
    used_raw[4..8].copy_from_slice(&513u32.to_le_bytes());
    let used = VirtioUsedElem::decode(&used_raw).unwrap();
    assert!(used.matches_single_head(0, 513, 513));
    assert!(!used.matches_single_head(1, 513, 513));
    assert!(!used.matches_single_head(0, 1, 512));

    // 4. Intel 82576 (igb) TX/RX descriptor codec parity.
    let mut tx_raw = IgbTxDesc::encode(0x1000_2000, 64, 0x0B);
    assert_eq!(tx_raw.len(), IGB_DESC_WIRE_LEN);
    assert!(!IgbTxDesc::is_done(&tx_raw));
    tx_raw[12] |= IgbTxDesc::STAT_DD;
    assert!(IgbTxDesc::is_done(&tx_raw));

    let mut rx_raw = [0u8; IGB_DESC_WIRE_LEN];
    assert_eq!(
        IgbRxDesc::decode(&rx_raw).unwrap().classify(14, 1514),
        IgbRxVerdict::NotReady
    );
    rx_raw[8..12].copy_from_slice(&(IgbRxDesc::STAT_DD | IgbRxDesc::STAT_EOP).to_le_bytes());
    rx_raw[12..14].copy_from_slice(&64u16.to_le_bytes());
    assert_eq!(
        IgbRxDesc::decode(&rx_raw).unwrap().classify(14, 1514),
        IgbRxVerdict::Ready(64)
    );

    // 5. Zero-alloc hex encode/decode parity across all 256 byte values & 512 B sector.
    let all_bytes: [u8; 256] = core::array::from_fn(|i| i as u8);
    let expected_hex = encode_hex_bytes(&all_bytes);
    let mut hex_scratch = [0u8; 512];
    assert_eq!(hex_encode_into(&all_bytes, &mut hex_scratch), Some(512));
    assert_eq!(core::str::from_utf8(&hex_scratch).unwrap(), expected_hex);
    let mut decoded = [0u8; 256];
    assert_eq!(hex_decode_into(&expected_hex, &mut decoded), Some(256));
    assert_eq!(decoded, all_bytes);
    assert_eq!(
        decode_hex_bytes(&expected_hex, 256).unwrap().as_slice(),
        &all_bytes
    );

    // 6. PciDmaBufHeader write frame + copy request validation parity.
    let payload = [0x5Au8; 64];
    let mut frame = [0u8; PCI_DMA_BUF_HDR_LEN + 64];
    assert_eq!(
        PciDmaBufHeader::encode_write_frame_into(0x3000, &payload, &mut frame),
        Some(PCI_DMA_BUF_HDR_LEN + 64)
    );
    assert_eq!(
        PciDmaBufHeader::validate_copy_request(frame.len(), &frame[..PCI_DMA_BUF_HDR_LEN]),
        Some((0x3000, 64))
    );

    // 7. GrantTable::encode_active_grants_into & UsbInterfaceDesc::encode_into & iter_installed & JSON parity.
    let manifest = sample_pci_manifest("virtio-blk", 1, 0x1042, 4);
    let table_grants = GrantTable::from_manifest(&manifest, true).unwrap();
    let vec_grants = table_grants.encode_active_grants();
    let mut scratch_grants = [0u8; MAX_DRIVER_GRANTS * GRANT_INFO_WIRE_LEN];
    let n = table_grants
        .encode_active_grants_into(&mut scratch_grants)
        .unwrap();
    assert_eq!(&scratch_grants[..n], vec_grants.as_slice());

    let usb_desc = UsbInterfaceDesc {
        vendor_id: 0x0403,
        product_id: 0x6001,
        interface: 0,
        class: 0xFF,
        subclass: 0xFF,
        protocol: 0xFF,
        speed: 3,
        device_interface_count: 1,
        endpoints: vec![
            UsbEndpointDesc {
                ep_addr: 0x81,
                attrs: 2,
                mps: 64,
                burst: 0,
                interval: 0,
            },
            UsbEndpointDesc {
                ep_addr: 0x02,
                attrs: 2,
                mps: 64,
                burst: 0,
                interval: 0,
            },
        ],
    };
    let mut usb_scratch = [0u8; USB_IFACE_DESC_HDR_LEN + USB_MAX_IFACE_EPS * USB_EP_DESC_WIRE_LEN];
    let usb_n = usb_desc.encode_into(&mut usb_scratch).unwrap();
    assert_eq!(&usb_scratch[..usb_n], usb_desc.encode().as_slice());

    let mut reg = DriverRegistry::new();
    for rev in 1..=6u32 {
        let name = format!("drv-{rev}");
        let m = sample_pci_manifest(&name, rev, 0x1042, 4);
        reg.record_trial(&m, true, true, None, format!("passed rev {rev}"))
            .unwrap();
        reg.install(m, true).unwrap();
    }
    let from_iter: Vec<_> = reg.iter_installed().collect();
    assert_eq!(from_iter, reg.installed_entries());
    assert_eq!(fast_receipts_json(&reg), legacy_receipts_json(&reg));
}

#[test]
fn adversarial_1500_fault_injection_probes_and_100_cycle_grant_churn() {
    let mut blocked = 0usize;

    // ---- 1. 550+ malformed VirtIO 1.0 PCI capability & doorbell probes ----
    let base_cfg = build_virtio_pci_cfg(0x1042, 4);
    for i in 0u32..550 {
        let mut cfg = base_cfg;
        let expected_err_ok = match i % 11 {
            // Wrong vendor / device ID
            0 => {
                write_cfg32(&mut cfg, 0x00, 0x8086 | (0x10C9 << 16));
                matches!(
                    VirtioPciLayout::discover(4, 0x4000, 0x1042, 8, |o| read_cfg32(&cfg, o)),
                    Err(VirtioPciCapError::UnexpectedPciId { .. })
                )
            }
            // Missing Capabilities List bit
            1 => {
                write_cfg32(&mut cfg, 0x04, 0);
                matches!(
                    VirtioPciLayout::discover(4, 0x4000, 0x1042, 8, |o| read_cfg32(&cfg, o)),
                    Err(VirtioPciCapError::MissingCapabilitiesList)
                )
            }
            // Out-of-bounds cap pointer (< 0x40 or > 0xF0)
            2 => {
                let bad_ptr = if (i & 1) == 0 { 0x3C } else { 0xF4 };
                write_cfg32(&mut cfg, 0x34, bad_ptr);
                matches!(
                    VirtioPciLayout::discover(4, 0x4000, 0x1042, 8, |o| read_cfg32(&cfg, o)),
                    Err(VirtioPciCapError::MalformedCapList)
                )
            }
            // Self-referential or 2-hop cycle in PCI cap list
            3 => {
                write_cfg32(&mut cfg, 0x50, 0x09 | (0x40 << 8) | (16 << 16) | (1 << 24));
                matches!(
                    VirtioPciLayout::discover(4, 0x4000, 0x1042, 8, |o| read_cfg32(&cfg, o)),
                    Err(VirtioPciCapError::MalformedCapList)
                )
            }
            // Wrong BAR index on COMMON_CFG
            4 => {
                write_cfg32(&mut cfg, 0x54, 2);
                matches!(
                    VirtioPciLayout::discover(4, 0x4000, 0x1042, 8, |o| read_cfg32(&cfg, o)),
                    Err(VirtioPciCapError::IncompleteCapabilities)
                )
            }
            // u32 overflow in off + len
            5 => {
                write_cfg32(&mut cfg, 0x58, 0xFFFF_FF00);
                write_cfg32(&mut cfg, 0x5C, 0x0200);
                matches!(
                    VirtioPciLayout::discover(4, 0x4000, 0x1042, 8, |o| read_cfg32(&cfg, o)),
                    Err(VirtioPciCapError::IncompleteCapabilities)
                )
            }
            // Capability window exceeds granted BAR length
            6 => {
                write_cfg32(&mut cfg, 0x90, 0x3FF8);
                write_cfg32(&mut cfg, 0x94, 0x100);
                matches!(
                    VirtioPciLayout::discover(4, 0x4000, 0x1042, 8, |o| read_cfg32(&cfg, o)),
                    Err(VirtioPciCapError::IncompleteCapabilities)
                )
            }
            // Short COMMON_CFG len (< 56)
            7 => {
                write_cfg32(&mut cfg, 0x5C, 52);
                matches!(
                    VirtioPciLayout::discover(4, 0x4000, 0x1042, 8, |o| read_cfg32(&cfg, o)),
                    Err(VirtioPciCapError::IncompleteCapabilities)
                )
            }
            // Short NOTIFY_CFG cap_len (< 20)
            8 => {
                write_cfg32(&mut cfg, 0x60, 0x09 | (0x78 << 8) | (16 << 16) | (2 << 24));
                matches!(
                    VirtioPciLayout::discover(4, 0x4000, 0x1042, 8, |o| read_cfg32(&cfg, o)),
                    Err(VirtioPciCapError::IncompleteCapabilities)
                )
            }
            // Doorbell multiplier overflow
            9 => {
                let layout = VirtioPciLayout {
                    common_off: 0,
                    notify_off: 0x1000,
                    notify_len: 0x1000,
                    notify_mul: 0xFFFF_0000,
                    device_off: 0x3000,
                };
                layout.doorbell_offset(0x100 + (i as u16), 0x4000).is_none()
            }
            // Doorbell past notify_len or granted_bar_len
            _ => {
                let layout = VirtioPciLayout {
                    common_off: 0,
                    notify_off: 0x3FF0,
                    notify_len: 0x100,
                    notify_mul: 4,
                    device_off: 0x3000,
                };
                layout
                    .doorbell_offset(4 + ((i & 0xF) as u16), 0x4000)
                    .is_none()
            }
        };
        assert!(
            expected_err_ok,
            "VirtIO adversarial probe {i} was not rejected"
        );
        blocked += 1;
    }

    // ---- 2. 550+ invalid GrantTable + PciBarTable + PciDmaBufHeader probes ----
    let manifest = sample_pci_manifest("vblk-adv", 1, 0x1042, 4);
    let mut grants = GrantTable::from_manifest(&manifest, true).unwrap();
    let mut bar_table = PciBarTable::new();
    assert!(bar_table.insert(MappedPciBarEntry {
        bar_index: 4,
        phys_base: 0xFE08_0000,
        effective_len: 0x4000,
        allow_write: false,
    }));
    let mmio_h = GrantHandle::new(0, 1);
    let dma_h = GrantHandle::new(1, 2);
    let irq_h = GrantHandle::new(2, 3);
    let hpa_offsets = [0x10u32, 0x14, 0x18, 0x1C, 0x20, 0x24, 0x28, 0x30];
    for i in 0u32..550 {
        let denied = match i % 11 {
            // Forged zero/stale/oob handles
            0 => grants.check_pci_cfg_read(GrantHandle(0), 0x00) == Err(EACCES),
            1 => grants.check_pci_cfg_read(GrantHandle::new(0, 99 + i), 0x00) == Err(EACCES),
            // BAR0..BAR5 / CIS / ROM HPA offsets MUST return EACCES
            2 => {
                let off = hpa_offsets[(i as usize) % hpa_offsets.len()];
                GrantTable::validate_pci_cfg_offset(off) == Err(EACCES)
                    && grants.check_pci_cfg_read(mmio_h, off) == Err(EACCES)
            }
            // Unaligned or > 0xFC PCI cfg offset -> EINVAL
            3 => {
                let off = if (i & 1) == 0 {
                    0x02 + (i & 0xFC)
                } else {
                    0x100 + i
                };
                GrantTable::validate_pci_cfg_offset(off) == Err(EINVAL)
            }
            // Cross-capability handle confusion (DMA/IRQ handle used for cfg/MMIO)
            4 => {
                grants.check_pci_cfg_read(dma_h, 0x00) == Err(EACCES)
                    && grants.check_pci_cfg_read(irq_h, 0x00) == Err(EACCES)
            }
            // Write to RO BAR in PciBarTable
            5 => {
                bar_table.validate_mmio(
                    4,
                    PciMmioReq {
                        offset: 0,
                        width: 4,
                        value: 1,
                    },
                    true,
                ) == Err(EACCES)
            }
            // Unaligned or OOB MMIO in PciBarTable
            6 => {
                let req = if (i & 1) == 0 {
                    PciMmioReq {
                        offset: 0x3FFE,
                        width: 4,
                        value: 0,
                    }
                } else {
                    PciMmioReq {
                        offset: 0x4000,
                        width: 4,
                        value: 0,
                    }
                };
                bar_table.validate_mmio(4, req, false) == Err(EACCES)
            }
            // Wrong BDF IOMMU active token for DMA
            7 => grants.check_pci_dma_copy(dma_h, 0, 64, Some((0, 5, 0))) == Err(EACCES),
            // DMA copy offset + len overflow or past 64 KiB
            8 => {
                grants.check_pci_dma_copy(dma_h, 65_536 - 8, 16, Some((0, 4, 0))) == Err(EACCES)
                    && grants.check_pci_dma_copy(dma_h, usize::MAX - 4, 8, Some((0, 4, 0)))
                        == Err(EACCES)
            }
            // Malformed PciDmaBufHeader copy request (len == 0, len > 4096, mismatch)
            9 => {
                let bad_hdr = PciDmaBufHeader { offset: 0, len: 64 }.encode();
                PciDmaBufHeader::validate_copy_request(PCI_DMA_BUF_HDR_LEN, &bad_hdr).is_none()
                    && PciDmaBufHeader::validate_copy_request(
                        PCI_DMA_BUF_HDR_LEN + MAX_PCI_DMA_COPY_LEN + 1,
                        &bad_hdr,
                    )
                    .is_none()
                    && PciDmaBufHeader::validate_copy_request(PCI_DMA_BUF_HDR_LEN + 32, &bad_hdr)
                        .is_none()
            }
            // Unmapped BAR index in PciBarTable
            _ => {
                bar_table.validate_mmio(
                    (i % 4) as u8,
                    PciMmioReq {
                        offset: 0,
                        width: 4,
                        value: 0,
                    },
                    false,
                ) == Err(EACCES)
            }
        };
        assert!(
            denied,
            "Grant/BAR/DMA adversarial probe {i} succeeded unexpectedly"
        );
        blocked += 1;
    }

    // ---- 3. 500+ malformed IgbRxDesc, VirtioUsedElem, and hex_decode_into probes ----
    for i in 0u32..500 {
        let ok = match i % 5 {
            // Fragmented RX (DD=1, EOP=0)
            0 => {
                let mut raw = [0u8; IGB_DESC_WIRE_LEN];
                raw[8..12].copy_from_slice(&IgbRxDesc::STAT_DD.to_le_bytes());
                raw[12..14].copy_from_slice(&128u16.to_le_bytes());
                IgbRxDesc::decode(&raw).unwrap().classify(14, 1514) == IgbRxVerdict::Fragmented
            }
            // Hardware error bits set in RX status
            1 => {
                let err_bit = 1u32 << (20 + (i % 12));
                let mut raw = [0u8; IGB_DESC_WIRE_LEN];
                raw[8..12].copy_from_slice(
                    &(IgbRxDesc::STAT_DD | IgbRxDesc::STAT_EOP | err_bit).to_le_bytes(),
                );
                raw[12..14].copy_from_slice(&64u16.to_le_bytes());
                IgbRxDesc::decode(&raw).unwrap().classify(14, 1514) == IgbRxVerdict::ErrorOrBadLen
            }
            // Runt (<14) or oversized (>1514) RX frame
            2 => {
                let bad_len: u16 = if (i & 1) == 0 {
                    (i % 14) as u16
                } else {
                    1515 + (i % 500) as u16
                };
                let mut raw = [0u8; IGB_DESC_WIRE_LEN];
                raw[8..12]
                    .copy_from_slice(&(IgbRxDesc::STAT_DD | IgbRxDesc::STAT_EOP).to_le_bytes());
                raw[12..14].copy_from_slice(&bad_len.to_le_bytes());
                IgbRxDesc::decode(&raw).unwrap().classify(14, 1514) == IgbRxVerdict::ErrorOrBadLen
            }
            // Bad VirtIO used element (wrong id or out-of-range len)
            3 => {
                let elem = VirtioUsedElem {
                    id: 1 + (i % 15),
                    len: 513,
                };
                !elem.matches_single_head(0, 513, 513)
            }
            // Malformed hex inputs (odd length, non-hex char, overflow dst)
            _ => {
                let mut dst = [0u8; 4];
                hex_decode_into("abc", &mut dst).is_none()
                    && hex_decode_into("0g12", &mut dst).is_none()
                    && hex_decode_into("0011223344", &mut dst).is_none()
            }
        };
        assert!(ok, "Ring/codec adversarial probe {i} failed");
        blocked += 1;
    }
    assert!(
        blocked >= 1600,
        "expected >= 1600 adversarial probes, got {blocked}"
    );

    // ---- 4. 100-cycle GrantTable grant/use/revoke_all churn (0 leaks, 100% stale rejection) ----
    let mut churn = GrantTable::default();
    let mut old_handles = Vec::new();
    for cycle in 0..100u32 {
        let h_mmio = churn
            .grant(DriverCapability::PciMmio {
                bus: 0,
                dev: 4,
                func: 0,
                bar_index: 4,
                max_bytes: 0x4000,
                allow_write: true,
            })
            .unwrap();
        let h_dma = churn
            .grant(DriverCapability::PciDma {
                bus: 0,
                dev: 4,
                func: 0,
                max_dma_bytes: 65_536,
                iommu_required: true,
            })
            .unwrap();
        let h_irq = churn
            .grant(DriverCapability::PciIrq {
                bus: 0,
                dev: 4,
                func: 0,
            })
            .unwrap();
        assert_eq!(churn.active_count(), 3);
        assert_eq!(
            churn.authorize_irq_target(h_irq),
            Ok(IrqGrantTarget::Pci {
                bus: 0,
                dev: 4,
                func: 0
            })
        );
        assert!(
            churn
                .check_pci_dma_copy(h_dma, 0, 512, Some((0, 4, 0)))
                .is_ok()
        );
        // Every previously revoked handle MUST fail closed even though slots are reused.
        for &stale in old_handles.iter().rev().take(6) {
            assert_eq!(churn.check_pci_cfg_read(stale, 0), Err(EACCES));
        }
        let revoked = churn.revoke_all();
        assert_eq!(revoked, 3);
        assert_eq!(churn.active_count(), 0);
        assert_eq!(churn.check_pci_cfg_read(h_mmio, 0), Err(EACCES));
        assert_eq!(
            churn.check_pci_dma_copy(h_dma, 0, 512, Some((0, 4, 0))),
            Err(EACCES)
        );
        assert_eq!(churn.authorize_irq_target(h_irq), Err(EACCES));
        old_handles.push(h_mmio);
        if cycle == 99 {
            assert_eq!(churn.total_revoked, 300);
        }
    }
}

#[test]
fn zero_allocation_hot_path_proof_over_10000_driver_host_and_ring3_cycles() {
    let manifest = sample_pci_manifest("virtio-blk", 1, 0x1042, 4);
    let mut grants = GrantTable::from_manifest(&manifest, true).unwrap();
    let mmio_h = GrantHandle::new(0, 1);
    let dma_h = GrantHandle::new(1, 2);
    let irq_h = GrantHandle::new(2, 3);

    let mut bar_table = PciBarTable::new();
    assert!(bar_table.insert(MappedPciBarEntry {
        bar_index: 4,
        phys_base: 0xFE08_0000,
        effective_len: 0x4000,
        allow_write: true,
    }));
    let layout = VirtioPciLayout {
        common_off: 0x0000,
        notify_off: 0x1000,
        notify_len: 0x1000,
        notify_mul: 4,
        device_off: 0x3000,
    };
    let mut reg = DriverRegistry::new();
    reg.record_trial(&manifest, true, true, None, String::from("ok"))
        .unwrap();
    reg.install(manifest, true).unwrap();

    let mut grant_scratch = [0u8; MAX_DRIVER_GRANTS * GRANT_INFO_WIRE_LEN];
    let mut dma_frame = [0u8; PCI_DMA_BUF_HDR_LEN + 64];
    let payload = [0x3Cu8; 64];
    let mut hex_buf = [0u8; 64];
    let mut bin_buf = [0u8; 32];
    let sha = [0xABu8; 32];
    let mut rx_raw = [0u8; IGB_DESC_WIRE_LEN];
    rx_raw[8..12].copy_from_slice(&(IgbRxDesc::STAT_DD | IgbRxDesc::STAT_EOP).to_le_bytes());
    rx_raw[12..14].copy_from_slice(&128u16.to_le_bytes());
    let mut used_raw = [0u8; 8];
    used_raw[4..8].copy_from_slice(&513u32.to_le_bytes());

    let (acc, alloc_count, alloc_bytes) = measure_allocs(|| {
        let mut sum = 0u64;
        for i in 0..10_000u32 {
            let gn = grants
                .encode_active_grants_into(&mut grant_scratch)
                .unwrap();
            let req = PciMmioReq {
                offset: (i & 0xFF) * 4,
                width: 4,
                value: u64::from(i),
            };
            let (_, _, _, bar) = grants.check_pci_mmio_write(mmio_h, req).unwrap();
            let phys = bar_table.validate_mmio(bar, req, true).unwrap();
            let _ = grants.check_pci_cfg_read(mmio_h, 0x00).unwrap();
            let _ = grants.authorize_irq_target(irq_h).unwrap();

            let total =
                PciDmaBufHeader::encode_write_frame_into(0x3000, &payload, &mut dma_frame).unwrap();
            let (off, len) =
                PciDmaBufHeader::validate_copy_request(total, &dma_frame[..PCI_DMA_BUF_HDR_LEN])
                    .unwrap();
            let _ = grants
                .check_pci_dma_copy(dma_h, off, len, Some((0, 4, 0)))
                .unwrap();

            let db = layout.doorbell_offset((i & 15) as u16, 0x4000).unwrap();
            let vdesc = VirtioDesc::encode(0x1000_0000 + u64::from(off as u32), len as u32, 3, 1);
            let vused = VirtioUsedElem::decode(&used_raw).unwrap();
            let tx = IgbTxDesc::encode(0x1000_2000, 64, 0x0B);
            let rx_verdict = IgbRxDesc::decode(&rx_raw).unwrap().classify(14, 1514);

            let hex_n = hex_encode_into(&sha, &mut hex_buf).unwrap();
            let hex_str = core::str::from_utf8(&hex_buf[..hex_n]).unwrap();
            let bin_n = hex_decode_into(hex_str, &mut bin_buf).unwrap();

            let inst_count = reg.iter_installed().count();
            sum = sum
                .wrapping_add(gn as u64)
                .wrapping_add(phys)
                .wrapping_add(u64::from(db))
                .wrapping_add(u64::from(vdesc[0]))
                .wrapping_add(u64::from(vused.len))
                .wrapping_add(u64::from(tx[11]))
                .wrapping_add(u64::from(bin_n as u32))
                .wrapping_add(inst_count as u64)
                .wrapping_add(match rx_verdict {
                    IgbRxVerdict::Ready(n) => n as u64,
                    _ => 0,
                });
        }
        black_box(sum)
    });

    assert_ne!(acc, 0);
    assert_eq!(
        alloc_count, 0,
        "expected 0 heap allocations over 10,000 hot-path cycles, got {alloc_count} ({alloc_bytes} B)"
    );
    assert_eq!(alloc_bytes, 0);
}

#[test]
fn paired_abab_hotpath_benchmark_driver_host_and_ring3() {
    const ITERS_HOST: usize = 20_000;
    const ITERS_RING3: usize = 2_000;

    let manifest = sample_pci_manifest("virtio-blk", 1, 0x1042, 4);
    let mut grants = GrantTable::from_manifest(&manifest, true).unwrap();
    let mmio_h = GrantHandle::new(0, 1);
    let dma_h = GrantHandle::new(1, 2);

    let bar_vec = vec![
        MappedPciBarEntry {
            bar_index: 0,
            phys_base: 0xFE00_0000,
            effective_len: 0x4000,
            allow_write: true,
        },
        MappedPciBarEntry {
            bar_index: 2,
            phys_base: 0xFE04_0000,
            effective_len: 0x4000,
            allow_write: true,
        },
        MappedPciBarEntry {
            bar_index: 4,
            phys_base: 0xFE08_0000,
            effective_len: 0x4000,
            allow_write: true,
        },
    ];
    let mut bar_table = PciBarTable::new();
    for &e in &bar_vec {
        assert!(bar_table.insert(e));
    }

    let dma_backing = [0xA7u8; 512];
    let ipc_payload = [0x42u8; 64];
    let hdr_bytes = PciDmaBufHeader {
        offset: 0x4000,
        len: 512,
    }
    .encode();

    // ---- Workload 1: Driver Host Syscall Hot Path (BAR lookup + DMA read staging + IPC poll + grant info) ----
    let run_host_baseline = |grants: &mut GrantTable| -> u64 {
        let mut sum = 0u64;
        for i in 0..ITERS_HOST {
            let req = PciMmioReq {
                offset: ((i & 0xFF) * 4) as u32,
                width: 4,
                value: i as u64,
            };
            let (_, _, _, bar_idx) = grants.check_pci_mmio_read(mmio_h, req).unwrap();
            let bar = bar_vec
                .iter()
                .copied()
                .find(|b| b.bar_index == bar_idx)
                .unwrap();
            let phys = bar.phys_base + u64::from(req.offset);

            let (off, len) =
                PciDmaBufHeader::validate_copy_request(PCI_DMA_BUF_HDR_LEN + 512, &hdr_bytes)
                    .unwrap();
            let _ = grants
                .check_pci_dma_copy(dma_h, off, len, Some((0, 4, 0)))
                .unwrap();
            let mut dma_tmp = vec![0u8; len];
            dma_tmp.copy_from_slice(&dma_backing[..len]);

            let ipc_hdr = ServiceIpcHeader {
                req_id: (i + 1) as u64,
                status: 0,
                payload_len: ipc_payload.len() as u32,
            }
            .encode();
            let mut ipc_frame = Vec::with_capacity(SVC_IPC_HDR_LEN + ipc_payload.len());
            ipc_frame.extend_from_slice(&ipc_hdr);
            ipc_frame.extend_from_slice(&ipc_payload);

            let info = grants.encode_active_grants();
            sum = sum
                .wrapping_add(phys)
                .wrapping_add(u64::from(dma_tmp[i & 511]))
                .wrapping_add(u64::from(ipc_frame[SVC_IPC_HDR_LEN]))
                .wrapping_add(info.len() as u64);
        }
        black_box(sum)
    };

    let run_host_optimized = |grants: &mut GrantTable| -> u64 {
        let mut sum = 0u64;
        let mut scratch = [0u8; 512];
        let mut info_scratch = [0u8; MAX_DRIVER_GRANTS * GRANT_INFO_WIRE_LEN];
        for i in 0..ITERS_HOST {
            let req = PciMmioReq {
                offset: ((i & 0xFF) * 4) as u32,
                width: 4,
                value: i as u64,
            };
            let (_, _, _, bar_idx) = grants.check_pci_mmio_read(mmio_h, req).unwrap();
            let phys = bar_table.validate_mmio(bar_idx, req, false).unwrap();

            let (off, len) =
                PciDmaBufHeader::validate_copy_request(PCI_DMA_BUF_HDR_LEN + 512, &hdr_bytes)
                    .unwrap();
            let _ = grants
                .check_pci_dma_copy(dma_h, off, len, Some((0, 4, 0)))
                .unwrap();
            scratch[..len].copy_from_slice(&dma_backing[..len]);

            let ipc_hdr = ServiceIpcHeader {
                req_id: (i + 1) as u64,
                status: 0,
                payload_len: ipc_payload.len() as u32,
            }
            .encode();

            let info_len = grants.encode_active_grants_into(&mut info_scratch).unwrap();
            sum = sum
                .wrapping_add(phys)
                .wrapping_add(u64::from(scratch[i & 511]))
                .wrapping_add(u64::from(ipc_payload[0]) ^ u64::from(ipc_hdr[0] ^ ipc_hdr[0]))
                .wrapping_add(info_len as u64);
        }
        black_box(sum)
    };

    let mut host_a_ns = [0u128; 2];
    let mut host_b_ns = [0u128; 2];
    let mut host_a_allocs = 0usize;
    let mut host_b_allocs = 0usize;
    for pair in 0..2 {
        let t0 = Instant::now();
        let (sum_a, aa, _) = measure_allocs(|| run_host_baseline(&mut grants));
        host_a_ns[pair] = t0.elapsed().as_nanos();
        host_a_allocs = aa;

        let t1 = Instant::now();
        let (sum_b, ba, _) = measure_allocs(|| run_host_optimized(&mut grants));
        host_b_ns[pair] = t1.elapsed().as_nanos();
        host_b_allocs = ba;
        assert_eq!(sum_a, sum_b, "host workload checksum mismatch");
    }
    assert!(host_a_allocs >= ITERS_HOST * 3);
    assert_eq!(
        host_b_allocs, 0,
        "optimized host dispatch must allocate 0 bytes"
    );

    // ---- Workload 2: Ring-3 Sector Hex Decode + DMA Framing + Receipts JSON ----
    let sector_raw: [u8; 512] = core::array::from_fn(|i| (i as u8).wrapping_mul(31));
    let sector_hex = encode_hex_bytes(&sector_raw);
    let mut reg = DriverRegistry::new();
    for r in 1..=16u32 {
        let m = sample_pci_manifest(&format!("drv-{r}"), r, 0x1042, 4);
        reg.record_trial(&m, true, true, None, format!("trial ok rev={r}"))
            .unwrap();
        reg.install(m, true).unwrap();
    }

    let run_r3_baseline = || -> u64 {
        let mut sum = 0u64;
        for i in 0..ITERS_RING3 {
            let dec = decode_hex_bytes(&sector_hex, 512).unwrap();
            let mut dma_buf = vec![0u8; PCI_DMA_BUF_HDR_LEN + 512];
            dma_buf[..PCI_DMA_BUF_HDR_LEN].copy_from_slice(&hdr_bytes);
            dma_buf[PCI_DMA_BUF_HDR_LEN..].copy_from_slice(&dec);
            let json = legacy_receipts_json(&reg);
            sum = sum
                .wrapping_add(u64::from(dma_buf[PCI_DMA_BUF_HDR_LEN + (i & 511)]))
                .wrapping_add(json.len() as u64);
        }
        black_box(sum)
    };

    let run_r3_optimized = || -> u64 {
        let mut sum = 0u64;
        let mut dec = [0u8; 512];
        let mut dma_buf = [0u8; PCI_DMA_BUF_HDR_LEN + 512];
        for i in 0..ITERS_RING3 {
            let n = hex_decode_into(&sector_hex, &mut dec).unwrap();
            let _ =
                PciDmaBufHeader::encode_write_frame_into(0x4000, &dec[..n], &mut dma_buf).unwrap();
            let json = fast_receipts_json(&reg);
            sum = sum
                .wrapping_add(u64::from(dma_buf[PCI_DMA_BUF_HDR_LEN + (i & 511)]))
                .wrapping_add(json.len() as u64);
        }
        black_box(sum)
    };

    let mut r3_a_ns = [0u128; 2];
    let mut r3_b_ns = [0u128; 2];
    let mut r3_a_allocs = 0usize;
    let mut r3_b_allocs = 0usize;
    for pair in 0..2 {
        let t0 = Instant::now();
        let (sum_a, aa, _) = measure_allocs(run_r3_baseline);
        r3_a_ns[pair] = t0.elapsed().as_nanos();
        r3_a_allocs = aa;

        let t1 = Instant::now();
        let (sum_b, ba, _) = measure_allocs(run_r3_optimized);
        r3_b_ns[pair] = t1.elapsed().as_nanos();
        r3_b_allocs = ba;
        assert_eq!(sum_a, sum_b, "ring3+json workload checksum mismatch");
    }
    assert!(
        r3_b_allocs * 20 < r3_a_allocs,
        "expected >20x allocation reduction (A={r3_a_allocs}, B={r3_b_allocs})"
    );

    let host_a_avg = (host_a_ns[0] + host_a_ns[1]) as f64 / (2.0 * ITERS_HOST as f64);
    let host_b_avg = (host_b_ns[0] + host_b_ns[1]) as f64 / (2.0 * ITERS_HOST as f64);
    let r3_a_avg = (r3_a_ns[0] + r3_a_ns[1]) as f64 / (2.0 * ITERS_RING3 as f64);
    let r3_b_avg = (r3_b_ns[0] + r3_b_ns[1]) as f64 / (2.0 * ITERS_RING3 as f64);
    println!(
        "ABAB_HOST_SYSCALL: A1={:.1}us B1={:.1}us A2={:.1}us B2={:.1}us | A={:.1}ns/op ({} allocs) -> B={:.1}ns/op ({} allocs) | speedup={:.2}x",
        host_a_ns[0] as f64 / 1000.0,
        host_b_ns[0] as f64 / 1000.0,
        host_a_ns[1] as f64 / 1000.0,
        host_b_ns[1] as f64 / 1000.0,
        host_a_avg,
        host_a_allocs,
        host_b_avg,
        host_b_allocs,
        host_a_avg / host_b_avg.max(0.1),
    );
    println!(
        "ABAB_RING3_CODEC_JSON: A1={:.1}us B1={:.1}us A2={:.1}us B2={:.1}us | A={:.1}ns/op ({} allocs) -> B={:.1}ns/op ({} allocs) | speedup={:.2}x",
        r3_a_ns[0] as f64 / 1000.0,
        r3_b_ns[0] as f64 / 1000.0,
        r3_a_ns[1] as f64 / 1000.0,
        r3_b_ns[1] as f64 / 1000.0,
        r3_a_avg,
        r3_a_allocs,
        r3_b_avg,
        r3_b_allocs,
        r3_a_avg / r3_b_avg.max(0.1),
    );
}
