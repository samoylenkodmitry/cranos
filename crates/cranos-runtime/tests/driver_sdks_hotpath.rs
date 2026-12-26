use core::alloc::{GlobalAlloc, Layout};
use core::cell::Cell;
use std::alloc::System;
use std::time::Instant;

use cranos_runtime::block_volume::crc32_ieee;
use cranos_runtime::driver_sdk::GrantHandle;
use cranos_runtime::gpu_driver_sdk::{
    BAR0_PMC_BOOT_0, BAR0_PTIMER_LO, BAR0_USERMODE_DOORBELL_BASE, GPU_PAGE_SIZE, GpuBarIndex,
    GpuCommandEntry, GpuDriverHarness, GpuDriverId, GpuDriverManifest, GpuFaultReason, GpuSdkError,
    SimulatedGpuDevice, run_adversarial_and_recovery_probe,
};
use cranos_runtime::iommu_domain::{DRIVER_DMA_IOVA_BASE, DRIVER_PCI_DOMID};
use cranos_runtime::net_driver_sdk::{
    DEFAULT_MTU, ETH_HEADER_LEN, IommuDomainToken, MediatedNicHost, NetDescriptor, NetDriverError,
    NetPciTarget, TX_OFFLOAD_IPV4_CSUM, TX_OFFLOAD_TCP_CSUM, build_net_driver_manifest,
    build_test_ethernet_frame, run_kernel_selftest,
};
use cranos_runtime::storage_driver_sdk::{
    DEFAULT_STORAGE_WATCHDOG_MS, IommuDomainId, STORAGE_SECTOR_BYTES, StorageBlockDeviceSpec,
    StorageDeviceId, StorageDeviceRole, StorageDriverId, StorageIoCompletion, StorageIoOp,
    StorageIoOutcome, StorageMediationHub, run_selftest as run_storage_selftest,
};

const GOLDEN_GPU_100K_CHECKSUM: u64 = 0x0000_0000_74ce_754c;
const GOLDEN_STORAGE_100K_CHECKSUM: u64 = 0x0000_293e_f9b5_da86;
const GOLDEN_NET_100K_CHECKSUM: u64 = 0x0000_0000_014e_2ae0;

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

#[test]
fn all_three_driver_sdks_security_and_behavioral_parity() {
    // ---- 1. GPU SDK parity: manifest codec, VA boundary checks, probe & FLR recovery ----
    let manifest = GpuDriverManifest::default_turing("nv_turing_parity", [0x5A; 32], 3);
    let encoded = manifest.encode().unwrap();
    let decoded = GpuDriverManifest::decode(&encoded).unwrap();
    assert_eq!(decoded, manifest);
    let mut tampered = encoded.clone();
    tampered[20] ^= 0xFF;
    assert!(GpuDriverManifest::decode(&tampered).is_err());

    let probe = run_adversarial_and_recovery_probe(300, 12).unwrap();
    assert_eq!(probe.unauthorized_succeeded, 0);
    assert_eq!(probe.unauthorized_blocked, probe.adversarial_probes);
    assert!(probe.adversarial_probes >= 300);
    assert_eq!(probe.fault_recovery_cycles, 12);
    assert_eq!(probe.leaked_vram_bytes, 0);
    assert_eq!(probe.leaked_dma_bytes, 0);
    assert_eq!(probe.leaked_handles, 0);

    // Multi-allocation VA boundary, DMA read_into parity, and freed-allocation rejection.
    let mut gpu = GpuDriverHarness::new(GpuDriverId(7), SimulatedGpuDevice::new_turing());
    let (tok, db) = gpu.start(manifest, 100).unwrap();
    let a0 = gpu.alloc_vram(tok, GPU_PAGE_SIZE * 2, true).unwrap();
    let a1 = gpu.alloc_vram(tok, GPU_PAGE_SIZE * 4, true).unwrap();
    let a2 = gpu.alloc_vram(tok, GPU_PAGE_SIZE * 2, true).unwrap();
    let dma = gpu.alloc_dma(tok, GPU_PAGE_SIZE, true).unwrap();
    let sample = [0x6Bu8; 128];
    gpu.dma_write(tok, dma.id, 256, &sample).unwrap();
    let read_vec = gpu.dma_read(tok, dma.id, 256, 128).unwrap();
    let mut read_buf = [0u8; 128];
    gpu.dma_read_into(tok, dma.id, 256, &mut read_buf).unwrap();
    assert_eq!(read_vec.as_slice(), &sample);
    assert_eq!(read_buf, sample);

    // Freed DMA backing buffer must be zeroed before reuse by a fresh allocation!
    gpu.free_allocation(tok, dma.id).unwrap();
    let dma_reused = gpu.alloc_dma(tok, GPU_PAGE_SIZE, true).unwrap();
    gpu.dma_read_into(tok, dma_reused.id, 256, &mut read_buf)
        .unwrap();
    assert_eq!(read_buf, [0u8; 128]);

    let f1 = gpu
        .submit_command(
            tok,
            GpuCommandEntry {
                pushbuffer_gpu_va: a1.gpu_va + a1.size - 64,
                pushbuffer_len: 64,
                channel_id: 0,
                doorbell: db,
                flags: 0,
            },
        )
        .unwrap();
    assert_eq!(gpu.complete_next_fence(tok).unwrap(), Some(f1));
    assert!(matches!(
        gpu.submit_command(
            tok,
            GpuCommandEntry {
                pushbuffer_gpu_va: a1.gpu_va + a1.size - 60,
                pushbuffer_len: 64,
                channel_id: 0,
                doorbell: db,
                flags: 0,
            },
        ),
        Err(GpuSdkError::UnmappedGpuVa { .. })
    ));
    assert!(matches!(
        gpu.submit_command(
            tok,
            GpuCommandEntry {
                pushbuffer_gpu_va: a0.gpu_va + a0.size,
                pushbuffer_len: 64,
                channel_id: 0,
                doorbell: db,
                flags: 0,
            },
        ),
        Err(GpuSdkError::UnmappedGpuVa { .. })
    ));
    gpu.free_allocation(tok, a1.id).unwrap();
    assert!(gpu.free_allocation(tok, a1.id).is_err());
    assert!(matches!(
        gpu.submit_command(
            tok,
            GpuCommandEntry {
                pushbuffer_gpu_va: a1.gpu_va,
                pushbuffer_len: 64,
                channel_id: 0,
                doorbell: db,
                flags: 0,
            },
        ),
        Err(GpuSdkError::UnmappedGpuVa { .. })
    ));
    for alloc in [a0, a2] {
        let f = gpu
            .submit_command(
                tok,
                GpuCommandEntry {
                    pushbuffer_gpu_va: alloc.gpu_va,
                    pushbuffer_len: 64,
                    channel_id: 0,
                    doorbell: db,
                    flags: 0,
                },
            )
            .unwrap();
        assert_eq!(gpu.complete_next_fence(tok).unwrap(), Some(f));
    }
    let rec = gpu
        .fault_and_recover(GpuFaultReason::OperatorReset, 200)
        .unwrap();
    assert_eq!(rec.leaked_handles, 0);
    assert_eq!(rec.leaked_vram_bytes, 0);
    assert_eq!(rec.leaked_dma_bytes, 0);
    assert!(
        gpu.bar_read(tok, GpuBarIndex::Bar0, BAR0_PMC_BOOT_0, 4)
            .is_err()
    );

    // ---- 2. Storage SDK parity + bit-exact incremental CRC32 proof across 200 cycles ----
    let st_report = run_storage_selftest();
    assert!(st_report.passed, "storage selftest failed: {st_report:?}");
    assert_eq!(st_report.unauthorized_accesses, 0);
    assert_eq!(st_report.leaked_grants, 0);
    assert_eq!(st_report.leaked_dma_leases, 0);
    assert_eq!(st_report.leaked_dma_bytes, 0);
    assert_eq!(st_report.leaked_queue_slots, 0);

    let mut hub = StorageMediationHub::new();
    let dev = StorageDeviceId(99);
    hub.register_device(StorageBlockDeviceSpec {
        device_id: dev,
        role: StorageDeviceRole::SecondaryData,
        sector_size: STORAGE_SECTOR_BYTES,
        total_sectors: 256,
        label: String::from("crc-parity-nvme"),
    })
    .unwrap();
    let dom_a = IommuDomainId(1);
    let dom_b = IommuDomainId(2);
    hub.activate_iommu_domain(dom_a);
    hub.activate_iommu_domain(dom_b);
    let drv_a = StorageDriverId(1);
    let drv_b = StorageDriverId(2);
    hub.register_driver(drv_a, Some(dom_a), DEFAULT_STORAGE_WATCHDOG_MS)
        .unwrap();
    hub.register_driver(drv_b, Some(dom_b), DEFAULT_STORAGE_WATCHDOG_MS)
        .unwrap();
    let g_a = hub.grant_range(drv_a, dev, 16, 128, true).unwrap();
    let g_b = hub.grant_range(drv_b, dev, 64, 128, true).unwrap();
    let dma_a = hub.allocate_dma_lease(drv_a, 0x10_0000, 16 * 1024).unwrap();
    let dma_b = hub.allocate_dma_lease(drv_b, 0x20_0000, 16 * 1024).unwrap();

    let mut rng = 0xCAFE_BABE_1234_5678u64;
    let mut next_rng = || -> u64 {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };
    let mut sector_buf = [0u8; 4 * STORAGE_SECTOR_BYTES];
    for step in 0..200u64 {
        let r = next_rng();
        let use_b = (r & 1) != 0 && step % 5 == 0;
        let (drv, grant, dma) = if use_b {
            (drv_b, g_b, dma_b)
        } else {
            (drv_a, g_a, dma_a)
        };
        let sectors = ((r >> 4) % 4 + 1) as u32;
        let lba = grant.start_lba + ((r >> 8) % (grant.lba_count - u64::from(sectors)));
        if (r & 0xE) == 0 {
            hub.submit_io(
                drv,
                grant.handle,
                StorageIoOp::Discard {
                    lba,
                    sector_count: sectors,
                },
                step + 1,
            )
            .unwrap();
        } else {
            let bytes_len = (sectors as usize) * STORAGE_SECTOR_BYTES;
            for (idx, b) in sector_buf[..bytes_len].iter_mut().enumerate() {
                *b = ((r.wrapping_add(idx as u64).wrapping_mul(31)) & 0xFF) as u8;
            }
            hub.write_dma_buffer(drv, dma.handle, 0, &sector_buf[..bytes_len])
                .unwrap();
            hub.submit_io(
                drv,
                grant.handle,
                StorageIoOp::Write {
                    lba,
                    sector_count: sectors,
                    dma_lease: dma.handle,
                    dma_offset: 0,
                },
                step + 1,
            )
            .unwrap();
        }
        let _ = hub.process_next_io(drv).unwrap();

        if step % 23 == 0 {
            let seed = vec![(step & 0xFF) as u8; STORAGE_SECTOR_BYTES];
            hub.seed_committed_sectors(dev, 32, &seed).unwrap();
        }

        hub.submit_io(drv, grant.handle, StorageIoOp::Flush, step + 2)
            .unwrap();
        let comp = hub.process_next_io(drv).unwrap();
        let Ok(StorageIoOutcome::Flushed(receipt)) = comp.result else {
            panic!("flush failed at step {step}");
        };
        let committed = hub.committed_bytes(dev).unwrap();
        let byte_start = (grant.start_lba as usize) * STORAGE_SECTOR_BYTES;
        let byte_end = (grant.end_lba().unwrap() as usize) * STORAGE_SECTOR_BYTES;
        let full_crc = crc32_ieee(&committed[byte_start..byte_end]);
        assert_eq!(
            receipt.committed_crc32, full_crc,
            "incremental CRC32 mismatch at step {step} (use_b={use_b})"
        );
    }

    // ---- 3. Network SDK parity: selftest + sub-slot overlap & non-overlap boundary checks ----
    let net_report = run_kernel_selftest().unwrap();
    assert_eq!(net_report.tx_packets, 128);
    assert_eq!(net_report.rx_packets, 128);
    assert_eq!(net_report.leaked_dma_bytes, 0);
    assert_eq!(net_report.active_grants_after, 0);
    assert_eq!(net_report.active_leases_after, 0);

    let (bus, dev, func) = (0u8, 5u8, 0u8);
    let mac = [0x02, 0x43, 0x52, 0x4E, 0x05, 0x01];
    let budget = 512 * 1024;
    let net_manifest = build_net_driver_manifest(
        "net-overlap-parity",
        1,
        NetPciTarget {
            vendor_id: 0x8086,
            device_id: 0x10C9,
            bus,
            dev,
            func,
        },
        budget,
    );
    let mut nic = MediatedNicHost::new(bus, dev, func, 0x8086, 0x10C9, mac).unwrap();
    let tok = IommuDomainToken::bind_active(
        DRIVER_PCI_DOMID,
        bus,
        dev,
        func,
        DRIVER_DMA_IOVA_BASE,
        budget,
    )
    .unwrap();
    let bundle = nic.attach_driver(1, &net_manifest, tok, 1000).unwrap();
    let (rx_lease, tx_lease) = nic
        .allocate_ring_leases(1, bundle.dma_handle, 32, DEFAULT_MTU)
        .unwrap();
    let pkt64 = build_test_ethernet_frame(mac, mac, 0x0800, &[0x33; 50]).unwrap();
    assert_eq!(pkt64.len(), 64);

    // Two non-overlapping 64B packets inside the SAME TX slot stride succeed; overlapping rejected.
    let tx0 = tx_lease.slot_iova(0).unwrap();
    nic.submit_tx_descriptor(
        1,
        bundle.dma_handle,
        tx_lease.id(),
        NetDescriptor {
            buf_iova: tx0,
            len: 64,
            offload_flags: 0,
            status_flags: 0,
        },
        &pkt64,
        2000,
    )
    .unwrap();
    nic.submit_tx_descriptor(
        1,
        bundle.dma_handle,
        tx_lease.id(),
        NetDescriptor {
            buf_iova: tx0 + 64,
            len: 64,
            offload_flags: 0,
            status_flags: 0,
        },
        &pkt64,
        2001,
    )
    .unwrap();
    assert!(matches!(
        nic.submit_tx_descriptor(
            1,
            bundle.dma_handle,
            tx_lease.id(),
            NetDescriptor {
                buf_iova: tx0 + 64,
                len: 64,
                offload_flags: 0,
                status_flags: 0,
            },
            &pkt64,
            2002,
        ),
        Err(NetDriverError::OverlappingDescriptorIova { .. })
    ));
    let pkt128 = build_test_ethernet_frame(mac, mac, 0x0800, &[0x44; 114]).unwrap();
    assert!(matches!(
        nic.submit_tx_descriptor(
            1,
            bundle.dma_handle,
            tx_lease.id(),
            NetDescriptor {
                buf_iova: tx0,
                len: 128,
                offload_flags: 0,
                status_flags: 0,
            },
            &pkt128,
            2003,
        ),
        Err(NetDriverError::OverlappingDescriptorIova { .. })
    ));
    assert!(
        nic.submit_tx_descriptor(
            1,
            bundle.dma_handle,
            tx_lease.id(),
            NetDescriptor {
                buf_iova: rx_lease.slot_iova(0).unwrap(),
                len: 64,
                offload_flags: 0,
                status_flags: 0,
            },
            &pkt64,
            2004,
        )
        .is_err()
    );
    assert!(
        nic.post_rx_descriptor(
            1,
            GrantHandle(0xDEAD_BEEF),
            rx_lease.id(),
            NetDescriptor {
                buf_iova: rx_lease.slot_iova(0).unwrap(),
                len: (ETH_HEADER_LEN + DEFAULT_MTU as usize) as u16,
                offload_flags: 0,
                status_flags: 0,
            },
        )
        .is_err()
    );
    nic.detach_and_revoke();
}

#[test]
fn zero_allocation_proofs_across_gpu_storage_and_net_driver_sdks() {
    // ---- Proof 1: 10,000 steady-state GPU SDK command + BAR + DMA + transient alloc/free cycles ----
    let manifest = GpuDriverManifest::default_turing("nv_turing_zero_alloc", [0x22; 32], 1);
    let mut gpu = GpuDriverHarness::new(GpuDriverId(1), SimulatedGpuDevice::new_turing());
    let (tok, db) = gpu.start(manifest, 1_000).unwrap();
    let vram_base = gpu.alloc_vram(tok, GPU_PAGE_SIZE * 4, true).unwrap();
    let dma_base = gpu.alloc_dma(tok, GPU_PAGE_SIZE * 2, true).unwrap();
    // Prime transient alloc/free pools and BAR register map slots before measurement.
    let tv = gpu.alloc_vram(tok, GPU_PAGE_SIZE, true).unwrap();
    gpu.free_allocation(tok, tv.id).unwrap();
    let td = gpu.alloc_dma(tok, GPU_PAGE_SIZE, true).unwrap();
    gpu.free_allocation(tok, td.id).unwrap();
    gpu.bar_write(tok, GpuBarIndex::Bar0, BAR0_USERMODE_DOORBELL_BASE, 4, 1)
        .unwrap();
    let write_data = [0xCCu8; 64];
    let mut read_data = [0u8; 64];

    let (gpu_done, gpu_allocs, gpu_bytes) = measure_allocs(|| {
        let mut completed = 0u64;
        for i in 0..10_000u64 {
            let f = gpu
                .submit_command(
                    tok,
                    GpuCommandEntry {
                        pushbuffer_gpu_va: vram_base.gpu_va + ((i & 7) * 64),
                        pushbuffer_len: 64,
                        channel_id: 0,
                        doorbell: db,
                        flags: 0,
                    },
                )
                .unwrap();
            let done = gpu.complete_next_fence(tok).unwrap().unwrap();
            assert_eq!(f, done);
            let _ = gpu
                .bar_read(tok, GpuBarIndex::Bar0, BAR0_PTIMER_LO, 4)
                .unwrap();
            gpu.bar_write(tok, GpuBarIndex::Bar0, BAR0_USERMODE_DOORBELL_BASE, 4, i)
                .unwrap();
            gpu.dma_write(tok, dma_base.id, 0, &write_data).unwrap();
            gpu.dma_read_into(tok, dma_base.id, 0, &mut read_data)
                .unwrap();
            let tmp_v = gpu.alloc_vram(tok, GPU_PAGE_SIZE, true).unwrap();
            gpu.free_allocation(tok, tmp_v.id).unwrap();
            let tmp_d = gpu.alloc_dma(tok, GPU_PAGE_SIZE, true).unwrap();
            gpu.free_allocation(tok, tmp_d.id).unwrap();
            completed += 1;
        }
        completed
    });
    assert_eq!(gpu_done, 10_000);
    assert_eq!(read_data, write_data);
    assert_eq!(
        gpu_allocs, 0,
        "GPU SDK steady-state hot path must perform 0 heap allocations"
    );
    assert_eq!(gpu_bytes, 0);

    // ---- Proof 2: 10,000 steady-state Storage SDK Write + Read + Discard + Flush cycles ----
    let mut hub = StorageMediationHub::new();
    let dev = StorageDeviceId(1);
    hub.register_device(StorageBlockDeviceSpec {
        device_id: dev,
        role: StorageDeviceRole::SecondaryData,
        sector_size: STORAGE_SECTOR_BYTES,
        total_sectors: 256,
        label: String::from("zero-alloc-nvme"),
    })
    .unwrap();
    let dom = IommuDomainId(7);
    hub.activate_iommu_domain(dom);
    let drv = StorageDriverId(1);
    hub.register_driver(drv, Some(dom), DEFAULT_STORAGE_WATCHDOG_MS)
        .unwrap();
    let grant = hub.grant_range(drv, dev, 16, 128, true).unwrap();
    let dma = hub.allocate_dma_lease(drv, 0x20_0000, 16 * 1024).unwrap();
    let payload = [0x77u8; 2 * STORAGE_SECTOR_BYTES];
    hub.write_dma_buffer(drv, dma.handle, 0, &payload).unwrap();

    let mut comp_buf: Vec<StorageIoCompletion> = Vec::with_capacity(8);
    // Prime 1 full Write + Discard + Flush cycle so volatile cache slab reaches steady capacity.
    for op in [
        StorageIoOp::Write {
            lba: 16,
            sector_count: 2,
            dma_lease: dma.handle,
            dma_offset: 0,
        },
        StorageIoOp::Discard {
            lba: 18,
            sector_count: 1,
        },
        StorageIoOp::Flush,
    ] {
        hub.submit_io(drv, grant.handle, op, 1).unwrap();
    }
    assert_eq!(hub.process_all_io_into(drv, &mut comp_buf), 3);

    let (st_ops, st_allocs, st_bytes) = measure_allocs(|| {
        let mut ops = 0usize;
        for cycle in 0u64..2_500 {
            let lba = 16 + ((cycle * 2) % 120);
            hub.submit_io(
                drv,
                grant.handle,
                StorageIoOp::Write {
                    lba,
                    sector_count: 2,
                    dma_lease: dma.handle,
                    dma_offset: 0,
                },
                cycle + 10,
            )
            .unwrap();
            hub.submit_io(
                drv,
                grant.handle,
                StorageIoOp::Read {
                    lba,
                    sector_count: 2,
                    dma_lease: dma.handle,
                    dma_offset: 4096,
                },
                cycle + 10,
            )
            .unwrap();
            hub.submit_io(drv, grant.handle, StorageIoOp::Flush, cycle + 10)
                .unwrap();
            hub.submit_io(
                drv,
                grant.handle,
                StorageIoOp::Read {
                    lba,
                    sector_count: 2,
                    dma_lease: dma.handle,
                    dma_offset: 4096,
                },
                cycle + 10,
            )
            .unwrap();
            ops += hub.process_all_io_into(drv, &mut comp_buf);
        }
        ops
    });
    assert_eq!(st_ops, 10_000);
    assert_eq!(
        st_allocs, 0,
        "Storage SDK steady-state hot path must perform 0 heap allocations"
    );
    assert_eq!(st_bytes, 0);

    // ---- Proof 3: 10,000 steady-state Network SDK TX + RX loopback + wire slice cycles ----
    let (bus, dev_n, func) = (0u8, 6u8, 0u8);
    let mac = [0x02, 0x43, 0x52, 0x4E, 0x06, 0x01];
    let budget = 1024 * 1024;
    let net_manifest = build_net_driver_manifest(
        "net-zero-alloc",
        1,
        NetPciTarget {
            vendor_id: 0x8086,
            device_id: 0x10C9,
            bus,
            dev: dev_n,
            func,
        },
        budget,
    );
    let mut nic = MediatedNicHost::new(bus, dev_n, func, 0x8086, 0x10C9, mac).unwrap();
    let net_tok = IommuDomainToken::bind_active(
        DRIVER_PCI_DOMID,
        bus,
        dev_n,
        func,
        DRIVER_DMA_IOVA_BASE,
        budget,
    )
    .unwrap();
    let bundle = nic.attach_driver(1, &net_manifest, net_tok, 1_000).unwrap();
    let (rx_lease, tx_lease) = nic
        .allocate_ring_leases(1, bundle.dma_handle, 64, DEFAULT_MTU)
        .unwrap();
    let rx_buf_len = (ETH_HEADER_LEN + DEFAULT_MTU as usize) as u16;
    let frame = build_test_ethernet_frame(mac, mac, 0x0800, &[0x99u8; 114]).unwrap();

    // Prime wire_rx_queue & wire_rx_pool with 16 packets before measurement.
    let mut rx_slot = 0usize;
    let mut tx_slot = 0usize;
    for _ in 0..32 {
        nic.post_rx_descriptor(
            1,
            bundle.dma_handle,
            rx_lease.id(),
            NetDescriptor {
                buf_iova: rx_lease.slot_iova(rx_slot & 63).unwrap(),
                len: rx_buf_len,
                offload_flags: 0,
                status_flags: 0,
            },
        )
        .unwrap();
        rx_slot += 1;
    }
    for _ in 0..16 {
        nic.submit_tx_descriptor(
            1,
            bundle.dma_handle,
            tx_lease.id(),
            NetDescriptor {
                buf_iova: tx_lease.slot_iova(tx_slot & 63).unwrap(),
                len: frame.len() as u16,
                offload_flags: 0,
                status_flags: 0,
            },
            &frame,
            2_000,
        )
        .unwrap();
        tx_slot += 1;
    }
    let prime_sum = nic
        .poll_napi_with(
            1,
            bundle.irq_handle,
            rx_lease.id(),
            tx_lease.id(),
            16,
            3_000,
            |_, _, _| {},
        )
        .unwrap();
    assert_eq!(prime_sum.rx_completed, 16);
    for _ in 0..16 {
        nic.post_rx_descriptor(
            1,
            bundle.dma_handle,
            rx_lease.id(),
            NetDescriptor {
                buf_iova: rx_lease.slot_iova(rx_slot & 63).unwrap(),
                len: rx_buf_len,
                offload_flags: 0,
                status_flags: 0,
            },
        )
        .unwrap();
        rx_slot += 1;
    }

    let mut now_ns = 10_000u64;
    let (net_pkts, net_allocs, net_bytes) = measure_allocs(|| {
        let mut received = 0usize;
        for _ in 0..625usize {
            for _ in 0..16usize {
                nic.submit_tx_descriptor(
                    1,
                    bundle.dma_handle,
                    tx_lease.id(),
                    NetDescriptor {
                        buf_iova: tx_lease.slot_iova(tx_slot & 63).unwrap(),
                        len: frame.len() as u16,
                        offload_flags: 0,
                        status_flags: 0,
                    },
                    &frame,
                    now_ns,
                )
                .unwrap();
                tx_slot += 1;
            }
            now_ns += 1_000;
            let sum = nic
                .poll_napi_with(
                    1,
                    bundle.irq_handle,
                    rx_lease.id(),
                    tx_lease.id(),
                    16,
                    now_ns,
                    |_idx, _flags, bytes| {
                        assert_eq!(bytes.len(), frame.len());
                        received += 1;
                    },
                )
                .unwrap();
            assert_eq!(sum.tx_completed, 16);
            for _ in 0..sum.rx_completed {
                nic.post_rx_descriptor(
                    1,
                    bundle.dma_handle,
                    rx_lease.id(),
                    NetDescriptor {
                        buf_iova: rx_lease.slot_iova(rx_slot & 63).unwrap(),
                        len: rx_buf_len,
                        offload_flags: 0,
                        status_flags: 0,
                    },
                )
                .unwrap();
                rx_slot += 1;
            }
        }
        received
    });
    assert_eq!(net_pkts, 10_000);
    assert_eq!(
        net_allocs, 0,
        "Network SDK steady-state hot path must perform 0 heap allocations"
    );
    assert_eq!(net_bytes, 0);
}

#[test]
fn benchmark_all_three_driver_sdks_100k_hotpaths() {
    // ---- Bench 1: GPU SDK 100,000 command submit+complete cycles across 128 live allocations ----
    let run_gpu_bench = || -> (u64, u128, usize, usize) {
        let mut manifest = GpuDriverManifest::default_turing("nv_turing_bench", [0x11; 32], 1);
        manifest.max_ring_entries = 64;
        manifest.max_inflight_submissions = 32;
        let mut gpu = GpuDriverHarness::new(GpuDriverId(1), SimulatedGpuDevice::new_turing());
        let (tok, db0) = gpu.start(manifest, 1_000).unwrap();
        let db1 = gpu.alloc_doorbell(tok).unwrap();
        let db2 = gpu.alloc_doorbell(tok).unwrap();
        let db3 = gpu.alloc_doorbell(tok).unwrap();
        let dbs = [db0, db1, db2, db3];

        let mut allocs = Vec::with_capacity(128);
        for i in 0..128usize {
            let a = if i % 4 == 0 {
                gpu.alloc_dma(tok, GPU_PAGE_SIZE * 2, true).unwrap()
            } else {
                gpu.alloc_vram(tok, GPU_PAGE_SIZE * 4, true).unwrap()
            };
            allocs.push(a);
        }
        let dma0 = allocs[0];
        let payload = [0xA5u8; 64];

        let prime_v = gpu.alloc_vram(tok, GPU_PAGE_SIZE, true).unwrap();
        gpu.free_allocation(tok, prime_v.id).unwrap();
        for lane in 0..4u64 {
            gpu.bar_write(
                tok,
                GpuBarIndex::Bar0,
                BAR0_USERMODE_DOORBELL_BASE + lane * 4,
                4,
                0,
            )
            .unwrap();
        }
        let _ = gpu
            .submit_command(
                tok,
                GpuCommandEntry {
                    pushbuffer_gpu_va: allocs[0].gpu_va,
                    pushbuffer_len: 64,
                    channel_id: 0,
                    doorbell: db0,
                    flags: 0,
                },
            )
            .unwrap();
        let _ = gpu.complete_next_fence(tok).unwrap();

        let t0 = Instant::now();
        let (checksum, alloc_cnt, alloc_bytes) = measure_allocs(|| {
            let mut acc = 0u64;
            for i in 0..100_000usize {
                let a = allocs[(i * 17) & 127];
                let f = gpu
                    .submit_command(
                        tok,
                        GpuCommandEntry {
                            pushbuffer_gpu_va: a.gpu_va + ((i as u64 & 7) * 64),
                            pushbuffer_len: 64,
                            channel_id: (i & 3) as u16,
                            doorbell: dbs[i & 3],
                            flags: 0,
                        },
                    )
                    .unwrap();
                let done = gpu.complete_next_fence(tok).unwrap().unwrap();
                acc = acc.wrapping_add(f.0 ^ done.0);
                if (i & 15) == 0 {
                    let t = gpu
                        .bar_read(tok, GpuBarIndex::Bar0, BAR0_PTIMER_LO, 4)
                        .unwrap();
                    gpu.bar_write(
                        tok,
                        GpuBarIndex::Bar0,
                        BAR0_USERMODE_DOORBELL_BASE + ((i as u64 & 3) * 4),
                        4,
                        f.0,
                    )
                    .unwrap();
                    gpu.dma_write(tok, dma0.id, ((i & 31) * 64) as u64, &payload)
                        .unwrap();
                    acc = acc.wrapping_add(t);
                }
            }
            acc
        });
        let us = t0.elapsed().as_micros();
        (checksum, us, alloc_cnt, alloc_bytes)
    };

    let mut gpu_times = Vec::new();
    let mut gpu_check = 0u64;
    let mut gpu_allocs = 0usize;
    let mut gpu_bytes = 0usize;
    for _ in 0..5 {
        let (c, us, a, b) = run_gpu_bench();
        gpu_check = c;
        gpu_allocs = a;
        gpu_bytes = b;
        gpu_times.push(us);
    }
    gpu_times.sort_unstable();
    assert_eq!(gpu_check, GOLDEN_GPU_100K_CHECKSUM);
    assert_eq!(gpu_allocs, 0);
    assert_eq!(gpu_bytes, 0);
    println!(
        "[BENCH] gpu_sdk_100k_cmds median_us={} all_us={:?} allocs={} bytes={} checksum={:#018x}",
        gpu_times[2], gpu_times, gpu_allocs, gpu_bytes, gpu_check
    );

    // ---- Bench 2: Storage SDK 100,000 block I/O submit+process cycles ----
    let run_storage_bench = || -> (u64, u128, usize, usize) {
        let mut hub = StorageMediationHub::new();
        let dev0 = StorageDeviceId(1);
        let dev1 = StorageDeviceId(2);
        for (id, name) in [(dev0, "nvme-data-0"), (dev1, "nvme-data-1")] {
            hub.register_device(StorageBlockDeviceSpec {
                device_id: id,
                role: StorageDeviceRole::SecondaryData,
                sector_size: STORAGE_SECTOR_BYTES,
                total_sectors: 1024,
                label: String::from(name),
            })
            .unwrap();
        }
        let dom = IommuDomainId(10);
        hub.activate_iommu_domain(dom);
        let drv = StorageDriverId(1);
        hub.register_driver(drv, Some(dom), DEFAULT_STORAGE_WATCHDOG_MS)
            .unwrap();
        let grant = hub.grant_range(drv, dev0, 64, 512, true).unwrap();
        let dma = hub.allocate_dma_lease(drv, 0x20_0000, 16 * 1024).unwrap();
        let write_buf = [0x3Cu8; 4 * STORAGE_SECTOR_BYTES];
        hub.write_dma_buffer(drv, dma.handle, 0, &write_buf)
            .unwrap();

        for op in [
            StorageIoOp::Write {
                lba: 64,
                sector_count: 4,
                dma_lease: dma.handle,
                dma_offset: 0,
            },
            StorageIoOp::Read {
                lba: 64,
                sector_count: 4,
                dma_lease: dma.handle,
                dma_offset: 4096,
            },
            StorageIoOp::Flush,
            StorageIoOp::Read {
                lba: 64,
                sector_count: 4,
                dma_lease: dma.handle,
                dma_offset: 4096,
            },
        ] {
            hub.submit_io(drv, grant.handle, op, 1).unwrap();
            let c = hub.process_next_io(drv).unwrap();
            assert!(c.result.is_ok());
        }

        let t0 = Instant::now();
        let (checksum, alloc_cnt, alloc_bytes) = measure_allocs(|| {
            let mut acc = 0u64;
            for cycle in 0u64..25_000 {
                let lba = 64 + ((cycle * 4) % 508);
                hub.submit_io(
                    drv,
                    grant.handle,
                    StorageIoOp::Write {
                        lba,
                        sector_count: 4,
                        dma_lease: dma.handle,
                        dma_offset: 0,
                    },
                    cycle + 10,
                )
                .unwrap();
                let c0 = hub.process_next_io(drv).unwrap();
                hub.submit_io(
                    drv,
                    grant.handle,
                    StorageIoOp::Read {
                        lba,
                        sector_count: 4,
                        dma_lease: dma.handle,
                        dma_offset: 4096,
                    },
                    cycle + 10,
                )
                .unwrap();
                let c1 = hub.process_next_io(drv).unwrap();
                hub.submit_io(drv, grant.handle, StorageIoOp::Flush, cycle + 10)
                    .unwrap();
                let c2 = hub.process_next_io(drv).unwrap();
                hub.submit_io(
                    drv,
                    grant.handle,
                    StorageIoOp::Read {
                        lba,
                        sector_count: 4,
                        dma_lease: dma.handle,
                        dma_offset: 4096,
                    },
                    cycle + 10,
                )
                .unwrap();
                let c3 = hub.process_next_io(drv).unwrap();
                if let (
                    Ok(StorageIoOutcome::WriteCached { bytes_written }),
                    Ok(StorageIoOutcome::ReadCompleted { bytes_read }),
                    Ok(StorageIoOutcome::Flushed(r)),
                    Ok(StorageIoOutcome::ReadCompleted {
                        bytes_read: clean_read,
                    }),
                ) = (c0.result, c1.result, c2.result, c3.result)
                {
                    acc = acc.wrapping_add(
                        (bytes_written as u64)
                            ^ (bytes_read as u64)
                            ^ u64::from(r.committed_crc32)
                            ^ (clean_read as u64),
                    );
                } else {
                    panic!("storage bench IO failed");
                }
            }
            acc
        });
        let us = t0.elapsed().as_micros();
        (checksum, us, alloc_cnt, alloc_bytes)
    };

    let mut st_times = Vec::new();
    let mut st_check = 0u64;
    let mut st_allocs = 0usize;
    let mut st_bytes = 0usize;
    for _ in 0..5 {
        let (c, us, a, b) = run_storage_bench();
        st_check = c;
        st_allocs = a;
        st_bytes = b;
        st_times.push(us);
    }
    st_times.sort_unstable();
    assert_eq!(st_check, GOLDEN_STORAGE_100K_CHECKSUM);
    assert_eq!(st_allocs, 0);
    assert_eq!(st_bytes, 0);
    println!(
        "[BENCH] storage_sdk_100k_io median_us={} all_us={:?} allocs={} bytes={} checksum={:#018x}",
        st_times[2], st_times, st_allocs, st_bytes, st_check
    );

    // ---- Bench 3a/3b: Network SDK 100,000 TX+RX loopback packets (legacy & streaming) ----
    let run_net_bench = |streaming: bool| -> (u64, u128, usize, usize) {
        let (bus, dev, func) = (0u8, 4u8, 0u8);
        let mac = [0x02, 0x43, 0x52, 0x4E, 0x04, 0x01];
        let budget = 2 * 1024 * 1024;
        let manifest = build_net_driver_manifest(
            "net-bench",
            1,
            NetPciTarget {
                vendor_id: 0x8086,
                device_id: 0x10C9,
                bus,
                dev,
                func,
            },
            budget,
        );
        let mut nic = MediatedNicHost::new(bus, dev, func, 0x8086, 0x10C9, mac).unwrap();
        let tok = IommuDomainToken::bind_active(
            DRIVER_PCI_DOMID,
            bus,
            dev,
            func,
            DRIVER_DMA_IOVA_BASE,
            budget,
        )
        .unwrap();
        let bundle = nic.attach_driver(1, &manifest, tok, 1_000).unwrap();
        let (rx_lease, tx_lease) = nic
            .allocate_ring_leases(1, bundle.dma_handle, 256, DEFAULT_MTU)
            .unwrap();
        nic.configure_link(
            1,
            bundle.mmio_handle,
            mac,
            DEFAULT_MTU,
            TX_OFFLOAD_IPV4_CSUM | TX_OFFLOAD_TCP_CSUM,
            true,
        )
        .unwrap();

        let rx_buf_len = (ETH_HEADER_LEN + DEFAULT_MTU as usize) as u16;
        let frame = build_test_ethernet_frame(mac, mac, 0x0800, &[0x5Au8; 114]).unwrap();

        let mut next_rx_slot = 0usize;
        for _ in 0..128 {
            let rx_iova = rx_lease.slot_iova(next_rx_slot & 255).unwrap();
            nic.post_rx_descriptor(
                1,
                bundle.dma_handle,
                rx_lease.id(),
                NetDescriptor {
                    buf_iova: rx_iova,
                    len: rx_buf_len,
                    offload_flags: 0,
                    status_flags: 0,
                },
            )
            .unwrap();
            next_rx_slot += 1;
        }

        let mut next_tx_slot = 0usize;
        let mut now_ns = 10_000u64;
        for _ in 0..32 {
            let tx_iova = tx_lease.slot_iova(next_tx_slot & 255).unwrap();
            nic.submit_tx_descriptor(
                1,
                bundle.dma_handle,
                tx_lease.id(),
                NetDescriptor {
                    buf_iova: tx_iova,
                    len: frame.len() as u16,
                    offload_flags: 0,
                    status_flags: 0,
                },
                &frame,
                now_ns,
            )
            .unwrap();
            next_tx_slot += 1;
        }
        now_ns += 1_000;
        let prime_sum = nic
            .poll_napi_with(
                1,
                bundle.irq_handle,
                rx_lease.id(),
                tx_lease.id(),
                32,
                now_ns,
                |_, _, _| {},
            )
            .unwrap();
        assert_eq!(prime_sum.tx_completed, 32);
        assert_eq!(prime_sum.rx_completed, 32);
        for _ in 0..32 {
            let rx_iova = rx_lease.slot_iova(next_rx_slot & 255).unwrap();
            nic.post_rx_descriptor(
                1,
                bundle.dma_handle,
                rx_lease.id(),
                NetDescriptor {
                    buf_iova: rx_iova,
                    len: rx_buf_len,
                    offload_flags: 0,
                    status_flags: 0,
                },
            )
            .unwrap();
            next_rx_slot += 1;
        }

        let t0 = Instant::now();
        let (checksum, alloc_cnt, alloc_bytes) = measure_allocs(|| {
            let mut acc = 0u64;
            for _ in 0..3_125usize {
                for _ in 0..32usize {
                    let tx_iova = tx_lease.slot_iova(next_tx_slot & 255).unwrap();
                    nic.submit_tx_descriptor(
                        1,
                        bundle.dma_handle,
                        tx_lease.id(),
                        NetDescriptor {
                            buf_iova: tx_iova,
                            len: frame.len() as u16,
                            offload_flags: 0,
                            status_flags: 0,
                        },
                        &frame,
                        now_ns,
                    )
                    .unwrap();
                    next_tx_slot += 1;
                }
                now_ns += 1_000;
                if streaming {
                    let sum = nic
                        .poll_napi_with(
                            1,
                            bundle.irq_handle,
                            rx_lease.id(),
                            tx_lease.id(),
                            32,
                            now_ns,
                            |_idx, _flags, bytes| {
                                acc = acc.wrapping_add(bytes.len() as u64 ^ u64::from(bytes[14]));
                            },
                        )
                        .unwrap();
                    acc = acc.wrapping_add(sum.tx_completed as u64);
                    for _ in 0..sum.rx_completed {
                        let rx_iova = rx_lease.slot_iova(next_rx_slot & 255).unwrap();
                        nic.post_rx_descriptor(
                            1,
                            bundle.dma_handle,
                            rx_lease.id(),
                            NetDescriptor {
                                buf_iova: rx_iova,
                                len: rx_buf_len,
                                offload_flags: 0,
                                status_flags: 0,
                            },
                        )
                        .unwrap();
                        next_rx_slot += 1;
                    }
                } else {
                    let poll = nic
                        .poll_napi(
                            1,
                            bundle.irq_handle,
                            rx_lease.id(),
                            tx_lease.id(),
                            32,
                            now_ns,
                        )
                        .unwrap();
                    acc = acc.wrapping_add(poll.tx_completed as u64);
                    for pkt in &poll.rx_packets {
                        acc = acc.wrapping_add(pkt.bytes.len() as u64 ^ u64::from(pkt.bytes[14]));
                        let rx_iova = rx_lease.slot_iova(next_rx_slot & 255).unwrap();
                        nic.post_rx_descriptor(
                            1,
                            bundle.dma_handle,
                            rx_lease.id(),
                            NetDescriptor {
                                buf_iova: rx_iova,
                                len: rx_buf_len,
                                offload_flags: 0,
                                status_flags: 0,
                            },
                        )
                        .unwrap();
                        next_rx_slot += 1;
                    }
                }
            }
            acc
        });
        let us = t0.elapsed().as_micros();
        (checksum, us, alloc_cnt, alloc_bytes)
    };

    let mut net_leg_times = Vec::new();
    let mut net_leg_check = 0u64;
    let mut net_leg_allocs = 0usize;
    let mut net_leg_bytes = 0usize;
    for _ in 0..5 {
        let (c, us, a, b) = run_net_bench(false);
        net_leg_check = c;
        net_leg_allocs = a;
        net_leg_bytes = b;
        net_leg_times.push(us);
    }
    net_leg_times.sort_unstable();
    assert_eq!(net_leg_check, GOLDEN_NET_100K_CHECKSUM);
    println!(
        "[BENCH] net_sdk_100k_pkts_legacy median_us={} all_us={:?} allocs={} bytes={} checksum={:#018x}",
        net_leg_times[2], net_leg_times, net_leg_allocs, net_leg_bytes, net_leg_check
    );

    let mut net_str_times = Vec::new();
    let mut net_str_check = 0u64;
    let mut net_str_allocs = 0usize;
    let mut net_str_bytes = 0usize;
    for _ in 0..5 {
        let (c, us, a, b) = run_net_bench(true);
        net_str_check = c;
        net_str_allocs = a;
        net_str_bytes = b;
        net_str_times.push(us);
    }
    net_str_times.sort_unstable();
    assert_eq!(net_str_check, GOLDEN_NET_100K_CHECKSUM);
    assert_eq!(net_str_allocs, 0);
    assert_eq!(net_str_bytes, 0);
    println!(
        "[BENCH] net_sdk_100k_pkts_streaming median_us={} all_us={:?} allocs={} bytes={} checksum={:#018x}",
        net_str_times[2], net_str_times, net_str_allocs, net_str_bytes, net_str_check
    );
}
