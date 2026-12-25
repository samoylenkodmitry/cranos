use cranos_runtime::driver_sdk::{GrantHandle, MAX_DRIVER_DMA_BYTES};
use cranos_runtime::driver_service::RestartDecision;
use cranos_runtime::iommu_domain::{DRIVER_DMA_IOVA_BASE, DRIVER_PCI_DOMID, PAGE_SIZE_4K};
use cranos_runtime::net_driver_sdk::{
    BUFFER_ALIGN_BYTES, DEFAULT_MTU, ETH_HEADER_LEN, IommuDomainToken, MAX_ETH_FRAME_BYTES,
    MAX_IRQS_PER_TICK, MAX_MTU, MAX_NAPI_POLL_BUDGET, MAX_RING_DESCRIPTORS, MIN_ETH_FRAME_BYTES,
    MIN_MTU, MediatedNicHost, NetDescriptor, NetDriverError, NetFaultMode, NetPciTarget,
    NicDriverSupervisor, TX_OFFLOAD_IPV4_CSUM, TX_OFFLOAD_TCP_CSUM, TX_OFFLOAD_UDP_CSUM,
    TX_OFFLOAD_VLAN_TAG, build_net_driver_manifest, build_test_ethernet_frame, run_kernel_selftest,
    validate_mtu, validate_tx_offloads, validate_unicast_mac,
};

const NIC_MAC_A: [u8; 6] = [0x02, 0x43, 0x52, 0x4E, 0x01, 0x01];
const NIC_MAC_B: [u8; 6] = [0x02, 0x43, 0x52, 0x4E, 0x02, 0x02];
const DMA_BUDGET_2M: usize = 2 << 20;

fn pci_nic_target(bus: u8, dev: u8, func: u8) -> NetPciTarget {
    NetPciTarget {
        vendor_id: 0x8086,
        device_id: 0x10C9,
        bus,
        dev,
        func,
    }
}

#[test]
fn mandatory_iommu_gate_and_bounded_ring_allocation_enforce_page_alignment() {
    let manifest =
        build_net_driver_manifest("igb-ring3", 1, pci_nic_target(0, 4, 0), DMA_BUDGET_2M);
    let mut host = MediatedNicHost::new(0, 4, 0, 0x8086, 0x10C9, NIC_MAC_A).unwrap();

    // 1. Inactive IOMMU domain MUST fail closed.
    let inactive = IommuDomainToken::inactive(DRIVER_PCI_DOMID, 0, 4, 0);
    assert_eq!(
        host.attach_driver(1, &manifest, inactive, 1_000),
        Err(NetDriverError::IommuRequired)
    );
    assert_eq!(host.telemetry().active_grants, 0);

    // 2. Active IOMMU domain bound to the wrong PCI BDF MUST fail closed.
    let wrong_bdf = IommuDomainToken::bind_active(
        DRIVER_PCI_DOMID,
        0,
        5,
        0,
        DRIVER_DMA_IOVA_BASE,
        DMA_BUDGET_2M,
    )
    .unwrap();
    assert_eq!(
        host.attach_driver(1, &manifest, wrong_bdf, 1_000),
        Err(NetDriverError::IommuRequired)
    );

    // 3. Invalid IOMMU token bases/sizes are rejected at construction time.
    assert!(matches!(
        IommuDomainToken::bind_active(0, 0, 4, 0, DRIVER_DMA_IOVA_BASE, 4096),
        Err(NetDriverError::InvalidArgument(_))
    ));
    assert!(matches!(
        IommuDomainToken::bind_active(DRIVER_PCI_DOMID, 0, 4, 0, 0x1000, 4096),
        Err(NetDriverError::UnalignedAddress { .. })
    ));
    assert!(matches!(
        IommuDomainToken::bind_active(DRIVER_PCI_DOMID, 0, 4, 0, DRIVER_DMA_IOVA_BASE + 1, 4096),
        Err(NetDriverError::UnalignedAddress { .. })
    ));
    assert!(matches!(
        IommuDomainToken::bind_active(
            DRIVER_PCI_DOMID,
            0,
            4,
            0,
            DRIVER_DMA_IOVA_BASE,
            MAX_DRIVER_DMA_BYTES + PAGE_SIZE_4K
        ),
        Err(NetDriverError::DmaBudgetExceeded { .. })
    ));

    // 4. Active IOMMU on exact BDF attaches cleanly and mints page-aligned, disjoint RX/TX leases.
    let active = IommuDomainToken::bind_active(
        DRIVER_PCI_DOMID,
        0,
        4,
        0,
        DRIVER_DMA_IOVA_BASE,
        DMA_BUDGET_2M,
    )
    .unwrap();
    let bundle = host.attach_driver(1, &manifest, active, 1_000).unwrap();

    // Non-power-of-two, out-of-range descriptor counts, and oversized MTU rings fail closed.
    assert!(matches!(
        host.allocate_ring_leases(1, bundle.dma_handle, 12, DEFAULT_MTU),
        Err(NetDriverError::InvalidArgument(_))
    ));
    assert!(matches!(
        host.allocate_ring_leases(1, bundle.dma_handle, MAX_RING_DESCRIPTORS * 2, DEFAULT_MTU),
        Err(NetDriverError::InvalidArgument(_))
    ));
    assert_eq!(
        host.allocate_ring_leases(1, bundle.dma_handle, 512, MAX_MTU),
        Err(NetDriverError::DmaBudgetExceeded {
            requested: 2
                * ((512 * 16usize).next_multiple_of(4096)
                    + (512
                        * (ETH_HEADER_LEN + MAX_MTU as usize)
                            .next_multiple_of(BUFFER_ALIGN_BYTES))
                    .next_multiple_of(4096)),
            budget: DMA_BUDGET_2M,
        })
    );
    assert_eq!(host.telemetry().allocated_dma_bytes, 0);

    // Valid allocation fits budget, uses 4 KiB page-aligned regions, and stays non-overlapping.
    let (rx, tx) = host
        .allocate_ring_leases(1, bundle.dma_handle, 64, MAX_MTU)
        .unwrap();
    let rx_i = rx.info();
    let tx_i = tx.info();
    assert!(rx_i.ring_iova >= DRIVER_DMA_IOVA_BASE);
    assert_eq!(rx_i.ring_iova % PAGE_SIZE_4K as u64, 0);
    assert_eq!(rx_i.buf_iova_start % PAGE_SIZE_4K as u64, 0);
    assert_eq!(tx_i.ring_iova % PAGE_SIZE_4K as u64, 0);
    assert_eq!(tx_i.buf_iova_start % PAGE_SIZE_4K as u64, 0);
    assert!(rx_i.buf_iova_end <= tx_i.ring_iova);
    assert!(tx_i.buf_iova_end <= DRIVER_DMA_IOVA_BASE + DMA_BUDGET_2M as u64);

    let t = host.telemetry();
    assert_eq!(t.active_grants, 3);
    assert_eq!(t.active_ring_leases, 2);
    assert_eq!(t.allocated_dma_bytes % PAGE_SIZE_4K, 0);
    assert!(t.allocated_dma_bytes <= DMA_BUDGET_2M);
    assert!(t.iommu_active && !t.iommu_faulted);

    let (rev_g, rev_l, freed) = host.detach_and_revoke();
    assert_eq!(rev_g, 3);
    assert_eq!(rev_l, 2);
    assert_eq!(freed, t.allocated_dma_bytes);
    assert_eq!(host.telemetry().active_grants, 0);
    assert_eq!(host.telemetry().active_ring_leases, 0);
    assert_eq!(host.telemetry().allocated_dma_bytes, 0);
}

#[test]
fn sustained_throughput_ring_wraparound_napi_budget_and_mtu_offload_validation() {
    let manifest = build_net_driver_manifest("igb-ring3", 1, pci_nic_target(0, 4, 0), 4 << 20);
    let mut host = MediatedNicHost::new(0, 4, 0, 0x8086, 0x10C9, NIC_MAC_A).unwrap();
    let tok =
        IommuDomainToken::bind_active(DRIVER_PCI_DOMID, 0, 4, 0, DRIVER_DMA_IOVA_BASE, 4 << 20)
            .unwrap();
    let mut now = 10_000_000u64;
    let bundle = host.attach_driver(10, &manifest, tok, now).unwrap();
    // Use 16-slot rings to force 128 complete wrap-arounds across 2,048 packets.
    let (rx, tx) = host
        .allocate_ring_leases(10, bundle.dma_handle, 16, MAX_MTU)
        .unwrap();
    let offloads = TX_OFFLOAD_IPV4_CSUM | TX_OFFLOAD_TCP_CSUM | TX_OFFLOAD_VLAN_TAG;
    host.configure_link(10, bundle.mmio_handle, NIC_MAC_A, MAX_MTU, offloads, true)
        .unwrap();
    assert_eq!(
        host.mmio_read_u32(10, bundle.mmio_handle, 0x0004),
        Ok(u32::from(MAX_MTU))
    );

    // 1. Sustained 2,048-packet loopback traffic including jumbo frames and offloads.
    for i in 0..2048usize {
        let rx_slot = i % rx.info().desc_count;
        let tx_slot = i % tx.info().desc_count;
        host.post_rx_descriptor(
            10,
            bundle.dma_handle,
            rx.id(),
            NetDescriptor {
                buf_iova: rx.slot_iova(rx_slot).unwrap(),
                len: (ETH_HEADER_LEN + MAX_MTU as usize) as u16,
                offload_flags: 0,
                status_flags: 0,
            },
        )
        .unwrap();

        let payload_len = if i % 64 == 0 { MAX_MTU as usize } else { 128 };
        let payload = vec![(i & 0xFF) as u8; payload_len];
        let pkt = build_test_ethernet_frame(NIC_MAC_B, NIC_MAC_A, 0x0800, &payload).unwrap();
        let tx_off = if payload_len >= 64 {
            TX_OFFLOAD_IPV4_CSUM | TX_OFFLOAD_TCP_CSUM
        } else {
            0
        };
        host.submit_tx_descriptor(
            10,
            bundle.dma_handle,
            tx.id(),
            NetDescriptor {
                buf_iova: tx.slot_iova(tx_slot).unwrap(),
                len: pkt.len() as u16,
                offload_flags: tx_off,
                status_flags: 0,
            },
            &pkt,
            now,
        )
        .unwrap();
        now += 1_000_000;
        let poll = host
            .poll_napi(
                10,
                bundle.irq_handle,
                rx.id(),
                tx.id(),
                MAX_NAPI_POLL_BUDGET,
                now,
            )
            .unwrap();
        assert_eq!(poll.tx_completed, 1);
        assert_eq!(poll.rx_packets.len(), 1);
        assert_eq!(poll.rx_packets[0].bytes, pkt);
        assert!(!poll.work_remaining);
    }
    assert_eq!(host.telemetry().tx_packets, 2048);
    assert_eq!(host.telemetry().rx_packets, 2048);

    // 2. NAPI Poll Budget & Interrupt Coalescing: queue 200 packets inside one 1ms tick,
    // verify `MAX_IRQS_PER_TICK` coalesces interrupts and each `poll_napi(64)` bounds work.
    host.detach_and_revoke();
    host.reset_device();
    let tok2 =
        IommuDomainToken::bind_active(DRIVER_PCI_DOMID, 0, 4, 0, DRIVER_DMA_IOVA_BASE, 4 << 20)
            .unwrap();
    let bundle2 = host.attach_driver(11, &manifest, tok2, now).unwrap();
    let (rx2, tx2) = host
        .allocate_ring_leases(11, bundle2.dma_handle, 256, DEFAULT_MTU)
        .unwrap();
    host.configure_link(
        11,
        bundle2.mmio_handle,
        NIC_MAC_A,
        DEFAULT_MTU,
        offloads,
        true,
    )
    .unwrap();

    let mut expected_wire = Vec::new();
    for slot in 0..200usize {
        host.post_rx_descriptor(
            11,
            bundle2.dma_handle,
            rx2.id(),
            NetDescriptor {
                buf_iova: rx2.slot_iova(slot).unwrap(),
                len: (ETH_HEADER_LEN + DEFAULT_MTU as usize) as u16,
                offload_flags: 0,
                status_flags: 0,
            },
        )
        .unwrap();
        let pkt =
            build_test_ethernet_frame(NIC_MAC_A, NIC_MAC_B, 0x0800, &[slot as u8; 64]).unwrap();
        expected_wire.push(pkt.clone());
        // Same timestamp `now` simulates an interrupt burst inside 1ms window.
        host.enqueue_wire_rx(pkt, now).unwrap();
    }
    let burst_t = host.telemetry();
    assert_eq!(burst_t.irqs_delivered, 2048 + u64::from(MAX_IRQS_PER_TICK));
    assert!(burst_t.irqs_coalesced >= 200 - u64::from(MAX_IRQS_PER_TICK));

    // Reject budget == 0 and budget > 64.
    assert!(matches!(
        host.poll_napi(11, bundle2.irq_handle, rx2.id(), tx2.id(), 0, now),
        Err(NetDriverError::InvalidArgument(_))
    ));
    assert!(matches!(
        host.poll_napi(
            11,
            bundle2.irq_handle,
            rx2.id(),
            tx2.id(),
            MAX_NAPI_POLL_BUDGET + 1,
            now
        ),
        Err(NetDriverError::InvalidArgument(_))
    ));

    let mut collected = Vec::new();
    let expected_batches = [64usize, 64, 64, 8];
    for (idx, &want) in expected_batches.iter().enumerate() {
        let p = host
            .poll_napi(
                11,
                bundle2.irq_handle,
                rx2.id(),
                tx2.id(),
                MAX_NAPI_POLL_BUDGET,
                now,
            )
            .unwrap();
        assert_eq!(p.rx_packets.len(), want, "batch {idx} count");
        assert_eq!(p.work_remaining, idx + 1 < expected_batches.len());
        for pkt in p.rx_packets {
            collected.push(pkt.bytes);
        }
    }
    assert_eq!(collected, expected_wire);

    // 3. Direct validator coverage (`validate_mtu`, `validate_unicast_mac`, `validate_tx_offloads`).
    assert_eq!(
        validate_mtu(MIN_MTU - 1),
        Err(NetDriverError::InvalidMtu(67))
    );
    assert_eq!(
        validate_mtu(MAX_MTU + 1),
        Err(NetDriverError::InvalidMtu(9001))
    );
    assert_eq!(validate_mtu(MIN_MTU), Ok(MIN_MTU));
    assert_eq!(validate_mtu(MAX_MTU), Ok(MAX_MTU));

    assert!(validate_unicast_mac([0; 6]).is_err());
    assert!(validate_unicast_mac([0xFF; 6]).is_err());
    assert!(validate_unicast_mac([0x01, 0x00, 0x5E, 0x00, 0x00, 0x01]).is_err());
    assert!(validate_unicast_mac(NIC_MAC_A).is_ok());

    assert!(validate_tx_offloads(1 << 15, 64).is_err());
    assert!(validate_tx_offloads(TX_OFFLOAD_TCP_CSUM | TX_OFFLOAD_UDP_CSUM, 128).is_err());
    assert!(validate_tx_offloads(TX_OFFLOAD_TCP_CSUM, 40).is_err());
    assert!(validate_tx_offloads(TX_OFFLOAD_UDP_CSUM | TX_OFFLOAD_VLAN_TAG, 46).is_ok());
}

#[test]
fn isolation_gate_blocks_over_1000_adversarial_requests_with_zero_unauthorized_accesses() {
    let manifest_a = build_net_driver_manifest("igb-a", 1, pci_nic_target(0, 4, 0), DMA_BUDGET_2M);
    let manifest_b = build_net_driver_manifest("igb-b", 1, pci_nic_target(0, 5, 0), DMA_BUDGET_2M);

    let mut host_a = MediatedNicHost::new(0, 4, 0, 0x8086, 0x10C9, NIC_MAC_A).unwrap();
    let mut host_b = MediatedNicHost::new(0, 5, 0, 0x8086, 0x10C9, NIC_MAC_B).unwrap();

    let tok_a =
        IommuDomainToken::bind_active(2, 0, 4, 0, DRIVER_DMA_IOVA_BASE, DMA_BUDGET_2M).unwrap();
    let tok_b =
        IommuDomainToken::bind_active(3, 0, 5, 0, DRIVER_DMA_IOVA_BASE, DMA_BUDGET_2M).unwrap();

    let mut now = 5_000_000u64;
    let bundle_a1 = host_a.attach_driver(100, &manifest_a, tok_a, now).unwrap();
    let (rx_a1, tx_a1) = host_a
        .allocate_ring_leases(100, bundle_a1.dma_handle, 16, DEFAULT_MTU)
        .unwrap();
    let bundle_b = host_b.attach_driver(200, &manifest_b, tok_b, now).unwrap();
    let (rx_b, tx_b) = host_b
        .allocate_ring_leases(200, bundle_b.dma_handle, 16, DEFAULT_MTU)
        .unwrap();

    // Post RX[0] and submit TX[0] cleanly on host_a so overlap checks have live slots.
    let valid_pkt = build_test_ethernet_frame(NIC_MAC_B, NIC_MAC_A, 0x0800, &[0x55; 46]).unwrap();
    let rx_slot0 = rx_a1.slot_iova(0).unwrap();
    let tx_slot0 = tx_a1.slot_iova(0).unwrap();
    host_a
        .post_rx_descriptor(
            100,
            bundle_a1.dma_handle,
            rx_a1.id(),
            NetDescriptor {
                buf_iova: rx_slot0,
                len: (ETH_HEADER_LEN + DEFAULT_MTU as usize) as u16,
                offload_flags: 0,
                status_flags: 0,
            },
        )
        .unwrap();
    host_a
        .submit_tx_descriptor(
            100,
            bundle_a1.dma_handle,
            tx_a1.id(),
            NetDescriptor {
                buf_iova: tx_slot0,
                len: valid_pkt.len() as u16,
                offload_flags: 0,
                status_flags: 0,
            },
            &valid_pkt,
            now,
        )
        .unwrap();

    // Inject >= 1,200 distinct adversarial attacks across every fault category!
    let mut blocked = 0usize;
    for i in 0..1200usize {
        now += 100;
        let res_err = match i % 15 {
            0 => host_a
                .submit_tx_descriptor(
                    100,
                    GrantHandle(0),
                    tx_a1.id(),
                    NetDescriptor {
                        buf_iova: tx_a1.slot_iova(1).unwrap(),
                        len: valid_pkt.len() as u16,
                        offload_flags: 0,
                        status_flags: 0,
                    },
                    &valid_pkt,
                    now,
                )
                .is_err(),
            1 => host_a
                .submit_tx_descriptor(
                    100,
                    GrantHandle::new(1, 99),
                    tx_a1.id(),
                    NetDescriptor {
                        buf_iova: tx_a1.slot_iova(1).unwrap(),
                        len: valid_pkt.len() as u16,
                        offload_flags: 0,
                        status_flags: 0,
                    },
                    &valid_pkt,
                    now,
                )
                .is_err(),
            2 => host_a
                .submit_tx_descriptor(
                    100,
                    bundle_a1.mmio_handle, // wrong grant kind (MMIO for DMA)
                    tx_a1.id(),
                    NetDescriptor {
                        buf_iova: tx_a1.slot_iova(1).unwrap(),
                        len: valid_pkt.len() as u16,
                        offload_flags: 0,
                        status_flags: 0,
                    },
                    &valid_pkt,
                    now,
                )
                .is_err(),
            3 => host_a
                .submit_tx_descriptor(
                    100,
                    bundle_a1.dma_handle,
                    tx_a1.id(),
                    NetDescriptor {
                        buf_iova: 0x0000_1000, // OOB low IOVA
                        len: valid_pkt.len() as u16,
                        offload_flags: 0,
                        status_flags: 0,
                    },
                    &valid_pkt,
                    now,
                )
                .is_err(),
            4 => host_a
                .submit_tx_descriptor(
                    100,
                    bundle_a1.dma_handle,
                    tx_a1.id(),
                    NetDescriptor {
                        buf_iova: tx_a1.info().buf_iova_end, // OOB high IOVA
                        len: valid_pkt.len() as u16,
                        offload_flags: 0,
                        status_flags: 0,
                    },
                    &valid_pkt,
                    now,
                )
                .is_err(),
            5 => host_a
                .submit_tx_descriptor(
                    100,
                    bundle_a1.dma_handle,
                    tx_a1.id(),
                    NetDescriptor {
                        buf_iova: tx_a1.info().ring_iova, // metadata ring instead of buffer pool
                        len: valid_pkt.len() as u16,
                        offload_flags: 0,
                        status_flags: 0,
                    },
                    &valid_pkt,
                    now,
                )
                .is_err(),
            6 => host_a
                .submit_tx_descriptor(
                    100,
                    bundle_a1.dma_handle,
                    tx_a1.id(),
                    NetDescriptor {
                        buf_iova: tx_a1.slot_iova(1).unwrap() + 4, // unaligned IOVA
                        len: valid_pkt.len() as u16,
                        offload_flags: 0,
                        status_flags: 0,
                    },
                    &valid_pkt,
                    now,
                )
                .is_err(),
            7 => host_a
                .submit_tx_descriptor(
                    100,
                    bundle_a1.dma_handle,
                    tx_a1.id(),
                    NetDescriptor {
                        buf_iova: tx_slot0, // overlaps active inflight TX[0]
                        len: valid_pkt.len() as u16,
                        offload_flags: 0,
                        status_flags: 0,
                    },
                    &valid_pkt,
                    now,
                )
                .is_err(),
            8 => host_a
                .submit_tx_descriptor(
                    100,
                    bundle_a1.dma_handle,
                    rx_a1.id(), // RX lease passed to TX submit
                    NetDescriptor {
                        buf_iova: rx_a1.slot_iova(1).unwrap(),
                        len: valid_pkt.len() as u16,
                        offload_flags: 0,
                        status_flags: 0,
                    },
                    &valid_pkt,
                    now,
                )
                .is_err(),
            9 => host_a
                .post_rx_descriptor(
                    100,
                    bundle_a1.dma_handle,
                    rx_a1.id(),
                    NetDescriptor {
                        buf_iova: tx_slot0, // RX overlapping TX descriptor pool
                        len: (ETH_HEADER_LEN + DEFAULT_MTU as usize) as u16,
                        offload_flags: 0,
                        status_flags: 0,
                    },
                )
                .is_err(),
            10 => host_a
                .poll_napi(
                    200, // cross-driver B credentials replayed on host_a
                    bundle_b.irq_handle,
                    rx_b.id(),
                    tx_b.id(),
                    32,
                    now,
                )
                .is_err(),
            11 => host_a
                .configure_link(
                    100,
                    bundle_a1.mmio_handle,
                    [0x03, 1, 2, 3, 4, 5],
                    1500,
                    0,
                    true,
                )
                .is_err(),
            12 => host_a
                .configure_link(100, bundle_a1.mmio_handle, NIC_MAC_A, 67, 0, true)
                .is_err(),
            13 => host_a
                .submit_tx_descriptor(
                    100,
                    bundle_a1.dma_handle,
                    tx_a1.id(),
                    NetDescriptor {
                        buf_iova: tx_a1.slot_iova(2).unwrap(),
                        len: (MIN_ETH_FRAME_BYTES - 1) as u16,
                        offload_flags: 0,
                        status_flags: 0,
                    },
                    &valid_pkt[..MIN_ETH_FRAME_BYTES - 1],
                    now,
                )
                .is_err(),
            _ => host_a
                .mmio_read_u32(100, bundle_a1.mmio_handle, 0x2000) // OOB BAR0 offset
                .is_err(),
        };
        assert!(res_err, "adversarial probe #{i} was not rejected");
        blocked += 1;
    }

    // Revoke Driver A1 and attach Driver A2: stale handles from A1 MUST fail when replayed as A2!
    let _ = host_a.detach_and_revoke();
    host_a.reset_device();
    let tok_a2 =
        IommuDomainToken::bind_active(2, 0, 4, 0, DRIVER_DMA_IOVA_BASE, DMA_BUDGET_2M).unwrap();
    let bundle_a2 = host_a.attach_driver(101, &manifest_a, tok_a2, now).unwrap();
    assert_ne!(bundle_a2.dma_handle, bundle_a1.dma_handle);
    assert_ne!(bundle_a2.mmio_handle, bundle_a1.mmio_handle);
    assert_ne!(bundle_a2.irq_handle, bundle_a1.irq_handle);
    let (rx_a2, tx_a2) = host_a
        .allocate_ring_leases(101, bundle_a2.dma_handle, 16, DEFAULT_MTU)
        .unwrap();
    assert_ne!(rx_a2.id(), rx_a1.id());
    assert_ne!(tx_a2.id(), tx_a1.id());

    assert_eq!(
        host_a.submit_tx_descriptor(
            101,
            bundle_a1.dma_handle, // old generation handle replayed with new driver_id!
            tx_a2.id(),
            NetDescriptor {
                buf_iova: tx_a2.slot_iova(0).unwrap(),
                len: valid_pkt.len() as u16,
                offload_flags: 0,
                status_flags: 0,
            },
            &valid_pkt,
            now,
        ),
        Err(NetDriverError::Unauthorized)
    );
    assert_eq!(
        host_a.poll_napi(101, bundle_a2.irq_handle, rx_a1.id(), tx_a2.id(), 32, now),
        Err(NetDriverError::Unauthorized)
    );

    let ta = host_a.telemetry();
    assert!(blocked >= 1200);
    assert!(ta.blocked_invalid_requests >= 1202);
    assert_eq!(ta.unauthorized_memory_accesses, 0);
    assert_eq!(ta.unauthorized_device_accesses, 0);

    let tb = host_b.telemetry();
    assert_eq!(tb.unauthorized_memory_accesses, 0);
    assert_eq!(tb.unauthorized_device_accesses, 0);
    let _ = host_a.detach_and_revoke();
    let _ = host_b.detach_and_revoke();
}

#[test]
fn fault_recovery_gate_survives_120_cycles_with_zero_leaked_dma_pages_grants_or_leases() {
    let rev1 = build_net_driver_manifest("igb-svc", 1, pci_nic_target(0, 4, 0), DMA_BUDGET_2M);
    let rev2 = build_net_driver_manifest("igb-svc", 2, pci_nic_target(0, 4, 0), DMA_BUDGET_2M);

    let mut supervisor = NicDriverSupervisor::new("igb-svc", 200);
    supervisor
        .registry
        .record_trial(&rev1, true, true, None, String::from("ok"))
        .unwrap();
    supervisor.registry.install(rev1.clone(), true).unwrap();
    supervisor
        .registry
        .record_trial(&rev2, true, true, None, String::from("ok"))
        .unwrap();
    supervisor.registry.install(rev2.clone(), true).unwrap();
    assert_eq!(
        supervisor.registry.installed("igb-svc").unwrap().revision,
        2
    );

    let mut host = MediatedNicHost::new(0, 4, 0, 0x8086, 0x10C9, NIC_MAC_A).unwrap();
    host.set_timeouts(100_000_000, 200_000_000);
    supervisor.policy.on_manual_start().unwrap();

    let mut now = 1_000_000_000u64;
    let tok0 = IommuDomainToken::bind_active(
        DRIVER_PCI_DOMID,
        0,
        4,
        0,
        DRIVER_DMA_IOVA_BASE,
        DMA_BUDGET_2M,
    )
    .unwrap();
    let mut bundle = host.attach_driver(1, &rev2, tok0, now).unwrap();
    let (mut rx, mut tx) = host
        .allocate_ring_leases(1, bundle.dma_handle, 16, DEFAULT_MTU)
        .unwrap();

    for cycle in 0u64..120 {
        let cur_driver_id = cycle + 1;
        let pkt =
            build_test_ethernet_frame(NIC_MAC_B, NIC_MAC_A, 0x0800, &[cycle as u8; 64]).unwrap();

        // Post active TX/RX work BEFORE fault hits so mid-flight rings are populated.
        host.post_rx_descriptor(
            cur_driver_id,
            bundle.dma_handle,
            rx.id(),
            NetDescriptor {
                buf_iova: rx.slot_iova(0).unwrap(),
                len: (ETH_HEADER_LEN + DEFAULT_MTU as usize) as u16,
                offload_flags: 0,
                status_flags: 0,
            },
        )
        .unwrap();
        host.submit_tx_descriptor(
            cur_driver_id,
            bundle.dma_handle,
            tx.id(),
            NetDescriptor {
                buf_iova: tx.slot_iova(0).unwrap(),
                len: pkt.len() as u16,
                offload_flags: 0,
                status_flags: 0,
            },
            &pkt,
            now,
        )
        .unwrap();

        // Rotate across all 5 hardware/driver failure classes!
        let mode = match cycle % 5 {
            0 => NetFaultMode::TxHang,
            1 => NetFaultMode::WatchdogTimeout,
            2 => NetFaultMode::IommuFault {
                bad_iova: 0xDEAD_0000,
            },
            3 => NetFaultMode::LinkDown,
            _ => NetFaultMode::DeviceDisconnected,
        };
        host.inject_fault(mode);

        // Observe the expected fault behavior via mediated poll/tx before recovery.
        now += 250_000_000;
        let poll_err = host.poll_napi(cur_driver_id, bundle.irq_handle, rx.id(), tx.id(), 32, now);
        match mode {
            NetFaultMode::TxHang => assert_eq!(poll_err, Err(NetDriverError::TxTimeout)),
            NetFaultMode::WatchdogTimeout => {
                assert_eq!(poll_err, Err(NetDriverError::WatchdogExpired))
            }
            NetFaultMode::IommuFault { bad_iova } => {
                assert_eq!(poll_err, Err(NetDriverError::IommuFaulted(bad_iova)));
                assert!(host.telemetry().quarantined);
            }
            NetFaultMode::LinkDown => assert_eq!(poll_err, Err(NetDriverError::LinkDown)),
            NetFaultMode::DeviceDisconnected => {
                assert_eq!(poll_err, Err(NetDriverError::DeviceDisconnected))
            }
            NetFaultMode::None => unreachable!(),
        }

        // Cycle 0 rolls back unstable rev 2 -> known-good rev 1!
        let do_rollback = cycle == 0;
        let rec = supervisor.recover_from_fault(now, do_rollback, &mut host);
        assert_eq!(rec.revoked_grants, 3);
        assert_eq!(rec.revoked_leases, 2);
        assert!(rec.freed_dma_bytes >= PAGE_SIZE_4K);
        if do_rollback {
            assert_eq!(rec.rolled_back_to, Some(1));
        }
        assert!(matches!(
            rec.restart_decision,
            RestartDecision::ScheduleRestartAt { .. }
        ));

        // Prove zero leaked grants, zero ring leases, zero DMA pages, inactive IOMMU after recovery.
        let mid_t = host.telemetry();
        assert_eq!(mid_t.active_grants, 0);
        assert_eq!(mid_t.active_ring_leases, 0);
        assert_eq!(mid_t.allocated_dma_bytes, 0);
        assert_eq!(mid_t.allocated_dma_pages, 0);
        assert!(!mid_t.iommu_active);
        assert!(!mid_t.quarantined);

        // Advance past backoff window and restart cleanly.
        now += 2_000_000_000;
        let active_manifest = supervisor.registry.installed("igb-svc").unwrap().clone();
        assert_eq!(active_manifest.revision, 1);

        let fresh_tok = IommuDomainToken::bind_active(
            DRIVER_PCI_DOMID,
            0,
            4,
            0,
            DRIVER_DMA_IOVA_BASE,
            DMA_BUDGET_2M,
        )
        .unwrap();
        let next_id = cycle + 2;
        bundle = supervisor
            .restart_driver(now, next_id, &active_manifest, fresh_tok, &mut host)
            .unwrap();
        (rx, tx) = host
            .allocate_ring_leases(next_id, bundle.dma_handle, 16, DEFAULT_MTU)
            .unwrap();

        // Confirm traffic resumes healthy immediately after restart!
        host.post_rx_descriptor(
            next_id,
            bundle.dma_handle,
            rx.id(),
            NetDescriptor {
                buf_iova: rx.slot_iova(1).unwrap(),
                len: (ETH_HEADER_LEN + DEFAULT_MTU as usize) as u16,
                offload_flags: 0,
                status_flags: 0,
            },
        )
        .unwrap();
        let recovery_pkt =
            build_test_ethernet_frame(NIC_MAC_A, NIC_MAC_B, 0x0800, &[0x77; 48]).unwrap();
        host.submit_tx_descriptor(
            next_id,
            bundle.dma_handle,
            tx.id(),
            NetDescriptor {
                buf_iova: tx.slot_iova(1).unwrap(),
                len: recovery_pkt.len() as u16,
                offload_flags: 0,
                status_flags: 0,
            },
            &recovery_pkt,
            now,
        )
        .unwrap();
        now += 1_000_000;
        let ok = host
            .poll_napi(next_id, bundle.irq_handle, rx.id(), tx.id(), 64, now)
            .unwrap();
        assert_eq!(ok.tx_completed, 1);
        assert_eq!(ok.rx_packets.len(), 1);
        assert_eq!(ok.rx_packets[0].bytes, recovery_pkt);
    }

    assert_eq!(supervisor.clean_recoveries, 120);
    assert_eq!(supervisor.rollbacks, 1);
    let _ = host.detach_and_revoke();
    let final_t = host.telemetry();
    assert_eq!(final_t.active_grants, 0);
    assert_eq!(final_t.active_ring_leases, 0);
    assert_eq!(final_t.allocated_dma_bytes, 0);
    assert_eq!(final_t.allocated_dma_pages, 0);
    assert_eq!(final_t.resets, 120);
    assert_eq!(final_t.tx_packets, 120);
    assert_eq!(final_t.rx_packets, 120);
    assert_eq!(final_t.unauthorized_memory_accesses, 0);
    assert_eq!(final_t.unauthorized_device_accesses, 0);
}

#[test]
fn kernel_selftest_entrypoint_passes_zero_leak_invariants() {
    let summary = run_kernel_selftest().unwrap();
    assert_eq!(summary.tx_packets, 128);
    assert_eq!(summary.rx_packets, 128);
    assert!(summary.blocked_invalid_requests >= 5);
    assert_eq!(summary.fault_recovery_cycles, 10);
    assert_eq!(summary.leaked_dma_bytes, 0);
    assert_eq!(summary.active_grants_after, 0);
    assert_eq!(summary.active_leases_after, 0);
}

#[test]
fn frame_length_bounds_enforce_60_to_9014_contract() {
    assert_eq!(MIN_ETH_FRAME_BYTES, 60);
    assert_eq!(MAX_ETH_FRAME_BYTES, 9014);
    let min_pkt = build_test_ethernet_frame(NIC_MAC_B, NIC_MAC_A, 0x0800, &[1]).unwrap();
    assert_eq!(min_pkt.len(), 60);
    let max_pkt =
        build_test_ethernet_frame(NIC_MAC_B, NIC_MAC_A, 0x0800, &[2; MAX_MTU as usize]).unwrap();
    assert_eq!(max_pkt.len(), 9014);
    assert!(matches!(
        build_test_ethernet_frame(NIC_MAC_B, NIC_MAC_A, 0x0800, &[2; MAX_MTU as usize + 1]),
        Err(NetDriverError::InvalidFrameSize { .. })
    ));
}
