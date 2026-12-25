use cranos_runtime::gpu_hal_arch::{
    ConstantBufferDesc, DependentQmdAction, DmaCopy2dDesc, DmaCopyDesc, DmaSemaphoreRelease,
    FixedPushbuf, GSP_RM_VERSION, GpfifoEntryFlags, GpuArch, HalError, Pcas2Action, PushbufBuilder,
    PushbufDecoder, QmdDependent, QmdRelease0, QmdV03_00, QmdV03_00Spec, ReleaseMembar,
    SUBCH_COMPUTE, SUBCH_DMA_COPY, SemaphoreSize, all_arch_dispatch_plans, arch_dispatch_plan,
    decode_gpfifo_entry, encode_gpfifo_entry, method, self_check,
};

#[test]
fn gsp_rm_pci_matrix_and_cross_sm_guards() {
    assert_eq!(GSP_RM_VERSION, "570.144");
    assert_eq!(GpuArch::from_pci_device(0x1F11), GpuArch::TuringSm75);
    assert_eq!(GpuArch::from_pci_device(0x2206), GpuArch::AmpereSm86);
    assert_eq!(GpuArch::from_pci_device(0x2684), GpuArch::AdaSm89);
    assert_eq!(GpuArch::from_pci_device(0x1050), GpuArch::Other);

    let matrix = all_arch_dispatch_plans();
    assert_eq!(matrix.len(), 3);

    // Turing sm_75: QMD v02_03, 0xC46F / 0xC5B5 / 0xC5C0 / 0xC597
    let sm75 = matrix[0];
    assert_eq!(sm75.arch, GpuArch::TuringSm75);
    assert_eq!(sm75.classes.gpfifo, 0xC46F);
    assert_eq!(sm75.classes.dma_copy, 0xC5B5);
    assert_eq!(sm75.classes.compute, 0xC5C0);
    assert_eq!(sm75.classes.graphics_3d, 0xC597);
    assert_eq!((sm75.classes.qmd_major, sm75.classes.qmd_minor), (2, 3));
    assert_eq!(sm75.classes.sass_version, 0x75);
    assert_eq!(sm75.limits.max_shared_mem_bytes, 64 * 1024);
    assert!(sm75.live_silicon_enabled);

    // Ampere sm_86: QMD v03_00, 0xC56F / 0xC7B5 / 0xC7C0 / 0xC797
    let sm86 = matrix[1];
    assert_eq!(sm86.arch, GpuArch::AmpereSm86);
    assert_eq!(sm86.classes.gpfifo, 0xC56F);
    assert_eq!(sm86.classes.dma_copy, 0xC7B5);
    assert_eq!(sm86.classes.compute, 0xC7C0);
    assert_eq!(sm86.classes.graphics_3d, 0xC797);
    assert_eq!((sm86.classes.qmd_major, sm86.classes.qmd_minor), (3, 0));
    assert_eq!(sm86.classes.sass_version, 0x86);
    assert_eq!(sm86.limits.max_shared_mem_bytes, 100 * 1024);
    assert!(!sm86.live_silicon_enabled);

    // Ada sm_89: QMD v03_00, 0xC56F / 0xC7B5 / 0xC9C0 / 0xC997
    let sm89 = matrix[2];
    assert_eq!(sm89.arch, GpuArch::AdaSm89);
    assert_eq!(sm89.classes.gpfifo, 0xC56F);
    assert_eq!(sm89.classes.dma_copy, 0xC7B5);
    assert_eq!(sm89.classes.compute, 0xC9C0);
    assert_eq!(sm89.classes.graphics_3d, 0xC997);
    assert_eq!((sm89.classes.qmd_major, sm89.classes.qmd_minor), (3, 0));
    assert_eq!(sm89.classes.sass_version, 0x89);
    assert_eq!(
        sm89.pcas_signaling_method,
        method::compute::SEND_SIGNALING_PCAS2_B
    );

    // Strict cross-SM binary mismatch rejection
    assert_eq!(
        arch_dispatch_plan(GpuArch::AdaSm89, 86),
        Err(HalError::BinarySmMismatch {
            device_sm: 89,
            binary_sm: 86,
        })
    );
    assert_eq!(
        arch_dispatch_plan(GpuArch::AmpereSm86, 75),
        Err(HalError::BinarySmMismatch {
            device_sm: 86,
            binary_sm: 75,
        })
    );
    assert_eq!(
        arch_dispatch_plan(GpuArch::Other, 89),
        Err(HalError::UnsupportedArch(GpuArch::Other))
    );
}

#[test]
fn qmd_v03_00_ampere_and_ada_bit_exact_dword_layout() {
    let prog_va_49b = 0x0001_2345_6789_A000u64; // sets bits up to bit 48 (within 49-bit limit)
    let cbuf0_va = 0x0001_0000_2000_0200u64;
    let cbuf7_va = 0x0000_8800_1000_0400u64;
    let release_va = 0x00AB_CDEF_0100u64; // 40-bit VA
    let dep_qmd_va = 0x0042_1234_5600u64; // 256B aligned 40-bit VA

    let mut cb_slots = [None; 8];
    cb_slots[0] = Some(ConstantBufferDesc {
        gpu_va: cbuf0_va,
        size_bytes: 0x180,
        invalidate: true,
    });
    cb_slots[7] = Some(ConstantBufferDesc {
        gpu_va: cbuf7_va,
        size_bytes: 0x2000,
        invalidate: false,
    });

    for (arch, expected_sass) in [(GpuArch::AmpereSm86, 0x86u8), (GpuArch::AdaSm89, 0x89u8)] {
        let qmd = QmdV03_00::encode(&QmdV03_00Spec {
            arch,
            binary_sm: arch.sm_number(),
            prog_va: prog_va_49b,
            code_size_bytes: 4096,
            grid: [128, 17, 3],
            block: [64, 4, 2],
            shared_mem_bytes: 48 * 1024,
            register_count: 96,
            local_mem_high_bytes: 0x400,
            barrier_count: 2,
            constant_buffers: cb_slots,
            release0: Some(QmdRelease0 {
                address: release_va,
                payload: 0xDEAD_BEEF_1234_5678,
                structure_size: SemaphoreSize::TwoWords,
                membar: ReleaseMembar::FeSysmembar,
            }),
            dependent_qmd: Some(QmdDependent {
                next_qmd_va: dep_qmd_va,
                action: DependentQmdAction::InvalidateCopySchedule,
                prefetch: true,
            }),
        })
        .expect("valid QMD v03_00 spec must encode cleanly");

        // Verify hardware DWORD fields against NVIDIA open-gpu-doc clc7c0qmd.h / clc9c0qmd.h.
        // DW12: CTA_RASTER_WIDTH, DW13[15:0]: HEIGHT, DW14[15:0]: DEPTH.
        assert_eq!(qmd.dword(12), 128);
        assert_eq!(qmd.dword(13) & 0xFFFF, 17);
        assert_eq!(qmd.dword(14) & 0xFFFF, 3);

        // DW15: DEPENDENT_QMD0_POINTER (next_qmd_va >> 8), DW16[4:0]: enable/action/prefetch.
        assert_eq!(qmd.dword(15), (dep_qmd_va >> 8) as u32);
        assert_eq!(qmd.get_bits(512, 512), 1);
        assert_eq!(
            qmd.get_bits(515, 513),
            DependentQmdAction::InvalidateCopySchedule as u64
        );
        assert_eq!(qmd.get_bits(516, 516), 1);

        // DW17: SHARED_MEMORY_SIZE (48K = 49152), MIN=17 (64K code=0x11), MAX=0x1a (100K)
        assert_eq!(qmd.get_bits(561, 544), 48 * 1024);
        assert_eq!(qmd.get_bits(567, 562), 0x11);
        assert_eq!(qmd.get_bits(574, 569), 0x1A);

        // DW18: QMD_VERSION=0 (bits 579:576), QMD_MAJOR_VERSION=3 (bits 583:580), BLOCK_X=64
        assert_eq!(qmd.get_bits(579, 576), 0);
        assert_eq!(qmd.get_bits(583, 580), 3);
        assert_eq!(qmd.dword(18) & 0xFF, 0x30); // major=3, minor=0
        assert_eq!(qmd.dword(18) >> 16, 64);

        // DW19: BLOCK_Y=4, BLOCK_Z=2
        assert_eq!(qmd.dword(19), 4 | (2 << 16));

        // DW20: CB valid mask (bits 0 and 7 => 0x81), REGISTER_COUNT_V=96, TARGET_SM_CONFIG=0x11
        assert_eq!(qmd.dword(20) & 0xFF, 0x81);
        assert_eq!(qmd.get_bits(656, 648), 96);
        assert_eq!(qmd.get_bits(662, 657), 0x11);

        // DW23: BARRIER_COUNT = 2 at bits 767:763
        assert_eq!(qmd.get_bits(767, 763), 2);

        // DW24..27: RELEASE0_ADDRESS, MEMBAR, ENABLE, STRUCTURE_SIZE, 64-bit PAYLOAD
        assert_eq!(qmd.dword(24), release_va as u32);
        assert_eq!(qmd.dword(25) & 0xFF, (release_va >> 32) as u32);
        assert_eq!(qmd.get_bits(819, 819), 1); // FeSysmembar
        assert_eq!(qmd.get_bits(823, 823), 1); // RELEASE0_ENABLE
        assert_eq!(qmd.get_bits(831, 830), SemaphoreSize::TwoWords as u64);
        assert_eq!(qmd.dword(26), 0x1234_5678);
        assert_eq!(qmd.dword(27), 0xDEAD_BEEF);

        // Constant buffers 0 and 7 (DW32..33 and DW46..47)
        assert_eq!(qmd.constant_buffer(0), cb_slots[0]);
        assert_eq!(qmd.constant_buffer(1), None);
        assert_eq!(qmd.constant_buffer(7), cb_slots[7]);
        assert_eq!(qmd.dword(32), cbuf0_va as u32);
        assert_eq!(qmd.dword(46), cbuf7_va as u32);

        // DW48..49: 49-bit PROGRAM_ADDRESS, DW50: SLM high size, DW51[31:24]: SASS_VERSION
        assert_eq!(qmd.dword(48), prog_va_49b as u32);
        assert_eq!(qmd.dword(49) & 0x1_FFFF, (prog_va_49b >> 32) as u32);
        assert_eq!(qmd.dword(50) & 0x00FF_FFFF, 0x400);
        assert_eq!(qmd.dword(51) >> 24, expected_sass as u32);
        assert_eq!(qmd.get_bits(1649, 1641), 16); // 4096 >> 8

        let dec = qmd.decode();
        assert_eq!(dec.qmd_major, 3);
        assert_eq!(dec.qmd_minor, 0);
        assert_eq!(dec.sass_version, expected_sass);
        assert_eq!(dec.grid, [128, 17, 3]);
        assert_eq!(dec.block, [64, 4, 2]);
        assert_eq!(dec.prog_va, prog_va_49b);
        assert_eq!(dec.shared_mem_bytes, 48 * 1024);
        assert_eq!(dec.register_count, 96);
        assert_eq!(dec.cbuf_valid_mask, 0x81);
        assert!(dec.release0_enabled);
        assert_eq!(dec.release0_addr, release_va);
        assert_eq!(dec.release0_payload, 0xDEAD_BEEF_1234_5678);
        assert!(dec.dependent_enabled);
        assert_eq!(dec.dependent_va, dep_qmd_va);
    }
}

#[test]
fn qmd_v03_00_fail_closed_validation_rejects_malformed_inputs() {
    let base = QmdV03_00Spec::minimal(GpuArch::AdaSm89, 0x0010_0000_0100, [1, 1, 1], [32, 1, 1]);

    // Unsupported/wrong arch or cross-SM mismatch
    assert!(matches!(
        QmdV03_00::encode(&QmdV03_00Spec {
            arch: GpuArch::TuringSm75,
            ..base
        }),
        Err(HalError::IncompatibleQmdArch {
            arch: GpuArch::TuringSm75,
            expected_qmd_major: 3
        })
    ));
    assert!(matches!(
        QmdV03_00::encode(&QmdV03_00Spec {
            binary_sm: Some(86),
            ..base
        }),
        Err(HalError::BinarySmMismatch {
            device_sm: 89,
            binary_sm: 86
        })
    ));

    // Unaligned, zero, and 49-bit overflowing program VAs
    for bad_va in [0, 0x0010_0000_0180] {
        assert!(matches!(
            QmdV03_00::encode(&QmdV03_00Spec {
                prog_va: bad_va,
                ..base
            }),
            Err(HalError::UnalignedAddress {
                field: "prog_va",
                ..
            })
        ));
    }
    assert!(matches!(
        QmdV03_00::encode(&QmdV03_00Spec {
            prog_va: 1u64 << 49,
            ..base
        }),
        Err(HalError::AddressOverflow {
            field: "prog_va",
            max_bits: 49,
            ..
        })
    ));

    // Grid and block validation
    for zero_grid in [[0, 1, 1], [1, 0, 1], [1, 1, 0]] {
        assert!(matches!(
            QmdV03_00::encode(&QmdV03_00Spec {
                grid: zero_grid,
                ..base
            }),
            Err(HalError::ZeroDimension { field: "grid" })
        ));
    }
    assert!(matches!(
        QmdV03_00::encode(&QmdV03_00Spec {
            grid: [1, 65_536, 1],
            ..base
        }),
        Err(HalError::GridExceedsLimit { axis: "y", .. })
    ));
    for bad_block in [[0, 1, 1], [1, 0, 1], [1, 1, 0]] {
        assert!(matches!(
            QmdV03_00::encode(&QmdV03_00Spec {
                block: bad_block,
                ..base
            }),
            Err(HalError::ZeroDimension { field: "block" })
        ));
    }
    assert!(matches!(
        QmdV03_00::encode(&QmdV03_00Spec {
            block: [512, 4, 1],
            ..base
        }),
        Err(HalError::BlockExceedsLimit {
            threads_per_cta: 2048,
            max_threads: 1024,
            ..
        })
    ));
    assert!(matches!(
        QmdV03_00::encode(&QmdV03_00Spec {
            block: [1, 1, 65],
            ..base
        }),
        Err(HalError::BlockExceedsLimit { .. })
    ));

    // Shared memory and register ceilings
    assert!(matches!(
        QmdV03_00::encode(&QmdV03_00Spec {
            shared_mem_bytes: 100 * 1024 + 1,
            ..base
        }),
        Err(HalError::SharedMemoryExceedsLimit { .. })
    ));
    assert!(matches!(
        QmdV03_00::encode(&QmdV03_00Spec {
            register_count: 256,
            ..base
        }),
        Err(HalError::RegisterCountExceedsLimit { .. })
    ));

    // Constant buffer VA/size errors
    let mut bad_cb = [None; 8];
    bad_cb[2] = Some(ConstantBufferDesc {
        gpu_va: 0x0010_0000_0080,
        size_bytes: 256,
        invalidate: true,
    });
    assert!(matches!(
        QmdV03_00::encode(&QmdV03_00Spec {
            constant_buffers: bad_cb,
            ..base
        }),
        Err(HalError::UnalignedAddress {
            field: "constant_buffer.gpu_va",
            ..
        })
    ));
    bad_cb[2] = Some(ConstantBufferDesc {
        gpu_va: 0x0010_0000_0100,
        size_bytes: 24,
        invalidate: false,
    });
    assert!(matches!(
        QmdV03_00::encode(&QmdV03_00Spec {
            constant_buffers: bad_cb,
            ..base
        }),
        Err(HalError::InvalidConstantBufferSize { bank: 2, .. })
    ));

    // Release0 40-bit VA overflow & alignment
    assert!(matches!(
        QmdV03_00::encode(&QmdV03_00Spec {
            release0: Some(QmdRelease0 {
                address: 1u64 << 40,
                payload: 1,
                structure_size: SemaphoreSize::OneWord,
                membar: ReleaseMembar::FeSysmembar,
            }),
            ..base
        }),
        Err(HalError::AddressOverflow {
            field: "release0.address",
            max_bits: 40,
            ..
        })
    ));
    assert!(matches!(
        QmdV03_00::encode(&QmdV03_00Spec {
            release0: Some(QmdRelease0 {
                address: 0x0010_0000_0004,
                payload: 1,
                structure_size: SemaphoreSize::FourWords,
                membar: ReleaseMembar::FeNone,
            }),
            ..base
        }),
        Err(HalError::UnalignedAddress {
            field: "release0.address",
            align: 16,
            ..
        })
    ));

    // Dependent QMD alignment & 40-bit overflow
    assert!(matches!(
        QmdV03_00::encode(&QmdV03_00Spec {
            dependent_qmd: Some(QmdDependent {
                next_qmd_va: 0x0010_0000_0010,
                action: DependentQmdAction::Schedule,
                prefetch: false,
            }),
            ..base
        }),
        Err(HalError::UnalignedAddress {
            field: "dependent_qmd.next_qmd_va",
            align: 256,
            ..
        })
    ));
}

#[test]
fn compute_pushbuf_dma_copy_and_gpfifo_round_trip() {
    // 1. 0xC9C0 Ada compute launch sequence round-trip
    let mut pb = FixedPushbuf::<32>::new();
    let words = pb
        .build(|w| {
            w.set_object(SUBCH_COMPUTE, 0xC9C0)?;
            w.set_shader_local_memory_window(SUBCH_COMPUTE, 0x7293_0000_0000)?;
            w.set_shader_shared_memory_window(SUBCH_COMPUTE, 0x7294_0000_0000)?;
            w.launch_qmd(SUBCH_COMPUTE, GpuArch::AdaSm89, 0x0020_1000_0100, true)?;
            w.send_signaling_pcas2_b(SUBCH_COMPUTE, Pcas2Action::PrefetchSchedule)?;
            w.compute_semaphore_release(SUBCH_COMPUTE, 0x0020_2000_0040, 0x42, false)
        })
        .unwrap();

    let mut dec = PushbufDecoder::new(words);
    let p0 = dec.next_packet().unwrap().unwrap();
    assert_eq!(
        (p0.subchannel, p0.method, p0.data),
        (SUBCH_COMPUTE, method::SET_OBJECT, &[0xC9C0u32][..])
    );

    let p1 = dec.next_packet().unwrap().unwrap();
    assert_eq!(p1.method, method::compute::SET_SHADER_LOCAL_MEMORY_WINDOW_A);
    assert_eq!(p1.data, &[0x7293u32, 0]);

    let p2 = dec.next_packet().unwrap().unwrap();
    assert_eq!(
        p2.method,
        method::compute::SET_SHADER_SHARED_MEMORY_WINDOW_A
    );
    assert_eq!(p2.data, &[0x7294u32, 0]);

    let p3 = dec.next_packet().unwrap().unwrap();
    assert_eq!(p3.method, method::compute::INVALIDATE_SHADER_CACHES_NO_WFI);
    assert_eq!(p3.data, &[0x1011u32]);

    let p4 = dec.next_packet().unwrap().unwrap();
    assert_eq!(p4.method, method::compute::SEND_PCAS_A);
    assert_eq!(p4.data, &[(0x0020_1000_0100u64 >> 8) as u32]);

    let p5 = dec.next_packet().unwrap().unwrap();
    assert_eq!(p5.method, method::compute::SEND_SIGNALING_PCAS2_B);
    assert_eq!(p5.data, &[Pcas2Action::InvalidateCopySchedule as u32]);

    let p6 = dec.next_packet().unwrap().unwrap();
    assert_eq!(p6.method, method::compute::SEND_SIGNALING_PCAS2_B);
    assert_eq!(p6.data, &[Pcas2Action::PrefetchSchedule as u32]);

    let p7 = dec.next_packet().unwrap().unwrap();
    assert_eq!(p7.method, method::compute::SEMAPHORE_A);
    assert_eq!(
        p7.data,
        &[
            0x0020u32,
            0x2000_0040u32,
            0x42u32,
            method::compute::SEMAPHORE_D_ONE_WORD
        ]
    );
    assert!(dec.next_packet().is_none());

    // 2. 0xC7B5 Ampere/Ada DMA copy engine linear + 2D stream round-trip
    let mut dma_pb = FixedPushbuf::<40>::new();
    let dma_words = dma_pb
        .build(|w| {
            w.set_object(SUBCH_DMA_COPY, 0xC7B5)?;
            w.dma_copy(
                SUBCH_DMA_COPY,
                &DmaCopyDesc {
                    src_va: 0x0001_0000_1000_0000,
                    dst_va: 0x0001_0000_2000_0000,
                    len_bytes: 0x8000,
                    semaphore: Some(DmaSemaphoreRelease {
                        gpu_va: 0x0010_0000_0080,
                        payload: 19,
                    }),
                },
            )?;
            w.dma_copy_2d(
                SUBCH_DMA_COPY,
                &DmaCopy2dDesc {
                    src_va: 0x0010_3000_0000,
                    src_pitch: 4096,
                    dst_va: 0x0010_4000_0000,
                    dst_pitch: 7680,
                    line_length_in: 3840,
                    line_count: 1080,
                    semaphore: None,
                },
            )
        })
        .unwrap();

    let mut ddec = PushbufDecoder::new(dma_words);
    let dp0 = ddec.next_packet().unwrap().unwrap();
    assert_eq!(
        (dp0.subchannel, dp0.data),
        (SUBCH_DMA_COPY, &[0xC7B5u32][..])
    );
    let dp1 = ddec.next_packet().unwrap().unwrap();
    assert_eq!(dp1.method, method::dma::OFFSET_IN_UPPER);
    assert_eq!(
        dp1.data,
        &[0x0001_0000, 0x1000_0000, 0x0001_0000, 0x2000_0000]
    );
    let dp2 = ddec.next_packet().unwrap().unwrap();
    assert_eq!(
        (dp2.method, dp2.data),
        (method::dma::LINE_LENGTH_IN, &[0x8000u32][..])
    );
    let dp3 = ddec.next_packet().unwrap().unwrap();
    assert_eq!(dp3.method, method::dma::LAUNCH_DMA);
    assert_eq!(
        dp3.data,
        &[method::dma::LAUNCH_DMA_TRANSFER_NON_PIPELINED
            | method::dma::LAUNCH_DMA_FLUSH_ENABLE
            | method::dma::LAUNCH_DMA_SRC_MEMORY_LAYOUT_PITCH
            | method::dma::LAUNCH_DMA_DST_MEMORY_LAYOUT_PITCH]
    );
    let dp4 = ddec.next_packet().unwrap().unwrap();
    assert_eq!(dp4.method, method::dma::SET_SEMAPHORE_A);
    assert_eq!(dp4.data, &[0x0010u32, 0x80, 19]);
    let dp5 = ddec.next_packet().unwrap().unwrap();
    assert_eq!(dp5.method, method::dma::LAUNCH_DMA);
    assert_eq!(
        dp5.data,
        &[method::dma::LAUNCH_DMA_FLUSH_ENABLE
            | method::dma::LAUNCH_DMA_SEMAPHORE_RELEASE_ONE_WORD]
    );
    let dp6 = ddec.next_packet().unwrap().unwrap();
    assert_eq!(dp6.method, method::dma::OFFSET_IN_UPPER);
    assert_eq!(
        dp6.data,
        &[
            0x0010,
            0x3000_0000,
            0x0010,
            0x4000_0000,
            4096,
            7680,
            3840,
            1080
        ]
    );
    let dp7 = ddec.next_packet().unwrap().unwrap();
    assert_eq!(dp7.method, method::dma::LAUNCH_DMA);
    assert_ne!(dp7.data[0] & method::dma::LAUNCH_DMA_MULTI_LINE_ENABLE, 0);
    assert!(ddec.next_packet().is_none());

    // 3. 0xC56F / 0xC46F GPFIFO entry encoding & decoding round-trip
    let flags = GpfifoEntryFlags {
        fetch_conditional: true,
        subroutine: true,
        sync_wait: true,
    };
    let entry = encode_gpfifo_entry(0x0099_1234_5678, words.len() as u32, flags).unwrap();
    let decoded = decode_gpfifo_entry(entry).unwrap();
    assert_eq!(decoded.cmd_va, 0x0099_1234_5678);
    assert_eq!(decoded.len_dwords, words.len() as u32);
    assert_eq!(decoded.flags, flags);

    // 4. Fail-closed checks on pushbuf overflow, invalid DMA overlap/length, bad GPFIFO VA
    let mut small = [0u32; 4];
    let mut tiny = PushbufBuilder::new(&mut small);
    assert!(matches!(
        tiny.dma_copy(
            SUBCH_DMA_COPY,
            &DmaCopyDesc {
                src_va: 0x10_0000,
                dst_va: 0x20_0000,
                len_bytes: 256,
                semaphore: None,
            }
        ),
        Err(HalError::PushbufOverflow { .. })
    ));

    let mut scratch = [0u32; 32];
    let mut w = PushbufBuilder::new(&mut scratch);
    assert!(matches!(
        w.dma_copy(
            SUBCH_DMA_COPY,
            &DmaCopyDesc {
                src_va: 0x10_0000,
                dst_va: 0x10_0800,
                len_bytes: 4096,
                semaphore: None,
            }
        ),
        Err(HalError::InvalidDmaRange { .. })
    ));
    assert!(matches!(
        w.dma_copy_2d(
            SUBCH_DMA_COPY,
            &DmaCopy2dDesc {
                src_va: 0x10_0000,
                src_pitch: 128,
                dst_va: 0x20_0000,
                dst_pitch: 256,
                line_length_in: 256,
                line_count: 2,
                semaphore: None,
            }
        ),
        Err(HalError::InvalidDmaRange { .. })
    ));
    assert!(matches!(
        encode_gpfifo_entry(1u64 << 40, 8, GpfifoEntryFlags::default()),
        Err(HalError::AddressOverflow { max_bits: 40, .. })
    ));
    assert!(matches!(
        encode_gpfifo_entry(0x10_0002, 8, GpfifoEntryFlags::default()),
        Err(HalError::UnalignedAddress { align: 4, .. })
    ));

    // Built-in self-check passes cleanly and confirms both sm_86 and sm_89 paths
    let report = self_check().expect("built-in multi-arch HAL self-check must pass");
    assert!(report.ok);
    assert_eq!(report.sm86_sass_version, 0x86);
    assert_eq!(report.sm89_sass_version, 0x89);
}
