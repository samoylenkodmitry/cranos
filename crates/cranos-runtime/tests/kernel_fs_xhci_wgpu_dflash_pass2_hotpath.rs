use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::compositor::{
    PixelRect, SWAPCHAIN_SLOTS, SurfaceCompositePlan, SurfaceContentDirty, SurfaceDamageTracker,
    SurfaceLayerInput,
};
use cranos_runtime::fs_hotpath::EXT4_EXT_MAGIC;
use cranos_runtime::kernel_fs_xhci_wgpu_dflash_pass2_hotpath::{
    DFLASH_MAX_LAYERS, DFLASH_MAX_PATCH_COPIES, DFLASH_TARGET_TAPS, Dflash2GraphTelemetry,
    DflashOffsetList, DflashPatchBatch, Ext4NestedExtentCopy, StackOrHeapBuf,
    WgpuCompositeStatsSnapshot, XhciConfigDescriptorIter, XhciConfigHeader, XhciDeviceDescHeader,
    XhciHubDescriptor, XhciInlineVec, append_wgpu_host_status_json_into,
    dflash2_pick_drafter_index, dflash2_validate_target_layers, ext4_inode_table_offsets,
    ext4_nested_leaf_extent, ext4_parse_bgdt_inode_table_blk, ext4_should_skip_binary_sample,
    ntfs_checked_mft_record_offset, ntfs_checked_run_disk_offset, ntfs_dedup_find_slot,
    ntfs_resident_slice_bounds, parse_usb_config_header, parse_usb_device_descriptor,
    parse_usb_hub_descriptor, wgpu_host_lookup_window_slot, wgpu_host_plan_slot_zero_alloc,
    write_wgpu_host_status_json_into,
};

struct CountingAlloc;

thread_local! {
    static TLS_COUNTING: Cell<bool> = const { Cell::new(false) };
    static TLS_ALLOCS: Cell<usize> = const { Cell::new(0) };
    static TLS_REALLOCS: Cell<usize> = const { Cell::new(0) };
    static TLS_BYTES: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static ALLOC: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = TLS_COUNTING.try_with(|c| {
            if c.get() {
                let _ = TLS_ALLOCS.try_with(|n| n.set(n.get().saturating_add(1)));
                let _ = TLS_BYTES.try_with(|b| b.set(b.get().saturating_add(layout.size())));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = TLS_COUNTING.try_with(|c| {
            if c.get() {
                let _ = TLS_REALLOCS.try_with(|n| n.set(n.get().saturating_add(1)));
                let _ = TLS_BYTES.try_with(|b| b.set(b.get().saturating_add(new_size)));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let _ = TLS_COUNTING.try_with(|c| {
            if c.get() {
                let _ = TLS_ALLOCS.try_with(|n| n.set(n.get().saturating_add(1)));
                let _ = TLS_BYTES.try_with(|b| b.set(b.get().saturating_add(layout.size())));
            }
        });
        unsafe { System.alloc_zeroed(layout) }
    }
}

struct AllocGuard;

impl Drop for AllocGuard {
    fn drop(&mut self) {
        let _ = TLS_COUNTING.try_with(|c| c.set(false));
    }
}

fn measure_allocs<F: FnOnce() -> R, R>(f: F) -> (R, (usize, usize, usize)) {
    TLS_ALLOCS.with(|n| n.set(0));
    TLS_REALLOCS.with(|n| n.set(0));
    TLS_BYTES.with(|b| b.set(0));
    TLS_COUNTING.with(|c| c.set(true));
    let _guard = AllocGuard;
    let res = f();
    TLS_COUNTING.with(|c| c.set(false));
    let counts = (
        TLS_ALLOCS.with(Cell::get),
        TLS_REALLOCS.with(Cell::get),
        TLS_BYTES.with(Cell::get),
    );
    (res, counts)
}

fn fnv_mix(mut h: u64, bytes: &[u8]) -> u64 {
    let (chunks, rem) = bytes.as_chunks::<8>();
    for chunk in chunks {
        h = h.rotate_left(5) ^ u64::from_le_bytes(*chunk);
        h = h.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
    for &b in rem {
        h = h.rotate_left(5) ^ u64::from(b);
        h = h.wrapping_mul(0x9E37_79B9_7F4A_7C15);
    }
    h
}

fn make_nested_ext4_node(entries: &[(u32, u16, u64)]) -> [u8; 60] {
    let mut node = [0u8; 60];
    node[0..2].copy_from_slice(&EXT4_EXT_MAGIC.to_le_bytes());
    node[2..4].copy_from_slice(&(entries.len() as u16).to_le_bytes());
    node[4..6].copy_from_slice(&4u16.to_le_bytes());
    node[6..8].copy_from_slice(&0u16.to_le_bytes());
    for (i, &(ee_block, raw_len, phys_blk)) in entries.iter().take(4).enumerate() {
        let off = 12 + i * 12;
        node[off..off + 4].copy_from_slice(&ee_block.to_le_bytes());
        node[off + 4..off + 6].copy_from_slice(&raw_len.to_le_bytes());
        node[off + 6..off + 8].copy_from_slice(&((phys_blk >> 32) as u16).to_le_bytes());
        node[off + 8..off + 12].copy_from_slice(&(phys_blk as u32).to_le_bytes());
    }
    node
}

fn make_usb_cfg_bytes() -> [u8; 43] {
    let mut cfg = [0u8; 43];
    // Config desc (9B)
    cfg[0] = 9;
    cfg[1] = 2;
    cfg[2..4].copy_from_slice(&43u16.to_le_bytes());
    cfg[5] = 1;
    // Interface 0: Boot Keyboard HID (9B)
    cfg[9] = 9;
    cfg[10] = 4;
    cfg[11] = 0;
    cfg[12] = 0;
    cfg[14] = 3;
    cfg[15] = 1;
    cfg[16] = 1;
    // HID desc (9B)
    cfg[18] = 9;
    cfg[19] = 0x21;
    cfg[24] = 0x22;
    cfg[25..27].copy_from_slice(&63u16.to_le_bytes());
    // Interrupt IN EP 0x81 (7B)
    cfg[27] = 7;
    cfg[28] = 5;
    cfg[29] = 0x81;
    cfg[30] = 3;
    cfg[31..33].copy_from_slice(&8u16.to_le_bytes());
    cfg[33] = 10;
    // Interface 1: Boot Mouse HID (9B)
    cfg[34] = 9;
    cfg[35] = 4;
    cfg[36] = 1;
    cfg[37] = 0;
    cfg[39] = 3;
    cfg[40] = 1;
    cfg[41] = 2;
    cfg
}

fn build_multiwindow_tracker() -> SurfaceDamageTracker {
    let mut tracker = SurfaceDamageTracker::new(1920, 1080);
    let layers = [
        SurfaceLayerInput {
            id: 10,
            dst_x: 100,
            dst_y: 80,
            width: 800,
            height: 600,
            transparent: false,
            content_dirty: SurfaceContentDirty::Full,
        },
        SurfaceLayerInput {
            id: 20,
            dst_x: 500,
            dst_y: 200,
            width: 640,
            height: 480,
            transparent: true,
            content_dirty: SurfaceContentDirty::Rect(PixelRect::new(16, 16, 128, 96)),
        },
        SurfaceLayerInput {
            id: 30,
            dst_x: 1200,
            dst_y: 120,
            width: 500,
            height: 400,
            transparent: false,
            content_dirty: SurfaceContentDirty::Clean,
        },
    ];
    let _ = tracker.sync_surfaces(&layers);
    tracker
}

#[test]
fn parity_prefix_preservation_and_overwrite_all_helpers() {
    // 1. StackOrHeapBuf inline & heap crossover
    let mut sb = StackOrHeapBuf::<64>::new(32);
    assert!(sb.is_inline());
    assert_eq!(sb.len(), 32);
    assert!(!sb.is_empty());
    sb.as_mut_slice()[0] = 0xAB;
    sb.as_mut_slice()[31] = 0xCD;
    sb.resize_zeroed(48);
    assert!(sb.is_inline());
    assert_eq!(sb.as_slice()[0], 0xAB);
    assert_eq!(sb.as_slice()[31], 0xCD);
    assert_eq!(sb.as_slice()[47], 0);
    sb.resize_zeroed(96);
    assert!(!sb.is_inline());
    assert_eq!(sb.len(), 96);
    assert_eq!(sb.as_slice()[0], 0xAB);
    assert_eq!(sb.as_slice()[31], 0xCD);
    assert_eq!(sb.as_slice()[95], 0);

    let empty_buf = StackOrHeapBuf::<64>::new(0);
    assert!(empty_buf.is_empty());
    assert!(empty_buf.is_inline());

    // 2. ext4 Pass-2 helpers
    assert_eq!(
        ext4_inode_table_offsets(2, 8192, 4096, 64, 256),
        Some((4096, 256))
    );
    assert_eq!(
        ext4_inode_table_offsets(8193, 8192, 1024, 32, 128),
        Some((2048 + 32, 0))
    );
    let mut bgdt = [0u8; 64];
    bgdt[8..12].copy_from_slice(&0x0000_1234u32.to_le_bytes());
    bgdt[40..44].copy_from_slice(&0x0000_0005u32.to_le_bytes());
    assert_eq!(
        ext4_parse_bgdt_inode_table_blk(&bgdt, false, 32),
        Some(0x1234)
    );
    assert_eq!(
        ext4_parse_bgdt_inode_table_blk(&bgdt, true, 64),
        Some(0x0000_0005_0000_1234)
    );

    let node = make_nested_ext4_node(&[(0, 2, 100), (2, 40_000, 200), (3, 1, 300)]);
    assert_eq!(
        ext4_nested_leaf_extent(&node, 0, 4096, 6000),
        Ok(Some(Ext4NestedExtentCopy {
            phys_byte_off: 100 * 4096,
            dst_start: 0,
            copy_len: 6000,
        }))
    );
    // Unwritten (> 32768) returns Ok(None)
    assert_eq!(ext4_nested_leaf_extent(&node, 1, 4096, 16_384), Ok(None));
    // Past total returns Ok(None)
    assert_eq!(ext4_nested_leaf_extent(&node, 2, 4096, 8192), Ok(None));
    assert_eq!(
        ext4_nested_leaf_extent(&node, 2, 4096, 16_384),
        Ok(Some(Ext4NestedExtentCopy {
            phys_byte_off: 300 * 4096,
            dst_start: 3 * 4096,
            copy_len: 4096,
        }))
    );

    assert!(!ext4_should_skip_binary_sample(b"plain utf-8 config\n"));
    let mut nul_511 = [b'a'; 600];
    nul_511[511] = 0;
    assert!(ext4_should_skip_binary_sample(&nul_511));
    let mut nul_512 = [b'a'; 600];
    nul_512[512] = 0;
    assert!(!ext4_should_skip_binary_sample(&nul_512));

    // 3. NTFS Pass-2 helpers
    assert_eq!(ntfs_checked_mft_record_offset(5, 1024), Some(5120));
    assert_eq!(
        ntfs_checked_run_disk_offset(1_048_576, 100, 4096, 512),
        Some(1_048_576 + 100 * 4096 + 512)
    );
    assert_eq!(ntfs_resident_slice_bounds(120, 20, 50), (20, 70));
    assert_eq!(ntfs_resident_slice_bounds(120, 200, 50), (120, 120));
    let keys = [(10u64, 2u8), (20, 1), (30, 3)];
    assert_eq!(ntfs_dedup_find_slot(&keys, 20), Some(1));
    assert_eq!(ntfs_dedup_find_slot(&keys, 99), None);

    // 4. xHCI Pass-2 helpers
    let mut dev_desc = [0u8; 18];
    dev_desc[0] = 18;
    dev_desc[1] = 1;
    dev_desc[2..4].copy_from_slice(&0x0200u16.to_le_bytes());
    dev_desc[4] = 0xEF;
    dev_desc[5] = 0x02;
    dev_desc[6] = 0x01;
    dev_desc[8..10].copy_from_slice(&0x2833u16.to_le_bytes());
    dev_desc[10..12].copy_from_slice(&0x0186u16.to_le_bytes());
    dev_desc[16] = 3;
    assert_eq!(
        parse_usb_device_descriptor(&dev_desc),
        Some(XhciDeviceDescHeader {
            bcd_usb: 0x0200,
            dev_class: 0xEF,
            dev_subclass: 0x02,
            dev_proto: 0x01,
            vendor: 0x2833,
            product: 0x0186,
            serial_str_idx: 3,
        })
    );

    let cfg = make_usb_cfg_bytes();
    assert_eq!(
        parse_usb_config_header(&cfg[..9], 4096),
        Some(XhciConfigHeader {
            raw_total_len: 43,
            fetch_len: 43,
            cfg_val: 1,
        })
    );
    let dtypes: Vec<u8> = XhciConfigDescriptorIter::new(&cfg)
        .map(|d| d.dtype)
        .collect();
    assert_eq!(dtypes, vec![2, 4, 0x21, 5, 4]);

    let hub_usb2 = [9u8, 0x29, 4, 0x40, 0x00, 50, 0, 0, 0];
    assert_eq!(
        parse_usb_hub_descriptor(&hub_usb2, 3),
        Some(XhciHubDescriptor {
            num_ports: 4,
            ttt: 2,
            pwr_on_us: 100_000,
        })
    );
    let hub_usb3 = [12u8, 0x2A, 20, 0x60, 0x00, 5, 0, 0, 0, 0, 0, 0];
    assert_eq!(
        parse_usb_hub_descriptor(&hub_usb3, 4),
        Some(XhciHubDescriptor {
            num_ports: 15,
            ttt: 0,
            pwr_on_us: 20_000,
        })
    );

    let mut ivec = XhciInlineVec::<String, 4>::new();
    assert!(ivec.is_empty());
    assert!(ivec.push(String::from("a")).is_ok());
    assert!(ivec.push(String::from("b")).is_ok());
    assert!(ivec.push(String::from("c")).is_ok());
    ivec.retain(|s| s != "b");
    assert_eq!(ivec.len(), 2);
    let collected: Vec<String> = ivec.into_iter().collect();
    assert_eq!(collected, vec!["a", "c"]);

    // 5. wgpu_host Pass-2 helpers + prefix preservation vs overwrite
    let tracker = build_multiwindow_tracker();
    let expected_plan = tracker.plan_slot(0, true).expect("plan_slot");
    let mut reused_plan = SurfaceCompositePlan::default();
    assert!(wgpu_host_plan_slot_zero_alloc(
        &tracker,
        0,
        true,
        &mut reused_plan
    ));
    assert_eq!(reused_plan, expected_plan);
    assert_eq!(wgpu_host_lookup_window_slot(&[10, 20, 30], 20), Some(1));
    assert_eq!(wgpu_host_lookup_window_slot(&[10, 20, 30], 25), None);

    let stats_some = WgpuCompositeStatsSnapshot {
        gpu_composites: 120,
        cpu_composites: 3,
        layers_composited: 360,
        damaged_px: 1_048_576,
        zero_damage_skips: 42,
        last_damage: Some(PixelRect::new(10, 20, 300, 200)),
    };
    let want_stats = "{\"gpu_composites\":120,\"cpu_composites\":3,\"layers_composited\":360,\"damaged_px\":1048576,\"zero_damage_skips\":42,\"last_damage\":{\"x\":10,\"y\":20,\"w\":300,\"h\":200}}";
    let mut buf = String::from("PREFIX:");
    stats_some.append_json_into(&mut buf);
    assert_eq!(buf, format!("PREFIX:{want_stats}"));
    stats_some.write_json_into(&mut buf);
    assert_eq!(buf, want_stats);

    let want_env = format!("{{\"gpu_active\":true,\"windows\":3,\"stats\":{want_stats}}}");
    buf.clear();
    buf.push_str("PREFIX:");
    append_wgpu_host_status_json_into(true, 3, &stats_some, &mut buf);
    assert_eq!(buf, format!("PREFIX:{want_env}"));
    buf.push_str("STALE");
    write_wgpu_host_status_json_into(true, 3, &stats_some, &mut buf);
    assert_eq!(buf, want_env);

    let stats_none = WgpuCompositeStatsSnapshot::default();
    write_wgpu_host_status_json_into(false, 0, &stats_none, &mut buf);
    assert_eq!(
        buf,
        "{\"gpu_active\":false,\"windows\":0,\"stats\":{\"gpu_composites\":0,\"cpu_composites\":0,\"layers_composited\":0,\"damaged_px\":0,\"zero_damage_skips\":0,\"last_damage\":null}}"
    );

    // 6. DFlash2 Pass-2 helpers + prefix preservation vs overwrite
    let mut offs = DflashOffsetList::new();
    assert!(offs.is_empty());
    assert!(offs.push(128));
    assert!(offs.push(384));
    assert_eq!(offs.as_slice(), &[128, 384]);
    offs.clear();
    assert!(offs.is_empty());

    let mut batch = DflashPatchBatch::new();
    assert!(batch.is_empty());
    assert!(batch.push(0x1000, 0x2000, 8));
    assert!(batch.push(0x1040, 0x2040, 4));
    assert_eq!(
        batch.as_slice(),
        &[(0x1000, 0x2000, 8), (0x1040, 0x2040, 4)]
    );

    assert_eq!(
        dflash2_validate_target_layers(&[1, 8, 16, 24, 31]),
        Some([1, 8, 16, 24, 31])
    );
    assert_eq!(
        dflash2_pick_drafter_index(["other.gguf", "Qwen4-35B-DFlash2-Q8_0.gguf"].into_iter()),
        Some(1)
    );
    assert_eq!(
        dflash2_pick_drafter_index(["fallback-draft.gguf", "second.gguf"].into_iter()),
        Some(0)
    );
    assert_eq!(dflash2_pick_drafter_index(core::iter::empty()), None);

    let telem = Dflash2GraphTelemetry {
        inject_ns: 950_000,
        draft_ns: 4_200_000,
        draft_calls: 64,
        kv_len: 512,
        win_cap: 2048,
        vram_mib: 448,
        is_q4: false,
    };
    let want_telem = "{\"inject_ns\":950000,\"draft_ns\":4200000,\"draft_calls\":64,\"kv_len\":512,\"win_cap\":2048,\"vram_mib\":448,\"quant\":\"Q8_0\"}";
    buf.clear();
    buf.push_str("PREFIX:");
    telem.append_json_into(&mut buf);
    assert_eq!(buf, format!("PREFIX:{want_telem}"));
    buf.push_str("STALE");
    telem.write_json_into(&mut buf);
    assert_eq!(buf, want_telem);
}

#[test]
fn adversarial_probes_fail_closed_pass2_helpers() {
    let mut denied = 0usize;

    // 1. ext4 offset & nested extent fail-closed probes (160 probes)
    for i in 0u32..160 {
        if i < 40 {
            let res = match i % 5 {
                0 => ext4_inode_table_offsets(0, 8192, 4096, 64, 256),
                1 => ext4_inode_table_offsets(2, 0, 4096, 64, 256),
                2 => ext4_inode_table_offsets(2, 8192, 0, 64, 256),
                3 => ext4_inode_table_offsets(2, 8192, 4096, 16, 256),
                _ => ext4_inode_table_offsets(2, 8192, 4096, 64, 0),
            };
            assert!(res.is_none());
        } else if i < 80 {
            let short = [0u8; 40];
            let res = if i % 2 == 0 {
                ext4_parse_bgdt_inode_table_blk(&short[..11], false, 32)
            } else {
                ext4_parse_bgdt_inode_table_blk(&short, true, 64)
            };
            assert!(res.is_none());
        } else {
            let mut bad = make_nested_ext4_node(&[(0, 1, 10)]);
            let res = match i % 4 {
                0 => ext4_nested_leaf_extent(&bad[..11], 0, 4096, 4096),
                1 => {
                    bad[0] ^= 0xFF;
                    ext4_nested_leaf_extent(&bad, 0, 4096, 4096)
                }
                2 => {
                    bad[6..8].copy_from_slice(&1u16.to_le_bytes());
                    ext4_nested_leaf_extent(&bad, 0, 4096, 4096)
                }
                _ => {
                    let over = make_nested_ext4_node(&[(u32::MAX, 1, u64::MAX >> 16)]);
                    ext4_nested_leaf_extent(&over, 0, u64::MAX / 2, 4096)
                }
            };
            assert!(res.is_err());
        }
        denied += 1;
    }

    // 2. NTFS checked offset fail-closed probes (140 probes)
    for i in 0u64..140 {
        if i < 70 {
            let res = match i % 5 {
                0 => ntfs_checked_mft_record_offset(i, 256),
                1 => ntfs_checked_mft_record_offset(i, 1500),
                2 => ntfs_checked_mft_record_offset(i, 131_072),
                3 => ntfs_checked_mft_record_offset(u64::MAX, 1024),
                _ => ntfs_checked_mft_record_offset(u64::MAX / 512 + 1, 1024),
            };
            assert!(res.is_none());
        } else {
            let res = match i % 4 {
                0 => ntfs_checked_run_disk_offset(0, 10, 256, 0),
                1 => ntfs_checked_run_disk_offset(0, 10, 3000, 0),
                2 => ntfs_checked_run_disk_offset(0, u64::MAX, 4096, 0),
                _ => ntfs_checked_run_disk_offset(u64::MAX - 10, 1, 4096, 0),
            };
            assert!(res.is_none());
        }
        denied += 1;
    }

    // 3. xHCI USB descriptor & iterator malformed probes (200 probes)
    for i in 0usize..200 {
        if i < 60 {
            let mut bad = [0u8; 18];
            match i % 3 {
                0 => assert!(parse_usb_device_descriptor(&bad[..13]).is_none()),
                1 => {
                    bad[0] = 10;
                    bad[1] = 1;
                    assert!(parse_usb_device_descriptor(&bad).is_none());
                }
                _ => {
                    bad[0] = 18;
                    bad[1] = 2;
                    assert!(parse_usb_device_descriptor(&bad).is_none());
                }
            }
        } else if i < 120 {
            let mut bad = [0u8; 9];
            match i % 3 {
                0 => assert!(parse_usb_config_header(&bad[..8], 4096).is_none()),
                1 => {
                    bad[2..4].copy_from_slice(&8u16.to_le_bytes());
                    assert!(parse_usb_config_header(&bad, 4096).is_none());
                }
                _ => {
                    bad[2..4].copy_from_slice(&32u16.to_le_bytes());
                    assert!(parse_usb_config_header(&bad, 4).is_none());
                }
            }
        } else if i < 160 {
            let mut bad = [9u8, 0x29, 4, 0, 0, 50, 0, 0, 0];
            match i % 4 {
                0 => assert!(parse_usb_hub_descriptor(&bad[..6], 3).is_none()),
                1 => {
                    bad[0] = 6;
                    assert!(parse_usb_hub_descriptor(&bad, 3).is_none());
                }
                2 => {
                    bad[1] = 0x28;
                    assert!(parse_usb_hub_descriptor(&bad, 3).is_none());
                }
                _ => {
                    bad[2] = 0;
                    assert!(parse_usb_hub_descriptor(&bad, 3).is_none());
                }
            }
        } else {
            // Malformed config sub-descriptors must terminate cleanly with zero panics / infinite loops.
            let bad_cfg: [u8; 6] = match i % 3 {
                0 => [0, 4, 0, 0, 0, 0],  // len == 0
                1 => [1, 4, 0, 0, 0, 0],  // len == 1 (< 2)
                _ => [20, 4, 0, 0, 0, 0], // len > remaining
            };
            assert_eq!(XhciConfigDescriptorIter::new(&bad_cfg).count(), 0);
        }
        denied += 1;
    }

    // 4. Inline container capacity & DFlash2 tap validation probes (160 probes)
    let mut ivec = XhciInlineVec::<u32, 4>::new();
    for v in 0..4 {
        assert!(ivec.push(v).is_ok());
    }
    for v in 0..40u32 {
        assert_eq!(ivec.push(100 + v), Err(100 + v));
        denied += 1;
    }

    let mut offs = DflashOffsetList::new();
    for v in 0..DFLASH_MAX_LAYERS {
        assert!(offs.push(v * 64));
    }
    for v in 0..40usize {
        assert!(!offs.push(9999 + v));
        denied += 1;
    }

    let mut batch = DflashPatchBatch::new();
    for v in 0..DFLASH_MAX_PATCH_COPIES {
        assert!(batch.push(v as u64, v as u64, 4));
    }
    for v in 0..40usize {
        assert!(!batch.push(v as u64, 0, 4));
        denied += 1;
    }

    for len in 0usize..40 {
        let slice = vec![1usize; len];
        if len == DFLASH_TARGET_TAPS {
            assert!(dflash2_validate_target_layers(&slice).is_some());
        } else {
            assert!(dflash2_validate_target_layers(&slice).is_none());
            denied += 1;
        }
    }

    // 5. wgpu_host damage planner fail-closed slot/epoch probes (160 probes)
    let mut tracker = build_multiwindow_tracker();
    let mut plan = SurfaceCompositePlan::default();
    for slot in 0..160usize {
        if slot < 80 {
            let bad_slot = SWAPCHAIN_SLOTS + slot;
            assert!(!wgpu_host_plan_slot_zero_alloc(
                &tracker, bad_slot, true, &mut plan
            ));
            assert!(plan.layers.is_empty());
        } else {
            if slot == 80 {
                assert!(wgpu_host_plan_slot_zero_alloc(&tracker, 0, true, &mut plan));
                tracker.commit_slot_rendered(0, plan.damage_epoch);
                tracker.commit_slot_presented(0);
            }
            assert!(!wgpu_host_plan_slot_zero_alloc(
                &tracker,
                slot % SWAPCHAIN_SLOTS,
                true,
                &mut plan
            ));
            assert!(plan.layers.is_empty());
        }
        denied += 1;
    }

    assert!(
        denied >= 800,
        "expected >= 800 adversarial probes, got {denied}"
    );
}

#[test]
fn zero_alloc_steady_state_canary() {
    let ext_node = make_nested_ext4_node(&[(0, 1, 50), (1, 1, 51)]);
    let bgdt = {
        let mut b = [0u8; 64];
        b[8..12].copy_from_slice(&0x100u32.to_le_bytes());
        b[40..44].copy_from_slice(&0x1u32.to_le_bytes());
        b
    };
    let usb_cfg = make_usb_cfg_bytes();
    let usb_dev = [
        18u8, 1, 0, 2, 0xEF, 2, 1, 64, 0x33, 0x28, 0x86, 0x01, 0, 1, 1, 2, 3, 1,
    ];
    let usb_hub = [9u8, 0x29, 4, 0x40, 0x00, 50, 0, 0, 0];
    let tracker = build_multiwindow_tracker();
    let win_ids = [10u64, 20, 30, 40, 50, 60];
    let stats = WgpuCompositeStatsSnapshot {
        gpu_composites: 120,
        cpu_composites: 0,
        layers_composited: 360,
        damaged_px: 524_288,
        zero_damage_skips: 12,
        last_damage: Some(PixelRect::new(100, 80, 800, 600)),
    };
    let telem = Dflash2GraphTelemetry {
        inject_ns: 800_000,
        draft_ns: 3_500_000,
        draft_calls: 128,
        kv_len: 1024,
        win_cap: 2048,
        vram_mib: 448,
        is_q4: true,
    };
    let drafter_names = ["other.gguf", "Qwen4-35B-A3B-DFlash2-Q8_0.gguf"];

    // Pre-warm reusable scratch buffers once.
    let mut plan_scratch = SurfaceCompositePlan {
        layers: Vec::with_capacity(8),
        ..SurfaceCompositePlan::default()
    };
    let mut json_buf = String::with_capacity(512);
    let mut patch_batch = DflashPatchBatch::new();
    let mut off_list = DflashOffsetList::new();
    let mut mft_buf = StackOrHeapBuf::<1024>::new(1024);
    let mut blk_buf = StackOrHeapBuf::<4096>::new(4096);

    let (checksum, allocs) = measure_allocs(|| {
        let mut chk = 0x517C_C1B7_2722_0A95u64;
        for i in 0usize..1_500 {
            // ext4
            let (d_off, t_off) =
                ext4_inode_table_offsets(2 + (i as u32 & 127), 8192, 4096, 64, 256).expect("off");
            let tb = ext4_parse_bgdt_inode_table_blk(&bgdt, true, 64).expect("bgdt");
            let ext = ext4_nested_leaf_extent(&ext_node, i & 1, 4096, 8192)
                .expect("ok")
                .expect("some");
            blk_buf.as_mut_slice()[0] = (i & 0xFF) as u8;
            let bin = ext4_should_skip_binary_sample(blk_buf.as_slice());
            chk = chk.rotate_left(5) ^ (d_off ^ t_off ^ tb ^ ext.phys_byte_off ^ u64::from(bin));

            // ntfs
            let moff = ntfs_checked_mft_record_offset(5 + (i as u64 & 63), 1024).expect("moff");
            let doff = ntfs_checked_run_disk_offset(1_048_576, 100 + (i as u64 & 31), 4096, 0)
                .expect("doff");
            let (st, en) = ntfs_resident_slice_bounds(512, (i & 63) as u64, 128);
            mft_buf.as_mut_slice()[0] = (i & 0xFF) as u8;
            let slot = ntfs_dedup_find_slot(&[(5, 1), (10, 2), (20, 1)], 20).unwrap_or(0);
            chk = chk.rotate_left(5)
                ^ (moff ^ doff ^ ((st + en + slot) as u64) ^ u64::from(mft_buf.as_slice()[0]));

            // xhci
            let dd = parse_usb_device_descriptor(&usb_dev).expect("dd");
            let ch = parse_usb_config_header(&usb_cfg[..9], 4096).expect("ch");
            let hd = parse_usb_hub_descriptor(&usb_hub, 3).expect("hd");
            let mut iv = XhciInlineVec::<u16, 8>::new();
            for desc in XhciConfigDescriptorIter::new(&usb_cfg) {
                let _ = iv.push(u16::from(desc.dtype));
            }
            iv.retain(|&dt| dt != 0x21);
            chk = chk.rotate_left(5)
                ^ (u64::from(dd.vendor)
                    ^ u64::from(ch.fetch_len)
                    ^ hd.pwr_on_us
                    ^ (iv.len() as u64));

            // wgpu_host
            assert!(wgpu_host_plan_slot_zero_alloc(
                &tracker,
                i % SWAPCHAIN_SLOTS,
                true,
                &mut plan_scratch
            ));
            let widx = wgpu_host_lookup_window_slot(&win_ids, 20).unwrap_or(0);
            write_wgpu_host_status_json_into(
                true,
                plan_scratch.layers.len(),
                &stats,
                &mut json_buf,
            );
            chk = fnv_mix(
                chk.rotate_left(5) ^ plan_scratch.damaged_pixels() ^ (widx as u64),
                json_buf.as_bytes(),
            );

            // nvgpu_dflash2
            off_list.clear();
            patch_batch.clear();
            let taps = dflash2_validate_target_layers(&[1, 8, 16, 24, 31]).expect("taps");
            let picked = dflash2_pick_drafter_index(drafter_names.iter().copied()).expect("pick");
            for l in 0..5 {
                let off = 256 + l * 128 + (i & 7) * 4;
                assert!(off_list.push(off));
                assert!(patch_batch.push(0x8000_0000 + off as u64, 0x1000_0000 + off as u64, 4));
            }
            telem.write_json_into(&mut json_buf);
            chk = fnv_mix(
                chk.rotate_left(5)
                    ^ (taps[4] as u64)
                    ^ (picked as u64)
                    ^ (off_list.len() as u64)
                    ^ (patch_batch.len() as u64),
                json_buf.as_bytes(),
            );
        }
        chk
    });

    assert_ne!(checksum, 0);
    assert_eq!(
        allocs,
        (0, 0, 0),
        "expected (0, 0, 0) allocations across 15,000+ Pass-2 steady-state ops, got {allocs:?}"
    );
}

struct AbabResult {
    name: &'static str,
    iters: usize,
    median_a_ns: u128,
    median_b_ns: u128,
    allocs_a: (usize, usize, usize),
    allocs_b: (usize, usize, usize),
}

fn run_paired_abab<FA, FB>(
    name: &'static str,
    iters: usize,
    mut run_a: FA,
    mut run_b: FB,
) -> AbabResult
where
    FA: FnMut(usize) -> u64,
    FB: FnMut(usize) -> u64,
{
    let _ = black_box(run_a(0));
    let _ = black_box(run_b(0));

    let mut times_a = [0u128; 2];
    let mut times_b = [0u128; 2];
    let mut allocs_a = (0, 0, 0);
    let mut allocs_b = (0, 0, 0);

    for round in 0..2 {
        let t0 = Instant::now();
        let (ca, aa) = measure_allocs(|| {
            let mut s = 0x517C_C1B7_2722_0A95u64;
            for i in 0..iters {
                s = s.rotate_left(5) ^ black_box(run_a(i));
            }
            s
        });
        times_a[round] = t0.elapsed().as_nanos();
        allocs_a = aa;

        let t1 = Instant::now();
        let (cb, ab) = measure_allocs(|| {
            let mut s = 0x517C_C1B7_2722_0A95u64;
            for i in 0..iters {
                s = s.rotate_left(5) ^ black_box(run_b(i));
            }
            s
        });
        times_b[round] = t1.elapsed().as_nanos();
        allocs_b = ab;

        assert_eq!(
            ca, cb,
            "parity mismatch in ABAB benchmark {name} round {round}"
        );
    }

    assert!(allocs_a.0 > 0, "baseline A in {name} must allocate");
    assert_eq!(
        allocs_b,
        (0, 0, 0),
        "optimized B in {name} must perform (0, 0, 0) allocs"
    );

    AbabResult {
        name,
        iters,
        median_a_ns: (times_a[0] + times_a[1]) / 2,
        median_b_ns: (times_b[0] + times_b[1]) / 2,
        allocs_a,
        allocs_b,
    }
}

#[test]
fn paired_abab_microbenchmarks() {
    let ext_node = make_nested_ext4_node(&[(0, 1, 50), (1, 1, 51), (2, 1, 52)]);
    let usb_cfg = make_usb_cfg_bytes();
    let tracker = build_multiwindow_tracker();
    let stats = WgpuCompositeStatsSnapshot {
        gpu_composites: 120,
        cpu_composites: 3,
        layers_composited: 360,
        damaged_px: 1_048_576,
        zero_damage_skips: 42,
        last_damage: Some(PixelRect::new(100, 80, 800, 600)),
    };
    let telem = Dflash2GraphTelemetry {
        inject_ns: 950_000,
        draft_ns: 4_200_000,
        draft_calls: 64,
        kv_len: 512,
        win_cap: 2048,
        vram_mib: 448,
        is_q4: false,
    };
    let quant_str = black_box(if telem.is_q4 { "Q4_0" } else { "Q8_0" });

    let mut results = Vec::new();

    // 1. ext4 stack-inline 4 KiB extent/dir bounce buffer vs per-op heap Vec
    results.push(run_paired_abab(
        "ext4_stack_block_and_nested_extent",
        4_000,
        |i| {
            let mut depth_buf = vec![0u8; 4096];
            let s = black_box(depth_buf.as_mut_slice());
            s[0] = (i & 0xFF) as u8;
            s[4095] = ((i >> 4) & 0xFF) as u8;
            let c = ext4_nested_leaf_extent(&ext_node, i % 3, 4096, 16_384)
                .unwrap()
                .unwrap();
            let h = u64::from(s[0]) ^ (u64::from(s[4095]) << 8);
            h ^ c.phys_byte_off ^ (c.copy_len as u64)
        },
        |i| {
            let mut depth_buf = StackOrHeapBuf::<4096>::new(4096);
            let s = black_box(depth_buf.as_mut_slice());
            s[0] = (i & 0xFF) as u8;
            s[4095] = ((i >> 4) & 0xFF) as u8;
            let c = ext4_nested_leaf_extent(&ext_node, i % 3, 4096, 16_384)
                .unwrap()
                .unwrap();
            let h = u64::from(s[0]) ^ (u64::from(s[4095]) << 8);
            h ^ c.phys_byte_off ^ (c.copy_len as u64)
        },
    ));

    // 2. NTFS stack MFT (1 KiB) + INDX (4 KiB) + $LogFile (8 KiB) bounce buffers vs heap Vecs
    results.push(run_paired_abab(
        "ntfs_stack_mft_indx_and_logfile",
        3_000,
        |i| {
            let mut rec = vec![0u8; 1024];
            let mut indx = vec![0u8; 4096];
            let mut log = vec![0u8; 8192];
            let r = black_box(rec.as_mut_slice());
            let ix = black_box(indx.as_mut_slice());
            let lg = black_box(log.as_mut_slice());
            r[0] = (i & 0xFF) as u8;
            ix[0] = ((i >> 2) & 0xFF) as u8;
            lg[0] = ((i >> 4) & 0xFF) as u8;
            let moff = ntfs_checked_mft_record_offset(5 + (i as u64 & 31), 1024).unwrap();
            moff ^ u64::from(r[0]) ^ (u64::from(ix[0]) << 8) ^ (u64::from(lg[0]) << 16)
        },
        |i| {
            let mut rec = StackOrHeapBuf::<1024>::new(1024);
            let mut indx = StackOrHeapBuf::<4096>::new(4096);
            let mut log = StackOrHeapBuf::<8192>::new(8192);
            let r = black_box(rec.as_mut_slice());
            let ix = black_box(indx.as_mut_slice());
            let lg = black_box(log.as_mut_slice());
            r[0] = (i & 0xFF) as u8;
            ix[0] = ((i >> 2) & 0xFF) as u8;
            lg[0] = ((i >> 4) & 0xFF) as u8;
            let moff = ntfs_checked_mft_record_offset(5 + (i as u64 & 31), 1024).unwrap();
            moff ^ u64::from(r[0]) ^ (u64::from(ix[0]) << 8) ^ (u64::from(lg[0]) << 16)
        },
    ));

    // 3. xHCI USB config descriptor scan + inline FoundHid/PendingEp vs heap Vecs
    results.push(run_paired_abab(
        "xhci_inline_hid_scan_and_pending",
        4_000,
        |i| {
            let mut found: Vec<(u8, u16)> = Vec::new();
            let mut pending: Vec<(u8, u16)> = Vec::new();
            let mut pos = 0usize;
            while pos + 2 <= usb_cfg.len() {
                let len = usb_cfg[pos] as usize;
                let dtype = usb_cfg[pos + 1];
                if len < 2 || pos + len > usb_cfg.len() {
                    break;
                }
                found.push((dtype, (len + (i & 3)) as u16));
                pos += len;
            }
            found.retain(|&(dt, _)| dt != 0x21);
            for item in found {
                pending.push(item);
            }
            let mut h = 0u64;
            for (dt, l) in pending {
                h = h.rotate_left(5) ^ (u64::from(dt) | (u64::from(l) << 8));
            }
            h
        },
        |i| {
            let mut found = XhciInlineVec::<(u8, u16), 8>::new();
            let mut pending = XhciInlineVec::<(u8, u16), 8>::new();
            for desc in XhciConfigDescriptorIter::new(&usb_cfg) {
                let _ = found.push((desc.dtype, (desc.raw.len() + (i & 3)) as u16));
            }
            found.retain(|&(dt, _)| dt != 0x21);
            for item in found {
                let _ = pending.push(item);
            }
            let mut h = 0u64;
            for (dt, l) in pending {
                h = h.rotate_left(5) ^ (u64::from(dt) | (u64::from(l) << 8));
            }
            h
        },
    ));

    // 4. wgpu_host zero-alloc plan_slot_into + status JSON vs allocating plan_slot + format!
    let mut b_plan = SurfaceCompositePlan {
        layers: Vec::with_capacity(8),
        ..SurfaceCompositePlan::default()
    };
    let mut b_json = String::with_capacity(256);
    results.push(run_paired_abab(
        "wgpu_host_plan_slot_and_status_json",
        4_000,
        |i| {
            let slot = i % SWAPCHAIN_SLOTS;
            let plan = tracker.plan_slot(slot, true).unwrap();
            let d = stats.last_damage.unwrap();
            let json = format!(
                "{{\"gpu_active\":true,\"windows\":{},\"stats\":{{\"gpu_composites\":{},\"cpu_composites\":{},\"layers_composited\":{},\"damaged_px\":{},\"zero_damage_skips\":{},\"last_damage\":{{\"x\":{},\"y\":{},\"w\":{},\"h\":{}}}}}}}",
                plan.layers.len(),
                stats.gpu_composites,
                stats.cpu_composites,
                stats.layers_composited,
                stats.damaged_px,
                stats.zero_damage_skips,
                d.x,
                d.y,
                d.width,
                d.height,
            );
            fnv_mix(plan.damaged_pixels(), json.as_bytes())
        },
        |i| {
            let slot = i % SWAPCHAIN_SLOTS;
            assert!(wgpu_host_plan_slot_zero_alloc(&tracker, slot, true, &mut b_plan));
            write_wgpu_host_status_json_into(true, b_plan.layers.len(), &stats, &mut b_json);
            fnv_mix(b_plan.damaged_pixels(), b_json.as_bytes())
        },
    ));

    // 5. nvgpu_dflash2 inline offset/patch lists + telemetry JSON vs heap Vecs + format!
    let mut b_offs = DflashOffsetList::new();
    let mut b_batch = DflashPatchBatch::new();
    let mut b_telem = String::with_capacity(192);
    let src_taps = [1usize, 8, 16, 24, 31];
    results.push(run_paired_abab(
        "nvgpu_dflash2_graph_patch_and_telem",
        4_000,
        |i| {
            let taps = src_taps.to_vec();
            let mut offs: Vec<usize> = Vec::with_capacity(5);
            let mut batch: Vec<(u64, u64, usize)> = Vec::with_capacity(16);
            batch.push((0x8000_0000, 0x1000_0000, 32768));
            for l in 0..5usize {
                let off = 256 + l * 128 + (i & 15) * 4;
                offs.push(off);
                batch.push((0x9000_0000 + off as u64, 0x2000_0000 + off as u64, 4));
                batch.push((0x9000_1000 + off as u64, 0x2000_1000 + off as u64, 8));
            }
            batch.push((0x9000_8000, 0x2000_8000, 4));
            let json = format!(
                "{{\"inject_ns\":{},\"draft_ns\":{},\"draft_calls\":{},\"kv_len\":{},\"win_cap\":{},\"vram_mib\":{},\"quant\":\"{}\"}}",
                telem.inject_ns,
                telem.draft_ns,
                telem.draft_calls,
                telem.kv_len,
                telem.win_cap,
                telem.vram_mib,
                quant_str,
            );
            let mut h = taps[4] as u64;
            for &(d, s, n) in &batch {
                h = h.rotate_left(5) ^ (d ^ s ^ (n as u64));
            }
            fnv_mix(h ^ (offs.len() as u64), json.as_bytes())
        },
        |i| {
            let taps = dflash2_validate_target_layers(&src_taps).unwrap();
            b_offs.clear();
            b_batch.clear();
            let _ = b_batch.push(0x8000_0000, 0x1000_0000, 32768);
            for l in 0..5usize {
                let off = 256 + l * 128 + (i & 15) * 4;
                let _ = b_offs.push(off);
                let _ = b_batch.push(0x9000_0000 + off as u64, 0x2000_0000 + off as u64, 4);
                let _ = b_batch.push(0x9000_1000 + off as u64, 0x2000_1000 + off as u64, 8);
            }
            let _ = b_batch.push(0x9000_8000, 0x2000_8000, 4);
            telem.write_json_into(&mut b_telem);
            let mut h = taps[4] as u64;
            for &(d, s, n) in b_batch.as_slice() {
                h = h.rotate_left(5) ^ (d ^ s ^ (n as u64));
            }
            fnv_mix(h ^ (b_offs.len() as u64), b_telem.as_bytes())
        },
    ));

    println!("\n=== Stream 311 Paired ABAB Microbenchmarks ===");
    let mut total_allocs_eliminated = 0usize;
    let mut total_bytes_eliminated = 0usize;
    for r in &results {
        let speedup = r.median_a_ns as f64 / (r.median_b_ns.max(1) as f64);
        total_allocs_eliminated += r.allocs_a.0;
        total_bytes_eliminated += r.allocs_a.2;
        println!(
            "{:<38} | iters={:<5} | A={:>8.1} us ({:>6} allocs, {:>9} B) | B={:>7.1} us ({},{},{}) | {:>5.2}x",
            r.name,
            r.iters,
            r.median_a_ns as f64 / 1000.0,
            r.allocs_a.0,
            r.allocs_a.2,
            r.median_b_ns as f64 / 1000.0,
            r.allocs_b.0,
            r.allocs_b.1,
            r.allocs_b.2,
            speedup
        );
    }
    println!(
        "TOTAL eliminated per ABAB round: {} allocs / {:.2} MB -> (0, 0, 0)\n",
        total_allocs_eliminated,
        total_bytes_eliminated as f64 / (1024.0 * 1024.0)
    );
}
