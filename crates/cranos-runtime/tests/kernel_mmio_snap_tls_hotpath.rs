use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::kernel_mmio_snap_tls_hotpath::{
    BLK_DESC_INLINE_CAP, DecodedMmioInsn, InlineBlkDescChain, InlineBlkId, MmioInsnKind,
    Ring3ElfBounds, Ring3ElfBoundsError, StoredGuestStatusView, TLS_HOST_INLINE_CAP, TlsHostBuf,
    VENUS_RESP_DESC_INLINE_CAP, VenusRespDescs, clamp_scale_pct_u16, close_work_is_known,
    decode_le_u32_batch, decode_mmio_insn, disk_rev_tag_path, encode_hex_16_stack,
    encode_sha256_hex_stack, estimate_snapshot_save_remaining_ns, extract_valid_img_name,
    find_monitors_array_body, hz_to_refresh_mhz, mmio_extract_subword, mmio_shift_subword,
    next_json_monitor_object, next_snapshot_chunk_offset, plan_ring3_elf_segment,
    push_own_disk_tag_into, tls_next_read_take, tls_read_deadline_ns, venus_chain_sizes_valid,
    venus_reply_chunk_len, venus_used_ring_bytes, vr_floor_height_cm_from_offset_mm,
    vr_scale_pct_from_f32, write_close_mark_text_into, write_close_open_copies_msg_into,
    write_disk_rev_tag_into, write_elf_entry_err_into, write_ext4_image_path_into,
    write_invalid_arrangement_err_into, write_invalid_hex_byte_err_into, write_prefixed_err_into,
    write_ring3_elf_bounds_err_into, write_snapshot_mib_err_into, write_storage_image_path_into,
    write_stored_guest_describe_into, write_stored_guest_status_json_into,
    write_tls_connect_err_into, write_vr_desktop_label_into, write_vr_lan_label_into,
    write_vr_pairing_title_into, write_vr_primary_display_label_into,
    write_vr_quest_headset_label_into, write_vr_storage_detail_into,
};
use cranos_runtime::pci_passthrough::AccessWidth;
use cranos_runtime::virtio_blk::Descriptor;

struct CountingAlloc;

thread_local! {
    static COUNTING_ACTIVE: Cell<bool> = const { Cell::new(false) };
    static ALLOC_CALLS: Cell<usize> = const { Cell::new(0) };
    static REALLOC_CALLS: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = COUNTING_ACTIVE.try_with(|active| {
            if active.get() {
                ALLOC_CALLS.with(|c| c.set(c.get().saturating_add(1)));
                ALLOC_BYTES.with(|b| b.set(b.get().saturating_add(layout.size())));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let _ = COUNTING_ACTIVE.try_with(|active| {
            if active.get() {
                ALLOC_CALLS.with(|c| c.set(c.get().saturating_add(1)));
                ALLOC_BYTES.with(|b| b.set(b.get().saturating_add(layout.size())));
            }
        });
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = COUNTING_ACTIVE.try_with(|active| {
            if active.get() {
                REALLOC_CALLS.with(|c| c.set(c.get().saturating_add(1)));
                ALLOC_BYTES.with(|b| b.set(b.get().saturating_add(new_size)));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize, usize) {
    ALLOC_CALLS.with(|c| c.set(0));
    REALLOC_CALLS.with(|c| c.set(0));
    ALLOC_BYTES.with(|b| b.set(0));
    COUNTING_ACTIVE.with(|a| a.set(true));
    let res = f();
    COUNTING_ACTIVE.with(|a| a.set(false));
    let allocs = ALLOC_CALLS.with(Cell::get);
    let reallocs = REALLOC_CALLS.with(Cell::get);
    let bytes = ALLOC_BYTES.with(Cell::get);
    (res, allocs, reallocs, bytes)
}

fn splitmix64(state: &mut u64) -> u64 {
    *state = state.wrapping_add(0x9E37_79B9_7F4A_7C15);
    let mut z = *state;
    z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
    z ^ (z >> 31)
}

fn sample_bytes_tag(bytes: &[u8]) -> u64 {
    let n = bytes.len();
    if n == 0 {
        return 0;
    }
    (n as u64)
        ^ (u64::from(bytes[0]) << 8)
        ^ (u64::from(bytes[n / 2]) << 16)
        ^ (u64::from(bytes[n - 1]) << 24)
}

// ============================================================================
// Verbatim Legacy Baselines for Parity & Paired ABAB Benchmarks
// ============================================================================

fn legacy_close_mark_text(key: &[u8; 16], open: &[(u64, u64)]) -> String {
    let open_vec: Vec<(u64, u64)> = open.to_vec();
    format!("closed with {key:02x?} but not {open_vec:?}")
}

fn legacy_stored_guest_status_json(view: Option<&StoredGuestStatusView<'_>>) -> String {
    let Some(v) = view else {
        return String::from("{\"ok\":true,\"present\":false}\n");
    };
    let escape = |s: &str| {
        let mut e = String::new();
        for ch in s.chars() {
            match ch {
                '"' => e.push_str("\\\""),
                '\\' => e.push_str("\\\\"),
                '\n' => e.push_str("\\n"),
                '\r' => e.push_str("\\r"),
                '\t' => e.push_str("\\t"),
                '\x08' => e.push_str("\\b"),
                '\x0C' => e.push_str("\\f"),
                c if (c as u32) < 0x20 => e.push_str(&format!("\\u{:04x}", c as u32)),
                c => e.push(c),
            }
        }
        e
    };
    let hash_part = match &v.hash {
        Some(h) => {
            let hex = h.iter().map(|b| format!("{b:02x}")).collect::<String>();
            format!(",\"hash\":\"{hex}\"")
        }
        None => String::new(),
    };
    format!(
        "{{\"about\":\"{}\",\"disk\":\"{}\",\"disk_bytes\":{}{},\"ok\":true,\"present\":true,\"processors\":{},\"quiet\":{},\"ram_bytes\":{},\"start_pages\":{},\"starts\":{}}}\n",
        escape(v.about),
        escape(v.disk),
        v.disk_bytes,
        hash_part,
        v.processors,
        v.quiet,
        v.ram_bytes,
        v.start_pages,
        v.starts,
    )
}

#[allow(clippy::chunks_exact_to_as_chunks)]
fn legacy_decode_le_u32(src: &[u8], dst: &mut [u32]) -> usize {
    let mut n = 0usize;
    for (out, chunk) in dst.iter_mut().zip(src.chunks_exact(4)) {
        *out = u32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]);
        n += 1;
    }
    n
}

// ============================================================================
// 1. Bit-Exact Parity Tests Across All 10 Kernel Domains
// ============================================================================

#[test]
fn svm_mmio_blk_and_venus_bit_exact() {
    // x86-64 MMIO instruction decode parity across all 8 opcode forms
    assert_eq!(
        decode_mmio_insn(&[0x8A, 0x00]),
        Some(DecodedMmioInsn {
            kind: MmioInsnKind::Load {
                reg: 0,
                access_width: AccessWidth::Byte,
                gpr_width: 1,
            },
            len: 2,
        })
    );
    assert_eq!(
        decode_mmio_insn(&[0x4C, 0x8B, 0x15, 0x10, 0x00, 0x00, 0x00]),
        Some(DecodedMmioInsn {
            kind: MmioInsnKind::LoadQword { reg: 10 },
            len: 7,
        })
    );
    assert_eq!(
        decode_mmio_insn(&[0x66, 0x8B, 0x4C, 0x24, 0x08]),
        Some(DecodedMmioInsn {
            kind: MmioInsnKind::Load {
                reg: 1,
                access_width: AccessWidth::Word,
                gpr_width: 2,
            },
            len: 5,
        })
    );
    assert_eq!(
        decode_mmio_insn(&[0x88, 0x10]),
        Some(DecodedMmioInsn {
            kind: MmioInsnKind::StoreReg {
                reg: 2,
                width: AccessWidth::Byte,
            },
            len: 2,
        })
    );
    assert_eq!(
        decode_mmio_insn(&[0x48, 0x89, 0x07]),
        Some(DecodedMmioInsn {
            kind: MmioInsnKind::StoreRegQword { reg: 0 },
            len: 3,
        })
    );
    assert_eq!(
        decode_mmio_insn(&[0xC6, 0x00, 0x7F]),
        Some(DecodedMmioInsn {
            kind: MmioInsnKind::StoreImm {
                width: AccessWidth::Byte,
                val: 0x7F,
            },
            len: 3,
        })
    );
    assert_eq!(
        decode_mmio_insn(&[0x66, 0xC7, 0x00, 0x34, 0x12]),
        Some(DecodedMmioInsn {
            kind: MmioInsnKind::StoreImm {
                width: AccessWidth::Word,
                val: 0x1234,
            },
            len: 5,
        })
    );
    assert_eq!(
        decode_mmio_insn(&[0x48, 0xC7, 0x00, 0xFF, 0xFF, 0xFF, 0xFF]),
        Some(DecodedMmioInsn {
            kind: MmioInsnKind::StoreImmQword { val: u64::MAX },
            len: 7,
        })
    );
    assert_eq!(
        decode_mmio_insn(&[0x44, 0x0F, 0xB6, 0x08]),
        Some(DecodedMmioInsn {
            kind: MmioInsnKind::Load {
                reg: 9,
                access_width: AccessWidth::Byte,
                gpr_width: 4,
            },
            len: 4,
        })
    );
    assert_eq!(
        decode_mmio_insn(&[0x0F, 0xB7, 0x00]),
        Some(DecodedMmioInsn {
            kind: MmioInsnKind::Load {
                reg: 0,
                access_width: AccessWidth::Word,
                gpr_width: 4,
            },
            len: 3,
        })
    );

    assert_eq!(
        mmio_extract_subword(0x1122_3344, 0xD000_0001, AccessWidth::Byte),
        0x33
    );
    assert_eq!(
        mmio_extract_subword(0x1122_3344, 0xD000_0002, AccessWidth::Word),
        0x1122
    );
    assert_eq!(
        mmio_shift_subword(0xAB, 0xD000_0002, AccessWidth::Byte),
        0x00AB_0000
    );

    let raw_bytes: Vec<u8> = (0u8..=131).collect();
    let mut leg_pfns = [0u32; 32];
    let mut opt_pfns = [0u32; 32];
    assert_eq!(
        decode_le_u32_batch(&raw_bytes, &mut opt_pfns),
        legacy_decode_le_u32(&raw_bytes, &mut leg_pfns)
    );
    assert_eq!(opt_pfns, leg_pfns);

    assert_eq!(
        extract_valid_img_name("vol0:/cranos/pkg_chrome.img"),
        Some("pkg_chrome")
    );
    assert_eq!(extract_valid_img_name("/bad/..evil.img"), None);
    assert_eq!(extract_valid_img_name("noext"), None);

    let mut pbuf = String::new();
    write_storage_image_path_into(&mut pbuf, "ntfs2", "pkg_firefox");
    assert_eq!(pbuf, "/ntfs2/cranos/images/pkg_firefox.img");
    write_ext4_image_path_into(&mut pbuf, "vol0", "pkg_firefox.img");
    assert_eq!(pbuf, "vol0:/cranos/images/pkg_firefox.img");

    // svm_mmio/blk InlineBlkDescChain + InlineBlkId
    let mut chain = InlineBlkDescChain::new();
    let mut ref_chain = Vec::new();
    for i in 0..(BLK_DESC_INLINE_CAP + 20) {
        let d = Descriptor {
            addr: (i as u64) * 4096,
            len: 4096,
            writable: (i & 1) != 0,
        };
        chain.push(d);
        ref_chain.push(d);
        assert_eq!(chain.len(), ref_chain.len());
        assert_eq!(chain.as_slice(), ref_chain.as_slice());
    }
    chain.clear();
    assert!(chain.is_empty());

    let blk_id = InlineBlkId::new("cranos-virtio-blk");
    assert_eq!(blk_id.as_slice_bounded(64), b"cranos-virtio-blk\0");
    assert_eq!(blk_id.as_slice_bounded(6), b"cranos");

    // svm_mmio/venus_queue VenusRespDescs + helpers
    let mut vdescs = VenusRespDescs::new();
    let mut ref_vdescs = Vec::new();
    for i in 0..(VENUS_RESP_DESC_INLINE_CAP + 6) {
        let entry = (0x1000_0000 + (i as u64) * 4096, 2048);
        vdescs.push(entry.0, entry.1);
        ref_vdescs.push(entry);
        assert_eq!(vdescs.len(), ref_vdescs.len());
        assert_eq!(vdescs.as_slice(), ref_vdescs.as_slice());
    }
    assert!(venus_chain_sizes_valid(24, 24, 24));
    assert!(!venus_chain_sizes_valid(23, 24, 24));
    assert_eq!(venus_used_ring_bytes(64), 6 + 64 * 8);
    assert_eq!(venus_reply_chunk_len(100, 60, 128), 40);
    assert_eq!(venus_reply_chunk_len(100, 10, 32), 32);
}

#[test]
fn snapshot_save_close_and_stored_uefi_bit_exact() {
    // vm_snapshot_store/save
    assert_eq!(
        estimate_snapshot_save_remaining_ns(32, 100, 999_999, 1_000_000),
        68_000_000
    );
    assert_eq!(
        estimate_snapshot_save_remaining_ns(100, 200, 500_000_000, 1_000_000),
        500_000_000
    );
    assert_eq!(next_snapshot_chunk_offset(0, 4097, 4096), 8192);
    assert_eq!(next_snapshot_chunk_offset(4096, 4096, 4096), 8192);
    assert_eq!(next_snapshot_chunk_offset(100, 10, 3), 112);

    let mut out = String::new();
    write_prefixed_err_into(&mut out, "write CRANDSK3: ", "disk full");
    assert_eq!(out, "write CRANDSK3: disk full");
    write_snapshot_mib_err_into(&mut out, "no free place for ", 128 << 20);
    assert_eq!(out, "no free place for 128 MiB");

    // vm_snapshot_store/close
    assert!(close_work_is_known(1, true, true, 5, 1, 9));
    assert!(close_work_is_known(1, true, false, 5, 1, 5));
    assert!(!close_work_is_known(1, true, false, 5, 1, 6));
    assert!(!close_work_is_known(1, false, true, 5, 1, 5));

    let key: [u8; 16] = [
        0x00, 0x01, 0x0a, 0x10, 0x2b, 0x3c, 0x4d, 0x5e, 0x6f, 0x70, 0x81, 0x92, 0xa3, 0xb4, 0xc5,
        0xff,
    ];
    let empty_slots: [(u64, u64); 0] = [];
    write_close_mark_text_into(&mut out, &key, empty_slots.iter().copied());
    assert_eq!(out, legacy_close_mark_text(&key, &empty_slots));
    let some_slots = [(4096u64, 1u64), (16_777_216u64, 42u64)];
    write_close_mark_text_into(&mut out, &key, some_slots.iter().copied());
    assert_eq!(out, legacy_close_mark_text(&key, &some_slots));
    write_close_open_copies_msg_into(&mut out, 3);
    assert_eq!(
        out,
        "Programs with memory that is not encrypted: 3. CranOS has no free place for a new copy, or it cannot read the old one. Start and close such a program, or quit it."
    );

    // svm_uefi/stored
    let digest: [u8; 32] = core::array::from_fn(|i| (i as u8).wrapping_mul(11).wrapping_add(3));
    let head16: [u8; 16] = core::array::from_fn(|i| digest[i]);
    let hex32 = encode_hex_16_stack(&head16);
    assert_eq!(
        core::str::from_utf8(&hex32).unwrap(),
        format!("{:032x}", u128::from_be_bytes(head16))
    );
    let hex64 = encode_sha256_hex_stack(&digest);
    assert_eq!(
        core::str::from_utf8(&hex64).unwrap(),
        digest
            .iter()
            .map(|b| format!("{b:02x}"))
            .collect::<String>()
    );

    out.clear();
    push_own_disk_tag_into(&mut out, "virtio-drv", &digest);
    assert_eq!(
        out,
        format!(
            "virtio-drv {:016x} ",
            u64::from_be_bytes(core::array::from_fn(|i| digest[i]))
        )
    );
    let own = out.clone();
    write_disk_rev_tag_into(&mut out, &own, "nvme0n1", "deadbeef");
    assert_eq!(out, format!("{own}nvme0n1 deadbeef"));
    assert_eq!(
        disk_rev_tag_path(&out),
        Some(format!("{own}nvme0n1").as_str())
    );

    let mut desc = String::new();
    write_stored_guest_describe_into(&mut desc, 4, 2048, 8192, 512, "nvme0n1 abc");
    assert_eq!(
        desc,
        "4 processors, 4096 MiB of 8192 MiB RAM, 2 MiB changed on the disk nvme0n1 abc"
    );

    write_stored_guest_status_json_into(&mut out, None);
    assert_eq!(out, legacy_stored_guest_status_json(None));

    let view_no_hash = StoredGuestStatusView {
        about: "4 processors, \"win\\11\"\nline2\x01",
        processors: 4,
        ram_bytes: 4 * 1024 * 1024 * 1024,
        disk_bytes: 2 * 1024 * 1024,
        quiet: true,
        disk: "saved",
        start_pages: 312,
        starts: 5,
        hash: None,
    };
    write_stored_guest_status_json_into(&mut out, Some(&view_no_hash));
    assert_eq!(out, legacy_stored_guest_status_json(Some(&view_no_hash)));

    let view_with_hash = StoredGuestStatusView {
        hash: Some(digest),
        ..view_no_hash
    };
    write_stored_guest_status_json_into(&mut out, Some(&view_with_hash));
    assert_eq!(out, legacy_stored_guest_status_json(Some(&view_with_hash)));
}

#[test]
fn vr_menu_display_topology_tls_and_elf_loader_bit_exact() {
    let mut out = String::new();

    // vr_menu
    assert_eq!(vr_floor_height_cm_from_offset_mm(0), 175);
    assert_eq!(vr_floor_height_cm_from_offset_mm(-1000), 120);
    assert_eq!(vr_floor_height_cm_from_offset_mm(1000), 220);
    assert_eq!(vr_scale_pct_from_f32(1.25), 125);
    assert_eq!(vr_scale_pct_from_f32(f32::NAN), 0);

    write_vr_quest_headset_label_into(&mut out, "abcdef1234567890");
    assert_eq!(out, "Quest Headset (abcdef12)");
    write_vr_storage_detail_into(&mut out, "/ntfs2");
    assert_eq!(
        out,
        "Saves to /ntfs2/Pictures/Screenshots & Videos/Recordings"
    );
    write_vr_desktop_label_into(&mut out, 3840, 2160);
    assert_eq!(out, "Bare-metal CranOS desktop (3840x2160)");
    write_vr_primary_display_label_into(&mut out, 1920, 1080);
    assert_eq!(out, "Primary desktop: 1920x1080 px");
    write_vr_lan_label_into(&mut out, [192, 168, 1, 42], 9944);
    assert_eq!(out, "Ethernet / LAN: 192.168.1.42:9944");
    write_vr_pairing_title_into(&mut out, "Quest 3", "482910");
    assert_eq!(out, "Quest 3 · Code 482910");

    // display_topology
    let payload = r#"{"arrangement":"extend_right","monitors":[{"name":"eDP-1","width":1920},{"name":"HDMI-A-1","width":3840}],"tail":true}"#;
    let mut slice = find_monitors_array_body(payload).expect("monitors array");
    let mut objs = Vec::new();
    while let Some((obj, rest)) = next_json_monitor_object(slice) {
        objs.push(obj);
        slice = rest;
    }
    assert_eq!(
        objs,
        vec![
            r#"{"name":"eDP-1","width":1920}"#,
            r#"{"name":"HDMI-A-1","width":3840}"#,
        ]
    );
    assert_eq!(hz_to_refresh_mhz(144), 144_000);
    assert_eq!(clamp_scale_pct_u16(200), 200);
    assert_eq!(clamp_scale_pct_u16(u32::MAX), u16::MAX);
    write_invalid_arrangement_err_into(&mut out, "diagonal");
    assert_eq!(out, "invalid display arrangement 'diagonal'");

    // tls
    let mut host = TlsHostBuf::new();
    assert_eq!(host.as_str(), None);
    host.set("api.example.com");
    assert_eq!(host.as_str(), Some("api.example.com"));
    let exact_256 = "a".repeat(TLS_HOST_INLINE_CAP);
    host.set(&exact_256);
    assert_eq!(host.as_str(), Some(exact_256.as_str()));
    let over_257 = "b".repeat(TLS_HOST_INLINE_CAP + 1);
    host.set(&over_257);
    assert_eq!(host.as_str(), Some(over_257.as_str()));
    host.set("short.host");
    assert_eq!(host.as_str(), Some("short.host"));
    assert_eq!(tls_read_deadline_ns(100, 12_000), 100 + 24_000_000_000);
    assert_eq!(tls_read_deadline_ns(u64::MAX - 5, 12_000), u64::MAX);
    assert_eq!(tls_next_read_take(4096, 1000, 2000), 1000);
    write_tls_connect_err_into(&mut out, "example.org");
    assert_eq!(out, "TLS 1.3 TCP connect failed for example.org");

    // elf_loader
    let bounds = Ring3ElfBounds {
        exit_stub_va: 0x0080_0000_0000,
        code_entry_va: 0x0080_0000_0100,
        code_size: 65_536,
        data_va: 0x0080_0001_0000,
        data_size: 65_536,
    };
    let exec_seg = plan_ring3_elf_segment(0, true, true, 0x0, 4096, 0x40, &bounds).expect("exec");
    assert_eq!(exec_seg.dst_off, 0x100);
    assert_eq!(exec_seg.resolved_entry_va, Some(0x0080_0000_0140));

    let data_seg = plan_ring3_elf_segment(1, false, true, 0x0, 8192, 0x40, &bounds).expect("data");
    assert_eq!(data_seg.dst_off, 0);
    assert_eq!(data_seg.resolved_entry_va, None);

    let bad_exec =
        plan_ring3_elf_segment(2, true, false, 0x1000, 4096, 0x1000, &bounds).unwrap_err();
    write_ring3_elf_bounds_err_into(&mut out, &bad_exec);
    assert_eq!(
        out,
        format!(
            "PT_LOAD[{}] exec {:#x}+{} outside Ring-3 code region [{:#x}..{:#x})",
            bad_exec.index,
            bad_exec.mapped_va,
            bad_exec.mem_sz,
            bad_exec.region_start,
            bad_exec.region_end
        )
    );

    let bad_data = Ring3ElfBoundsError {
        index: 3,
        executable: false,
        mapped_va: 0x0080_0002_0000,
        mem_sz: 512,
        region_start: bounds.data_va,
        region_end: bounds.data_va + bounds.data_size as u64,
    };
    write_ring3_elf_bounds_err_into(&mut out, &bad_data);
    assert_eq!(
        out,
        format!(
            "PT_LOAD[{}] data {:#x}+{} outside Ring-3 NX data region [{:#x}..{:#x})",
            bad_data.index,
            bad_data.mapped_va,
            bad_data.mem_sz,
            bad_data.region_start,
            bad_data.region_end
        )
    );

    write_elf_entry_err_into(&mut out, 0xDEAD_BEEF);
    assert_eq!(
        out,
        "ELF64 e_entry 0xdeadbeef is outside executable PT_LOAD segments"
    );
    write_invalid_hex_byte_err_into(&mut out, b'z');
    assert_eq!(out, format!("invalid hex byte '{:#x}'", b'z'));
}

// ============================================================================
// 2. Parallel-Safe Steady-State (0, 0, 0) Allocation Canary (10,000 Cycles)
// ============================================================================

#[test]
fn steady_state_zero_alloc_canary_10000_cycles() {
    let mut chain = InlineBlkDescChain::new();
    let blk_id = InlineBlkId::new("cranos-virtio-blk");
    let mut host = TlsHostBuf::new();
    let mut sbuf = String::with_capacity(512);
    let mut pfn_dst = [0u32; 16];
    let pfn_src = [0x12u8; 64];
    let key = [0x5Au8; 16];
    let digest = [0xA5u8; 32];
    let open_slots = [(4096u64, 1u64), (8192u64, 2u64)];
    let status_view = StoredGuestStatusView {
        about: "4 processors, 4096 MiB of 8192 MiB RAM, 2 MiB changed on the disk nvme0n1 abc",
        processors: 4,
        ram_bytes: 4 * 1024 * 1024 * 1024,
        disk_bytes: 2 * 1024 * 1024,
        quiet: true,
        disk: "saved",
        start_pages: 120,
        starts: 3,
        hash: Some(digest),
    };
    let bounds = Ring3ElfBounds {
        exit_stub_va: 0x0080_0000_0000,
        code_entry_va: 0x0080_0000_0100,
        code_size: 65_536,
        data_va: 0x0080_0001_0000,
        data_size: 65_536,
    };
    let mon_json =
        r#"{"monitors":[{"name":"eDP-1","width":1920},{"name":"HDMI-A-1","width":3840}]}"#;

    // Warm reusable buffer once outside measurement.
    write_stored_guest_status_json_into(&mut sbuf, Some(&status_view));

    let (acc, allocs, reallocs, bytes) = measure_allocs(|| {
        let mut checksum = 0xCBF2_9CE4_8422_2325u64;
        for i in 0u64..10_000 {
            checksum = checksum.rotate_left(5);
            // 1. svm_mmio
            let insn = decode_mmio_insn(&[0x4C, 0x8B, 0x15, 0x10, 0x00, 0x00, 0x00]).expect("insn");
            checksum ^= u64::from(insn.len);
            checksum ^= u64::from(mmio_extract_subword(0x1122_3344, i, AccessWidth::Byte));
            checksum ^= u64::from(mmio_shift_subword(0x55, i, AccessWidth::Byte));
            checksum ^= decode_le_u32_batch(&pfn_src, &mut pfn_dst) as u64;
            checksum ^= extract_valid_img_name("vol0:/cranos/app.img").map_or(0, str::len) as u64;
            write_storage_image_path_into(&mut sbuf, "ntfs2", "app");
            checksum ^= sbuf.len() as u64;
            write_ext4_image_path_into(&mut sbuf, "vol0", "app.img");
            checksum ^= sbuf.len() as u64;

            // 2. svm_mmio/blk
            chain.clear();
            for d in 0u64..8 {
                chain.push(Descriptor {
                    addr: d * 4096,
                    len: 4096,
                    writable: (d & 1) != 0,
                });
            }
            checksum ^= chain.as_slice().len() as u64;
            checksum ^= blk_id.as_slice_bounded(20).len() as u64;

            // 3. svm_mmio/venus_queue
            let mut vdescs = VenusRespDescs::new();
            vdescs.push(0x2000_0000, 24);
            vdescs.push(0x2000_1000, 4096);
            checksum ^= vdescs.as_slice().len() as u64;
            checksum ^= u64::from(venus_chain_sizes_valid(64, 4120, 24));
            checksum ^= venus_used_ring_bytes(64) as u64;
            checksum ^= venus_reply_chunk_len(2048, 0, 4096) as u64;

            // 4. vm_snapshot_store/save
            checksum ^= estimate_snapshot_save_remaining_ns(80, 200, 400_000_000, 1_000_000);
            checksum ^= next_snapshot_chunk_offset(i * 4096, 4097, 4096);
            write_snapshot_mib_err_into(&mut sbuf, "no free place for ", 64 << 20);
            checksum ^= sbuf.len() as u64;

            // 5. vm_snapshot_store/close
            checksum ^= u64::from(close_work_is_known(1, true, false, 3, 1, 3));
            write_close_mark_text_into(&mut sbuf, &key, open_slots.iter().copied());
            checksum ^= sbuf.len() as u64;
            write_close_open_copies_msg_into(&mut sbuf, 2);
            checksum ^= sbuf.len() as u64;

            // 6. svm_uefi/stored
            let h64 = encode_sha256_hex_stack(&digest);
            checksum ^= u64::from(h64[(i & 63) as usize]);
            write_stored_guest_describe_into(&mut sbuf, 4, 2048, 8192, 512, "nvme0n1 abc");
            checksum ^= sbuf.len() as u64;
            write_stored_guest_status_json_into(&mut sbuf, Some(&status_view));
            checksum ^= sbuf.len() as u64;

            // 7. vr_menu
            checksum ^= vr_floor_height_cm_from_offset_mm(100) as u64;
            checksum ^= u64::from(vr_scale_pct_from_f32(1.2));
            write_vr_desktop_label_into(&mut sbuf, 3840, 2160);
            checksum ^= sbuf.len() as u64;
            write_vr_lan_label_into(&mut sbuf, [192, 168, 1, 10], 9944);
            checksum ^= sbuf.len() as u64;

            // 8. display_topology
            if let Some(mut sl) = find_monitors_array_body(mon_json) {
                while let Some((obj, rest)) = next_json_monitor_object(sl) {
                    checksum ^= obj.len() as u64;
                    sl = rest;
                }
            }
            checksum ^= u64::from(hz_to_refresh_mhz(144)) ^ u64::from(clamp_scale_pct_u16(150));

            // 9. tls
            host.set("cdn.cranos.local");
            checksum ^= host.as_str().map_or(0, str::len) as u64;
            checksum ^=
                tls_read_deadline_ns(i, 12_000) ^ (tls_next_read_take(4096, 100, 8192) as u64);
            write_tls_connect_err_into(&mut sbuf, "cdn.cranos.local");
            checksum ^= sbuf.len() as u64;

            // 10. elf_loader
            let seg = plan_ring3_elf_segment(0, true, true, 0, 4096, 0x20, &bounds).expect("seg");
            checksum ^= seg.dst_off as u64;
            write_elf_entry_err_into(&mut sbuf, 0xDEAD_BEEF);
            checksum ^= sbuf.len() as u64;
            write_invalid_hex_byte_err_into(&mut sbuf, b'!');
            checksum ^= sbuf.len() as u64;
        }
        black_box(checksum)
    });

    assert_ne!(acc, 0);
    assert_eq!(
        (allocs, reallocs, bytes),
        (0, 0, 0),
        "steady-state hot paths must allocate zero bytes"
    );
}

// ============================================================================
// 3. 700+ Fail-Closed Adversarial Probes (Zero Panics)
// ============================================================================

#[test]
fn adversarial_probes_700_plus_fail_closed() {
    let mut rng = 0xCAFE_BABE_DEAD_BEEFu64;
    let mut probes = 0usize;
    let mut out = String::with_capacity(512);

    // 140 random/hostile x86-64 MMIO instruction decode probes
    for i in 0..140 {
        let len = (splitmix64(&mut rng) % 16) as usize;
        let mut bytes = [0u8; 15];
        for b in &mut bytes[..len] {
            *b = (splitmix64(&mut rng) & 0xFF) as u8;
        }
        if i < 20 {
            bytes[0] = [0x8A, 0x8B, 0x88, 0x89, 0xC6, 0xC7, 0x0F, 0x66, 0x48, 0x4C][i % 10];
        }
        if let Some(decoded) = decode_mmio_insn(&bytes[..len]) {
            assert!((decoded.len as usize) <= len);
        }
        probes += 1;
    }

    // 100 balloon PFN decode + image path + blk/venus spill probes
    let mut dst = [0u32; 8];
    for i in 0..100 {
        let src_len = (splitmix64(&mut rng) % 40) as usize;
        let src = vec![(i & 0xFF) as u8; src_len];
        let n = decode_le_u32_batch(&src, &mut dst);
        assert_eq!(n, (src_len / 4).min(dst.len()));

        let id = InlineBlkId::new(&"x".repeat(i));
        assert!(id.as_slice_bounded(usize::MAX).len() <= 32);

        let mut v = VenusRespDescs::new();
        for j in 0..(i % 10) {
            v.push(j as u64 * 4096, 1024);
        }
        assert_eq!(v.len(), i % 10);
        let _ = extract_valid_img_name(if i % 3 == 0 {
            "../escape.img"
        } else {
            "ok.img"
        });
        probes += 1;
    }

    // 120 snapshot save/close + stored UEFI probes
    for i in 0..120 {
        let done = splitmix64(&mut rng);
        let total = splitmix64(&mut rng);
        let elapsed = splitmix64(&mut rng);
        let _ = estimate_snapshot_save_remaining_ns(done, total, elapsed, 1_000_000);
        let align = [0u64, 1, 3, 512, 4096, 1 << 20][i % 6];
        let _ = next_snapshot_chunk_offset(
            if i == 0 {
                u64::MAX
            } else {
                splitmix64(&mut rng) / 2
            },
            splitmix64(&mut rng) as u32,
            align,
        );
        let key: [u8; 16] = core::array::from_fn(|k| (i.wrapping_add(k)) as u8);
        let slots = [(splitmix64(&mut rng), splitmix64(&mut rng))];
        write_close_mark_text_into(&mut out, &key, slots.iter().copied());
        assert!(out.starts_with("closed with ["));

        let hostile_about = if i % 2 == 0 {
            "quote\"back\\slash\n\r\t\x00\x08\x0c\x1f"
        } else {
            ""
        };
        let view = StoredGuestStatusView {
            about: hostile_about,
            processors: i,
            ram_bytes: splitmix64(&mut rng),
            disk_bytes: splitmix64(&mut rng),
            quiet: (i & 1) == 0,
            disk: "saved",
            start_pages: i,
            starts: splitmix64(&mut rng),
            hash: if (i & 1) == 0 {
                Some([i as u8; 32])
            } else {
                None
            },
        };
        write_stored_guest_status_json_into(&mut out, Some(&view));
        assert!(out.starts_with("{\"about\":\"") && out.ends_with("}\n"));
        probes += 1;
    }

    // 120 vr_menu + display_topology probes
    let hostile_json = [
        "",
        "\"monitors\"",
        "\"monitors\":[",
        "\"monitors\":[{",
        "\"monitors\":[]",
        "\"monitors\":[{\"name\":\"a\"},{\"name\":\"b\"}]",
        "\"monitors\":][{\"name\":\"after_end\"}]",
    ];
    for i in 0..120 {
        let off = (splitmix64(&mut rng) as i16).wrapping_mul(100);
        let cm = vr_floor_height_cm_from_offset_mm(off);
        assert!((120..=220).contains(&cm));
        let scale = match i {
            0 => f32::NAN,
            1 => f32::INFINITY,
            2 => f32::NEG_INFINITY,
            3 => -5.0,
            _ => (i as f32) * 0.05,
        };
        let _ = vr_scale_pct_from_f32(scale);
        write_vr_quest_headset_label_into(&mut out, &"ab".repeat(i % 10));
        assert!(out.starts_with("Quest Headset ("));

        let j = hostile_json[i % hostile_json.len()];
        if let Some(mut sl) = find_monitors_array_body(j) {
            let mut count = 0usize;
            while let Some((obj, rest)) = next_json_monitor_object(sl) {
                assert!(obj.starts_with('{') && obj.ends_with('}'));
                sl = rest;
                count += 1;
                assert!(count <= 4);
            }
        }
        probes += 1;
    }

    // 120 TLS + ELF loader bounds probes
    let bounds = Ring3ElfBounds {
        exit_stub_va: 0x0080_0000_0000,
        code_entry_va: 0x0080_0000_0100,
        code_size: 65_536,
        data_va: 0x0080_0001_0000,
        data_size: 65_536,
    };
    let mut host = TlsHostBuf::new();
    for i in 0..120 {
        let s = "h".repeat(i * 3);
        host.set(&s);
        if s.is_empty() {
            assert_eq!(host.as_str(), None);
        } else {
            assert_eq!(host.as_str(), Some(s.as_str()));
        }
        let _ = tls_read_deadline_ns(splitmix64(&mut rng), splitmix64(&mut rng));
        let _ = tls_next_read_take(
            (splitmix64(&mut rng) % 8192) as usize,
            (splitmix64(&mut rng) % 8192) as usize,
            (splitmix64(&mut rng) % 8192) as usize,
        );

        let vaddr = if i % 4 == 0 {
            u64::MAX
        } else {
            splitmix64(&mut rng)
        };
        let memsz = if i % 5 == 0 {
            usize::MAX
        } else {
            (splitmix64(&mut rng) % 131_072) as usize
        };
        if let Err(err) = plan_ring3_elf_segment(
            i,
            (i & 1) == 0,
            (i & 2) == 0,
            vaddr,
            memsz,
            splitmix64(&mut rng),
            &bounds,
        ) {
            write_ring3_elf_bounds_err_into(&mut out, &err);
            assert!(out.starts_with("PT_LOAD["));
        }
        probes += 1;
    }

    // 120 subword & path-prefix probes
    for i in 0..120 {
        let raw = splitmix64(&mut rng) as u32;
        let addr = splitmix64(&mut rng);
        for w in [AccessWidth::Byte, AccessWidth::Word, AccessWidth::Dword] {
            let _ = mmio_extract_subword(raw, addr, w);
            let _ = mmio_shift_subword(raw, addr, w);
        }
        let _ = disk_rev_tag_path(if i % 2 == 0 { "a b c" } else { "no_space" });
        probes += 1;
    }

    assert!(
        probes >= 700,
        "expected >= 700 adversarial probes, ran {probes}"
    );
}

// ============================================================================
// 4. Paired ABAB (--release) Benchmarks With Matching Rotating Checksums
// ============================================================================

fn run_abab<A, B>(name: &str, iters: usize, mut legacy: A, mut fast: B)
where
    A: FnMut(usize) -> u64,
    B: FnMut(usize) -> u64,
{
    assert_eq!(
        black_box(legacy(0)),
        black_box(fast(0)),
        "warmup mismatch on {name}"
    );

    let mut leg_ns = [0u128; 2];
    let mut opt_ns = [0u128; 2];
    let mut leg_allocs = (0usize, 0usize, 0usize);
    let mut opt_allocs = (0usize, 0usize, 0usize);

    for pair in 0..2 {
        let t0 = Instant::now();
        let (acc_a, a_c, a_r, a_b) = measure_allocs(|| {
            let mut acc = 0xCBF2_9CE4_8422_2325u64;
            for i in 0..iters {
                acc = acc.rotate_left(7) ^ black_box(legacy(i));
            }
            acc
        });
        leg_ns[pair] = t0.elapsed().as_nanos();
        if pair == 0 {
            leg_allocs = (a_c, a_r, a_b);
        }

        let t1 = Instant::now();
        let (acc_b, b_c, b_r, b_b) = measure_allocs(|| {
            let mut acc = 0xCBF2_9CE4_8422_2325u64;
            for i in 0..iters {
                acc = acc.rotate_left(7) ^ black_box(fast(i));
            }
            acc
        });
        opt_ns[pair] = t1.elapsed().as_nanos();
        if pair == 0 {
            opt_allocs = (b_c, b_r, b_b);
        }

        assert_ne!(acc_a, 0, "zero checksum on {name}");
        assert_eq!(acc_a, acc_b, "ABAB checksum mismatch on {name} pair {pair}");
    }

    let leg_avg = ((leg_ns[0] + leg_ns[1]) as f64) / 2.0 / (iters as f64);
    let opt_avg = ((opt_ns[0] + opt_ns[1]) as f64) / 2.0 / (iters as f64);
    let speedup = leg_avg / opt_avg.max(0.001);
    println!(
        "[ABAB] {name:<44} legacy={leg_avg:8.1} ns/op ({} allocs, {} B) | fast={opt_avg:7.1} ns/op ({} allocs, {} B) | speedup={speedup:5.2}x",
        leg_allocs.0 + leg_allocs.1,
        leg_allocs.2,
        opt_allocs.0 + opt_allocs.1,
        opt_allocs.2,
    );
}

#[test]
fn paired_abab_hotpath_benchmarks() {
    let iters = if cfg!(debug_assertions) { 200 } else { 20_000 };

    // 1. svm_mmio/blk + venus_queue: 8-desc blk chain + Identify + 2-desc Venus response
    let blk_id_legacy = [b"cranos-virtio-blk".as_slice(), &[0]].concat();
    let blk_id_fast = InlineBlkId::new("cranos-virtio-blk");
    run_abab(
        "blk_desc_chain_and_venus_resp_cycle",
        iters,
        |i| {
            let mut chain = Vec::new();
            for d in 0u64..8 {
                chain.push(Descriptor {
                    addr: ((i as u64) + d) * 4096,
                    len: 4096,
                    writable: (d & 1) != 0,
                });
            }
            let id_copy = blk_id_legacy[..blk_id_legacy.len().min(20)].to_vec();
            let mut vdescs = Vec::new();
            for (addr, len) in [
                (0x2000_0000u64 + (i as u64), 24usize),
                (0x2000_1000u64 + (i as u64), 4096usize),
            ] {
                vdescs.push((addr, len));
            }
            (chain.len() as u64) ^ chain[7].addr ^ (id_copy.len() as u64) ^ vdescs[1].0
        },
        |i| {
            let mut chain = InlineBlkDescChain::new();
            for d in 0u64..8 {
                chain.push(Descriptor {
                    addr: ((i as u64) + d) * 4096,
                    len: 4096,
                    writable: (d & 1) != 0,
                });
            }
            let id_slice = blk_id_fast.as_slice_bounded(20);
            let mut vdescs = VenusRespDescs::new();
            vdescs.push(0x2000_0000u64 + (i as u64), 24usize);
            vdescs.push(0x2000_1000u64 + (i as u64), 4096usize);
            (chain.len() as u64)
                ^ chain.as_slice()[7].addr
                ^ (id_slice.len() as u64)
                ^ vdescs.as_slice()[1].0
        },
    );

    // 2. svm_uefi/stored: describe + status JSON with 32-byte SHA-256 hex digest
    let digest: [u8; 32] = core::array::from_fn(|k| (k as u8).wrapping_mul(7).wrapping_add(1));
    let mut stored_about = String::with_capacity(128);
    let mut stored_json = String::with_capacity(512);
    run_abab(
        "stored_guest_status_json_with_sha256",
        iters,
        |i| {
            let about = format!(
                "{} processors, {} MiB of {} MiB RAM, {} MiB changed on the disk {}",
                4,
                4096,
                8192,
                2 + (i & 7),
                "nvme0n1 0123456789abcdef"
            );
            let view = StoredGuestStatusView {
                about: &about,
                processors: 4,
                ram_bytes: 4 * 1024 * 1024 * 1024,
                disk_bytes: ((2 + (i & 7)) as u64) * 1024 * 1024,
                quiet: true,
                disk: "saved",
                start_pages: 312,
                starts: i as u64,
                hash: Some(digest),
            };
            let s = legacy_stored_guest_status_json(Some(&view));
            sample_bytes_tag(s.as_bytes())
        },
        |i| {
            write_stored_guest_describe_into(
                &mut stored_about,
                4,
                2048,
                8192,
                (2 + (i & 7)) * 256,
                "nvme0n1 0123456789abcdef",
            );
            let view = StoredGuestStatusView {
                about: &stored_about,
                processors: 4,
                ram_bytes: 4 * 1024 * 1024 * 1024,
                disk_bytes: ((2 + (i & 7)) as u64) * 1024 * 1024,
                quiet: true,
                disk: "saved",
                start_pages: 312,
                starts: i as u64,
                hash: Some(digest),
            };
            write_stored_guest_status_json_into(&mut stored_json, Some(&view));
            sample_bytes_tag(stored_json.as_bytes())
        },
    );

    // 3. vm_snapshot_store/close: mark text + open-copies progress message
    let key: [u8; 16] = core::array::from_fn(|k| (k as u8).wrapping_mul(13));
    let slots = [
        (4096u64, 1u64),
        (8_388_608u64, 7u64),
        (33_554_432u64, 19u64),
    ];
    let mut close_buf = String::with_capacity(256);
    run_abab(
        "snapshot_close_mark_and_progress_msg",
        iters,
        |i| {
            let a = legacy_close_mark_text(&key, &slots);
            let b = format!(
                "Programs with memory that is not encrypted: {}. CranOS has no free place for a new copy, or it cannot read the old one. Start and close such a program, or quit it.",
                (i & 15) + 1
            );
            sample_bytes_tag(a.as_bytes()) ^ sample_bytes_tag(b.as_bytes()).rotate_left(11)
        },
        |i| {
            write_close_mark_text_into(&mut close_buf, &key, slots.iter().copied());
            let h1 = sample_bytes_tag(close_buf.as_bytes());
            write_close_open_copies_msg_into(&mut close_buf, (i & 15) + 1);
            h1 ^ sample_bytes_tag(close_buf.as_bytes()).rotate_left(11)
        },
    );

    // 4. vr_menu + tls + elf_loader + display_topology string formatting
    let mut fmt_buf = String::with_capacity(128);
    let mut tls_host = TlsHostBuf::new();
    let bad_err = Ring3ElfBoundsError {
        index: 1,
        executable: true,
        mapped_va: 0x0080_0002_0000,
        mem_sz: 4096,
        region_start: 0x0080_0000_0100,
        region_end: 0x0080_0001_0000,
    };
    run_abab(
        "vr_menu_tls_elf_and_topo_err_fmt",
        iters,
        |i| {
            let w = 1920u32 + ((i & 3) as u32) * 640;
            let a = format!("Bare-metal CranOS desktop ({w}x1080)");
            let b = format!("Ethernet / LAN: 192.168.1.{}:9944", (i & 255) as u8);
            let c = String::from("api.cranos.local");
            let d = format!(
                "PT_LOAD[{}] exec {:#x}+{} outside Ring-3 code region [{:#x}..{:#x})",
                bad_err.index,
                bad_err.mapped_va,
                bad_err.mem_sz,
                bad_err.region_start,
                bad_err.region_end
            );
            sample_bytes_tag(a.as_bytes())
                ^ sample_bytes_tag(b.as_bytes()).rotate_left(7)
                ^ sample_bytes_tag(c.as_bytes()).rotate_left(13)
                ^ sample_bytes_tag(d.as_bytes()).rotate_left(19)
        },
        |i| {
            let w = 1920u32 + ((i & 3) as u32) * 640;
            write_vr_desktop_label_into(&mut fmt_buf, w, 1080);
            let h1 = sample_bytes_tag(fmt_buf.as_bytes());
            write_vr_lan_label_into(&mut fmt_buf, [192, 168, 1, (i & 255) as u8], 9944);
            let h2 = sample_bytes_tag(fmt_buf.as_bytes()).rotate_left(7);
            tls_host.set("api.cranos.local");
            let h3 = sample_bytes_tag(tls_host.as_str().unwrap_or("").as_bytes()).rotate_left(13);
            write_ring3_elf_bounds_err_into(&mut fmt_buf, &bad_err);
            h1 ^ h2 ^ h3 ^ sample_bytes_tag(fmt_buf.as_bytes()).rotate_left(19)
        },
    );

    // 5. svm_mmio balloon PFN 256-entry batch decode + image path formatting
    let pfn_bytes: Vec<u8> = (0..1024).map(|k| (k as u8).wrapping_mul(3)).collect();
    let vols = ["ntfs2", "vol0", "data1", "home3"];
    let imgs = ["pkg_chrome", "pkg_firefox", "pkg_steam", "pkg_vscode"];
    let mut leg_pfn = [0u32; 256];
    let mut opt_pfn = [0u32; 256];
    let mut path_buf = String::with_capacity(64);
    run_abab(
        "svm_mmio_balloon_pfn_and_img_path",
        iters,
        |i| {
            let n = legacy_decode_le_u32(black_box(&pfn_bytes), &mut leg_pfn);
            let vol = black_box(vols[i & 3]);
            let img = black_box(imgs[(i >> 2) & 3]);
            let p = format!("/{vol}/cranos/images/{img}.img");
            (n as u64) ^ u64::from(leg_pfn[i & 255]) ^ sample_bytes_tag(p.as_bytes())
        },
        |i| {
            let n = decode_le_u32_batch(black_box(&pfn_bytes), &mut opt_pfn);
            let vol = black_box(vols[i & 3]);
            let img = black_box(imgs[(i >> 2) & 3]);
            write_storage_image_path_into(&mut path_buf, vol, img);
            (n as u64) ^ u64::from(opt_pfn[i & 255]) ^ sample_bytes_tag(path_buf.as_bytes())
        },
    );
}
