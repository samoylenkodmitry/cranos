#![deny(unsafe_code)]

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::fmt::Write as _;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::kernel_cfg_winbase_hotpath::{
    InlineSmallText, UefiProcessorsStatusView, write_uefi_processors_status_json_fmt,
};
use cranos_runtime::kernel_mmio_snap_tls_hotpath::write_stored_guest_describe_into;
use cranos_runtime::kernel_pass3_svm_uefi_hw_hotpath::{
    DesiredMsiRoute, HdaSetupVerbBuf, InlineDesiredMsiRoutes, InlinePciAddrList, MsiRouteKey,
    MsiSlotBinding, PciInterruptCaps, find_msi_slot, format_uefi_processors_status_json_into_stack,
    hda_amp_gain_step_from_cap, hda_dac_volume_gain_step, is_normal_uefi_shutdown_reason,
    next_page_chunk_len, parse_pci_interrupt_caps, reconcile_msi_slot_bindings,
    with_stored_guest_describe, with_uefi_processors_status_json, write_hex_lower_bytes_into,
};
use cranos_runtime::kernel_svm_smp_uefi_hotpath::push_hex_byte_lower;
use cranos_runtime::pci_passthrough::{
    MsiCapSpec, MsixCapSpec, PCI_CAP_ID_MSI, PCI_CAP_ID_MSIX, PciAddress,
};

struct CountingAlloc;

thread_local! {
    static COUNTING: Cell<bool> = const { Cell::new(false) };
    static ALLOC_CALLS: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
    static REALLOC_CALLS: Cell<usize> = const { Cell::new(0) };
}

#[allow(unsafe_code)]
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if COUNTING.with(Cell::get) {
            ALLOC_CALLS.with(|c| c.set(c.get() + 1));
            ALLOC_BYTES.with(|b| b.set(b.get() + layout.size()));
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if COUNTING.with(Cell::get) {
            REALLOC_CALLS.with(|c| c.set(c.get() + 1));
            ALLOC_BYTES.with(|b| b.set(b.get() + new_size));
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize, usize) {
    ALLOC_CALLS.with(|c| c.set(0));
    ALLOC_BYTES.with(|b| b.set(0));
    REALLOC_CALLS.with(|r| r.set(0));
    COUNTING.with(|g| g.set(true));
    let out = f();
    COUNTING.with(|g| g.set(false));
    (
        out,
        ALLOC_CALLS.with(Cell::get),
        ALLOC_BYTES.with(Cell::get),
        REALLOC_CALLS.with(Cell::get),
    )
}

fn lcg_next(state: &mut u64) -> u64 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    *state
}

fn baseline_parse_interrupt_caps(cfg: &[u8; 256]) -> PciInterruptCaps {
    let status = u16::from_le_bytes([cfg[0x06], cfg[0x07]]);
    if (status & (1 << 4)) == 0 {
        return PciInterruptCaps::default();
    }
    let mut msi = None;
    let mut msix = None;
    let mut ptr = cfg[0x34] & 0xFC;
    for _ in 0..48 {
        if ptr < 0x40 || (ptr as usize) + 4 > 256 {
            break;
        }
        let id = cfg[ptr as usize];
        let next = cfg[ptr as usize + 1] & 0xFC;
        if id == PCI_CAP_ID_MSI && msi.is_none() {
            let ctrl = u16::from_le_bytes([cfg[ptr as usize + 2], cfg[ptr as usize + 3]]);
            msi = Some(MsiCapSpec {
                cap_offset: ptr,
                is_64bit: (ctrl & (1 << 7)) != 0,
                per_vector_masking: (ctrl & (1 << 8)) != 0,
                max_vectors_log2: ((ctrl >> 1) & 0x07) as u8,
            });
        } else if id == PCI_CAP_ID_MSIX && msix.is_none() && (ptr as usize) + 12 <= 256 {
            let ctrl = u16::from_le_bytes([cfg[ptr as usize + 2], cfg[ptr as usize + 3]]);
            let table_reg = u32::from_le_bytes([
                cfg[ptr as usize + 4],
                cfg[ptr as usize + 5],
                cfg[ptr as usize + 6],
                cfg[ptr as usize + 7],
            ]);
            let pba_reg = u32::from_le_bytes([
                cfg[ptr as usize + 8],
                cfg[ptr as usize + 9],
                cfg[ptr as usize + 10],
                cfg[ptr as usize + 11],
            ]);
            msix = Some(MsixCapSpec {
                cap_offset: ptr,
                table_size: (ctrl & 0x07FF) + 1,
                table_bar: (table_reg & 0x07) as u8,
                table_offset: table_reg & !0x07,
                pba_bar: (pba_reg & 0x07) as u8,
                pba_offset: pba_reg & !0x07,
            });
        }
        if next == 0 || next == ptr {
            break;
        }
        ptr = next;
    }
    PciInterruptCaps { msi, msix }
}

fn baseline_reconcile_msi_slots(
    slots: &mut [Option<MsiSlotBinding>; 16],
    desired: &[DesiredMsiRoute],
) -> u32 {
    let mut clear_mask = 0u32;
    for (slot, entry) in slots.iter_mut().enumerate() {
        let Some(existing) = *entry else {
            continue;
        };
        match desired.iter().find(|r| r.key == existing.key) {
            Some(r)
                if r.guest_vector == existing.guest_vector
                    && r.guest_dest == existing.guest_dest
                    && r.guest_logical == existing.guest_logical => {}
            Some(r) => {
                clear_mask |= 1u32 << slot;
                *entry = Some(MsiSlotBinding {
                    key: existing.key,
                    guest_vector: r.guest_vector,
                    guest_dest: r.guest_dest,
                    guest_logical: r.guest_logical,
                });
            }
            None => {
                clear_mask |= 1u32 << slot;
                *entry = None;
            }
        }
    }
    for &r in desired {
        if slots.iter().any(|b| b.is_some_and(|b| b.key == r.key)) {
            continue;
        }
        if let Some(free_slot) = slots.iter().position(|b| b.is_none()) {
            clear_mask |= 1u32 << free_slot;
            slots[free_slot] = Some(MsiSlotBinding {
                key: r.key,
                guest_vector: r.guest_vector,
                guest_dest: r.guest_dest,
                guest_logical: r.guest_logical,
            });
        }
    }
    clear_mask
}

fn baseline_format_uefi_processors_fmt(view: &UefiProcessorsStatusView<'_>) -> String {
    struct Wrapper<'a>(&'a UefiProcessorsStatusView<'a>);
    impl core::fmt::Display for Wrapper<'_> {
        fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
            write_uefi_processors_status_json_fmt(f, self.0)
        }
    }
    let mut out = String::with_capacity(384);
    let _ = write!(&mut out, "{}", Wrapper(view));
    out
}

fn sim_translate_4level(page_table: &[u64; 256], va: u64) -> Option<u64> {
    let page_idx = ((va >> 12) & 0xFF) as usize;
    // Simulate a 4-level page-table walk touching 4 dependent table slots.
    let mut acc = page_table[page_idx];
    if acc == 0 {
        return None;
    }
    for lvl in 1..4 {
        let next_idx = ((acc as usize).wrapping_add(lvl * 17)) & 0xFF;
        acc = page_table[next_idx] ^ (acc.rotate_left(7));
    }
    let phys_page = page_table[page_idx] & !0xFFF;
    let _ = black_box(acc);
    Some(phys_page | (va & 0xFFF))
}

#[test]
fn parity_uefi_processors_stored_hex_page_walk_and_hda() {
    let preps = [
        "",
        "stored",
        "Windows ended before it was ready: timeout",
        "quote\"slash\\nl\ncr\rtab\tbs\x08ff\x0cctrl\x00\x01\x1futf8_Привет",
        &"x".repeat(220),
        &"a\"\\b\n".repeat(120),
    ];
    for &count in &[None, Some(1), Some(4), Some(16)] {
        for &stored in &[None, Some(1), Some(8)] {
            for &setting in &[1usize, 4, 8] {
                for &guest_aps in &[0usize, 1, 2, 3, 6] {
                    for &prep in &preps {
                        let view = UefiProcessorsStatusView {
                            count,
                            stored,
                            setting,
                            next: if setting > 1 && guest_aps < 3 {
                                1
                            } else {
                                setting
                            },
                            guest_aps,
                            preparation: prep,
                            lock_waits: 123_456,
                            lock_wait_us: 78_910,
                            longest_lock_wait_us: 4321,
                        };
                        let baseline = baseline_format_uefi_processors_fmt(&view);
                        let fast = with_uefi_processors_status_json(&view, |s| String::from(s));
                        assert_eq!(fast.as_str(), baseline.as_str());
                        if prep.len() <= 50 {
                            let mut stack = [0u8; 384];
                            let n =
                                format_uefi_processors_status_json_into_stack(&mut stack, &view)
                                    .expect("normal payload should stay on stack");
                            assert_eq!(core::str::from_utf8(&stack[..n]).unwrap(), baseline);
                        }
                    }
                }
            }
        }
    }

    // StoredGuest::describe exact parity (short inline + long spill)
    let tags = [
        "",
        "vol0:/cranos/win11.img@deadbeef01234567",
        &"nvme:serial:model:ns1:1234567890:".repeat(10),
    ];
    for &tag in &tags {
        let mut baseline = String::new();
        write_stored_guest_describe_into(&mut baseline, 4, 512, 4096, 1024, tag);
        let fast = with_stored_guest_describe(4, 512, 4096, 1024, tag, |s| String::from(s));
        assert_eq!(fast.as_str(), baseline.as_str());
    }

    // Hex formatter parity + dirty-buffer overwrite
    let all_bytes: Vec<u8> = (0u8..=255).collect();
    let mut fast_hex = String::from("dirty-prefix-must-be-cleared");
    let mut base_hex = String::new();
    for &b in &all_bytes {
        push_hex_byte_lower(&mut base_hex, b);
    }
    write_hex_lower_bytes_into(&mut fast_hex, &all_bytes);
    assert_eq!(fast_hex, base_hex);
    write_hex_lower_bytes_into(&mut fast_hex, &[]);
    assert!(fast_hex.is_empty());

    // Normal shutdown reason predicate
    for ok in ["", "stopped by user", "timeout", "ACPI S5 shutdown"] {
        assert!(is_normal_uefi_shutdown_reason(ok));
    }
    for err in [
        "cow_overlay_full",
        "host_memory_low",
        "Windows stands still",
        "stored",
    ] {
        assert!(!is_normal_uefi_shutdown_reason(err));
    }

    // Page-walk chunking exact equivalence across page boundaries and unmapped holes
    let mut pt = [0u64; 256];
    let mut ram = vec![0u8; 4096 * 16];
    for (i, b) in ram.iter_mut().enumerate() {
        *b = ((i * 37 + 13) & 0xFF) as u8;
    }
    for (p, slot) in pt.iter_mut().enumerate().take(16) {
        if p != 5 {
            *slot = (p as u64) * 4096 + 1;
        }
    }
    for start_va in [
        0x0000u64, 0x0FF0, 0x0FF8, 0x0FFF, 0x4FF0, // crosses into unmapped page 5!
        0x5000, // starts on unmapped page 5!
        0x3FC0,
    ] {
        let mut base = [0u8; 64];
        let mut base_len = 0usize;
        for i in 0..64usize {
            let va = start_va.wrapping_add(i as u64);
            let Some(gpa) = sim_translate_4level(&pt, va) else {
                break;
            };
            let Some(&b) = ram.get(gpa as usize) else {
                break;
            };
            base[base_len] = b;
            base_len += 1;
        }
        let mut fast = [0u8; 64];
        let mut fast_len = 0usize;
        while fast_len < 64 {
            let cur_va = start_va.wrapping_add(fast_len as u64);
            let chunk = next_page_chunk_len(cur_va, 64 - fast_len);
            let Some(gpa_base) = sim_translate_4level(&pt, cur_va) else {
                break;
            };
            let mut stopped = false;
            for i in 0..chunk {
                let Some(&b) = ram.get((gpa_base + i as u64) as usize) else {
                    stopped = true;
                    break;
                };
                fast[fast_len] = b;
                fast_len += 1;
            }
            if stopped {
                break;
            }
        }
        assert_eq!(fast_len, base_len, "start_va={start_va:#x}");
        assert_eq!(&fast[..fast_len], &base[..base_len]);
    }

    // HDA setup verb buffer inline -> spill -> clear
    let mut verbs = HdaSetupVerbBuf::new();
    for i in 0..64u32 {
        verbs.push(i as u8, 0x70500 + i);
    }
    assert!(verbs.is_inline());
    assert_eq!(verbs.len(), 64);
    verbs.push(64, 0x3B07F);
    assert!(!verbs.is_inline());
    assert_eq!(verbs.len(), 65);
    assert_eq!(verbs.get(0), Some((0, 0x70500)));
    assert_eq!(verbs.get(64), Some((64, 0x3B07F)));
    assert_eq!(verbs.get(65), None);
    verbs.clear();
    assert!(verbs.is_empty());

    // HDA amp gain & DAC volume exact parity
    assert_eq!(hda_amp_gain_step_from_cap(0, true), 0);
    assert_eq!(hda_amp_gain_step_from_cap((0x40 << 8) | 0x20, false), 0x20);
    assert_eq!(hda_amp_gain_step_from_cap((0x10 << 8) | 0x30, false), 0x10);
    assert_eq!(hda_amp_gain_step_from_cap(0x40 << 8, true), 0x20);
    assert_eq!(hda_amp_gain_step_from_cap(0x40 << 8, false), 0);
    assert_eq!(hda_dac_volume_gain_step(0, 100), 0);
    assert_eq!(hda_dac_volume_gain_step(0x57, 100), 0x57);
    assert_eq!(hda_dac_volume_gain_step(0x57, 50), (0x57 * 50) / 100);
    assert_eq!(hda_dac_volume_gain_step(0x57, 0), 0);

    // InlinePciAddrList<8>
    let mut allow = InlinePciAddrList::<8>::new();
    for f in 0..8u8 {
        assert!(allow.push(PciAddress {
            bus: 7,
            dev: 0,
            func: f
        }));
    }
    assert!(!allow.push(PciAddress {
        bus: 7,
        dev: 1,
        func: 0
    }));
    assert_eq!(allow.len(), 8);
    assert!(allow.contains(&PciAddress {
        bus: 7,
        dev: 0,
        func: 3
    }));
    assert!(!allow.contains(&PciAddress {
        bus: 0,
        dev: 1,
        func: 0
    }));
}

#[test]
fn adversarial_probes_over_650_fail_closed() {
    let mut rng = 0x9E37_79B9_7F4A_7C15u64;
    let mut probes = 0usize;

    // 1. 220 adversarial PCI capability headers (cycles, truncated MSI-X, OOB ptrs, random noise)
    for case in 0..220usize {
        let mut cfg = [0u8; 256];
        for b in &mut cfg {
            *b = (lcg_next(&mut rng) >> 56) as u8;
        }
        match case % 6 {
            0 => {
                // Status cap-list bit clear: MUST return (None, None)
                cfg[0x06] &= !(1 << 4);
            }
            1 => {
                // Direct 2-node cycle 0x50 <-> 0x60 without MSI/MSI-X
                cfg[0x06] |= 1 << 4;
                cfg[0x34] = 0x50;
                cfg[0x50] = 0x10;
                cfg[0x51] = 0x60;
                cfg[0x60] = 0x10;
                cfg[0x61] = 0x50;
            }
            2 => {
                // Truncated MSI-X at 0xF8 (only 8 bytes left, needs 12)
                cfg[0x06] |= 1 << 4;
                cfg[0x34] = 0xF8;
                cfg[0xF8] = PCI_CAP_ID_MSIX;
                cfg[0xF9] = 0;
            }
            3 => {
                // Valid MSI at 0x68 followed by valid MSI-X at 0x80
                cfg[0x06] |= 1 << 4;
                cfg[0x34] = 0x68;
                cfg[0x68] = PCI_CAP_ID_MSI;
                cfg[0x69] = 0x80;
                cfg[0x80] = PCI_CAP_ID_MSIX;
                cfg[0x81] = 0x00;
            }
            4 => {
                // Pointer below 0x40
                cfg[0x06] |= 1 << 4;
                cfg[0x34] = (case as u8) & 0x3C;
            }
            _ => {
                // Fully fuzzed capability chain
                cfg[0x06] |= 1 << 4;
            }
        }
        let fast = parse_pci_interrupt_caps(&cfg);
        let base = baseline_parse_interrupt_caps(&cfg);
        assert_eq!(fast, base, "PCI cap mismatch on probe {case}");
        if case % 6 == 0 || case % 6 == 1 || case % 6 == 4 {
            assert_eq!(fast, PciInterruptCaps::default());
        }
        if case % 6 == 2 {
            assert!(fast.msix.is_none());
        }
        probes += 1;
    }

    // 2. 220 adversarial MSI/MSI-X reconciliation churn transitions (including duplicates & >64 routes)
    let mut fast_slots: [Option<MsiSlotBinding>; 16] = [None; 16];
    let mut base_slots: [Option<MsiSlotBinding>; 16] = [None; 16];
    for case in 0..220usize {
        let count = if case % 25 == 0 {
            72 // exercises spill > 64 + saturation > 16
        } else {
            (lcg_next(&mut rng) as usize) % 24
        };
        let mut desired = InlineDesiredMsiRoutes::<64>::new();
        for _ in 0..count {
            let func = ((lcg_next(&mut rng) >> 8) & 3) as u8;
            let is_msix = (lcg_next(&mut rng) & 1) != 0;
            let entry = if is_msix {
                Some(((lcg_next(&mut rng) >> 12) % 20) as u16)
            } else {
                None
            };
            desired.push(DesiredMsiRoute {
                key: MsiRouteKey {
                    guest_addr: PciAddress {
                        bus: 0,
                        dev: 1,
                        func,
                    },
                    entry_idx: entry,
                },
                guest_vector: 0x20 + ((lcg_next(&mut rng) >> 16) % 220) as u8,
                guest_dest: ((lcg_next(&mut rng) >> 24) & 0x0F) as u8,
                guest_logical: (lcg_next(&mut rng) & 2) != 0,
            });
        }
        assert_eq!(desired.is_inline(), count <= 64);
        let fast_clear = reconcile_msi_slot_bindings(&mut fast_slots, desired.as_slice());
        let base_clear = baseline_reconcile_msi_slots(&mut base_slots, desired.as_slice());
        assert_eq!(fast_slots, base_slots, "slot mismatch on probe {case}");
        assert_eq!(
            fast_clear, base_clear,
            "clear_pending_mask mismatch on probe {case}"
        );
        // Verify unchanged steady-state re-apply produces clear_mask == 0!
        let steady_clear = reconcile_msi_slot_bindings(&mut fast_slots, desired.as_slice());
        assert_eq!(steady_clear, 0, "steady re-reconcile must clear 0 latches");
        let _ = baseline_reconcile_msi_slots(&mut base_slots, desired.as_slice());
        probes += 1;
    }

    // 3. 128 HDA amp/volume bit-pattern bounds probes
    for case in 0..128usize {
        let cap = if case == 0 {
            u32::MAX
        } else {
            lcg_next(&mut rng) as u32
        };
        let g0 = hda_amp_gain_step_from_cap(cap, false);
        let g1 = hda_amp_gain_step_from_cap(cap, true);
        assert!(g0 <= 0x7F && g1 <= 0x7F);
        let nsteps = lcg_next(&mut rng) as u32;
        let pct = if case == 1 {
            u32::MAX
        } else {
            (lcg_next(&mut rng) as u32) % 256
        };
        let dv = hda_dac_volume_gain_step(nsteps, pct);
        assert!(dv <= 0x7F);
        probes += 1;
    }

    // 4. 128 page-chunk + InlineUtf8Buf boundary probes
    for case in 0..128usize {
        let va = match case {
            0 => u64::MAX,
            1 => u64::MAX - 15,
            2 => 0,
            _ => lcg_next(&mut rng),
        };
        let rem = match case {
            0 => 0,
            1 => usize::MAX,
            _ => ((lcg_next(&mut rng) as usize) % 16_384) + 1,
        };
        let chunk = next_page_chunk_len(va, rem);
        if rem == 0 {
            assert_eq!(chunk, 0);
        } else {
            assert!((1..=4096).contains(&chunk) && chunk <= rem);
            assert!(((va as usize) & 0xFFF) + chunk <= 4096);
        }
        let ch_bytes = [(case as u8) & 0x7F];
        let s = core::str::from_utf8(&ch_bytes).unwrap_or("");
        let view = UefiProcessorsStatusView {
            count: Some(1),
            stored: None,
            setting: 1,
            next: 1,
            guest_aps: 4,
            preparation: s,
            lock_waits: 0,
            lock_wait_us: 0,
            longest_lock_wait_us: 0,
        };
        let base = baseline_format_uefi_processors_fmt(&view);
        with_uefi_processors_status_json(&view, |got| assert_eq!(got, base));
        probes += 1;
    }

    assert!(probes >= 650, "expected >=650 probes, got {probes}");
}

#[test]
fn steady_state_hot_loop_zero_alloc_canary_verified() {
    // Hardened 64B Box allocation canary (wrapping the Box itself in black_box).
    let (canary_byte, c_calls, c_bytes, _) = measure_allocs(|| {
        let bx = Box::new([0xA5u8; 64]);
        let bx = black_box(bx);
        black_box(bx[0])
    });
    assert_eq!(canary_byte, 0xA5);
    assert!(
        c_calls >= 1 && c_bytes >= 64,
        "allocation canary failed: calls={c_calls} bytes={c_bytes}"
    );

    let view = UefiProcessorsStatusView {
        count: Some(4),
        stored: Some(4),
        setting: 4,
        next: 4,
        guest_aps: 8,
        preparation: "stored",
        lock_waits: 912,
        lock_wait_us: 14_500,
        longest_lock_wait_us: 230,
    };
    let mut cfg = [0u8; 256];
    cfg[0x06] = 1 << 4;
    cfg[0x34] = 0x60;
    cfg[0x60] = PCI_CAP_ID_MSI;
    cfg[0x61] = 0x80;
    cfg[0x62] = 0x80;
    cfg[0x80] = PCI_CAP_ID_MSIX;
    cfg[0x81] = 0x00;
    cfg[0x82] = 0x0F;
    cfg[0x84] = 0x00;
    cfg[0x85] = 0x20;

    let mut hex_buf = String::with_capacity(64);
    let sample_code = [
        0x48u8, 0x89, 0xE5, 0x53, 0x48, 0x83, 0xEC, 0x28, 0x90, 0xC3, 0, 1, 2, 3, 4, 5,
    ];
    let mut slots: [Option<MsiSlotBinding>; 16] = [None; 16];
    let mut desired = InlineDesiredMsiRoutes::<32>::new();
    let mut allow = InlinePciAddrList::<8>::new();
    let mut verbs = HdaSetupVerbBuf::new();

    let (checksum, allocs, bytes, reallocs) = measure_allocs(|| {
        let mut acc = 0u64;
        for i in 0..10_000u64 {
            acc = acc.wrapping_add(with_uefi_processors_status_json(black_box(&view), |s| {
                s.len() as u64
            }));

            acc = acc.wrapping_add(with_stored_guest_describe(
                4,
                512,
                4096,
                1024,
                "vol0:/cranos/win11.img@0123456789abcdef",
                |s| s.len() as u64,
            ));

            acc = acc.wrapping_add(u64::from(is_normal_uefi_shutdown_reason("stopped by user")));

            write_hex_lower_bytes_into(&mut hex_buf, black_box(&sample_code));
            acc = acc.wrapping_add(hex_buf.len() as u64);

            acc = acc.wrapping_add(next_page_chunk_len(0xFFFF_8000_0000_0FF0 + i, 64) as u64);

            let caps = parse_pci_interrupt_caps(black_box(&cfg));
            acc = acc.wrapping_add(u64::from(caps.msix.map_or(0, |m| m.table_size)));

            desired.clear();
            for e in 0..8u16 {
                desired.push(DesiredMsiRoute {
                    key: MsiRouteKey {
                        guest_addr: PciAddress {
                            bus: 0,
                            dev: 1,
                            func: 0,
                        },
                        entry_idx: Some(e),
                    },
                    guest_vector: 0x40 + (e as u8) + ((i & 1) as u8),
                    guest_dest: 0,
                    guest_logical: false,
                });
            }
            let cleared = reconcile_msi_slot_bindings(&mut slots, desired.as_slice());
            let found = find_msi_slot(&slots, desired.as_slice()[3].key).unwrap_or(0);
            acc = acc.wrapping_add(u64::from(cleared) + found as u64);

            allow = InlinePciAddrList::new();
            let _ = allow.push(PciAddress {
                bus: 7,
                dev: 0,
                func: 0,
            });
            acc = acc.wrapping_add(u64::from(allow.contains(&PciAddress {
                bus: 7,
                dev: 0,
                func: 0,
            })));

            verbs.clear();
            for v in 0..32u32 {
                verbs.push(v as u8, 0x70500 + v);
            }
            acc = acc.wrapping_add(
                verbs.len() as u64
                    + u64::from(hda_amp_gain_step_from_cap(0x4020, true))
                    + u64::from(hda_dac_volume_gain_step(0x57, 75)),
            );
        }
        black_box(acc)
    });

    assert_ne!(checksum, 0);
    assert_eq!(
        (allocs, bytes, reallocs),
        (0, 0, 0),
        "steady-state hot loop must perform 0 heap allocations"
    );
}

#[test]
fn paired_abab_release_benchmarks() {
    let iters = if cfg!(debug_assertions) { 500 } else { 50_000 };

    fn run_abab(
        iters: usize,
        name: &str,
        mut base_fn: impl FnMut(usize) -> u64,
        mut opt_fn: impl FnMut(usize) -> u64,
    ) {
        let mut base_times = [0u128; 2];
        let mut opt_times = [0u128; 2];
        let mut base_sum = 0u64;
        let mut opt_sum = 0u64;
        // Warmup
        let _ = black_box(base_fn(iters / 10));
        let _ = black_box(opt_fn(iters / 10));
        for round in 0..2 {
            let t0 = Instant::now();
            base_sum = black_box(base_fn(iters));
            base_times[round] = t0.elapsed().as_nanos();

            let t1 = Instant::now();
            opt_sum = black_box(opt_fn(iters));
            opt_times[round] = t1.elapsed().as_nanos();
        }
        assert_eq!(base_sum, opt_sum, "checksum mismatch in benchmark {name}");
        assert_ne!(base_sum, 0, "zero checksum in benchmark {name}");
        let base_med = base_times[0].min(base_times[1]).max(1);
        let opt_med = opt_times[0].min(opt_times[1]).max(1);
        let speedup = (base_med as f64) / (opt_med as f64);
        println!(
            "ABAB {name}: baseline_ns={base_med} opt_ns={opt_med} speedup={speedup:.2}x checksum={opt_sum:#x}"
        );
    }

    // 1. UEFI processors status JSON: core::fmt + InlineSmallText vs stack format_uefi_processors_status_json_inline
    let view = UefiProcessorsStatusView {
        count: Some(4),
        stored: Some(4),
        setting: 4,
        next: 4,
        guest_aps: 8,
        preparation: "stored",
        lock_waits: 14_231,
        lock_wait_us: 89_102,
        longest_lock_wait_us: 711,
    };
    run_abab(
        iters,
        "uefi_processors_status_json",
        |n| {
            let mut sum = 0u64;
            for i in 0..n {
                let prep = InlineSmallText::<128>::from_str_slice(view.preparation);
                let mut v = view;
                v.preparation = prep.as_str();
                v.lock_waits = view.lock_waits + i as u64;
                let s = baseline_format_uefi_processors_fmt(black_box(&v));
                sum = sum.wrapping_add(s.len() as u64 + u64::from(s.as_bytes()[0]));
            }
            sum
        },
        |n| {
            let mut sum = 0u64;
            for i in 0..n {
                let mut v = view;
                v.lock_waits = view.lock_waits + i as u64;
                sum = sum.wrapping_add(with_uefi_processors_status_json(black_box(&v), |st| {
                    st.len() as u64 + u64::from(st.as_bytes()[0])
                }));
            }
            sum
        },
    );

    // 2. StoredGuest::describe in status_json: heap String vs stack closure
    let tag = "vol0:/cranos/win11.img@a1b2c3d4e5f60708";
    run_abab(
        iters,
        "stored_guest_describe_inline",
        |n| {
            let mut sum = 0u64;
            for i in 0..n {
                let mut s = String::new();
                write_stored_guest_describe_into(&mut s, 4, 512 + (i & 7), 4096, 1024, tag);
                sum = sum.wrapping_add(s.len() as u64 + u64::from(s.as_bytes()[0]));
            }
            sum
        },
        |n| {
            let mut sum = 0u64;
            for i in 0..n {
                sum = sum.wrapping_add(with_stored_guest_describe(
                    4,
                    512 + (i & 7),
                    4096,
                    1024,
                    tag,
                    |st| st.len() as u64 + u64::from(st.as_bytes()[0]),
                ));
            }
            sum
        },
    );

    // 3. PCI MSI/MSI-X slot reconciliation (16 active routes, heap Vec + nested scans vs stack bitmask reconciler)
    let routes_a: Vec<DesiredMsiRoute> = (0..16u16)
        .map(|e| DesiredMsiRoute {
            key: MsiRouteKey {
                guest_addr: PciAddress {
                    bus: 0,
                    dev: 1,
                    func: 0,
                },
                entry_idx: Some(e),
            },
            guest_vector: 0x40 + e as u8,
            guest_dest: 0,
            guest_logical: false,
        })
        .collect();
    run_abab(
        iters,
        "pci_msi_slot_reconcile_16",
        |n| {
            let mut slots = [None; 16];
            let mut sum = 0u64;
            for i in 0..n {
                let mut desired = Vec::new();
                for (idx, r) in routes_a.iter().enumerate() {
                    let mut rr = *r;
                    if idx == (i & 15) {
                        rr.guest_vector ^= 1;
                    }
                    desired.push(rr);
                }
                let mask = baseline_reconcile_msi_slots(&mut slots, &desired);
                sum = sum.wrapping_add(
                    u64::from(mask) + slots[i & 15].map_or(0, |b| u64::from(b.guest_vector)),
                );
            }
            sum
        },
        |n| {
            let mut slots = [None; 16];
            let mut sum = 0u64;
            for i in 0..n {
                let mut desired = InlineDesiredMsiRoutes::<32>::new();
                for (idx, r) in routes_a.iter().enumerate() {
                    let mut rr = *r;
                    if idx == (i & 15) {
                        rr.guest_vector ^= 1;
                    }
                    desired.push(rr);
                }
                let mask = reconcile_msi_slot_bindings(&mut slots, desired.as_slice());
                sum = sum.wrapping_add(
                    u64::from(mask) + slots[i & 15].map_or(0, |b| u64::from(b.guest_vector)),
                );
            }
            sum
        },
    );

    // 4. UEFI apply_debug linear read (16B pre + 16B code + 64B stack + 40B bugcheck = 136B)
    let mut pt = [0u64; 256];
    for (p, slot) in pt.iter_mut().enumerate().take(16) {
        *slot = (p as u64) * 4096 + 1;
    }
    let ram: Vec<u8> = (0..4096 * 16)
        .map(|i| ((i * 29 + 7) & 0xFF) as u8)
        .collect();
    run_abab(
        iters,
        "uefi_debug_linear_read_136b",
        |n| {
            let mut sum = 0u64;
            let mut hex = String::with_capacity(32);
            for i in 0..n {
                let rip = 0x1020u64 + ((i & 0x3F) as u64);
                let rsp = 0x2000u64 + ((i & 0x3F) as u64);
                hex.clear();
                for bi in 0..16u64 {
                    if let Some(gpa) = sim_translate_4level(black_box(&pt), rip + bi) {
                        push_hex_byte_lower(&mut hex, ram[gpa as usize]);
                    }
                }
                sum = sum.wrapping_add(hex.len() as u64 + u64::from(hex.as_bytes()[0]));
                for si in 0..8u64 {
                    let mut q = [0u8; 8];
                    for b in 0..8u64 {
                        if let Some(gpa) = sim_translate_4level(black_box(&pt), rsp + si * 8 + b) {
                            q[b as usize] = ram[gpa as usize];
                        }
                    }
                    sum = sum.wrapping_add(u64::from_le_bytes(q));
                }
            }
            sum
        },
        |n| {
            let mut sum = 0u64;
            let mut hex = String::with_capacity(32);
            for i in 0..n {
                let rip = 0x1020u64 + ((i & 0x3F) as u64);
                let rsp = 0x2000u64 + ((i & 0x3F) as u64);
                let mut code = [0u8; 16];
                let mut copied = 0usize;
                while copied < 16 {
                    let va = rip + copied as u64;
                    let chunk = next_page_chunk_len(va, 16 - copied);
                    let Some(gpa) = sim_translate_4level(black_box(&pt), va) else {
                        break;
                    };
                    code[copied..copied + chunk]
                        .copy_from_slice(&ram[gpa as usize..gpa as usize + chunk]);
                    copied += chunk;
                }
                write_hex_lower_bytes_into(&mut hex, &code[..copied]);
                sum = sum.wrapping_add(hex.len() as u64 + u64::from(hex.as_bytes()[0]));
                let mut stack = [0u8; 64];
                let mut sc = 0usize;
                while sc < 64 {
                    let va = rsp + sc as u64;
                    let chunk = next_page_chunk_len(va, 64 - sc);
                    let Some(gpa) = sim_translate_4level(black_box(&pt), va) else {
                        break;
                    };
                    stack[sc..sc + chunk].copy_from_slice(&ram[gpa as usize..gpa as usize + chunk]);
                    sc += chunk;
                }
                let (qwords, _) = stack[..sc].as_chunks::<8>();
                for ch in qwords {
                    sum = sum.wrapping_add(u64::from_le_bytes(*ch));
                }
            }
            sum
        },
    );

    // 5. HDA setup verb recording (40 verbs): growing Vec::new() vs stack HdaSetupVerbBuf
    run_abab(
        iters,
        "hda_setup_verb_record_40",
        |n| {
            let mut sum = 0u64;
            for i in 0..n {
                let mut v: Vec<(u8, u32)> = Vec::new();
                for k in 0..40u32 {
                    v.push((k as u8, 0x70500 + k + (i as u32 & 7)));
                }
                sum = sum.wrapping_add(u64::from(v[39].1) + v.len() as u64);
            }
            sum
        },
        |n| {
            let mut sum = 0u64;
            for i in 0..n {
                let mut v = HdaSetupVerbBuf::new();
                for k in 0..40u32 {
                    v.push(k as u8, 0x70500 + k + (i as u32 & 7));
                }
                sum = sum.wrapping_add(u64::from(v.get(39).map_or(0, |p| p.1)) + v.len() as u64);
            }
            sum
        },
    );
}
