use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::BTreeSet;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::kernel_core_npt_fat32_hotpath::{
    ClockJsonInput, ExceptionBannerInput, FaultShortInput, InlineKeySet, SLAB_CLASS_SIZES,
    SavedApList, SavedApRecord, fat32_build_lfn_entries_into, fat32_collect_free_in_page,
    fat32_count_free_in_page, fat32_delete_entries, fat32_is_valid_dir_entry, fat32_lfn_checksum,
    fat32_used_entries, format_clock_json, format_exception_banner_stack, format_fault_short,
    slab_class_index, write_clock_json_into, write_exception_banner_into,
    write_fat32_backup_note_into, write_fat32_data_mount_into, write_fat32_write_receipt_into,
    write_fault_short_into,
};

struct CountingAllocator;

thread_local! {
    static TRACK_ALLOCS: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = TRACK_ALLOCS.try_with(|flag| {
            if flag.get() {
                let _ = ALLOC_COUNT.try_with(|c| c.set(c.get().wrapping_add(1)));
                let _ = ALLOC_BYTES.try_with(|b| b.set(b.get().wrapping_add(layout.size())));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let _ = TRACK_ALLOCS.try_with(|flag| {
            if flag.get() {
                let _ = ALLOC_COUNT.try_with(|c| c.set(c.get().wrapping_add(1)));
                let _ = ALLOC_BYTES.try_with(|b| b.set(b.get().wrapping_add(layout.size())));
            }
        });
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = TRACK_ALLOCS.try_with(|flag| {
            if flag.get() {
                let _ = ALLOC_COUNT.try_with(|c| c.set(c.get().wrapping_add(1)));
                let _ = ALLOC_BYTES.try_with(|b| b.set(b.get().wrapping_add(new_size)));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize) {
    TRACK_ALLOCS.with(|flag| flag.set(false));
    ALLOC_COUNT.with(|c| c.set(0));
    ALLOC_BYTES.with(|b| b.set(0));

    TRACK_ALLOCS.with(|flag| flag.set(true));
    let out = f();
    TRACK_ALLOCS.with(|flag| flag.set(false));

    let count = ALLOC_COUNT.with(Cell::get);
    let bytes = ALLOC_BYTES.with(Cell::get);
    (out, count, bytes)
}

fn fnv1a(bytes: &[u8]) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    for &b in bytes {
        h ^= b as u64;
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

#[inline(never)]
fn ref_slab_index(size: usize, align: usize) -> Option<usize> {
    let req = size.max(align);
    for (i, &cls) in SLAB_CLASS_SIZES.iter().enumerate() {
        if req <= cls {
            return Some(i);
        }
    }
    None
}

#[inline(never)]
fn ref_build_lfn_entries(name: &str, short11: &[u8; 11]) -> Vec<[u8; 32]> {
    let mut chars = [0xFFFFu16; 260];
    let mut len = 0usize;
    for u in name.encode_utf16() {
        if len < 255 {
            chars[len] = u;
            len += 1;
        }
    }
    let mut sum = 0u8;
    for &b in short11 {
        sum = sum.rotate_right(1).wrapping_add(b);
    }
    let n_chunks = len.div_ceil(13);
    if !len.is_multiple_of(13) {
        chars[len] = 0x0000;
    }
    let offs = [1usize, 3, 5, 7, 9, 14, 16, 18, 20, 22, 24, 28, 30];
    let mut out = Vec::with_capacity(n_chunks);
    for rev in (0..n_chunks).rev() {
        let mut e = [0u8; 32];
        let ord = (rev + 1) as u8 | if rev + 1 == n_chunks { 0x40 } else { 0 };
        e[0] = ord;
        e[11] = 0x0F;
        e[13] = sum;
        let chunk = &chars[rev * 13..(rev + 1) * 13];
        for (i, &o) in offs.iter().enumerate() {
            e[o..o + 2].copy_from_slice(&chunk[i].to_le_bytes());
        }
        out.push(e);
    }
    out
}

#[test]
fn parity_all_six_kernel_subsystems() {
    // 1. mem.rs O(1) slab_class_index exhaustive parity across 0..=4096 + extreme alignments.
    for size in 0..=4096usize {
        for &align in &[1usize, 8, 16, 32, 64, 128, 512, 2048, 4096] {
            assert_eq!(
                slab_class_index(size, align),
                ref_slab_index(size, align),
                "slab_class_index({size}, {align})"
            );
        }
    }
    assert_eq!(slab_class_index(usize::MAX, 1), None);
    assert_eq!(slab_class_index(1, usize::MAX), None);

    // 2. npt.rs InlineKeySet parity (inline + spill to overflow + duplicate keys).
    for &count in &[0usize, 1, 8, 16, 32, 64, 65, 200] {
        let mut set: InlineKeySet<16> = InlineKeySet::new();
        let mut expected = BTreeSet::new();
        for i in 0..count {
            let k = ((i * 7) % (count.max(1) / 2 + 1)) as u64;
            set.push(k);
            expected.insert(k);
        }
        assert_eq!(set.is_inline(), expected.len() <= 16);
        assert_eq!(set.distinct_count(), expected.len());
    }

    // 3. smp.rs SavedApList capacity and exact ordering parity.
    let mut aps: SavedApList<8> = SavedApList::new();
    assert!(aps.is_empty());
    for i in 0..8u32 {
        assert!(aps.push(SavedApRecord {
            apic_id: i * 2 + 1,
            stack_top: 0x1000_0000 + u64::from(i) * 0x4000,
            tls_base: 0x2000_0000 + u64::from(i) * 0x1000,
            worker_id: i + 1,
        }));
    }
    assert!(!aps.push(SavedApRecord::default()));
    let copy = aps;
    assert_eq!(copy.len(), 8);
    assert_eq!(copy.as_slice(), aps.as_slice());

    // 4. cpu.rs clock_json exact byte parity with format!.
    for &(now_ns, src, first_hz, agrees, timer_hz, hz, ppm, state) in &[
        (0u64, "", 0u64, false, 0u64, 0u64, 0i64, "uncalibrated"),
        (
            123_456_789_012,
            "CPUID 0x15",
            3_500_000_000,
            true,
            3_579_545,
            3_500_001_200,
            -342,
            "locked",
        ),
        (
            u64::MAX,
            "ACPI PM",
            u64::MAX,
            true,
            14_318_180,
            4_200_000_000,
            i64::MIN,
            "corrected",
        ),
    ] {
        let input = ClockJsonInput {
            now_ns,
            source: src,
            first_hz,
            first_agrees: agrees,
            timer_hz,
            hz,
            first_error_ppm: ppm,
            state,
        };
        let expected = format!(
            "{{\"now_ns\":{now_ns},\"source\":\"{src}\",\"first_hz\":{first_hz},\"first_agrees\":{agrees},\"timer_hz\":{timer_hz},\"hz\":{hz},\"first_error_ppm\":{ppm},\"state\":\"{state}\"}}"
        );
        assert_eq!(format_clock_json(&input), expected);
    }

    // 5. idt.rs FaultInfo::format_short & fatal exception banner exact byte parity.
    for &(vname, vec, err, rip, cr2, rsp, rax, rbx, rcx, rdx, rdi, rsi) in &[
        (
            "#PF Page Fault",
            14u64,
            0x2u64,
            0xFFFF_8000_0012_3456u64,
            0xDEAD_BEEF_CAFE_0000u64,
            0xFFFF_8000_0040_0000u64,
            0u64,
            1u64,
            0x1234u64,
            u64::MAX,
            0x42u64,
            0x84u64,
        ),
        (
            "#TIMEOUT Preemptive Time-Slice Limit",
            0x40,
            0,
            0,
            0,
            0,
            u64::MAX,
            0,
            u64::MAX,
            0,
            0,
            u64::MAX,
        ),
    ] {
        let f_in = FaultShortInput {
            vector_name: vname,
            vector: vec,
            error_code: err,
            rip,
            cr2,
            rax,
            rdi,
            rsi,
        };
        let f_exp = format!(
            "{vname} (vec={vec} err={err:#x}) RIP={rip:#018x} CR2={cr2:#018x} RAX={rax:#x} RDI={rdi:#x} RSI={rsi:#x}"
        );
        assert_eq!(format_fault_short(&f_in), f_exp);

        let b_in = ExceptionBannerInput {
            name: vname,
            vector: vec,
            rip,
            error_code: err,
            cr2,
            rsp,
            rax,
            rbx,
            rcx,
            rdx,
        };
        let b_exp = format!(
            "CPU EXCEPTION: {vname} (VEC={vec})\nRIP={rip:#018x} ERR={err:#x}\nCR2={cr2:#018x} RSP={rsp:#018x}\nRAX={rax:#x} RBX={rbx:#x} RCX={rcx:#x} RDX={rdx:#x}"
        );
        let mut stack = [0u8; 320];
        assert_eq!(format_exception_banner_stack(&b_in, &mut stack), b_exp);
        let mut s = String::new();
        write_exception_banner_into(&b_in, &mut s);
        assert_eq!(s, b_exp);
    }

    // 6. fat32.rs LFN encoding, FAT scan/collect, dir slot helpers, and receipt formatters.
    let short11 = *b"CRANOS~1CFG";
    for name in [
        "a",
        "exactly13char",
        "exactly_26_characters_long",
        "long_kernel_config_file_2026_v2.cfg",
        "unic\u{00F6}de_\u{1F680}_file.dat",
        &"x".repeat(255),
    ] {
        let expected = ref_build_lfn_entries(name, &short11);
        let mut stack_out = [[0u8; 32]; 20];
        let n = fat32_build_lfn_entries_into(name, &short11, &mut stack_out);
        assert_eq!(
            n,
            expected.len(),
            "LFN count mismatch for len={}",
            name.len()
        );
        assert_eq!(&stack_out[..n], expected.as_slice(), "LFN byte mismatch");
    }

    // FAT32 free count & collection parity (including base=0 skipping clusters 0 and 1!).
    let mut fat_page = vec![0u8; 4096];
    for i in 0..1024u32 {
        let val = if i % 5 == 0 {
            0xF000_0000u32 // upper 4 reserved bits set, cluster entry == 0 -> FREE!
        } else {
            0x0000_0002u32 + i
        };
        fat_page[i as usize * 4..i as usize * 4 + 4].copy_from_slice(&val.to_le_bytes());
    }
    let expected_free_base0 = (2..1024u32).filter(|&c| c % 5 == 0).count() as u64;
    assert_eq!(
        fat32_count_free_in_page(0, &fat_page, 1024),
        expected_free_base0
    );
    let expected_free_base1024 = (0..1024u32).filter(|&i| i % 5 == 0).count() as u64;
    assert_eq!(
        fat32_count_free_in_page(1024, &fat_page, 1024),
        expected_free_base1024
    );

    let mut collected = Vec::with_capacity(10);
    assert!(fat32_collect_free_in_page(
        0,
        &fat_page,
        1024,
        10,
        &mut collected
    ));
    assert_eq!(collected, vec![5, 10, 15, 20, 25, 30, 35, 40, 45, 50]);

    // Directory slot helpers parity.
    let mut cluster = vec![0x20u8; 512];
    cluster[0..11].copy_from_slice(b"BOOT    EFI");
    cluster[11] = 0x20;
    cluster[32] = 0xE5;
    cluster[64] = 0x00;
    assert_eq!(fat32_used_entries(&cluster), 2);
    assert!(fat32_is_valid_dir_entry(cluster[0..32].try_into().unwrap()));
    assert!(fat32_is_valid_dir_entry(
        cluster[32..64].try_into().unwrap()
    ));
    fat32_delete_entries(&mut cluster[0..64]);
    assert_eq!(cluster[0], 0xE5);
    assert_eq!(cluster[32], 0xE5);
    assert_eq!(cluster[64], 0x00);

    // FAT32 mount/backup/receipt string parity.
    let mut buf = String::new();
    write_fat32_data_mount_into(7, &mut buf);
    assert_eq!(buf, "/data7");
    buf.clear();
    write_fat32_backup_note_into("LINUX.BAK", 4096, &mut buf);
    assert_eq!(buf, " (backup saved to LINUX.BAK [4096 B])");
    let mut receipt = String::new();
    write_fat32_write_receipt_into(8192, "EFI/cranos/LINUX.CFG", &buf, &mut receipt);
    assert_eq!(
        receipt,
        "wrote 8192 bytes to ESP 'EFI/cranos/LINUX.CFG' with readback verified (backup saved to LINUX.BAK [4096 B])"
    );
}

#[test]
fn adversarial_fail_closed_650_plus_probes() {
    let mut probes = 0usize;

    // 1. Slab index edge/overflow sweep (128 probes).
    let edge_vals = [
        0usize,
        1,
        7,
        8,
        15,
        16,
        17,
        31,
        32,
        33,
        2047,
        2048,
        2049,
        4096,
        usize::MAX / 2,
        usize::MAX,
    ];
    for &s in &edge_vals {
        for &a in &[0usize, 1, 16, 17, 2048, 2049, 4096, usize::MAX] {
            let _ = black_box(slab_class_index(s, a));
            probes += 1;
        }
    }

    // 2. FAT32 malformed / truncated / overflowing inputs (250+ probes).
    for len in 0..64usize {
        let raw = vec![0u8; len];
        let _ = black_box(fat32_count_free_in_page(0, &raw, 1024));
        let _ = black_box(fat32_count_free_in_page(u32::MAX, &raw, 1024));
        let mut out = Vec::new();
        let _ = black_box(fat32_collect_free_in_page(
            u32::MAX - 2,
            &raw,
            1024,
            8,
            &mut out,
        ));
        let _ = black_box(fat32_used_entries(&raw));
        let mut mut_raw = raw;
        fat32_delete_entries(&mut mut_raw);
        probes += 5;
    }

    // 3. FAT32 LFN edge names (empty, 255+, multi-byte UTF-8 / surrogate pairs) & invalid dir entries.
    let mut lfn_out = [[0u8; 32]; 20];
    let short11 = [0xFFu8; 11];
    assert_eq!(fat32_build_lfn_entries_into("", &short11, &mut lfn_out), 0);
    let huge = "\u{1F600}".repeat(200); // 400 UTF-16 code units -> clamped safely to 255 -> 20 entries!
    assert_eq!(
        fat32_build_lfn_entries_into(&huge, &short11, &mut lfn_out),
        20
    );
    probes += 2;

    for b0 in 0..=255u8 {
        let mut slot = [b'A'; 32];
        slot[0] = b0;
        slot[11] = if b0 & 1 == 0 { 0x0F } else { b0 & 0xDF };
        let _ = black_box(fat32_is_valid_dir_entry(&slot));
        probes += 1;
    }

    // 4. Stack banner truncation safety with oversized vector name + inline keyset & SavedApList bounds.
    let giant_name = "E".repeat(400);
    let mut stack = [0u8; 320];
    let truncated = format_exception_banner_stack(
        &ExceptionBannerInput {
            name: &giant_name,
            vector: u64::MAX,
            rip: u64::MAX,
            error_code: u64::MAX,
            cr2: u64::MAX,
            rsp: u64::MAX,
            rax: u64::MAX,
            rbx: u64::MAX,
            rcx: u64::MAX,
            rdx: u64::MAX,
        },
        &mut stack,
    );
    assert!(truncated.len() <= 320);

    let mut ks: InlineKeySet<4> = InlineKeySet::new();
    for i in 0..50u64 {
        ks.push(i ^ 0xAAAA_5555_0000_0000);
        ks.push(i ^ 0xAAAA_5555_0000_0000);
    }
    assert_eq!(ks.distinct_count(), 50);

    let mut ap0: SavedApList<0> = SavedApList::new();
    assert!(!ap0.push(SavedApRecord::default()));
    assert!(ap0.is_empty());
    probes += 3;

    assert!(
        probes >= 650,
        "expected >= 650 adversarial probes, ran {probes}"
    );
}

#[test]
fn zero_alloc_steady_state_12000_ops() {
    // Canary proof: CountingAllocator observes a deliberate heap allocation.
    let (_, canary_cnt, canary_bytes) = measure_allocs(|| {
        let mut v = Vec::<u8>::with_capacity(black_box(128));
        v.push(1u8);
        black_box(v.capacity())
    });
    assert!(
        canary_cnt >= 1 && canary_bytes >= 128,
        "allocator canary failed: cnt={canary_cnt} bytes={canary_bytes}"
    );

    let mut str_buf = String::with_capacity(512);
    let mut stack_banner = [0u8; 320];
    let mut lfn_buf = [[0u8; 32]; 20];
    let short11 = *b"KERNEL~1ELF";
    let fat_page = vec![0u8; 4096];
    let mut free_vec = Vec::with_capacity(64);
    let mut dir_cluster = vec![0x41u8; 4096];
    dir_cluster[4064] = 0;

    // Group 1 (4,000 ops): mem slab_class_index + npt InlineKeySet + smp SavedApList.
    let (acc1, alloc1, bytes1) = measure_allocs(|| {
        let mut acc = 0usize;
        for i in 0..4_000usize {
            acc = acc.wrapping_add(slab_class_index((i * 19) & 4095, 8).unwrap_or(9));
            let mut ks: InlineKeySet<16> = InlineKeySet::new();
            for j in 0..12u64 {
                ks.push((i as u64) + (j & 7));
            }
            acc = acc.wrapping_add(ks.distinct_count());
            let mut aps: SavedApList<16> = SavedApList::new();
            for c in 0..8u32 {
                aps.push(SavedApRecord {
                    apic_id: c,
                    stack_top: 0x1000,
                    tls_base: 0x2000,
                    worker_id: c,
                });
            }
            let snap = aps;
            acc = acc.wrapping_add(snap.len());
        }
        black_box(acc)
    });

    // Group 2 (4,000 ops): cpu clock_json + idt fault_short + stack crash banner.
    let (acc2, alloc2, bytes2) = measure_allocs(|| {
        let mut acc = 0usize;
        for i in 0..4_000u64 {
            str_buf.clear();
            write_clock_json_into(
                &ClockJsonInput {
                    now_ns: 1_000_000 + i,
                    source: "CPUID 0x15",
                    first_hz: 3_500_000_000,
                    first_agrees: true,
                    timer_hz: 3_579_545,
                    hz: 3_500_000_100,
                    first_error_ppm: -12,
                    state: "locked",
                },
                &mut str_buf,
            );
            acc = acc.wrapping_add(str_buf.len());

            str_buf.clear();
            write_fault_short_into(
                &FaultShortInput {
                    vector_name: "#PF Page Fault",
                    vector: 14,
                    error_code: 2,
                    rip: 0xFFFF_8000_0010_0000 + i,
                    cr2: 0xDEAD_0000 + i,
                    rax: i,
                    rdi: i + 1,
                    rsi: i + 2,
                },
                &mut str_buf,
            );
            acc = acc.wrapping_add(str_buf.len());

            let banner = format_exception_banner_stack(
                &ExceptionBannerInput {
                    name: "#GP General Protection Fault",
                    vector: 13,
                    rip: 0xFFFF_8000_0020_0000 + i,
                    error_code: 0,
                    cr2: 0,
                    rsp: 0xFFFF_8000_0030_0000,
                    rax: i,
                    rbx: i + 1,
                    rcx: i + 2,
                    rdx: i + 3,
                },
                &mut stack_banner,
            );
            acc = acc.wrapping_add(banner.len());
        }
        black_box(acc)
    });

    // Group 3 (4,000 ops): fat32 LFN encoding, FAT scan/collect, dir slots, and receipt formatters.
    let (acc3, alloc3, bytes3) = measure_allocs(|| {
        let mut acc = 0usize;
        for i in 0..4_000usize {
            let n = fat32_build_lfn_entries_into(
                "cranos_kernel_snapshot_2026.elf",
                &short11,
                &mut lfn_buf,
            );
            acc = acc.wrapping_add(n);
            acc = acc.wrapping_add(fat32_lfn_checksum(&short11) as usize);
            acc = acc.wrapping_add(fat32_count_free_in_page(0, &fat_page, 1024) as usize);
            free_vec.clear();
            let _ = fat32_collect_free_in_page(0, &fat_page, 1024, 32, &mut free_vec);
            acc = acc.wrapping_add(free_vec.len());
            acc = acc.wrapping_add(fat32_used_entries(&dir_cluster));
            str_buf.clear();
            write_fat32_data_mount_into(i & 7, &mut str_buf);
            write_fat32_backup_note_into("LINUX.BAK", 4096 + i, &mut str_buf);
            write_fat32_write_receipt_into(8192 + i, "EFI/cranos/LINUX.CFG", "", &mut str_buf);
            acc = acc.wrapping_add(str_buf.len());
        }
        black_box(acc)
    });

    assert!(acc1 > 0 && acc2 > 0 && acc3 > 0);
    assert_eq!(
        (alloc1, alloc2, alloc3),
        (0, 0, 0),
        "steady-state heap allocs detected: counts=({alloc1},{alloc2},{alloc3}) bytes=({bytes1},{bytes2},{bytes3})"
    );
    assert_eq!((bytes1, bytes2, bytes3), (0, 0, 0));
}

fn run_abab(
    name: &str,
    iters: usize,
    mut run_legacy: impl FnMut(usize) -> u64,
    mut run_opt: impl FnMut(usize) -> u64,
) -> (f64, f64, usize, usize, u64, u64) {
    let mut leg_ns = 0u128;
    let mut opt_ns = 0u128;
    let mut leg_chk = 0u64;
    let mut opt_chk = 0u64;

    let _ = black_box(run_legacy(0));
    let _ = black_box(run_opt(0));

    let (_, leg_allocs, _) = measure_allocs(|| black_box(run_legacy(1)));
    let (_, opt_allocs, _) = measure_allocs(|| black_box(run_opt(1)));

    for leg in 0..4 {
        let base = leg * iters;
        if leg % 2 == 0 {
            let t0 = Instant::now();
            for i in 0..iters {
                leg_chk = leg_chk.rotate_left(7).wrapping_add(run_legacy(base + i));
            }
            leg_ns += t0.elapsed().as_nanos();

            let t1 = Instant::now();
            for i in 0..iters {
                opt_chk = opt_chk.rotate_left(7).wrapping_add(run_opt(base + i));
            }
            opt_ns += t1.elapsed().as_nanos();
        } else {
            let t1 = Instant::now();
            for i in 0..iters {
                opt_chk = opt_chk.rotate_left(7).wrapping_add(run_opt(base + i));
            }
            opt_ns += t1.elapsed().as_nanos();

            let t0 = Instant::now();
            for i in 0..iters {
                leg_chk = leg_chk.rotate_left(7).wrapping_add(run_legacy(base + i));
            }
            leg_ns += t0.elapsed().as_nanos();
        }
    }

    let total_ops = (iters * 4) as f64;
    let leg_us = (leg_ns as f64) / 1_000.0 / total_ops;
    let opt_us = (opt_ns as f64) / 1_000.0 / total_ops;
    let speedup = leg_us / opt_us.max(1e-9);
    eprintln!(
        "ABAB {name:<32} | legacy={leg_us:8.3} us/op ({leg_allocs:3} allocs) | opt={opt_us:8.3} us/op ({opt_allocs:3} allocs) | speedup={speedup:5.2}x | chk=0x{leg_chk:016X}/0x{opt_chk:016X}"
    );
    (leg_us, opt_us, leg_allocs, opt_allocs, leg_chk, opt_chk)
}

#[test]
fn paired_abab_kernel_core_npt_fat32_benchmarks() {
    // 1. npt.rs estimate_diff_table_pages key dedup (3 heap Vecs + sort/dedup vs InlineKeySet)
    let (_, _, la1, oa1, lc1, oc1) = run_abab(
        "npt_diff_key_dedup_3_levels",
        500,
        |i| {
            let mut pdpt = Vec::new();
            let mut pd = Vec::new();
            let mut pt = Vec::new();
            for k in 0..24u64 {
                pdpt.push((i as u64 + k) & 3);
                pd.push((i as u64 + k) & 7);
                pt.push((i as u64 + k) & 15);
            }
            pdpt.sort_unstable();
            pdpt.dedup();
            pd.sort_unstable();
            pd.dedup();
            pt.sort_unstable();
            pt.dedup();
            (pdpt.len() + pd.len() + pt.len()) as u64
        },
        |i| {
            let mut pdpt: InlineKeySet<16> = InlineKeySet::new();
            let mut pd: InlineKeySet<32> = InlineKeySet::new();
            let mut pt: InlineKeySet<64> = InlineKeySet::new();
            for k in 0..24u64 {
                pdpt.push((i as u64 + k) & 3);
                pd.push((i as u64 + k) & 7);
                pt.push((i as u64 + k) & 15);
            }
            (pdpt.distinct_count() + pd.distinct_count() + pt.distinct_count()) as u64
        },
    );
    assert!(la1 >= 3 && oa1 == 0);
    assert_eq!(lc1, oc1);

    // 2. fat32.rs LFN entry build + flatten (Vec<[u8;32]> + concat() vs stack [[u8;32];20])
    let names = [
        "cranos_kernel_recovery_image_v22.efi",
        "system_telemetry_flight_recorder.json",
        "gpu_shader_cache_turing_rtx2070.spv",
        "container_snapshot_overlay_base_01.img",
    ];
    let short11 = *b"CRANOS~1DAT";
    let mut stack_lfn = [[0u8; 32]; 20];
    let (_, _, la2, oa2, lc2, oc2) = run_abab(
        "fat32_lfn_build_and_flatten",
        500,
        |i| {
            let v = ref_build_lfn_entries(names[i & 3], &short11);
            let flat = v.concat();
            fnv1a(&flat)
        },
        |i| {
            let n = fat32_build_lfn_entries_into(names[i & 3], &short11, &mut stack_lfn);
            let mut h = 0xCBF2_9CE4_8422_2325u64;
            for slot in &stack_lfn[..n] {
                for &b in slot {
                    h ^= b as u64;
                    h = h.wrapping_mul(0x0000_0100_0000_01B3);
                }
            }
            h
        },
    );
    assert!(la2 >= 2 && oa2 == 0);
    assert_eq!(lc2, oc2);

    // 3. cpu.rs clock_json + idt.rs fault_short + crash banner (format! vs zero-alloc writers)
    let mut scratch = String::with_capacity(512);
    let mut banner_stack = [0u8; 320];
    let (_, _, la3, oa3, lc3, oc3) = run_abab(
        "cpu_clock_json_plus_idt_banner",
        500,
        |i| {
            let n = i as u64;
            let s1 = format!(
                "{{\"now_ns\":{},\"source\":\"CPUID 0x15\",\"first_hz\":3500000000,\"first_agrees\":true,\"timer_hz\":3579545,\"hz\":3500000100,\"first_error_ppm\":-12,\"state\":\"locked\"}}",
                1_000_000 + n
            );
            let s2 = format!(
                "CPU EXCEPTION: #PF Page Fault (VEC=14)\nRIP={:#018x} ERR={:#x}\nCR2={:#018x} RSP={:#018x}\nRAX={:#x} RBX={:#x} RCX={:#x} RDX={:#x}",
                0xFFFF_8000_0010_0000u64 + n,
                2u64,
                0xDEAD_0000u64 + n,
                0xFFFF_8000_0030_0000u64,
                n,
                n + 1,
                n + 2,
                n + 3
            );
            fnv1a(s1.as_bytes()) ^ fnv1a(s2.as_bytes())
        },
        |i| {
            let n = i as u64;
            scratch.clear();
            write_clock_json_into(
                &ClockJsonInput {
                    now_ns: 1_000_000 + n,
                    source: "CPUID 0x15",
                    first_hz: 3_500_000_000,
                    first_agrees: true,
                    timer_hz: 3_579_545,
                    hz: 3_500_000_100,
                    first_error_ppm: -12,
                    state: "locked",
                },
                &mut scratch,
            );
            let s2 = format_exception_banner_stack(
                &ExceptionBannerInput {
                    name: "#PF Page Fault",
                    vector: 14,
                    rip: 0xFFFF_8000_0010_0000u64 + n,
                    error_code: 2,
                    cr2: 0xDEAD_0000u64 + n,
                    rsp: 0xFFFF_8000_0030_0000u64,
                    rax: n,
                    rbx: n + 1,
                    rcx: n + 2,
                    rdx: n + 3,
                },
                &mut banner_stack,
            );
            fnv1a(scratch.as_bytes()) ^ fnv1a(s2.as_bytes())
        },
    );
    assert!(la3 >= 2 && oa3 == 0);
    assert_eq!(lc3, oc3);

    // 4. mem.rs slab_class_index (linear 8-class scan vs O(1) leading_zeros over 512 lookups)
    let sizes: Vec<usize> = (0..512).map(|k| ((k * 37) % 2300) + 1).collect();
    let (_, _, la4, oa4, lc4, oc4) = run_abab(
        "mem_slab_class_index_512",
        500,
        |i| {
            let mut acc = 0u64;
            for &sz in &sizes {
                acc = acc
                    .wrapping_mul(31)
                    .wrapping_add(ref_slab_index(sz, 8 + (i & 8)).unwrap_or(9) as u64);
            }
            acc
        },
        |i| {
            let mut acc = 0u64;
            for &sz in &sizes {
                acc = acc
                    .wrapping_mul(31)
                    .wrapping_add(slab_class_index(sz, 8 + (i & 8)).unwrap_or(9) as u64);
            }
            acc
        },
    );
    assert_eq!((la4, oa4), (0, 0));
    assert_eq!(lc4, oc4);

    // 5. fat32.rs 64 KiB FAT page free-cluster scan (branched per-entry le32 vs chunked branchless)
    let mut fat64 = vec![0u8; 64 * 1024];
    for idx in 0..(64 * 1024 / 4) {
        let v: u32 = if idx % 3 == 0 { 0 } else { 0x0000_0005 };
        fat64[idx * 4..idx * 4 + 4].copy_from_slice(&v.to_le_bytes());
    }
    let (_, _, la5, oa5, lc5, oc5) = run_abab(
        "fat32_free_scan_64kib",
        400,
        |i| {
            let base = (i & 3) as u32 * 16_384;
            let entries = 16_384usize;
            let mut free = 0u64;
            for j in 0..entries {
                let cluster = base + j as u32;
                let off = j * 4;
                let v = u32::from_le_bytes([
                    fat64[off],
                    fat64[off + 1],
                    fat64[off + 2],
                    fat64[off + 3],
                ]);
                if cluster >= 2 && (v & 0x0FFF_FFFF) == 0 {
                    free += 1;
                }
            }
            free
        },
        |i| {
            let base = (i & 3) as u32 * 16_384;
            fat32_count_free_in_page(base, &fat64, 16_384)
        },
    );
    assert_eq!((la5, oa5), (0, 0));
    assert_eq!(lc5, oc5);
}
