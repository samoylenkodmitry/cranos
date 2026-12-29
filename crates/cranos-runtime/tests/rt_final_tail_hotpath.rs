use core::alloc::{GlobalAlloc, Layout};
use core::cell::Cell;
use core::fmt::Write as _;
use core::sync::atomic::AtomicU64;
use std::alloc::System;
use std::hint::black_box;
use std::time::Instant;

#[path = "support/guest_ram.rs"]
mod guest;

use cranos_runtime::audio::gaps::{Cause, Causes, KEPT};
use cranos_runtime::audio::mixer::{Mixer, Source};
use cranos_runtime::audio::spare_core::{Counts, LATE_NS, SpareCore};
use cranos_runtime::ended_program::{End, Notice, Panels, is_clean};
use cranos_runtime::file_ops::rules::Hiberfile;
use cranos_runtime::guest_user::{Access, CopyError, PageFault, any_gpa, read, user_gpa, write};
use cranos_runtime::hid_mouse::MouseReport;
use cranos_runtime::intent::MediaType;
use cranos_runtime::lifecycle::{Command, Lifecycle};
use cranos_runtime::page_change::{Changes, Inside, replace};
use cranos_runtime::process::{
    self, FRAME_CAP, IMAGE_START, animation_reply, frame_reply, frame_size, requests_frame,
    window_reply, window_size,
};
use cranos_runtime::program_note::{
    ProgramNote, bytes as note_bytes, change as note_change, decode, decode_into, encode,
    encode_into, use_now,
};
use cranos_runtime::program_types::{
    Opens, ProgramTypes, cannot_open_while_running, cannot_open_while_running_into, opens_of,
    parse_types_into,
};
use cranos_runtime::scheduler::{Budget, Cursor, FrameClock, PERIOD_NS};
use cranos_runtime::serial_fifo::{ConsoleFmtWriter, FifoTx, fifo_burst_from_iir};
use cranos_runtime::service::MAX_REQUESTS;
use cranos_runtime::storage_service::FsKind;
use cranos_runtime::svm_xstate::{
    GUEST_XCR0_SUPPORTED, XSAVE_SIZE_AVX, XSAVE_SIZE_SSE, YMM_HI_OFFSET, YMM_HI_SIZE,
    cpuid_xsave_leaf, filter_cpuid_ext8_ebx, filter_cpuid_leaf1_ecx, filter_cpuid_leaf7_ebx,
    filter_cpuid_leaf7_edx, validate_guest_xsetbv,
};
use cranos_runtime::windows_disk::{CUT_OFF, LOG_BYTES, NOT_CLOSED, UNREADABLE, WindowsDisk};
use guest::{RANGE, ROOT, Ram, WRITABLE_PAGE};

unsafe extern "C" {
    fn sqrtf(x: f32) -> f32;
    fn roundevenf(x: f32) -> f32;
    fn fmaf(a: f32, b: f32, c: f32) -> f32;
    fn ldexpf(x: f32, n: i32) -> f32;
    fn sqrt(x: f64) -> f64;
    fn roundeven(x: f64) -> f64;
    fn fma(a: f64, b: f64, c: f64) -> f64;
    fn ldexp(x: f64, n: i32) -> f64;
}

struct CountingAlloc;

thread_local! {
    static TRACK_THREAD: Cell<bool> = const { Cell::new(false) };
    static ALLOC_CALLS: Cell<usize> = const { Cell::new(0) };
    static REALLOC_CALLS: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

#[allow(unsafe_code)]
unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        if TRACK_THREAD.try_with(Cell::get).unwrap_or(false) {
            let _ = ALLOC_CALLS.try_with(|c| c.set(c.get() + 1));
            let _ = ALLOC_BYTES.try_with(|b| b.set(b.get() + layout.size()));
        }
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        if TRACK_THREAD.try_with(Cell::get).unwrap_or(false) {
            let _ = REALLOC_CALLS.try_with(|c| c.set(c.get() + 1));
            let _ = ALLOC_BYTES.try_with(|b| b.set(b.get() + new_size));
        }
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize, usize) {
    ALLOC_CALLS.with(|c| c.set(0));
    REALLOC_CALLS.with(|c| c.set(0));
    ALLOC_BYTES.with(|b| b.set(0));
    TRACK_THREAD.with(|t| t.set(true));
    let out = f();
    TRACK_THREAD.with(|t| t.set(false));
    (
        out,
        ALLOC_CALLS.with(Cell::get),
        REALLOC_CALLS.with(Cell::get),
        ALLOC_BYTES.with(Cell::get),
    )
}

fn ref_parse_types(text: &str) -> Vec<String> {
    let mut out: Vec<String> = Vec::new();
    for line in text.lines().map(str::trim) {
        let valid = line.len() <= 127
            && line.split('/').count() == 2
            && line.split('/').all(|part| !part.is_empty())
            && line.bytes().all(|b| {
                b.is_ascii_lowercase() || b.is_ascii_digit() || b"!#$&^_.+-/".contains(&b)
            });
        if valid && !out.iter().any(|t| t == line) {
            out.push(String::from(line));
            if out.len() == 512 {
                break;
            }
        }
    }
    out
}

fn ref_windows_disk_is_all_ff(log: &[u8]) -> bool {
    let Some(bytes) = log.get(..LOG_BYTES) else {
        return false;
    };
    let (pages, _) = bytes.as_chunks::<4096>();
    pages.iter().all(|p| p.iter().all(|&b| b == 0xff))
}

fn ref_encode_notes(notes: &[ProgramNote], room: usize) -> Vec<u8> {
    let mut left = room.saturating_sub(5);
    let mut kept: Vec<&ProgramNote> = notes.iter().collect();
    kept.sort_by_key(|note| core::cmp::Reverse((note.prepared, note.used, note.installed)));
    kept.truncate(u8::MAX as usize);
    kept.retain(|note| {
        let n = note_bytes(note.key.len());
        let fits = n <= left;
        left -= if fits { n } else { 0 };
        fits
    });
    if kept.is_empty() {
        return Vec::new();
    }
    let mut out = Vec::from(b"NOTE".as_slice());
    out.push(kept.len() as u8);
    for note in kept {
        out.push(note.key.len() as u8);
        out.extend_from_slice(note.key.as_bytes());
        out.extend_from_slice(&note.version.to_le_bytes());
        out.extend_from_slice(&note.mib.to_le_bytes());
        out.push(if note.prepared { 1 } else { 0 } | if note.installed { 1 << 2 } else { 0 });
        out.extend_from_slice(&note.refused.to_le_bytes());
        out.extend_from_slice(&note.settings.to_le_bytes());
        out.extend_from_slice(&note.used.to_le_bytes());
    }
    out
}

fn make_ntfs_rstr_page(number: u64, nobody: bool, clean: bool) -> [u8; 4096] {
    let mut page = [0u8; 4096];
    page[..4].copy_from_slice(b"RSTR");
    page[24..26].copy_from_slice(&48u16.to_le_bytes());
    page[48..56].copy_from_slice(&number.to_le_bytes());
    page[60..62].copy_from_slice(&if nobody { 0xffffu16 } else { 0 }.to_le_bytes());
    page[62..64].copy_from_slice(&if clean { 2u16 } else { 0 }.to_le_bytes());
    page
}

fn sample_notes(count: usize) -> Vec<ProgramNote> {
    (0..count)
        .map(|i| ProgramNote {
            key: format!("app.pkg.{i:03}"),
            version: 100 + i as u64,
            mib: (i as u32 % 40) + 1,
            prepared: i % 3 == 0,
            holds_card: false,
            refused: if i % 7 == 0 { 11 } else { 0 },
            settings: (i as u32) * 3,
            installed: i % 2 == 0,
            used: (i as u32 * 13) % 50,
        })
        .collect()
}

fn make_static_elf() -> Vec<u8> {
    let mut b = vec![0; 192];
    b[..6].copy_from_slice(b"\x7fELF\x02\x01");
    b[16..20].copy_from_slice(&[2, 0, 62, 0]);
    b[24..32].copy_from_slice(&IMAGE_START.to_le_bytes());
    b[32..40].copy_from_slice(&64u64.to_le_bytes());
    b[54..58].copy_from_slice(&[56, 0, 2, 0]);
    for (off, flags, addr) in [(64, 5, IMAGE_START), (120, 6, IMAGE_START + 8192)] {
        b[off] = 1;
        b[off + 4] = flags;
        for (i, field) in [(8, 176u64), (16, addr), (32, 16), (40, 4096)] {
            b[off + i..off + i + 8].copy_from_slice(&field.to_le_bytes());
        }
    }
    b
}

#[test]
fn parity_svm_xstate_math_program_types_and_program_note() {
    // 1. svm_xstate
    assert_eq!(
        validate_guest_xsetbv(0, 0x7, 0, GUEST_XCR0_SUPPORTED),
        Some(0x7)
    );
    assert_eq!(validate_guest_xsetbv(0, 0x5, 0, GUEST_XCR0_SUPPORTED), None);
    assert_eq!(validate_guest_xsetbv(1, 0x3, 0, GUEST_XCR0_SUPPORTED), None);
    assert_eq!(validate_guest_xsetbv(0, 0x8, 0, 0xFF), None);
    assert_ne!(
        filter_cpuid_leaf1_ecx(0, 1 << 18, true, true) & (1 << 27),
        0
    );
    assert_eq!(
        filter_cpuid_leaf1_ecx(u32::MAX, 1 << 18, false, false) & (1 << 28),
        0
    );
    assert_eq!(
        filter_cpuid_leaf7_ebx(u32::MAX, false, true) & ((1 << 5) | (1 << 12) | (1 << 16)),
        0
    );
    assert_eq!(filter_cpuid_leaf7_edx(u32::MAX) & (1 << 26), 0);
    assert_eq!(filter_cpuid_ext8_ebx(u32::MAX) & (1 << 12), 0);
    assert_eq!(
        cpuid_xsave_leaf(0, 0x3, 1, true),
        (7, XSAVE_SIZE_SSE, XSAVE_SIZE_AVX, 0)
    );
    assert_eq!(
        cpuid_xsave_leaf(0, 0x7, 1, true),
        (7, XSAVE_SIZE_AVX, XSAVE_SIZE_AVX, 0)
    );
    assert_eq!(cpuid_xsave_leaf(1, 0x7, 0xFF, true), (1, 0, 0, 0));
    assert_eq!(
        cpuid_xsave_leaf(2, 0x7, 0, true),
        (YMM_HI_SIZE, YMM_HI_OFFSET, 0, 0)
    );
    assert_eq!(cpuid_xsave_leaf(0, 0x7, 1, false), (0, 0, 0, 0));

    // 2. math C ABI wrappers
    unsafe {
        assert_eq!(sqrtf(9.0), 3.0);
        assert_eq!(roundevenf(2.5), 2.0);
        assert_eq!(roundevenf(3.5), 4.0);
        assert_eq!(fmaf(2.5, 4.0, -1.0), 9.0);
        assert_eq!(ldexpf(1.5, 3), 12.0);
        assert!(sqrtf(-1.0).is_nan());
        assert_eq!(sqrt(16.0), 4.0);
        assert_eq!(roundeven(2.5), 2.0);
        assert_eq!(roundeven(3.5), 4.0);
        assert_eq!(fma(2.5, 4.0, -1.0), 9.0);
        assert_eq!(ldexp(1.5, 4), 24.0);
        assert!(sqrt(-1.0).is_nan());
    }

    // 3. program_types
    let mime_doc = "  text/plain \ntext/plain\nINVALID/UPPER\nno-slash\na/b/c\n/empty\nempty/\napplication/x-executable\nimage/svg+xml-compressed\n";
    let expected_types = ref_parse_types(mime_doc);
    let mut parsed_buf = Vec::new();
    parse_types_into(mime_doc, &mut parsed_buf);
    assert_eq!(parsed_buf, expected_types);
    let pt = ProgramTypes::new("img", "prog", Some(mime_doc));
    assert_eq!(pt.opens, Opens::Types(expected_types));
    assert!(pt.opens.lists(MediaType::ElfBinary));
    assert!(!pt.opens.is_browser());
    let mut msg_buf = String::new();
    for opens in [None, Some(&Opens::Nothing), Some(&pt.opens)] {
        cannot_open_while_running_into("Firefox", opens, &mut msg_buf);
        assert_eq!(msg_buf, cannot_open_while_running("Firefox", opens));
    }
    let list = [pt];
    let hit_entry = cranos_runtime::linux_app::parse(b"img prog x\n")
        .unwrap()
        .pop()
        .unwrap();
    let miss_entry = cranos_runtime::linux_app::parse(b"other prog2 y\n")
        .unwrap()
        .pop()
        .unwrap();
    assert_eq!(opens_of(&list, &hit_entry), Some(&list[0].opens));
    assert!(opens_of(&list, &miss_entry).is_none());

    // 4. program_note (`<= 64`, `<= 256` stack path and `> 256` heap path parity + ties)
    for count in [0usize, 1, 16, 63, 64, 65, 255, 256, 300] {
        let mut notes = sample_notes(count);
        if count > 2 {
            use_now(&mut notes, "app.pkg.001");
            note_change(&mut notes, "app.pkg.new", |n| {
                n.version = 42;
                n.refused = 7;
                n.installed = true;
            });
            assert!(notes.last().unwrap().refuses(42, 7));
            assert!(notes.last().unwrap().is_wanted());
        }
        let room = if count >= 256 { 4096 } else { 2048 };
        let expected = encode(&notes, room);
        let expected_ref = ref_encode_notes(&notes, room);
        assert_eq!(
            expected, expected_ref,
            "encode vs ref failed for count={count}"
        );
        let mut enc_buf = Vec::new();
        encode_into(&notes, room, &mut enc_buf);
        assert_eq!(
            enc_buf, expected,
            "encode_into parity failed for count={count}"
        );

        let expected_dec = decode(&enc_buf);
        let mut dec_buf = sample_notes(5);
        decode_into(&enc_buf, &mut dec_buf);
        assert_eq!(
            dec_buf, expected_dec,
            "decode parity failed for count={count}"
        );
        if let Some(first) = dec_buf.first() {
            assert_eq!(note_bytes(first.key.len()), 1 + first.key.len() + 25);
        }
    }
}

#[test]
fn parity_guest_user_lifecycle_audio_serial_scheduler_page_disk_process_mouse_ended() {
    // 5. guest_user
    let ram = Ram::new();
    ram.map(RANGE, 0x20_0000, WRITABLE_PAGE);
    let mut rw_buf = [0u8; 64];
    let payload: Vec<u8> = (0..64u8).map(|i| i ^ 0xA5).collect();
    unsafe {
        write(&ram.table(), ROOT, RANGE + 128, &payload).unwrap();
        read(&ram.table(), ROOT, RANGE + 128, &mut rw_buf).unwrap();
        assert_eq!(&rw_buf[..], &payload[..]);
        assert_eq!(any_gpa(&ram.table(), ROOT, RANGE + 128), Some(0x20_0080));
        assert_eq!(
            user_gpa(&ram.table(), ROOT, RANGE + 128, Access::Read),
            Ok(0x20_0080)
        );
        assert_eq!(
            user_gpa(&ram.table(), ROOT, RANGE + 4096 + 9, Access::Write),
            Err(CopyError::Page(PageFault {
                address: RANGE + 4096 + 9,
                error_code: 0b110,
            }))
        );
    }

    // 6. lifecycle
    let mut lc = Lifecycle::register();
    assert!(lc.status().instance_id().is_none());
    assert!(lc.status().surface_id().is_none());
    let run_id = lc.start();
    let surf_id = lc.attach();
    assert_eq!(lc.status().instance_id().map(|x| x.0), Some(run_id));
    assert_eq!(lc.status().surface_id().map(|x| x.0), Some(surf_id));
    let g = lc.grant(77u32).unwrap();
    assert_eq!(lc.resolve(g), Some(77));
    assert!(
        lc.status()
            .validate(Command::Close {
                run: run_id,
                surface: surf_id
            })
            .is_ok()
    );
    lc.stop();
    assert!(lc.resolve(g).is_none());
    assert!(lc.status().validate(Command::Stop { run: run_id }).is_err());

    // 7 & 8. audio::gaps + audio::spare_core
    let causes = Causes::default();
    assert_eq!(causes.total(), 0);
    assert_eq!(Cause::LateAlone.as_str(), "late_alone");
    assert_eq!(Cause::LateInMix.as_str(), "late_in_mix");
    assert_eq!(Cause::DeviceEmpty.as_str(), "device_empty");
    let mut mixer = Mixer::new();
    assert!(mixer.open(Source::Process(1)));
    assert_eq!(
        mixer.write_or_drop(1_000, Source::Process(1), &[1u8; 256]),
        Some(256)
    );
    mixer.admit(1_000_000_000, 1);
    mixer.starved(2_000_000_000);
    assert_eq!(mixer.causes.total(), mixer.underruns);
    assert!(mixer.gaps.iter().count() <= KEPT);

    let spare = SpareCore::new();
    spare.starts(1_000_000);
    spare.look(1_000_000 + LATE_NS - 1, || Some(10));
    assert_eq!(spare.counts().refills, 0);
    spare.turn(1_000_000 + LATE_NS + 1, || Some(42));
    spare.turn(1_000_000 + LATE_NS + 2, || None);
    spare.packet(55);
    spare.steps(1_000_000 + 3 * LATE_NS + 10);
    assert_eq!(
        spare.counts(),
        Counts {
            turns: 2,
            refills: 1,
            locked: 1,
            missed: 1,
            longest_ns: 42,
            longest_packet_ns: 55,
        }
    );

    // 9. serial_fifo
    assert_eq!(fifo_burst_from_iir(0xC1), 16);
    assert_eq!(fifo_burst_from_iir(0x01), 1);
    let mut lsr_calls = 0usize;
    let mut wire = Vec::new();
    let mut ring = Vec::new();
    let tx = FifoTx::new(
        true,
        16,
        4,
        || {
            lsr_calls += 1;
            0x20
        },
        |b| wire.push(b),
    );
    let mut writer = ConsoleFmtWriter::new(tx, |b| ring.push(b));
    writeln!(writer, "hi\nok").unwrap();
    assert_eq!(ring, b"hi\nok\n");
    assert_eq!(wire, b"hi\r\nok\r\n");
    assert_eq!(lsr_calls, 1);

    // 10. scheduler
    let mut cur = Cursor::new();
    assert_eq!(cur.next(3, |i| i == 2), Some(2));
    assert_eq!(cur.next(3, |i| i == 1), Some(1));
    let mut budget = Budget::new(false);
    assert!(budget.charge(10));
    assert!(budget.request());
    assert_eq!(budget.requests, 1);
    while budget.request() {}
    assert_eq!(budget.requests, MAX_REQUESTS);
    let mut clk = FrameClock::default();
    clk.publish(1, 0, true);
    clk.present(1, PERIOD_NS);
    assert!(!clk.ready(PERIOD_NS));
    assert!(clk.ready(2 * PERIOD_NS));

    // 11. page_change
    let changes = Changes::new();
    let vcpu = Inside::new();
    let mut known = 0;
    assert!(!vcpu.enter(&changes, &mut known));
    vcpu.leave();
    let mut interrupts = 0usize;
    let ch = changes.leave_old(core::iter::once(&vcpu), |_| interrupts += 1);
    assert_eq!(ch, changes.newest());
    assert!(ch > 0 && ch % 2 == 0);
    assert_eq!(interrupts, 0);
    assert!(vcpu.enter(&changes, &mut known));
    vcpu.leave();
    let slot = AtomicU64::new(0x1111);
    assert_eq!(replace(&slot, 0x2222, || {}), 0x1111);

    // 12. windows_disk
    let mut ff_log = [0xffu8; LOG_BYTES];
    assert_eq!(
        WindowsDisk::new(Some(0), Some(&ff_log), &Hiberfile::Missing),
        WindowsDisk::Closed
    );
    assert_eq!(
        WindowsDisk::new(Some(1), Some(&ff_log), &Hiberfile::Missing),
        WindowsDisk::CutOff
    );
    ff_log[LOG_BYTES - 1] = 0xFE;
    assert_eq!(
        WindowsDisk::new(Some(0), Some(&ff_log), &Hiberfile::Missing),
        WindowsDisk::Unknown
    );
    let p_closed = make_ntfs_rstr_page(10, false, true);
    let p_open = make_ntfs_rstr_page(10, false, false);
    let mut tie_log = [0u8; LOG_BYTES];
    tie_log[..4096].copy_from_slice(&p_closed);
    tie_log[4096..].copy_from_slice(&p_open);
    assert_eq!(
        WindowsDisk::new(Some(0), Some(&tie_log), &Hiberfile::Missing),
        WindowsDisk::NotClosed
    );
    assert_eq!(
        WindowsDisk::NotClosed.closes(FsKind::Ntfs, true),
        Some(NOT_CLOSED)
    );
    assert_eq!(
        WindowsDisk::CutOff.closes(FsKind::Ntfs, true),
        Some(CUT_OFF)
    );
    assert_eq!(
        WindowsDisk::Unknown.closes(FsKind::Ntfs, true),
        Some(UNREADABLE)
    );

    // 13. process
    let elf = make_static_elf();
    assert!(process::image(&elf).is_ok());
    assert_eq!(
        frame_size(frame_reply(1920, 1080)),
        Some((1920, 1080, FRAME_CAP))
    );
    assert_eq!(
        window_size(window_reply(640, 480)),
        Some((640, 480, 640 * 480 * 4, true))
    );
    assert!(requests_frame(animation_reply(640, 480)));

    // 14. hid_mouse
    let narrow_desc: &[u8] = &[
        0x05, 0x01, 0x09, 0x02, 0xA1, 0x01, 0x05, 0x09, 0x19, 0x01, 0x29, 0x03, 0x15, 0x00, 0x25,
        0x01, 0x95, 0x03, 0x75, 0x01, 0x81, 0x02, 0x95, 0x01, 0x75, 0x05, 0x81, 0x03, 0x05, 0x01,
        0x09, 0x30, 0x09, 0x31, 0x09, 0x38, 0x15, 0x81, 0x25, 0x7F, 0x75, 0x08, 0x95, 0x03, 0x81,
        0x06, 0xC0,
    ];
    assert_eq!(
        MouseReport::from_descriptor(narrow_desc),
        Some(MouseReport::Narrow)
    );
    assert_eq!(
        MouseReport::Narrow.decode(&[1, 0xFE, 0x03, 0xFF]),
        Some((-2, 3, -1))
    );
    assert_eq!(
        MouseReport::Wide.decode(&[2, 0xFF, 0xFF, 0x00, 0x01, 0x01]),
        Some((-1, 256, 1))
    );

    // 15. ended_program (`add_borrowed` parity vs `add`)
    assert_eq!(
        End {
            shown: false,
            wanted: false
        }
        .notice(),
        Notice::CouldNotStart
    );
    assert!(is_clean(143));
    let mut ref_panels = Panels::new();
    let mut fast_panels = Panels::new();
    for step in 0..12usize {
        let name = format!("Prog{}", step % 5);
        let prog = Some(step % 5);
        let reason = if step % 3 == 0 {
            Some("Disk closed")
        } else {
            None
        };
        ref_panels.add(name.clone(), prog, reason.map(String::from));
        fast_panels.add_borrowed(&name, prog, reason);
    }
    let a: Vec<_> = ref_panels.iter().cloned().collect();
    let b: Vec<_> = fast_panels.iter().cloned().collect();
    assert_eq!(a, b);
    assert!(fast_panels.take(a[0].id).is_some());
}

#[test]
fn zero_alloc_canary_and_10k_steady_state_proof() {
    // Prove our thread-local CountingAlloc detects an intentional heap allocation.
    let (_, canary_allocs, _, canary_bytes) = measure_allocs(|| {
        let v = black_box(vec![1u8; 64]);
        black_box(v.len());
    });
    assert!(canary_allocs >= 1 && canary_bytes >= 64);

    // Warm reusable state across all modules.
    let mime_doc = "text/plain\ntext/x-markdown\napplication/json\nimage/png\nvideo/mp4\n";
    let mut mime_out = Vec::with_capacity(16);
    parse_types_into(mime_doc, &mut mime_out);
    let mut msg_out = String::with_capacity(256);
    let opens_types = Opens::Types(mime_out.clone());

    let notes = sample_notes(24);
    let mut enc_buf = Vec::with_capacity(1024);
    encode_into(&notes, 2048, &mut enc_buf);
    let mut dec_notes = Vec::with_capacity(32);
    decode_into(&enc_buf, &mut dec_notes);

    let mut panels = Panels::new();
    for i in 0..4usize {
        panels.add_borrowed(
            &format!("Panel_{i}_steady_buf"),
            Some(i),
            Some("Home sleeping steady buffer"),
        );
    }
    let ff_log = [0xffu8; LOG_BYTES];
    let spare = SpareCore::new();
    let mut cur = Cursor::new();
    let mut clk = FrameClock::default();
    let mut fifo_bytes = 0usize;
    let mut tx = FifoTx::new(true, 16, 4, || 0x20, |_| fifo_bytes += 1);
    let narrow_desc: &[u8] = &[
        0x05, 0x01, 0x09, 0x02, 0xA1, 0x01, 0x05, 0x09, 0x19, 0x01, 0x29, 0x03, 0x15, 0x00, 0x25,
        0x01, 0x95, 0x03, 0x75, 0x01, 0x81, 0x02, 0x95, 0x01, 0x75, 0x05, 0x81, 0x03, 0x05, 0x01,
        0x09, 0x30, 0x09, 0x31, 0x09, 0x38, 0x15, 0x81, 0x25, 0x7F, 0x75, 0x08, 0x95, 0x03, 0x81,
        0x06, 0xC0,
    ];

    let (_, allocs, reallocs, bytes) = measure_allocs(|| {
        for i in 0..10_000u64 {
            parse_types_into(mime_doc, &mut mime_out);
            cannot_open_while_running_into("Browser", Some(&opens_types), &mut msg_out);
            encode_into(&notes, 2048, &mut enc_buf);
            decode_into(&enc_buf, &mut dec_notes);
            panels.add_borrowed("Panel_0_steady_buf", Some(0), Some("Home sleeping"));
            let _ = WindowsDisk::new(Some(0), Some(&ff_log), &Hiberfile::Missing);
            let _ = validate_guest_xsetbv(0, 0x7, 0, GUEST_XCR0_SUPPORTED);
            spare.turn(i, || Some(3));
            let _ = cur.next(4, |x| x == 2);
            clk.publish(i + 1, i * PERIOD_NS, true);
            clk.present(i + 1, i * PERIOD_NS);
            tx.write_console_bytes(b"ok\n", |_| {});
            assert_eq!(
                MouseReport::from_descriptor(narrow_desc),
                Some(MouseReport::Narrow)
            );
            let _ = window_size(window_reply(800, 600));
        }
    });
    assert_eq!(
        (allocs, reallocs, bytes),
        (0, 0, 0),
        "expected (0, 0, 0) allocations across 10,000 steady-state operations"
    );
}

#[test]
fn adversarial_660_probes_across_modules_fail_closed() {
    let mut rng = 0x51A7_9921_CAFE_0011u64;
    let mut next_u64 = || {
        rng ^= rng << 13;
        rng ^= rng >> 7;
        rng ^= rng << 17;
        rng
    };
    let mut out_notes = Vec::new();
    let mut out_mimes = Vec::new();
    let mut panels: Panels<u32> = Panels::new();
    for i in 0..660usize {
        // 1. Corrupt program_note payloads
        let len = (next_u64() % 40) as usize;
        let mut raw = vec![0u8; len];
        for b in &mut raw {
            *b = (next_u64() & 0xFF) as u8;
        }
        decode_into(&raw, &mut out_notes);
        assert!(out_notes.len() <= u8::MAX as usize);

        // 2. Hostile program_types strings (UTF-8, nulls, oversized tokens, slashes)
        let bad_mime = format!("bad/{i}\0\u{202E}///\n{}\n", "a".repeat(140));
        parse_types_into(&bad_mime, &mut out_mimes);

        // 3. Corrupt NTFS log pages
        let mut bad_log = [0u8; LOG_BYTES];
        bad_log[..4].copy_from_slice(b"RSTR");
        let off = ((next_u64() % 600) as u16).to_le_bytes();
        bad_log[24..26].copy_from_slice(&off);
        let _ = WindowsDisk::new(Some(i as u16), Some(&bad_log), &Hiberfile::Missing);

        // 4. Malformed HID descriptors
        assert_eq!(MouseReport::from_descriptor(&raw), None);

        // 5. Malformed process ELF & replies
        assert!(process::image(&raw).is_err());
        let bad_reply = (next_u64() & 0xFFFF_FFFF) | ((next_u64() % 10 + 10) << 32);
        let _ = window_size(bad_reply);

        // 6. Ended program invalid panel id + eviction cap
        panels.add_borrowed("App", Some(i as u32), None);
        assert!(panels.take(u64::MAX - i as u64).is_none());
    }
}

fn bench_abab<S, FA, FB>(label: &str, state: &mut S, mut baseline: FA, mut opt: FB)
where
    FA: FnMut(&mut S) -> u64,
    FB: FnMut(&mut S) -> u64,
{
    let mut a_ns = [0u128; 2];
    let mut b_ns = [0u128; 2];
    let mut ca = 0u64;
    let mut cb = 0u64;
    for pair in 0..2 {
        let t0 = Instant::now();
        ca ^= baseline(state);
        a_ns[pair] = t0.elapsed().as_nanos();
        let t1 = Instant::now();
        cb ^= opt(state);
        b_ns[pair] = t1.elapsed().as_nanos();
    }
    assert_eq!(ca, cb, "{label}: checksum mismatch");
    let a_us = (a_ns[0] + a_ns[1]) as f64 / 2_000.0;
    let b_us = (b_ns[0] + b_ns[1]) as f64 / 2_000.0;
    let speedup = a_us / b_us.max(0.001);
    println!(
        "[ABAB] {label}: before={a_us:.1} us -> after={b_us:.1} us => {speedup:.2}x (pairs_ns: A={a_ns:?} B={b_ns:?})"
    );
}

#[test]
#[ignore = "paired --release ABAB benchmark suite for stream 247"]
fn bench_stream247_rt_final_tail_abab() {
    // 1. program_types parse_types_into (3-pass alloc vs 1-pass reused Vec/String)
    let mut big_mime = String::new();
    for i in 0..40 {
        let _ = writeln!(big_mime, "application/x-cranos-type-{i:02}");
    }
    let mut mime_buf = Vec::with_capacity(64);
    bench_abab(
        "program_types_parse_40lines_5k",
        &mut mime_buf,
        |_| {
            let mut acc = 0u64;
            for _ in 0..5_000 {
                let v = ref_parse_types(black_box(&big_mime));
                acc = acc.wrapping_add(v.len() as u64);
            }
            acc
        },
        |buf| {
            let mut acc = 0u64;
            for _ in 0..5_000 {
                parse_types_into(black_box(&big_mime), buf);
                acc = acc.wrapping_add(buf.len() as u64);
            }
            acc
        },
    );

    // 2. program_types cannot_open_while_running vs _into
    let mut open_msg = String::with_capacity(256);
    bench_abab(
        "program_types_cannot_open_30k",
        &mut open_msg,
        |_| {
            let mut acc = 0u64;
            for _ in 0..30_000 {
                let s = cannot_open_while_running(black_box("LibreOffice"), None);
                acc = acc.wrapping_add(s.len() as u64);
            }
            acc
        },
        |buf| {
            let mut acc = 0u64;
            for _ in 0..30_000 {
                cannot_open_while_running_into(black_box("LibreOffice"), None, buf);
                acc = acc.wrapping_add(buf.len() as u64);
            }
            acc
        },
    );

    // 3. program_note ref_encode vs encode_into
    let notes = sample_notes(32);
    let mut note_enc = Vec::with_capacity(2048);
    bench_abab(
        "program_note_encode_32_10k",
        &mut note_enc,
        |_| {
            let mut acc = 0u64;
            for _ in 0..10_000 {
                let b = ref_encode_notes(black_box(&notes), 2048);
                acc = acc.wrapping_add(b.len() as u64);
            }
            acc
        },
        |buf| {
            let mut acc = 0u64;
            for _ in 0..10_000 {
                encode_into(black_box(&notes), 2048, buf);
                acc = acc.wrapping_add(buf.len() as u64);
            }
            acc
        },
    );

    // 4. program_note decode vs decode_into
    let encoded_notes = encode(&notes, 2048);
    let mut dec_buf = Vec::with_capacity(64);
    bench_abab(
        "program_note_decode_32_10k",
        &mut dec_buf,
        |_| {
            let mut acc = 0u64;
            for _ in 0..10_000 {
                let v = decode(black_box(&encoded_notes));
                acc = acc.wrapping_add(v.len() as u64);
            }
            acc
        },
        |buf| {
            let mut acc = 0u64;
            for _ in 0..10_000 {
                decode_into(black_box(&encoded_notes), buf);
                acc = acc.wrapping_add(buf.len() as u64);
            }
            acc
        },
    );

    // 5. windows_disk 8KiB 0xFF log scan (byte-by-byte vs 8-byte u64 words)
    let ff_log = [0xffu8; LOG_BYTES];
    let mut dummy = 0u64;
    bench_abab(
        "windows_disk_ff_empty_log_50k",
        &mut dummy,
        |_| {
            let mut acc = 0u64;
            for _ in 0..50_000 {
                acc = acc.wrapping_add(u64::from(ref_windows_disk_is_all_ff(black_box(&ff_log))));
            }
            acc
        },
        |_| {
            let mut acc = 0u64;
            for _ in 0..50_000 {
                let is_closed =
                    WindowsDisk::new(Some(0), Some(black_box(&ff_log)), &Hiberfile::Missing)
                        == WindowsDisk::Closed;
                acc = acc.wrapping_add(u64::from(is_closed));
            }
            acc
        },
    );

    // 6. ended_program add(String) vs add_borrowed
    let mut p_a = Panels::new();
    let mut p_b = Panels::new();
    for i in 0..4usize {
        let name = format!("App_{i}");
        let reason = format!("Reason_{i}");
        p_a.add(name.clone(), Some(i), Some(reason.clone()));
        p_b.add_borrowed(&name, Some(i), Some(&reason));
    }
    let mut p_state = (p_a, p_b);
    bench_abab(
        "ended_program_panels_add_30k",
        &mut p_state,
        |(pa, _)| {
            let mut acc = 0u64;
            for i in 0..30_000usize {
                pa.add(
                    format!("App_{}", i % 4),
                    Some(i % 4),
                    Some(String::from("Disk locked")),
                );
                acc = acc.wrapping_add(pa.iter().count() as u64);
            }
            acc
        },
        |(_, pb)| {
            let mut acc = 0u64;
            for i in 0..30_000usize {
                let name = match i % 4 {
                    0 => "App_0",
                    1 => "App_1",
                    2 => "App_2",
                    _ => "App_3",
                };
                pb.add_borrowed(name, Some(i % 4), Some("Disk locked"));
                acc = acc.wrapping_add(pb.iter().count() as u64);
            }
            acc
        },
    );
}
