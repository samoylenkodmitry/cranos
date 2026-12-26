// Integration parity, 650+ fail-closed adversarial probes, race-free thread-local (0, 0, 0)
// allocation canary (--test-threads=8 safe), and paired --release ABAB benchmarks for Stream 264:
// ext4, ntfs, xhci, wifi/ax200, storage_bridge, and hda zero-alloc hot-path helpers.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::time::{Duration, Instant};

use cranos_runtime::kernel_io_drivers_hotpath::expand_hda_conn_list_into;
use cranos_runtime::kernel_io_fs_xhci_ax200_hotpath::{
    Ax200CmdErrKind, HdaConnList, HdaPinCandidates, HdaWidgetPath, ModelSourcePrefix,
    NtfsExtraRecordIds, XhciPortSlotList, XhciSlotStopLog, ax200_normalized_mpdu_len,
    build_guest_folder_child_payload_into, build_guest_folder_rename_payload_into,
    for_each_ext4_dir_entry, format_storage_service_image_path_into, ntfs_parse_attr_list_into,
    write_ax200_alive_timeout_into, write_ax200_cmd_err_into, write_ax200_dec_status_err_into,
    write_ax200_fw_sections_err_into, write_ax200_hex_status_err_into, write_ax200_pci_err_into,
    write_ax200_truncated_key_rsp_err_into, write_ax200_txq_dma_err_into,
    write_ext4_home_subpath_into, write_ext4_joined_path_into, write_ext4_openfile_stamp_into,
    write_ext4_read_err_into, write_ext4_rebuilt_symlink_into, write_ext4_size_limit_err_into,
    write_model_display_path_into, write_ntfs_root_entry_name_into, write_xhci_adb_err_into,
    write_xhci_ctrl_index_err_into, write_xhci_port_bound_err_into, write_xhci_port_range_err_into,
    write_xhci_setup_err_into, write_xhci_xfer_err_into,
};

// --- Thread-local race-free CountingAlloc (safe under --test-threads=8) ---

type AllocCounts = (usize, usize, usize);
type AbabStats = (Duration, Duration, AllocCounts, AllocCounts);

struct CountingAlloc;

thread_local! {
    static TRACKING: Cell<bool> = const { Cell::new(false) };
    static ALLOCS: Cell<usize> = const { Cell::new(0) };
    static REALLOCS: Cell<usize> = const { Cell::new(0) };
    static BYTES: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        let _ = TRACKING.try_with(|active| {
            if active.get() {
                let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
                let _ = BYTES.try_with(|b| b.set(b.get() + layout.size()));
            }
        });
        ptr
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc_zeroed(layout) };
        let _ = TRACKING.try_with(|active| {
            if active.get() {
                let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
                let _ = BYTES.try_with(|b| b.set(b.get() + layout.size()));
            }
        });
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) };
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let out = unsafe { System.realloc(ptr, layout, new_size) };
        let _ = TRACKING.try_with(|active| {
            if active.get() {
                let _ = REALLOCS.try_with(|c| c.set(c.get() + 1));
                let _ = BYTES.try_with(|b| b.set(b.get() + new_size));
            }
        });
        out
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

struct TrackingGuard;

impl Drop for TrackingGuard {
    fn drop(&mut self) {
        let _ = TRACKING.try_with(|active| active.set(false));
    }
}

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, AllocCounts) {
    // Pre-touch thread-local cells before enabling tracking.
    ALLOCS.with(|c| c.set(0));
    REALLOCS.with(|c| c.set(0));
    BYTES.with(|b| b.set(0));
    TRACKING.with(|active| active.set(true));
    let guard = TrackingGuard;
    let out = f();
    drop(guard);
    let counts = (
        ALLOCS.with(Cell::get),
        REALLOCS.with(Cell::get),
        BYTES.with(Cell::get),
    );
    (out, counts)
}

#[inline]
fn fold_bytes(acc: u64, bytes: &[u8]) -> u64 {
    let mut h = acc ^ (bytes.len() as u64).wrapping_mul(0x9E37_79B9_7F4A_7C15);
    for &b in bytes {
        h = h
            .rotate_left(7)
            .wrapping_add(u64::from(b))
            .wrapping_mul(0x1000_0000_01B3);
    }
    h
}

// --- Synthetic ext4 directory & NTFS attribute-list builders ---

fn build_ext4_dir_block(entries: &[(u32, &str, u8)]) -> Vec<u8> {
    let mut blk = vec![0u8; 4096];
    let mut pos = 0usize;
    for (idx, &(ino, name, ftype)) in entries.iter().enumerate() {
        let nb = name.as_bytes();
        let min_len = (8 + nb.len()).next_multiple_of(4);
        let rec_len = if idx + 1 == entries.len() {
            blk.len() - pos
        } else {
            min_len
        };
        blk[pos..pos + 4].copy_from_slice(&ino.to_le_bytes());
        blk[pos + 4..pos + 6].copy_from_slice(&(rec_len as u16).to_le_bytes());
        blk[pos + 6] = nb.len() as u8;
        blk[pos + 7] = ftype;
        blk[pos + 8..pos + 8 + nb.len()].copy_from_slice(nb);
        pos += rec_len;
    }
    blk
}

fn build_ntfs_attr_list(records: &[(u32, u64)]) -> Vec<u8> {
    let mut buf = Vec::with_capacity(records.len() * 32);
    for &(attr_type, mref) in records {
        let mut entry = [0u8; 32];
        entry[0..4].copy_from_slice(&attr_type.to_le_bytes());
        entry[4..6].copy_from_slice(&32u16.to_le_bytes());
        entry[16..24].copy_from_slice(&mref.to_le_bytes());
        buf.extend_from_slice(&entry);
    }
    buf
}

// --- Verbatim pre-Stream-264 legacy baselines ---

fn legacy_ext4_list_block(data: &[u8], bs: usize) -> Vec<(u32, String, u8)> {
    let mut out = Vec::new();
    let bs = bs.max(1024);
    let mut pos = 0usize;
    while pos + 8 <= data.len() {
        let entry_ino =
            u32::from_le_bytes([data[pos], data[pos + 1], data[pos + 2], data[pos + 3]]);
        let rec_len = u16::from_le_bytes([data[pos + 4], data[pos + 5]]) as usize;
        let name_len = data[pos + 6] as usize;
        let ftype = data[pos + 7];
        if rec_len < 8 || pos + rec_len > data.len() {
            let next_blk = (pos / bs + 1) * bs;
            if next_blk >= data.len() {
                break;
            }
            pos = next_blk;
            continue;
        }
        if entry_ino != 0
            && name_len > 0
            && pos + 8 + name_len <= data.len()
            && let Ok(name) = core::str::from_utf8(&data[pos + 8..pos + 8 + name_len])
            && name != "."
            && name != ".."
        {
            out.push((entry_ino, String::from(name), ftype));
        }
        pos += rec_len;
    }
    out
}

fn legacy_ext4_rebuild_symlink(walked: &[&str], target: &str, rem: &[&str]) -> String {
    let mut rebuilt = if target.starts_with('/') {
        String::from(target)
    } else {
        let mut prefix = String::from("/");
        for w in walked {
            prefix.push_str(w);
            prefix.push('/');
        }
        prefix.push_str(target);
        prefix
    };
    for part in rem {
        if !rebuilt.ends_with('/') {
            rebuilt.push('/');
        }
        rebuilt.push_str(part);
    }
    rebuilt
}

fn legacy_ntfs_parse_attr_list(list_bytes: &[u8], base_num: u64, target_type: u32) -> Vec<u64> {
    let mut extra = Vec::new();
    let mut o = 0usize;
    while o + 26 <= list_bytes.len() {
        let ety = u32::from_le_bytes([
            list_bytes[o],
            list_bytes[o + 1],
            list_bytes[o + 2],
            list_bytes[o + 3],
        ]);
        let elen = u16::from_le_bytes([list_bytes[o + 4], list_bytes[o + 5]]) as usize;
        if elen < 26 || o + elen > list_bytes.len() {
            break;
        }
        if ety == target_type {
            let mref = u64::from_le_bytes([
                list_bytes[o + 16],
                list_bytes[o + 17],
                list_bytes[o + 18],
                list_bytes[o + 19],
                list_bytes[o + 20],
                list_bytes[o + 21],
                list_bytes[o + 22],
                list_bytes[o + 23],
            ]) & 0x0000_FFFF_FFFF_FFFF;
            if mref != base_num && !extra.contains(&mref) && extra.len() < 32 {
                extra.push(mref);
            }
        }
        o += elen;
    }
    extra
}

// --- 1. Bit-exact parity across all 6 drivers ---

#[test]
fn parity_ext4_ntfs_xhci_ax200_storage_bridge_hda() {
    let mut s = String::new();

    // 1. ext4 formatters, symlink rebuild, and directory streaming
    for (kind, vol, path, expected) in [
        (
            ModelSourcePrefix::Ext4,
            0,
            "/cranos/qwen4.gguf",
            "vol0:/cranos/qwen4.gguf",
        ),
        (
            ModelSourcePrefix::Exfat,
            2,
            "/models/a.gguf",
            "/exfat2/models/a.gguf",
        ),
        (ModelSourcePrefix::Iso, 1, "/live.gguf", "/iso1/live.gguf"),
    ] {
        write_model_display_path_into(kind, vol, path, &mut s);
        assert_eq!(s, expected);
    }

    write_ext4_joined_path_into("/", "model.gguf", &mut s);
    assert_eq!(s, "/model.gguf");
    write_ext4_joined_path_into("/cranos", "model.gguf", &mut s);
    assert_eq!(s, "/cranos/model.gguf");

    write_ext4_home_subpath_into("alice", "/Downloads", &mut s);
    assert_eq!(s, "/home/alice/Downloads");
    write_ext4_home_subpath_into("bob", "", &mut s);
    assert_eq!(s, "/home/bob");

    write_ext4_read_err_into("vol0:/etc/hosts", "path not found", &mut s);
    assert_eq!(s, "ext4 read vol0:/etc/hosts: path not found");

    write_ext4_size_limit_err_into("vol0:/big.bin", 65536, 99999, &mut s);
    assert_eq!(s, "vol0:/big.bin exceeds 65536 byte limit (99999 bytes)");

    let uuid = 0x0123_4567_89ab_cdef_0011_2233_4455_6677u128;
    let age = [7u32, 1700000001, 123456, 1700000099, 654321];
    write_ext4_openfile_stamp_into(uuid, 42, 1_048_576, age, &mut s);
    assert_eq!(
        s,
        format!(
            "{:032x}:{}:{}:{}:{}.{}:{}.{}",
            uuid, 42, age[0], 1_048_576u64, age[1], age[2], age[3], age[4]
        )
    );

    for (walked, target, rem) in [
        (&["usr", "lib"][..], "/opt/real", &["a.so"][..]),
        (&["usr", "lib"][..], "../share/data", &["file.txt"][..]),
        (&[][..], "rel/", &["leaf"][..]),
    ] {
        write_ext4_rebuilt_symlink_into(walked, target, rem, &mut s);
        assert_eq!(s, legacy_ext4_rebuild_symlink(walked, target, rem));
    }

    let ext4_blk = build_ext4_dir_block(&[
        (2, ".", 2),
        (2, "..", 2),
        (10, "README.md", 1),
        (11, "qwen4.gguf", 1),
        (12, "models", 2),
        (0, "deleted.tmp", 1),
        (13, "draft.GGUF", 1),
    ]);
    let leg_entries = legacy_ext4_list_block(&ext4_blk, 4096);
    let mut fast_entries = Vec::new();
    for_each_ext4_dir_entry(&ext4_blk, 4096, |ino, name, ftype| {
        fast_entries.push((ino, String::from(name), ftype));
        true
    });
    assert_eq!(fast_entries, leg_entries);

    // 2. ntfs $ATTRIBUTE_LIST & root entry formatting
    let attr_list = build_ntfs_attr_list(&[
        (0x80, (1u64 << 48) | 50),
        (0xA0, (2u64 << 48) | 100),
        (0x80, (3u64 << 48) | 50), // duplicate low-48 MFT ref
        (0x80, (4u64 << 48) | 5),  // equals base_num=5 -> skipped
        (0x80, (5u64 << 48) | 77),
    ]);
    let mut extra = NtfsExtraRecordIds::new();
    ntfs_parse_attr_list_into(&attr_list, 5, 0x80, &mut extra);
    assert_eq!(
        extra.as_slice(),
        legacy_ntfs_parse_attr_list(&attr_list, 5, 0x80).as_slice()
    );
    assert_eq!(extra.as_slice(), &[50, 77]);

    write_ntfs_root_entry_name_into(0, "", &mut s);
    assert_eq!(s, "ntfs0");
    write_ntfs_root_entry_name_into(2, "Windows", &mut s);
    assert_eq!(s, "ntfs2 (Windows)");

    // 3. xhci detach log & error formatters
    let mut child_slots = XhciPortSlotList::new();
    child_slots.push(4);
    child_slots.push(9);
    assert_eq!(child_slots.as_slice(), &[4, 9]);
    let mut stop_log = XhciSlotStopLog::new();
    stop_log.record(9, true);
    stop_log.record(4, false);
    assert_eq!(stop_log.lookup(9), Some(true));
    assert_eq!(stop_log.lookup(4), Some(false));
    assert_eq!(stop_log.lookup(7), None);
    assert!(stop_log.was_stopped(9));
    assert!(!stop_log.was_stopped(4));

    write_xhci_adb_err_into(true, 6, &mut s);
    assert_eq!(s, "USB ADB IN error cc=6");
    write_xhci_adb_err_into(false, 13, &mut s);
    assert_eq!(s, "USB ADB OUT error cc=13");
    write_xhci_ctrl_index_err_into(3, &mut s);
    assert_eq!(s, "invalid xHCI controller index 3");
    write_xhci_port_range_err_into(12, 8, &mut s);
    assert_eq!(s, "invalid root port 12 (max 8)");
    write_xhci_port_bound_err_into(5, &mut s);
    assert_eq!(
        s,
        "port 5 is bound to an active USB device; refusing raw EP0 reset"
    );
    write_xhci_setup_err_into(2, "address_device", 0x1a03, &mut s);
    assert_eq!(
        s,
        "port 2 xHCI setup failed at address_device (info=0x1a03)"
    );
    write_xhci_xfer_err_into(1, 4, &mut s);
    assert_eq!(s, "USB control transfer failed on ctrl=1 port=4");

    // 4. wifi/ax200 formatters & normalized MPDU length
    write_ax200_txq_dma_err_into(1, "descriptors", &mut s);
    assert_eq!(s, "DMA alloc failed for AX200 TXQ 1 descriptors");
    write_ax200_pci_err_into(0x04, 0x00, 0, "has unusable BAR0", 0xfc20_0000, &mut s);
    assert_eq!(s, "AX200 PCI 04:00.0 has unusable BAR0 0xfc200000");
    write_ax200_pci_err_into(
        0x0a,
        0x1f,
        3,
        "returned invalid CSR_HW_REV",
        0xffff_ffff,
        &mut s,
    );
    assert_eq!(
        s,
        "AX200 PCI 0a:1f.3 returned invalid CSR_HW_REV 0xffffffff"
    );
    write_ax200_fw_sections_err_into(20, 16, &mut s);
    assert_eq!(s, "AX200 firmware section count 20 exceeds 16");
    write_ax200_alive_timeout_into(false, 0x0040, &mut s);
    assert_eq!(
        s,
        "AX200 firmware ALIVE timeout (rfh_primed=false csr_int=0x40)"
    );
    write_ax200_cmd_err_into(Ax200CmdErrKind::ExceedsSlot(4120), 0x01, 0x28, &mut s);
    assert_eq!(
        s,
        "AX200 host command (0x1:0x28) exceeds slot size (4120 B)"
    );
    write_ax200_cmd_err_into(Ax200CmdErrKind::Rejected, 0x02, 0x10, &mut s);
    assert_eq!(s, "AX200 firmware rejected cmd (0x2:0x10)");
    write_ax200_cmd_err_into(Ax200CmdErrKind::TimedOut, 0x03, 0x0c, &mut s);
    assert_eq!(s, "AX200 host cmd (0x3:0xc) timed out");
    write_ax200_dec_status_err_into("AX200 BINDING_CONTEXT failed status=", 5, &mut s);
    assert_eq!(s, "AX200 BINDING_CONTEXT failed status=5");
    write_ax200_hex_status_err_into("AX200 ADD_STA failed status=", 0x8004, &mut s);
    assert_eq!(s, "AX200 ADD_STA failed status=0x8004");
    write_ax200_truncated_key_rsp_err_into("PTK", 2, &mut s);
    assert_eq!(
        s,
        "AX200 ADD_STA_KEY (PTK) returned truncated status payload (2 B)"
    );
    assert_eq!(ax200_normalized_mpdu_len(128, 26, Some(34), true), 118);
    assert_eq!(ax200_normalized_mpdu_len(128, 26, None, true), 120);
    assert_eq!(ax200_normalized_mpdu_len(128, 24, Some(24), false), 126);
    assert_eq!(ax200_normalized_mpdu_len(128, 24, None, false), 128);

    // 5. storage_bridge guest folder & service image path builders
    let mut payload = Vec::new();
    build_guest_folder_child_payload_into("/vol0/cranos/images/job-1", "output.img", &mut payload);
    assert_eq!(payload, b"/vol0/cranos/images/job-1/output.img");
    let src_len = build_guest_folder_rename_payload_into(
        "/vol0/cranos/images/job-1",
        "output.img",
        "/vol0/cranos/images/app.img",
        &mut payload,
    );
    assert_eq!(src_len, "/vol0/cranos/images/job-1/output.img".len());
    assert_eq!(
        payload,
        b"/vol0/cranos/images/job-1/output.img/vol0/cranos/images/app.img"
    );
    format_storage_service_image_path_into("ntfs2", "chrome", &mut s);
    assert_eq!(s, "/ntfs2/cranos/images/chrome.img");

    // 6. hda stack connection list, widget path, and pin candidate sorting
    let raw_short = [0x02u16, 0x04, 0x87, 0x00, 0x0C];
    let mut leg_conns = Vec::new();
    expand_hda_conn_list_into(&raw_short, false, &mut leg_conns);
    let fast_conns = HdaConnList::expand(&raw_short, false);
    assert_eq!(fast_conns.as_slice(), leg_conns.as_slice());
    assert_eq!(fast_conns.as_slice(), &[2, 4, 5, 6, 7, 12]);

    let raw_long = [0x0003u16, 0x8006, 0x0010];
    expand_hda_conn_list_into(&raw_long, true, &mut leg_conns);
    let fast_long = HdaConnList::expand(&raw_long, true);
    assert_eq!(fast_long.as_slice(), leg_conns.as_slice());

    let mut path = HdaWidgetPath::single(0x02, 1);
    assert!(path.push_front(0x0c, 0));
    assert!(path.push_front(0x14, 2));
    assert_eq!(path.as_slice(), &[(0x14, 2), (0x0c, 0), (0x02, 1)]);

    let mut pins = HdaPinCandidates::new();
    pins.push(2, 0x21, 0x18);
    pins.push(0, 0x14, 0x10);
    pins.push(1, 0x1b, 0x10);
    pins.push(0, 0x17, 0x14);
    pins.sort_by_priority();
    assert_eq!(
        pins.as_slice(),
        &[
            (0, 0x14, 0x10),
            (0, 0x17, 0x14),
            (1, 0x1b, 0x10),
            (2, 0x21, 0x18)
        ]
    );
}

// --- 2. 650+ fail-closed adversarial probes (0 panics, < 0.1 s) ---

#[test]
fn adversarial_probes_650_plus_fail_closed() {
    let mut probes = 0usize;
    let mut scratch = String::with_capacity(256);
    let mut bytes_scratch = Vec::with_capacity(256);

    // 1. ext4 (140 probes): corrupt/truncated/overflow rec_len, invalid UTF-8, odd block sizes
    for i in 0..140usize {
        let mut blk = vec![0u8; (i % 64) + 1];
        if blk.len() >= 8 {
            blk[0..4].copy_from_slice(&((i as u32).wrapping_mul(17)).to_le_bytes());
            let bad_rec: u16 = match i % 5 {
                0 => 0,
                1 => 7,
                2 => u16::MAX,
                3 => 12,
                _ => blk.len() as u16,
            };
            blk[4..6].copy_from_slice(&bad_rec.to_le_bytes());
            blk[6] = (i % 255) as u8;
            blk[7] = (i % 8) as u8;
            for b in &mut blk[8..] {
                *b = 0xFF; // invalid UTF-8
            }
        }
        let mut seen = 0usize;
        for_each_ext4_dir_entry(&blk, i % 5000, |_, _, _| {
            seen += 1;
            seen < 4
        });
        write_ext4_rebuilt_symlink_into(
            &["", "a"],
            if i % 2 == 0 { "" } else { "/" },
            &["b"],
            &mut scratch,
        );
        write_ext4_openfile_stamp_into(
            u128::MAX.wrapping_sub(i as u128),
            u32::MAX,
            u64::MAX,
            [u32::MAX; 5],
            &mut scratch,
        );
        assert!(!scratch.is_empty());
        probes += 1;
    }

    // 2. ntfs (110 probes): corrupt $ATTRIBUTE_LIST lengths, >32 unique refs cap, huge indices
    for i in 0..110usize {
        let mut raw = vec![0u8; (i % 48) * 32 + (i % 29)];
        for chunk in raw.as_chunks_mut::<32>().0 {
            chunk[0..4].copy_from_slice(&0x80u32.to_le_bytes());
            let elen = match i % 4 {
                0 => 0u16,
                1 => 25u16,
                2 => u16::MAX,
                _ => 32u16,
            };
            chunk[4..6].copy_from_slice(&elen.to_le_bytes());
            chunk[16..24].copy_from_slice(&(((i as u64) + 100) | (0xFFFFu64 << 48)).to_le_bytes());
        }
        let mut ids = NtfsExtraRecordIds::new();
        ntfs_parse_attr_list_into(&raw, 5, 0x80, &mut ids);
        assert!(ids.len() <= 32);
        // Saturate beyond 32 unique entries
        for k in 1..=40u64 {
            ids.push_unique(k + 1000, 5);
        }
        assert_eq!(ids.len(), 32);
        write_ntfs_root_entry_name_into(i, if i % 2 == 0 { "" } else { "Recovery" }, &mut scratch);
        assert!(scratch.starts_with("ntfs"));
        probes += 1;
    }

    // 3. xhci (100 probes): overflow >32 slot logs, edge completion codes and BDF/ports
    for i in 0..100usize {
        let mut slots = XhciPortSlotList::new();
        let mut log = XhciSlotStopLog::new();
        for s_id in 0..48u8 {
            slots.push(s_id);
            log.record(s_id, s_id % 2 == 0);
        }
        assert_eq!(slots.as_slice().len(), 32);
        assert_eq!(log.len(), 32);
        assert_eq!(log.lookup(0), Some(true));
        assert_eq!(log.lookup(47), None);
        write_xhci_adb_err_into(i % 2 == 0, u32::MAX - i as u32, &mut scratch);
        write_xhci_setup_err_into(i as u8, "enable_slot", u32::MAX, &mut scratch);
        assert!(scratch.contains("0xffffffff"));
        probes += 1;
    }

    // 4. wifi/ax200 (110 probes): underflowing MPDU lengths, extreme hex/PCI/cmd values
    for i in 0..110usize {
        let len =
            ax200_normalized_mpdu_len(i % 16, i % 32, (i % 2 == 0).then_some(i % 40), i % 3 == 0);
        assert!(len <= i % 16);
        write_ax200_pci_err_into(
            i as u8,
            (i * 3) as u8,
            (i % 8) as u8,
            "bad",
            u64::MAX - i as u64,
            &mut scratch,
        );
        write_ax200_cmd_err_into(
            match i % 3 {
                0 => Ax200CmdErrKind::ExceedsSlot(usize::MAX),
                1 => Ax200CmdErrKind::Rejected,
                _ => Ax200CmdErrKind::TimedOut,
            },
            i as u8,
            (i * 7) as u8,
            &mut scratch,
        );
        assert!(scratch.starts_with("AX200 "));
        probes += 1;
    }

    // 5. storage_bridge (100 probes): empty/unusual paths & reuse across sizes
    for i in 0..100usize {
        let base = if i % 3 == 0 {
            ""
        } else {
            "/vol0/cranos/images/work"
        };
        let child = if i % 4 == 0 { "" } else { "stage.img" };
        build_guest_folder_child_payload_into(base, child, &mut bytes_scratch);
        assert_eq!(bytes_scratch.len(), base.len() + 1 + child.len());
        let src_len =
            build_guest_folder_rename_payload_into(base, child, "/vol0/dst", &mut bytes_scratch);
        assert_eq!(src_len, base.len() + 1 + child.len());
        format_storage_service_image_path_into("vol0", child, &mut scratch);
        assert!(scratch.ends_with(".img"));
        probes += 1;
    }

    // 6. hda (120 probes): huge/range-overflow conn lists, >8 widget hops, >32 pin candidates
    for i in 0..120usize {
        // Range expansion hitting 256-entry cap cleanly without panic
        let raw = [0x0001u16, 0x80FF, 0x0002, 0x80FF, 0x8000, 0x0000];
        let list = HdaConnList::expand(&raw, i % 2 == 0);
        assert!(list.len() <= 256);

        let mut path = HdaWidgetPath::empty();
        for hop in 0..12u8 {
            let ok = path.push_front(hop + 1, hop);
            assert_eq!(ok, hop < 8);
        }
        assert_eq!(path.len(), 8);

        let mut pins = HdaPinCandidates::new();
        for p in 0..40u8 {
            pins.push((p.wrapping_mul(7)) % 4, p, u32::from(p));
        }
        assert_eq!(pins.as_slice().len(), 32);
        pins.sort_by_priority();
        for w in pins.as_slice().windows(2) {
            assert!(w[0].0 <= w[1].0);
        }
        probes += 1;
    }

    assert!(
        probes >= 680,
        "expected >= 650 adversarial probes, ran {probes}"
    );
}

// --- 3. Race-free thread-local (0, 0, 0) steady-state canary over 15,000+ ops ---

#[test]
fn zero_alloc_steady_state_canary_all_6_drivers() {
    let ext4_blk = build_ext4_dir_block(&[
        (2, ".", 2),
        (2, "..", 2),
        (10, "config.toml", 1),
        (11, "qwen4.gguf", 1),
        (12, "models", 2),
    ]);
    let attr_list = build_ntfs_attr_list(&[
        (0x80, (1u64 << 48) | 40),
        (0xA0, (2u64 << 48) | 80),
        (0x80, (3u64 << 48) | 99),
    ]);
    let hda_raw = [0x02u16, 0x04, 0x87, 0x0A, 0x0D];

    let mut s = String::with_capacity(256);
    let mut payload = Vec::with_capacity(256);
    let mut extra = NtfsExtraRecordIds::new();

    let (checksum, allocs) = measure_allocs(|| {
        let mut acc = 1u64;
        for i in 0..2_500u64 {
            // 1. ext4
            for_each_ext4_dir_entry(&ext4_blk, 4096, |ino, name, ftype| {
                acc = acc.wrapping_add(u64::from(ino) + u64::from(ftype) + name.len() as u64);
                true
            });
            write_model_display_path_into(
                ModelSourcePrefix::Ext4,
                (i % 4) as usize,
                "/cranos/m.gguf",
                &mut s,
            );
            acc = fold_bytes(acc, s.as_bytes());
            write_ext4_openfile_stamp_into(
                0x1234_5678u128 + u128::from(i),
                9,
                4096,
                [1, 2, 3, 4, 5],
                &mut s,
            );
            acc = fold_bytes(acc, s.as_bytes());

            // 2. ntfs
            extra.clear();
            ntfs_parse_attr_list_into(&attr_list, 5, 0x80, &mut extra);
            write_ntfs_root_entry_name_into((i % 8) as usize, "Windows", &mut s);
            acc = fold_bytes(acc.wrapping_add(extra.len() as u64), s.as_bytes());

            // 3. xhci
            let mut slots = XhciPortSlotList::new();
            let mut log = XhciSlotStopLog::new();
            slots.push((i % 16) as u8 + 1);
            log.record((i % 16) as u8 + 1, true);
            write_xhci_adb_err_into(i % 2 == 0, (i % 32) as u32, &mut s);
            acc = fold_bytes(
                acc.wrapping_add(u64::from(log.was_stopped((i % 16) as u8 + 1))),
                s.as_bytes(),
            );

            // 4. wifi/ax200
            write_ax200_cmd_err_into(Ax200CmdErrKind::TimedOut, 1, (i & 0xFF) as u8, &mut s);
            acc = fold_bytes(
                acc.wrapping_add(ax200_normalized_mpdu_len(128, 26, Some(34), true) as u64),
                s.as_bytes(),
            );

            // 5. storage_bridge
            let src_len = build_guest_folder_rename_payload_into(
                "/vol0/cranos/images/job-1",
                "out.img",
                "/vol0/cranos/images/app.img",
                &mut payload,
            );
            format_storage_service_image_path_into("ntfs2", "chrome", &mut s);
            acc = fold_bytes(acc.wrapping_add(src_len as u64), &payload);
            acc = fold_bytes(acc, s.as_bytes());

            // 6. hda
            let conns = HdaConnList::expand(&hda_raw, false);
            let mut path = HdaWidgetPath::single(0x02, 0);
            let _ = path.push_front(0x0C, 1);
            let mut pins = HdaPinCandidates::new();
            pins.push(2, 0x21, 0x18);
            pins.push(0, 0x14, 0x10);
            pins.sort_by_priority();
            acc = acc.wrapping_add((conns.len() + path.len() + pins.as_slice().len()) as u64);
        }
        acc
    });

    assert_ne!(checksum, 0);
    assert_eq!(
        allocs,
        (0, 0, 0),
        "expected (0, 0, 0) steady-state allocs across 15,000+ ops, got {allocs:?}"
    );
}

// --- 4. Paired --release ABAB benchmarks across all 6 drivers ---

fn run_abab<FA, FB>(name: &str, mut bench_a: FA, mut bench_b: FB) -> AbabStats
where
    FA: FnMut() -> u64,
    FB: FnMut() -> u64,
{
    let ref_a = bench_a();
    let ref_b = bench_b();
    assert_ne!(ref_a, 0, "{name}: checksum must be non-zero");
    assert_eq!(
        ref_a, ref_b,
        "{name}: A/B checksum mismatch ({ref_a} != {ref_b})"
    );

    let mut a_best = Duration::MAX;
    let mut b_best = Duration::MAX;
    let mut a_alloc = (0, 0, 0);
    let mut b_alloc = (0, 0, 0);
    for round in 0..2 {
        let t0 = Instant::now();
        let (ca, aa) = measure_allocs(&mut bench_a);
        let da = t0.elapsed();
        let t1 = Instant::now();
        let (cb, ab) = measure_allocs(&mut bench_b);
        let db = t1.elapsed();
        assert_eq!(ca, cb, "{name}: round {round} mismatch");
        if da < a_best {
            a_best = da;
            a_alloc = aa;
        }
        if db < b_best {
            b_best = db;
            b_alloc = ab;
        }
    }
    let speedup = a_best.as_secs_f64() / b_best.as_secs_f64().max(1e-9);
    eprintln!(
        "[ABAB] {name:<44} A={:>8.3}ms ({:>7} allocs, {:>9} B)  B={:>8.3}ms ({:>7} allocs, {:>9} B)  speedup={speedup:.2}x",
        a_best.as_secs_f64() * 1e3,
        a_alloc.0 + a_alloc.1,
        a_alloc.2,
        b_best.as_secs_f64() * 1e3,
        b_alloc.0 + b_alloc.1,
        b_alloc.2,
    );
    (a_best, b_best, a_alloc, b_alloc)
}

#[test]
fn abab_hotpath_benchmarks_all_6_drivers() {
    let scale = if cfg!(debug_assertions) { 1 } else { 20 };

    // Workload 1: ext4 dir streaming + symlink rebuild + stamp/path formatting
    let ext4_blk = build_ext4_dir_block(&[
        (2, ".", 2),
        (2, "..", 2),
        (10, "README.md", 1),
        (11, "Makefile", 1),
        (12, "Cargo.toml", 1),
        (13, "notes.txt", 1),
        (14, "qwen4-35b-q4_k_m.gguf", 1),
        (15, "Downloads", 2),
        (16, "Pictures", 2),
        (17, "Documents", 2),
    ]);
    let mut s_ext4 = String::with_capacity(256);
    let (_, _, _, b1) = run_abab(
        "1_ext4_dir_stream_symlink_stamp",
        || {
            let mut acc = 1u64;
            for i in 0..(1_000 * scale) {
                let entries = legacy_ext4_list_block(black_box(&ext4_blk), 4096);
                for (ino, name, ftype) in entries {
                    acc = fold_bytes(
                        acc.wrapping_add(u64::from(ino) + u64::from(ftype)),
                        name.as_bytes(),
                    );
                }
                let sym = legacy_ext4_rebuild_symlink(&["usr", "lib"], "../share/data", &["a.bin"]);
                acc = fold_bytes(acc, sym.as_bytes());
                let stamp = format!(
                    "{:032x}:{}:{}:{}:{}.{}:{}.{}",
                    0x0123_4567_89ab_cdefu128 + i as u128,
                    42u32,
                    7u32,
                    1_048_576u64,
                    1_700_000_000u32,
                    123u32,
                    1_700_000_099u32,
                    456u32
                );
                acc = fold_bytes(acc, stamp.as_bytes());
            }
            acc
        },
        || {
            let mut acc = 1u64;
            for i in 0..(1_000 * scale) {
                for_each_ext4_dir_entry(black_box(&ext4_blk), 4096, |ino, name, ftype| {
                    acc = fold_bytes(
                        acc.wrapping_add(u64::from(ino) + u64::from(ftype)),
                        name.as_bytes(),
                    );
                    true
                });
                write_ext4_rebuilt_symlink_into(
                    &["usr", "lib"],
                    "../share/data",
                    &["a.bin"],
                    &mut s_ext4,
                );
                acc = fold_bytes(acc, s_ext4.as_bytes());
                write_ext4_openfile_stamp_into(
                    0x0123_4567_89ab_cdefu128 + i as u128,
                    42,
                    1_048_576,
                    [7, 1_700_000_000, 123, 1_700_000_099, 456],
                    &mut s_ext4,
                );
                acc = fold_bytes(acc, s_ext4.as_bytes());
            }
            acc
        },
    );
    assert_eq!(b1, (0, 0, 0));

    // Workload 2: ntfs $ATTRIBUTE_LIST stack collector + root entry name formatting
    let attr_list = build_ntfs_attr_list(&[
        (0x80, (1u64 << 48) | 50),
        (0xA0, (2u64 << 48) | 60),
        (0x80, (3u64 << 48) | 70),
        (0x80, (4u64 << 48) | 80),
        (0x80, (5u64 << 48) | 50),
        (0x80, (6u64 << 48) | 90),
    ]);
    let mut s_ntfs = String::with_capacity(64);
    let mut ids_ntfs = NtfsExtraRecordIds::new();
    let (_, _, _, b2) = run_abab(
        "2_ntfs_attr_list_and_root_names",
        || {
            let mut acc = 1u64;
            for i in 0..(2_000 * scale) {
                let ids = legacy_ntfs_parse_attr_list(black_box(&attr_list), 5, 0x80);
                for id in ids {
                    acc = acc.rotate_left(5).wrapping_add(id);
                }
                let root = format!("ntfs{} ({})", i % 4, "Windows");
                acc = fold_bytes(acc, root.as_bytes());
            }
            acc
        },
        || {
            let mut acc = 1u64;
            for i in 0..(2_000 * scale) {
                ids_ntfs.clear();
                ntfs_parse_attr_list_into(black_box(&attr_list), 5, 0x80, &mut ids_ntfs);
                for &id in ids_ntfs.as_slice() {
                    acc = acc.rotate_left(5).wrapping_add(id);
                }
                write_ntfs_root_entry_name_into(i % 4, "Windows", &mut s_ntfs);
                acc = fold_bytes(acc, s_ntfs.as_bytes());
            }
            acc
        },
    );
    assert_eq!(b2, (0, 0, 0));

    // Workload 3: xhci detach stack slot log + ADB/setup error formatting
    let mut s_xhci = String::with_capacity(128);
    let (_, _, _, b3) = run_abab(
        "3_xhci_detach_log_and_err_fmt",
        || {
            let mut acc = 1u64;
            for i in 0..(2_000 * scale) {
                let child_slots: Vec<u8> = vec![3, 5, 8];
                let mut disabled: Vec<(u8, bool)> = Vec::new();
                for s_id in child_slots.into_iter().rev() {
                    disabled.push((s_id, s_id != 5));
                }
                let stopped = disabled.contains(&(8, true));
                let e1 = format!("USB ADB IN error cc={}", (i % 32) as u32);
                let e2 = format!(
                    "port {} xHCI setup failed at {} (info={:#x})",
                    2u8,
                    "reset",
                    0x1000u32 + i as u32
                );
                acc = fold_bytes(acc.wrapping_add(u64::from(stopped)), e1.as_bytes());
                acc = fold_bytes(acc, e2.as_bytes());
            }
            acc
        },
        || {
            let mut acc = 1u64;
            for i in 0..(2_000 * scale) {
                let mut child_slots = XhciPortSlotList::new();
                child_slots.push(3);
                child_slots.push(5);
                child_slots.push(8);
                let mut disabled = XhciSlotStopLog::new();
                for &s_id in child_slots.as_slice().iter().rev() {
                    disabled.record(s_id, s_id != 5);
                }
                let stopped = disabled.was_stopped(8);
                write_xhci_adb_err_into(true, (i % 32) as u32, &mut s_xhci);
                acc = fold_bytes(acc.wrapping_add(u64::from(stopped)), s_xhci.as_bytes());
                write_xhci_setup_err_into(2, "reset", 0x1000u32 + i as u32, &mut s_xhci);
                acc = fold_bytes(acc, s_xhci.as_bytes());
            }
            acc
        },
    );
    assert_eq!(b3, (0, 0, 0));

    // Workload 4: wifi/ax200 direct command/status error formatters + exact MPDU sizing
    let mut s_ax = String::with_capacity(128);
    let (_, _, _, b4) = run_abab(
        "4_wifi_ax200_cmd_and_pci_err_fmt",
        || {
            let mut acc = 1u64;
            for i in 0..(2_000 * scale) {
                let m1 = format!(
                    "AX200 PCI {:02x}:{:02x}.{} has unusable BAR0 {:#x}",
                    4u8,
                    0u8,
                    0u8,
                    0xfc20_0000u64 + i as u64
                );
                let m2 = format!(
                    "AX200 host cmd ({:#x}:{:#x}) timed out",
                    1u8,
                    (i & 0xFF) as u8
                );
                let m3 = format!(
                    "AX200 ADD_STA failed status={:#x}",
                    0x8000u32 + (i & 0xFF) as u32
                );
                acc = fold_bytes(acc, m1.as_bytes());
                acc = fold_bytes(acc, m2.as_bytes());
                acc = fold_bytes(acc, m3.as_bytes());
            }
            acc
        },
        || {
            let mut acc = 1u64;
            for i in 0..(2_000 * scale) {
                write_ax200_pci_err_into(
                    4,
                    0,
                    0,
                    "has unusable BAR0",
                    0xfc20_0000 + i as u64,
                    &mut s_ax,
                );
                acc = fold_bytes(acc, s_ax.as_bytes());
                write_ax200_cmd_err_into(Ax200CmdErrKind::TimedOut, 1, (i & 0xFF) as u8, &mut s_ax);
                acc = fold_bytes(acc, s_ax.as_bytes());
                write_ax200_hex_status_err_into(
                    "AX200 ADD_STA failed status=",
                    0x8000 + (i & 0xFF) as u32,
                    &mut s_ax,
                );
                acc = fold_bytes(acc, s_ax.as_bytes());
            }
            acc
        },
    );
    assert_eq!(b4, (0, 0, 0));

    // Workload 5: storage_bridge GuestFolder child/rename payloads + image path formatting
    let mut pay_sb = Vec::with_capacity(128);
    let mut s_sb = String::with_capacity(64);
    let (_, _, _, b5) = run_abab(
        "5_storage_bridge_guest_folder_paths",
        || {
            let mut acc = 1u64;
            let base = "/vol0/cranos/images/job-17";
            let dst = "/vol0/cranos/images/chrome.img";
            for _ in 0..(2_000 * scale) {
                let mut below = String::with_capacity(1 + "output.img".len());
                below.push('/');
                below.push_str("output.img");
                let mut p1 = Vec::with_capacity(base.len() + below.len());
                p1.extend_from_slice(base.as_bytes());
                p1.extend_from_slice(below.as_bytes());
                let mut p2 = Vec::with_capacity(base.len() + below.len() + dst.len());
                p2.extend_from_slice(base.as_bytes());
                p2.extend_from_slice(below.as_bytes());
                p2.extend_from_slice(dst.as_bytes());
                let mut img = String::with_capacity(32);
                img.push('/');
                img.push_str("ntfs2");
                img.push_str("/cranos/images/");
                img.push_str("chrome");
                img.push_str(".img");
                acc = fold_bytes(acc, &p1);
                acc = fold_bytes(acc, &p2);
                acc = fold_bytes(acc, img.as_bytes());
            }
            acc
        },
        || {
            let mut acc = 1u64;
            let base = "/vol0/cranos/images/job-17";
            let dst = "/vol0/cranos/images/chrome.img";
            for _ in 0..(2_000 * scale) {
                build_guest_folder_child_payload_into(base, "output.img", &mut pay_sb);
                acc = fold_bytes(acc, &pay_sb);
                let _ =
                    build_guest_folder_rename_payload_into(base, "output.img", dst, &mut pay_sb);
                acc = fold_bytes(acc, &pay_sb);
                format_storage_service_image_path_into("ntfs2", "chrome", &mut s_sb);
                acc = fold_bytes(acc, s_sb.as_bytes());
            }
            acc
        },
    );
    assert_eq!(b5, (0, 0, 0));

    // Workload 6: hda stack conn-list + widget-path + pin candidates vs legacy Vec + insert(0) + sort
    let hda_raw = [0x02u16, 0x04, 0x87, 0x0A, 0x0D, 0x10];
    let (_, _, _, b6) = run_abab(
        "6_hda_conn_list_widget_path_pins",
        || {
            let mut acc = 1u64;
            for _ in 0..(2_000 * scale) {
                let mut conns = Vec::with_capacity(hda_raw.len());
                expand_hda_conn_list_into(black_box(&hda_raw), false, &mut conns);
                let mut path = vec![(0x02u8, 1u8)];
                path.insert(0, (0x0Cu8, 0u8));
                path.insert(0, (0x14u8, 2u8));
                let mut pins = vec![
                    (2u8, 0x21u8, 0x18u32),
                    (0, 0x14, 0x10),
                    (1, 0x1b, 0x10),
                    (0, 0x17, 0x14),
                ];
                pins.sort_by_key(|p| p.0);
                for &n in &conns {
                    acc = acc.rotate_left(3).wrapping_add(u64::from(n));
                }
                for &(nid, idx) in &path {
                    acc = acc
                        .rotate_left(3)
                        .wrapping_add(u64::from(nid) ^ u64::from(idx));
                }
                for &(_, nid, cap) in &pins {
                    acc = acc
                        .rotate_left(3)
                        .wrapping_add(u64::from(nid) + u64::from(cap));
                }
            }
            acc
        },
        || {
            let mut acc = 1u64;
            for _ in 0..(2_000 * scale) {
                let conns = HdaConnList::expand(black_box(&hda_raw), false);
                let mut path = HdaWidgetPath::single(0x02, 1);
                let _ = path.push_front(0x0C, 0);
                let _ = path.push_front(0x14, 2);
                let mut pins = HdaPinCandidates::new();
                pins.push(2, 0x21, 0x18);
                pins.push(0, 0x14, 0x10);
                pins.push(1, 0x1b, 0x10);
                pins.push(0, 0x17, 0x14);
                pins.sort_by_priority();
                for &n in conns.as_slice() {
                    acc = acc.rotate_left(3).wrapping_add(u64::from(n));
                }
                for &(nid, idx) in path.as_slice() {
                    acc = acc
                        .rotate_left(3)
                        .wrapping_add(u64::from(nid) ^ u64::from(idx));
                }
                for &(_, nid, cap) in pins.as_slice() {
                    acc = acc
                        .rotate_left(3)
                        .wrapping_add(u64::from(nid) + u64::from(cap));
                }
            }
            acc
        },
    );
    assert_eq!(b6, (0, 0, 0));
}
