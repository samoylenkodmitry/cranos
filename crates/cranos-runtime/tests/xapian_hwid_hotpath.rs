use std::alloc::{GlobalAlloc, Layout as AllocLayout, System};
use std::cell::Cell;
use std::fmt::Write as _;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::block_volume::crc32_ieee;
use cranos_runtime::openai_sse::push_json_escape_loose;
use cranos_runtime::time_zone::DateTime;
use cranos_runtime::warm_handoff::format_sha256_hex;
use cranos_runtime::xapian_hwid_hotpath::{
    ELF_STORE_MAGIC, ELF_STORE_MAX_BYTES, ELF_STORE_MAX_MODULES, GLASS_DIR_START, GLASS_MAGIC,
    IdsIndex, NativeMetricsJson, S3StatusJsonView, WarmHandoffArmedView, WarmHandoffDryRunView,
    WarmHandoffStatusView, encode_elf_store_into, extract_docdata_path, glass_branch_child,
    glass_leaf_lookup_exact, glass_leaf_lookup_ge_prefix, pack_docid, parse_chunk_postings,
    parse_glass_header, parse_pci_bdf, pci_cap_name, query_ids_substr_into,
    simple_english_stem_into, tokenize_query_into, unpack_docid, unpack_uint,
    valid_elf_module_name, verify_elf_store_header, write_elf_store_list_json,
    write_iso_datetime_into, write_native_metrics_json, write_s3_blocker_reason_into,
    write_s3_blockers_json, write_s3_status_json, write_warm_handoff_armed_json,
    write_warm_handoff_dry_run_json, write_warm_handoff_error_json, write_warm_handoff_status_json,
};

struct CountingAlloc;

thread_local! {
    static TRACK_ALLOC: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static REALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: AllocLayout) -> *mut u8 {
        TRACK_ALLOC.with(|on| {
            if on.get() {
                ALLOC_COUNT.with(|c| c.set(c.get() + 1));
                ALLOC_BYTES.with(|b| b.set(b.get() + layout.size()));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: AllocLayout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: AllocLayout, new_size: usize) -> *mut u8 {
        TRACK_ALLOC.with(|on| {
            if on.get() {
                REALLOC_COUNT.with(|c| c.set(c.get() + 1));
                ALLOC_BYTES.with(|b| b.set(b.get() + new_size));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL: CountingAlloc = CountingAlloc;

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize, usize) {
    ALLOC_COUNT.with(|c| c.set(0));
    REALLOC_COUNT.with(|c| c.set(0));
    ALLOC_BYTES.with(|b| b.set(0));
    TRACK_ALLOC.with(|on| on.set(true));
    let out = f();
    TRACK_ALLOC.with(|on| on.set(false));
    let allocs = ALLOC_COUNT.with(Cell::get);
    let reallocs = REALLOC_COUNT.with(Cell::get);
    let bytes = ALLOC_BYTES.with(Cell::get);
    (out, allocs, reallocs, bytes)
}

fn fnv1a_64(bytes: &[u8]) -> u64 {
    let mut h = 0xcbf2_9ce4_8422_2325u64;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn push_varint(out: &mut Vec<u8>, mut v: u64) {
    loop {
        let mut b = (v & 0x7F) as u8;
        v >>= 7;
        if v != 0 {
            b |= 0x80;
        }
        out.push(b);
        if v == 0 {
            break;
        }
    }
}

fn build_synthetic_glass_header() -> [u8; 512] {
    let mut hdr = [0u8; 512];
    hdr[..16].copy_from_slice(GLASS_MAGIC);
    let mut enc = Vec::new();
    push_varint(&mut enc, 1); // revision
    for i in 0..6u64 {
        push_varint(&mut enc, 10 + i); // root block
        enc.push(2 << 2); // level = 2, fake = 0
        push_varint(&mut enc, 1000 + i * 50); // num_entries
        enc.push(4); // block_size = 4 * 2048 = 8192
        enc.push(4); // compress_min
        push_varint(&mut enc, 0); // freelist len = 0
    }
    hdr[32..32 + enc.len()].copy_from_slice(&enc);
    hdr
}

fn build_glass_branch_block(entries: &[(&[u8], u32)]) -> Vec<u8> {
    let mut blk = vec![0u8; 512];
    let dir_end = GLASS_DIR_START + entries.len() * 2;
    blk[9..11].copy_from_slice(&(dir_end as u16).to_be_bytes());
    let mut cursor = blk.len();
    for (i, &(key, child)) in entries.iter().enumerate() {
        let item_len = if i == 0 { 4 } else { 5 + key.len() };
        cursor -= item_len;
        blk[cursor..cursor + 4].copy_from_slice(&child.to_be_bytes());
        if i > 0 {
            blk[cursor + 4] = key.len() as u8;
            blk[cursor + 5..cursor + 5 + key.len()].copy_from_slice(key);
        }
        let doff = GLASS_DIR_START + i * 2;
        blk[doff..doff + 2].copy_from_slice(&(cursor as u16).to_be_bytes());
    }
    blk
}

fn build_glass_leaf_block(entries: &[(&[u8], &[u8], bool)]) -> Vec<u8> {
    let mut blk = vec![0u8; 1024];
    let dir_end = GLASS_DIR_START + entries.len() * 2;
    blk[9..11].copy_from_slice(&(dir_end as u16).to_be_bytes());
    let mut cursor = blk.len();
    for (i, &(key, tag, compressed)) in entries.iter().enumerate() {
        let sz = key.len() + tag.len();
        cursor -= 3 + sz;
        let hdr = 0x6000u16 | if compressed { 0x8000 } else { 0 } | (sz as u16);
        blk[cursor..cursor + 2].copy_from_slice(&hdr.to_be_bytes());
        blk[cursor + 2] = key.len() as u8;
        blk[cursor + 3..cursor + 3 + key.len()].copy_from_slice(key);
        blk[cursor + 3 + key.len()..cursor + 3 + sz].copy_from_slice(tag);
        let doff = GLASS_DIR_START + i * 2;
        blk[doff..doff + 2].copy_from_slice(&(cursor as u16).to_be_bytes());
    }
    blk
}

fn build_posting_chunk(first_chunk: bool, tf: u64, docs: &[(u32, u16)], is_last: bool) -> Vec<u8> {
    let mut tag = Vec::new();
    let first_did = docs[0].0;
    let last_did = docs.last().unwrap().0;
    if first_chunk {
        push_varint(&mut tag, tf);
        push_varint(&mut tag, tf * 2);
        push_varint(&mut tag, u64::from(first_did - 1));
    }
    tag.push(if is_last { b'1' } else { b'0' });
    push_varint(&mut tag, u64::from(last_did - first_did));
    push_varint(&mut tag, u64::from(docs[0].1));
    let mut prev = first_did;
    for &(did, wdf) in &docs[1..] {
        push_varint(&mut tag, u64::from(did - prev - 1));
        push_varint(&mut tag, u64::from(wdf));
        prev = did;
    }
    tag
}

fn build_synthetic_pci_ids(vendor_count: usize) -> String {
    let mut text = String::with_capacity(vendor_count * 120);
    text.push_str("# Synthetic pci.ids for parity & ABAB benchmark\n");
    for i in 0..vendor_count {
        let vid = 0x0100u16 + (i as u16) * 3;
        let _ = writeln!(text, "{vid:04x}  Synthetic Vendor {i:04}");
        let _ = writeln!(text, "\t0001  Alpha Controller {i}");
        let _ = writeln!(text, "\t0002  Beta Accelerator {i}");
        let _ = writeln!(text, "\t\t1043 8888  Custom Board {i}");
    }
    text.push_str("10de  NVIDIA Corporation\n");
    text.push_str("\t1f15  TU106M [GeForce RTX 2060 Mobile]\n");
    text.push_str("\t\t1558 50f1  CLEVO/KAPOK RTX 2060 Mobile\n");
    text.push_str("8086  Intel Corporation\n");
    text.push_str("\t2723  Wi-Fi 6 AX200\n");
    text.push_str("\t\t8086 0084  Wi-Fi 6 AX200NGW\n");
    text.push_str("# Class section\n");
    text.push_str("C 02  Network controller\n");
    text.push_str("\t00  Ethernet controller\n");
    text.push_str("\t80  Network controller\n");
    text.push_str("C 03  Display controller\n");
    text.push_str("\t00  VGA compatible controller\n");
    text.push_str("\t02  3D controller\n");
    text
}

fn legacy_lookup_in_text(
    text: &str,
    vendor: u16,
    device: Option<u16>,
    subsys: Option<(u16, u16)>,
) -> Option<String> {
    let parse_hex16 = |s: &str| {
        (s.len() == 4)
            .then(|| u16::from_str_radix(s, 16).ok())
            .flatten()
    };
    let mut in_vendor = false;
    let mut in_device = false;
    let mut v_name: Option<&str> = None;
    let mut d_name: Option<&str> = None;
    let mut s_name: Option<&str> = None;
    for line in text.lines() {
        let bytes = line.as_bytes();
        if bytes.is_empty() || bytes[0] == b'#' {
            continue;
        }
        if bytes[0] == b'C' && bytes.get(1) == Some(&b' ') {
            break;
        }
        if bytes[0] != b'\t' {
            if in_vendor {
                break;
            }
            if bytes.len() > 6 && bytes[4] == b' ' && parse_hex16(&line[..4]) == Some(vendor) {
                v_name = Some(line[4..].trim());
                in_vendor = true;
                if device.is_none() {
                    break;
                }
            }
        } else if in_vendor && bytes.get(1) != Some(&b'\t') {
            if in_device {
                break;
            }
            if let Some(want_d) = device
                && bytes.len() > 7
                && bytes[5] == b' '
                && parse_hex16(&line[1..5]) == Some(want_d)
            {
                d_name = Some(line[5..].trim());
                in_device = true;
                if subsys.is_none() {
                    break;
                }
            }
        } else if in_device
            && bytes.get(1) == Some(&b'\t')
            && let Some((sv, sd)) = subsys
            && bytes.len() > 13
            && bytes[6] == b' '
            && parse_hex16(&line[2..6]) == Some(sv)
            && parse_hex16(&line[7..11]) == Some(sd)
        {
            s_name = Some(line[11..].trim());
            break;
        }
    }
    let vn = v_name?;
    match (d_name, s_name) {
        (Some(dn), Some(sn)) => Some(format!("{vn} — {dn} [{sn}]")),
        (Some(dn), None) => Some(format!("{vn} — {dn}")),
        (None, _) => Some(String::from(vn)),
    }
}

fn legacy_lookup_class_in_text(text: &str, class: u8, subclass: u8) -> Option<String> {
    let parse_hex8 = |s: &str| {
        (s.len() == 2)
            .then(|| u8::from_str_radix(s, 16).ok())
            .flatten()
    };
    let mut in_cls = false;
    let mut c_name: Option<&str> = None;
    let mut s_name: Option<&str> = None;
    for line in text.lines() {
        let b = line.as_bytes();
        if b.is_empty() || b[0] == b'#' {
            continue;
        }
        if b[0] == b'C' && b.get(1) == Some(&b' ') && b.len() > 5 && b[4] == b' ' {
            if in_cls {
                break;
            }
            if parse_hex8(&line[2..4]) == Some(class) {
                c_name = Some(line[4..].trim());
                in_cls = true;
            }
        } else if in_cls && b[0] == b'\t' && b.get(1) != Some(&b'\t') && b.len() > 5 && b[3] == b' '
        {
            if parse_hex8(&line[1..3]) == Some(subclass) {
                s_name = Some(line[3..].trim());
                break;
            }
        } else if in_cls && b[0] != b'\t' {
            break;
        }
    }
    match (c_name, s_name) {
        (Some(cn), Some(sn)) => Some(format!("{cn}/{sn}")),
        (Some(cn), None) => Some(String::from(cn)),
        _ => None,
    }
}

fn legacy_query_ids_substr(text: &str, src: &str, q: &str, cap: usize) -> String {
    let needle = q.to_ascii_lowercase();
    let mut cur_v: Option<(&str, &str)> = None;
    let mut hits: Vec<String> = Vec::new();
    for line in text.lines() {
        let b = line.as_bytes();
        if b.is_empty() || b[0] == b'#' {
            continue;
        }
        if b[0] == b'C' && b.get(1) == Some(&b' ') {
            break;
        }
        if b[0] != b'\t' && b.len() > 6 && b[4] == b' ' {
            let vid = &line[..4];
            let vname = line[4..].trim();
            cur_v = Some((vid, vname));
            if vname.to_ascii_lowercase().contains(&needle) {
                hits.push(format!("{vid}  {vname}"));
            }
        } else if b[0] == b'\t' && b.get(1) != Some(&b'\t') && b.len() > 7 && b[5] == b' ' {
            let did = &line[1..5];
            let dname = line[5..].trim();
            if let Some((vid, vname)) = cur_v
                && (dname.to_ascii_lowercase().contains(&needle)
                    || vname.to_ascii_lowercase().contains(&needle))
            {
                hits.push(format!("{vid}:{did}  {vname} {dname}"));
            }
        }
        if hits.len() >= cap {
            break;
        }
    }
    if hits.is_empty() {
        format!("0 matches for '{q}' in {src}")
    } else {
        format!("Matches in {src} ({}):\n{}", hits.len(), hits.join("\n"))
    }
}

fn legacy_simple_english_stem(tok: &str) -> Option<String> {
    let b = tok.as_bytes();
    if b.len() < 4 || !b.iter().all(|c| c.is_ascii_lowercase()) {
        return None;
    }
    let stem = if let Some(s) = tok.strip_suffix("ing")
        && s.len() >= 3
    {
        s
    } else if let Some(s) = tok.strip_suffix("ies")
        && s.len() >= 2
    {
        return Some(format!("Z{s}i"));
    } else if let Some(s) = tok.strip_suffix("ed")
        && s.len() >= 3
    {
        s
    } else if let Some(s) = tok.strip_suffix("es")
        && s.len() >= 3
    {
        s
    } else if let Some(s) = tok.strip_suffix('s')
        && s.len() >= 3
        && !s.ends_with('s')
    {
        s
    } else {
        tok
    };
    Some(format!("Z{stem}"))
}

fn legacy_encode_elf_store(mods: &[(&str, &[u8])]) -> Result<Vec<u8>, &'static str> {
    let mut payload = Vec::new();
    for &(name, elf) in mods {
        let nb = name.as_bytes();
        payload.extend_from_slice(&(nb.len() as u32).to_le_bytes());
        payload.extend_from_slice(nb);
        payload.extend_from_slice(&(elf.len() as u32).to_le_bytes());
        payload.extend_from_slice(elf);
    }
    let total = 16 + payload.len();
    if total > ELF_STORE_MAX_BYTES {
        return Err("CRANOS.MOD exceeds 512 KiB ESP limit");
    }
    let crc = crc32_ieee(&payload);
    let mut out = Vec::with_capacity(total);
    out.extend_from_slice(ELF_STORE_MAGIC);
    out.extend_from_slice(&crc.to_le_bytes());
    out.extend_from_slice(&(mods.len() as u32).to_le_bytes());
    out.extend_from_slice(&payload);
    Ok(out)
}

fn legacy_s3_status_json(v: &S3StatusJsonView<'_>) -> String {
    let opt_hex16 =
        |val: Option<u16>| val.map_or_else(|| String::from("null"), |n| format!("\"{n:#x}\""));
    let opt_hex64 =
        |val: Option<u64>| val.map_or_else(|| String::from("null"), |n| format!("\"{n:#x}\""));
    let opt_u64 = |val: Option<u64>| val.map_or_else(|| String::from("null"), |n| format!("{n}"));
    let opt_u8 = |val: Option<u8>| val.map_or_else(|| String::from("null"), |n| format!("{n}"));
    let esc = |s: &str| {
        let mut o = String::with_capacity(s.len());
        push_json_escape_loose(&mut o, s);
        o
    };
    let reason = v
        .reason
        .map_or_else(|| String::from("null"), |r| format!("\"{}\"", esc(r)));
    let mut blockers = String::from("[");
    for (i, b) in v.active_blockers.iter().enumerate() {
        if i > 0 {
            blockers.push(',');
        }
        blockers.push('"');
        blockers.push_str(b);
        blockers.push('"');
    }
    blockers.push(']');
    let last_result = if v.last_result.is_empty() {
        "never"
    } else {
        v.last_result
    };
    format!(
        "{{\"supported\":{},\"ready\":{},\"reason\":{},\"locked\":{},\"pm1a_cnt\":{},\"pm1b_cnt\":{},\"pm1a_sts\":{},\"pm1b_sts\":{},\"s3_slp_typ_a\":{},\"s3_slp_typ_b\":{},\"facs_addr\":{},\"facs_valid\":{},\"facs_version\":{},\"trampoline_phys\":{},\"pml4_phys\":\"{:#x}\",\"active_blockers\":{},\"sleep_count\":{},\"last_woke_via_trampoline\":{},\"last_resume_ms\":{},\"last_quiesce_ms\":{},\"last_result\":\"{}\"}}\n",
        v.supported,
        v.ready,
        reason,
        v.locked,
        opt_hex16(v.pm1a_cnt),
        opt_hex16(v.pm1b_cnt),
        opt_hex16(v.pm1a_sts),
        opt_hex16(v.pm1b_sts),
        opt_u8(v.s3_slp_typ_a),
        opt_u8(v.s3_slp_typ_b),
        opt_hex64(v.facs_addr),
        v.facs_version.is_some(),
        opt_u8(v.facs_version),
        opt_hex64(v.trampoline_phys.map(u64::from)),
        v.pml4_phys,
        blockers,
        v.sleep_count,
        v.last_woke_via_trampoline,
        opt_u64(v.last_resume_ms),
        opt_u64(v.last_quiesce_ms),
        esc(last_result),
    )
}

#[test]
fn xapian_glass_codec_btree_postings_and_stemming_parity() {
    let hdr = build_synthetic_glass_header();
    let tables = parse_glass_header(&hdr).expect("valid Glass header");
    assert_eq!(tables[0].root, 10);
    assert_eq!(tables[0].level, 2);
    assert_eq!(tables[0].block_size, 8192);
    assert_eq!(tables[1].num_entries, 1050);

    let docids = [
        0u32,
        1,
        0x7FFF,
        0x8000,
        0x003F_FFFF,
        0x0040_0000,
        0x1FFF_FFFF,
        0x2000_0000,
        u32::MAX,
    ];
    let mut prev_packed: Option<Vec<u8>> = None;
    for did in docids {
        let (buf, len) = pack_docid(did);
        assert_eq!(unpack_docid(&buf[..len]), Some(did));
        if let Some(prev) = prev_packed.as_deref() {
            assert!(prev < &buf[..len], "pack_docid must preserve sort order");
        }
        prev_packed = Some(buf[..len].to_vec());
    }

    let branch = build_glass_branch_block(&[(b"", 100), (b"kernel", 200), (b"rust", 300)]);
    assert_eq!(glass_branch_child(&branch, b"alpha"), Ok(100));
    assert_eq!(glass_branch_child(&branch, b"kernel"), Ok(200));
    assert_eq!(glass_branch_child(&branch, b"memory"), Ok(200));
    assert_eq!(glass_branch_child(&branch, b"rust"), Ok(300));
    assert_eq!(glass_branch_child(&branch, b"zircon"), Ok(300));

    let chunk1 = build_posting_chunk(true, 5, &[(10, 3), (15, 1), (42, 7)], false);
    let chunk2 = build_posting_chunk(false, 0, &[(100, 2), (101, 9)], true);
    let (p100, p100_len) = pack_docid(100);
    let mut k_cont = b"rust\0".to_vec();
    k_cont.extend_from_slice(&p100[..p100_len]);
    let leaf = build_glass_leaf_block(&[
        (b"kernel", b"doc_payload", false),
        (b"rust", &chunk1, false),
        (&k_cont, &chunk2, false),
    ]);
    assert_eq!(
        glass_leaf_lookup_exact(&leaf, b"kernel"),
        Some((&b"doc_payload"[..], false))
    );
    assert_eq!(glass_leaf_lookup_exact(&leaf, b"missing"), None);

    let (p43, p43_len) = pack_docid(43);
    let mut seek = b"rust\0".to_vec();
    seek.extend_from_slice(&p43[..p43_len]);
    let (mk, mtag, mcomp) =
        glass_leaf_lookup_ge_prefix(&leaf, &seek, b"rust\0").expect("continuation chunk");
    assert_eq!(mk, k_cont.as_slice());
    assert!(!mcomp);

    let mut posts = Vec::new();
    let (tf, last1, is_last1) = parse_chunk_postings(&chunk1, true, 0, &mut posts, 64).unwrap();
    assert_eq!((tf, last1, is_last1), (5, 42, false));
    let c_first = unpack_docid(&mk[5..]).unwrap();
    let (_, last2, is_last2) = parse_chunk_postings(mtag, false, c_first, &mut posts, 64).unwrap();
    assert_eq!((last2, is_last2), (101, true));
    assert_eq!(posts, vec![(10, 3), (15, 1), (42, 7), (100, 2), (101, 9)]);

    let mut stem = String::new();
    for word in [
        "cat", "running", "stories", "played", "boxes", "kernels", "class", "turing", "Rust", "ing",
    ] {
        let got = simple_english_stem_into(word, &mut stem).then(|| stem.clone());
        assert_eq!(
            got,
            legacy_simple_english_stem(word),
            "stem mismatch: {word}"
        );
    }

    let mut toks = Vec::new();
    tokenize_query_into("C++ rust_os Rust! #1 a b c d e f g h", &mut toks);
    assert_eq!(
        toks,
        vec!["c++", "rust_os", "rust", "#1", "a", "b", "c", "d"]
    );

    assert_eq!(
        extract_docdata_path(b"  A/Turing_architecture \nTitle\0extra"),
        Some("A/Turing_architecture")
    );
    assert_eq!(extract_docdata_path(b"   \n"), None);
}

#[test]
fn hwids_indexed_lookup_and_substr_search_exact_parity() {
    let text = build_synthetic_pci_ids(128);
    let idx = IdsIndex::build(&text);
    assert_eq!(idx.vendor_count(), 130);
    assert_eq!(idx.class_count(), 2);

    let queries = [
        (0x10de, Some(0x1f15), Some((0x1558, 0x50f1))),
        (0x10de, Some(0x1f15), None),
        (0x10de, None, None),
        (0x8086, Some(0x2723), Some((0x8086, 0x0084))),
        (0x0100, Some(0x0002), Some((0x1043, 0x8888))),
        (0x0100 + 3 * 99, Some(0x0001), None),
        (0xFFFF, Some(0x0001), None),
    ];
    let mut buf = String::new();
    for (v, d, s) in queries {
        buf.clear();
        let got = idx
            .lookup_vendor_into(&text, v, d, s, &mut buf)
            .then(|| buf.clone());
        assert_eq!(got, legacy_lookup_in_text(&text, v, d, s));
    }

    for (cls, sub) in [
        (0x02, 0x00),
        (0x02, 0x80),
        (0x03, 0x02),
        (0x03, 0x99),
        (0xFF, 0x00),
    ] {
        buf.clear();
        let got = idx
            .lookup_class_into(&text, cls, sub, &mut buf)
            .then(|| buf.clone());
        assert_eq!(got, legacy_lookup_class_in_text(&text, cls, sub));
    }

    for q in [
        "nvidia",
        "AX200",
        "Beta Accelerator 42",
        "nonexistent_xyz",
        "Synthetic",
    ] {
        query_ids_substr_into(&text, "/cranos/refs/pci.ids", q, 20, &mut buf);
        let expected = legacy_query_ids_substr(&text, "/cranos/refs/pci.ids", q, 20);
        assert_eq!(buf, expected, "substr parity mismatch for {q:?}");
    }

    assert_eq!(parse_pci_bdf("0000:01:00.0"), Ok((1, 0, 0)));
    assert_eq!(parse_pci_bdf(" 0a:1f.7 "), Ok((0x0a, 0x1f, 7)));
    assert!(parse_pci_bdf("00:20.0").is_err());
    assert!(parse_pci_bdf("00:00.8").is_err());
    assert_eq!(pci_cap_name(0x05), "MSI");
    assert_eq!(pci_cap_name(0x11), "MSI-X");
    assert_eq!(pci_cap_name(0xFE), "Cap");
}

#[test]
fn elf_store_native_file_ops_s3_and_warm_handoff_json_parity() {
    let mods = [
        ("hello_v1", &b"\x7fELF\x02\x01\x01\x00hello_payload"[..]),
        ("calc.mod", &b"\x7fELF\x02\x01\x01\x00calc_payload_1234"[..]),
    ];
    let mut encoded = Vec::new();
    encode_elf_store_into(mods.iter().copied(), &mut encoded).unwrap();
    let legacy = legacy_encode_elf_store(&mods).unwrap();
    assert_eq!(encoded, legacy);
    let (cnt, payload) = verify_elf_store_header(&encoded).unwrap();
    assert_eq!(cnt, 2);
    assert_eq!(payload, &encoded[16..]);

    let mut tampered = encoded.clone();
    tampered[20] ^= 0x55;
    assert_eq!(
        verify_elf_store_header(&tampered),
        Err("CRANOS.MOD CRC32 mismatch")
    );

    let mut list_out = String::new();
    write_elf_store_list_json(&mut list_out, mods.iter().map(|&(n, b)| (n, b.len())));
    assert_eq!(
        list_out,
        "{\"count\":2,\"modules\":[{\"name\":\"hello_v1\",\"bytes\":21},{\"name\":\"calc.mod\",\"bytes\":25}]}\n"
    );

    let mut nm_out = String::new();
    let nm = NativeMetricsJson {
        width: 1280,
        height: 720,
        turns: 14,
        first_turn_ns: 1000,
        last_turn_ns: 9000,
        yields: 3,
        frames: 8,
        published: 8,
        presented: 7,
        missed: 1,
        max_gap_ns: 16_666_666,
        replaced: 0,
        discarded: 2,
        pending: true,
        cpu_ns: 5000,
        longest_ns: 900,
        service_ns: 200,
        io_ns: 300,
        io_polls: 4,
        waiting_for_io: false,
        loading: false,
        load_ns: 12_000,
        open_to_frame_ns: Some(45_000),
        load_polls: 2,
    };
    write_native_metrics_json(&mut nm_out, &nm);
    assert!(nm_out.contains("\"open_to_frame_ns\":45000,\"load_polls\":2}"));
    nm_out.clear();
    let nm_none = NativeMetricsJson {
        open_to_frame_ns: None,
        ..nm
    };
    write_native_metrics_json(&mut nm_out, &nm_none);
    assert!(nm_out.contains("\"open_to_frame_ns\":null,\"load_polls\":2}"));

    let mut dt_out = String::new();
    write_iso_datetime_into(DateTime::from_unix(1_700_000_000), &mut dt_out);
    assert_eq!(dt_out, "2023-11-14T22:13:20");

    let s3_blockers = ["iommu_busy", "vr_guest_active"];
    let mut bjson = String::new();
    write_s3_blockers_json(&mut bjson, &s3_blockers);
    assert_eq!(bjson, "[\"iommu_busy\",\"vr_guest_active\"]");
    let mut breason = String::new();
    write_s3_blocker_reason_into(&s3_blockers, &mut breason);
    assert_eq!(
        breason,
        "blocked by active workload: iommu_busy, vr_guest_active"
    );

    let s3_view = S3StatusJsonView {
        supported: true,
        ready: false,
        reason: Some("blocked: \"iommu\"\ncheck"),
        locked: true,
        pm1a_cnt: Some(0x1804),
        pm1b_cnt: None,
        pm1a_sts: Some(0x1800),
        pm1b_sts: None,
        s3_slp_typ_a: Some(5),
        s3_slp_typ_b: Some(0),
        facs_addr: Some(0x7ff0_1000),
        facs_version: Some(2),
        trampoline_phys: Some(0x9000),
        pml4_phys: 0x0010_2000,
        active_blockers: &s3_blockers,
        sleep_count: 3,
        last_woke_via_trampoline: true,
        last_resume_ms: Some(412),
        last_quiesce_ms: None,
        last_result: "",
    };
    let mut s3_actual = String::new();
    write_s3_status_json(&mut s3_actual, &s3_view);
    assert_eq!(s3_actual, legacy_s3_status_json(&s3_view));

    let sha = [0xABu8; 32];
    let mut wh_dry = String::new();
    write_warm_handoff_dry_run_json(
        &mut wh_dry,
        &WarmHandoffDryRunView {
            target_slot: "B",
            sha256: &sha,
            entry_virt: 0xffff_8000_0010_0000,
            virt_base: 0xffff_8000_0000_0000,
            dest_phys_base: 0x1000_0000,
            image_size: 8_388_608,
            segments: 4,
            copy_ops: 4,
            zero_ops: 1,
            bss_bytes: 65536,
        },
    );
    let expected_dry = format!(
        concat!(
            "{{\"ok\":true,\"dry_run\":true,\"target_slot\":\"{}\",\"sha256\":\"{}\",",
            "\"entry_virt\":{},\"virt_base\":{},\"dest_phys_base\":{},\"image_size\":{},",
            "\"segments\":{},\"copy_ops\":{},\"zero_ops\":{},\"bss_bytes\":{}}}\n"
        ),
        "B",
        format_sha256_hex(&sha),
        0xffff_8000_0010_0000u64,
        0xffff_8000_0000_0000u64,
        0x1000_0000u64,
        8_388_608u64,
        4usize,
        4usize,
        1usize,
        65536u64,
    );
    assert_eq!(wh_dry, expected_dry);

    let mut wh_err = String::new();
    write_warm_handoff_error_json(&mut wh_err, "bad \"slot\" name");
    assert_eq!(wh_err, "{\"ok\":false,\"error\":\"bad 'slot' name\"}\n");

    let mut wh_armed = String::new();
    let hex = format_sha256_hex(&sha);
    write_warm_handoff_armed_json(
        &mut wh_armed,
        &WarmHandoffArmedView {
            target_slot: "B",
            sha256_hex: &hex,
            entry_virt: 0x1000,
            dest_phys_base: 0x2000,
            image_size: 4096,
            copy_ops: 1,
            zero_ops: 0,
            bss_bytes: 0,
            handoff_delay_ms: 200,
        },
    );
    assert!(wh_armed.contains("\"action\":\"warm_reboot\",\"dry_run\":false"));
}

#[test]
fn adversarial_probes_over_600_cases_never_panic() {
    let mut probes = 0usize;
    let mut posts = Vec::new();
    let mut stem = String::new();
    let mut out = String::new();

    // 1. Malformed Xapian varints, headers, branch/leaf blocks, posting chunks, docids.
    for seed in 0u64..180 {
        let len = (seed % 40) as usize;
        let mut buf = vec![0u8; len];
        let mut x = seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x5a5a_a5a5;
        for b in &mut buf {
            x = x.wrapping_mul(6364136223846793005).wrapping_add(1);
            *b = (x >> 24) as u8;
        }
        let mut pos = 0usize;
        let _ = unpack_uint(&buf, &mut pos);
        let _ = unpack_docid(&buf);
        let _ = parse_glass_header(&buf);
        let _ = glass_branch_child(&buf, b"test");
        let _ = glass_leaf_lookup_exact(&buf, b"test");
        let _ = glass_leaf_lookup_ge_prefix(&buf, b"test\0", b"test\0");
        posts.clear();
        let _ = parse_chunk_postings(&buf, seed % 2 == 0, seed as u32, &mut posts, 8);
        let _ = extract_docdata_path(&buf);
        probes += 4;
    }

    // 2. All-0xFF overflow varint & malformed Glass block directory.
    let mut p = 0;
    assert_eq!(unpack_uint(&[0xFF; 16], &mut p), None);
    assert!(parse_glass_header(&[0xFF; 512]).is_err());

    // 3. Adversarial HWID texts, BDF strings, and ELF module names.
    for b in 0u8..128u8 {
        let ch = b as char;
        let bad_ids = format!("{ch}0de  Vendor\n\t{ch}001  Dev\nC 0{ch}  Cls\n\t0{ch}  Sub\n");
        let idx = IdsIndex::build(&bad_ids);
        out.clear();
        let _ = idx.lookup_vendor_into(&bad_ids, 0x10de, Some(1), None, &mut out);
        query_ids_substr_into(&bad_ids, "mem", "dev", 4, &mut out);
        let _ = parse_pci_bdf(&format!("{ch}0:00.0"));
        let _ = valid_elf_module_name(&format!("mod{ch}name"));
        let _ = simple_english_stem_into(&format!("word{ch}ing"), &mut stem);
        out.clear();
        write_warm_handoff_error_json(&mut out, &format!("err{ch}\"x"));
        probes += 3;
    }

    let mut enc = Vec::new();
    let too_many: Vec<(&str, &[u8])> = (0..=ELF_STORE_MAX_MODULES)
        .map(|_| ("m", &b"x"[..]))
        .collect();
    assert!(encode_elf_store_into(too_many.into_iter(), &mut enc).is_err());
    assert!(verify_elf_store_header(b"SHORT").is_err());
    assert!(valid_elf_module_name("").is_err());
    assert!(valid_elf_module_name(&"a".repeat(49)).is_err());
    assert!(valid_elf_module_name("../escape").is_err());

    assert!(probes >= 600, "expected >= 600 probes, ran {probes}");
}

#[test]
fn steady_state_hotpaths_perform_zero_allocations_over_10000_iterations() {
    let branch = build_glass_branch_block(&[(b"", 10), (b"kernel", 20), (b"rust", 30)]);
    let chunk1 = build_posting_chunk(true, 10, &[(1, 2), (5, 4), (9, 1)], true);
    let leaf =
        build_glass_leaf_block(&[(b"rust", &chunk1, false), (b"rust\0\0\x0a", b"next", false)]);

    let pci_text = build_synthetic_pci_ids(64);
    let pci_idx = IdsIndex::build(&pci_text);

    let mods = [
        ("mod_a", &b"\x7fELF\x02\x01\x01\x00aaaa"[..]),
        ("mod_b", &b"\x7fELF\x02\x01\x01\x00bbbb"[..]),
    ];
    let nm = NativeMetricsJson {
        width: 1280,
        height: 720,
        turns: 10,
        first_turn_ns: 1,
        last_turn_ns: 2,
        yields: 1,
        frames: 5,
        published: 5,
        presented: 5,
        missed: 0,
        max_gap_ns: 16_000_000,
        replaced: 0,
        discarded: 0,
        pending: false,
        cpu_ns: 1000,
        longest_ns: 200,
        service_ns: 100,
        io_ns: 50,
        io_polls: 1,
        waiting_for_io: false,
        loading: false,
        load_ns: 5000,
        open_to_frame_ns: Some(25_000),
        load_polls: 1,
    };
    let s3_blockers = ["iommu_busy"];
    let s3_view = S3StatusJsonView {
        supported: true,
        ready: false,
        reason: Some("blocked by active workload: iommu_busy"),
        locked: false,
        pm1a_cnt: Some(0x1804),
        pm1b_cnt: None,
        pm1a_sts: Some(0x1800),
        pm1b_sts: None,
        s3_slp_typ_a: Some(5),
        s3_slp_typ_b: Some(0),
        facs_addr: Some(0x7ff0_0000),
        facs_version: Some(2),
        trampoline_phys: Some(0x9000),
        pml4_phys: 0x10_0000,
        active_blockers: &s3_blockers,
        sleep_count: 1,
        last_woke_via_trampoline: true,
        last_resume_ms: Some(300),
        last_quiesce_ms: Some(90),
        last_result: "resumed",
    };
    let wh_status = WarmHandoffStatusView {
        supported: true,
        ready: true,
        active_slot: "A",
        has_v2: true,
        boot_info_phys: 0x2000,
        memory_map_regions: 64,
        usable_ram_mib: 16384,
        acpi_rsdp_addr: 0x3000,
        smbios_addr: 0x4000,
        fb_phys_addr: 0xe000_0000,
        fb_width: 1920,
        fb_height: 1080,
        fb_stride: 1920,
        kernel_phys_base: 0x1000_0000,
        kernel_size: 4_194_304,
        has_board_key: true,
        has_pci_roots: true,
        esp_mounted: true,
        online_cores: 16,
        physical_cores: 16,
        iommu_busy: false,
        iommu_quarantined: false,
        dedicated_aps_busy: false,
        pending_warm_reboot: false,
    };
    let sha = [0x42u8; 32];
    let wh_dry = WarmHandoffDryRunView {
        target_slot: "B",
        sha256: &sha,
        entry_virt: 0xffff_8000_0010_0000,
        virt_base: 0xffff_8000_0000_0000,
        dest_phys_base: 0x1000_0000,
        image_size: 4_194_304,
        segments: 4,
        copy_ops: 4,
        zero_ops: 1,
        bss_bytes: 32768,
    };

    let mut posts = Vec::with_capacity(16);
    let mut stem = String::with_capacity(32);
    let mut out = String::with_capacity(1024);
    let mut blob = Vec::with_capacity(256);

    let (acc, allocs, reallocs, bytes) = measure_allocs(|| {
        let mut h = 0u64;
        for _ in 0..10_000usize {
            h ^= u64::from(glass_branch_child(&branch, b"rust").unwrap());
            let (tag, _) = glass_leaf_lookup_exact(&leaf, b"rust").unwrap();
            posts.clear();
            let (tf, _, _) = parse_chunk_postings(tag, true, 0, &mut posts, 16).unwrap();
            h ^= tf ^ (posts.len() as u64);
            let _ = simple_english_stem_into("running", &mut stem);
            h ^= stem.len() as u64;
            h ^= extract_docdata_path(b"A/Rust\n").unwrap().len() as u64;

            out.clear();
            let _ = pci_idx.lookup_vendor_into(
                &pci_text,
                0x10de,
                Some(0x1f15),
                Some((0x1558, 0x50f1)),
                &mut out,
            );
            h ^= out.len() as u64;
            out.clear();
            let _ = pci_idx.lookup_class_into(&pci_text, 0x03, 0x00, &mut out);
            h ^= out.len() as u64;
            query_ids_substr_into(&pci_text, "/cranos/refs/pci.ids", "AX200", 8, &mut out);
            h ^= out.len() as u64;

            encode_elf_store_into(mods.iter().copied(), &mut blob).unwrap();
            let (cnt, _) = verify_elf_store_header(&blob).unwrap();
            h ^= cnt as u64;
            out.clear();
            write_elf_store_list_json(&mut out, mods.iter().map(|&(n, b)| (n, b.len())));
            h ^= out.len() as u64;

            out.clear();
            write_native_metrics_json(&mut out, &nm);
            h ^= out.len() as u64;
            write_iso_datetime_into(DateTime::from_unix(1_700_000_000), &mut out);
            h ^= out.len() as u64;
            out.clear();
            write_s3_status_json(&mut out, &s3_view);
            h ^= out.len() as u64;
            out.clear();
            write_warm_handoff_status_json(&mut out, &wh_status);
            h ^= out.len() as u64;
            out.clear();
            write_warm_handoff_dry_run_json(&mut out, &wh_dry);
            h ^= out.len() as u64;
            out.clear();
            write_warm_handoff_error_json(&mut out, "test \"err\"");
            h ^= out.len() as u64;
        }
        black_box(h)
    });

    assert_eq!(
        (allocs, reallocs, bytes),
        (0, 0, 0),
        "steady-state hotpaths must allocate zero bytes across 10,000 iterations (acc={acc})"
    );
}

#[test]
fn paired_abab_hotpath_benchmarks() {
    // 1. HWIDs: indexed lookup + zero-alloc substr search vs legacy linear scan + per-line to_ascii_lowercase
    let pci_text = build_synthetic_pci_ids(400);
    let pci_idx = IdsIndex::build(&pci_text);
    let hwid_iters = if cfg!(debug_assertions) { 15 } else { 250 };
    let run_hwid_a = || {
        measure_allocs(|| {
            let t0 = Instant::now();
            let mut h = 0u64;
            for _ in 0..hwid_iters {
                let d1 =
                    legacy_lookup_in_text(&pci_text, 0x10de, Some(0x1f15), Some((0x1558, 0x50f1)))
                        .unwrap();
                let d2 = legacy_lookup_class_in_text(&pci_text, 0x03, 0x02).unwrap();
                let d3 = legacy_query_ids_substr(&pci_text, "/cranos/refs/pci.ids", "AX200", 16);
                h ^= fnv1a_64(d1.as_bytes()) ^ fnv1a_64(d2.as_bytes()) ^ fnv1a_64(d3.as_bytes());
                black_box((&d1, &d2, &d3));
            }
            (h, t0.elapsed().as_micros())
        })
    };
    let run_hwid_b = || {
        let mut out = String::with_capacity(512);
        measure_allocs(|| {
            let t0 = Instant::now();
            let mut h = 0u64;
            for _ in 0..hwid_iters {
                out.clear();
                pci_idx.lookup_vendor_into(
                    &pci_text,
                    0x10de,
                    Some(0x1f15),
                    Some((0x1558, 0x50f1)),
                    &mut out,
                );
                h ^= fnv1a_64(out.as_bytes());
                out.clear();
                pci_idx.lookup_class_into(&pci_text, 0x03, 0x02, &mut out);
                h ^= fnv1a_64(out.as_bytes());
                query_ids_substr_into(&pci_text, "/cranos/refs/pci.ids", "AX200", 16, &mut out);
                h ^= fnv1a_64(out.as_bytes());
                black_box(&out);
            }
            (h, t0.elapsed().as_micros())
        })
    };
    let ((hh_a1, th_a1), ah_a1, rh_a1, bh_a1) = run_hwid_a();
    let ((hh_b1, th_b1), ah_b1, rh_b1, bh_b1) = run_hwid_b();
    let ((hh_a2, th_a2), ah_a2, rh_a2, bh_a2) = run_hwid_a();
    let ((hh_b2, th_b2), ah_b2, rh_b2, bh_b2) = run_hwid_b();
    assert_eq!(hh_a1, hh_b1);
    assert_eq!(hh_a2, hh_b2);
    assert_eq!((ah_b1, rh_b1, bh_b1), (0, 0, 0));
    assert_eq!((ah_b2, rh_b2, bh_b2), (0, 0, 0));

    // 2. Xapian leaf decode + postings + English stemming (legacy tag.to_vec() + format! vs zero-copy)
    let chunk = build_posting_chunk(
        true,
        32,
        &[(5, 2), (12, 5), (30, 1), (88, 3), (120, 4), (240, 2)],
        true,
    );
    let leaf = build_glass_leaf_block(&[(b"running", &chunk, false)]);
    let xap_iters = if cfg!(debug_assertions) { 400 } else { 20_000 };
    let run_xap_a = || {
        measure_allocs(|| {
            let t0 = Instant::now();
            let mut h = 0u64;
            for _ in 0..xap_iters {
                let (tag, _) = glass_leaf_lookup_exact(&leaf, b"running").unwrap();
                let owned = tag.to_vec();
                let mut posts = Vec::new();
                let (tf, last, _) = parse_chunk_postings(&owned, true, 0, &mut posts, 64).unwrap();
                let stem = legacy_simple_english_stem("running").unwrap();
                h ^= tf ^ u64::from(last) ^ (posts.len() as u64) ^ fnv1a_64(stem.as_bytes());
                black_box((&posts, &stem));
            }
            (h, t0.elapsed().as_micros())
        })
    };
    let run_xap_b = || {
        let mut posts = Vec::with_capacity(64);
        let mut stem = String::with_capacity(32);
        measure_allocs(|| {
            let t0 = Instant::now();
            let mut h = 0u64;
            for _ in 0..xap_iters {
                let (tag, _) = glass_leaf_lookup_exact(&leaf, b"running").unwrap();
                posts.clear();
                let (tf, last, _) = parse_chunk_postings(tag, true, 0, &mut posts, 64).unwrap();
                let _ = simple_english_stem_into("running", &mut stem);
                h ^= tf ^ u64::from(last) ^ (posts.len() as u64) ^ fnv1a_64(stem.as_bytes());
                black_box((&posts, &stem));
            }
            (h, t0.elapsed().as_micros())
        })
    };
    let ((hx_a1, tx_a1), ax_a1, rx_a1, bx_a1) = run_xap_a();
    let ((hx_b1, tx_b1), ax_b1, rx_b1, bx_b1) = run_xap_b();
    let ((hx_a2, tx_a2), ax_a2, rx_a2, bx_a2) = run_xap_a();
    let ((hx_b2, tx_b2), ax_b2, rx_b2, bx_b2) = run_xap_b();
    assert_eq!(hx_a1, hx_b1);
    assert_eq!(hx_a2, hx_b2);
    assert_eq!((ax_b1, rx_b1, bx_b1), (0, 0, 0));
    assert_eq!((ax_b2, rx_b2, bx_b2), (0, 0, 0));

    // 3. S3 status JSON streaming (legacy 14 temp Strings vs single-buffer write_s3_status_json)
    let blockers = ["iommu_busy", "gpu_service_active"];
    let s3_view = S3StatusJsonView {
        supported: true,
        ready: false,
        reason: Some("blocked by active workload: iommu_busy, gpu_service_active"),
        locked: false,
        pm1a_cnt: Some(0x1804),
        pm1b_cnt: Some(0x1808),
        pm1a_sts: Some(0x1800),
        pm1b_sts: None,
        s3_slp_typ_a: Some(5),
        s3_slp_typ_b: Some(5),
        facs_addr: Some(0x7ff0_1000),
        facs_version: Some(2),
        trampoline_phys: Some(0x9000),
        pml4_phys: 0x0010_2000,
        active_blockers: &blockers,
        sleep_count: 7,
        last_woke_via_trampoline: true,
        last_resume_ms: Some(380),
        last_quiesce_ms: Some(95),
        last_result: "resumed",
    };
    let s3_iters = if cfg!(debug_assertions) { 200 } else { 10_000 };
    let run_s3_a = || {
        measure_allocs(|| {
            let t0 = Instant::now();
            let mut h = 0u64;
            for _ in 0..s3_iters {
                let j = legacy_s3_status_json(&s3_view);
                h ^= fnv1a_64(j.as_bytes());
                black_box(&j);
            }
            (h, t0.elapsed().as_micros())
        })
    };
    let run_s3_b = || {
        let mut j = String::with_capacity(512);
        measure_allocs(|| {
            let t0 = Instant::now();
            let mut h = 0u64;
            for _ in 0..s3_iters {
                j.clear();
                write_s3_status_json(&mut j, &s3_view);
                h ^= fnv1a_64(j.as_bytes());
                black_box(&j);
            }
            (h, t0.elapsed().as_micros())
        })
    };
    let ((hs_a1, ts_a1), as_a1, rs_a1, bs_a1) = run_s3_a();
    let ((hs_b1, ts_b1), as_b1, rs_b1, bs_b1) = run_s3_b();
    let ((hs_a2, ts_a2), as_a2, rs_a2, bs_a2) = run_s3_a();
    let ((hs_b2, ts_b2), as_b2, rs_b2, bs_b2) = run_s3_b();
    assert_eq!(hs_a1, hs_b1);
    assert_eq!(hs_a2, hs_b2);
    assert_eq!((as_b1, rs_b1, bs_b1), (0, 0, 0));
    assert_eq!((as_b2, rs_b2, bs_b2), (0, 0, 0));

    // 4. ELF store single-pass encode (legacy 2-buffer payload+out vs single-pass encode_elf_store_into)
    let elf_a = vec![0x90u8; 4096];
    let elf_b = vec![0xC3u8; 4096];
    let mods = [
        ("driver_a", elf_a.as_slice()),
        ("driver_b", elf_b.as_slice()),
    ];
    let elf_iters = if cfg!(debug_assertions) { 50 } else { 2_000 };
    let run_elf_a = || {
        measure_allocs(|| {
            let t0 = Instant::now();
            let mut h = 0u64;
            for _ in 0..elf_iters {
                let blob = legacy_encode_elf_store(&mods).unwrap();
                h ^= fnv1a_64(&blob);
                black_box(&blob);
            }
            (h, t0.elapsed().as_micros())
        })
    };
    let run_elf_b = || {
        let mut blob = Vec::with_capacity(9000);
        measure_allocs(|| {
            let t0 = Instant::now();
            let mut h = 0u64;
            for _ in 0..elf_iters {
                encode_elf_store_into(mods.iter().copied(), &mut blob).unwrap();
                h ^= fnv1a_64(&blob);
                black_box(&blob);
            }
            (h, t0.elapsed().as_micros())
        })
    };
    let ((he_a1, te_a1), ae_a1, re_a1, be_a1) = run_elf_a();
    let ((he_b1, te_b1), ae_b1, re_b1, be_b1) = run_elf_b();
    let ((he_a2, te_a2), ae_a2, re_a2, be_a2) = run_elf_a();
    let ((he_b2, te_b2), ae_b2, re_b2, be_b2) = run_elf_b();
    assert_eq!(he_a1, he_b1);
    assert_eq!(he_a2, he_b2);
    assert_eq!((ae_b1, re_b1, be_b1), (0, 0, 0));
    assert_eq!((ae_b2, re_b2, be_b2), (0, 0, 0));

    println!(
        "ABAB hwids ({hwid_iters}x): A1={th_a1}us ({ah_a1}a/{rh_a1}r/{bh_a1}B) B1={th_b1}us ({ah_b1}a) A2={th_a2}us ({ah_a2}a/{rh_a2}r/{bh_a2}B) B2={th_b2}us ({ah_b2}a) speedup={:.2}x",
        (th_a1 + th_a2) as f64 / (th_b1 + th_b2).max(1) as f64
    );
    println!(
        "ABAB xapian ({xap_iters}x): A1={tx_a1}us ({ax_a1}a/{rx_a1}r/{bx_a1}B) B1={tx_b1}us ({ax_b1}a) A2={tx_a2}us ({ax_a2}a/{rx_a2}r/{bx_a2}B) B2={tx_b2}us ({ax_b2}a) speedup={:.2}x",
        (tx_a1 + tx_a2) as f64 / (tx_b1 + tx_b2).max(1) as f64
    );
    println!(
        "ABAB s3_status ({s3_iters}x): A1={ts_a1}us ({as_a1}a/{rs_a1}r/{bs_a1}B) B1={ts_b1}us ({as_b1}a) A2={ts_a2}us ({as_a2}a/{rs_a2}r/{bs_a2}B) B2={ts_b2}us ({as_b2}a) speedup={:.2}x",
        (ts_a1 + ts_a2) as f64 / (ts_b1 + ts_b2).max(1) as f64
    );
    println!(
        "ABAB elf_store ({elf_iters}x): A1={te_a1}us ({ae_a1}a/{re_a1}r/{be_a1}B) B1={te_b1}us ({ae_b1}a) A2={te_a2}us ({ae_a2}a/{re_a2}r/{be_a2}B) B2={te_b2}us ({ae_b2}a) speedup={:.2}x",
        (te_a1 + te_a2) as f64 / (te_b1 + te_b2).max(1) as f64
    );
}
