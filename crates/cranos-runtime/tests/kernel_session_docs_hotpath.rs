use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::sync::atomic::{AtomicU64, Ordering};
use std::time::Instant;

use cranos_runtime::block_volume::{
    ExtentMap, HEADER, Id, PhysicalExtent, VolumeBacking, VolumeRange,
};
use cranos_runtime::document::hidden_start;
use cranos_runtime::kernel_session_docs_hotpath::{
    HomeLocationView, SANDBOX_BASE_VA, SANDBOX_CODE_SIZE, SANDBOX_DATA_SIZE, SANDBOX_DATA_VA,
    SANDBOX_EXIT_STUB_VA, SANDBOX_STACK_SIZE, SANDBOX_STACK_TOP_VA, SandboxFaultView,
    SandboxResultView, SandboxRunView, clean_asm_source_into, decode_sandbox_pf_error_into,
    format_bytes_hex_spaced_into, format_document_old_bridge_toast_into,
    format_document_status_into, format_document_taken_into, format_forced_tool_prompt_into,
    format_home_dir_into, format_home_display_location_into, format_home_file_path_into,
    format_home_short_name_into, format_lock_end_line_into, format_lock_keyboard_label_into,
    format_native_doc_access_into, format_native_doc_choice_into, format_native_doc_target_into,
    format_native_doc_title_into, format_native_doc_verified_into, format_password_dots_into,
    format_prefixed_text_into, format_sandbox_result_json_into, format_sandbox_summary_into,
    format_service_rel_path_into, format_space_joined_into, format_tool_call_id_into,
    host_vfs_service_parts, join_folder_child_bytes_into, mark_duplicate_home_ids_in,
    parse_xml_function_call_into, push_tool_context_full_notice, sandbox_patch_hint,
    scan_readdir_page_hidden, split_service_document_place, token_prefix_lcp,
    visit_volume_backing_ranges,
};
use cranos_runtime::openai_sse::push_json_escape_loose;
use cranos_runtime::vfs_bridge::{
    HostVfsTarget, VfsDirEntry, pack_readdir_page, unpack_readdir_page,
};
use cranos_runtime::vram_layout::push_json_escaped;

struct CountingAlloc;

thread_local! {
    static TRACK_ALLOCS: Cell<bool> = const { Cell::new(false) };
    static THREAD_ALLOCS: Cell<u64> = const { Cell::new(0) };
    static THREAD_REALLOCS: Cell<u64> = const { Cell::new(0) };
    static THREAD_BYTES: Cell<u64> = const { Cell::new(0) };
}

static GLOBAL_TOUCH: AtomicU64 = AtomicU64::new(0);

#[global_allocator]
static ALLOC: CountingAlloc = CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = TRACK_ALLOCS.try_with(|flag| {
            if flag.get() {
                let _ = THREAD_ALLOCS.try_with(|c| c.set(c.get() + 1));
                let _ = THREAD_BYTES.try_with(|b| b.set(b.get() + layout.size() as u64));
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
                let _ = THREAD_REALLOCS.try_with(|c| c.set(c.get() + 1));
                let _ = THREAD_BYTES.try_with(|b| b.set(b.get() + new_size as u64));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, u64, u64, u64) {
    THREAD_ALLOCS.with(|c| c.set(0));
    THREAD_REALLOCS.with(|c| c.set(0));
    THREAD_BYTES.with(|b| b.set(0));
    TRACK_ALLOCS.with(|flag| flag.set(true));
    let out = f();
    TRACK_ALLOCS.with(|flag| flag.set(false));
    let allocs = THREAD_ALLOCS.with(|c| c.get());
    let reallocs = THREAD_REALLOCS.with(|c| c.get());
    let bytes = THREAD_BYTES.with(|b| b.get());
    (out, allocs, reallocs, bytes)
}

fn legacy_parse_xml_function_call(raw: &str) -> Option<(String, String)> {
    let name_marker = "name=\"";
    let n_pos = raw.find(name_marker)? + name_marker.len();
    let n_end = raw[n_pos..].find('"')? + n_pos;
    let tool_name = raw[n_pos..n_end].trim();
    if tool_name.is_empty() {
        return None;
    }
    let mut json = String::from("{");
    let mut rest = &raw[n_end..];
    let mut first = true;
    while let Some(p_idx) = rest.find("<param") {
        let after_tag = &rest[p_idx + 6..];
        let Some(gt) = after_tag.find('>') else {
            break;
        };
        let attrs = &after_tag[..gt];
        let body_start = &after_tag[gt + 1..];
        let Some(close_idx) = body_start.find("</param>") else {
            break;
        };
        let mut val = &body_start[..close_idx];
        if let Some(stripped) = val
            .trim()
            .strip_prefix("<![CDATA[")
            .and_then(|s| s.strip_suffix("]]>"))
        {
            val = stripped;
        }
        if let Some(pn_off) = attrs.find(name_marker) {
            let pn_s = pn_off + name_marker.len();
            if let Some(pn_e) = attrs[pn_s..].find('"') {
                let pname = attrs[pn_s..pn_s + pn_e].trim();
                if !pname.is_empty() {
                    if !first {
                        json.push(',');
                    }
                    first = false;
                    json.push('"');
                    push_json_escaped(&mut json, pname);
                    json.push_str("\":\"");
                    push_json_escaped(&mut json, val);
                    json.push('"');
                }
            }
        }
        rest = &body_start[close_idx + 8..];
    }
    json.push('}');
    Some((String::from(tool_name), json))
}

fn legacy_token_prefix_lcp(cached: &[u32], next: &[u32]) -> usize {
    let max_lcp = cached.len().min(next.len().saturating_sub(1));
    let mut lcp = 0usize;
    while lcp < max_lcp && cached[lcp] == next[lcp] {
        lcp += 1;
    }
    lcp
}

fn legacy_clean_asm_source(src: &str) -> String {
    let cleaned: Vec<&str> = src
        .lines()
        .map(|l| l.split(';').next().unwrap_or("").trim())
        .filter(|l| !l.is_empty())
        .collect();
    cleaned.join("; ")
}

fn legacy_decode_pf_error(err: u64, cr2: u64) -> String {
    let mut parts: Vec<&'static str> = Vec::new();
    parts.push(if (err & 1) != 0 {
        "PROTECTION"
    } else {
        "NOT_PRESENT"
    });
    if (err & (1 << 1)) != 0 {
        parts.push("WRITE");
    } else if (err & (1 << 4)) != 0 {
        parts.push("IFETCH");
    } else {
        parts.push("READ");
    }
    if (err & (1 << 2)) != 0 {
        parts.push("USER");
    }
    if (err & (1 << 3)) != 0 {
        parts.push("RSVD");
    }
    let region = if cr2 >= SANDBOX_EXIT_STUB_VA
        && cr2 < SANDBOX_EXIT_STUB_VA + SANDBOX_CODE_SIZE as u64
    {
        "CODE_RX_WX"
    } else if cr2 >= SANDBOX_DATA_VA && cr2 < SANDBOX_DATA_VA + SANDBOX_DATA_SIZE as u64 {
        "DATA_RW_NX"
    } else if cr2 >= SANDBOX_STACK_TOP_VA - SANDBOX_STACK_SIZE as u64 && cr2 < SANDBOX_STACK_TOP_VA
    {
        "STACK_RW_NX"
    } else if cr2 == SANDBOX_BASE_VA
        || cr2 == SANDBOX_EXIT_STUB_VA + SANDBOX_CODE_SIZE as u64
        || cr2 == SANDBOX_DATA_VA + SANDBOX_DATA_SIZE as u64
        || cr2 == SANDBOX_STACK_TOP_VA
    {
        "GUARD_PAGE"
    } else if !(SANDBOX_BASE_VA..0xFFFF_8000_0000_0000).contains(&cr2) {
        "KERNEL_SUPERVISOR"
    } else {
        "UNMAPPED"
    };
    format!("{} @ {}", parts.join("|"), region)
}

fn legacy_format_bytes_hex(bytes: &[u8]) -> String {
    let mut out = String::with_capacity(bytes.len() * 3);
    for (i, &b) in bytes.iter().enumerate() {
        if i > 0 {
            out.push(' ');
        }
        out.push_str(&format!("{:02x}", b));
    }
    out
}

fn legacy_json_escape(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    push_json_escape_loose(&mut out, s);
    out
}

fn legacy_format_result_json(res: &SandboxResultView<'_>) -> String {
    match res {
        SandboxResultView::Ok(r) => {
            let mut scratch = String::from("[");
            for (i, &(off, val)) in r.scratch_nonzero_qwords.iter().enumerate() {
                if i > 0 {
                    scratch.push(',');
                }
                scratch.push_str(&format!(
                    "{{\"offset\":{},\"value\":{},\"hex\":\"{:#018x}\"}}",
                    off, val, val
                ));
            }
            scratch.push(']');
            format!(
                "{{\"ok\":true,\"ring\":3,\"wx\":true,\"nx\":{},\"rax\":{},\"rax_hex\":\"{:#018x}\",\"elapsed_ns\":{},\"code_bytes\":{},\"code_va\":\"{:#018x}\",\"scratch_va\":\"{:#018x}\",\"scratch\":{}}}\n",
                r.nx_enabled,
                r.rax,
                r.rax,
                r.elapsed_ns,
                r.code_bytes,
                r.code_va,
                r.scratch_va,
                scratch
            )
        }
        SandboxResultView::NotReady(msg) => {
            format!(
                "{{\"ok\":false,\"stage\":\"init\",\"error\":\"{}\"}}\n",
                legacy_json_escape(msg)
            )
        }
        SandboxResultView::Assemble(msg) => {
            format!(
                "{{\"ok\":false,\"stage\":\"assemble\",\"error\":\"{}\"}}\n",
                legacy_json_escape(msg)
            )
        }
        SandboxResultView::Fault(f) => {
            let off_json = match f.code_offset {
                Some(o) => format!("{}", o),
                None => String::from("null"),
            };
            format!(
                "{{\"ok\":false,\"stage\":\"runtime\",\"ring\":3,\"fault\":{{\"vector\":{},\"name\":\"{}\",\"error_code\":{},\"error_hex\":\"{:#x}\",\"pf_reason\":\"{}\",\"rip\":\"{:#018x}\",\"code_offset\":{},\"faulting_bytes\":\"{}\",\"cr2\":\"{:#018x}\",\"rsp\":\"{:#018x}\",\"rax\":\"{:#018x}\",\"rbx\":\"{:#018x}\",\"rcx\":\"{:#018x}\",\"rdx\":\"{:#018x}\",\"rsi\":\"{:#018x}\",\"rdi\":\"{:#018x}\"}},\"elapsed_ns\":{},\"code_bytes\":{},\"patch_hint\":\"{}\"}}\n",
                f.vector,
                legacy_json_escape(f.vector_name),
                f.error_code,
                f.error_code,
                legacy_json_escape(f.pf_reason),
                f.rip,
                off_json,
                legacy_json_escape(f.faulting_bytes_hex),
                f.cr2,
                f.rsp,
                f.rax,
                f.rbx,
                f.rcx,
                f.rdx,
                f.rsi,
                f.rdi,
                f.elapsed_ns,
                f.code_bytes,
                legacy_json_escape(f.patch_hint),
            )
        }
    }
}

fn make_extent_backing() -> VolumeBacking {
    let id = Id::parse("0123456789abcdef0123456789abcdef").unwrap();
    let cap: u64 = 64 << 20;
    let file_size = (HEADER as u64) + cap;
    let hdr = id.header(cap);
    let extents = [
        PhysicalExtent {
            log_start: 0,
            phys_start: 16 << 20,
            len: (16 << 20) + HEADER as u64,
        },
        PhysicalExtent {
            log_start: (16 << 20) + HEADER as u64,
            phys_start: 64 << 20,
            len: 16 << 20,
        },
        PhysicalExtent {
            log_start: (32 << 20) + HEADER as u64,
            phys_start: 128 << 20,
            len: 16 << 20,
        },
        PhysicalExtent {
            log_start: (48 << 20) + HEADER as u64,
            phys_start: 192 << 20,
            len: 16 << 20,
        },
    ];
    let (_, map) = ExtentMap::new(0, &hdr, file_size, 4096, &extents).unwrap();
    VolumeBacking::Extents(map)
}

#[test]
fn llm_session_hotpath_parity() {
    let cases = [
        " name=\"exec_sandbox\"><param name=\"code\">mov rax, 42; ret</param>",
        " name=\"  run_script  \"><param name=\"arg\"><![CDATA[line1\n\"quoted\"\t\\slash]]></param><param name=\"mode\">fast</param>",
        " name=\"compose_app\"><param name=\"empty\"></param><param name=\"  \">ignored</param><param name=\"utf8\">Привет 🚀</param>",
        " name=\"no_params\">",
        " name=\"   \"><param name=\"a\">b</param>",
        "missing_name",
        " name=\"unterminated",
        " name=\"broken_param\"><param name=\"a\">no close",
        " name=\"broken_gt\"><param name=\"a\"",
    ];
    let mut name_buf = String::from("stale_name_data");
    let mut json_buf = String::from("stale_json_data");
    for raw in cases {
        let expected = legacy_parse_xml_function_call(raw);
        let ok = parse_xml_function_call_into(raw, &mut name_buf, &mut json_buf);
        match expected {
            Some((exp_name, exp_json)) => {
                assert!(ok, "expected Some for {raw:?}");
                assert_eq!(name_buf, exp_name);
                assert_eq!(json_buf, exp_json);
            }
            None => {
                assert!(!ok, "expected None for {raw:?}");
                assert!(name_buf.is_empty());
                assert!(json_buf.is_empty());
            }
        }
    }

    for len in 0usize..=65 {
        let cached: Vec<u32> = (0..len).map(|i| (i as u32) * 3 + 7).collect();
        assert_eq!(
            token_prefix_lcp(&cached, &cached),
            legacy_token_prefix_lcp(&cached, &cached)
        );
        for diff_at in 0..=len {
            let mut next = cached.clone();
            next.push(999_999);
            if diff_at < len {
                next[diff_at] ^= 1;
            }
            assert_eq!(
                token_prefix_lcp(&cached, &next),
                legacy_token_prefix_lcp(&cached, &next)
            );
        }
    }

    let mut out = String::new();
    for (seq, idx) in [(0u64, 0usize), (1, 0), (42, 7), (u64::MAX, 999)] {
        format_tool_call_id_into(seq, idx, &mut out);
        assert_eq!(out, format!("call_{seq}_{idx}"));
    }

    out.clear();
    out.push_str("prefix\n");
    push_tool_context_full_notice(&mut out, 12345);
    assert_eq!(
        out,
        "prefix\n[Tool completed. Context full. Result stored as #12345. Turn ended.]\n"
    );

    format_forced_tool_prompt_into("rust_app", &mut out);
    assert_eq!(out, "You must call the function `rust_app`.");
    format_prefixed_text_into("/esp/EFI/cranos/", "OPENED.KEY", &mut out);
    assert_eq!(out, "/esp/EFI/cranos/OPENED.KEY");
    format_space_joined_into("service needed", "timed out", &mut out);
    assert_eq!(out, "service needed timed out");
}

#[test]
fn documents_and_native_docs_parity() {
    let mut out = String::new();
    for backup in [false, true] {
        format_native_doc_verified_into(backup, 4096, &mut out);
        assert_eq!(
            out,
            format!(
                "{} verified ({} bytes)",
                if backup { "Restore" } else { "Backup" },
                4096
            )
        );
        format_native_doc_title_into(backup, "notes.app", &mut out);
        assert_eq!(
            out,
            format!(
                "{} files   /   notes.app",
                if backup { "Backup" } else { "Current" }
            )
        );
    }
    format_native_doc_access_into(true, "viewer.elf", &mut out);
    assert_eq!(out, "Access revoked for viewer.elf");
    format_native_doc_access_into(false, "viewer.elf", &mut out);
    assert_eq!(out, "Read access granted to viewer.elf");
    format_native_doc_target_into(Some("report.pdf"), "viewer.elf", &mut out);
    assert_eq!(out, "Revoke report.pdf from viewer.elf");
    format_native_doc_target_into(None, "viewer.elf", &mut out);
    assert_eq!(out, "Allow viewer.elf to read this file");
    format_native_doc_choice_into(2, 9, "budget.csv", &mut out);
    assert_eq!(out, "2 of 9     budget.csv");

    let targets = [
        HostVfsTarget::VirtualRoot,
        HostVfsTarget::Esp {
            rel: "EFI/cranos/x".into(),
            is_root: false,
        },
        HostVfsTarget::Data {
            rel: "foo".into(),
            is_root: false,
        },
        HostVfsTarget::Ram {
            path: "/ram/x".into(),
            is_root: false,
        },
        HostVfsTarget::Ext4 {
            path: "vol0:/".into(),
            is_root: true,
        },
        HostVfsTarget::Ext4 {
            path: "vol0:/readme.md".into(),
            is_root: false,
        },
        HostVfsTarget::Ext4 {
            path: "vol0:/docs/notes/plan.txt".into(),
            is_root: false,
        },
        HostVfsTarget::Ext4 {
            path: "vol0:relative/file.rs".into(),
            is_root: false,
        },
        HostVfsTarget::Ext4 {
            path: "vol0://double/slash.txt".into(),
            is_root: false,
        },
        HostVfsTarget::Ext4 {
            path: "no_colon".into(),
            is_root: false,
        },
        HostVfsTarget::Ntfs {
            path: "/ntfs2/steamwin/game.cfg".into(),
            is_root: false,
        },
        HostVfsTarget::Btrfs {
            path: "/btrfs0/sub/doc.odt".into(),
            is_root: false,
        },
        HostVfsTarget::Xfs {
            path: "/xfs1/file.txt".into(),
            is_root: false,
        },
        HostVfsTarget::Vfat {
            path: "/vfat0/dir/".into(),
            is_root: false,
        },
        HostVfsTarget::F2fs {
            path: "/f2fs0/a/b".into(),
            is_root: false,
        },
        HostVfsTarget::Exfat {
            path: "/exfat0/x.bin".into(),
            is_root: false,
        },
        HostVfsTarget::Iso {
            path: "/iso0/boot/grub.cfg".into(),
            is_root: false,
        },
        HostVfsTarget::Usb {
            path: "/usb0/photo.jpg".into(),
            is_root: false,
        },
        HostVfsTarget::Usb {
            path: "///".into(),
            is_root: true,
        },
    ];
    let mut rel_buf = String::new();
    let mut folder_buf = String::new();
    for target in &targets {
        let exp_service = target.service_path();
        let got_parts = host_vfs_service_parts(target);
        match (&exp_service, got_parts) {
            (Some((exp_vol, exp_rel)), Some((vol, tail))) => {
                format_service_rel_path_into(tail, &mut rel_buf);
                assert_eq!(vol, exp_vol.as_str());
                assert_eq!(rel_buf, *exp_rel);
            }
            (None, None) => {}
            other => panic!("mismatch for {target:?}: {other:?}"),
        }

        let exp_place = exp_service.and_then(|(vol, path)| {
            let (folder, name) = path.rsplit_once('/')?;
            (!name.is_empty()).then(|| (vol.clone(), format!("/{vol}{folder}"), String::from(name)))
        });
        let got_place = split_service_document_place(target, &mut folder_buf);
        match (exp_place, got_place) {
            (Some((ev, ef, en)), Some((gv, gn))) => {
                assert_eq!(gv, ev);
                assert_eq!(folder_buf, ef);
                assert_eq!(gn, en);
            }
            (None, None) => {}
            other => panic!("place mismatch for {target:?}: {other:?}"),
        }
    }

    for (path, program, why) in [
        ("vol0:/docs/report.md", "LibreOffice", None),
        ("vol0:/docs/report.md", "LibreOffice", Some("")),
        ("vol0:/docs/report.md", "LibreOffice", Some("   \t\n")),
        (
            "vol0:/docs/report.md",
            "LibreOffice",
            Some("The volume is read-only.   "),
        ),
        ("vol0:report.md", "Chrome", Some("  leading spaces  ")),
        ("plain", "App", Some("Another app can change it now.")),
    ] {
        format_document_status_into(path, program, why, &mut out);
        let name = path.rsplit(['/', ':']).next().unwrap_or(path);
        let expected = match why {
            Some(w) => format!("{program} opened {name}. The file is read-only there. {w}")
                .trim_end()
                .to_string(),
            None => {
                format!("{program} opened {name}. It can change this file until its session ends.")
            }
        };
        assert_eq!(out, expected);
    }

    format_document_taken_into("Writer", &mut out);
    assert_eq!(out, "Writer can change it now.");
    format_document_old_bridge_toast_into("Writer", "Quit it.", &mut out);
    assert_eq!(out, "Writer can only read the file. Quit it.");

    let mut path_bytes = Vec::new();
    join_folder_child_bytes_into("/vol0/docs", "notes.txt", &mut path_bytes);
    assert_eq!(path_bytes, b"/vol0/docs/notes.txt");

    let doc = "budget.xlsx";
    let prefix = hidden_start(doc);
    let active_hidden = format!("{prefix}0000000000000001");
    let stale_hidden_a = format!("{prefix}0000000000000002");
    let stale_hidden_b = format!("{prefix}deadbeefcafebabe");
    let mut entries = Vec::new();
    for i in 0..80 {
        entries.push(VfsDirEntry {
            name: format!("file_{i:03}.txt"),
            is_dir: i % 10 == 0,
            size: i as u64 * 128,
        });
    }
    entries.push(VfsDirEntry {
        name: active_hidden.clone(),
        is_dir: false,
        size: 64,
    });
    entries.push(VfsDirEntry {
        name: stale_hidden_a.clone(),
        is_dir: false,
        size: 64,
    });
    entries.push(VfsDirEntry {
        name: stale_hidden_b.clone(),
        is_dir: false,
        size: 64,
    });
    entries.push(VfsDirEntry {
        name: format!("{prefix}dir_should_skip"),
        is_dir: true,
        size: 0,
    });
    entries.push(VfsDirEntry {
        name: String::from(doc),
        is_dir: false,
        size: 4096,
    });
    let (packed, next_cursor) = pack_readdir_page(&entries, 0, 32 << 10);
    assert_eq!(next_cursor, 0);

    let unpacked = unpack_readdir_page(&packed).unwrap();
    let mut exp_seen = false;
    let mut exp_found = Vec::new();
    for e in unpacked.into_iter().filter(|e| !e.is_dir) {
        exp_seen |= e.name == doc;
        if e.name.starts_with(&prefix) && e.name != active_hidden {
            exp_found.push(e.name);
        }
    }

    let mut got_seen = false;
    let mut got_found = Vec::new();
    let ok = scan_readdir_page_hidden(
        &packed,
        doc,
        |name| name == active_hidden,
        &mut got_seen,
        |name| got_found.push(String::from(name)),
    );
    assert!(ok);
    assert_eq!(got_seen, exp_seen);
    assert_eq!(got_found, exp_found);
}

#[test]
fn sandbox_guest_volume_and_lock_screen_parity() {
    let mut out = String::new();
    let asm_cases = [
        "",
        "   ; only comment\n\n  ; second comment",
        "mov rax, rdi ; load arg0\nadd rax, rsi\n; blank\nret ; done\n",
        "nop\r\nnop ; tail",
    ];
    for src in asm_cases {
        clean_asm_source_into(src, &mut out);
        assert_eq!(out, legacy_clean_asm_source(src));
    }

    for ready in [false, true] {
        for nx in [false, true] {
            for preempt in [false, true] {
                format_sandbox_summary_into(ready, nx, preempt, 42, 3, &mut out);
                let expected = if !ready {
                    String::from("unavailable")
                } else {
                    format!("Ring-3 W^X+NX={nx} guard=4x4K preempt={preempt} runs=42 faults=3")
                };
                assert_eq!(out, expected);
            }
        }
    }

    for bytes in [
        &[][..],
        &[0x00],
        &[0x0f, 0x0b],
        &[0x48, 0x89, 0xf8, 0xc3, 0xcc, 0xcd, 0x80, 0xff],
    ] {
        format_bytes_hex_spaced_into(bytes, &mut out);
        assert_eq!(out, legacy_format_bytes_hex(bytes));
    }

    let cr2_samples = [
        0u64,
        0x1000,
        SANDBOX_BASE_VA - 1,
        SANDBOX_BASE_VA,
        SANDBOX_BASE_VA + 1,
        SANDBOX_EXIT_STUB_VA,
        SANDBOX_EXIT_STUB_VA + 0x10,
        SANDBOX_EXIT_STUB_VA + SANDBOX_CODE_SIZE as u64 - 1,
        SANDBOX_EXIT_STUB_VA + SANDBOX_CODE_SIZE as u64,
        SANDBOX_DATA_VA,
        SANDBOX_DATA_VA + SANDBOX_DATA_SIZE as u64 - 1,
        SANDBOX_DATA_VA + SANDBOX_DATA_SIZE as u64,
        SANDBOX_STACK_TOP_VA - SANDBOX_STACK_SIZE as u64,
        SANDBOX_STACK_TOP_VA - 1,
        SANDBOX_STACK_TOP_VA,
        SANDBOX_STACK_TOP_VA + 0x1000,
        0xFFFF_8000_0000_0000,
        u64::MAX,
    ];
    for err in 0u64..32 {
        for &cr2 in &cr2_samples {
            decode_sandbox_pf_error_into(err, cr2, &mut out);
            assert_eq!(out, legacy_decode_pf_error(err, cr2));
            for vec_no in [0u64, 6, 13, 14, 0x40, 99] {
                let hint = sandbox_patch_hint(vec_no, err, &out);
                assert!(!hint.is_empty());
            }
        }
    }

    let scratch = [(0usize, 42u64), (8, 0xdead_beef_cafe_babe), (64, u64::MAX)];
    let views = [
        SandboxResultView::Ok(SandboxRunView {
            nx_enabled: true,
            rax: 42,
            elapsed_ns: 12_345,
            code_bytes: 19,
            code_va: SANDBOX_EXIT_STUB_VA + 0x10,
            scratch_va: SANDBOX_DATA_VA,
            scratch_nonzero_qwords: &scratch,
        }),
        SandboxResultView::Ok(SandboxRunView {
            nx_enabled: false,
            rax: 0,
            elapsed_ns: 0,
            code_bytes: 1,
            code_va: 0,
            scratch_va: u64::MAX,
            scratch_nonzero_qwords: &[],
        }),
        SandboxResultView::NotReady("Ring-3 \"runner\" busy\n\t\x01"),
        SandboxResultView::Assemble("bad\\insn \"ud2\""),
        SandboxResultView::Fault(SandboxFaultView {
            vector: 14,
            vector_name: "#PF Page Fault",
            error_code: 0x15,
            pf_reason: "PROTECTION|IFETCH|USER @ DATA_RW_NX",
            rip: SANDBOX_DATA_VA,
            code_offset: None,
            faulting_bytes_hex: "c3 cc",
            cr2: SANDBOX_DATA_VA,
            rsp: SANDBOX_STACK_TOP_VA - 8,
            rax: 0,
            rbx: 1,
            rcx: 0xff,
            rdx: 0x1234,
            rsi: 0xabcd,
            rdi: u64::MAX,
            elapsed_ns: 98_765,
            code_bytes: 32,
            patch_hint: sandbox_patch_hint(14, 0x15, "PROTECTION|IFETCH|USER @ DATA_RW_NX"),
        }),
        SandboxResultView::Fault(SandboxFaultView {
            vector: 13,
            vector_name: "#GP General Protection",
            error_code: 0,
            pf_reason: "",
            rip: SANDBOX_EXIT_STUB_VA + 0x10,
            code_offset: Some(0),
            faulting_bytes_hex: "fa c3",
            cr2: 0,
            rsp: SANDBOX_STACK_TOP_VA - 8,
            rax: 7,
            rbx: 8,
            rcx: 9,
            rdx: 10,
            rsi: 11,
            rdi: 12,
            elapsed_ns: 500,
            code_bytes: 2,
            patch_hint: sandbox_patch_hint(13, 0, ""),
        }),
    ];
    for view in &views {
        format_sandbox_result_json_into(view, &mut out);
        assert_eq!(out, legacy_format_result_json(view));
    }

    let range_backing =
        VolumeBacking::Range(VolumeRange::new(0, 4 << 20, 128 << 20, 64 << 20, 4096).unwrap());
    let extent_backing = make_extent_backing();
    for backing in [&range_backing, &extent_backing] {
        for (offset, len) in [
            (0u64, 0usize),
            (0, 512),
            (1024, 1024),
            ((16 << 20) - 4096, 8192),
            ((16 << 20) - 4096, (32 << 20) + 8192),
            ((64 << 20) - 4096, 4096),
            ((64 << 20) - 4096, 8192),
            (513, 512),
        ] {
            let expected: Option<Vec<(u64, usize)>> = match backing {
                VolumeBacking::Range(r) => r.translate(offset, len).map(|p| vec![(p, len)]),
                VolumeBacking::Extents(m) => m.translate_slices(offset, len),
            };
            let mut visited = Vec::new();
            let got = visit_volume_backing_ranges(backing, offset, len, |phys, take| {
                visited.push((phys, take));
                true
            });
            match expected {
                Some(exp) => {
                    assert_eq!(got, Some(true));
                    assert_eq!(visited, exp);
                }
                None => {
                    assert_eq!(got, None);
                    assert!(visited.is_empty());
                }
            }
        }
    }

    for loc in [
        HomeLocationView::Raw { disk: 0 },
        HomeLocationView::Gpt { disk: 1, part: 3 },
        HomeLocationView::File {
            path: "vol0:/cranos/homes/chrome.img",
        },
        HomeLocationView::File {
            path: "vol2:/cranos/homes/noext.dat",
        },
    ] {
        format_home_display_location_into(loc, &mut out);
        let exp_disp = match loc {
            HomeLocationView::Raw { disk } => format!("nvme{disk} (raw)"),
            HomeLocationView::Gpt { disk, part } => format!("nvme{disk}p{part} (GPT)"),
            HomeLocationView::File { path } => format!("{path} (file)"),
        };
        assert_eq!(out, exp_disp);
        format_home_short_name_into(loc, &mut out);
        let exp_short = match loc {
            HomeLocationView::Raw { disk } => format!("nvme{disk}"),
            HomeLocationView::Gpt { disk, part } => format!("nvme{disk}p{part}"),
            HomeLocationView::File { path } => path
                .rsplit('/')
                .next()
                .unwrap_or(path)
                .strip_suffix(".img")
                .unwrap_or(path)
                .to_string(),
        };
        assert_eq!(out, exp_short);
    }
    format_home_dir_into(3, &mut out);
    assert_eq!(out, "vol3:/cranos/homes");
    format_home_file_path_into("vol3:/cranos/homes", "steam.img", &mut out);
    assert_eq!(out, "vol3:/cranos/homes/steam.img");

    for n in [0usize, 1, 2, 16, 32, 33, 96] {
        let mut items: Vec<(Id, bool)> = (0..n)
            .map(|i| {
                let hex = format!("{:032x}", (i % 19) + 1);
                (Id::parse(&hex).unwrap(), false)
            })
            .collect();
        let mut expected = vec![false; n];
        for i in 0..n {
            for j in (i + 1)..n {
                if items[i].0 == items[j].0 {
                    expected[i] = true;
                    expected[j] = true;
                }
            }
        }
        mark_duplicate_home_ids_in(&mut items, |x| x.0, |x| x.1 = true);
        let got: Vec<bool> = items.into_iter().map(|x| x.1).collect();
        assert_eq!(got, expected);
    }

    for letters in 0usize..=100 {
        format_password_dots_into(letters, &mut out);
        assert_eq!(out, "•".repeat(letters));
    }
    format_lock_keyboard_label_into("English (US)", &mut out);
    assert_eq!(out, "Keyboard: English (US)");
    for programs in [0usize, 1, 2, 17, 999] {
        format_lock_end_line_into("Restarting", programs, &mut out);
        let expected = match programs {
            0 => String::from("Restarting."),
            1 => String::from("Restarting. 1 program is still open."),
            n => format!("Restarting. {n} programs are still open."),
        };
        assert_eq!(out, expected);
    }
}

#[test]
fn adversarial_probes_640_fail_closed() {
    let mut probes = 0usize;
    let mut name_buf = String::new();
    let mut json_buf = String::new();
    let mut out = String::new();

    // 1. 160 malformed XML / control-char / CDATA / UTF-8 probes.
    let mut seed: u64 = 0x51a7_9b3c_d4e5_f601;
    let next_u64 = |s: &mut u64| {
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        *s
    };
    for i in 0..160 {
        let mut payload = String::new();
        match i % 8 {
            0 => payload.push_str(" name=\"\"<param name=\"x\">1</param>"),
            1 => payload.push_str(" name=\"t\"><param name=\"k\"><![CDATA["),
            2 => payload.push_str(" name=\"t\"><param name=\"k\">]]><![CDATA[nested]]>]]</param>"),
            3 => {
                payload.push_str(" name=\"ctrl");
                payload.push((i as u8 & 0x1F) as char);
                payload.push_str("\"><param name=\"p\">");
                for b in 0u8..32 {
                    payload.push(b as char);
                }
                payload.push_str("</param>");
            }
            4 => payload.push_str(" name=\"emoji🔥\"><param name=\"k\">日本語\"\\</param>"),
            5 => {
                payload.push_str(" name=\"t\">");
                for _ in 0..((next_u64(&mut seed) % 6) + 1) {
                    payload.push_str("<param ");
                }
            }
            6 => payload.push_str(" name=\"unclosed\"<param name=\"\">v</param>"),
            _ => {
                let n = (next_u64(&mut seed) % 64) as usize;
                for _ in 0..n {
                    let ch = (next_u64(&mut seed) % 128) as u8 as char;
                    payload.push(ch);
                }
            }
        }
        let exp = legacy_parse_xml_function_call(&payload);
        let ok = parse_xml_function_call_into(&payload, &mut name_buf, &mut json_buf);
        assert_eq!(ok, exp.is_some());
        if let Some((en, ej)) = exp {
            assert_eq!(name_buf, en);
            assert_eq!(json_buf, ej);
        } else {
            assert!(name_buf.is_empty());
            assert!(json_buf.is_empty());
        }
        probes += 1;
    }

    // 2. 160 corrupted / truncated / invalid-UTF-8 VFS2 readdir page probes.
    let valid_doc = "target.txt";
    let valid_hidden = format!("{}abcdef0123456789", hidden_start(valid_doc));
    let (good_page, _) = pack_readdir_page(
        &[
            VfsDirEntry {
                name: String::from(valid_doc),
                is_dir: false,
                size: 10,
            },
            VfsDirEntry {
                name: valid_hidden,
                is_dir: false,
                size: 10,
            },
        ],
        0,
        4096,
    );
    for i in 0..160 {
        let mut bad = good_page.clone();
        match i % 5 {
            0 => bad.truncate(i % bad.len().max(1)),
            1 => bad.extend_from_slice(&[0u8; 7]),
            2 => {
                let mut hdr = [0u8; 14];
                hdr[2..4].copy_from_slice(&u16::MAX.to_le_bytes());
                bad.extend_from_slice(&hdr);
            }
            3 => {
                let mut hdr = [0u8; 16];
                hdr[2..4].copy_from_slice(&4u16.to_le_bytes());
                hdr[12..16].copy_from_slice(&[0xFF, 0xFE, 0x80, 0xC0]);
                bad.extend_from_slice(&hdr);
            }
            _ => {
                let n = (i % 11) + 1;
                bad = vec![0xAA; n];
            }
        }
        let exp_ok = unpack_readdir_page(&bad).is_ok();
        let mut seen = false;
        let mut found_cnt = 0usize;
        let got_ok = scan_readdir_page_hidden(
            &bad,
            valid_doc,
            |_| false,
            &mut seen,
            |_| {
                found_cnt += 1;
            },
        );
        assert_eq!(got_ok, exp_ok);
        if !got_ok {
            assert!(!seen, "malformed page must never mutate seen");
            assert_eq!(found_cnt, 0, "malformed page must never emit hidden files");
        }
        probes += 1;
    }

    // 3. 100 path traversal / document status / lock-screen boundary probes.
    let mut folder_buf = String::new();
    for i in 0..100 {
        match i % 5 {
            0 => {
                let target = HostVfsTarget::Ext4 {
                    path: format!("vol{i}:/"),
                    is_root: true,
                };
                assert!(split_service_document_place(&target, &mut folder_buf).is_none());
            }
            1 => {
                let target = HostVfsTarget::Ntfs {
                    path: format!("/ntfs{i}/nested/dir/"),
                    is_root: false,
                };
                assert!(split_service_document_place(&target, &mut folder_buf).is_none());
            }
            2 => {
                let target = HostVfsTarget::Esp {
                    rel: format!("EFI/cranos/../../secret_{i}"),
                    is_root: false,
                };
                assert!(host_vfs_service_parts(&target).is_none());
            }
            3 => {
                format_document_status_into(
                    "vol0:/docs/../../odd:name",
                    "App",
                    Some("   \t\r\n"),
                    &mut out,
                );
                assert_eq!(out, "App opened name. The file is read-only there.");
            }
            _ => {
                let letters = i * 3;
                format_password_dots_into(letters, &mut out);
                assert_eq!(out.chars().count(), letters);
                assert_eq!(out.len(), letters * 3);
            }
        }
        probes += 1;
    }

    // 4. 120 Ring-3 sandbox PF/JSON/ASM boundary probes.
    for i in 0..120 {
        let cr2 = match i % 6 {
            0 => SANDBOX_BASE_VA.wrapping_add((i as u64).wrapping_sub(60)),
            1 => (SANDBOX_EXIT_STUB_VA + SANDBOX_CODE_SIZE as u64).wrapping_sub(3) + (i % 7) as u64,
            2 => (SANDBOX_DATA_VA + SANDBOX_DATA_SIZE as u64).wrapping_sub(3) + (i % 7) as u64,
            3 => SANDBOX_STACK_TOP_VA.wrapping_sub(3) + (i % 7) as u64,
            4 => 0xFFFF_8000_0000_0000u64.wrapping_sub(2) + (i % 5) as u64,
            _ => next_u64(&mut seed),
        };
        let err = next_u64(&mut seed);
        decode_sandbox_pf_error_into(err, cr2, &mut out);
        assert_eq!(out, legacy_decode_pf_error(err, cr2));
        probes += 1;
    }

    // 5. 100 guest volume OOB / unaligned / path traversal probes.
    let backing = make_extent_backing();
    for i in 0..100 {
        let (off, len) = match i % 5 {
            0 => (u64::MAX - 511, 512),
            1 => (64 << 20, 512),
            2 => ((i as u64) * 512 + 1, 512),
            3 => ((i as u64) * 512, 511),
            _ => ((64 << 20) - 512, 1024),
        };
        let mut called = 0usize;
        assert_eq!(
            visit_volume_backing_ranges(&backing, off, len, |_, _| {
                called += 1;
                true
            }),
            None
        );
        assert_eq!(called, 0);
        probes += 1;
    }

    assert!(
        probes >= 640,
        "expected >= 640 adversarial probes, ran {probes}"
    );
}

#[test]
fn steady_state_zero_alloc_canary_and_paired_abab_benchmarks() {
    // Prepare reusable inputs & pre-warmed caller buffers.
    let xml_raw = " name=\"exec_sandbox\"><param name=\"code\"><![CDATA[mov rax, rdi\nadd rax, rsi\nimul rax, rdx\nmov [r8], rax\nret]]></param><param name=\"timeout_ms\">250</param><param name=\"label\">self-heal \"v1\"</param>";
    let cached_tokens: Vec<u32> = (0..2048u32).map(|i| i.wrapping_mul(2654435761)).collect();
    let mut next_tokens = cached_tokens.clone();
    next_tokens[1980] ^= 1;
    next_tokens.push(42);

    let doc_name = "quarterly-report.docx";
    let hidden_prefix = hidden_start(doc_name);
    let active_hidden = format!("{hidden_prefix}0000000000000001");
    let mut dir_entries = Vec::with_capacity(128);
    for i in 0..124 {
        dir_entries.push(VfsDirEntry {
            name: format!("project_document_{i:03}.txt"),
            is_dir: i % 16 == 0,
            size: (i as u64) * 512,
        });
    }
    dir_entries.push(VfsDirEntry {
        name: String::from(doc_name),
        is_dir: false,
        size: 8192,
    });
    dir_entries.push(VfsDirEntry {
        name: active_hidden.clone(),
        is_dir: false,
        size: 1024,
    });
    dir_entries.push(VfsDirEntry {
        name: format!("{hidden_prefix}0000000000000009"),
        is_dir: false,
        size: 1024,
    });
    dir_entries.push(VfsDirEntry {
        name: format!("{hidden_prefix}000000000000000a"),
        is_dir: false,
        size: 1024,
    });
    let (readdir_page, _) = pack_readdir_page(&dir_entries, 0, 32 << 10);
    let doc_target = HostVfsTarget::Ext4 {
        path: String::from("vol0:/docs/work/quarterly-report.docx"),
        is_root: false,
    };

    let asm_src = "mov rax, rdi ; load a0\nadd rax, rsi ; add a1\nimul rax, rdx ; scale\nmov [r8], rax ; publish\n; trailing comment\nret\n";
    let fault_bytes = [0x48u8, 0x8b, 0x00, 0x48, 0x89, 0x04, 0x24, 0xc3];
    let scratch_qwords = [
        (0usize, 42u64),
        (8, 0x1234_5678_9abc_def0),
        (16, 7),
        (24, 99),
    ];
    let ok_view = SandboxResultView::Ok(SandboxRunView {
        nx_enabled: true,
        rax: 42,
        elapsed_ns: 18_420,
        code_bytes: 28,
        code_va: SANDBOX_EXIT_STUB_VA + 0x10,
        scratch_va: SANDBOX_DATA_VA,
        scratch_nonzero_qwords: &scratch_qwords,
    });
    let fault_view = SandboxResultView::Fault(SandboxFaultView {
        vector: 14,
        vector_name: "#PF Page Fault",
        error_code: 0x07,
        pf_reason: "PROTECTION|WRITE|USER @ CODE_RX_WX",
        rip: SANDBOX_EXIT_STUB_VA + 0x18,
        code_offset: Some(8),
        faulting_bytes_hex: "48 89 38 c3 cc cc cc cc",
        cr2: SANDBOX_EXIT_STUB_VA + 0x10,
        rsp: SANDBOX_STACK_TOP_VA - 8,
        rax: 0x80_0000_1010,
        rbx: 0,
        rcx: 1,
        rdx: 2,
        rsi: 3,
        rdi: 0x90,
        elapsed_ns: 9_110,
        code_bytes: 20,
        patch_hint: sandbox_patch_hint(14, 0x07, "PROTECTION|WRITE|USER @ CODE_RX_WX"),
    });

    let backing = make_extent_backing();
    let mut dup_homes: Vec<(Id, bool)> = (0..16)
        .map(|i| {
            let hex = format!("{:032x}", (i % 12) + 1);
            (Id::parse(&hex).unwrap(), false)
        })
        .collect();

    // Pre-warm reusable buffers once.
    let mut buf_a = String::with_capacity(1024);
    let mut buf_b = String::with_capacity(1024);
    let mut bytes_buf = Vec::with_capacity(256);

    // Zero-allocation steady-state canary across 10,000+ operations across all 6 modules.
    let mut sink = 0u64;
    let (_, allocs, reallocs, bytes) = measure_allocs(|| {
        for i in 0..2_000u64 {
            assert!(parse_xml_function_call_into(
                xml_raw, &mut buf_a, &mut buf_b
            ));
            sink ^= buf_b.len() as u64;
            sink ^= token_prefix_lcp(&cached_tokens, &next_tokens) as u64;
            format_tool_call_id_into(i, 3, &mut buf_a);
            push_tool_context_full_notice(&mut buf_a, i);

            let mut seen = false;
            let mut unused = 0usize;
            assert!(scan_readdir_page_hidden(
                &readdir_page,
                doc_name,
                |n| n == active_hidden,
                &mut seen,
                |_| unused += 1,
            ));
            sink ^= (seen as u64) + (unused as u64);
            format_document_status_into(
                "vol0:/docs/report.docx",
                "Writer",
                Some("Read-only volume.  "),
                &mut buf_a,
            );
            let _ = split_service_document_place(&doc_target, &mut buf_b);
            join_folder_child_bytes_into("/vol0/docs", doc_name, &mut bytes_buf);
            format_native_doc_title_into(i % 2 == 0, "notes.app", &mut buf_a);
            format_native_doc_choice_into(2, 9, doc_name, &mut buf_a);
            format_native_doc_target_into(Some(doc_name), "viewer.elf", &mut buf_a);

            clean_asm_source_into(asm_src, &mut buf_a);
            decode_sandbox_pf_error_into(0x15, SANDBOX_DATA_VA, &mut buf_a);
            format_bytes_hex_spaced_into(&fault_bytes, &mut buf_a);
            format_sandbox_result_json_into(&fault_view, &mut buf_b);
            sink ^= buf_b.len() as u64;

            let visited = visit_volume_backing_ranges(
                &backing,
                (16 << 20) - 4096,
                (32 << 20) + 8192,
                |phys, take| {
                    sink ^= phys ^ take as u64;
                    true
                },
            );
            assert_eq!(visited, Some(true));
            format_home_display_location_into(
                HomeLocationView::Gpt { disk: 0, part: 2 },
                &mut buf_a,
            );
            for item in &mut dup_homes {
                item.1 = false;
            }
            mark_duplicate_home_ids_in(&mut dup_homes, |x| x.0, |x| x.1 = true);

            format_password_dots_into(24, &mut buf_a);
            format_lock_keyboard_label_into("English (US)", &mut buf_a);
            format_lock_end_line_into("Restarting", 3, &mut buf_a);
            sink ^= buf_a.len() as u64;
        }
    });
    GLOBAL_TOUCH.store(sink, Ordering::Relaxed);
    assert_eq!(
        (allocs, reallocs, bytes),
        (0, 0, 0),
        "steady-state canary must perform (0, 0, 0) heap allocations"
    );

    // Paired ABAB benchmarks (2 A + 2 B rounds, reporting exact averages & alloc counts).
    fn run_abab(
        name: &str,
        iters: usize,
        mut baseline: impl FnMut() -> u64,
        mut optimized: impl FnMut() -> u64,
    ) {
        let _ = black_box(baseline());
        let _ = black_box(optimized());

        let mut a_us = [0.0f64; 2];
        let mut b_us = [0.0f64; 2];
        let mut a_alloc = (0u64, 0u64, 0u64);
        let mut b_alloc = (0u64, 0u64, 0u64);

        for round in 0..2 {
            let t0 = Instant::now();
            let (s_a, aa, ar, ab) = measure_allocs(|| {
                let mut acc = 0u64;
                for _ in 0..iters {
                    acc ^= black_box(baseline());
                }
                acc
            });
            a_us[round] = t0.elapsed().as_secs_f64() * 1_000_000.0;
            a_alloc = (aa, ar, ab);
            black_box(s_a);

            let t1 = Instant::now();
            let (s_b, ba, br, bb) = measure_allocs(|| {
                let mut acc = 0u64;
                for _ in 0..iters {
                    acc ^= black_box(optimized());
                }
                acc
            });
            b_us[round] = t1.elapsed().as_secs_f64() * 1_000_000.0;
            b_alloc = (ba, br, bb);
            black_box(s_b);
        }

        let avg_a = (a_us[0] + a_us[1]) * 0.5;
        let avg_b = (b_us[0] + b_us[1]) * 0.5;
        let speedup = avg_a / avg_b.max(0.001);
        println!(
            "[ABAB] {name:<36} | A={avg_a:>8.1} us ({:>7} allocs, {:>8.2} MB) | B={avg_b:>8.1} us ({:>3} allocs, {:>5.2} MB) | {speedup:>5.2}x",
            a_alloc.0 + a_alloc.1,
            a_alloc.2 as f64 / (1024.0 * 1024.0),
            b_alloc.0 + b_alloc.1,
            b_alloc.2 as f64 / (1024.0 * 1024.0),
        );
        assert_eq!(
            b_alloc,
            (0, 0, 0),
            "{name} optimized path must stay 0-alloc"
        );
    }

    run_abab(
        "llm_xml_parse_lcp_and_ids",
        5_000,
        || {
            let (n, j) = legacy_parse_xml_function_call(black_box(xml_raw)).unwrap();
            let lcp = legacy_token_prefix_lcp(black_box(&cached_tokens), black_box(&next_tokens));
            let id = format!("call_{}_{}", 7u64, 2usize);
            let mut piece = String::with_capacity(96);
            piece.push_str(&format!(
                "[Tool completed. Context full. Result stored as #{}. Turn ended.]\n",
                42u64
            ));
            (n.len() + j.len() + lcp + id.len() + piece.len()) as u64
        },
        || {
            assert!(parse_xml_function_call_into(
                black_box(xml_raw),
                &mut buf_a,
                &mut buf_b
            ));
            let lcp = token_prefix_lcp(black_box(&cached_tokens), black_box(&next_tokens));
            let mut sum = buf_a.len() + buf_b.len() + lcp;
            format_tool_call_id_into(7, 2, &mut buf_a);
            push_tool_context_full_notice(&mut buf_a, 42);
            sum += buf_a.len();
            sum as u64
        },
    );

    run_abab(
        "native_docs_picker_dialog_labels",
        10_000,
        || {
            let title = format!("{} files   /   {}", "Backup", "notes.app");
            let choice = format!("{} of {}     {}", 2usize, 9usize, doc_name);
            let verified = format!("{} verified ({} bytes)", "Restore", 65_536usize);
            let revoke = format!("Revoke {} from {}", doc_name, "viewer.elf");
            let allow = format!("Allow {} to read this file", "editor.elf");
            (title.len() + choice.len() + verified.len() + revoke.len() + allow.len()) as u64
        },
        || {
            let mut sum = 0usize;
            format_native_doc_title_into(true, "notes.app", &mut buf_a);
            sum += buf_a.len();
            format_native_doc_choice_into(2, 9, doc_name, &mut buf_a);
            sum += buf_a.len();
            format_native_doc_verified_into(true, 65_536, &mut buf_a);
            sum += buf_a.len();
            format_native_doc_target_into(Some(doc_name), "viewer.elf", &mut buf_a);
            sum += buf_a.len();
            format_native_doc_target_into(None, "editor.elf", &mut buf_a);
            sum += buf_a.len();
            sum as u64
        },
    );

    run_abab(
        "docs_readdir_hidden_scan_and_status",
        2_000,
        || {
            let entries = unpack_readdir_page(black_box(&readdir_page)).unwrap();
            let start = hidden_start(doc_name);
            let mut seen = false;
            let mut found = 0usize;
            for e in entries.into_iter().filter(|e| !e.is_dir) {
                seen |= e.name == doc_name;
                if e.name.starts_with(&start) && e.name != active_hidden {
                    found += 1;
                }
            }
            let status = format!(
                "{} opened {}. The file is read-only there. {}",
                "Writer", doc_name, "Volume is read-only.  "
            )
            .trim_end()
            .to_string();
            let (vol, path) = doc_target.service_path().unwrap();
            let (folder, _) = path.rsplit_once('/').unwrap();
            let svc_folder = format!("/{vol}{folder}");
            (seen as usize + found + status.len() + svc_folder.len()) as u64
        },
        || {
            let mut seen = false;
            let mut found = 0usize;
            assert!(scan_readdir_page_hidden(
                black_box(&readdir_page),
                doc_name,
                |n| n == active_hidden,
                &mut seen,
                |_| found += 1,
            ));
            format_document_status_into(
                "vol0:/docs/work/quarterly-report.docx",
                "Writer",
                Some("Volume is read-only.  "),
                &mut buf_a,
            );
            let (_, name) = split_service_document_place(&doc_target, &mut buf_b).unwrap();
            (seen as usize + found + buf_a.len() + buf_b.len() + name.len()) as u64
        },
    );

    run_abab(
        "sandbox_asm_pf_hex_and_result_json",
        5_000,
        || {
            let c = legacy_clean_asm_source(black_box(asm_src));
            let pf = legacy_decode_pf_error(0x15, SANDBOX_DATA_VA);
            let hx = legacy_format_bytes_hex(black_box(&fault_bytes));
            let j1 = legacy_format_result_json(&ok_view);
            let j2 = legacy_format_result_json(&fault_view);
            (c.len() + pf.len() + hx.len() + j1.len() + j2.len()) as u64
        },
        || {
            clean_asm_source_into(black_box(asm_src), &mut buf_a);
            let mut sum = buf_a.len();
            decode_sandbox_pf_error_into(0x15, SANDBOX_DATA_VA, &mut buf_a);
            sum += buf_a.len();
            format_bytes_hex_spaced_into(black_box(&fault_bytes), &mut buf_a);
            sum += buf_a.len();
            format_sandbox_result_json_into(&ok_view, &mut buf_b);
            sum += buf_b.len();
            format_sandbox_result_json_into(&fault_view, &mut buf_b);
            sum += buf_b.len();
            sum as u64
        },
    );

    run_abab(
        "guest_vol_extents_and_lock_screen",
        10_000,
        || {
            let ranges = match &backing {
                VolumeBacking::Range(r) => {
                    vec![(r.translate((16 << 20) - 4096, 8192).unwrap(), 8192)]
                }
                VolumeBacking::Extents(m) => m
                    .translate_slices((16 << 20) - 4096, (32 << 20) + 8192)
                    .unwrap(),
            };
            let mut acc = 0u64;
            for (p, l) in ranges {
                acc ^= p ^ l as u64;
            }
            let disp = format!("nvme{}p{} (GPT)", 0usize, 2usize);
            let dots = "•".repeat(24);
            let kb = format!("Keyboard: {}", "English (US)");
            let counted = format!("{} {}", 3usize, "programs are");
            let end = format!("{}. {} still open.", "Restarting", counted);
            acc ^ (disp.len() + dots.len() + kb.len() + end.len()) as u64
        },
        || {
            let mut acc = 0u64;
            let ok = visit_volume_backing_ranges(
                &backing,
                (16 << 20) - 4096,
                (32 << 20) + 8192,
                |p, l| {
                    acc ^= p ^ l as u64;
                    true
                },
            );
            debug_assert_eq!(ok, Some(true));
            format_home_display_location_into(
                HomeLocationView::Gpt { disk: 0, part: 2 },
                &mut buf_a,
            );
            let mut len_sum = buf_a.len();
            format_password_dots_into(24, &mut buf_a);
            len_sum += buf_a.len();
            format_lock_keyboard_label_into("English (US)", &mut buf_a);
            len_sum += buf_a.len();
            format_lock_end_line_into("Restarting", 3, &mut buf_a);
            len_sum += buf_a.len();
            acc ^ len_sum as u64
        },
    );
}
