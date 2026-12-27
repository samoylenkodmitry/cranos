//! Integration parity, fail-closed adversarial probes, steady-state `(0, 0, 0)` allocation
//! canary, and paired `--release` ABAB benchmarks for
//! `cranos_runtime::kernel_client_tasks_tray_hotpath`.

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::collections::BTreeMap;
use std::fmt;
use std::hint::black_box;
use std::time::Instant;

use cranos_runtime::clipboard::{ClipboardHistory, ClipboardPolicy, ContainerClipboardGate};
use cranos_runtime::desktop_services_hotpath::write_clipboard_status_json_into;
use cranos_runtime::kernel_client_tasks_tray_hotpath::{
    JsonStrSlice, LauncherCommandKind, MAX_TRAY_PATH_SEGMENTS, StackBindingQueue, StackU64Set,
    TCP_OOO_MAX_SEGS, TCP_OOO_MAX_WINDOW, TaskInvokeSummary, TcpOooQueue, TrayActionPath,
    XapianScoreTable, XapianTermArena, adjust_xapian_path_score, document_rpc_path_capacity,
    format_esp_secret_path_stack, nvme_bulk_find_cid_index, nvme_bulk_lba_nlb, nvme_bulk_prp2,
    nvme_bulk_select_write_slot, parse_spatial_dock_json, parse_spatial_lift_json,
    parse_tcp_mss_opt, parse_tray_invoke_json, push_rx_bounded, select_first_prepare_candidate,
    write_clipboard_status_json_iter_into, write_cranpose_shortcut_hint_into,
    write_json_error_debug_strict_into, write_json_error_display_loose_into,
    write_json_error_display_strict_into, write_launcher_command_label_into,
    write_prefixed_display_into, write_prefixed_str_into, write_task_invoke_action_into,
    write_task_published_action_into, write_task_removed_into, write_task_toggle_tag_into,
    write_task_window_detail_into, write_window_fallback_title_into,
};
use cranos_runtime::openai_sse::{push_json_escape_loose, push_json_escape_strict};
use cranos_runtime::prepare::order as reference_prepare_order;
use cranos_runtime::program_note::ProgramNote;
use cranos_runtime::surface::Binding;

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
        let _ = TRACKING.try_with(|t| {
            if t.get() {
                let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
                let _ = BYTES.try_with(|b| b.set(b.get() + layout.size()));
            }
        });
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) };
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc_zeroed(layout) };
        let _ = TRACKING.try_with(|t| {
            if t.get() {
                let _ = ALLOCS.try_with(|c| c.set(c.get() + 1));
                let _ = BYTES.try_with(|b| b.set(b.get() + layout.size()));
            }
        });
        ptr
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let out = unsafe { System.realloc(ptr, layout, new_size) };
        let _ = TRACKING.try_with(|t| {
            if t.get() {
                let _ = REALLOCS.try_with(|c| c.set(c.get() + 1));
                let _ = BYTES.try_with(|b| b.set(b.get() + new_size));
            }
        });
        out
    }
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

type AllocStats = (usize, usize, usize);

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, AllocStats) {
    // Pre-touch thread-local cells before enabling tracking so lazy TLS init is never counted.
    TRACKING.with(|t| t.set(false));
    ALLOCS.with(|c| c.set(0));
    REALLOCS.with(|c| c.set(0));
    BYTES.with(|b| b.set(0));
    TRACKING.with(|t| t.set(true));
    let result = f();
    TRACKING.with(|t| t.set(false));
    let stats = (
        ALLOCS.with(Cell::get),
        REALLOCS.with(Cell::get),
        BYTES.with(Cell::get),
    );
    (result, stats)
}

#[inline]
fn mix64(acc: u64, v: u64) -> u64 {
    acc.rotate_left(13) ^ v.wrapping_mul(0x9E37_79B9_7F4A_7C15)
}

#[inline]
fn hash_bytes(mut acc: u64, bytes: &[u8]) -> u64 {
    acc = mix64(acc, bytes.len() as u64);
    for &b in bytes {
        acc = acc.rotate_left(7) ^ u64::from(b).wrapping_mul(0x517C_C1B7_2722_0A95);
    }
    acc
}

fn ref_tcp_ooo_run(
    initial_peer_seq: u32,
    max_rx_bytes: usize,
    events: &[(u32, &[u8])],
    read_after_each: usize,
) -> (u32, Vec<u8>, Vec<bool>) {
    let mut peer_seq = initial_peer_seq;
    let mut rx_buf: Vec<u8> = Vec::new();
    let mut rx_pos = 0usize;
    let mut ooo: Vec<(u32, Vec<u8>)> = Vec::new();
    let mut out = Vec::new();
    let mut acks = Vec::with_capacity(events.len());

    let push_rx = |buf: &mut Vec<u8>, pos: usize, bytes: &[u8]| {
        let unread = buf.len().saturating_sub(pos);
        let avail = max_rx_bytes.saturating_sub(unread);
        if avail == 0 {
            return;
        }
        let take = bytes.len().min(avail);
        buf.extend_from_slice(&bytes[..take]);
    };

    for &(rseq, data) in events {
        let mut need_ack = false;
        if !data.is_empty() {
            let unread = rx_buf.len().saturating_sub(rx_pos);
            let diff = rseq.wrapping_sub(peer_seq) as i32;
            if diff == 0 {
                if unread.saturating_add(data.len()) <= max_rx_bytes {
                    push_rx(&mut rx_buf, rx_pos, data);
                    peer_seq = peer_seq.wrapping_add(data.len() as u32);
                    loop {
                        let mut progressed = false;
                        let mut i = 0usize;
                        while i < ooo.len() {
                            let d = ooo[i].0.wrapping_sub(peer_seq) as i32;
                            if d <= 0 {
                                let (_, seg) = ooo.swap_remove(i);
                                let overlap = (-d) as usize;
                                if overlap < seg.len() {
                                    let tail = &seg[overlap..];
                                    push_rx(&mut rx_buf, rx_pos, tail);
                                    peer_seq = peer_seq.wrapping_add(tail.len() as u32);
                                    progressed = true;
                                }
                            } else {
                                i += 1;
                            }
                        }
                        if !progressed {
                            break;
                        }
                    }
                    need_ack = true;
                }
            } else if diff < 0 {
                let overlap = (-diff) as usize;
                if overlap < data.len() {
                    let tail = &data[overlap..];
                    if unread.saturating_add(tail.len()) <= max_rx_bytes {
                        push_rx(&mut rx_buf, rx_pos, tail);
                        peer_seq = peer_seq.wrapping_add(tail.len() as u32);
                        loop {
                            let mut progressed = false;
                            let mut i = 0usize;
                            while i < ooo.len() {
                                let d = ooo[i].0.wrapping_sub(peer_seq) as i32;
                                if d <= 0 {
                                    let (_, seg) = ooo.swap_remove(i);
                                    let ov = (-d) as usize;
                                    if ov < seg.len() {
                                        let t = &seg[ov..];
                                        push_rx(&mut rx_buf, rx_pos, t);
                                        peer_seq = peer_seq.wrapping_add(t.len() as u32);
                                        progressed = true;
                                    }
                                } else {
                                    i += 1;
                                }
                            }
                            if !progressed {
                                break;
                            }
                        }
                        need_ack = true;
                    }
                } else {
                    need_ack = true;
                }
            } else if (diff as usize) < TCP_OOO_MAX_WINDOW
                && ooo.len() < TCP_OOO_MAX_SEGS
                && unread
                    .saturating_add(diff as usize)
                    .saturating_add(data.len())
                    <= max_rx_bytes
            {
                if !ooo.iter().any(|(s, _)| *s == rseq) {
                    ooo.push((rseq, data.to_vec()));
                }
                need_ack = true;
            }
        }
        acks.push(need_ack);
        if read_after_each > 0 && rx_pos < rx_buf.len() {
            let take = (rx_buf.len() - rx_pos).min(read_after_each);
            out.extend_from_slice(&rx_buf[rx_pos..rx_pos + take]);
            rx_pos += take;
            if rx_pos == rx_buf.len() {
                rx_buf.clear();
                rx_pos = 0;
            }
        }
    }
    if rx_pos < rx_buf.len() {
        out.extend_from_slice(&rx_buf[rx_pos..]);
    }
    (peer_seq, out, acks)
}

fn opt_tcp_ooo_run(
    initial_peer_seq: u32,
    max_rx_bytes: usize,
    events: &[(u32, &[u8])],
    read_after_each: usize,
) -> (u32, Vec<u8>, Vec<bool>) {
    let mut peer_seq = initial_peer_seq;
    let mut rx_buf: Vec<u8> = Vec::new();
    let mut rx_pos = 0usize;
    let mut ooo = TcpOooQueue::new();
    let mut out = Vec::new();
    let mut acks = Vec::with_capacity(events.len());

    for &(rseq, data) in events {
        let mut need_ack = false;
        if !data.is_empty() {
            let unread = rx_buf.len().saturating_sub(rx_pos);
            let diff = rseq.wrapping_sub(peer_seq) as i32;
            if diff == 0 {
                if unread.saturating_add(data.len()) <= max_rx_bytes {
                    let _ = push_rx_bounded(&mut rx_buf, &mut rx_pos, data, max_rx_bytes);
                    peer_seq = peer_seq.wrapping_add(data.len() as u32);
                    let _ = ooo.drain_into(&mut peer_seq, &mut rx_buf, &mut rx_pos, max_rx_bytes);
                    need_ack = true;
                }
            } else if diff < 0 {
                let overlap = (-diff) as usize;
                if overlap < data.len() {
                    let tail = &data[overlap..];
                    if unread.saturating_add(tail.len()) <= max_rx_bytes {
                        let _ = push_rx_bounded(&mut rx_buf, &mut rx_pos, tail, max_rx_bytes);
                        peer_seq = peer_seq.wrapping_add(tail.len() as u32);
                        let _ =
                            ooo.drain_into(&mut peer_seq, &mut rx_buf, &mut rx_pos, max_rx_bytes);
                        need_ack = true;
                    }
                } else {
                    need_ack = true;
                }
            } else if ooo.insert(rseq, peer_seq, data, unread, max_rx_bytes) {
                need_ack = true;
            }
        }
        acks.push(need_ack);
        if read_after_each > 0 && rx_pos < rx_buf.len() {
            let take = (rx_buf.len() - rx_pos).min(read_after_each);
            out.extend_from_slice(&rx_buf[rx_pos..rx_pos + take]);
            rx_pos += take;
            if rx_pos == rx_buf.len() {
                rx_buf.clear();
                rx_pos = 0;
            }
        }
    }
    if rx_pos < rx_buf.len() {
        out.extend_from_slice(&rx_buf[rx_pos..]);
    }
    (peer_seq, out, acks)
}

fn ref_xapian_rank(
    terms: &[(&[(u32, u16)], f32)],
    limit: usize,
    inspect_cap: usize,
) -> Vec<(u32, u8, f32)> {
    let mut scores: BTreeMap<u32, (u8, f32)> = BTreeMap::new();
    for (ti, &(posts, idf)) in terms.iter().enumerate() {
        if ti == 0 {
            for &(did, wdf) in posts {
                let s = idf * (1.0 + libm::log1p(f64::from(wdf)) as f32);
                scores.insert(did, (1, s));
            }
        } else {
            let mut matched_any = false;
            for &(did, wdf) in posts {
                if let Some(entry) = scores.get_mut(&did) {
                    entry.0 = entry.0.saturating_add(1);
                    entry.1 += idf * (1.0 + libm::log1p(f64::from(wdf)) as f32);
                    matched_any = true;
                }
            }
            if !matched_any || scores.len() < limit.saturating_mul(2) {
                for &(did, wdf) in posts.iter().take(256) {
                    scores.entry(did).or_insert_with(|| {
                        let s = idf * (1.0 + libm::log1p(f64::from(wdf)) as f32);
                        (1, s)
                    });
                }
            }
        }
    }
    let mut ranked: Vec<(u32, u8, f32)> = scores
        .into_iter()
        .map(|(did, (cnt, sc))| (did, cnt, sc))
        .collect();
    ranked.sort_by(|a, b| {
        b.1.cmp(&a.1)
            .then_with(|| b.2.partial_cmp(&a.2).unwrap_or(core::cmp::Ordering::Equal))
            .then_with(|| a.0.cmp(&b.0))
    });
    ranked.truncate(inspect_cap);
    ranked
}

#[derive(Debug, Clone)]
enum RefJsonVal {
    Null,
    Bool(bool),
    U64(u64),
    F64(f64),
    Str(String),
    Arr,
    Obj(BTreeMap<String, RefJsonVal>),
}

impl RefJsonVal {
    fn get(&self, key: &str) -> Option<&Self> {
        match self {
            Self::Obj(m) => m.get(key),
            _ => None,
        }
    }

    fn as_u64(&self) -> Option<u64> {
        match *self {
            Self::U64(v) => Some(v),
            _ => None,
        }
    }

    fn as_f64(&self) -> Option<f64> {
        match *self {
            Self::U64(v) => Some(v as f64),
            Self::F64(v) => Some(v),
            _ => None,
        }
    }

    fn as_bool(&self) -> Option<bool> {
        match *self {
            Self::Bool(b) => Some(b),
            _ => None,
        }
    }

    fn as_str(&self) -> Option<&str> {
        match self {
            Self::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }
}

fn ref_parse_json_dom(src: &str) -> Result<RefJsonVal, ()> {
    struct P<'a> {
        s: &'a str,
        b: &'a [u8],
        i: usize,
    }
    impl<'a> P<'a> {
        fn ws(&mut self) {
            while self.i < self.b.len() && matches!(self.b[self.i], b' ' | b'\t' | b'\n' | b'\r') {
                self.i += 1;
            }
        }
        fn hex4(&mut self) -> Result<u16, ()> {
            if self.i + 4 > self.b.len() {
                return Err(());
            }
            let r = u16::from_str_radix(&self.s[self.i..self.i + 4], 16).map_err(|_| ())?;
            self.i += 4;
            Ok(r)
        }
        fn string(&mut self) -> Result<String, ()> {
            if self.b.get(self.i) != Some(&b'"') {
                return Err(());
            }
            self.i += 1;
            let mut out = String::new();
            while self.i < self.b.len() {
                let c = self.b[self.i];
                if c == b'"' {
                    self.i += 1;
                    return Ok(out);
                }
                if c < 0x20 {
                    return Err(());
                }
                if c == b'\\' {
                    self.i += 1;
                    let esc = *self.b.get(self.i).ok_or(())?;
                    self.i += 1;
                    match esc {
                        b'"' => out.push('"'),
                        b'\\' => out.push('\\'),
                        b'/' => out.push('/'),
                        b'b' => out.push('\u{0008}'),
                        b'f' => out.push('\u{000C}'),
                        b'n' => out.push('\n'),
                        b'r' => out.push('\r'),
                        b't' => out.push('\t'),
                        b'u' => {
                            let u = self.hex4()?;
                            if (0xD800..=0xDBFF).contains(&u) {
                                if self.b.get(self.i..self.i + 2) != Some(b"\\u") {
                                    return Err(());
                                }
                                self.i += 2;
                                let lo = self.hex4()?;
                                if !(0xDC00..=0xDFFF).contains(&lo) {
                                    return Err(());
                                }
                                let cp = 0x10000
                                    + ((u32::from(u - 0xD800) << 10) | u32::from(lo - 0xDC00));
                                out.push(char::from_u32(cp).ok_or(())?);
                            } else if (0xDC00..=0xDFFF).contains(&u) {
                                return Err(());
                            } else {
                                out.push(char::from_u32(u32::from(u)).ok_or(())?);
                            }
                        }
                        _ => return Err(()),
                    }
                } else {
                    let ch = self.s[self.i..].chars().next().ok_or(())?;
                    out.push(ch);
                    self.i += ch.len_utf8();
                }
            }
            Err(())
        }
        fn val(&mut self, depth: usize) -> Result<RefJsonVal, ()> {
            if depth > 32 {
                return Err(());
            }
            self.ws();
            match self.b.get(self.i).copied() {
                Some(b'"') => Ok(RefJsonVal::Str(self.string()?)),
                Some(b't') if self.b[self.i..].starts_with(b"true") => {
                    self.i += 4;
                    Ok(RefJsonVal::Bool(true))
                }
                Some(b'f') if self.b[self.i..].starts_with(b"false") => {
                    self.i += 5;
                    Ok(RefJsonVal::Bool(false))
                }
                Some(b'n') if self.b[self.i..].starts_with(b"null") => {
                    self.i += 4;
                    Ok(RefJsonVal::Null)
                }
                Some(b'[') => {
                    self.i += 1;
                    self.ws();
                    if self.b.get(self.i) == Some(&b']') {
                        self.i += 1;
                        return Ok(RefJsonVal::Arr);
                    }
                    loop {
                        let _ = self.val(depth + 1)?;
                        self.ws();
                        match self.b.get(self.i) {
                            Some(b',') => self.i += 1,
                            Some(b']') => {
                                self.i += 1;
                                return Ok(RefJsonVal::Arr);
                            }
                            _ => return Err(()),
                        }
                    }
                }
                Some(b'{') => {
                    self.i += 1;
                    self.ws();
                    let mut m = BTreeMap::new();
                    if self.b.get(self.i) == Some(&b'}') {
                        self.i += 1;
                        return Ok(RefJsonVal::Obj(m));
                    }
                    loop {
                        self.ws();
                        let k = self.string()?;
                        self.ws();
                        if self.b.get(self.i) != Some(&b':') {
                            return Err(());
                        }
                        self.i += 1;
                        let v = self.val(depth + 1)?;
                        m.insert(k, v);
                        self.ws();
                        match self.b.get(self.i) {
                            Some(b',') => self.i += 1,
                            Some(b'}') => {
                                self.i += 1;
                                return Ok(RefJsonVal::Obj(m));
                            }
                            _ => return Err(()),
                        }
                    }
                }
                Some(b'-' | b'0'..=b'9') => {
                    let st = self.i;
                    let neg = self.b.get(self.i) == Some(&b'-');
                    if neg {
                        self.i += 1;
                    }
                    match self.b.get(self.i) {
                        Some(b'0') => {
                            self.i += 1;
                            if matches!(self.b.get(self.i), Some(b'0'..=b'9')) {
                                return Err(());
                            }
                        }
                        Some(b'1'..=b'9') => {
                            while matches!(self.b.get(self.i), Some(b'0'..=b'9')) {
                                self.i += 1;
                            }
                        }
                        _ => return Err(()),
                    }
                    let mut flt = false;
                    if self.b.get(self.i) == Some(&b'.') {
                        flt = true;
                        self.i += 1;
                        if !matches!(self.b.get(self.i), Some(b'0'..=b'9')) {
                            return Err(());
                        }
                        while matches!(self.b.get(self.i), Some(b'0'..=b'9')) {
                            self.i += 1;
                        }
                    }
                    if matches!(self.b.get(self.i), Some(b'e' | b'E')) {
                        flt = true;
                        self.i += 1;
                        if matches!(self.b.get(self.i), Some(b'+' | b'-')) {
                            self.i += 1;
                        }
                        if !matches!(self.b.get(self.i), Some(b'0'..=b'9')) {
                            return Err(());
                        }
                        while matches!(self.b.get(self.i), Some(b'0'..=b'9')) {
                            self.i += 1;
                        }
                    }
                    let raw = &self.s[st..self.i];
                    if !neg
                        && !flt
                        && let Ok(u) = raw.parse::<u64>()
                    {
                        return Ok(RefJsonVal::U64(u));
                    }
                    let f = raw.parse::<f64>().map_err(|_| ())?;
                    if !f.is_finite() {
                        return Err(());
                    }
                    Ok(RefJsonVal::F64(f))
                }
                _ => Err(()),
            }
        }
    }
    let mut p = P {
        s: src,
        b: src.as_bytes(),
        i: 0,
    };
    let v = p.val(0)?;
    p.ws();
    if p.i == p.b.len() { Ok(v) } else { Err(()) }
}

struct SampleErr<'a>(&'a str);

impl fmt::Display for SampleErr<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.0)
    }
}

impl fmt::Debug for SampleErr<'_> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "Err({:?})", self.0)
    }
}

#[test]
fn parity_net_client_ooo_and_mss() {
    // Normal reverse-order, overlapping, duplicate, and wraparound bursts.
    let events_normal: &[(u32, &[u8])] = &[
        (1008, b"WORLD"),
        (1004, b"1234"),
        (1008, b"WORLD"), // duplicate OOO
        (1000, b"HEAD"),  // fills gap -> drains 1004 + 1008
        (1011, b"LD!!"),  // partial overlap with peer_seq=1013
        (1015, b"TAIL"),
        (1010, b"RLD"), // fully behind peer_seq -> pure ACK
    ];
    let r1 = ref_tcp_ooo_run(1000, 512 * 1024, events_normal, 0);
    let o1 = opt_tcp_ooo_run(1000, 512 * 1024, events_normal, 0);
    assert_eq!(r1, o1);
    assert_eq!(o1.1, b"HEAD1234WORLD!!TAIL");

    // Sequence wraparound across u32::MAX.
    let wrap_events: &[(u32, &[u8])] = &[
        (2, b"AFTER"),
        (u32::MAX - 1, b"WRAP"), // bytes at FFFE, FFFF, 0000, 0001 -> next is 2
        (u32::MAX - 3, b"GO"),   // fills FFFC, FFFD -> drains FFFE + 2
        (5, b"ER_END"),          // overlaps bytes 5..7
    ];
    let r2 = ref_tcp_ooo_run(u32::MAX - 3, 64 * 1024, wrap_events, 3);
    let o2 = opt_tcp_ooo_run(u32::MAX - 3, 64 * 1024, wrap_events, 3);
    assert_eq!(r2, o2);
    assert_eq!(o2.1, b"GOWRAPAFTER_END");

    // Streaming compaction across > 32 KiB with incremental reads.
    let chunk = [0x5Au8; 1024];
    let mut seq = 10_000u32;
    let mut stream_events = Vec::new();
    for i in 0..48u32 {
        let s = seq.wrapping_add(i * 1024);
        stream_events.push((s, &chunk[..]));
    }
    let r3 = ref_tcp_ooo_run(seq, 512 * 1024, &stream_events, 768);
    let o3 = opt_tcp_ooo_run(seq, 512 * 1024, &stream_events, 768);
    assert_eq!(r3, o3);
    assert_eq!(o3.1.len(), 48 * 1024);

    // Arena compaction stress: insert > 2*TCP_OOO_MAX_WINDOW total bytes across partial drains.
    let mut q = TcpOooQueue::new();
    let mut rx = Vec::new();
    let mut rx_pos = 0usize;
    seq = 1_000;
    let payload = [0xABu8; 4096];
    for round in 0..80u32 {
        let base = seq;
        // Keep one forward segment pinned while draining another to exercise arena compaction.
        assert!(q.insert(base + 4096, base, &payload, 0, 512 * 1024));
        assert!(q.insert(base + 8192, base, &payload, 0, 512 * 1024));
        let _ = push_rx_bounded(&mut rx, &mut rx_pos, &payload, 512 * 1024);
        seq = base + 4096;
        let drained = q.drain_into(&mut seq, &mut rx, &mut rx_pos, 512 * 1024);
        assert_eq!(drained, 8192);
        assert_eq!(seq, base + 12_288);
        assert!(q.is_empty());
        rx.clear();
        rx_pos = 0;
        let _ = round;
    }

    // TCP MSS option parsing parity.
    let mut syn_ack = [0u8; 28];
    syn_ack[12] = 7 << 4; // 28-byte header
    syn_ack[20] = 1; // NOP
    syn_ack[21] = 2; // MSS kind
    syn_ack[22] = 4; // MSS len
    syn_ack[23..25].copy_from_slice(&1380u16.to_be_bytes());
    syn_ack[25] = 0; // EOL
    assert_eq!(parse_tcp_mss_opt(&syn_ack, 1460), 1380);
    syn_ack[23..25].copy_from_slice(&200u16.to_be_bytes());
    assert_eq!(parse_tcp_mss_opt(&syn_ack, 1460), 536);
    syn_ack[23..25].copy_from_slice(&9000u16.to_be_bytes());
    assert_eq!(parse_tcp_mss_opt(&syn_ack, 1460), 1460);
}

#[test]
fn parity_xapian_ranking_and_term_arena() {
    // 1. Term arena sorting rarest-first.
    let mut arena = XapianTermArena::with_capacity(4);
    arena.push(b"linux", 50_000, b"tag_linux");
    arena.push(b"nvme", 120, b"tag_nvme");
    arena.push(b"kernel", 4_200, b"tag_kernel");
    arena.sort_by_tf();
    assert_eq!(arena.entry(0), Some((&b"nvme"[..], 120, &b"tag_nvme"[..])));
    assert_eq!(
        arena.entry(1),
        Some((&b"kernel"[..], 4_200, &b"tag_kernel"[..]))
    );
    assert_eq!(
        arena.entry(2),
        Some((&b"linux"[..], 50_000, &b"tag_linux"[..]))
    );

    // 2. Multi-term dense + sparse + duplicate + out-of-order postings parity vs BTreeMap.
    let mut t0 = Vec::new();
    let mut t1 = Vec::new();
    let mut t2 = Vec::new();
    for i in 1..=2000u32 {
        t0.push((i * 3, ((i * 7) % 19 + 1) as u16));
        if i % 2 == 0 {
            t1.push((i * 3, ((i * 5) % 11 + 1) as u16));
        }
        if i % 5 == 0 {
            t2.push((i * 3, ((i * 13) % 7 + 1) as u16));
        }
    }
    // Disjoint term triggers sparse fallback (< 256 insert path).
    let t3: Vec<(u32, u16)> = (1..=350u32)
        .map(|i| (i * 3 + 1, (i % 9 + 1) as u16))
        .collect();

    let idfs = [4.25_f32, 2.75_f32, 3.125_f32, 1.5_f32];
    let terms_dense: &[(&[(u32, u16)], f32)] = &[(&t0, idfs[0]), (&t1, idfs[1]), (&t2, idfs[2])];
    let expected_dense = ref_xapian_rank(terms_dense, 12, 72);
    let mut tbl = XapianScoreTable::with_capacity(2048);
    tbl.seed_term(&t0, idfs[0]);
    tbl.accumulate_term(&t1, idfs[1], 12);
    tbl.accumulate_term(&t2, idfs[2], 12);
    assert_eq!(tbl.rank_top_k(72), expected_dense.as_slice());

    // Sparse fallback (no intersection with t3 + small seed < limit*2).
    let small_seed = [(10u32, 2u16), (20, 4), (30, 1)];
    let terms_sparse: &[(&[(u32, u16)], f32)] = &[(&small_seed, idfs[0]), (&t3, idfs[3])];
    let expected_sparse = ref_xapian_rank(terms_sparse, 10, 60);
    tbl.seed_term(&small_seed, idfs[0]);
    tbl.accumulate_term(&t3, idfs[3], 10);
    assert_eq!(tbl.rank_top_k(60), expected_sparse.as_slice());

    // Out-of-order & duplicate docids in both seed and sparse fallback (first-wins on sparse).
    let messy0 = [(50u32, 3u16), (10, 5), (50, 9), (30, 1), (10, 2)];
    let messy1 = [(99u32, 7u16), (10, 4), (99, 1), (30, 2), (77, 8), (77, 3)];
    let terms_messy: &[(&[(u32, u16)], f32)] = &[(&messy0, 2.5), (&messy1, 1.75)];
    let expected_messy = ref_xapian_rank(terms_messy, 10, 24);
    tbl.seed_term(&messy0, 2.5);
    tbl.accumulate_term(&messy1, 1.75, 10);
    assert_eq!(tbl.rank_top_k(24), expected_messy.as_slice());

    // Path score adjustments.
    assert_eq!(
        adjust_xapian_path_score(2, 12.5, "C/users/alice", false),
        212.5 - 80.0
    );
    assert_eq!(
        adjust_xapian_path_score(2, 12.5, "C/users/alice", true),
        212.5
    );
    assert_eq!(
        adjust_xapian_path_score(1, 5.0, "C/questions/42", false),
        120.0
    );
    assert_eq!(
        adjust_xapian_path_score(1, 5.0, "A/question/rust", false),
        120.0
    );
}

#[test]
fn parity_json_parsers_errors_and_all_formatters() {
    let mut scratch = String::with_capacity(128);

    // 1. Tray invoke JSON parser parity vs DOM parser.
    let tray_cases = [
        r#"{"tray_id":7,"primary":true}"#,
        r#"{"tray_id":42,"action_id":"path:0.2.1","extra":[1,{"k":"v"},null]}"#,
        r#"{"tray_id":5,"action_id":"escaped\n\"quote\"\\u\u0041\uD83D\uDE00"}"#,
        r#"{"tray\u005fid":9,"primary":false,"primary":true,"action_id":"a","action_id":"b"}"#,
        r#"{"tray_id":0,"primary":"yes","action_id":123}"#,
        r#"{"tray_id":-1,"action_id":"x"}"#,
        r#"{"tray_id":1.5,"action_id":"x"}"#,
        r#"[]"#,
        r#"null"#,
        r#"12345"#,
    ];
    for body in tray_cases {
        let dom = ref_parse_json_dom(body).expect("valid JSON");
        let parsed = parse_tray_invoke_json(body, &mut scratch).expect("fast parse");
        assert_eq!(
            parsed.tray_id,
            dom.get("tray_id").and_then(RefJsonVal::as_u64),
            "tray_id mismatch on {body}"
        );
        assert_eq!(
            parsed.primary,
            dom.get("primary")
                .and_then(RefJsonVal::as_bool)
                .unwrap_or(false),
            "primary mismatch on {body}"
        );
        assert_eq!(
            parsed.action_id.resolve(&scratch),
            dom.get("action_id")
                .and_then(RefJsonVal::as_str)
                .unwrap_or(""),
            "action_id mismatch on {body}"
        );
    }

    // 2. VR spatial lift & dock JSON parser parity vs DOM parser.
    let lift_cases = [
        r#"{"window_id":12,"host_key":"cranos-local","title":"Terminal","container_key":"arch","width":1920,"height":1080,"curvature_rad":0.35}"#,
        r#"{"window_id":99,"title":"Line1\n\"Line2\" \u00e9","curvature_rad":-0.25,"nested":{"a":[1,2,3]}}"#,
        r#"{"window_id":1,"window_id":2,"title":"first","title":"second","width":100,"width":"bad"}"#,
        r#"{"window_id":4294967296,"curvature_rad":1e-2}"#,
        r#"true"#,
    ];
    for body in lift_cases {
        let dom = ref_parse_json_dom(body).expect("valid JSON");
        let req = parse_spatial_lift_json(body, &mut scratch).expect("fast lift");
        assert_eq!(
            req.window_id,
            dom.get("window_id").and_then(RefJsonVal::as_u64)
        );
        assert_eq!(
            req.host_key.map(|s| s.resolve(&scratch)),
            dom.get("host_key").and_then(RefJsonVal::as_str)
        );
        assert_eq!(
            req.title.map(|s| s.resolve(&scratch)),
            dom.get("title").and_then(RefJsonVal::as_str)
        );
        assert_eq!(
            req.container_key.map(|s| s.resolve(&scratch)),
            dom.get("container_key").and_then(RefJsonVal::as_str)
        );
        assert_eq!(req.width, dom.get("width").and_then(RefJsonVal::as_u64));
        assert_eq!(req.height, dom.get("height").and_then(RefJsonVal::as_u64));
        assert_eq!(
            req.curvature_rad,
            dom.get("curvature_rad").and_then(RefJsonVal::as_f64)
        );
    }

    let dock_cases = [
        r#"{"panel_id":5}"#,
        r#"{"window_id":19,"host_key":"remote\\host"}"#,
        r#"{"panel_id":0,"window_id":7,"host_key":"cranos-local"}"#,
        r#"{}"#,
    ];
    for body in dock_cases {
        let dom = ref_parse_json_dom(body).expect("valid JSON");
        let req = parse_spatial_dock_json(body, &mut scratch).expect("fast dock");
        assert_eq!(
            req.panel_id,
            dom.get("panel_id").and_then(RefJsonVal::as_u64)
        );
        assert_eq!(
            req.window_id,
            dom.get("window_id").and_then(RefJsonVal::as_u64)
        );
        assert_eq!(
            req.host_key.map(|s| s.resolve(&scratch)),
            dom.get("host_key").and_then(RefJsonVal::as_str)
        );
    }

    // 3. Error JSON & Display/Debug streaming formatters parity.
    let mut out = String::with_capacity(256);
    let nasty = "bad \"quote\" \\ path\n\r\t\x00\x08\x0C\x1F utf8:\u{201c}hi\u{201d}";
    let err = SampleErr(nasty);

    let mut exp_loose = String::from("{\"ok\":false,\"error\":\"");
    push_json_escape_loose(&mut exp_loose, &format!("{err}"));
    exp_loose.push_str("\"}\n");
    write_json_error_display_loose_into(&mut out, &err);
    assert_eq!(out, exp_loose);

    let mut exp_strict = String::from("{\"ok\":false,\"error\":\"");
    push_json_escape_strict(&mut exp_strict, &format!("{err}"));
    exp_strict.push_str("\"}\n");
    write_json_error_display_strict_into(&mut out, &err);
    assert_eq!(out, exp_strict);

    let mut exp_dbg = String::from("{\"ok\":false,\"error\":\"");
    push_json_escape_strict(&mut exp_dbg, &format!("{err:?}"));
    exp_dbg.push_str("\"}\n");
    write_json_error_debug_strict_into(&mut out, &err);
    assert_eq!(out, exp_dbg);

    write_prefixed_display_into(&mut out, "bitmap build failed: ", &err);
    assert_eq!(out, format!("bitmap build failed: {err}"));

    write_prefixed_str_into(
        &mut out,
        "capture image unavailable: ",
        "cranos://capture/7",
    );
    assert_eq!(out, "capture image unavailable: cranos://capture/7");

    write_window_fallback_title_into(&mut out, 4096);
    assert_eq!(out, "Window 4096");

    // 4. Tasks & Launcher formatters parity.
    write_task_removed_into(&mut out, "gpu-temp");
    assert_eq!(out, "removed gpu-temp");

    write_task_published_action_into(&mut out, 42, "cpu_watch");
    assert_eq!(out, "published action_id=42 key=cpu_watch");

    write_task_invoke_action_into(
        &mut out,
        TaskInvokeSummary {
            action_id: 9,
            task: "gpu",
            instance: 17,
            reused_sampler: true,
            visible: false,
        },
    );
    assert_eq!(
        out,
        "action_id=9 task=gpu instance=17 reused_sampler=true visible=false"
    );

    write_task_toggle_tag_into(&mut out, 99);
    assert_eq!(out, "task:99");

    write_task_window_detail_into(&mut out, "gpu_c", 15);
    assert_eq!(out, "gpu_c, mean of 15");

    for (kind, expected) in [
        (
            LauncherCommandKind::Web,
            "Search the web for \u{201c}rust os\u{201d}",
        ),
        (
            LauncherCommandKind::Files,
            "Search files for \u{201c}rust os\u{201d}",
        ),
        (LauncherCommandKind::Chat, "Ask \u{201c}rust os\u{201d}"),
    ] {
        write_launcher_command_label_into(&mut out, kind, "rust os");
        assert_eq!(out, expected);
    }

    // 5. Shortcut hint parity across all 16 modifier combinations.
    for mask in 0u8..16 {
        let (c, a, s, m) = (
            (mask & 1) != 0,
            (mask & 2) != 0,
            (mask & 4) != 0,
            (mask & 8) != 0,
        );
        let mut expected = String::new();
        if c {
            expected.push_str("Ctrl+");
        }
        if a {
            expected.push_str("Alt+");
        }
        if s {
            expected.push_str("Shift+");
        }
        if m {
            expected.push_str("Super+");
        }
        expected.push_str("printscreen");
        write_cranpose_shortcut_hint_into(&mut out, c, a, s, m, "printscreen");
        assert_eq!(out, expected);
    }
}

#[test]
fn parity_prepare_stack_sets_documents_clipboard_nvme() {
    // 1. Prepare candidate selection parity vs `cranos_runtime::prepare::order`.
    let make_note =
        |key: &str, version: u64, used: u32, refused: u32, installed: bool| ProgramNote {
            key: String::from(key),
            version,
            used,
            refused,
            installed,
            ..ProgramNote::default()
        };
    let notes = [
        make_note("alpha", 7, 0, 0, false),
        make_note("beta", 7, 12, 1, true),
        make_note("gamma", 7, 5, 0, true),
        make_note("delta", 7, 5, 0, true),
        make_note("eps", 6, 9, 1, false),
    ];
    let progs_owned = vec![
        (String::from("alpha"), 7),
        (String::from("beta"), 7),
        (String::from("gamma"), 7),
        (String::from("delta"), 7),
        (String::from("eps"), 7),
    ];
    for build in [0u32, 1, 2] {
        let expected = reference_prepare_order(&progs_owned, &notes, build)
            .first()
            .copied();
        let actual = select_first_prepare_candidate(
            progs_owned.iter().map(|(k, v)| (k.as_str(), *v)),
            &notes,
            build,
        );
        assert_eq!(actual, expected, "prepare parity failed for build={build}");
    }

    // 2. StackU64Set inline + dedup + overflow > 32.
    let mut set = StackU64Set::<8>::new();
    for id in [10, 20, 10, 30, 40, 50, 60, 70, 80, 90, 100, 90] {
        set.insert_unique(id);
    }
    assert_eq!(set.len(), 10);
    assert!(set.contains(100));
    assert!(!set.contains(999));
    let collected: Vec<u64> = set.iter().collect();
    assert_eq!(collected, vec![10, 20, 30, 40, 50, 60, 70, 80, 90, 100]);

    // 3. TrayActionPath stack parsing.
    assert_eq!(
        TrayActionPath::parse("path:0.2.15").map(|p| p.as_slice().to_vec()),
        Some(vec![0, 2, 15])
    );
    assert_eq!(
        TrayActionPath::parse("path:7").map(|p| p.as_slice().to_vec()),
        Some(vec![7])
    );

    // 4. Documents stack secret path + StackBindingQueue FIFO + overflow.
    let mut path_buf = [0u8; 64];
    assert_eq!(
        format_esp_secret_path_stack("DOCSEC.BIN", &mut path_buf),
        Some("/esp/EFI/cranos/DOCSEC.BIN")
    );
    assert_eq!(document_rpc_path_capacity("/home/user", "notes.txt"), 20);
    let mut bq = StackBindingQueue::<4>::new();
    for i in 1..=6u64 {
        bq.push(Binding {
            instance: i,
            surface: i * 10,
        });
    }
    assert_eq!(bq.len(), 6);
    let taken = bq.take_all();
    assert!(bq.is_empty());
    let surfaces: Vec<u64> = taken.iter().map(|b| b.surface).collect();
    assert_eq!(surfaces, vec![10, 20, 30, 40, 50, 60]);

    // 5. Clipboard status JSON iterator parity (0, 1, 16 stack boundary, and 24 spill).
    let mut history = ClipboardHistory::new();
    let _ = history.set_text(String::from("Editor"), 100, "hello cran");
    let labels: Vec<String> = (0..24).map(|i| format!("cont-{i}")).collect();
    let gates: Vec<ContainerClipboardGate> = (0..24)
        .map(|i| {
            ContainerClipboardGate::new(if i % 2 == 0 {
                ClipboardPolicy::Manual
            } else {
                ClipboardPolicy::Auto
            })
        })
        .collect();
    for count in [0usize, 1, 8, 16, 24] {
        let refs: Vec<(u64, &str, &ContainerClipboardGate)> = (0..count)
            .map(|i| ((i + 1) as u64, labels[i].as_str(), &gates[i]))
            .collect();
        let mut expected = String::with_capacity(4096);
        let mut s1 = String::with_capacity(96);
        write_clipboard_status_json_into(&mut expected, &mut s1, &history, &refs);

        let mut actual = String::with_capacity(4096);
        let mut s2 = String::with_capacity(96);
        write_clipboard_status_json_iter_into(&mut actual, &mut s2, &history, refs.iter().copied());
        assert_eq!(
            actual, expected,
            "clipboard JSON parity mismatch for count={count}"
        );
    }

    // 6. NVMe bulk PRP2, LBA/NLB, single-pass write slot selection, and CID lookup.
    assert_eq!(nvme_bulk_prp2(0x10000, 0x90000, 4096, 4096), 0);
    assert_eq!(nvme_bulk_prp2(0x10000, 0x90000, 8192, 4096), 0x11000);
    assert_eq!(nvme_bulk_prp2(0x10000, 0x90000, 12288, 4096), 0x90000);
    let high_at = (1u64 << 35) + 4096; // > 32 GiB -> non-zero lba_hi
    assert_eq!(
        nvme_bulk_lba_nlb(high_at, 512 * 1024, 512),
        Some((
            ((high_at / 512) as u32),
            ((high_at / 512) >> 32) as u32,
            1023
        ))
    );
    assert_eq!(nvme_bulk_select_write_slot(&[2, 2, 1, 2, 1], 4), Some(2));
    assert_eq!(nvme_bulk_select_write_slot(&[2, 2, 2, 2, 1], 4), None);
    assert_eq!(nvme_bulk_find_cid_index(&[11, 22, 33, 44], 33), Some(2));
    assert_eq!(nvme_bulk_find_cid_index(&[11, 22, 33, 44], 99), None);
}

#[test]
fn adversarial_probes_700_plus_fail_closed() {
    let mut probes = 0usize;
    let mut scratch = String::with_capacity(256);

    // 1. 280+ malformed / hostile JSON payloads across all 3 JSON parsers.
    let bad_json_base = [
        "",
        " ",
        "{",
        "}",
        "[",
        "]",
        "{\"tray_id\":}",
        "{\"tray_id\":1,}",
        "{\"tray_id\":01}",
        "{\"tray_id\":-01}",
        "{\"tray_id\":1.}",
        "{\"tray_id\":1e}",
        "{\"tray_id\":1e+}",
        "{\"tray_id\":1e309}",
        "{\"tray_id\":-1e309}",
        "{\"tray_id\":true1}",
        "{\"tray_id\":false0}",
        "{\"tray_id\":nullx}",
        "{\"tray_id\":1} trailing",
        "{\"action_id\":\"unterminated",
        "{\"action_id\":\"raw\nnewline\"}",
        "{\"action_id\":\"raw\x01ctrl\"}",
        "{\"action_id\":\"\\x41\"}",
        "{\"action_id\":\"\\u123\"}",
        "{\"action_id\":\"\\uGGGG\"}",
        "{\"action_id\":\"\\uD800\"}",
        "{\"action_id\":\"\\uD800abc\"}",
        "{\"action_id\":\"\\uD800\\u0041\"}",
        "{\"action_id\":\"\\uDC00\"}",
        "{123:456}",
        "{\"a\" 1}",
        "[1,2,]",
        "{\"a\":[1,2,}",
        "{\"a\":NaN}",
        "{\"a\":Infinity}",
        "{\"a\":undefined}",
    ];
    for body in bad_json_base {
        assert!(
            parse_tray_invoke_json(body, &mut scratch).is_err(),
            "tray accepted: {body:?}"
        );
        assert!(
            parse_spatial_lift_json(body, &mut scratch).is_err(),
            "lift accepted: {body:?}"
        );
        assert!(
            parse_spatial_dock_json(body, &mut scratch).is_err(),
            "dock accepted: {body:?}"
        );
        probes += 3;
    }
    // Deep nesting bomb (> MAX_JSON_DEPTH = 32) + long escaped key (> 64 bytes).
    for depth in [33usize, 40, 64, 128] {
        let mut nested = String::with_capacity(depth * 2 + 16);
        nested.push_str("{\"x\":");
        for _ in 0..depth {
            nested.push('[');
        }
        nested.push('1');
        for _ in 0..depth {
            nested.push(']');
        }
        nested.push('}');
        assert!(parse_tray_invoke_json(&nested, &mut scratch).is_err());
        assert!(parse_spatial_lift_json(&nested, &mut scratch).is_err());
        assert!(parse_spatial_dock_json(&nested, &mut scratch).is_err());
        probes += 3;
    }
    for ctrl in 0u8..0x20 {
        let mut s = String::from("{\"action_id\":\"a");
        s.push(ctrl as char);
        s.push_str("b\"}");
        assert!(parse_tray_invoke_json(&s, &mut scratch).is_err());
        assert!(parse_spatial_lift_json(&s, &mut scratch).is_err());
        assert!(parse_spatial_dock_json(&s, &mut scratch).is_err());
        probes += 3;
    }
    // Overlong escaped key (> 64 bytes) is valid JSON and must not panic or mis-match.
    let mut long_escaped_key = String::from("{\"\\u0061");
    for _ in 0..80 {
        long_escaped_key.push('z');
    }
    long_escaped_key.push_str("\":123,\"tray_id\":5}");
    let parsed_long = parse_tray_invoke_json(&long_escaped_key, &mut scratch).expect("valid");
    assert_eq!(parsed_long.tray_id, Some(5));
    probes += 1;

    // 2. 160+ adversarial TCP header + OOO queue probes.
    for len in 0..=40usize {
        let mut hdr = vec![0xFFu8; len];
        if len > 12 {
            hdr[12] = ((len / 4).min(15) as u8) << 4;
        }
        let mss = parse_tcp_mss_opt(&hdr, 1460);
        assert!((536..=1460).contains(&mss));
        probes += 1;
    }
    // Zero-length TCP option loop guard (ol == 0 or ol == 1 must terminate immediately!).
    for opt_kind in 2u8..=16 {
        for opt_len in [0u8, 1, 255] {
            let mut hdr = [0u8; 28];
            hdr[12] = 7 << 4;
            hdr[20] = opt_kind;
            hdr[21] = opt_len;
            assert_eq!(parse_tcp_mss_opt(&hdr, 1460), 1460);
            probes += 1;
        }
    }
    // OOO queue boundary & flood rejections.
    let mut q = TcpOooQueue::new();
    assert!(!q.insert(100, 100, b"hi", 0, 65536)); // diff == 0 rejected
    assert!(!q.insert(99, 100, b"hi", 0, 65536)); // diff < 0 rejected
    assert!(!q.insert(101, 100, b"", 0, 65536)); // empty rejected
    assert!(!q.insert(100 + TCP_OOO_MAX_WINDOW as u32, 100, b"x", 0, 512 * 1024));
    assert!(!q.insert(110, 100, b"0123456789", 65530, 65536)); // rx cap
    probes += 5;
    for i in 0..(TCP_OOO_MAX_SEGS + 20) {
        let seq = 1000u32.wrapping_add((i as u32 + 1) * 16);
        let ok = q.insert(seq, 1000, b"01234567", 0, 512 * 1024);
        assert_eq!(ok, i < TCP_OOO_MAX_SEGS);
        probes += 1;
    }
    assert_eq!(q.len(), TCP_OOO_MAX_SEGS);

    // 3. 120+ adversarial Xapian probes.
    let mut xtbl = XapianScoreTable::with_capacity(64);
    xtbl.seed_term(&[], 1.0);
    assert!(xtbl.rank_top_k(10).is_empty());
    xtbl.seed_term(&[(u32::MAX, u16::MAX), (0, 0), (u32::MAX, 1)], 0.0);
    xtbl.accumulate_term(&[], 2.0, 0);
    xtbl.accumulate_term(&[(0, u16::MAX), (u32::MAX, 0)], f32::INFINITY, usize::MAX);
    assert!(xtbl.rank_top_k(0).is_empty());
    assert_eq!(xtbl.rank_top_k(usize::MAX).len(), 2);
    probes += 6;
    for k in 0..115u32 {
        let rev = [(k + 5, 2u16), (k + 1, 3), (k + 5, 1), (k, 0)];
        xtbl.seed_term(&rev, 1.25);
        xtbl.accumulate_term(&rev, 0.75, (k as usize) % 4);
        let top = xtbl.rank_top_k(((k as usize) % 8) + 1);
        assert!(!top.is_empty());
        probes += 1;
    }

    // 4. 200+ adversarial TrayActionPath, ESP secret path, NVMe bulk, and JsonStrSlice probes.
    let bad_paths = [
        "",
        "path:",
        "path:.",
        "path:0.",
        "path:.0",
        "path:0..1",
        "path:-1",
        "path:abc",
        "other:0.1",
        "path:999999999999999999999999999999",
    ];
    for p in bad_paths {
        assert!(TrayActionPath::parse(p).is_none(), "accepted bad path {p}");
        probes += 1;
    }
    let mut too_deep = String::from("path:0");
    for _ in 0..MAX_TRAY_PATH_SEGMENTS {
        too_deep.push_str(".1");
    }
    assert!(TrayActionPath::parse(&too_deep).is_none());
    probes += 1;

    let mut path_buf = [0u8; 64];
    for name_len in 49..=120usize {
        let long_name = "X".repeat(name_len);
        assert!(format_esp_secret_path_stack(&long_name, &mut path_buf).is_none());
        probes += 1;
    }

    // Out-of-bounds JsonStrSlice::Escaped fails closed to "".
    let bad_slice = JsonStrSlice::Escaped {
        start: 99,
        end: 200,
    };
    assert_eq!(bad_slice.resolve("short"), "");
    probes += 1;

    // NVMe bulk adversarial checks (zero sector, misaligned, >65536 blocks, zero max_used).
    assert_eq!(nvme_bulk_prp2(0, 0, 0, 4096), 0);
    assert_eq!(nvme_bulk_prp2(0, 0, 4096, 0), 0);
    assert_eq!(nvme_bulk_lba_nlb(0, 512, 0), None);
    assert_eq!(nvme_bulk_lba_nlb(0, 0, 512), None);
    assert_eq!(nvme_bulk_lba_nlb(1, 512, 512), None);
    assert_eq!(nvme_bulk_lba_nlb(512, 513, 512), None);
    assert_eq!(nvme_bulk_lba_nlb(0, 65537 * 512, 512), None);
    assert_eq!(nvme_bulk_select_write_slot(&[], 8), None);
    assert_eq!(nvme_bulk_select_write_slot(&[1, 1], 0), Some(0));
    assert_eq!(nvme_bulk_select_write_slot(&[2, 1], 1), None);
    assert_eq!(nvme_bulk_find_cid_index(&[], 0), None);
    probes += 11;

    for i in 1..=120usize {
        assert_eq!(nvme_bulk_lba_nlb(i as u64, 512, 512), None);
        probes += 1;
    }

    // 5. Additional fail-closed probes for prepare, StackU64Set, StackBindingQueue & error writers.
    let mut err_buf = String::with_capacity(64);
    for ctrl in 0u8..0x20 {
        let mut raw = String::from("e");
        raw.push(ctrl as char);
        let e = SampleErr(&raw);
        write_json_error_display_loose_into(&mut err_buf, &e);
        assert!(err_buf.starts_with("{\"ok\":false,\"error\":\"") && err_buf.ends_with("\"}\n"));
        write_json_error_display_strict_into(&mut err_buf, &e);
        assert!(err_buf.starts_with("{\"ok\":false,\"error\":\"") && err_buf.ends_with("\"}\n"));
        probes += 2;
    }
    assert_eq!(
        select_first_prepare_candidate(core::iter::empty::<(&str, u64)>(), &[], u32::MAX),
        None
    );
    probes += 1;

    assert!(probes >= 700, "expected >= 700 probes, ran {probes}");
}

#[test]
fn steady_state_zero_alloc_canary_all_12_domains() {
    // Pre-warm reusable scratch buffers across all 12 domains.
    let mut out = String::with_capacity(512);
    let mut json_scratch = String::with_capacity(128);
    let mut clip_out = String::with_capacity(2048);
    let mut clip_preview = String::with_capacity(96);

    let mut tcp_ooo = TcpOooQueue::new();
    let mut tcp_rx = Vec::with_capacity(32 * 1024);
    let mut tcp_rx_pos = 0usize;
    // Warm OOO arena once.
    let seg_a = [0x11u8; 512];
    let seg_b = [0x22u8; 512];
    let seg_c = [0x33u8; 512];
    assert!(tcp_ooo.insert(1512, 1000, &seg_b, 0, 512 * 1024));
    assert!(tcp_ooo.insert(2024, 1000, &seg_c, 0, 512 * 1024));
    let mut warm_seq = 1512u32;
    let _ = tcp_ooo.drain_into(&mut warm_seq, &mut tcp_rx, &mut tcp_rx_pos, 512 * 1024);
    tcp_rx.clear();
    tcp_rx_pos = 0;

    let mut xarena = XapianTermArena::with_capacity(4);
    let mut xtable = XapianScoreTable::with_capacity(256);
    let posts_a: Vec<(u32, u16)> = (1..=64u32).map(|i| (i * 2, (i % 5 + 1) as u16)).collect();
    let posts_b: Vec<(u32, u16)> = (1..=64u32).map(|i| (i * 2 + 1, 2)).collect();
    xarena.push(b"kernel", 100, b"first_tag_payload_bytes");
    xarena.push(b"cranos", 50, b"second_tag_payload_bytes");
    xarena.clear();
    xtable.seed_term(&posts_a, 2.5);
    xtable.accumulate_term(&posts_b, 1.5, 8);
    xtable.clear();

    let notes = [
        ProgramNote {
            key: String::from("term"),
            version: 7,
            used: 3,
            installed: true,
            ..ProgramNote::default()
        },
        ProgramNote {
            key: String::from("web"),
            version: 7,
            used: 9,
            installed: true,
            ..ProgramNote::default()
        },
    ];
    let candidates = [("term", 7u64), ("web", 7u64)];

    let mut history = ClipboardHistory::new();
    let _ = history.set_text(String::from("Terminal"), 10, "copied snippet");
    let gate_m = ContainerClipboardGate::new(ClipboardPolicy::Manual);
    let gate_a = ContainerClipboardGate::new(ClipboardPolicy::Auto);
    let clip_items = [(1u64, "arch", &gate_m), (2u64, "steam", &gate_a)];

    let mut stack_set = StackU64Set::<32>::new();
    let mut binding_q = StackBindingQueue::<16>::new();
    let mut esp_buf = [0u8; 64];
    let err = SampleErr("bad \"payload\"\nline2");
    let counts = [2usize, 2, 1, 2, 1, 1, 2, 1];
    let cids = [10u16, 20, 30, 40, 50, 60];
    let mut syn_hdr = [0u8; 24];
    syn_hdr[12] = 6 << 4;
    syn_hdr[20..24].copy_from_slice(&[2, 4, 0x05, 0x78]);

    let (checksum, allocs) = measure_allocs(|| {
        let mut acc = 0x1234_5678_9ABC_DEF0u64;
        for iter in 0..1_500u64 {
            // 1. net/client: TCP OOO insert + drain + MSS parse
            let mut pseq = 1000u32;
            tcp_rx.clear();
            tcp_rx_pos = 0;
            let _ = tcp_ooo.insert(1512, pseq, &seg_b, 0, 512 * 1024);
            let _ = tcp_ooo.insert(2024, pseq, &seg_c, 0, 512 * 1024);
            let _ = push_rx_bounded(&mut tcp_rx, &mut tcp_rx_pos, &seg_a, 512 * 1024);
            pseq = 1512;
            let drained = tcp_ooo.drain_into(&mut pseq, &mut tcp_rx, &mut tcp_rx_pos, 512 * 1024);
            acc = mix64(
                acc,
                (drained as u64) ^ (parse_tcp_mss_opt(&syn_hdr, 1460) as u64),
            );

            // 2. tasks formatters
            write_task_removed_into(&mut out, "gpu-mon");
            acc = hash_bytes(acc, out.as_bytes());
            write_task_published_action_into(&mut out, iter, "gpu");
            acc = hash_bytes(acc, out.as_bytes());
            write_task_invoke_action_into(
                &mut out,
                TaskInvokeSummary {
                    action_id: iter,
                    task: "gpu",
                    instance: 3,
                    reused_sampler: true,
                    visible: false,
                },
            );
            acc = hash_bytes(acc, out.as_bytes());
            write_task_toggle_tag_into(&mut out, iter);
            acc = hash_bytes(acc, out.as_bytes());
            write_task_window_detail_into(&mut out, "gpu_c", 10);
            acc = hash_bytes(acc, out.as_bytes());

            // 3. xapian arena + score table + top-K
            xarena.clear();
            xarena.push(b"kernel", 100, b"first_tag_payload");
            xarena.push(b"cranos", 50, b"second_tag_payload");
            xarena.sort_by_tf();
            xtable.seed_term(&posts_a, 2.5);
            xtable.accumulate_term(&posts_b, 1.5, 8);
            let top = xtable.rank_top_k(16);
            acc = mix64(
                acc,
                u64::from(top[0].0)
                    ^ u64::from(
                        adjust_xapian_path_score(top[0].1, top[0].2, "C/questions/1", false)
                            .to_bits(),
                    ),
            );

            // 4. vr_spatial_workspace JSON + loose error + fallback title
            let lift = parse_spatial_lift_json(
                r#"{"window_id":7,"host_key":"cranos-local","title":"Files","width":1280,"height":720,"curvature_rad":0.2}"#,
                &mut json_scratch,
            )
            .unwrap();
            let dock = parse_spatial_dock_json(r#"{"panel_id":4}"#, &mut json_scratch).unwrap();
            write_window_fallback_title_into(&mut out, lift.window_id.unwrap_or(0) as u32);
            acc = hash_bytes(acc, out.as_bytes());
            write_json_error_display_loose_into(&mut out, &err);
            acc = mix64(hash_bytes(acc, out.as_bytes()), dock.panel_id.unwrap_or(0));

            // 5. prepare candidate selection
            let pick = select_first_prepare_candidate(candidates.iter().copied(), &notes, 1);
            acc = mix64(acc, pick.unwrap_or(99) as u64);

            // 6. launcher command label
            write_launcher_command_label_into(&mut out, LauncherCommandKind::Web, "cranos");
            acc = hash_bytes(acc, out.as_bytes());

            // 7. cranpose_services_host error formatters
            write_prefixed_display_into(&mut out, "bitmap build failed: ", &err);
            acc = hash_bytes(acc, out.as_bytes());
            write_prefixed_str_into(
                &mut out,
                "capture image unavailable: ",
                "cranos://capture/1",
            );
            acc = hash_bytes(acc, out.as_bytes());

            // 8. usb_serial stack set + debug JSON error
            stack_set.clear();
            stack_set.insert_unique(10 + (iter & 7));
            stack_set.insert_unique(20);
            stack_set.insert_unique(10 + (iter & 7));
            write_json_error_debug_strict_into(&mut out, &err);
            acc = mix64(hash_bytes(acc, out.as_bytes()), stack_set.len() as u64);

            // 9. documents secret stack path + binding queue
            let sec = format_esp_secret_path_stack("DOCSEC.BIN", &mut esp_buf).unwrap();
            binding_q.push(Binding {
                instance: 1,
                surface: iter,
            });
            let drained_b = binding_q.take_all();
            acc = mix64(
                hash_bytes(acc, sec.as_bytes()),
                (drained_b.len() + document_rpc_path_capacity("/docs", "a.txt")) as u64,
            );

            // 10. system_tray JSON + path parse + shortcut hint + strict display error
            let tray = parse_tray_invoke_json(
                r#"{"tray_id":3,"action_id":"path:0.1.2"}"#,
                &mut json_scratch,
            )
            .unwrap();
            let path = TrayActionPath::parse(tray.action_id.resolve(&json_scratch)).unwrap();
            write_cranpose_shortcut_hint_into(&mut out, true, false, true, false, "k");
            acc = mix64(
                hash_bytes(acc, out.as_bytes()),
                path.as_slice().len() as u64,
            );
            write_json_error_display_strict_into(&mut out, &err);
            acc = hash_bytes(acc, out.as_bytes());

            // 11. clipboard status JSON iterator
            write_clipboard_status_json_iter_into(
                &mut clip_out,
                &mut clip_preview,
                &history,
                clip_items.iter().copied(),
            );
            acc = hash_bytes(acc, clip_out.as_bytes());

            // 12. nvme/bulk planning
            let prp2 = nvme_bulk_prp2(0x10000, 0x90000, 12288, 4096);
            let lba = nvme_bulk_lba_nlb(4096 * (iter + 1), 8192, 512).unwrap();
            let slot = nvme_bulk_select_write_slot(&counts, 6).unwrap();
            let cidx = nvme_bulk_find_cid_index(&cids, 40).unwrap();
            acc = mix64(acc, prp2 ^ u64::from(lba.0) ^ (slot as u64) ^ (cidx as u64));
        }
        acc
    });

    assert_ne!(checksum, 0);
    assert_eq!(
        allocs,
        (0, 0, 0),
        "expected (0, 0, 0) steady-state allocations across 18,000+ ops (12 domains), got {allocs:?}"
    );
}

#[test]
fn paired_abab_benchmarks_all_12_domains() {
    fn run_abab(
        name: &str,
        mut run_a: impl FnMut() -> (u64, AllocStats),
        mut run_b: impl FnMut() -> (u64, AllocStats),
    ) {
        let t0 = Instant::now();
        let (sa1, aa1) = run_a();
        let da1 = t0.elapsed().as_nanos();

        let t1 = Instant::now();
        let (sb1, ab1) = run_b();
        let db1 = t1.elapsed().as_nanos();

        let t2 = Instant::now();
        let (sa2, aa2) = run_a();
        let da2 = t2.elapsed().as_nanos();

        let t3 = Instant::now();
        let (sb2, ab2) = run_b();
        let db2 = t3.elapsed().as_nanos();

        assert_ne!(sa1, 0, "{name}: checksum must be non-zero");
        assert_eq!(sa1, sb1, "{name}: round 1 checksum mismatch");
        assert_eq!(sa2, sb2, "{name}: round 2 checksum mismatch");
        assert_eq!(sa1, sa2, "{name}: non-deterministic checksum");
        assert_eq!(ab1, (0, 0, 0), "{name}: B round 1 allocated {ab1:?}");
        assert_eq!(ab2, (0, 0, 0), "{name}: B round 2 allocated {ab2:?}");

        let a_ns = (da1 + da2) / 2;
        let b_ns = ((db1 + db2) / 2).max(1);
        let speedup = (a_ns as f64) / (b_ns as f64);
        let a_allocs = (aa1.0 + aa1.1 + aa2.0 + aa2.1) / 2;
        let a_bytes = (aa1.2 + aa2.2) / 2;
        eprintln!(
            "ABAB | {name:<36} | A={a_ns:>9} ns ({a_allocs:>7} allocs, {a_bytes:>9} B) | B={b_ns:>9} ns (0 allocs, 0 B) | speedup={speedup:>5.2}x"
        );
    }

    // Workload 1: Xapian multi-term 2,000-posting scoring + top-24 ranking.
    let xp0: Vec<(u32, u16)> = (1..=2_000u32)
        .map(|i| (i * 3, ((i * 7) % 15 + 1) as u16))
        .collect();
    let xp1: Vec<(u32, u16)> = (1..=2_000u32)
        .filter(|i| i % 2 == 0)
        .map(|i| (i * 3, ((i * 5) % 9 + 1) as u16))
        .collect();
    let xp2: Vec<(u32, u16)> = (1..=2_000u32)
        .filter(|i| i % 3 == 0)
        .map(|i| (i * 3, ((i * 11) % 7 + 1) as u16))
        .collect();
    let mut xtable = XapianScoreTable::with_capacity(2_048);
    xtable.seed_term(&xp0, 3.5);
    xtable.accumulate_term(&xp1, 2.25, 12);
    xtable.accumulate_term(&xp2, 1.75, 12);
    xtable.clear();
    run_abab(
        "xapian_3term_2k_top24",
        || {
            measure_allocs(|| {
                let mut acc = 1u64;
                for _ in 0..80 {
                    let top = ref_xapian_rank(&[(&xp0, 3.5), (&xp1, 2.25), (&xp2, 1.75)], 12, 24);
                    for &(d, c, s) in &top {
                        acc = mix64(acc, u64::from(d) ^ u64::from(c) ^ u64::from(s.to_bits()));
                    }
                }
                black_box(acc)
            })
        },
        || {
            measure_allocs(|| {
                let mut acc = 1u64;
                for _ in 0..80 {
                    xtable.seed_term(&xp0, 3.5);
                    xtable.accumulate_term(&xp1, 2.25, 12);
                    xtable.accumulate_term(&xp2, 1.75, 12);
                    let top = xtable.rank_top_k(24);
                    for &(d, c, s) in top {
                        acc = mix64(acc, u64::from(d) ^ u64::from(c) ^ u64::from(s.to_bits()));
                    }
                }
                black_box(acc)
            })
        },
    );

    // Workload 2: VR spatial + system tray JSON parsing & error serialization.
    let lift_body = r#"{"window_id":42,"host_key":"cranos-local","title":"CranOS Terminal","container_key":"arch-dev","width":1920,"height":1080,"curvature_rad":0.25}"#;
    let tray_body = r#"{"tray_id":9,"primary":false,"action_id":"path:0.2.1"}"#;
    let err_sample = SampleErr("panel 42 \"already\" lifted\nin workspace");
    let mut jscratch = String::with_capacity(128);
    let mut err_out = String::with_capacity(128);
    run_abab(
        "vr_spatial_tray_json_and_err",
        || {
            measure_allocs(|| {
                let mut acc = 1u64;
                for _ in 0..5_000 {
                    let d1 = ref_parse_json_dom(black_box(lift_body)).unwrap();
                    let wid = d1.get("window_id").and_then(RefJsonVal::as_u64).unwrap();
                    let title = d1.get("title").and_then(RefJsonVal::as_str).unwrap();
                    acc = hash_bytes(acc, title.as_bytes());
                    let d2 = ref_parse_json_dom(black_box(tray_body)).unwrap();
                    let tid = d2.get("tray_id").and_then(RefJsonVal::as_u64).unwrap();
                    let act = d2.get("action_id").and_then(RefJsonVal::as_str).unwrap();
                    let path_parts: Vec<usize> = act
                        .strip_prefix("path:")
                        .unwrap()
                        .split('.')
                        .map(|p| p.parse::<usize>().unwrap())
                        .collect();
                    let msg = format!("{err_sample}");
                    let mut esc = String::with_capacity(msg.len());
                    push_json_escape_loose(&mut esc, &msg);
                    let body = format!("{{\"ok\":false,\"error\":\"{esc}\"}}\n");
                    acc = mix64(acc, wid ^ tid ^ (path_parts.len() as u64));
                    acc = hash_bytes(acc, body.as_bytes());
                }
                black_box(acc)
            })
        },
        || {
            measure_allocs(|| {
                let mut acc = 1u64;
                for _ in 0..5_000 {
                    let r1 = parse_spatial_lift_json(black_box(lift_body), &mut jscratch).unwrap();
                    let wid = r1.window_id.unwrap();
                    let title = r1.title.unwrap().resolve(&jscratch);
                    acc = hash_bytes(acc, title.as_bytes());
                    let r2 = parse_tray_invoke_json(black_box(tray_body), &mut jscratch).unwrap();
                    let tid = r2.tray_id.unwrap();
                    let path = TrayActionPath::parse(r2.action_id.resolve(&jscratch)).unwrap();
                    write_json_error_display_loose_into(&mut err_out, &err_sample);
                    acc = mix64(acc, wid ^ tid ^ (path.as_slice().len() as u64));
                    acc = hash_bytes(acc, err_out.as_bytes());
                }
                black_box(acc)
            })
        },
    );

    // Workload 3: net/client TCP OOO burst reassembly.
    let segs: [[u8; 256]; 8] = core::array::from_fn(|i| [(i as u8).wrapping_mul(31) ^ 0x5A; 256]);
    let mut ooo_opt = TcpOooQueue::new();
    let mut rx_opt = Vec::with_capacity(8192);
    let mut rx_pos_opt = 0usize;
    // Warm arena & rx_buf.
    for i in (1..8).rev() {
        let _ = ooo_opt.insert(1000 + (i as u32) * 256, 1000, &segs[i], 0, 512 * 1024);
    }
    let mut warm_p = 1256u32;
    let _ = ooo_opt.drain_into(&mut warm_p, &mut rx_opt, &mut rx_pos_opt, 512 * 1024);
    rx_opt.clear();
    rx_pos_opt = 0;

    run_abab(
        "net_client_tcp_ooo_burst",
        || {
            measure_allocs(|| {
                let mut acc = 1u64;
                let mut rx_ref = Vec::with_capacity(8192);
                let mut ooo_ref: Vec<(u32, Vec<u8>)> = Vec::with_capacity(8);
                for _ in 0..4_000 {
                    rx_ref.clear();
                    ooo_ref.clear();
                    let mut pseq = 1000u32;
                    for i in (1..8).rev() {
                        ooo_ref.push((1000 + (i as u32) * 256, segs[i].to_vec()));
                    }
                    rx_ref.extend_from_slice(&segs[0]);
                    pseq = pseq.wrapping_add(256);
                    loop {
                        let mut prog = false;
                        let mut idx = 0;
                        while idx < ooo_ref.len() {
                            let d = ooo_ref[idx].0.wrapping_sub(pseq) as i32;
                            if d <= 0 {
                                let (_, seg) = ooo_ref.swap_remove(idx);
                                let ov = (-d) as usize;
                                if ov < seg.len() {
                                    rx_ref.extend_from_slice(&seg[ov..]);
                                    pseq = pseq.wrapping_add((seg.len() - ov) as u32);
                                    prog = true;
                                }
                            } else {
                                idx += 1;
                            }
                        }
                        if !prog {
                            break;
                        }
                    }
                    acc = mix64(
                        acc,
                        u64::from(pseq) ^ (rx_ref.len() as u64) ^ u64::from(rx_ref[1500]),
                    );
                }
                black_box(acc)
            })
        },
        || {
            measure_allocs(|| {
                let mut acc = 1u64;
                for _ in 0..4_000 {
                    rx_opt.clear();
                    rx_pos_opt = 0;
                    let mut pseq = 1000u32;
                    for i in (1..8).rev() {
                        let _ =
                            ooo_opt.insert(1000 + (i as u32) * 256, pseq, &segs[i], 0, 512 * 1024);
                    }
                    let _ = push_rx_bounded(&mut rx_opt, &mut rx_pos_opt, &segs[0], 512 * 1024);
                    pseq = pseq.wrapping_add(256);
                    let _ = ooo_opt.drain_into(&mut pseq, &mut rx_opt, &mut rx_pos_opt, 512 * 1024);
                    acc = mix64(
                        acc,
                        u64::from(pseq) ^ (rx_opt.len() as u64) ^ u64::from(rx_opt[1500]),
                    );
                }
                black_box(acc)
            })
        },
    );

    // Workload 4: prepare candidate selection + NVMe bulk slot selection.
    let prep_notes: Vec<ProgramNote> = (0..16)
        .map(|i| ProgramNote {
            key: format!("app-{i:02}"),
            version: 9,
            used: ((i * 7) % 13) as u32,
            installed: true,
            refused: if i == 11 { 1 } else { 0 },
            ..ProgramNote::default()
        })
        .collect();
    let prep_names: Vec<(String, u64)> = (0..16).map(|i| (format!("app-{i:02}"), 9u64)).collect();
    let nvme_counts = [2usize, 2, 2, 1, 2, 1, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1];
    run_abab(
        "prepare_order_and_nvme_bulk_slot",
        || {
            measure_allocs(|| {
                let mut acc = 1u64;
                for _ in 0..10_000 {
                    let progs: Vec<(String, u64)> =
                        prep_names.iter().map(|(k, v)| (k.clone(), *v)).collect();
                    let first = reference_prepare_order(&progs, &prep_notes, 1)
                        .first()
                        .copied()
                        .unwrap_or(99);
                    let used = nvme_counts.iter().filter(|&&c| c > 1).count();
                    let free = if used >= 8 {
                        None
                    } else {
                        nvme_counts.iter().position(|&c| c == 1)
                    };
                    acc = mix64(acc, (first as u64) ^ (free.unwrap_or(99) as u64));
                }
                black_box(acc)
            })
        },
        || {
            measure_allocs(|| {
                let mut acc = 1u64;
                for _ in 0..10_000 {
                    let first = select_first_prepare_candidate(
                        prep_names.iter().map(|(k, v)| (k.as_str(), *v)),
                        &prep_notes,
                        1,
                    )
                    .unwrap_or(99);
                    let free = nvme_bulk_select_write_slot(&nvme_counts, 8);
                    acc = mix64(acc, (first as u64) ^ (free.unwrap_or(99) as u64));
                }
                black_box(acc)
            })
        },
    );

    // Workload 5: tasks + launcher + cranpose_services_host formatters.
    let mut fmt_out = String::with_capacity(128);
    run_abab(
        "tasks_launcher_services_format",
        || {
            measure_allocs(|| {
                let mut acc = 1u64;
                for i in 0..10_000u64 {
                    let q = black_box("cranos");
                    let uri = black_box("cranos://capture/42");
                    let s1 = format!(
                        "action_id={i} task=gpu instance=4 reused_sampler=true visible=true"
                    );
                    let s2 = format!("task:{i}");
                    let s3 = format!("Search the web for \u{201c}{q}\u{201d}");
                    let s4 = format!("capture image unavailable: {uri}");
                    let s5 = format!("Window {}", i as u32);
                    acc = hash_bytes(acc, s1.as_bytes());
                    acc = hash_bytes(acc, s2.as_bytes());
                    acc = hash_bytes(acc, s3.as_bytes());
                    acc = hash_bytes(acc, s4.as_bytes());
                    acc = hash_bytes(acc, s5.as_bytes());
                }
                black_box(acc)
            })
        },
        || {
            measure_allocs(|| {
                let mut acc = 1u64;
                for i in 0..10_000u64 {
                    let q = black_box("cranos");
                    let uri = black_box("cranos://capture/42");
                    write_task_invoke_action_into(
                        &mut fmt_out,
                        TaskInvokeSummary {
                            action_id: i,
                            task: "gpu",
                            instance: 4,
                            reused_sampler: true,
                            visible: true,
                        },
                    );
                    acc = hash_bytes(acc, fmt_out.as_bytes());
                    write_task_toggle_tag_into(&mut fmt_out, i);
                    acc = hash_bytes(acc, fmt_out.as_bytes());
                    write_launcher_command_label_into(&mut fmt_out, LauncherCommandKind::Web, q);
                    acc = hash_bytes(acc, fmt_out.as_bytes());
                    write_prefixed_str_into(&mut fmt_out, "capture image unavailable: ", uri);
                    acc = hash_bytes(acc, fmt_out.as_bytes());
                    write_window_fallback_title_into(&mut fmt_out, i as u32);
                    acc = hash_bytes(acc, fmt_out.as_bytes());
                }
                black_box(acc)
            })
        },
    );

    // Workload 6: usb_serial + documents + clipboard stack collections vs heap Vecs.
    let mut clip_hist = ClipboardHistory::new();
    let _ = clip_hist.set_text(String::from("Files"), 1, "README.md");
    let g1 = ContainerClipboardGate::new(ClipboardPolicy::Manual);
    let g2 = ContainerClipboardGate::new(ClipboardPolicy::Auto);
    let g3 = ContainerClipboardGate::new(ClipboardPolicy::Manual);
    let containers = [
        (1u64, "arch", &g1),
        (2u64, "steam", &g2),
        (3u64, "chrome", &g3),
    ];
    let mut c_out_a = String::with_capacity(2048);
    let mut c_prev_a = String::with_capacity(96);
    let mut c_out_b = String::with_capacity(2048);
    let mut c_prev_b = String::with_capacity(96);
    let mut id_set = StackU64Set::<32>::new();
    let mut bq = StackBindingQueue::<16>::new();
    let mut esp_buf = [0u8; 64];

    run_abab(
        "usb_docs_clipboard_stack_paths",
        || {
            measure_allocs(|| {
                let mut acc = 1u64;
                for i in 0..8_000u64 {
                    let mut det: Vec<u64> = Vec::new();
                    for id in [1u64, 2, 1, 3, 2, 4] {
                        if !det.contains(&id) {
                            det.push(id);
                        }
                    }
                    let mut old_b = vec![Binding {
                        instance: 1,
                        surface: i,
                    }];
                    let drained = core::mem::take(&mut old_b);
                    let mut esp_path = String::new();
                    esp_path.push_str("/esp/EFI/cranos/");
                    esp_path.push_str(black_box("DOCSEC.BIN"));
                    let mut crefs = Vec::with_capacity(containers.len());
                    for c in &containers {
                        crefs.push(*c);
                    }
                    c_out_a.clear();
                    write_clipboard_status_json_into(
                        &mut c_out_a,
                        &mut c_prev_a,
                        &clip_hist,
                        &crefs,
                    );
                    acc = mix64(
                        hash_bytes(acc, c_out_a.as_bytes()),
                        (det.len() + drained.len() + esp_path.len()) as u64,
                    );
                }
                black_box(acc)
            })
        },
        || {
            measure_allocs(|| {
                let mut acc = 1u64;
                for i in 0..8_000u64 {
                    id_set.clear();
                    for id in [1u64, 2, 1, 3, 2, 4] {
                        id_set.insert_unique(id);
                    }
                    bq.push(Binding {
                        instance: 1,
                        surface: i,
                    });
                    let drained = bq.take_all();
                    let esp_path =
                        format_esp_secret_path_stack("DOCSEC.BIN", &mut esp_buf).unwrap();
                    write_clipboard_status_json_iter_into(
                        &mut c_out_b,
                        &mut c_prev_b,
                        &clip_hist,
                        containers.iter().copied(),
                    );
                    acc = mix64(
                        hash_bytes(acc, c_out_b.as_bytes()),
                        (id_set.len() + drained.len() + esp_path.len()) as u64,
                    );
                }
                black_box(acc)
            })
        },
    );
}
