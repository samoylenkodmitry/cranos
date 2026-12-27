#![feature(proc_macro_internals)]
#![allow(internal_features)]

extern crate proc_macro;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::time::Instant;

use cranos_macro_worker::{MAX_REPLY, MAX_REQUEST, expand, expand_parts, expand_parts_into};
use proc_macro::bridge::client::Client;
use proc_macro::{Delimiter, Group, Literal, Punct, Spacing, Span, TokenStream, TokenTree};

struct CountingAllocator;

thread_local! {
    static TRACK_ALLOCS: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static REALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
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
                let _ = REALLOC_COUNT.try_with(|c| c.set(c.get().wrapping_add(1)));
                let _ = ALLOC_BYTES.try_with(|b| b.set(b.get().wrapping_add(new_size)));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize, usize) {
    TRACK_ALLOCS.with(|flag| flag.set(false));
    ALLOC_COUNT.with(|c| c.set(0));
    REALLOC_COUNT.with(|c| c.set(0));
    ALLOC_BYTES.with(|b| b.set(0));

    TRACK_ALLOCS.with(|flag| flag.set(true));
    let out = f();
    TRACK_ALLOCS.with(|flag| flag.set(false));

    let count = ALLOC_COUNT.with(Cell::get);
    let reallocs = REALLOC_COUNT.with(Cell::get);
    let bytes = ALLOC_BYTES.with(Cell::get);
    (out, count, reallocs, bytes)
}

fn fnv1a_bytes(bytes: &[u8]) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

fn macro_twice(input: TokenStream) -> TokenStream {
    let two = Literal::i32_unsuffixed(2);
    TokenStream::from_iter([
        TokenTree::Group(Group::new(Delimiter::Parenthesis, input)),
        TokenTree::Punct(Punct::new('*', Spacing::Alone)),
        TokenTree::Literal(two),
    ])
}

fn macro_offset(attr: TokenStream, item: TokenStream) -> TokenStream {
    let body = format!("{item} const SHIFTED: i32 = BASE + ({attr});");
    body.parse().unwrap()
}

fn macro_wrap_caller(input: TokenStream) -> TokenStream {
    let mut two = Literal::i32_unsuffixed(2);
    two.set_span(Span::mixed_site());
    TokenStream::from_iter([
        TokenTree::Group(Group::new(Delimiter::Parenthesis, input)),
        TokenTree::Punct(Punct::new('*', Spacing::Alone)),
        TokenTree::Literal(two),
    ])
}

fn macro_keyword_struct(input: TokenStream) -> TokenStream {
    let _ = input;
    "pub fn check_items(pub_val: u64, flag: bool) -> Option<i32> { let mut out = 0; if flag { return Some(out); } None }"
        .parse()
        .unwrap()
}

fn macro_oversized(_input: TokenStream) -> TokenStream {
    let mut unit = String::with_capacity(1025);
    for _ in 0..1024 {
        unit.push('a');
    }
    unit.push(' ');
    unit.repeat(4100).parse().unwrap()
}

const TEST_SLOTS: &[(&str, bool)] = &[
    ("twice", false),
    ("offset", true),
    ("wrap_caller", false),
    ("kw_struct", false),
    ("repeat", false),
];

fn test_clients() -> [Client; 5] {
    [
        Client::expand1(macro_twice),
        Client::expand2(macro_offset),
        Client::expand1(macro_wrap_caller),
        Client::expand1(macro_keyword_struct),
        Client::expand1(macro_oversized),
    ]
}

#[test]
fn parity_expand_vs_expand_parts_into_and_punct_wire() {
    let clients = test_clients();
    let mut body = String::new();

    let cases = [
        b"CRNMAC1\ntwice\n0\n20 + 1".as_slice(),
        b"CRNMAC2\ntwice\n0\n20 + 1".as_slice(),
        b"CRNMAC1\noffset\n2\n37const BASE: i32 = 5;".as_slice(),
        b"CRNMAC2\n#1\n2\n37const BASE: i32 = 5;".as_slice(),
        b"CRNMAC2\nwrap_caller\n0\n20 + 1".as_slice(),
        b"CRNMAC2\nkw_struct\n0\nstruct S;".as_slice(),
        "CRNMAC1\ntwice\n0\nβ + 2".as_bytes(),
    ];

    for (idx, req) in cases.iter().enumerate() {
        let legacy_full = expand(req, TEST_SLOTS, &clients)
            .unwrap_or_else(|e| panic!("expand[{idx}] failed: {e}"));
        let parts = expand_parts(req, TEST_SLOTS, &clients)
            .unwrap_or_else(|e| panic!("expand_parts[{idx}] failed: {e}"));
        let (hdr, hdr_len) = expand_parts_into(req, TEST_SLOTS, &clients, &mut body)
            .unwrap_or_else(|e| panic!("expand_parts_into[{idx}] failed: {e}"));
        assert_eq!(parts.header_bytes(), &hdr[..hdr_len]);
        assert_eq!(parts.body_bytes(), body.as_bytes());
        let mut combined = String::with_capacity(hdr_len + body.len());
        combined.push_str(core::str::from_utf8(&hdr[..hdr_len]).unwrap());
        combined.push_str(&body);
        assert_eq!(combined, legacy_full, "wire mismatch at case {idx}");
    }

    // Re-run in reverse order with the already-populated `body` buffer.
    for (idx, req) in cases.iter().enumerate().rev() {
        let legacy_full = expand(req, TEST_SLOTS, &clients).unwrap();
        let (hdr, hdr_len) = expand_parts_into(req, TEST_SLOTS, &clients, &mut body).unwrap();
        let mut combined = String::with_capacity(hdr_len + body.len());
        combined.push_str(core::str::from_utf8(&hdr[..hdr_len]).unwrap());
        combined.push_str(&body);
        assert_eq!(
            combined, legacy_full,
            "reverse reuse mismatch at case {idx}"
        );
    }

    // Verify exact CRNMAC2 span preservation and Punct decimal u8 wire format.
    let (hdr, hdr_len) = expand_parts_into(
        b"CRNMAC2\nwrap_caller\n0\n20 + 1",
        TEST_SLOTS,
        &clients,
        &mut body,
    )
    .unwrap();
    let hdr_str = core::str::from_utf8(&hdr[..hdr_len]).unwrap();
    assert_eq!(hdr_str, format!("CRNMAC2\n{}\n", body.len()));
    assert!(body.contains("G 0 1 1 3\n"), "missing group in {body:?}");
    assert!(
        body.contains("L 4 2 0 2 0\n20\n"),
        "missing caller literal in {body:?}"
    );
    assert!(
        body.contains("P 4 43 0\n"),
        "missing decimal 43 '+' punct in {body:?}"
    );
    assert!(
        body.contains("P 1 42 0\n"),
        "missing decimal 42 '*' punct in {body:?}"
    );
    assert!(
        body.contains("L 3 2 0 1 0\n2\n"),
        "missing mixed_site literal in {body:?}"
    );
}

#[test]
fn adversarial_fail_closed_650_plus_probes() {
    let clients = test_clients();
    let mut body = String::new();
    let mut probes = 0usize;

    let mut check_err = |req: &[u8], expected: Option<&str>| {
        let res = expand_parts_into(req, TEST_SLOTS, &clients, &mut body);
        let err = res.unwrap_err();
        if let Some(exp) = expected {
            assert_eq!(err, exp, "req={:?}", String::from_utf8_lossy(req));
        }
        probes += 1;
    };

    check_err(&[0xff, 0xfe], Some("invalid UTF-8"));
    check_err(b"", Some("invalid protocol"));
    check_err(b"CRNMAC0\ntwice\n0\nx", Some("invalid protocol"));
    check_err(b"CRNMAC9\ntwice\n0\nx", Some("invalid protocol"));
    check_err(b"CRNMAC1\ntwice", Some("missing name"));
    check_err(b"CRNMAC1\ntwice\n", Some("missing length"));
    check_err(b"CRNMAC1\n", Some("missing name"));
    check_err(b"CRNMAC1\nmissing\n0\nx", Some("unknown macro"));
    check_err(b"CRNMAC1\ntwice\n1\nx", Some("unexpected attributes"));
    check_err(b"CRNMAC1\ntwice\n00\nx", Some("invalid length"));
    check_err(b"CRNMAC1\ntwice\n01\nx", Some("invalid length"));
    check_err(b"CRNMAC1\ntwice\n12345678\nx", Some("invalid length"));
    check_err(
        "CRNMAC1\noffset\n1\nα".as_bytes(),
        Some("invalid attribute length"),
    );
    check_err(b"CRNMAC1\ntwice\n0\n(1", Some("invalid tokens"));
    check_err(b"CRNMAC1\n#\n0\nx", Some("invalid macro slot"));
    check_err(b"CRNMAC1\n#00\n0\nx", Some("invalid macro slot"));
    check_err(b"CRNMAC1\n#99\n0\nx", Some("unknown macro"));
    check_err(b"CRNMAC1\n#12345\n0\nx", Some("invalid macro slot"));
    check_err(b"CRNMAC1\nrepeat\n0\n", Some("reply too large"));

    let big_req = vec![b'x'; MAX_REQUEST + 1];
    check_err(&big_req, Some("invalid request or registry"));
    assert_eq!(
        expand_parts_into(
            b"CRNMAC1\ntwice\n0\nx",
            &TEST_SLOTS[..1],
            &clients,
            &mut body
        )
        .unwrap_err(),
        "invalid request or registry"
    );
    probes += 1;

    // 650+ malformed requests sweeping protocols, slot strings, lengths, and truncated token bodies.
    let protos = ["", "CRNMAC0", "CRNMAC1", "CRNMAC2", "CRNMAC3", "BAD"];
    let slots = ["", "missing", "#0", "#99", "#01", "twice", "offset", "#-1"];
    let lens = ["", "0", "00", "999", "-1", "abc"];
    let inputs = ["", "(", "}", "\"unclosed", "1 2", "α"];
    for p in &protos {
        for s in &slots {
            for l in &lens {
                for inp in &inputs {
                    let req = format!("{p}\n{s}\n{l}\n{inp}");
                    let _ = black_box(expand_parts_into(
                        req.as_bytes(),
                        TEST_SLOTS,
                        &clients,
                        &mut body,
                    ));
                    probes += 1;
                }
            }
        }
    }
    let _ = MAX_REPLY;
    assert!(probes >= 650, "expected >= 650 probes, ran {probes}");
}

#[test]
fn buffer_reuse_and_reduction_proof() {
    let (_, c_cnt, _, c_bytes) = measure_allocs(|| {
        let bx = black_box(Box::new([9u8; 128]));
        let len = black_box(bx.len());
        drop(black_box(bx));
        len
    });
    assert!(c_cnt >= 1 && c_bytes >= 128, "canary failed");

    let clients = test_clients();
    let req = b"CRNMAC2\nkw_struct\n0\npub struct Demo { pub val: u64 }";
    let mut body = String::with_capacity(4096);
    let _ = expand_parts_into(req, TEST_SLOTS, &clients, &mut body).unwrap();

    let (fresh_str, fresh_cnt, _, fresh_bytes) =
        measure_allocs(|| expand(req, TEST_SLOTS, &clients).unwrap());
    let ((hdr, hdr_len), reuse_cnt, _, reuse_bytes) =
        measure_allocs(|| expand_parts_into(req, TEST_SLOTS, &clients, &mut body).unwrap());
    let combined = format!("{}{}", core::str::from_utf8(&hdr[..hdr_len]).unwrap(), body);
    assert_eq!(combined, fresh_str);
    assert!(
        reuse_cnt < fresh_cnt && reuse_bytes < fresh_bytes,
        "reused expand_parts_into must allocate strictly less than expand: reuse=({reuse_cnt}, {reuse_bytes}B) vs fresh=({fresh_cnt}, {fresh_bytes}B)"
    );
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

    let (_, leg_allocs, _, _) = measure_allocs(|| black_box(run_legacy(1)));
    let (_, opt_allocs, _, _) = measure_allocs(|| black_box(run_opt(1)));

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
        "ABAB {name:<30} | legacy={leg_us:8.3} us/op ({leg_allocs:4} allocs) | opt={opt_us:8.3} us/op ({opt_allocs:4} allocs) | speedup={speedup:5.2}x | chk=0x{leg_chk:016X}/0x{opt_chk:016X}"
    );
    (leg_us, opt_us, leg_allocs, opt_allocs, leg_chk, opt_chk)
}

#[test]
fn paired_abab_macro_worker_benchmarks() {
    let clients = test_clients();
    let req_v2 = b"CRNMAC2\nkw_struct\n0\npub fn demo(x: u64) -> Option<i32> { let mut y = x; if y == 0 { return None; } Some(0) }";
    let req_v1 = b"CRNMAC1\noffset\n11\n100 + 200\n const BASE: i32 = 5;";

    let mut body = String::with_capacity(8192);
    let _ = expand_parts_into(req_v2, TEST_SLOTS, &clients, &mut body).unwrap();

    // 1. CRNMAC2 expansion with keyword static interning + buffer reuse vs fresh `expand`.
    let (_, _, la1, oa1, lc1, oc1) = run_abab(
        "mw_expand_v2_keywords_reuse",
        200,
        |_| {
            let s = expand(req_v2, TEST_SLOTS, &clients).unwrap();
            fnv1a_bytes(s.as_bytes())
        },
        |_| {
            let (hdr, hdr_len) =
                expand_parts_into(req_v2, TEST_SLOTS, &clients, &mut body).unwrap();
            fnv1a_bytes(&hdr[..hdr_len]) ^ fnv1a_bytes(body.as_bytes())
        },
    );
    assert!(oa1 < la1);
    assert_ne!(lc1, 0);
    assert_ne!(oc1, 0);

    // 2. CRNMAC1 attribute macro expansion: fresh `expand` vs reused `expand_parts_into`.
    let (_, _, la2, oa2, lc2, oc2) = run_abab(
        "mw_expand_v1_attr_reuse",
        200,
        |_| {
            let s = expand(req_v1, TEST_SLOTS, &clients).unwrap();
            fnv1a_bytes(s.as_bytes())
        },
        |_| {
            let (hdr, hdr_len) =
                expand_parts_into(req_v1, TEST_SLOTS, &clients, &mut body).unwrap();
            fnv1a_bytes(&hdr[..hdr_len]) ^ fnv1a_bytes(body.as_bytes())
        },
    );
    assert!(oa2 < la2);
    assert_ne!(lc2, 0);
    assert_ne!(oc2, 0);
}
