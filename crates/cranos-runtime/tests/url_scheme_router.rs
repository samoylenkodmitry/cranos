use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use cranos_runtime::url_scheme_router::{
    ContainerGroupLabel, HostSuffixPattern, MAX_URL_BYTES, PersistedUrlRouterPolicy,
    RATE_WINDOW_MS, SchemeName, SchemeRouteRule, UrlCaller, UrlDenyReason, UrlRecoveryOutcome,
    UrlRouteTarget, UrlRouterPolicy, UrlSchemeRouter, decode_or_default, decode_policy,
    run_selftest,
};

struct CountingAlloc;

thread_local! {
    static TRACK_THREAD_ALLOCS: Cell<bool> = const { Cell::new(false) };
    static THREAD_ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
}

#[global_allocator]
static GLOBAL_ALLOC: CountingAlloc = CountingAlloc;

fn record_if_tracked() {
    let _ = TRACK_THREAD_ALLOCS.try_with(|active| {
        if active.get() {
            let _ = THREAD_ALLOC_COUNT.try_with(|count| count.set(count.get() + 1));
        }
    });
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        record_if_tracked();
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        record_if_tracked();
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        record_if_tracked();
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

fn rule(
    rule_id: u32,
    scheme: &str,
    host_suffix: Option<&str>,
    target: UrlRouteTarget,
    is_external_network: bool,
) -> SchemeRouteRule {
    SchemeRouteRule {
        rule_id,
        scheme: SchemeName::parse(scheme).unwrap(),
        host_suffix: host_suffix.map(|s| HostSuffixPattern::parse(s).unwrap()),
        target,
        is_external_network,
        force_owner_confirm: false,
    }
}

#[test]
fn rfc3986_normalization_host_suffix_precedence_and_custom_scheme_confirm() {
    let mut router = UrlSchemeRouter::default();
    let web = ContainerGroupLabel::parse("web").unwrap();
    let work = ContainerGroupLabel::parse("work").unwrap();
    let chat = ContainerGroupLabel::parse("comms").unwrap();

    router
        .register_route(rule(
            1,
            "https",
            None,
            UrlRouteTarget::ContainerGroup(web),
            true,
        ))
        .unwrap();
    router
        .register_route(rule(
            2,
            "https",
            Some(".corp.example"),
            UrlRouteTarget::ContainerGroup(work),
            true,
        ))
        .unwrap();
    router
        .register_route(rule(
            3,
            "https",
            Some("chat.corp.example"),
            UrlRouteTarget::ContainerGroup(chat),
            true,
        ))
        .unwrap();
    router
        .register_route(rule(
            4,
            "mailto",
            Some("corp.example"),
            UrlRouteTarget::ContainerGroup(work),
            false,
        ))
        .unwrap();
    router
        .register_route(rule(
            5,
            "cranos-game",
            None,
            UrlRouteTarget::ContainerInstance(42),
            false,
        ))
        .unwrap();

    // Mixed-case scheme + exact host overrides `.suffix`, which overrides wildcard.
    let d_exact = router
        .route_url(
            UrlCaller::Container(10),
            "HTTPS://CHAT.CORP.EXAMPLE/room/1",
            100,
        )
        .unwrap();
    assert_eq!(d_exact.rule_id, 3);
    assert_eq!(d_exact.target, UrlRouteTarget::ContainerGroup(chat));
    assert!(!d_exact.require_owner_confirm);

    let d_suffix = router
        .route_url(
            UrlCaller::Container(10),
            "https://wiki.corp.example:8443/home",
            110,
        )
        .unwrap();
    assert_eq!(d_suffix.rule_id, 2);
    assert_eq!(d_suffix.target, UrlRouteTarget::ContainerGroup(work));

    // Dot-boundary attack (`evilcorp.example`) must NOT match `.corp.example`!
    let d_boundary = router
        .route_url(
            UrlCaller::Container(10),
            "https://evilcorp.example/phish",
            120,
        )
        .unwrap();
    assert_eq!(d_boundary.rule_id, 1);
    assert_eq!(d_boundary.target, UrlRouteTarget::ContainerGroup(web));

    // Mailto matches email domain cleanly without `//` authority.
    let d_mail = router
        .route_url(
            UrlCaller::Container(10),
            "MAILTO:alice@corp.example?subject=hi",
            130,
        )
        .unwrap();
    assert_eq!(d_mail.rule_id, 4);
    assert!(!d_mail.require_owner_confirm);

    // Custom deep-link scheme requires owner confirmation when invoked by non-host caller.
    let d_custom_container = router
        .route_url(UrlCaller::Container(10), "Cranos-Game://launch/77", 140)
        .unwrap();
    assert_eq!(d_custom_container.rule_id, 5);
    assert_eq!(
        d_custom_container.target,
        UrlRouteTarget::ContainerInstance(42)
    );
    assert!(d_custom_container.require_owner_confirm);

    let d_custom_host = router
        .route_url(UrlCaller::HostOwner, "cranos-game://launch/77", 150)
        .unwrap();
    assert!(!d_custom_host.require_owner_confirm);
}

#[test]
fn dangerous_schemes_file_boundary_and_injection_spoofs_rejected() {
    let mut router = UrlSchemeRouter::default();
    let web = ContainerGroupLabel::parse("web").unwrap();
    router
        .register_route(rule(
            1,
            "https",
            None,
            UrlRouteTarget::ContainerGroup(web),
            true,
        ))
        .unwrap();

    // Registering dangerous or file schemes itself is rejected fail-closed.
    for forbidden in [
        "javascript",
        "vbscript",
        "data",
        "blob",
        "about",
        "shell",
        "file",
    ] {
        assert_eq!(
            router.register_route(SchemeRouteRule {
                rule_id: 99,
                scheme: SchemeName::parse(forbidden).unwrap(),
                host_suffix: None,
                target: UrlRouteTarget::HostOwnerShell,
                is_external_network: false,
                force_owner_confirm: false,
            }),
            Err(UrlDenyReason::InvalidRouteConfig)
        );
    }

    // All dangerous active schemes rejected unconditionally for every caller.
    for dangerous in [
        "javascript:alert(1)",
        "JaVaScRiPt:void(0)",
        "vbscript:msgbox(1)",
        "data:text/html,<script>alert(1)</script>",
        "DATA:application/octet-stream;base64,AAAA",
        "blob:https://example.com/uuid",
        "about:blank",
        "shell:whoami",
    ] {
        for caller in [
            UrlCaller::HostOwner,
            UrlCaller::NativeApp(1),
            UrlCaller::Container(5),
        ] {
            assert_eq!(
                router.route_url(caller, dangerous, 100),
                Err(UrlDenyReason::DangerousSchemeBlocked),
                "expected DangerousSchemeBlocked for {dangerous}"
            );
        }
    }

    // Containers cannot touch `file:` under any casing or path shape.
    for file_uri in [
        "file:///etc/passwd",
        "FILE:///mnt/host/secrets",
        "File://localhost/etc/shadow",
        "file:/proc/self/environ",
    ] {
        assert_eq!(
            router.route_url(UrlCaller::Container(3), file_uri, 200),
            Err(UrlDenyReason::CrossBoundaryFileSchemeForbidden)
        );
    }

    // CRLF, NUL, whitespace, backtick, backslash-in-authority, Bidi RLO, and oversized URLs fail.
    for unsafe_url in [
        "https://example.com/\r\nX-Inject: 1",
        "https://example.com/\0/etc/passwd",
        " javascript:alert(1)",
        "java\tscript:alert(1)",
        "https://example.com/has space",
        "https://example.com/`whoami`",
        "https://example.com\\@evil.com/x",
        "https://example.com/\u{202E}gpj.exe",
        "https://\u{2066}corp.example/path",
        "\u{FEFF}https://example.com/",
    ] {
        assert_eq!(
            router.route_url(UrlCaller::Container(3), unsafe_url, 300),
            Err(UrlDenyReason::UnsafeControlOrBidi),
            "expected UnsafeControlOrBidi for {unsafe_url:?}"
        );
    }

    // Userinfo spoof & empty/bad port authorities fail.
    for bad_auth in [
        "https://bank.com@evil.com/login",
        "https:///path-only",
        "https://example.com:0/path",
        "https://example.com:abc/path",
        "https://[::1/bad",
    ] {
        assert_eq!(
            router.route_url(UrlCaller::Container(3), bad_auth, 350),
            Err(UrlDenyReason::InvalidAuthority),
            "expected InvalidAuthority for {bad_auth}"
        );
    }

    let oversized = format!("https://example.com/{}", "a".repeat(MAX_URL_BYTES));
    assert_eq!(
        router.route_url(UrlCaller::Container(3), &oversized, 400),
        Err(UrlDenyReason::UrlLengthInvalid)
    );
    assert_eq!(
        router.route_url(UrlCaller::Container(3), "", 401),
        Err(UrlDenyReason::UrlLengthInvalid)
    );
}

#[test]
fn airgap_lock_screen_and_isolated_popup_bomb_rate_limiter() {
    let mut router = UrlSchemeRouter::new(UrlRouterPolicy {
        confirm_custom_schemes: true,
        block_http_on_airgap: true,
        block_all_while_locked: true,
        max_launches_per_10s: 3,
    })
    .unwrap();
    let web = ContainerGroupLabel::parse("web").unwrap();
    router
        .register_route(rule(
            1,
            "https",
            None,
            UrlRouteTarget::ContainerGroup(web),
            true,
        ))
        .unwrap();
    router
        .register_route(rule(
            2,
            "http",
            None,
            UrlRouteTarget::ContainerGroup(web),
            true,
        ))
        .unwrap();
    router
        .register_route(rule(
            3,
            "local-doc",
            None,
            UrlRouteTarget::NativeApp(9),
            false,
        ))
        .unwrap();

    // Airgap blocks external http/https while local offline schemes still route; unknown schemes
    // still fail fail-closed as UnregisteredScheme.
    router.set_airgap_enabled(true);
    assert_eq!(
        router.route_url(UrlCaller::Container(1), "https://example.com/", 1_000),
        Err(UrlDenyReason::BlockedAirgap)
    );
    assert_eq!(
        router.route_url(UrlCaller::Container(1), "http://example.com/", 1_001),
        Err(UrlDenyReason::BlockedAirgap)
    );
    assert_eq!(
        router.route_url(UrlCaller::Container(1), "gopher://old.example/", 1_002),
        Err(UrlDenyReason::UnregisteredScheme)
    );
    assert!(
        router
            .route_url(UrlCaller::Container(1), "local-doc://manual/1", 1_003)
            .is_ok()
    );
    router.set_airgap_enabled(false);

    // Lock screen unconditionally blocks every caller and scheme.
    router.set_lock_screen_active(true);
    for caller in [
        UrlCaller::HostOwner,
        UrlCaller::NativeApp(9),
        UrlCaller::Container(1),
    ] {
        for url in ["https://example.com/", "local-doc://manual/1"] {
            assert_eq!(
                router.route_url(caller, url, 2_000),
                Err(UrlDenyReason::BlockedLockScreen)
            );
        }
    }
    router.set_lock_screen_active(false);

    // Popup-bomb rate limiter throttles Container(7) after 3 launches without affecting Container(8).
    let d1 = router
        .route_url(UrlCaller::Container(7), "https://a.example/", 10_000)
        .unwrap();
    let d2 = router
        .route_url(UrlCaller::Container(7), "https://b.example/", 10_100)
        .unwrap();
    let d3 = router
        .route_url(UrlCaller::Container(7), "local-doc://pop/3", 10_200)
        .unwrap();
    assert_eq!(d1.remaining_window_budget, 2);
    assert_eq!(d2.remaining_window_budget, 1);
    assert_eq!(d3.remaining_window_budget, 0);

    for i in 0..20u64 {
        assert_eq!(
            router.route_url(UrlCaller::Container(7), "https://spam.example/", 10_300 + i),
            Err(UrlDenyReason::PopupRateLimited)
        );
    }

    // Honest sibling caller Container(8) still has full budget!
    let honest = router
        .route_url(UrlCaller::Container(8), "https://ok.example/", 10_400)
        .unwrap();
    assert_eq!(honest.remaining_window_budget, 2);

    // After sliding window expires (`>= 10_000 ms`), Container(7) recovers its budget cleanly.
    let recovered = router
        .route_url(
            UrlCaller::Container(7),
            "https://after.example/",
            10_000 + RATE_WINDOW_MS,
        )
        .unwrap();
    assert_eq!(recovered.remaining_window_budget, 2);
}

#[test]
fn adversarial_1500_plus_injection_file_bidi_popup_airgap_lock_probes() {
    let mut router = UrlSchemeRouter::new(UrlRouterPolicy {
        confirm_custom_schemes: true,
        block_http_on_airgap: true,
        block_all_while_locked: true,
        max_launches_per_10s: 4,
    })
    .unwrap();
    let web = ContainerGroupLabel::parse("web").unwrap();
    router
        .register_route(rule(
            1,
            "https",
            None,
            UrlRouteTarget::ContainerGroup(web),
            true,
        ))
        .unwrap();

    let mut probes = 0usize;
    let dangerous = [
        "javascript:alert(1)",
        "JAVASCRIPT:fetch('//x')",
        "vbscript:Execute('x')",
        "data:text/html,<h1>x</h1>",
        "blob:null/123",
        "about:config",
        "shell:/bin/sh",
    ];

    // 1. 700 dangerous, file://, CRLF, Bidi-homograph, and userinfo spoof probes.
    for i in 0..100usize {
        let caller = UrlCaller::Container((i % 20) as u32 + 1);
        assert!(
            router
                .route_url(caller, dangerous[i % dangerous.len()], 100 + i as u64)
                .is_err()
        );
        assert_eq!(
            router.route_url(caller, &format!("file:///etc/secret_{i}"), 200 + i as u64),
            Err(UrlDenyReason::CrossBoundaryFileSchemeForbidden)
        );
        assert_eq!(
            router.route_url(
                caller,
                &format!("https://example.com/\u{202E}gpj_{i}.exe"),
                300 + i as u64
            ),
            Err(UrlDenyReason::UnsafeControlOrBidi)
        );
        assert_eq!(
            router.route_url(
                caller,
                &format!("https://example.com/{i}\r\nLocation: //evil"),
                400 + i as u64
            ),
            Err(UrlDenyReason::UnsafeControlOrBidi)
        );
        assert_eq!(
            router.route_url(
                caller,
                &format!("https://trusted.com@evil{i}.org/"),
                500 + i as u64
            ),
            Err(UrlDenyReason::InvalidAuthority)
        );
        assert_eq!(
            router.route_url(caller, &format!("unknown{i}://x/y"), 600 + i as u64),
            Err(UrlDenyReason::UnregisteredScheme)
        );
        assert_eq!(
            router.route_url(
                caller,
                &format!("https://sub{i}.example.com\\@evil.com/"),
                700 + i as u64
            ),
            Err(UrlDenyReason::UnsafeControlOrBidi)
        );
        probes += 7;
    }

    // 2. 400 popup-bomb flood probes against Container(99).
    for _ in 0..4 {
        router
            .route_url(UrlCaller::Container(99), "https://ok.example/", 1_000)
            .unwrap();
    }
    for i in 0..400u64 {
        assert_eq!(
            router.route_url(UrlCaller::Container(99), "https://bomb.example/", 1_010 + i),
            Err(UrlDenyReason::PopupRateLimited)
        );
        probes += 1;
    }

    // 3. 250 Airgap bypass probes + 250 Lock-Screen bypass probes.
    router.set_airgap_enabled(true);
    for i in 0..250u32 {
        assert_eq!(
            router.route_url(
                UrlCaller::Container(200 + (i % 10)),
                &format!("HTTPS://net{i}.example/exfil"),
                5_000 + u64::from(i)
            ),
            Err(UrlDenyReason::BlockedAirgap)
        );
        probes += 1;
    }
    router.set_airgap_enabled(false);

    router.set_lock_screen_active(true);
    for i in 0..250u32 {
        let caller = if i % 3 == 0 {
            UrlCaller::HostOwner
        } else {
            UrlCaller::Container(300 + (i % 10))
        };
        assert_eq!(
            router.route_url(
                caller,
                &format!("https://wake{i}.example/"),
                6_000 + u64::from(i)
            ),
            Err(UrlDenyReason::BlockedLockScreen)
        );
        probes += 1;
    }

    assert!(probes >= 1_500, "expected >= 1500 probes, ran {probes}");
}

#[test]
fn zero_heap_allocations_across_5000_route_url_evaluations() {
    let mut router = UrlSchemeRouter::new(UrlRouterPolicy {
        confirm_custom_schemes: true,
        block_http_on_airgap: true,
        block_all_while_locked: true,
        max_launches_per_10s: 16,
    })
    .unwrap();
    let web = ContainerGroupLabel::parse("web").unwrap();
    let work = ContainerGroupLabel::parse("work").unwrap();
    router
        .register_route(rule(
            1,
            "https",
            None,
            UrlRouteTarget::ContainerGroup(web),
            true,
        ))
        .unwrap();
    router
        .register_route(rule(
            2,
            "https",
            Some(".corp.example"),
            UrlRouteTarget::ContainerGroup(work),
            true,
        ))
        .unwrap();
    router
        .register_route(rule(
            3,
            "cranos-app",
            None,
            UrlRouteTarget::NativeApp(5),
            false,
        ))
        .unwrap();

    let inputs = [
        "https://docs.corp.example/spec",
        "https://example.org/watch?v=1",
        "cranos-app://open/item",
        "javascript:alert(1)",
        "file:///etc/passwd",
        "https://evil.com/\u{202E}bad.exe",
    ];

    THREAD_ALLOC_COUNT.with(|c| c.set(0));
    TRACK_THREAD_ALLOCS.with(|a| a.set(true));
    let mut routed = 0usize;
    let mut blocked = 0usize;
    for i in 0..5_000usize {
        // Cycle across 80 distinct caller IDs to stress slot eviction as well as steady-state hits.
        let caller = UrlCaller::Container((i % 80) as u32 + 1);
        let url = inputs[i % inputs.len()];
        let ts = 10_000 + (i as u64) * 20;
        match router.route_url(caller, url, ts) {
            Ok(_) => routed += 1,
            Err(_) => blocked += 1,
        }
    }
    TRACK_THREAD_ALLOCS.with(|a| a.set(false));
    let allocs = THREAD_ALLOC_COUNT.with(|c| c.get());

    assert_eq!(allocs, 0, "route_url must allocate 0 bytes on hot path");
    assert_eq!(routed + blocked, 5_000);
    assert!(routed > 0 && blocked > 0);
}

#[test]
fn crnurl01_persistence_roundtrip_every_byte_tamper_and_selftest() {
    let mut router = UrlSchemeRouter::new(UrlRouterPolicy {
        confirm_custom_schemes: true,
        block_http_on_airgap: true,
        block_all_while_locked: false,
        max_launches_per_10s: 12,
    })
    .unwrap();
    let work = ContainerGroupLabel::parse("work").unwrap();
    router
        .register_route(rule(
            1,
            "https",
            Some(".corp.example"),
            UrlRouteTarget::ContainerGroup(work),
            true,
        ))
        .unwrap();
    router
        .register_route(rule(2, "mailto", None, UrlRouteTarget::NativeApp(4), false))
        .unwrap();

    let encoded = router.encode_policy();
    assert!(encoded.starts_with("CRNURL01\ncrc32="));

    let decoded = decode_policy(&encoded).unwrap();
    assert_eq!(decoded.policy.max_launches_per_10s, 12);
    assert!(!decoded.policy.block_all_while_locked);
    assert_eq!(decoded.rules.len(), 2);

    let mut restored = UrlSchemeRouter::default();
    restored.apply_persisted_policy(&decoded).unwrap();
    assert_eq!(restored.encode_policy(), encoded);

    let raw_bytes = encoded.as_bytes();
    for pos in 0..raw_bytes.len() {
        let mut mutated = raw_bytes.to_vec();
        mutated[pos] ^= if mutated[pos] == b'\n' { 0x01 } else { 0x02 };
        if let Ok(mut_str) = core::str::from_utf8(&mutated) {
            if mut_str == encoded {
                continue;
            }
            assert!(
                decode_policy(mut_str).is_err(),
                "tampered CRNURL01 at offset {pos} succeeded unexpectedly"
            );
            match decode_or_default(mut_str) {
                UrlRecoveryOutcome::ResetFailClosed {
                    fallback: PersistedUrlRouterPolicy { policy, rules },
                    ..
                } => {
                    assert!(policy.confirm_custom_schemes);
                    assert!(policy.block_http_on_airgap);
                    assert!(policy.block_all_while_locked);
                    assert_eq!(policy.max_launches_per_10s, 2);
                    assert!(rules.is_empty());
                }
                UrlRecoveryOutcome::Recovered(_) => {
                    panic!("tampered CRNURL01 at offset {pos} recovered unexpectedly");
                }
            }
        }
    }

    let summary = run_selftest().unwrap();
    assert_eq!(summary.routed_count, 2);
    assert_eq!(summary.blocked_dangerous_and_spoofs, 3);
    assert_eq!(summary.blocked_gates_and_rate, 3);
    assert_eq!(summary.ledger_checks, 1);
}
