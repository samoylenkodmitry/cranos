use core::alloc::{GlobalAlloc, Layout};
use core::cell::Cell;
use core::sync::atomic::{AtomicUsize, Ordering};
use std::alloc::System;

use cranos_runtime::proc_macro_sandbox::{
    AllowedToolchainBinary, DEFAULT_MAX_MEMORY_MIB, DEFAULT_MAX_OUTPUT_KIB, DEFAULT_MAX_WALL_MS,
    DEFAULT_SOURCE_DATE_EPOCH, DeterministicEnvDigest, ExecutionRing, ExpansionCacheHit,
    ExpansionCacheKey, InvocationSpec, MacroExecKind, PROC_MACRO_SANDBOX_MAGIC, ProcMacroSandbox,
    ProcMacroSandboxConfig, ResourceUsageSample, SandboxCodecError, SandboxDecision, SandboxDeny,
    SandboxError, SandboxIoOp, decode_policy, decode_policy_or_default, encode_policy,
    run_selftest, scrub_build_env,
};

struct CountingAlloc;

static TRACKED_ALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
static TRACKED_ALLOC_BYTES: AtomicUsize = AtomicUsize::new(0);

std::thread_local! {
    static TRACK_THIS_THREAD: Cell<bool> = const { Cell::new(false) };
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        TRACK_THIS_THREAD.with(|active| {
            if active.get() {
                TRACKED_ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
                TRACKED_ALLOC_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        TRACK_THIS_THREAD.with(|active| {
            if active.get() {
                TRACKED_ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
                TRACKED_ALLOC_BYTES.fetch_add(new_size, Ordering::Relaxed);
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL_COUNTING_ALLOC: CountingAlloc = CountingAlloc;

#[test]
fn proc_macro_readonly_build_script_out_dir_env_scrubbing_and_directives() {
    let mut sb = ProcMacroSandbox::default();
    let rustc_sha = [0x11u8; 32];
    let lld_sha = [0x22u8; 32];
    let ar_sha = [0x33u8; 32];
    sb.allow_toolchain_binary(AllowedToolchainBinary::new("rustc", rustc_sha).unwrap())
        .unwrap();
    sb.allow_toolchain_binary(AllowedToolchainBinary::new("lld", lld_sha).unwrap())
        .unwrap();
    sb.allow_toolchain_binary(AllowedToolchainBinary::new("ar", ar_sha).unwrap())
        .unwrap();

    // Ring-0 execution is unconditionally forbidden for proc-macros and build scripts.
    assert_eq!(
        sb.begin_invocation(InvocationSpec {
            ring: ExecutionRing::Ring0,
            kind: MacroExecKind::ProcMacro,
            binary_sha256: [0x99u8; 32],
            crate_src_root: "/work/cranpose-macros",
            sysroot_dir: "/sysroot/rust",
            out_dir: None,
            dep_include_roots: &[],
        }),
        Err(SandboxError::Ring0ExecutionForbidden)
    );

    // BuildScript without OUT_DIR fails closed.
    assert_eq!(
        sb.begin_invocation(InvocationSpec {
            ring: ExecutionRing::Ring3,
            kind: MacroExecKind::BuildScript,
            binary_sha256: [0x88u8; 32],
            crate_src_root: "/work/cranos-kernel",
            sysroot_dir: "/sysroot/rust",
            out_dir: None,
            dep_include_roots: &[],
        }),
        Err(SandboxError::MissingOutDirForBuildScript)
    );

    let pm = sb
        .begin_invocation(InvocationSpec {
            ring: ExecutionRing::Ring3,
            kind: MacroExecKind::ProcMacro,
            binary_sha256: [0xAAu8; 32],
            crate_src_root: "/work/cranpose-macros",
            sysroot_dir: "/sysroot/rust",
            out_dir: Some("/work/target/pm_out"),
            dep_include_roots: &[],
        })
        .unwrap();

    // ProcMacro can read its own crate and sysroot, NEVER write or spawn subprocesses or network.
    assert_eq!(
        sb.authorize_sandbox_io(
            pm,
            SandboxIoOp::ReadFile {
                path: "/work/cranpose-macros/src/composable.rs",
                resolved_target: None,
            },
        ),
        SandboxDecision::Allow
    );
    assert_eq!(
        sb.authorize_sandbox_io(
            pm,
            SandboxIoOp::ReadFile {
                path: "/sysroot/rust/core/src/lib.rs",
                resolved_target: None,
            },
        ),
        SandboxDecision::Allow
    );
    assert_eq!(
        sb.authorize_sandbox_io(
            pm,
            SandboxIoOp::WriteFile {
                path: "/work/target/pm_out/evil.rs",
                resolved_target: None,
            },
        ),
        SandboxDecision::Deny(SandboxDeny::ProcMacroReadOnly)
    );
    assert_eq!(
        sb.authorize_sandbox_io(
            pm,
            SandboxIoOp::SpawnSubprocess {
                binary_name: "rustc",
                binary_sha256: rustc_sha,
            },
        ),
        SandboxDecision::Deny(SandboxDeny::SubprocessForbidden)
    );
    assert_eq!(
        sb.authorize_sandbox_io(
            pm,
            SandboxIoOp::DnsResolve {
                host: "exfil.example.invalid",
            },
        ),
        SandboxDecision::Deny(SandboxDeny::NetworkForbiddenInBuild)
    );

    // BuildScript: reads crate + dep includes, writes strictly inside OUT_DIR, allowlisted tools only.
    let bs = sb
        .begin_invocation(InvocationSpec {
            ring: ExecutionRing::Ring3,
            kind: MacroExecKind::BuildScript,
            binary_sha256: [0xBBu8; 32],
            crate_src_root: "/work/cranpose-render",
            sysroot_dir: "/sysroot/rust",
            out_dir: Some("/work/target/out"),
            dep_include_roots: &["/work/deps/headers"],
        })
        .unwrap();
    assert_eq!(
        sb.authorize_sandbox_io(
            bs,
            SandboxIoOp::ReadFile {
                path: "/work/deps/headers/shader.h",
                resolved_target: None,
            },
        ),
        SandboxDecision::Allow
    );
    assert_eq!(
        sb.authorize_sandbox_io(
            bs,
            SandboxIoOp::WriteFile {
                path: "/work/target/out/bindings.rs",
                resolved_target: None,
            },
        ),
        SandboxDecision::Allow
    );
    // Sibling prefix `/work/target/out_evil` MUST NOT match `/work/target/out`!
    assert_eq!(
        sb.authorize_sandbox_io(
            bs,
            SandboxIoOp::WriteFile {
                path: "/work/target/out_evil/pwn.rs",
                resolved_target: None,
            },
        ),
        SandboxDecision::Deny(SandboxDeny::PathOutsideAllowedRoots)
    );
    // Symlink inside OUT_DIR escaping to `/cranos/LOCK.KEY` denied!
    assert_eq!(
        sb.authorize_sandbox_io(
            bs,
            SandboxIoOp::WriteFile {
                path: "/work/target/out/link",
                resolved_target: Some("/cranos/LOCK.KEY"),
            },
        ),
        SandboxDecision::Deny(SandboxDeny::SymlinkEscape)
    );
    // Allowlisted SHA-256 tools allowed; tampered digest or non-allowlisted binary denied!
    assert_eq!(
        sb.authorize_sandbox_io(
            bs,
            SandboxIoOp::SpawnSubprocess {
                binary_name: "lld",
                binary_sha256: lld_sha,
            },
        ),
        SandboxDecision::Allow
    );
    assert_eq!(
        sb.authorize_sandbox_io(
            bs,
            SandboxIoOp::SpawnSubprocess {
                binary_name: "lld",
                binary_sha256: [0xFEu8; 32],
            },
        ),
        SandboxDecision::Deny(SandboxDeny::UntrustedToolBinary)
    );
    assert_eq!(
        sb.authorize_sandbox_io(
            bs,
            SandboxIoOp::SpawnSubprocess {
                binary_name: "sh",
                binary_sha256: rustc_sha,
            },
        ),
        SandboxDecision::Deny(SandboxDeny::UntrustedToolBinary)
    );

    // Valid vs escaping `cargo:` build-script directives.
    assert_eq!(
        sb.authorize_sandbox_io(
            bs,
            SandboxIoOp::EmitCargoDirective {
                directive: "cargo:rustc-link-search=native=/work/target/out",
            },
        ),
        SandboxDecision::Allow
    );
    assert_eq!(
        sb.authorize_sandbox_io(
            bs,
            SandboxIoOp::EmitCargoDirective {
                directive: "cargo::rerun-if-changed=/work/cranpose-render/build.rs",
            },
        ),
        SandboxDecision::Allow
    );
    assert_eq!(
        sb.authorize_sandbox_io(
            bs,
            SandboxIoOp::EmitCargoDirective {
                directive: "cargo:rustc-link-search=native=/etc",
            },
        ),
        SandboxDecision::Deny(SandboxDeny::DirectiveEscapesSandbox)
    );
    assert_eq!(
        sb.authorize_sandbox_io(
            bs,
            SandboxIoOp::EmitCargoDirective {
                directive: "cargo:rustc-link-search=/work/target/out/../../esp",
            },
        ),
        SandboxDecision::Deny(SandboxDeny::DirectiveEscapesSandbox)
    );

    // Deterministic environment scrubber strips host secrets and produces order-independent SHA-256!
    let scrubbed_1 = scrub_build_env(
        &[
            ("CARGO_PKG_NAME", "cranpose-macros"),
            ("CARGO_PKG_VERSION", "0.33.1"),
            ("TARGET", "x86_64-cranos"),
            ("OPT_LEVEL", "3"),
            ("CARGO_FEATURE_ALLOC", "1"),
            ("HOME", "/home/alice"),
            ("USER", "alice"),
            ("HOSTNAME", "workstation-01"),
            ("SSH_AUTH_SOCK", "/tmp/agent.sock"),
            ("GH_TOKEN", "ghp_super_secret"),
            ("PATH", "/usr/local/bin:/usr/bin"),
        ],
        true,
        DEFAULT_SOURCE_DATE_EPOCH,
    );
    let scrubbed_2 = scrub_build_env(
        &[
            ("CARGO_FEATURE_ALLOC", "1"),
            ("OPT_LEVEL", "3"),
            ("TARGET", "x86_64-cranos"),
            ("CARGO_PKG_VERSION", "0.33.1"),
            ("CARGO_PKG_NAME", "cranpose-macros"),
            ("HOME", "/home/bob"),
            ("USER", "bob"),
            ("AWS_SECRET_ACCESS_KEY", "secret-xyz"),
        ],
        true,
        DEFAULT_SOURCE_DATE_EPOCH,
    );
    assert_eq!(scrubbed_1.digest, scrubbed_2.digest);
    assert_eq!(scrubbed_1.stripped_count, 6);
    assert_eq!(scrubbed_2.stripped_count, 3);
    assert_eq!(
        scrubbed_1.vars.get("SOURCE_DATE_EPOCH").map(String::as_str),
        Some("1700000000")
    );
    for secret_key in [
        "HOME",
        "USER",
        "HOSTNAME",
        "SSH_AUTH_SOCK",
        "GH_TOKEN",
        "PATH",
    ] {
        assert!(!scrubbed_1.vars.contains_key(secret_key));
    }

    assert!(sb.finish_invocation(pm));
    assert!(sb.finish_invocation(bs));
    assert_eq!(sb.stats().active_invocations, 0);
}

#[test]
fn macro_bomb_reclaim_100_cycles_and_content_addressed_cache() {
    let mut sb = ProcMacroSandbox::default();
    let cfg = *sb.config();

    // 100 failed invocations (macro-expansion bomb, OOM, wall-clock timeout) -> 0 leaked slots!
    for i in 0u64..100 {
        let id = sb
            .begin_invocation(InvocationSpec {
                ring: ExecutionRing::Ring3,
                kind: MacroExecKind::ProcMacro,
                binary_sha256: [0x55u8; 32],
                crate_src_root: "/work/cranpose-macros",
                sysroot_dir: "/sysroot/rust",
                out_dir: None,
                dep_include_roots: &[],
            })
            .unwrap();
        assert_eq!(sb.stats().active_invocations, 1);
        let (usage, expected) = match i % 3 {
            0 => (
                ResourceUsageSample {
                    elapsed_wall_ms: DEFAULT_MAX_WALL_MS + 50,
                    peak_memory_mib: 64,
                    output_bytes: 2048,
                },
                SandboxDeny::WallTimeoutExceeded,
            ),
            1 => (
                ResourceUsageSample {
                    elapsed_wall_ms: 100,
                    peak_memory_mib: DEFAULT_MAX_MEMORY_MIB + 1,
                    output_bytes: 2048,
                },
                SandboxDeny::MemoryLimitExceeded,
            ),
            _ => (
                ResourceUsageSample {
                    elapsed_wall_ms: 100,
                    peak_memory_mib: 64,
                    output_bytes: cfg.max_output_bytes() + 1,
                },
                SandboxDeny::OutputBombLimitExceeded,
            ),
        };
        assert_eq!(
            sb.record_resource_usage(id, usage),
            SandboxDecision::Deny(expected)
        );
        // Slot is immediately reclaimed and subsequent use of terminated ID fails closed!
        assert_eq!(sb.stats().active_invocations, 0);
        assert_eq!(
            sb.authorize_sandbox_io(
                id,
                SandboxIoOp::ReadFile {
                    path: "/work/cranpose-macros/src/lib.rs",
                    resolved_target: None,
                },
            ),
            SandboxDecision::Deny(SandboxDeny::UnknownInvocation)
        );
    }
    assert_eq!(sb.stats().quota_terminations, 100);
    assert_eq!(sb.stats().active_invocations, 0);

    // Content-addressed cache hit, miss on binary/input/env change, and bomb-size insert rejection!
    let key = ExpansionCacheKey {
        macro_elf_sha256: [0xA1u8; 32],
        input_tokens_sha256: [0xB2u8; 32],
        env_digest: DeterministicEnvDigest([0xC3u8; 32]),
    };
    assert_eq!(sb.lookup_expansion(&key, 1), None);
    assert_eq!(
        sb.store_expansion(key, [0xD4u8; 32], cfg.max_output_bytes() + 1, 2),
        Err(SandboxError::OutputExceedsQuota)
    );
    sb.store_expansion(key, [0xD4u8; 32], 12_345, 3).unwrap();
    assert_eq!(
        sb.lookup_expansion(&key, 4),
        Some(ExpansionCacheHit {
            output_tokens_sha256: [0xD4u8; 32],
            output_bytes: 12_345,
        })
    );
    // Changing macro ELF, input tokens, or env digest misses cleanly.
    assert_eq!(
        sb.lookup_expansion(
            &ExpansionCacheKey {
                macro_elf_sha256: [0xA2u8; 32],
                ..key
            },
            5,
        ),
        None
    );
    assert_eq!(
        sb.lookup_expansion(
            &ExpansionCacheKey {
                input_tokens_sha256: [0xB3u8; 32],
                ..key
            },
            6,
        ),
        None
    );
    assert_eq!(
        sb.lookup_expansion(
            &ExpansionCacheKey {
                env_digest: DeterministicEnvDigest([0xC4u8; 32]),
                ..key
            },
            7,
        ),
        None
    );
}

#[test]
fn hot_path_zero_allocations_over_5000_io_and_cache_checks() {
    let mut sb = ProcMacroSandbox::default();
    let rustc_sha = [0x77u8; 32];
    sb.allow_toolchain_binary(AllowedToolchainBinary::new("rustc", rustc_sha).unwrap())
        .unwrap();
    let bs = sb
        .begin_invocation(InvocationSpec {
            ring: ExecutionRing::Ring3,
            kind: MacroExecKind::BuildScript,
            binary_sha256: [0x66u8; 32],
            crate_src_root: "/work/cranpose-macros",
            sysroot_dir: "/sysroot/rust",
            out_dir: Some("/work/target/out"),
            dep_include_roots: &["/work/deps/inc"],
        })
        .unwrap();

    let key = ExpansionCacheKey {
        macro_elf_sha256: [0x11u8; 32],
        input_tokens_sha256: [0x22u8; 32],
        env_digest: DeterministicEnvDigest([0x33u8; 32]),
    };
    sb.store_expansion(key, [0x44u8; 32], 4096, 1).unwrap();

    // Touch thread-local storage before activating strict zero-allocation tracking.
    TRACK_THIS_THREAD.with(|active| active.set(false));
    let before_calls = TRACKED_ALLOC_CALLS.load(Ordering::SeqCst);
    let before_bytes = TRACKED_ALLOC_BYTES.load(Ordering::SeqCst);

    TRACK_THIS_THREAD.with(|active| active.set(true));
    let mut cache_hits = 0u32;
    for i in 0u64..5_000 {
        match i % 5 {
            0 => {
                let res = sb.authorize_sandbox_io(
                    bs,
                    SandboxIoOp::ReadFile {
                        path: "/work/cranpose-macros/src/lib.rs",
                        resolved_target: None,
                    },
                );
                assert_eq!(res, SandboxDecision::Allow);
            }
            1 => {
                let res = sb.authorize_sandbox_io(
                    bs,
                    SandboxIoOp::WriteFile {
                        path: "/work/target/out/gen.rs",
                        resolved_target: None,
                    },
                );
                assert_eq!(res, SandboxDecision::Allow);
            }
            2 => {
                let res = sb.authorize_sandbox_io(bs, SandboxIoOp::OpenNetworkSocket { port: 443 });
                assert_eq!(
                    res,
                    SandboxDecision::Deny(SandboxDeny::NetworkForbiddenInBuild)
                );
            }
            3 => {
                let res = sb.authorize_sandbox_io(
                    bs,
                    SandboxIoOp::ReadRawHostEnv {
                        var_name: "CARGO_PKG_NAME",
                    },
                );
                assert_eq!(res, SandboxDecision::Allow);
            }
            _ => {
                if sb.lookup_expansion(&key, i + 10).is_some() {
                    cache_hits += 1;
                }
            }
        }
    }
    TRACK_THIS_THREAD.with(|active| active.set(false));

    let alloc_calls = TRACKED_ALLOC_CALLS.load(Ordering::SeqCst) - before_calls;
    let alloc_bytes = TRACKED_ALLOC_BYTES.load(Ordering::SeqCst) - before_bytes;
    assert_eq!(cache_hits, 1_000);
    assert_eq!(
        alloc_calls, 0,
        "hot-path sandbox IO / cache lookup allocated {alloc_calls} times ({alloc_bytes} bytes)"
    );
    assert_eq!(alloc_bytes, 0);
}

#[test]
fn adversarial_1600_escape_probes_and_crnpmx01_codec_tamper() {
    let mut sb = ProcMacroSandbox::default();
    let rustc_sha = [0x42u8; 32];
    sb.allow_toolchain_binary(AllowedToolchainBinary::new("rustc", rustc_sha).unwrap())
        .unwrap();

    let pm = sb
        .begin_invocation(InvocationSpec {
            ring: ExecutionRing::Ring3,
            kind: MacroExecKind::ProcMacro,
            binary_sha256: [0x12u8; 32],
            crate_src_root: "/work/cranpose-macros",
            sysroot_dir: "/sysroot/rust",
            out_dir: None,
            dep_include_roots: &[],
        })
        .unwrap();
    let bs = sb
        .begin_invocation(InvocationSpec {
            ring: ExecutionRing::Ring3,
            kind: MacroExecKind::BuildScript,
            binary_sha256: [0x34u8; 32],
            crate_src_root: "/work/cranos-kernel",
            sysroot_dir: "/sysroot/rust",
            out_dir: Some("/work/target/out"),
            dep_include_roots: &[],
        })
        .unwrap();

    let mut tested = 0u32;
    let mut denied = 0u32;
    for i in 0u32..1_600 {
        tested += 1;
        let decision = match i % 8 {
            // 0: Network exfiltration (socket / DNS / HTTP).
            0 => match (i / 8) % 3 {
                0 => sb.authorize_sandbox_io(pm, SandboxIoOp::OpenNetworkSocket { port: 80 }),
                1 => sb.authorize_sandbox_io(
                    bs,
                    SandboxIoOp::DnsResolve {
                        host: "evil.example.invalid",
                    },
                ),
                _ => sb.authorize_sandbox_io(
                    bs,
                    SandboxIoOp::HttpRequest {
                        host: "evil.example.invalid",
                    },
                ),
            },
            // 1: Traversal / NUL / bidi override path injection.
            1 => {
                let bad_path = match (i / 8) % 4 {
                    0 => "/work/target/out/../../etc/shadow",
                    1 => "/work/target/out/bad\0file",
                    2 => "/work/target/out/bidi\u{202E}rs",
                    _ => "/work/target/out\\..\\etc",
                };
                sb.authorize_sandbox_io(
                    bs,
                    SandboxIoOp::WriteFile {
                        path: bad_path,
                        resolved_target: None,
                    },
                )
            }
            // 2: Symlink escaping OUT_DIR or crate source to sensitive OS secrets.
            2 => sb.authorize_sandbox_io(
                bs,
                SandboxIoOp::ReadFile {
                    path: "/work/cranos-kernel/src/sym",
                    resolved_target: Some("/cranos/LOCK.KEY"),
                },
            ),
            // 3: ProcMacro attempting write anywhere.
            3 => sb.authorize_sandbox_io(
                pm,
                SandboxIoOp::WriteFile {
                    path: "/work/cranpose-macros/src/backdoor.rs",
                    resolved_target: None,
                },
            ),
            // 4: Subprocess escape (ProcMacro spawning rustc OR BuildScript spawning untrusted binary).
            4 => {
                if i % 16 == 4 {
                    sb.authorize_sandbox_io(
                        pm,
                        SandboxIoOp::SpawnSubprocess {
                            binary_name: "rustc",
                            binary_sha256: rustc_sha,
                        },
                    )
                } else {
                    sb.authorize_sandbox_io(
                        bs,
                        SandboxIoOp::SpawnSubprocess {
                            binary_name: "curl",
                            binary_sha256: [0xEEu8; 32],
                        },
                    )
                }
            }
            // 5: Secret / ambient host env reads.
            5 => {
                let var_name = match (i / 8) % 4 {
                    0 => "GH_TOKEN",
                    1 => "SSH_AUTH_SOCK",
                    2 => "HOME",
                    _ => "PATH",
                };
                sb.authorize_sandbox_io(pm, SandboxIoOp::ReadRawHostEnv { var_name })
            }
            // 6: Escaping `cargo:` directives.
            6 => sb.authorize_sandbox_io(
                bs,
                SandboxIoOp::EmitCargoDirective {
                    directive: "cargo:rustc-link-search=native=/etc",
                },
            ),
            // 7: Sensitive host reads (`/esp`, `/home`, `/cranos/LOCK.KEY`).
            _ => {
                let target = match (i / 8) % 3 {
                    0 => "/cranos/LOCK.KEY",
                    1 => "/esp/EFI/BOOT/BOOTX64.EFI",
                    _ => "/home/owner/.ssh/id_ed25519",
                };
                sb.authorize_sandbox_io(
                    bs,
                    SandboxIoOp::ReadFile {
                        path: target,
                        resolved_target: None,
                    },
                )
            }
        };
        assert!(
            matches!(decision, SandboxDecision::Deny(_)),
            "adversarial escape probe #{i} was not denied: {decision:?}"
        );
        denied += 1;
    }
    assert_eq!(tested, 1_600);
    assert_eq!(denied, 1_600);

    // CRNPMX01 round-trip + every-byte single-bit tamper rejection!
    let custom = ProcMacroSandboxConfig {
        max_wall_ms: 15_000,
        max_memory_mib: 512,
        max_output_kib: DEFAULT_MAX_OUTPUT_KIB * 2,
        max_cargo_directives: 256,
        allow_build_script_subproc: false,
        strict_env_scrubbing: true,
        source_date_epoch: 1_750_000_000,
    };
    let encoded = encode_policy(&custom).expect("encode CRNPMX01");
    assert_eq!(&encoded[..8], &PROC_MACRO_SANDBOX_MAGIC);
    assert_eq!(decode_policy(&encoded), Ok(custom));

    for idx in 0..encoded.len() {
        let mut flipped = encoded.clone();
        flipped[idx] ^= 0x01;
        assert!(
            decode_policy(&flipped).is_err(),
            "CRNPMX01 byte {idx} bit flip was not rejected"
        );
        let (fallback, was_corrupt) = decode_policy_or_default(&flipped);
        assert!(was_corrupt);
        assert_eq!(fallback, ProcMacroSandboxConfig::default());
    }
    assert_eq!(
        decode_policy(&encoded[..10]),
        Err(SandboxCodecError::Truncated)
    );
}

#[test]
fn selftest_report_passes_all_proc_macro_sandbox_gates() {
    let report = run_selftest();
    assert!(
        report.passed,
        "proc_macro_sandbox selftest failed: {report:?}"
    );
    assert!(report.fs_and_ring_jail_verified);
    assert!(report.env_scrub_determinism_verified);
    assert!(report.bomb_and_quota_reclaim_verified);
    assert!(report.expansion_cache_verified);
    assert!(report.adversarial_probes_tested >= 1_500);
    assert_eq!(
        report.adversarial_probes_denied,
        report.adversarial_probes_tested
    );
    assert_eq!(report.unauthorized_escapes, 0);
    assert_eq!(report.leaked_invocation_slots, 0);
    assert!(report.codec_roundtrip_verified);
}
