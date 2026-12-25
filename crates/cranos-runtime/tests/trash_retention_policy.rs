use core::alloc::{GlobalAlloc, Layout};
use core::cell::Cell;
use core::sync::atomic::{AtomicUsize, Ordering};
use std::alloc::System;

use cranos_runtime::trash_retention_policy::{
    RestoreDecision, TRASH_CODEC_MAGIC, TrashEngine, TrashEntryId, TrashError, TrashPolicyConfig,
    TrashPrincipal, VolumeId, VolumePolicySpec, is_protected_system_path, run_selftest,
};

struct CountingAlloc;

static THREAD_ALLOC_CALLS: AtomicUsize = AtomicUsize::new(0);
static THREAD_ALLOC_BYTES: AtomicUsize = AtomicUsize::new(0);

std::thread_local! {
    static TRACK_THIS_THREAD: Cell<bool> = const { Cell::new(false) };
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        TRACK_THIS_THREAD.with(|active| {
            if active.get() {
                THREAD_ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
                THREAD_ALLOC_BYTES.fetch_add(layout.size(), Ordering::Relaxed);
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
                THREAD_ALLOC_CALLS.fetch_add(1, Ordering::Relaxed);
                THREAD_ALLOC_BYTES.fetch_add(new_size, Ordering::Relaxed);
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL_COUNTING_ALLOC: CountingAlloc = CountingAlloc;

#[test]
fn protected_system_path_shield_and_normalization() {
    for protected in [
        "/",
        "///",
        "vol0:/",
        "/esp",
        "/ESP/",
        "/esp/EFI/cranos/cranos.efi",
        "esp:/efi//CRANOS/anything.bin",
        "/cranos",
        "/cranos/snapshots.img",
        "vol0:/CRANOS/SNAPSHOTS.IMG/",
        "/cranos/LOCK.KEY",
        "/cranos/lock.key",
        "/cranos/STORE.KEY",
        "/cranos/LINUX.CFG",
        "/STORAGE.CPO",
        "/data/cranos.efi",
        "/home/user/.Trash/nested",
        "/docs/../secrets",
        "/docs/./file",
        "/docs/bad\0name",
        "/docs/\u{202E}txt.exe",
        "/docs/win\\slash",
    ] {
        assert!(
            is_protected_system_path(protected),
            "expected `{protected}` to be shielded"
        );
    }

    for normal in [
        "/home/alice/report.pdf",
        "/data/photos/lock_photo.jpg",
        "vol1:/projects/cranos/README.md",
        "/games/steam/save.dat",
    ] {
        assert!(
            !is_protected_system_path(normal),
            "expected `{normal}` to be allowed"
        );
    }
}

#[test]
fn same_volume_collision_safe_restore_isolation_and_retention_quota() {
    let vol1 = VolumeId(1);
    let vol2 = VolumeId(2);
    let mut engine = TrashEngine::new();
    engine
        .register_volume(VolumePolicySpec {
            id: vol1,
            max_trash_bytes_override: Some(10_000),
            read_only: false,
        })
        .unwrap();
    engine
        .register_volume(VolumePolicySpec::writable(vol2))
        .unwrap();

    // Same-volume trash and collision-safe restore when original path is clear vs occupied.
    let (id1, _) = engine
        .move_to_trash(
            TrashPrincipal::NativeApp(10),
            vol1,
            "/docs//draft.txt",
            3_000,
            1_000_000,
            [0x11; 32],
        )
        .unwrap();
    assert_eq!(
        engine.plan_restore(TrashPrincipal::NativeApp(10), id1, vol1, false),
        Ok(RestoreDecision::RestoreToOriginal {
            volume_id: vol1,
            target_path: String::from("/docs/draft.txt"),
        })
    );
    // Cross-volume restore strictly forbidden.
    assert_eq!(
        engine.plan_restore(TrashPrincipal::NativeApp(10), id1, vol2, false),
        Err(TrashError::CrossVolumeRestoreForbidden)
    );
    // Original path occupied -> collision-safe suffix preserves both newer file and restored file.
    assert_eq!(
        engine.commit_restore(TrashPrincipal::NativeApp(10), id1, vol1, true),
        Ok(RestoreDecision::RestoreWithSuffix {
            volume_id: vol1,
            restored_path: String::from("/docs/draft.restored-1.txt"),
        })
    );

    // Cross-principal isolation: Container(1) vs Container(2) vs NativeApp vs HostOwner.
    let (c1_id, _) = engine
        .move_to_trash(
            TrashPrincipal::Container(1),
            vol1,
            "/work/secret.bin",
            4_000,
            2_000_000,
            [0x22; 32],
        )
        .unwrap();
    let (host_id, _) = engine
        .move_to_trash(
            TrashPrincipal::HostOwner,
            vol1,
            "/owner/notes.md",
            4_000,
            2_000_100,
            [0x33; 32],
        )
        .unwrap();
    assert_eq!(engine.list_entries(TrashPrincipal::Container(1)).len(), 1);
    assert_eq!(engine.list_entries(TrashPrincipal::Container(2)).len(), 0);
    assert_eq!(
        engine.plan_restore(TrashPrincipal::Container(2), c1_id, vol1, false),
        Err(TrashError::CrossPrincipalAccessDenied)
    );
    assert_eq!(
        engine.delete_entry(TrashPrincipal::Container(2), host_id),
        Err(TrashError::CrossPrincipalAccessDenied)
    );
    assert_eq!(
        engine.empty_all_trash(TrashPrincipal::Container(1), None, true),
        Err(TrashError::CrossPrincipalAccessDenied)
    );

    // Quota auto-prune: adding 5,000 bytes (4k + 4k + 5k > 10k) evicts oldest entry (c1_id).
    let (c2_id, prune1) = engine
        .move_to_trash(
            TrashPrincipal::Container(2),
            vol1,
            "/c2/blob.bin",
            5_000,
            2_000_200,
            [0x44; 32],
        )
        .unwrap();
    assert_eq!(prune1.quota_pruned, vec![c1_id]);
    assert_eq!(engine.volume_used_bytes(vol1), 9_000);

    // Retention expiry: advancing 30 days expires both remaining entries cleanly.
    let expired = engine.apply_retention_and_quota_prune(2_000_200 + 30 * 86_400);
    assert!(expired.expired_pruned.contains(&host_id) && expired.expired_pruned.contains(&c2_id));
    assert_eq!(engine.volume_used_bytes(vol1), 0);

    // Lock screen & explicit confirmation guards on empty_all_trash.
    let (id3, _) = engine
        .move_to_trash(
            TrashPrincipal::HostOwner,
            vol2,
            "/tmp/keep",
            512,
            3_000_000,
            [0x55; 32],
        )
        .unwrap();
    engine.set_lock_screen_active(true);
    assert_eq!(
        engine.empty_all_trash(TrashPrincipal::HostOwner, None, true),
        Err(TrashError::LockedScreenBlocked)
    );
    engine.set_lock_screen_active(false);
    assert_eq!(
        engine.empty_all_trash(TrashPrincipal::HostOwner, None, false),
        Err(TrashError::OwnerConfirmationRequired)
    );
    let emptied = engine
        .empty_all_trash(TrashPrincipal::HostOwner, Some(vol2), true)
        .unwrap();
    assert_eq!(emptied.explicit_purged, vec![id3]);
}

#[test]
fn adversarial_1200_probes_codec_tamper_and_zero_alloc_hot_path() {
    let vol1 = VolumeId(1);
    let mut engine = TrashEngine::new();
    engine
        .register_volume(VolumePolicySpec {
            id: vol1,
            max_trash_bytes_override: Some(1_000_000),
            read_only: false,
        })
        .unwrap();

    let (owner_entry, _) = engine
        .move_to_trash(
            TrashPrincipal::HostOwner,
            vol1,
            "/owner/key_doc.txt",
            1_024,
            1_000,
            [0xAA; 32],
        )
        .unwrap();
    let (c1_entry, _) = engine
        .move_to_trash(
            TrashPrincipal::Container(1),
            vol1,
            "/app/data.db",
            2_048,
            1_001,
            [0xBB; 32],
        )
        .unwrap();

    let shielded_paths = [
        "/",
        "/esp/EFI/cranos/cranos.efi",
        "vol0:/cranos/SNAPSHOTS.IMG",
        "/cranos/lock.key/",
        "/cranos/STORE.KEY",
        "/cranos/LINUX.CFG",
        "/STORAGE.CPO",
        "/dir/../escape",
        "/dir/ctrl\nfile",
        "/dir/\u{202E}bidi.txt",
    ];

    // 1,200 adversarial probes across protected paths, traversal/bidi, cross-container, and lock bypasses.
    let mut denied = 0usize;
    engine.set_lock_screen_active(true);
    for round in 0..400usize {
        // A. Protected/malformed path trash attempts -> 100% denied.
        let p = shielded_paths[round % shielded_paths.len()];
        if engine
            .authorize_trash_op(
                TrashPrincipal::Container((round % 5 + 1) as u32),
                vol1,
                p,
                128,
            )
            .is_err()
        {
            denied += 1;
        }

        // B. Cross-container restore/delete attacks -> 100% denied.
        let attacker = TrashPrincipal::Container(((round % 8) + 2) as u32);
        let target = if round % 2 == 0 {
            owner_entry
        } else {
            c1_entry
        };
        if engine.plan_restore(attacker, target, vol1, false).is_err() {
            denied += 1;
        }

        // C. Lock-screen / unprivileged empty_all_trash bypass attempts -> 100% denied.
        let caller = if round % 2 == 0 {
            TrashPrincipal::HostOwner
        } else {
            attacker
        };
        if engine.empty_all_trash(caller, None, true).is_err() {
            denied += 1;
        }
    }
    assert_eq!(
        denied, 1_200,
        "all 1,200 adversarial probes must fail closed"
    );
    engine.set_lock_screen_active(false);

    // Zero heap allocations verified over 5,000 hot-path protected-path + authorization checks.
    assert!(!is_protected_system_path("/home/alice/warm.txt"));
    THREAD_ALLOC_CALLS.store(0, Ordering::SeqCst);
    THREAD_ALLOC_BYTES.store(0, Ordering::SeqCst);
    TRACK_THIS_THREAD.with(|f| f.set(true));

    for idx in 0..5_000usize {
        let protected = if idx % 3 == 0 {
            is_protected_system_path("/cranos/SNAPSHOTS.IMG")
        } else {
            is_protected_system_path("/home/alice/document.txt")
        };
        if idx % 3 == 0 {
            assert!(protected);
        } else {
            assert!(!protected);
            engine
                .authorize_trash_op(
                    TrashPrincipal::Container(1),
                    vol1,
                    "/home/alice/document.txt",
                    4_096,
                )
                .unwrap();
        }
    }

    TRACK_THIS_THREAD.with(|f| f.set(false));
    let calls = THREAD_ALLOC_CALLS.load(Ordering::SeqCst);
    let bytes = THREAD_ALLOC_BYTES.load(Ordering::SeqCst);
    assert_eq!(calls, 0, "expected 0 heap alloc calls, got {calls}");
    assert_eq!(bytes, 0, "expected 0 heap alloc bytes, got {bytes}");

    // CRNTRH01 codec round-trip + every-byte bit-flip tamper rejection.
    let cfg = TrashPolicyConfig {
        trash_enabled: true,
        retention_days: 45,
        max_trash_mib_per_volume: 2_048,
        auto_prune_on_quota: false,
        require_confirm_empty: true,
        block_empty_while_locked: true,
    };
    let enc = cfg.encode().unwrap();
    assert_eq!(&enc[..8], TRASH_CODEC_MAGIC);
    assert_eq!(TrashPolicyConfig::decode(&enc), Ok(cfg));

    for i in 0..enc.len() {
        let mut bad = enc;
        bad[i] ^= 0x01;
        assert!(TrashPolicyConfig::decode(&bad).is_err());
        assert_eq!(
            TrashPolicyConfig::decode_or_default(&bad),
            TrashPolicyConfig::default_const()
        );
    }
    assert_eq!(
        TrashPolicyConfig::decode(&enc[..20]),
        Err(TrashError::InvalidCodecLength)
    );

    let report = run_selftest();
    assert!(report.ok, "selftest failed: {}", report.to_json());
    let _ = TrashEntryId(1);
}
