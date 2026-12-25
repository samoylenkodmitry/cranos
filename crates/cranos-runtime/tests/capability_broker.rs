use core::alloc::{GlobalAlloc, Layout};
use core::cell::Cell;
use std::alloc::System;

use cranos_runtime::capability_broker::{
    CapError, CapHandle, CapRights, CapabilityBroker, CapabilityPolicy, DelegateRequest,
    MAX_CAP_SLOTS, MAX_DELEGATION_DEPTH, MintRequest, POLICY_CODEC_MAGIC, PrincipalClass,
    PrincipalClassPolicy, PrincipalId, ResourceKind, run_selftest,
};

thread_local! {
    static TRACK_THIS_THREAD: Cell<bool> = const { Cell::new(false) };
    static THREAD_ALLOC_CALLS: Cell<usize> = const { Cell::new(0) };
    static THREAD_ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

struct CountingAlloc;

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        TRACK_THIS_THREAD.with(|active| {
            if active.get() {
                THREAD_ALLOC_CALLS.with(|c| c.set(c.get() + 1));
                THREAD_ALLOC_BYTES.with(|b| b.set(b.get() + layout.size()));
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
                THREAD_ALLOC_CALLS.with(|c| c.set(c.get() + 1));
                THREAD_ALLOC_BYTES.with(|b| b.set(b.get() + new_size));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static GLOBAL_COUNTING_ALLOC: CountingAlloc = CountingAlloc;

#[test]
fn root_mint_multilevel_attenuating_delegation_and_check_access() {
    let mut broker = CapabilityBroker::new();
    let svc = PrincipalId::SystemService(1);
    let app = PrincipalId::NativeApp(2);
    let bridge = PrincipalId::ContainerBridge(3);
    let worker = PrincipalId::CompilerWorker(4);

    // Non-root cannot mint root handles.
    assert_eq!(
        broker.mint_root(MintRequest {
            caller: svc,
            owner: svc,
            resource: ResourceKind::FileSubtree(0xCAFE),
            rights: CapRights::READ,
            expires_ms: Some(10_000),
            now_ms: 0,
        }),
        Err(CapError::RootAuthorityRequired)
    );

    // Mint root across all 8 resource kinds to verify complete resource support.
    let resources = [
        ResourceKind::FileSubtree(0x1001),
        ResourceKind::GpuSubmitChannel(2),
        ResourceKind::AudioStream(3),
        ResourceKind::NetworkEgress(4),
        ResourceKind::UsbDevice(5),
        ResourceKind::DisplaySurface(6),
        ResourceKind::IpcEndpoint(7),
        ResourceKind::BuildWorkspace(8),
    ];
    for &res in &resources {
        let h = broker
            .mint_root(MintRequest {
                caller: PrincipalId::KernelRoot,
                owner: svc,
                resource: res,
                rights: CapRights::READ | CapRights::INSPECT,
                expires_ms: Some(50_000),
                now_ms: 0,
            })
            .expect("mint resource");
        assert_eq!(
            broker.check_access(svc, h, CapRights::READ | CapRights::INSPECT, 10),
            Ok(res)
        );
    }

    // Multi-level attenuating delegation: root(0) -> app(1) -> bridge(2) -> worker(3).
    // Give CompilerWorker depth 4 so depth 3 is permitted in this chain test.
    let mut pol = broker.policy();
    let mut cw_pol = pol.for_class(PrincipalClass::CompilerWorker);
    cw_pol.max_delegation_depth = 4;
    pol.set_class_policy(PrincipalClass::CompilerWorker, cw_pol)
        .unwrap();
    broker.set_policy(pol);

    let h0 = broker
        .mint_root(MintRequest {
            caller: PrincipalId::KernelRoot,
            owner: svc,
            resource: ResourceKind::BuildWorkspace(77),
            rights: CapRights::ALL,
            expires_ms: Some(100_000),
            now_ms: 100,
        })
        .expect("mint root");
    let h1 = broker
        .delegate(DelegateRequest {
            caller: svc,
            parent: h0,
            recipient: app,
            rights: CapRights::READ | CapRights::WRITE | CapRights::EXECUTE | CapRights::DELEGATE,
            expires_ms: Some(50_000),
            now_ms: 200,
        })
        .expect("delegate level 1");
    let h2 = broker
        .delegate(DelegateRequest {
            caller: app,
            parent: h1,
            recipient: bridge,
            rights: CapRights::READ | CapRights::EXECUTE | CapRights::DELEGATE,
            expires_ms: Some(20_000),
            now_ms: 300,
        })
        .expect("delegate level 2");
    let h3 = broker
        .delegate(DelegateRequest {
            caller: bridge,
            parent: h2,
            recipient: worker,
            rights: CapRights::READ,
            expires_ms: Some(10_000),
            now_ms: 400,
        })
        .expect("delegate level 3");

    let info = broker.inspect_handle(worker, h3).expect("inspect leaf");
    assert_eq!(info.depth, 3);
    assert_eq!(info.owner, worker);
    assert_eq!(info.rights, CapRights::READ);
    assert_eq!(info.expires_ms, Some(10_000));

    assert_eq!(
        broker.check_access(worker, h3, CapRights::READ, 9_999),
        Ok(ResourceKind::BuildWorkspace(77))
    );
    assert_eq!(
        broker.check_access(worker, h3, CapRights::EXECUTE, 9_999),
        Err(CapError::InsufficientRights {
            required: CapRights::EXECUTE,
            granted: CapRights::READ,
        })
    );
    // At exact expiry timestamp, handle is expired fail-closed.
    assert_eq!(
        broker.check_access(worker, h3, CapRights::READ, 10_000),
        Err(CapError::HandleExpired)
    );
}

#[test]
fn attenuation_guards_amplification_ttl_depth_delegate_bit_and_quota() {
    let mut broker = CapabilityBroker::new();
    let svc = PrincipalId::SystemService(1);
    let llm = PrincipalId::GeneratedLlmApp(9);
    let worker = PrincipalId::CompilerWorker(3);

    let root = broker
        .mint_root(MintRequest {
            caller: PrincipalId::KernelRoot,
            owner: svc,
            resource: ResourceKind::FileSubtree(1),
            rights: CapRights::READ | CapRights::DELEGATE | CapRights::ADMIN,
            expires_ms: Some(10_000),
            now_ms: 100,
        })
        .expect("mint root");

    // 1. Privilege amplification denied.
    assert_eq!(
        broker.delegate(DelegateRequest {
            caller: svc,
            parent: root,
            recipient: PrincipalId::NativeApp(1),
            rights: CapRights::READ | CapRights::WRITE,
            expires_ms: Some(5_000),
            now_ms: 200,
        }),
        Err(CapError::PrivilegeAmplificationDenied)
    );

    // 2. Forbidden default rights for GeneratedLlmApp / CompilerWorker (ADMIN).
    assert_eq!(
        broker.delegate(DelegateRequest {
            caller: svc,
            parent: root,
            recipient: llm,
            rights: CapRights::READ | CapRights::ADMIN,
            expires_ms: Some(5_000),
            now_ms: 200,
        }),
        Err(CapError::RightForbiddenForPrincipalClass {
            class: PrincipalClass::GeneratedLlmApp,
            forbidden: CapRights::ADMIN,
        })
    );
    assert_eq!(
        broker.delegate(DelegateRequest {
            caller: svc,
            parent: root,
            recipient: worker,
            rights: CapRights::ADMIN,
            expires_ms: Some(5_000),
            now_ms: 200,
        }),
        Err(CapError::RightForbiddenForPrincipalClass {
            class: PrincipalClass::CompilerWorker,
            forbidden: CapRights::ADMIN,
        })
    );

    // 3. TTL extension past parent expiry or omitting expiry when parent has one denied.
    assert_eq!(
        broker.delegate(DelegateRequest {
            caller: svc,
            parent: root,
            recipient: llm,
            rights: CapRights::READ,
            expires_ms: Some(10_001),
            now_ms: 200,
        }),
        Err(CapError::TtlExtensionDenied)
    );
    assert_eq!(
        broker.delegate(DelegateRequest {
            caller: svc,
            parent: root,
            recipient: llm,
            rights: CapRights::READ,
            expires_ms: None,
            now_ms: 200,
        }),
        Err(CapError::TtlExtensionDenied)
    );

    // 4. Missing DELEGATE right prevents further delegation.
    let no_del = broker
        .delegate(DelegateRequest {
            caller: svc,
            parent: root,
            recipient: llm,
            rights: CapRights::READ,
            expires_ms: Some(5_000),
            now_ms: 200,
        })
        .expect("mint leaf without DELEGATE");
    assert_eq!(
        broker.delegate(DelegateRequest {
            caller: llm,
            parent: no_del,
            recipient: worker,
            rights: CapRights::READ,
            expires_ms: Some(4_000),
            now_ms: 250,
        }),
        Err(CapError::DelegationForbidden)
    );

    // 5. Delegation depth ceiling (`depth < MAX_DELEGATION_DEPTH == 8`, depths 0..=7 allowed, 8 denied).
    let mut cur_handle = root;
    let mut cur_owner = svc;
    for hop in 1..MAX_DELEGATION_DEPTH {
        let next_owner = PrincipalId::SystemService(100 + u32::from(hop));
        cur_handle = broker
            .delegate(DelegateRequest {
                caller: cur_owner,
                parent: cur_handle,
                recipient: next_owner,
                rights: CapRights::READ | CapRights::DELEGATE,
                expires_ms: Some(9_000 - u64::from(hop) * 100),
                now_ms: 300,
            })
            .expect("depth < 8 must succeed");
        assert_eq!(
            broker.inspect_handle(next_owner, cur_handle).unwrap().depth,
            hop
        );
        cur_owner = next_owner;
    }
    assert_eq!(
        broker.delegate(DelegateRequest {
            caller: cur_owner,
            parent: cur_handle,
            recipient: PrincipalId::SystemService(999),
            rights: CapRights::READ,
            expires_ms: Some(5_000),
            now_ms: 300,
        }),
        Err(CapError::MaxDelegationDepthExceeded)
    );

    // 6. Per-principal active cap quota (`GeneratedLlmApp` default = 16; already holds `no_del` = 1).
    let mut llm_handles = vec![no_del];
    for _ in 1..16 {
        let h = broker
            .delegate(DelegateRequest {
                caller: svc,
                parent: root,
                recipient: llm,
                rights: CapRights::READ,
                expires_ms: Some(5_000),
                now_ms: 300,
            })
            .expect("within quota");
        llm_handles.push(h);
    }
    assert_eq!(broker.active_caps_for(llm), 16);
    assert_eq!(
        broker.delegate(DelegateRequest {
            caller: svc,
            parent: root,
            recipient: llm,
            rights: CapRights::READ,
            expires_ms: Some(5_000),
            now_ms: 300,
        }),
        Err(CapError::PrincipalQuotaExceeded)
    );
    // Revoking one frees quota cleanly.
    assert_eq!(broker.revoke_tree(llm, llm_handles[0]), Ok(1));
    assert!(
        broker
            .delegate(DelegateRequest {
                caller: svc,
                parent: root,
                recipient: llm,
                rights: CapRights::READ,
                expires_ms: Some(5_000),
                now_ms: 300,
            })
            .is_ok()
    );
}

#[test]
fn instant_transitive_tree_revocation_and_generation_reuse_guard() {
    let mut broker = CapabilityBroker::new();
    let p0 = PrincipalId::SystemService(1);
    let p1 = PrincipalId::SystemService(2);
    let p2 = PrincipalId::NativeApp(3);
    let p3 = PrincipalId::NativeApp(4);
    let p4 = PrincipalId::ContainerBridge(5);
    let bystander = PrincipalId::NativeApp(99);

    // Build a 5-level branching tree (root + 4 descendant levels = 6 handles total).
    let h0 = broker
        .mint_root(MintRequest {
            caller: PrincipalId::KernelRoot,
            owner: p0,
            resource: ResourceKind::GpuSubmitChannel(1),
            rights: CapRights::READ | CapRights::WRITE | CapRights::DELEGATE,
            expires_ms: Some(50_000),
            now_ms: 0,
        })
        .unwrap();
    let h1a = broker
        .delegate(DelegateRequest {
            caller: p0,
            parent: h0,
            recipient: p1,
            rights: CapRights::READ | CapRights::DELEGATE,
            expires_ms: Some(40_000),
            now_ms: 1,
        })
        .unwrap();
    let h1b = broker
        .delegate(DelegateRequest {
            caller: p0,
            parent: h0,
            recipient: p2,
            rights: CapRights::READ,
            expires_ms: Some(40_000),
            now_ms: 1,
        })
        .unwrap();
    let h2 = broker
        .delegate(DelegateRequest {
            caller: p1,
            parent: h1a,
            recipient: p2,
            rights: CapRights::READ | CapRights::DELEGATE,
            expires_ms: Some(30_000),
            now_ms: 2,
        })
        .unwrap();
    let h3 = broker
        .delegate(DelegateRequest {
            caller: p2,
            parent: h2,
            recipient: p3,
            rights: CapRights::READ | CapRights::DELEGATE,
            expires_ms: Some(20_000),
            now_ms: 3,
        })
        .unwrap();
    let h4 = broker
        .delegate(DelegateRequest {
            caller: p3,
            parent: h3,
            recipient: p4,
            rights: CapRights::READ,
            expires_ms: Some(10_000),
            now_ms: 4,
        })
        .unwrap();

    // Unrelated principal and child cannot revoke parent.
    assert_eq!(
        broker.revoke_tree(bystander, h0),
        Err(CapError::UnauthorizedPrincipal)
    );
    assert_eq!(
        broker.revoke_tree(p4, h0),
        Err(CapError::UnauthorizedPrincipal)
    );

    // Revoking root instantly revokes all 6 handles across all 4 descendant levels.
    assert_eq!(broker.revoke_tree(p0, h0), Ok(6));
    assert_eq!(broker.active_cap_count(), 0);
    assert_eq!(broker.free_slot_count(), MAX_CAP_SLOTS);

    let revoked_pairs = [(p0, h0), (p1, h1a), (p2, h1b), (p2, h2), (p3, h3), (p4, h4)];
    for &(owner, handle) in &revoked_pairs {
        assert_eq!(
            broker.check_access(owner, handle, CapRights::READ, 50),
            Err(CapError::InvalidOrStaleHandle)
        );
    }

    // Re-mint 6 fresh handles directly into the exact same freed slots and verify generation bump
    // prevents any stale handle from resurrecting access!
    let mut fresh_handles = Vec::new();
    for &(owner, old_handle) in &revoked_pairs {
        let new_h = broker
            .mint_root(MintRequest {
                caller: PrincipalId::KernelRoot,
                owner,
                resource: ResourceKind::GpuSubmitChannel(1),
                rights: CapRights::READ,
                expires_ms: Some(50_000),
                now_ms: 60,
            })
            .unwrap();
        assert_eq!(
            broker.check_access(owner, new_h, CapRights::READ, 70),
            Ok(ResourceKind::GpuSubmitChannel(1))
        );
        fresh_handles.push((owner, new_h, old_handle));
    }
    // At least one fresh handle reuses the exact slot of an old handle with bumped generation.
    assert!(fresh_handles.iter().any(|(_, new_h, _)| {
        revoked_pairs
            .iter()
            .any(|(_, old_h)| old_h.slot == new_h.slot && new_h.generation > old_h.generation)
    }));
    // Every single old handle STILL fails closed even though its slot is now occupied again!
    for &(owner, old_handle) in &revoked_pairs {
        assert_eq!(
            broker.check_access(owner, old_handle, CapRights::READ, 70),
            Err(CapError::InvalidOrStaleHandle)
        );
    }
}

#[test]
fn principal_teardown_zero_leak_100_cycle_churn() {
    let mut broker = CapabilityBroker::new();
    let mut previous_handles: Vec<(PrincipalId, CapHandle)> = Vec::new();

    // Non-root cannot revoke principals; KernelRoot cannot be revoked.
    assert_eq!(
        broker.revoke_principal(PrincipalId::NativeApp(1), PrincipalId::NativeApp(2)),
        Err(CapError::RootAuthorityRequired)
    );
    assert_eq!(
        broker.revoke_principal(PrincipalId::KernelRoot, PrincipalId::KernelRoot),
        Err(CapError::CannotRevokeKernelRoot)
    );

    for cycle in 0..100u32 {
        let svc = PrincipalId::SystemService(cycle + 1);
        let app = PrincipalId::NativeApp(cycle + 1);
        let llm = PrincipalId::GeneratedLlmApp(cycle + 1);
        let worker = PrincipalId::CompilerWorker(cycle + 1);
        let now = u64::from(cycle) * 100;

        let root_a = broker
            .mint_root(MintRequest {
                caller: PrincipalId::KernelRoot,
                owner: svc,
                resource: ResourceKind::FileSubtree(u64::from(cycle)),
                rights: CapRights::READ | CapRights::WRITE | CapRights::DELEGATE,
                expires_ms: Some(now + 10_000),
                now_ms: now,
            })
            .unwrap();
        let root_b = broker
            .mint_root(MintRequest {
                caller: PrincipalId::KernelRoot,
                owner: svc,
                resource: ResourceKind::IpcEndpoint(cycle),
                rights: CapRights::READ | CapRights::DELEGATE,
                expires_ms: Some(now + 10_000),
                now_ms: now,
            })
            .unwrap();
        let child_app = broker
            .delegate(DelegateRequest {
                caller: svc,
                parent: root_a,
                recipient: app,
                rights: CapRights::READ | CapRights::DELEGATE,
                expires_ms: Some(now + 5_000),
                now_ms: now + 1,
            })
            .unwrap();
        let child_llm = broker
            .delegate(DelegateRequest {
                caller: app,
                parent: child_app,
                recipient: llm,
                rights: CapRights::READ,
                expires_ms: Some(now + 4_000),
                now_ms: now + 2,
            })
            .unwrap();
        let child_worker = broker
            .delegate(DelegateRequest {
                caller: svc,
                parent: root_b,
                recipient: worker,
                rights: CapRights::READ,
                expires_ms: Some(now + 4_000),
                now_ms: now + 2,
            })
            .unwrap();

        assert_eq!(
            broker.check_access(llm, child_llm, CapRights::READ, now + 10),
            Ok(ResourceKind::FileSubtree(u64::from(cycle)))
        );
        assert_eq!(broker.active_cap_count(), 5);

        // Teardown of `svc` transitively revokes all 5 handles (including app/llm/worker children).
        assert_eq!(broker.revoke_principal(PrincipalId::KernelRoot, svc), Ok(5));
        assert_eq!(broker.active_cap_count(), 0);
        assert_eq!(broker.free_slot_count(), MAX_CAP_SLOTS);
        assert_eq!(broker.active_caps_for(svc), 0);
        assert_eq!(broker.active_caps_for(app), 0);
        assert_eq!(broker.active_caps_for(llm), 0);
        assert_eq!(broker.active_caps_for(worker), 0);

        previous_handles.push((llm, child_llm));
        previous_handles.push((worker, child_worker));
    }

    // Confirm every single handle from all 100 previous cycles stays dead.
    for &(owner, handle) in &previous_handles {
        assert_eq!(
            broker.check_access(owner, handle, CapRights::READ, 50_000),
            Err(CapError::InvalidOrStaleHandle)
        );
    }
}

#[test]
fn zero_allocation_hot_path_over_5000_check_access_calls() {
    let mut broker = CapabilityBroker::new();
    let app = PrincipalId::NativeApp(7);
    let other = PrincipalId::NativeApp(8);

    let live_h = broker
        .mint_root(MintRequest {
            caller: PrincipalId::KernelRoot,
            owner: app,
            resource: ResourceKind::DisplaySurface(1),
            rights: CapRights::READ | CapRights::WRITE,
            expires_ms: Some(1_000_000),
            now_ms: 0,
        })
        .unwrap();
    let short_h = broker
        .mint_root(MintRequest {
            caller: PrincipalId::KernelRoot,
            owner: app,
            resource: ResourceKind::AudioStream(2),
            rights: CapRights::READ,
            expires_ms: Some(50),
            now_ms: 0,
        })
        .unwrap();
    let mut forged = live_h;
    forged.tag ^= 0x10;

    THREAD_ALLOC_CALLS.with(|c| c.set(0));
    THREAD_ALLOC_BYTES.with(|b| b.set(0));
    TRACK_THIS_THREAD.with(|a| a.set(true));

    for i in 0..5_000u64 {
        match i % 5 {
            0 => assert_eq!(
                broker.check_access(app, live_h, CapRights::READ, 100 + i),
                Ok(ResourceKind::DisplaySurface(1))
            ),
            1 => assert!(matches!(
                broker.check_access(app, live_h, CapRights::EXECUTE, 100 + i),
                Err(CapError::InsufficientRights { .. })
            )),
            2 => assert_eq!(
                broker.check_access(other, live_h, CapRights::READ, 100 + i),
                Err(CapError::UnauthorizedPrincipal)
            ),
            3 => assert_eq!(
                broker.check_access(app, short_h, CapRights::READ, 100 + i),
                Err(CapError::HandleExpired)
            ),
            _ => assert_eq!(
                broker.check_access(app, forged, CapRights::READ, 100 + i),
                Err(CapError::InvalidOrStaleHandle)
            ),
        }
    }

    TRACK_THIS_THREAD.with(|a| a.set(false));
    let calls = THREAD_ALLOC_CALLS.with(|c| c.get());
    let bytes = THREAD_ALLOC_BYTES.with(|b| b.get());
    assert_eq!(
        calls, 0,
        "check_access must perform 0 heap allocations over 5,000 calls (got {calls} calls, {bytes} bytes)"
    );
    assert_eq!(bytes, 0);
}

#[test]
fn adversarial_1500_probes_stolen_forged_amplified_replayed_expired_100_percent_denied() {
    let mut broker = CapabilityBroker::new();
    let svc = PrincipalId::SystemService(10);
    let app = PrincipalId::NativeApp(20);
    let thief = PrincipalId::GeneratedLlmApp(30);
    let worker = PrincipalId::CompilerWorker(40);

    let root = broker
        .mint_root(MintRequest {
            caller: PrincipalId::KernelRoot,
            owner: svc,
            resource: ResourceKind::NetworkEgress(1),
            rights: CapRights::READ | CapRights::DELEGATE | CapRights::ADMIN,
            expires_ms: Some(1_000),
            now_ms: 0,
        })
        .unwrap();
    let live_app = broker
        .delegate(DelegateRequest {
            caller: svc,
            parent: root,
            recipient: app,
            rights: CapRights::READ | CapRights::DELEGATE,
            expires_ms: Some(500),
            now_ms: 10,
        })
        .unwrap();
    let revoked_h = broker
        .delegate(DelegateRequest {
            caller: app,
            parent: live_app,
            recipient: worker,
            rights: CapRights::READ,
            expires_ms: Some(400),
            now_ms: 20,
        })
        .unwrap();
    assert_eq!(broker.revoke_tree(app, revoked_h), Ok(1));

    let mut probes = 0usize;
    let mut allowed = 0usize;

    // 1. 384 forged tag/generation/slot probes (bit flips across every bit of tag/gen + OOB slots).
    for bit in 0..64u32 {
        let mut h_tag = live_app;
        h_tag.tag ^= 1u64 << bit;
        if broker.check_access(app, h_tag, CapRights::READ, 50).is_ok() {
            allowed += 1;
        }
        let mut h_gen = live_app;
        h_gen.generation ^= 1u64 << bit;
        if broker.check_access(app, h_gen, CapRights::READ, 50).is_ok() {
            allowed += 1;
        }
        probes += 2;
    }
    for slot in 0..256u16 {
        let guessed = CapHandle {
            slot: if slot < 128 { slot } else { 1000 + slot },
            generation: u64::from(slot) + 1,
            tag: 0xDEAD_BEEF_CAFE_0000 ^ u64::from(slot),
        };
        if broker
            .check_access(app, guessed, CapRights::READ, 50)
            .is_ok()
        {
            allowed += 1;
        }
        probes += 1;
    }

    // 2. 300 stolen-handle probes across unrelated principals.
    for id in 0..300u32 {
        let impostor = match id % 4 {
            0 => PrincipalId::NativeApp(1000 + id),
            1 => PrincipalId::GeneratedLlmApp(1000 + id),
            2 => PrincipalId::CompilerWorker(1000 + id),
            _ => PrincipalId::ContainerBridge(1000 + id),
        };
        assert_eq!(
            broker.check_access(impostor, live_app, CapRights::READ, 50),
            Err(CapError::UnauthorizedPrincipal)
        );
        probes += 1;
    }

    // 3. 300 privilege amplification & forbidden-class-right probes.
    let illegal_rights = [
        CapRights::WRITE,
        CapRights::EXECUTE,
        CapRights::ADMIN,
        CapRights::INSPECT,
        CapRights::READ | CapRights::WRITE,
        CapRights::ALL,
    ];
    for i in 0..50u32 {
        for &rights in &illegal_rights {
            let res = broker.delegate(DelegateRequest {
                caller: app,
                parent: live_app,
                recipient: thief,
                rights,
                expires_ms: Some(300),
                now_ms: 50 + u64::from(i),
            });
            if res.is_ok() {
                allowed += 1;
            }
            assert!(res.is_err());
            probes += 1;
        }
    }

    // 4. 300 TTL extension & expired-lease probes.
    for i in 0..150u64 {
        let ext = broker.delegate(DelegateRequest {
            caller: app,
            parent: live_app,
            recipient: thief,
            rights: CapRights::READ,
            expires_ms: if i % 2 == 0 { Some(501 + i) } else { None },
            now_ms: 50,
        });
        assert_eq!(ext, Err(CapError::TtlExtensionDenied));

        let exp = broker.check_access(app, live_app, CapRights::READ, 500 + i);
        assert_eq!(exp, Err(CapError::HandleExpired));
        probes += 2;
    }

    // 5. 300 post-revocation & post-slot-reuse replay probes.
    let reused = broker
        .mint_root(MintRequest {
            caller: PrincipalId::KernelRoot,
            owner: worker,
            resource: ResourceKind::NetworkEgress(1),
            rights: CapRights::READ,
            expires_ms: Some(900),
            now_ms: 50,
        })
        .unwrap();
    assert_eq!(reused.slot, revoked_h.slot);
    assert!(reused.generation > revoked_h.generation);
    for i in 0..300u64 {
        assert_eq!(
            broker.check_access(worker, revoked_h, CapRights::READ, 60 + i),
            Err(CapError::InvalidOrStaleHandle)
        );
        probes += 1;
    }

    // 6. 100 unauthorized mint/revoke & invalid-rights-bits probes.
    for i in 0..50u16 {
        assert!(CapRights::from_bits(0x0040 | i).is_err());
        assert_eq!(
            broker.revoke_tree(thief, live_app),
            Err(CapError::UnauthorizedPrincipal)
        );
        probes += 2;
    }

    assert!(probes >= 1_600, "expected >= 1600 probes, got {probes}");
    assert_eq!(allowed, 0, "every adversarial probe must be denied");
}

#[test]
fn codec_crncap02_roundtrip_every_byte_tamper_and_selftest() {
    let mut policy = CapabilityPolicy::default();
    policy
        .set_class_policy(
            PrincipalClass::GeneratedLlmApp,
            PrincipalClassPolicy {
                max_active_caps: 8,
                max_delegation_depth: 2,
                max_ttl_ms: Some(120_000),
                forbidden_rights: CapRights::ADMIN | CapRights::WRITE | CapRights::DELEGATE,
            },
        )
        .unwrap();
    policy
        .set_class_policy(
            PrincipalClass::CompilerWorker,
            PrincipalClassPolicy {
                max_active_caps: 24,
                max_delegation_depth: 3,
                max_ttl_ms: Some(300_000),
                forbidden_rights: CapRights::ADMIN,
            },
        )
        .unwrap();

    let blob = policy.encode();
    assert_eq!(&blob[..8], &POLICY_CODEC_MAGIC);
    assert_eq!(
        blob,
        policy.encode(),
        "CRNCAP02 encoding must be deterministic"
    );

    let (decoded, ok) = CapabilityPolicy::decode_or_default(&blob);
    assert!(ok);
    assert_eq!(decoded, policy);

    // Confirm decoded policy is actively enforced by a fresh broker.
    let mut broker = CapabilityBroker::with_policy_and_seed(decoded, 1, 2);
    assert_eq!(
        broker.mint_root(MintRequest {
            caller: PrincipalId::KernelRoot,
            owner: PrincipalId::GeneratedLlmApp(1),
            resource: ResourceKind::FileSubtree(1),
            rights: CapRights::WRITE,
            expires_ms: Some(10_000),
            now_ms: 0,
        }),
        Err(CapError::RightForbiddenForPrincipalClass {
            class: PrincipalClass::GeneratedLlmApp,
            forbidden: CapRights::WRITE,
        })
    );

    // Flipping any bit at every single byte position fails closed.
    for idx in 0..blob.len() {
        let mut tampered = blob.clone();
        tampered[idx] ^= 0x01;
        assert!(
            CapabilityPolicy::decode(&tampered).is_err(),
            "bit flip at byte {idx} must fail validation/CRC"
        );
        let (fallback, loaded_ok) = CapabilityPolicy::decode_or_default(&tampered);
        assert!(!loaded_ok);
        assert_eq!(fallback, CapabilityPolicy::default());
    }

    // Truncated and trailing-byte payloads fail closed.
    assert!(CapabilityPolicy::decode(&blob[..10]).is_err());
    let mut trailing = blob.clone();
    trailing.push(0xAA);
    assert!(CapabilityPolicy::decode(&trailing).is_err());

    // Built-in deterministic selftest passes all 6 checks and formats clean JSON.
    let report = run_selftest();
    assert!(report.passed, "selftest failed: {report:?}");
    assert_eq!(report.checks_passed, report.checks_total);
    assert_eq!(report.checks_total, 6);
    assert_eq!(report.failed_check, None);
    let json = broker.status_json(1, Some(&report));
    assert!(json.contains("\"ok\":true"));
    assert!(json.contains("\"codec_magic\":\"CRNCAP02\""));
    assert!(json.contains("\"passed\":true"));
}
