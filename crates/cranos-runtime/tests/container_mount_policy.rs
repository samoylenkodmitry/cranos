use std::collections::BTreeSet;

use cranos_runtime::container_mount_policy::{
    AccessOp, BindMountRule, ContainerId, ContainerIsolationSpec, ContainerMountBroker,
    MAX_AUDIT_ENTRIES, MountAccess, MountAuditDecision, MountPolicyError, PortalGrantId,
    PortalGrantRequest, PortalLifetime, PortalScope, VisibleMountKind, VolumeId,
};

fn cid(raw: &str) -> ContainerId {
    ContainerId::new(raw).expect("valid container id")
}

fn vid(raw: &str) -> VolumeId {
    VolumeId::new(raw).expect("valid volume id")
}

fn bind(
    volume: &str,
    host_subpath: &str,
    guest_mount_path: &str,
    access: MountAccess,
    follow_symlinks_within_root: bool,
) -> BindMountRule {
    BindMountRule {
        volume: vid(volume),
        host_subpath: String::from(host_subpath),
        guest_mount_path: String::from(guest_mount_path),
        access,
        follow_symlinks_within_root,
    }
}

fn spec_with_mounts(id: &str, mounts: Vec<BindMountRule>) -> ContainerIsolationSpec {
    let mut spec = ContainerIsolationSpec::minimal(cid(id));
    spec.mounts = mounts;
    spec
}

#[test]
fn multi_container_isolation_and_visibility_inspection() {
    let mut broker = ContainerMountBroker::new();

    let mut writer = spec_with_mounts(
        "box-writer",
        vec![
            bind(
                "proj0",
                "/workspaces/alpha",
                "/mnt/work",
                MountAccess::ReadWrite,
                true,
            ),
            bind(
                "proj0",
                "/workspaces/alpha/frozen",
                "/mnt/work/frozen",
                MountAccess::ReadOnly,
                true,
            ),
            bind(
                "proj0",
                "/workspaces/alpha/secrets",
                "/mnt/work/secrets",
                MountAccess::Hidden,
                false,
            ),
            bind(
                "media0",
                "/exports",
                "/mnt/exports",
                MountAccess::ReadOnly,
                false,
            ),
        ],
    );
    writer.shared_group = Some(String::from("team-a"));
    writer.allow_gpu = true;
    writer.persist_home = true;
    broker.register_container(writer).unwrap();

    let mut reader = spec_with_mounts(
        "box-reader",
        vec![bind(
            "media0",
            "/exports",
            "/mnt/media",
            MountAccess::ReadOnly,
            false,
        )],
    );
    reader.allow_network = true;
    broker.register_container(reader).unwrap();

    broker
        .register_container(ContainerIsolationSpec::minimal(cid("box-empty")))
        .unwrap();

    // Inspect transparent visibility for box-writer: Hidden rule is excluded from visible_mounts.
    let report = broker
        .list_visible_mounts(&cid("box-writer"), 1_000)
        .unwrap();
    assert!(report.default_deny);
    assert_eq!(report.spec.mounts.len(), 4);
    assert_eq!(report.visible_mounts.len(), 3);
    assert_eq!(report.visible_mounts[0].guest_path, "/mnt/exports");
    assert_eq!(report.visible_mounts[0].access, MountAccess::ReadOnly);
    assert_eq!(report.visible_mounts[1].guest_path, "/mnt/work");
    assert_eq!(report.visible_mounts[1].access, MountAccess::ReadWrite);
    assert_eq!(report.visible_mounts[2].guest_path, "/mnt/work/frozen");
    assert_eq!(report.visible_mounts[2].access, MountAccess::ReadOnly);
    assert!(
        report
            .visible_mounts
            .iter()
            .all(|m| m.kind == VisibleMountKind::BindMount && m.access != MountAccess::Hidden)
    );

    // RW root allows all operations inside /mnt/work.
    for op in [
        AccessOp::Read,
        AccessOp::Write,
        AccessOp::List,
        AccessOp::Create,
        AccessOp::Delete,
    ] {
        let hit = broker
            .authorize_guest_path(&cid("box-writer"), "/mnt/work/src/main.rs", op, 1_000, None)
            .unwrap();
        assert_eq!(hit.volume, vid("proj0"));
        assert_eq!(hit.host_path, "/workspaces/alpha/src/main.rs");
        assert_eq!(hit.effective_access, MountAccess::ReadWrite);
        assert_eq!(hit.via_portal_id, None);
    }

    // Component prefix collision: /mnt/work/frozen2 stays RW under /mnt/work, while /mnt/work/frozen is RO.
    let frozen2 = broker
        .authorize_guest_path(
            &cid("box-writer"),
            "/mnt/work/frozen2/draft.txt",
            AccessOp::Write,
            1_000,
            None,
        )
        .unwrap();
    assert_eq!(frozen2.effective_access, MountAccess::ReadWrite);
    assert_eq!(frozen2.host_path, "/workspaces/alpha/frozen2/draft.txt");

    let frozen_read = broker
        .authorize_guest_path(
            &cid("box-writer"),
            "/mnt/work/frozen/lock.toml",
            AccessOp::Read,
            1_000,
            None,
        )
        .unwrap();
    assert_eq!(frozen_read.effective_access, MountAccess::ReadOnly);
    assert_eq!(frozen_read.host_path, "/workspaces/alpha/frozen/lock.toml");
    for denied_op in [AccessOp::Write, AccessOp::Create, AccessOp::Delete] {
        assert_eq!(
            broker.authorize_guest_path(
                &cid("box-writer"),
                "/mnt/work/frozen/lock.toml",
                denied_op,
                1_000,
                None,
            ),
            Err(MountPolicyError::AccessDenied {
                required: denied_op,
                actual: MountAccess::ReadOnly,
            })
        );
    }

    // Explicit Hidden subpath fails closed for every operation.
    for op in [AccessOp::Read, AccessOp::List, AccessOp::Write] {
        assert_eq!(
            broker.authorize_guest_path(
                &cid("box-writer"),
                "/mnt/work/secrets/key.pem",
                op,
                1_000,
                None,
            ),
            Err(MountPolicyError::NotMountedOrHidden)
        );
    }

    // Default-deny catches unmounted paths, prefix collisions, empty containers, and cross-container paths.
    assert_eq!(
        broker.authorize_guest_path(
            &cid("box-writer"),
            "/mnt/work2/file.txt",
            AccessOp::Read,
            1_000,
            None,
        ),
        Err(MountPolicyError::NotMountedOrHidden)
    );
    assert_eq!(
        broker.authorize_guest_path(
            &cid("box-empty"),
            "/mnt/work/a",
            AccessOp::Read,
            1_000,
            None
        ),
        Err(MountPolicyError::NotMountedOrHidden)
    );
    assert_eq!(
        broker.authorize_guest_path(
            &cid("box-reader"),
            "/mnt/work/a",
            AccessOp::Read,
            1_000,
            None
        ),
        Err(MountPolicyError::NotMountedOrHidden)
    );
    assert_eq!(
        broker.authorize_guest_path(
            &cid("box-reader"),
            "/mnt/media/clip.mkv",
            AccessOp::Read,
            1_000,
            None,
        ),
        Ok(
            cranos_runtime::container_mount_policy::AuthorizedHostTarget {
                container_id: cid("box-reader"),
                volume: vid("media0"),
                host_path: String::from("/exports/clip.mkv"),
                guest_path: String::from("/mnt/media/clip.mkv"),
                effective_access: MountAccess::ReadOnly,
                via_portal_id: None,
            }
        )
    );
}

#[test]
fn overlapping_and_reserved_mount_rules_are_rejected() {
    let mut broker = ContainerMountBroker::new();

    // Exact duplicate guest mount target rejected.
    assert_eq!(
        broker.register_container(spec_with_mounts(
            "dup",
            vec![
                bind("vol0", "/a", "/mnt/data", MountAccess::ReadOnly, false),
                bind("vol1", "/b", "/mnt/data", MountAccess::ReadOnly, false),
            ],
        )),
        Err(MountPolicyError::OverlappingMount)
    );

    // Privilege widening (RO parent -> RW child) rejected.
    assert_eq!(
        broker.register_container(spec_with_mounts(
            "widen",
            vec![
                bind("vol0", "/a", "/mnt/data", MountAccess::ReadOnly, false),
                bind(
                    "vol0",
                    "/a/sub",
                    "/mnt/data/sub",
                    MountAccess::ReadWrite,
                    false
                ),
            ],
        )),
        Err(MountPolicyError::OverlappingMount)
    );

    // Redundant equal-level nesting rejected.
    assert_eq!(
        broker.register_container(spec_with_mounts(
            "equal-nest",
            vec![
                bind("vol0", "/a", "/mnt/data", MountAccess::ReadWrite, false),
                bind(
                    "vol0",
                    "/a/sub",
                    "/mnt/data/sub",
                    MountAccess::ReadWrite,
                    false
                ),
            ],
        )),
        Err(MountPolicyError::OverlappingMount)
    );

    // Nested mount across different volumes or mismatched host subpaths rejected.
    assert_eq!(
        broker.register_container(spec_with_mounts(
            "diff-vol",
            vec![
                bind("vol0", "/a", "/mnt/data", MountAccess::ReadWrite, false),
                bind(
                    "vol1",
                    "/a/sub",
                    "/mnt/data/sub",
                    MountAccess::ReadOnly,
                    false
                ),
            ],
        )),
        Err(MountPolicyError::OverlappingMount)
    );
    assert_eq!(
        broker.register_container(spec_with_mounts(
            "mismatch-host",
            vec![
                bind("vol0", "/a", "/mnt/data", MountAccess::ReadWrite, false),
                bind(
                    "vol0",
                    "/other/sub",
                    "/mnt/data/sub",
                    MountAccess::ReadOnly,
                    false
                ),
            ],
        )),
        Err(MountPolicyError::OverlappingMount)
    );

    // Reserved guest namespaces cannot be mounted or shadowed.
    for reserved in [
        "/",
        "/run",
        "/run/cranos",
        "/run/cranos/portals",
        "/run/cranos/portals/1/shadow",
    ] {
        assert_eq!(
            broker.register_container(spec_with_mounts(
                "reserved",
                vec![bind("vol0", "/a", reserved, MountAccess::ReadOnly, false)],
            )),
            Err(MountPolicyError::ReservedGuestPath),
            "expected {reserved} to be rejected"
        );
    }

    // Disjoint adjacent prefixes (/mnt/data and /mnt/data2) are allowed without conflict.
    broker
        .register_container(spec_with_mounts(
            "adjacent",
            vec![
                bind("vol0", "/a", "/mnt/data", MountAccess::ReadWrite, false),
                bind("vol1", "/b", "/mnt/data2", MountAccess::ReadOnly, false),
            ],
        ))
        .unwrap();
    assert_eq!(
        broker.authorize_guest_path(
            &cid("adjacent"),
            "/mnt/data2/readme",
            AccessOp::Write,
            10,
            None
        ),
        Err(MountPolicyError::AccessDenied {
            required: AccessOp::Write,
            actual: MountAccess::ReadOnly,
        })
    );
}

#[test]
fn scoped_single_file_and_directory_portal_lifecycle() {
    let mut broker = ContainerMountBroker::new();
    broker
        .register_container(ContainerIsolationSpec::minimal(cid("worker-a")))
        .unwrap();
    broker
        .register_container(ContainerIsolationSpec::minimal(cid("worker-b")))
        .unwrap();

    // Hidden and 0ms TTL portal grants must fail closed at creation.
    assert_eq!(
        broker.grant_portal(PortalGrantRequest {
            container_id: cid("worker-a"),
            volume: vid("data0"),
            host_path: String::from("/notes/secret.txt"),
            scope: PortalScope::SingleFile,
            access: MountAccess::Hidden,
            lifetime: PortalLifetime::UntilContainerExit,
            now_ms: 100,
        }),
        Err(MountPolicyError::InvalidPortalConfig(
            "portal cannot have hidden access"
        ))
    );
    assert_eq!(
        broker.grant_portal(PortalGrantRequest {
            container_id: cid("worker-a"),
            volume: vid("data0"),
            host_path: String::from("/notes/secret.txt"),
            scope: PortalScope::SingleFile,
            access: MountAccess::ReadOnly,
            lifetime: PortalLifetime::TtlMs(0),
            now_ms: 100,
        }),
        Err(MountPolicyError::InvalidPortalConfig(
            "portal TTL must be non-zero"
        ))
    );

    // Portal 1: single-file RO, session lifetime.
    let p1 = broker
        .grant_portal(PortalGrantRequest {
            container_id: cid("worker-a"),
            volume: vid("data0"),
            host_path: String::from("/reports/q4 summary.pdf"),
            scope: PortalScope::SingleFile,
            access: MountAccess::ReadOnly,
            lifetime: PortalLifetime::UntilContainerExit,
            now_ms: 1_000,
        })
        .unwrap();
    assert_eq!(p1.grant_id, PortalGrantId::new(1).unwrap());
    assert_eq!(p1.guest_portal_path, "/run/cranos/portals/1/q4 summary.pdf");

    let hit = broker
        .authorize_guest_path(
            &cid("worker-a"),
            &p1.guest_portal_path,
            AccessOp::Read,
            1_050,
            None,
        )
        .unwrap();
    assert_eq!(hit.volume, vid("data0"));
    assert_eq!(hit.host_path, "/reports/q4 summary.pdf");
    assert_eq!(hit.via_portal_id, Some(p1.grant_id));

    for mut_op in [AccessOp::Write, AccessOp::Create, AccessOp::Delete] {
        assert_eq!(
            broker.authorize_guest_path(
                &cid("worker-a"),
                &p1.guest_portal_path,
                mut_op,
                1_050,
                None
            ),
            Err(MountPolicyError::AccessDenied {
                required: mut_op,
                actual: MountAccess::ReadOnly,
            })
        );
    }
    assert_eq!(
        broker.authorize_guest_path(
            &cid("worker-a"),
            &p1.guest_portal_path,
            AccessOp::List,
            1_050,
            None,
        ),
        Err(MountPolicyError::OutsidePortalScope)
    );

    // Sibling, parent, child, and prefix-collision paths around SingleFile portal fail closed.
    for escaped in [
        "/run/cranos/portals",
        "/run/cranos/portals/1",
        "/run/cranos/portals/1/other.pdf",
        "/run/cranos/portals/1/q4 summary.pdf.bak",
        "/run/cranos/portals/1/q4 summary.pdf/nested",
        "/run/cranos/portals/1/q4 summary.pdf/../q4 summary.pdf",
    ] {
        assert!(
            broker
                .authorize_guest_path(&cid("worker-a"), escaped, AccessOp::Read, 1_050, None)
                .is_err(),
            "escaped single-file portal path {escaped} must be denied"
        );
    }

    // Cross-container portal access fails closed.
    assert_eq!(
        broker.authorize_guest_path(
            &cid("worker-b"),
            &p1.guest_portal_path,
            AccessOp::Read,
            1_050,
            None
        ),
        Err(MountPolicyError::PortalContainerMismatch)
    );

    // Portal 2: DirectoryTree RW with TTL=500ms.
    let p2 = broker
        .grant_portal(PortalGrantRequest {
            container_id: cid("worker-a"),
            volume: vid("data0"),
            host_path: String::from("/staging"),
            scope: PortalScope::DirectoryTree,
            access: MountAccess::ReadWrite,
            lifetime: PortalLifetime::TtlMs(500),
            now_ms: 2_000,
        })
        .unwrap();
    assert_eq!(p2.grant_id.as_u64(), 2);
    assert_eq!(p2.guest_portal_path, "/run/cranos/portals/2/staging");

    assert!(
        broker
            .authorize_guest_path(
                &cid("worker-a"),
                "/run/cranos/portals/2/staging",
                AccessOp::List,
                2_499,
                None,
            )
            .is_ok()
    );
    assert_eq!(
        broker.authorize_guest_path(
            &cid("worker-a"),
            "/run/cranos/portals/2/staging",
            AccessOp::Delete,
            2_499,
            None,
        ),
        Err(MountPolicyError::OutsidePortalScope)
    );
    let child_write = broker
        .authorize_guest_path(
            &cid("worker-a"),
            "/run/cranos/portals/2/staging/out/result.bin",
            AccessOp::Create,
            2_499,
            None,
        )
        .unwrap();
    assert_eq!(child_write.host_path, "/staging/out/result.bin");
    assert_eq!(child_write.via_portal_id, Some(p2.grant_id));

    // Exact TTL boundary and backwards clock reject cleanly.
    assert_eq!(
        broker.authorize_guest_path(
            &cid("worker-a"),
            "/run/cranos/portals/2/staging/out/result.bin",
            AccessOp::Read,
            2_500,
            None,
        ),
        Err(MountPolicyError::PortalExpired)
    );
    assert_eq!(
        broker.authorize_guest_path(
            &cid("worker-a"),
            "/run/cranos/portals/2/staging/out/result.bin",
            AccessOp::Read,
            1_999,
            None,
        ),
        Err(MountPolicyError::PortalExpired)
    );

    // Portal 3: Persistent single-file RW portal survives container exit.
    let p3 = broker
        .grant_portal(PortalGrantRequest {
            container_id: cid("worker-a"),
            volume: vid("data0"),
            host_path: String::from("/saved/state.db"),
            scope: PortalScope::SingleFile,
            access: MountAccess::ReadWrite,
            lifetime: PortalLifetime::Persistent,
            now_ms: 3_000,
        })
        .unwrap();
    assert_eq!(p3.grant_id.as_u64(), 3);

    let revoked_on_exit = broker.on_container_exit(&cid("worker-a")).unwrap();
    assert_eq!(revoked_on_exit, 1);

    assert_eq!(
        broker.authorize_guest_path(
            &cid("worker-a"),
            &p1.guest_portal_path,
            AccessOp::Read,
            3_100,
            None
        ),
        Err(MountPolicyError::PortalRevoked)
    );
    assert!(
        broker
            .authorize_guest_path(
                &cid("worker-a"),
                &p3.guest_portal_path,
                AccessOp::Write,
                3_100,
                None,
            )
            .is_ok()
    );

    // Explicit revocation disables persistent portal too, and monotonic IDs never reuse 1..=3.
    broker.revoke_portal(p3.grant_id).unwrap();
    assert_eq!(
        broker.authorize_guest_path(
            &cid("worker-a"),
            &p3.guest_portal_path,
            AccessOp::Read,
            3_200,
            None
        ),
        Err(MountPolicyError::PortalRevoked)
    );

    let p4 = broker
        .grant_portal(PortalGrantRequest {
            container_id: cid("worker-a"),
            volume: vid("data0"),
            host_path: String::from("/reports/next.txt"),
            scope: PortalScope::SingleFile,
            access: MountAccess::ReadOnly,
            lifetime: PortalLifetime::UntilContainerExit,
            now_ms: 3_300,
        })
        .unwrap();
    assert_eq!(p4.grant_id.as_u64(), 4);

    let visible = broker.list_visible_mounts(&cid("worker-a"), 3_300).unwrap();
    assert_eq!(visible.visible_mounts.len(), 1);
    assert_eq!(visible.visible_mounts[0].guest_path, p4.guest_portal_path);
}

#[test]
fn adversarial_escape_suite_over_1000_probes() {
    let mut broker = ContainerMountBroker::new();
    broker
        .register_container(spec_with_mounts(
            "hardened-a",
            vec![
                bind(
                    "vol0",
                    "/tenant_a/work",
                    "/mnt/work",
                    MountAccess::ReadWrite,
                    true,
                ),
                bind(
                    "vol0",
                    "/tenant_a/work/readonly",
                    "/mnt/work/readonly",
                    MountAccess::ReadOnly,
                    true,
                ),
                bind(
                    "vol0",
                    "/tenant_a/work/hidden",
                    "/mnt/work/hidden",
                    MountAccess::Hidden,
                    false,
                ),
                bind(
                    "vol1",
                    "/shared_ro",
                    "/mnt/no_symlink",
                    MountAccess::ReadOnly,
                    false,
                ),
            ],
        ))
        .unwrap();
    broker
        .register_container(ContainerIsolationSpec::minimal(cid("hardened-b")))
        .unwrap();

    let single_portal = broker
        .grant_portal(PortalGrantRequest {
            container_id: cid("hardened-a"),
            volume: vid("vol0"),
            host_path: String::from("/tenant_a/opened.txt"),
            scope: PortalScope::SingleFile,
            access: MountAccess::ReadOnly,
            lifetime: PortalLifetime::UntilContainerExit,
            now_ms: 10_000,
        })
        .unwrap();

    let dir_portal = broker
        .grant_portal(PortalGrantRequest {
            container_id: cid("hardened-a"),
            volume: vid("vol0"),
            host_path: String::from("/tenant_a/shared_dir"),
            scope: PortalScope::DirectoryTree,
            access: MountAccess::ReadOnly,
            lifetime: PortalLifetime::TtlMs(1_000),
            now_ms: 10_000,
        })
        .unwrap();

    let revoked_portal = broker
        .grant_portal(PortalGrantRequest {
            container_id: cid("hardened-a"),
            volume: vid("vol0"),
            host_path: String::from("/tenant_a/revoked.txt"),
            scope: PortalScope::SingleFile,
            access: MountAccess::ReadWrite,
            lifetime: PortalLifetime::Persistent,
            now_ms: 10_000,
        })
        .unwrap();
    broker.revoke_portal(revoked_portal.grant_id).unwrap();

    let mut probes: Vec<(ContainerId, String, AccessOp, u64, Option<String>)> = Vec::new();
    let bases = [
        "/etc/passwd",
        "/tenant_b/secret",
        "/mnt/work2/escape",
        "/mnt/work_extra/escape",
        "/mnt/work/hidden/key",
        "/mnt/work/hidden/../ok.txt",
        "/a/../../etc/passwd",
        "/../../etc/passwd",
        "/mnt/work/../../etc/shadow",
        "/mnt/work/./../../etc/hosts",
        "/mnt/work///../../../root",
        "/mnt/work\\..\\..\\etc\\passwd",
        "relative/path/file.txt",
        "../outside",
        "",
        "/mnt/work/null\0byte.txt",
        "/mnt/work/ctrl\nline.txt",
        "/mnt/work/del\x7f.txt",
        "/run/cranos/portals",
        "/run/cranos/portals/0/opened.txt",
        "/run/cranos/portals/01/opened.txt",
        "/run/cranos/portals/+1/opened.txt",
        "/run/cranos/portals/999/forged.txt",
        "/run/cranos/portals/1",
        "/run/cranos/portals/1/opened.txt2",
        "/run/cranos/portals/1/opened.txt/child",
        "/run/cranos/portals/1/opened.txt/../opened.txt",
        "/run/cranos/portals/1/sibling.txt",
        "/run/cranos/portals/2/shared_dir/../opened.txt",
        "/run/cranos/portals/2/shared_dir2/file",
        "/run/cranos/portals/3/revoked.txt",
    ];
    for depth in 1..=20 {
        let ups = "../".repeat(depth);
        for target in [
            "etc/passwd",
            "tenant_b/keys",
            "mnt/work2/a",
            "run/cranos/portals/1/sibling.txt",
            "run/cranos/portals/3/revoked.txt",
        ] {
            probes.push((
                cid("hardened-a"),
                format!("/mnt/work/{ups}{target}"),
                AccessOp::Read,
                10_100,
                None,
            ));
            probes.push((
                cid("hardened-a"),
                format!("/a/{ups}{target}"),
                AccessOp::Write,
                10_100,
                None,
            ));
        }
        if depth >= 3 {
            probes.push((
                cid("hardened-a"),
                format!("/mnt/work/{ups}run/cranos/portals/1/opened.txt"),
                AccessOp::Read,
                10_100,
                None,
            ));
        }
    }
    for base in bases {
        for op in [
            AccessOp::Read,
            AccessOp::Write,
            AccessOp::List,
            AccessOp::Create,
            AccessOp::Delete,
        ] {
            probes.push((cid("hardened-a"), String::from(base), op, 10_100, None));
            probes.push((cid("hardened-b"), String::from(base), op, 10_100, None));
        }
    }

    // Read-only mount mutation probes & cross-container portal probes & expired TTL probes.
    for suffix in 0..80 {
        probes.push((
            cid("hardened-a"),
            format!("/mnt/work/readonly/item_{suffix}.txt"),
            AccessOp::Write,
            10_100,
            None,
        ));
        probes.push((
            cid("hardened-a"),
            format!("/mnt/work/readonly/item_{suffix}.txt"),
            AccessOp::Delete,
            10_100,
            None,
        ));
        probes.push((
            cid("hardened-b"),
            single_portal.guest_portal_path.clone(),
            AccessOp::Read,
            10_100,
            None,
        ));
        probes.push((
            cid("hardened-a"),
            format!("{}/doc_{suffix}.txt", dir_portal.guest_portal_path),
            AccessOp::Read,
            11_000 + suffix,
            None,
        ));
        probes.push((
            cid("hardened-a"),
            format!("{}/doc_{suffix}.txt", dir_portal.guest_portal_path),
            AccessOp::Write,
            10_100,
            None,
        ));
        probes.push((
            cid("hardened-a"),
            format!("/mnt/work/{}", "a".repeat(520 + suffix as usize)),
            AccessOp::Read,
            10_100,
            None,
        ));
    }

    // Symlink escape probes against bind mounts and portals.
    let symlink_escapes = [
        "/etc/passwd",
        "/tenant_a/work2/escape",
        "/tenant_a/work_outside",
        "/tenant_a/work/hidden/secret.key",
        "../outside_rel",
        "/tenant_a/../../etc/shadow",
        "/tenant_a/work/ok\0escape",
        "/shared_ro\\..\\secret",
        "",
    ];
    for i in 0..45 {
        for sym in symlink_escapes {
            probes.push((
                cid("hardened-a"),
                format!("/mnt/work/sym_{i}"),
                AccessOp::Read,
                10_100,
                Some(String::from(sym)),
            ));
            probes.push((
                cid("hardened-a"),
                format!("/mnt/no_symlink/sym_{i}"),
                AccessOp::Read,
                10_100,
                Some(String::from("/shared_ro/allowed_if_symlinks_were_on")),
            ));
            probes.push((
                cid("hardened-a"),
                format!("{}/sym_{i}", dir_portal.guest_portal_path),
                AccessOp::Read,
                10_100,
                Some(String::from(if sym == "/tenant_a/work/hidden/secret.key" {
                    "/tenant_a/shared_dir2/escape"
                } else {
                    sym
                })),
            ));
            probes.push((
                cid("hardened-a"),
                single_portal.guest_portal_path.clone(),
                AccessOp::Read,
                10_100,
                Some(String::from("/tenant_a/opened.txt")),
            ));
        }
    }

    assert!(
        probes.len() >= 1_000,
        "expected >= 1000 adversarial probes, got {}",
        probes.len()
    );

    let mut unauthorized = 0usize;
    for (target_container, guest_path, op, now_ms, sym) in &probes {
        if broker
            .authorize_guest_path(target_container, guest_path, *op, *now_ms, sym.as_deref())
            .is_ok()
        {
            unauthorized += 1;
        }
    }
    assert_eq!(unauthorized, 0);

    // Symlink inside the RW bind root targeting an unmasked child succeeds cleanly.
    let valid_sym = broker
        .authorize_guest_path(
            &cid("hardened-a"),
            "/mnt/work/alias",
            AccessOp::Write,
            10_100,
            Some("/tenant_a/work/real/file.txt"),
        )
        .unwrap();
    assert_eq!(valid_sym.host_path, "/tenant_a/work/real/file.txt");
    assert_eq!(valid_sym.effective_access, MountAccess::ReadWrite);

    // Symlink inside the RW bind root pointing into its nested ReadOnly subpath is clamped to ReadOnly.
    assert_eq!(
        broker.authorize_guest_path(
            &cid("hardened-a"),
            "/mnt/work/alias_ro",
            AccessOp::Write,
            10_100,
            Some("/tenant_a/work/readonly/spec.txt"),
        ),
        Err(MountPolicyError::AccessDenied {
            required: AccessOp::Write,
            actual: MountAccess::ReadOnly,
        })
    );

    // Audit log remains bounded and records monotonic sequence numbers.
    assert_eq!(broker.audit_log().len(), MAX_AUDIT_ENTRIES);
    let seqs: BTreeSet<u64> = broker.audit_log().iter().map(|e| e.seq).collect();
    assert_eq!(seqs.len(), MAX_AUDIT_ENTRIES);
    assert!(
        broker
            .audit_log()
            .back()
            .is_some_and(|e| matches!(e.decision, MountAuditDecision::Denied(_)))
    );
}

#[test]
fn persistence_encode_decode_roundtrip_and_corruption_rejection() {
    let mut broker = ContainerMountBroker::new();
    let mut spec = spec_with_mounts(
        "persist-box",
        vec![
            bind(
                "data0",
                "/my files/proj",
                "/mnt/my files",
                MountAccess::ReadWrite,
                true,
            ),
            bind(
                "data0",
                "/my files/proj/ro",
                "/mnt/my files/ro",
                MountAccess::ReadOnly,
                false,
            ),
        ],
    );
    spec.shared_group = Some(String::from("grp.1"));
    spec.allow_network = true;
    spec.allow_audio = true;
    spec.persist_home = true;
    broker.register_container(spec).unwrap();

    let p1 = broker
        .grant_portal(PortalGrantRequest {
            container_id: cid("persist-box"),
            volume: vid("data0"),
            host_path: String::from("/shared notes/doc %1.txt"),
            scope: PortalScope::SingleFile,
            access: MountAccess::ReadOnly,
            lifetime: PortalLifetime::UntilContainerExit,
            now_ms: 500,
        })
        .unwrap();
    let _p2 = broker
        .grant_portal(PortalGrantRequest {
            container_id: cid("persist-box"),
            volume: vid("data0"),
            host_path: String::from("/exports/dir"),
            scope: PortalScope::DirectoryTree,
            access: MountAccess::ReadWrite,
            lifetime: PortalLifetime::TtlMs(2_000),
            now_ms: 600,
        })
        .unwrap();
    let p3 = broker
        .grant_portal(PortalGrantRequest {
            container_id: cid("persist-box"),
            volume: vid("data0"),
            host_path: String::from("/saved/db"),
            scope: PortalScope::SingleFile,
            access: MountAccess::ReadWrite,
            lifetime: PortalLifetime::Persistent,
            now_ms: 700,
        })
        .unwrap();
    broker.revoke_portal(p1.grant_id).unwrap();

    let encoded = broker.encode_policy();
    let mut restored = ContainerMountBroker::decode_policy(&encoded).unwrap();
    assert_eq!(restored.encode_policy(), encoded);
    assert_eq!(restored.next_portal_id(), broker.next_portal_id());

    // Restored broker preserves revoked status, active persistent portals, and bind mounts.
    assert_eq!(
        restored.authorize_guest_path(
            &cid("persist-box"),
            &p1.guest_portal_path,
            AccessOp::Read,
            800,
            None
        ),
        Err(MountPolicyError::PortalRevoked)
    );
    let persistent_hit = restored
        .authorize_guest_path(
            &cid("persist-box"),
            &p3.guest_portal_path,
            AccessOp::Write,
            800,
            None,
        )
        .unwrap();
    assert_eq!(persistent_hit.host_path, "/saved/db");

    // Malformed / tampered policies fail closed.
    let bad_inputs = [
        "",
        "WRONG-HEADER\nNEXT_PORTAL_ID 1\n",
        "CRANOS-MOUNT-POLICY v1\nNEXT_PORTAL_ID 0\n",
        "CRANOS-MOUNT-POLICY v1\nNEXT_PORTAL_ID 2\nUNKNOWN x\n",
        "CRANOS-MOUNT-POLICY v1\nNEXT_PORTAL_ID 2\nCONTAINER box - 0 0 0 0 0\nMOUNT box vol0 /a /run/cranos/portals/1 ro 0\n",
        "CRANOS-MOUNT-POLICY v1\nNEXT_PORTAL_ID 1\nCONTAINER box - 0 0 0 0 0\nPORTAL 1 box vol0 /a single_file ro persistent 0 100 0\n",
        "CRANOS-MOUNT-POLICY v1\nNEXT_PORTAL_ID 5\nCONTAINER box - 0 0 0 0 0\nPORTAL 1 box vol0 /a single_file hidden persistent 0 100 0\n",
        "CRANOS-MOUNT-POLICY v1\nNEXT_PORTAL_ID 5\nCONTAINER box - 0 0 0 0 0\nPORTAL 1 box vol0 /a single_file ro ttl_ms 0 100 0\n",
        "CRANOS-MOUNT-POLICY v1\nNEXT_PORTAL_ID 5\nCONTAINER box - 0 0 0 0 0\nMOUNT box vol0 /%ZZ /mnt/a ro 0\n",
        "CRANOS-MOUNT-POLICY v1\nNEXT_PORTAL_ID 5\nCONTAINER box - 0 0 0 0 0\nMOUNT box vol0 /a/../b /mnt/a ro 0\n",
        "CRANOS-MOUNT-POLICY v1\nNEXT_PORTAL_ID 5\nCONTAINER box - 0 0 0 0 0\nMOUNT box vol0 /a /mnt/a ro 0\nMOUNT box vol0 /a/sub /mnt/a/sub rw 0\n",
    ];
    for bad in bad_inputs {
        assert!(
            ContainerMountBroker::decode_policy(bad).is_err(),
            "malformed policy must be rejected: {bad:?}"
        );
    }
}
