use core::mem::{offset_of, size_of};

use cranos_runtime::focus_contract::{HostWindowId, ModalScope, WindowKind};
use cranos_runtime::surface::{BUTTON, Binding, Channel, FOCUS, KEY, MOTION, RESIZE};
use cranos_runtime::window_protocol_v2::{
    CLOSE_REQUEST, DEFAULT_SESSION_BYTE_BUDGET, FrameV2, LogicalRect, MAX_POLL_V2_QUEUE,
    META_FLAG_ANCHOR_RECT, META_FLAG_GRAB_INPUT, META_FLAG_RESIZABLE, MetaOpV2, MetaResultV2,
    PICTURE_NS, PLACE, PLACEHOLDER_NS, PRESENT_FLAG_OPAQUE, PRESENT_FLAG_SHADOW_OUTER,
    PixelFormatV2, Placeholder, PollEventV2, PresentResultV2, PresentV2, REQUEST_SHIFT,
    SCALE_1X_MILLI, STATE_ACTIVATED, STATE_FULLSCREEN, STATE_MAXIMIZED, WM_V2_VERSION,
    WindowMetaV2, WindowSurfaceTableV2, opening_size, place_event,
};

fn zero_meta(op: MetaOpV2, local_win_id: u32) -> WindowMetaV2 {
    WindowMetaV2 {
        version: WM_V2_VERSION,
        op: op as u32,
        local_win_id,
        parent_local_id: 0,
        launch_id: 1,
        kind: 0,
        modal_scope: 0,
        flags: META_FLAG_RESIZABLE,
        min_w: 160,
        min_h: 120,
        max_w: 0,
        max_h: 0,
        anchor_x: 0,
        anchor_y: 0,
        anchor_w: 0,
        anchor_h: 0,
        host_token: 0,
        configure_serial: 0,
        title: [0u8; 64],
        app_id: [0u8; 48],
        reserved: [0u8; 8],
    }
}

#[test]
fn the_opened_program_comes_before_the_others_of_its_guest() {
    let mut table = WindowSurfaceTableV2::new(DEFAULT_SESSION_BYTE_BUDGET);
    let map = |table: &mut WindowSurfaceTableV2, number: u32, launch_id: u32| {
        let meta = WindowMetaV2 {
            launch_id,
            ..zero_meta(MetaOpV2::Map, number)
        };
        assert!(matches!(
            table.handle_meta(&meta, || HostWindowId(u64::from(number))),
            MetaResultV2::Mapped { .. }
        ));
    };
    table.comes_first(4);
    // The guest can ask once before it knows that it continues.
    table.poll_event();
    map(&mut table, 1, 4);
    map(&mut table, 2, 5);
    // From now on a program opens a window itself, and this window comes to the front.
    table.poll_event();
    map(&mut table, 3, 5);
    let behind: Vec<bool> = table
        .windows()
        .iter()
        .map(|window| window.is_behind)
        .collect();
    assert_eq!(behind, [false, true, false]);
}

#[test]
fn a_full_shifted_text_request_fits_both_guest_queues_before_the_first_poll() {
    let id = Binding {
        instance: 1,
        surface: 2,
    };
    let mut channel = Channel::new(id);
    let mut table = WindowSurfaceTableV2::new(DEFAULT_SESSION_BYTE_BUDGET);
    let host = HostWindowId(1001);
    let meta = zero_meta(MetaOpV2::Map, 7);
    assert!(matches!(
        table.handle_meta(&meta, || host),
        MetaResultV2::Mapped { .. }
    ));

    // Focus arrives before a request. Every capital has a separate Shift down/up pair.
    let mut events = vec![(FOCUS, 1, 0)];
    for i in 0..256 {
        let letter = 30 + (i % 9);
        events.extend([
            (KEY, 42, 1),
            (KEY, letter, 1),
            (KEY, letter, 0),
            (KEY, 42, 0),
        ]);
    }
    for &(kind, a, b) in &events {
        assert!(channel.push(id, kind, a, b, 0));
        assert!(table.push_event(host, kind, a, b, SCALE_1X_MILLI, 0));
    }
    assert_eq!((channel.dropped, table.dropped_events), (0, 0));
    for (kind, a, b) in events {
        let raw = channel.poll(id, 10);
        assert_eq!(
            raw,
            u64::from(kind) << 48 | u64::from(a) << 24 | u64::from(b)
        );
        let ev = table.poll_event();
        assert_eq!(
            (ev.kind(), ev.a(), ev.b(), ev.local_win_id()),
            (kind, a, b, 7)
        );
    }
    assert_eq!(channel.poll(id, 10), 0);
    assert!(!table.has_pending_events());
}

fn copy_cstr<const N: usize>(s: &str) -> [u8; N] {
    let mut buf = [0u8; N];
    let bytes = s.as_bytes();
    let n = bytes.len().min(N - 1);
    buf[..n].copy_from_slice(&bytes[..n]);
    buf
}

fn make_present(
    local_win_id: u32,
    host_token: u64,
    commit_seq: u64,
    w: u32,
    h: u32,
    geom: (i32, i32, u32, u32),
    fmt: PixelFormatV2,
) -> PresentV2 {
    PresentV2 {
        version: WM_V2_VERSION,
        local_win_id,
        host_token,
        commit_seq,
        pixels_gva: 0x1000_0000,
        pixel_format: fmt as u32,
        stride_bytes: w * 4,
        raster_w: w,
        raster_h: h,
        logical_buffer_w: w,
        logical_buffer_h: h,
        geom_x: geom.0,
        geom_y: geom.1,
        geom_w: geom.2,
        geom_h: geom.3,
        opaque_flags: if fmt == PixelFormatV2::Xrgb8888 {
            PRESENT_FLAG_OPAQUE
        } else {
            PRESENT_FLAG_SHADOW_OUTER
        },
        request: 0,
    }
}

#[test]
fn wire_abi_v2_sizes_and_offsets_match_shared_c_header() {
    assert_eq!(size_of::<WindowMetaV2>(), 200);
    assert_eq!(WindowMetaV2::WIRE_BYTES, 200);
    assert_eq!(offset_of!(WindowMetaV2, version), 0);
    assert_eq!(offset_of!(WindowMetaV2, op), 4);
    assert_eq!(offset_of!(WindowMetaV2, local_win_id), 8);
    assert_eq!(offset_of!(WindowMetaV2, parent_local_id), 12);
    assert_eq!(offset_of!(WindowMetaV2, launch_id), 16);
    assert_eq!(offset_of!(WindowMetaV2, kind), 20);
    assert_eq!(offset_of!(WindowMetaV2, modal_scope), 24);
    assert_eq!(offset_of!(WindowMetaV2, flags), 28);
    assert_eq!(offset_of!(WindowMetaV2, min_w), 32);
    assert_eq!(offset_of!(WindowMetaV2, min_h), 36);
    assert_eq!(offset_of!(WindowMetaV2, max_w), 40);
    assert_eq!(offset_of!(WindowMetaV2, max_h), 44);
    assert_eq!(offset_of!(WindowMetaV2, anchor_x), 48);
    assert_eq!(offset_of!(WindowMetaV2, anchor_y), 52);
    assert_eq!(offset_of!(WindowMetaV2, anchor_w), 56);
    assert_eq!(offset_of!(WindowMetaV2, anchor_h), 60);
    assert_eq!(offset_of!(WindowMetaV2, host_token), 64);
    assert_eq!(offset_of!(WindowMetaV2, configure_serial), 72);
    assert_eq!(offset_of!(WindowMetaV2, title), 80);
    assert_eq!(offset_of!(WindowMetaV2, app_id), 144);
    assert_eq!(offset_of!(WindowMetaV2, reserved), 192);

    assert_eq!(size_of::<PresentV2>(), 80);
    assert_eq!(PresentV2::WIRE_BYTES, 80);
    assert_eq!(offset_of!(PresentV2, version), 0);
    assert_eq!(offset_of!(PresentV2, local_win_id), 4);
    assert_eq!(offset_of!(PresentV2, host_token), 8);
    assert_eq!(offset_of!(PresentV2, commit_seq), 16);
    assert_eq!(offset_of!(PresentV2, pixels_gva), 24);
    assert_eq!(offset_of!(PresentV2, pixel_format), 32);
    assert_eq!(offset_of!(PresentV2, stride_bytes), 36);
    assert_eq!(offset_of!(PresentV2, raster_w), 40);
    assert_eq!(offset_of!(PresentV2, raster_h), 44);
    assert_eq!(offset_of!(PresentV2, logical_buffer_w), 48);
    assert_eq!(offset_of!(PresentV2, logical_buffer_h), 52);
    assert_eq!(offset_of!(PresentV2, geom_x), 56);
    assert_eq!(offset_of!(PresentV2, geom_y), 60);
    assert_eq!(offset_of!(PresentV2, geom_w), 64);
    assert_eq!(offset_of!(PresentV2, geom_h), 68);
    assert_eq!(offset_of!(PresentV2, opaque_flags), 72);
    assert_eq!(offset_of!(PresentV2, request), 76);

    // Out-of-bounds geometry MUST fail closed.
    let mut bad_p = make_present(
        1,
        1,
        1,
        16,
        16,
        (2, 2, 12, 12),
        PixelFormatV2::Argb8888Premul,
    );
    bad_p.request = 0xffff_fffe;
    let raw = bad_p.to_bytes();
    assert_eq!(PresentV2::from_bytes(&raw), Some(bad_p));
    bad_p.geom_x = 8;
    bad_p.geom_w = 10; // 8 + 10 > 16
    assert_eq!(PresentV2::from_bytes(&bad_p.to_bytes()), None);
}

#[test]
fn windows_of_two_programs_present_crop_and_reject_stale_tokens() {
    let mut table = WindowSurfaceTableV2::new(DEFAULT_SESSION_BYTE_BUDGET);
    let mut next_host = 100u64;
    let mut alloc = || {
        let id = HostWindowId(next_host);
        next_host += 1;
        id
    };

    // Window 1: a program with a shadow of 2 pixels outside of its window.
    let mut m_chrome = zero_meta(MetaOpV2::Map, 1);
    m_chrome.flags = META_FLAG_RESIZABLE;
    m_chrome.launch_id = 10;
    m_chrome.title = copy_cstr("Google Chrome");
    m_chrome.app_id = copy_cstr("google-chrome");
    let MetaResultV2::Mapped {
        host_id: h_chrome,
        host_token: t_chrome,
    } = table.handle_meta(&m_chrome, &mut alloc)
    else {
        panic!("expected Chrome map");
    };

    // Window 2: a program without a shadow in the same guest.
    let mut m_kp = zero_meta(MetaOpV2::Map, 2);
    m_kp.flags = META_FLAG_RESIZABLE;
    m_kp.launch_id = 11;
    m_kp.title = copy_cstr("KeePassXC");
    m_kp.app_id = copy_cstr("org.keepassxc.KeePassXC");
    let MetaResultV2::Mapped {
        host_id: h_kp,
        host_token: t_kp,
    } = table.handle_meta(&m_kp, &mut alloc)
    else {
        panic!("expected KeePassXC map");
    };
    assert_ne!(h_chrome, h_kp);
    assert_ne!(t_chrome, t_kp);
    assert!(!table.by_host_id(h_chrome).unwrap().has_frame);

    // Chrome presents 8x6 buffer where visible geometry excludes 2px shadow border -> 4x2 content.
    let mut px1 = vec![0x00u8; 8 * 6 * 4];
    for y in 2..4 {
        for x in 2..6 {
            let off = (y * 8 + x) * 4;
            px1[off..off + 4].copy_from_slice(&0xFF11_2233u32.to_le_bytes());
        }
    }
    let p1 = make_present(
        1,
        t_chrome,
        1,
        8,
        6,
        (2, 2, 4, 2),
        PixelFormatV2::Argb8888Premul,
    );
    assert_eq!(
        table.present(&p1, px1),
        PresentResultV2::Accepted {
            host_id: h_chrome,
            commit_seq: 1,
        }
    );
    let snap1 = table.latch_front(h_chrome).expect("front frame");
    let crop1 = snap1
        .crop_visible_geometry()
        .expect("shadow-safe crop")
        .pixels;
    assert_eq!(crop1.len(), 4 * 2 * 4);
    assert!(
        crop1
            .as_chunks::<4>()
            .0
            .iter()
            .all(|c| *c == 0xFF11_2233u32.to_le_bytes())
    );

    // A program on a large screen draws more pixels than points. The visible part has them all.
    let mut dense = make_present(
        1,
        t_chrome,
        2,
        14,
        7,
        (2, 1, 4, 2),
        PixelFormatV2::Argb8888Premul,
    );
    (dense.logical_buffer_w, dense.logical_buffer_h) = (8, 4);
    let pixels: Vec<u8> = (0..14 * 7u32).flat_map(u32::to_le_bytes).collect();
    let frame = FrameV2 {
        commit_seq: 2,
        pixel_format: PixelFormatV2::Argb8888Premul,
        raster_w: dense.raster_w,
        raster_h: dense.raster_h,
        logical_buffer_w: 8,
        logical_buffer_h: 4,
        geom_x: 2,
        geom_y: 1,
        geom_w: 4,
        geom_h: 2,
        opaque_flags: dense.opaque_flags,
        pixels,
    };
    let part = frame.crop_visible_geometry().expect("a dense picture");
    assert_eq!((part.width, part.height), (7, 3));
    let first = |row: usize| u32::from_le_bytes(part.pixels[row * 28..][..4].try_into().unwrap());
    assert_eq!([first(0), first(2)], [2 * 14 + 4, 4 * 14 + 4]);

    // Subsequent frame mutates future front buffer without altering already-captured `snap1`.
    let px2 = vec![0xAAu8; 8 * 6 * 4];
    let p2 = make_present(
        1,
        t_chrome,
        2,
        8,
        6,
        (2, 2, 4, 2),
        PixelFormatV2::Argb8888Premul,
    );
    assert_eq!(
        table.present(&p2, px2),
        PresentResultV2::Accepted {
            host_id: h_chrome,
            commit_seq: 2,
        }
    );
    // Out-of-order seq=1 or duplicate seq=2 MUST drop even before latch.
    assert_eq!(
        table.present(&p1, vec![0u8; 8 * 6 * 4]),
        PresentResultV2::DroppedOutOfOrder
    );
    let snap2 = table.latch_front(h_chrome).expect("front frame 2");
    assert_eq!(snap2.commit_seq, 2);
    // Captured snap1 stayed completely immutable!
    assert_eq!(snap1.commit_seq, 1);
    assert_eq!(
        snap1.crop_visible_geometry().unwrap().pixels[0..4],
        0xFF11_2233u32.to_le_bytes()
    );

    // Unmap Chrome and remap local_win_id=1 -> gets fresh host_token; old token MUST fail!
    let mut unmap = zero_meta(MetaOpV2::Unmap, 1);
    unmap.host_token = t_chrome;
    assert_eq!(
        table.handle_meta(&unmap, &mut alloc),
        MetaResultV2::Unmapped(h_chrome)
    );
    assert_eq!(table.retained_bytes(), 0);
    let MetaResultV2::Mapped {
        host_id: h_chrome2,
        host_token: t_chrome2,
    } = table.handle_meta(&m_chrome, &mut alloc)
    else {
        panic!("expected remap");
    };
    assert_ne!(h_chrome2, h_chrome);
    assert_ne!(t_chrome2, t_chrome);
    assert_eq!(
        table.present(&p2, vec![0u8; 8 * 6 * 4]),
        PresentResultV2::RejectedStaleToken
    );
}

#[test]
fn popup_clamp_modal_scope_budget_cap_and_targeted_poll_v2() {
    let mut table = WindowSurfaceTableV2::new(4096); // tight 4 KiB session cap
    let mut next_host = 1u64;
    let mut alloc = || {
        let id = HostWindowId(next_host);
        next_host += 1;
        id
    };

    let mut parent = zero_meta(MetaOpV2::Map, 1);
    let MetaResultV2::Mapped {
        host_id: h_parent,
        host_token: t_parent,
    } = table.handle_meta(&parent, &mut alloc)
    else {
        panic!("map parent");
    };

    // Document-modal child dialog linked to parent_local_id=1.
    let mut dlg = zero_meta(MetaOpV2::Map, 2);
    dlg.parent_local_id = 1;
    dlg.kind = 1; // Dialog
    dlg.modal_scope = 1; // ParentWindow
    let MetaResultV2::Mapped {
        host_id: h_dlg,
        host_token: t_dlg,
    } = table.handle_meta(&dlg, &mut alloc)
    else {
        panic!("map dialog");
    };
    let dlg_view = table.by_host_id(h_dlg).unwrap();
    assert_eq!(dlg_view.kind, WindowKind::Dialog);
    assert_eq!(dlg_view.modal_scope, ModalScope::Window(h_parent));

    // Popup anchored past right/bottom work-area edge clamps strictly inside work area.
    let mut pop = zero_meta(MetaOpV2::Map, 3);
    pop.parent_local_id = 1;
    pop.kind = 2; // Popup
    pop.flags = META_FLAG_GRAB_INPUT | META_FLAG_ANCHOR_RECT;
    pop.anchor_x = 1850;
    pop.anchor_y = 1020;
    pop.anchor_w = 220;
    pop.anchor_h = 160;
    let MetaResultV2::Mapped { host_id: h_pop, .. } = table.handle_meta(&pop, &mut alloc) else {
        panic!("map popup");
    };
    let clamped = table
        .by_host_id(h_pop)
        .unwrap()
        .anchor
        .unwrap()
        .clamp_to_work_area(LogicalRect {
            x: 0,
            y: 36,
            w: 1920,
            h: 1044,
        });
    assert_eq!(
        clamped,
        LogicalRect {
            x: 1700,
            y: 920,
            w: 220,
            h: 160
        }
    );

    // Oversized present (64x64x4 = 16384 > 4096 byte cap) MUST reject cleanly without panicking.
    let big = make_present(
        1,
        t_parent,
        1,
        64,
        64,
        (0, 0, 64, 64),
        PixelFormatV2::Xrgb8888,
    );
    assert_eq!(
        table.present(&big, vec![0u8; 64 * 64 * 4]),
        PresentResultV2::RejectedBudgetExceeded
    );
    assert_eq!(table.retained_bytes(), 0);

    // Targeted POLL_V2 preserves local_win_id + host_token + scale + state + real mouse buttons.
    assert!(table.push_event(h_parent, MOTION, 10, 20, SCALE_1X_MILLI, 0));
    assert!(table.push_event(h_parent, MOTION, 30, 40, SCALE_1X_MILLI, 0)); // coalesced
    assert!(table.push_event(h_dlg, BUTTON, 273, 1, SCALE_1X_MILLI, STATE_ACTIVATED));
    assert!(table.push_event(h_parent, FOCUS, 1, 0, SCALE_1X_MILLI, STATE_ACTIVATED));
    assert!(table.push_event(h_dlg, RESIZE, 400, 300, SCALE_1X_MILLI, STATE_ACTIVATED));
    assert!(table.push_event(h_dlg, CLOSE_REQUEST, 0, 0, SCALE_1X_MILLI, 0));

    let e1 = table.poll_event();
    assert_eq!(
        (e1.kind(), e1.a(), e1.b(), e1.local_win_id(), e1.r8),
        (MOTION, 30, 40, 1, t_parent)
    );
    let e2 = table.poll_event();
    assert_eq!(
        (e2.kind(), e2.a(), e2.b(), e2.local_win_id(), e2.r8),
        (BUTTON, 273, 1, 2, t_dlg)
    );
    let e3 = table.poll_event();
    assert_eq!((e3.kind(), e3.local_win_id(), e3.r8), (FOCUS, 1, t_parent));
    let e4 = table.poll_event();
    assert_eq!(
        (e4.kind(), e4.a(), e4.b(), e4.local_win_id(), e4.r9),
        (RESIZE, 400, 300, 2, 1000)
    );
    let e5 = table.poll_event();
    assert_eq!(
        (e5.kind(), e5.local_win_id(), e5.r8),
        (CLOSE_REQUEST, 2, t_dlg)
    );

    // Unmapping parent purges any queued events targeting parent's token.
    parent.op = MetaOpV2::Unmap as u32;
    parent.host_token = t_parent;
    assert!(table.push_event(h_parent, MOTION, 5, 5, SCALE_1X_MILLI, 0));
    assert_eq!(
        table.handle_meta(&parent, &mut alloc),
        MetaResultV2::Unmapped(h_parent)
    );
    assert_eq!(table.poll_event().rax, 0);
}

#[test]
fn meta_update_toggles_modal_scope_rejects_cycles_and_cancelled_close_keeps_window_live() {
    let mut table = WindowSurfaceTableV2::new(DEFAULT_SESSION_BYTE_BUDGET);
    let mut next_host = 500u64;
    let mut alloc = || {
        let id = HostWindowId(next_host);
        next_host += 1;
        id
    };

    let owner_m = zero_meta(MetaOpV2::Map, 1);
    let MetaResultV2::Mapped {
        host_id: h_owner,
        host_token: t_owner,
    } = table.handle_meta(&owner_m, &mut alloc)
    else {
        panic!("map owner");
    };

    let sibling_m = zero_meta(MetaOpV2::Map, 2);
    let MetaResultV2::Mapped {
        host_id: h_sib,
        host_token: t_sib,
    } = table.handle_meta(&sibling_m, &mut alloc)
    else {
        panic!("map sibling");
    };

    // Map dialog initially non-modal, then promote to Window(owner) via OP_UPDATE.
    let mut dlg_m = zero_meta(MetaOpV2::Map, 3);
    dlg_m.parent_local_id = 1;
    dlg_m.kind = 1;
    dlg_m.modal_scope = 0;
    let MetaResultV2::Mapped {
        host_id: h_dlg,
        host_token: t_dlg,
    } = table.handle_meta(&dlg_m, &mut alloc)
    else {
        panic!("map dialog");
    };
    assert_eq!(
        table.by_host_id(h_dlg).unwrap().modal_scope,
        ModalScope::None
    );

    let mut dlg_upd = zero_meta(MetaOpV2::Update, 3);
    dlg_upd.host_token = t_dlg;
    dlg_upd.parent_local_id = 1;
    dlg_upd.kind = 1;
    dlg_upd.modal_scope = 1;
    assert_eq!(
        table.handle_meta(&dlg_upd, &mut alloc),
        MetaResultV2::Updated(h_dlg)
    );
    assert_eq!(
        table.by_host_id(h_dlg).unwrap().modal_scope,
        ModalScope::Window(h_owner)
    );

    // Reject parent cycle (owner -> dialog while dialog -> owner) and reject modal without parent.
    let mut cycle_upd = zero_meta(MetaOpV2::Update, 1);
    cycle_upd.host_token = t_owner;
    cycle_upd.parent_local_id = 3;
    assert_eq!(
        table.handle_meta(&cycle_upd, &mut alloc),
        MetaResultV2::Rejected
    );

    let mut orphan_modal = zero_meta(MetaOpV2::Update, 3);
    orphan_modal.host_token = t_dlg;
    orphan_modal.parent_local_id = 0;
    orphan_modal.modal_scope = 1;
    assert_eq!(
        table.handle_meta(&orphan_modal, &mut alloc),
        MetaResultV2::Rejected
    );
    assert_eq!(
        table.by_host_id(h_dlg).unwrap().modal_scope,
        ModalScope::Window(h_owner)
    );

    // Cancelled individual close on sibling: CLOSE_REQUEST is queued and delivered, yet sibling
    // stays mapped until an explicit OP_UNMAP arrives.
    assert!(table.push_event(h_sib, CLOSE_REQUEST, 0, 0, SCALE_1X_MILLI, 0));
    let ev = table.poll_event();
    assert_eq!(
        (ev.kind(), ev.local_win_id(), ev.r8),
        (CLOSE_REQUEST, 2, t_sib)
    );
    assert!(
        table.by_host_id(h_sib).is_some(),
        "cancelled close must leave window mapped"
    );

    // Unmapping dialog leaves owner and sibling mapped cleanly.
    let mut dlg_unmap = zero_meta(MetaOpV2::Unmap, 3);
    dlg_unmap.host_token = t_dlg;
    assert_eq!(
        table.handle_meta(&dlg_unmap, &mut alloc),
        MetaResultV2::Unmapped(h_dlg)
    );
    assert!(table.by_host_id(h_owner).is_some());
    assert!(table.by_host_id(h_sib).is_some());
}

#[test]
fn independent_frame_pacing_leaves_static_sibling_untouched_across_120_animated_commits() {
    let mut table = WindowSurfaceTableV2::new(DEFAULT_SESSION_BYTE_BUDGET);
    let mut next_host = 200u64;
    let mut alloc = || {
        let id = HostWindowId(next_host);
        next_host += 1;
        id
    };

    let m_a = zero_meta(MetaOpV2::Map, 1);
    let MetaResultV2::Mapped {
        host_id: h_a,
        host_token: t_a,
    } = table.handle_meta(&m_a, &mut alloc)
    else {
        panic!("map A");
    };
    let m_b = zero_meta(MetaOpV2::Map, 2);
    let MetaResultV2::Mapped {
        host_id: h_b,
        host_token: t_b,
    } = table.handle_meta(&m_b, &mut alloc)
    else {
        panic!("map B");
    };

    // Initial presentation of both A and B.
    let p_a0 = make_present(1, t_a, 1, 16, 16, (0, 0, 16, 16), PixelFormatV2::Xrgb8888);
    let p_b0 = make_present(2, t_b, 1, 16, 16, (0, 0, 16, 16), PixelFormatV2::Xrgb8888);
    assert!(matches!(
        table.present(&p_a0, vec![0xAA; 16 * 16 * 4]),
        PresentResultV2::Accepted { .. }
    ));
    assert!(matches!(
        table.present(&p_b0, vec![0xBB; 16 * 16 * 4]),
        PresentResultV2::Accepted { .. }
    ));
    let b_initial = table.latch_front(h_b).expect("B initial cached frame");
    let _ = table.latch_front(h_a).expect("A initial frame");
    let bytes_after_initial = table.retained_bytes();

    // Animate A for 120 consecutive commits while B stays completely static.
    for seq in 2..=121u64 {
        let p_a = make_present(1, t_a, seq, 16, 16, (0, 0, 16, 16), PixelFormatV2::Xrgb8888);
        assert!(matches!(
            table.present(&p_a, vec![(seq & 0xFF) as u8; 16 * 16 * 4]),
            PresentResultV2::Accepted { .. }
        ));
        let fa = table.latch_front(h_a).expect("A frame");
        assert_eq!(fa.commit_seq, seq);
    }

    // B still serves its exact original cached Arc<FrameV2> with commit_seq=1 and zero extra bytes!
    let b_after = table.latch_front(h_b).expect("B cached frame still intact");
    assert_eq!(b_after.commit_seq, 1);
    assert!(std::sync::Arc::ptr_eq(&b_initial, &b_after));
    assert_eq!(table.retained_bytes(), bytes_after_initial);
}

#[test]
fn a_program_asks_for_the_dock_and_for_the_whole_desktop() {
    let mut table = WindowSurfaceTableV2::new(DEFAULT_SESSION_BYTE_BUDGET);
    let mut next = 1000;
    let mut alloc = || {
        next += 1;
        HostWindowId(next)
    };
    let mut map = |table: &mut WindowSurfaceTableV2, local, change: &dyn Fn(&mut WindowMetaV2)| {
        let mut meta = zero_meta(MetaOpV2::Map, local);
        change(&mut meta);
        match table.handle_meta(&meta, &mut alloc) {
            MetaResultV2::Mapped {
                host_id,
                host_token,
            } => (host_id, host_token),
            other => panic!("{other:?}"),
        }
    };
    let (window, window_token) = map(&mut table, 1, &|_| {});
    let (dialog, dialog_token) = map(&mut table, 2, &|m| {
        (m.kind, m.parent_local_id, m.modal_scope) = (1, 1, 1);
    });
    let (_, menu_token) = map(&mut table, 3, &|m| (m.kind, m.parent_local_id) = (2, 1));

    let mut ask = |op: u32, local, token, value| {
        let mut meta = zero_meta(MetaOpV2::Update, local);
        (meta.op, meta.host_token, meta.configure_serial) = (op, token, value);
        table.handle_meta(&meta, || panic!("a request makes no window"))
    };
    let minimize = MetaOpV2::Minimize as u32;
    let maximize = MetaOpV2::SetMaximized as u32;
    let fullscreen = MetaOpV2::SetFullscreen as u32;
    assert_eq!(
        ask(minimize, 1, window_token, 0),
        MetaResultV2::Minimize(window)
    );
    // The desktop moves the window that this dialog blocks along with the dialog.
    assert_eq!(
        ask(minimize, 2, dialog_token, 0),
        MetaResultV2::Minimize(dialog)
    );
    for on in [true, false] {
        let answer = MetaResultV2::SetMaximized {
            host_id: window,
            on,
        };
        assert_eq!(ask(maximize, 1, window_token, u64::from(on)), answer);
        let fs_answer = MetaResultV2::SetFullscreen {
            host_id: window,
            on,
        };
        assert_eq!(ask(fullscreen, 1, window_token, u64::from(on)), fs_answer);
    }

    // A dialog keeps its size.
    assert_eq!(ask(maximize, 2, dialog_token, 1), MetaResultV2::Rejected);
    assert_eq!(ask(fullscreen, 2, dialog_token, 1), MetaResultV2::Rejected);

    // A menu has no title bar. A token of another window and an unknown window name nothing.
    for op in [minimize, maximize, fullscreen] {
        for (local, token) in [(3, menu_token), (1, dialog_token), (9, window_token)] {
            assert_eq!(
                ask(op, local, token, 1),
                MetaResultV2::Rejected,
                "{op} {local}"
            );
        }
    }

    // A newer guest may send an operation that this desktop does not know. The guest keeps its
    // windows and its next message works.
    let unknown = MetaOpV2::SetFullscreen as u32 + 1;
    assert_eq!(ask(unknown, 1, window_token, 0), MetaResultV2::Rejected);
    assert_eq!(
        ask(MetaOpV2::Update as u32, 1, window_token, 0),
        MetaResultV2::Updated(window)
    );
    assert_eq!(table.windows().len(), 3);
}

#[test]
fn equal_limits_fix_the_size_of_a_window() {
    let mut table = WindowSurfaceTableV2::new(DEFAULT_SESSION_BYTE_BUDGET);
    let mut meta = zero_meta(MetaOpV2::Map, 1);
    (meta.min_w, meta.min_h, meta.max_w, meta.max_h) = (240, 160, 240, 160);
    let MetaResultV2::Mapped {
        host_id,
        host_token,
    } = table.handle_meta(&meta, || HostWindowId(9))
    else {
        panic!("not mapped");
    };
    let window = table.by_host_id(host_id).unwrap();
    assert!(!window.resizable && window.min_size == (240, 160));

    (meta.op, meta.host_token, meta.max_h) = (MetaOpV2::Update as u32, host_token, 0);
    assert_eq!(
        table.handle_meta(&meta, || unreachable!()),
        MetaResultV2::Updated(host_id)
    );
    assert!(table.by_host_id(host_id).unwrap().resizable);
}

struct Sized {
    table: WindowSurfaceTableV2,
    id: HostWindowId,
    token: u64,
    seq: u64,
    numbers: bool,
    answer: u32,
}

impl Sized {
    fn new(numbers: bool) -> Self {
        Self::with(numbers, &zero_meta(MetaOpV2::Map, 1))
    }

    fn with(numbers: bool, meta: &WindowMetaV2) -> Self {
        let mut table = WindowSurfaceTableV2::new(DEFAULT_SESSION_BYTE_BUDGET);
        let (id, token) = Self::map_as(&mut table, meta);
        Self {
            table,
            id,
            token,
            seq: 0,
            numbers,
            answer: 0,
        }
    }

    fn map(table: &mut WindowSurfaceTableV2, local: u32) -> (HostWindowId, u64) {
        Self::map_as(table, &zero_meta(MetaOpV2::Map, local))
    }

    fn map_as(table: &mut WindowSurfaceTableV2, meta: &WindowMetaV2) -> (HostWindowId, u64) {
        match table.handle_meta(meta, || HostWindowId(u64::from(meta.local_win_id))) {
            MetaResultV2::Mapped {
                host_id,
                host_token,
            } => (host_id, host_token),
            other => panic!("{other:?}"),
        }
    }

    fn picture(&mut self, (w, h): (u32, u32)) -> PresentV2 {
        self.seq += 1;
        let mut picture = make_present(
            1,
            self.token,
            self.seq,
            w,
            h,
            (0, 0, w, h),
            PixelFormatV2::Xrgb8888,
        );
        picture.request = if self.numbers { self.answer } else { 0 };
        picture
    }

    fn show(&mut self, (w, h): (u32, u32)) -> Option<(u32, u32)> {
        let picture = self.picture((w, h));
        let result = self.table.present(&picture, vec![0; (w * h * 4) as usize]);
        assert!(matches!(result, PresentResultV2::Accepted { .. }));
        self.table.latch_front(self.id);
        self.chosen()
    }

    fn chosen(&self) -> Option<(u32, u32)> {
        self.table.by_host_id(self.id).unwrap().chosen_size()
    }

    fn push(&mut self, id: HostWindowId, kind: u16, a: u32, b: u32, flags: u64) {
        assert!(self.table.push_event(id, kind, a, b, SCALE_1X_MILLI, flags));
    }

    fn poll(&mut self) -> Vec<(u16, u32, u32, u64)> {
        core::iter::from_fn(|| {
            Some(self.table.poll_event()).filter(|event| *event != PollEventV2::EMPTY)
        })
        .map(|event| (event.kind(), event.a(), event.b(), event.r10))
        .collect()
    }

    fn ask(&mut self, size: (u32, u32), flags: u64) -> u32 {
        let number = self.ask_window(self.id, size, flags);
        if self.numbers {
            let mut meta = zero_meta(MetaOpV2::AckConfigure, 1);
            meta.host_token = self.token;
            meta.configure_serial = u64::from(number) << REQUEST_SHIFT;
            let answer = self.table.handle_meta(&meta, || unreachable!());
            assert!(matches!(answer, MetaResultV2::AckedConfigure { .. }));
        }
        number
    }

    fn ask_window(&mut self, id: HostWindowId, (w, h): (u32, u32), flags: u64) -> u32 {
        self.push(id, RESIZE, w, h, flags);
        match self.poll()[..] {
            [(RESIZE, a, b, sent)] if (a, b, sent as u32) == (w, h, flags as u32) => {
                (sent >> REQUEST_SHIFT) as u32
            }
            ref other => panic!("{other:?}"),
        }
    }

    fn focus(&mut self, on: u32) -> Vec<(u16, u32, u32)> {
        self.push(self.id, FOCUS, on, 0, 0);
        let events = self.poll();
        assert!(
            events.iter().all(|event| event.3 >> REQUEST_SHIFT == 0),
            "{events:?}"
        );
        events
            .into_iter()
            .map(|(kind, a, b, _)| (kind, a, b))
            .collect()
    }
}

const SMALL: (u32, u32) = (300, 200);
const LARGE: (u32, u32) = (640, 480);
const OWN: (u32, u32) = (320, 260);

#[test]
fn a_window_takes_the_size_that_its_program_chose() {
    let mut window = Sized::new(true);
    assert_eq!(window.show(SMALL), Some(SMALL), "the first picture");
    assert_eq!(
        window.focus(1),
        [(FOCUS, 1, 0)],
        "the desktop asked for no size"
    );

    let number = window.ask(LARGE, STATE_ACTIVATED);
    assert_eq!(window.show(SMALL), None);
    assert_eq!(window.focus(0), [(FOCUS, 0, 0)], "the open request stays");
    window.answer = number;
    // The answer itself is no choice, also when the program rounds the size.
    assert_eq!(window.show((636, 480)), None);
    assert_eq!(window.show(OWN), Some(OWN));
    assert_eq!(
        window.show(OWN),
        Some(OWN),
        "the choice stays with the next picture"
    );

    // The guest repeats the last request at a change of the focus. It hears the own size before.
    assert_eq!(window.focus(0), [(RESIZE, OWN.0, OWN.1), (FOCUS, 0, 0)]);
    assert_eq!(window.focus(1), [(FOCUS, 1, 0)]);

    // A window over the whole desktop keeps the size of the desktop.
    let number = window.ask((1024, 700), STATE_MAXIMIZED);
    window.answer = number;
    window.show((1024, 700));
    window.show(OWN);
    assert_eq!(window.focus(0), [(FOCUS, 0, 0)]);
}

#[test]
fn a_placeholder_opens_no_window() {
    let mut window = Sized::new(true);
    let start = 7 * PLACEHOLDER_NS;
    let opens = |window: &mut Sized, now| {
        let id = window.id;
        window.table.opens(id, now)
    };
    assert!(
        !opens(&mut window, start),
        "the first picture is on its way"
    );
    window.show((1, 1));
    assert!(!opens(&mut window, start));
    window.show((52, 64));
    assert!(
        !opens(&mut window, start + PLACEHOLDER_NS - 1),
        "the program is still slow"
    );
    // The first real picture is a choice of the program, because the desktop asked for no size.
    assert_eq!(window.show(LARGE), Some(LARGE));
    assert!(opens(&mut window, start + 1));
    let first = Placeholder {
        size: (1, 1),
        since_ns: start,
    };
    assert_eq!(
        window.table.by_host_id(window.id).unwrap().placeholder,
        Some(first)
    );
    window.show((1, 1));
    assert!(opens(&mut window, start + 2), "an open window stays");
    assert!(window.table.by_host_id(window.id).unwrap().is_open());

    // A very small program gets its window later. A menu gets it at once.
    let mut small = Sized::new(true);
    small.show((40, 30));
    assert!(!opens(&mut small, start));
    assert!(opens(&mut small, start + PLACEHOLDER_NS));
    let mut meta = zero_meta(MetaOpV2::Map, 1);
    (meta.kind, meta.parent_local_id) = (2, 0);
    let mut menu = Sized::with(true, &meta);
    menu.show((40, 30));
    assert!(opens(&mut menu, start));

    // A window without a picture.
    let mut empty = Sized::new(true);
    assert!(!opens(&mut empty, start) && opens(&mut empty, start + PICTURE_NS));
    empty.show((1, 1));
    assert!(opens(&mut empty, start));
    assert!(
        !empty.table.opens(HostWindowId(99), start),
        "an unknown window"
    );
}

#[test]
fn a_flat_strip_opens_with_the_usual_size() {
    let usual = (960, 680);
    let size = |picture, least| opening_size(picture, least, usual);
    // A browser came back with the least size that it accepts.
    assert_eq!(size((500, 120), (500, 120)), usual);
    // The person made this one a little larger.
    assert_eq!(size((520, 120), (500, 120)), (520, 120));
    // A small dialog, a calculator and a program without a least size keep their sizes.
    for (picture, least) in [
        ((300, 130), (300, 130)),
        ((743, 356), (743, 356)),
        ((500, 120), (0, 0)),
    ] {
        assert_eq!(size(picture, least), picture);
    }
}

fn there_and_back(away: ((u32, u32), u64), numbers: bool) {
    let mut window = Sized::new(numbers);
    window.show(SMALL);
    window.ask(away.0, away.1);
    let newest = window.ask(SMALL, STATE_ACTIVATED);
    // The program still draws its old size, and then the size of the first request.
    for late in [SMALL, SMALL, away.0, away.0] {
        assert_eq!(window.show(late), None, "a late picture is no choice");
        assert_eq!(window.focus(0), [(FOCUS, 0, 0)]);
    }
    window.answer = newest;
    assert_eq!(window.show(SMALL), None);
    assert_eq!(window.show(OWN), Some(OWN));
}

#[test]
fn a_late_picture_of_a_drag_there_and_back_is_no_choice() {
    for numbers in [true, false] {
        there_and_back((LARGE, STATE_ACTIVATED), numbers);
    }
}

#[test]
fn a_late_picture_of_a_quick_maximize_and_restore_is_no_choice() {
    for numbers in [true, false] {
        there_and_back(((1024, 700), STATE_ACTIVATED | STATE_MAXIMIZED), numbers);
    }
}

#[test]
fn one_answer_closes_all_older_requests() {
    let mut window = Sized::new(true);
    window.show(SMALL);
    let first = window.ask(LARGE, 0);
    window.ask((500, 400), 0);
    let newest = window.ask(SMALL, 0);

    // The answer to the first request leaves the other two open. Its pictures repeat the number.
    window.answer = first;
    assert_eq!(window.show(LARGE), None);
    assert_eq!(window.show(OWN), None);
    window.answer = newest;
    assert_eq!(window.show(LARGE), None);
    assert_eq!(window.show(OWN), Some(OWN));
}

#[test]
fn a_rejected_picture_answers_nothing() {
    let mut window = Sized::new(true);
    window.show(SMALL);
    window.ask(LARGE, 0);
    let newest = window.ask(SMALL, 0);

    // The picture that answers has too few pixels, and then the token of another window.
    window.answer = newest;
    let picture = window.picture(SMALL);
    assert_eq!(
        window.table.present(&picture, vec![0; 4]),
        PresentResultV2::RejectedInvalid
    );
    let mut picture = window.picture(SMALL);
    picture.host_token += 1;
    let pixels = vec![0; (SMALL.0 * SMALL.1 * 4) as usize];
    assert_eq!(
        window.table.present(&picture, pixels),
        PresentResultV2::RejectedStaleToken
    );

    // A late picture without this number leaves the request open.
    window.answer = 0;
    assert_eq!(window.show(LARGE), None);
    assert_eq!(window.show(OWN), None);
    window.answer = newest;
    assert_eq!(window.show(SMALL), None);
    assert_eq!(window.show(OWN), Some(OWN));
}

#[test]
fn a_picture_answers_only_the_requests_of_its_window() {
    let mut window = Sized::new(true);
    window.show(SMALL);
    let (other, _) = Sized::map(&mut window.table, 2);
    let first = window.ask(LARGE, 0);
    let newest = window.ask(SMALL, 0);
    window.ask_window(other, LARGE, 0);
    let foreign = window.ask_window(other, SMALL, 0);
    for wrong in [first, foreign] {
        window.answer = wrong;
        assert_eq!(window.show(LARGE), None);
        assert_eq!(window.show(OWN), None, "{wrong} is no answer to {newest}");
    }
    window.answer = newest;
    assert_eq!(window.show(SMALL), None);
    assert_eq!(window.show(OWN), Some(OWN));
}

#[test]
fn a_request_that_the_guest_never_saw_needs_no_answer() {
    let mut window = Sized::new(true);
    window.show(SMALL);
    for (w, h) in [LARGE, (500, 400), SMALL] {
        window.push(window.id, RESIZE, w, h, 0);
        window.push(window.id, KEY, 30, 1, 0);
    }
    let events = window.poll();
    assert!(
        matches!(
            events[..],
            [(KEY, ..), (KEY, ..), (RESIZE, 300, 200, _), (KEY, ..)]
        ),
        "{events:?}"
    );
    assert_eq!(window.show(OWN), Some(OWN));
}

#[test]
fn a_program_learns_only_the_newest_place_of_its_window() {
    let mut window = Sized::new(true);
    window.show(SMALL);
    let work = (1920, 1050);
    for x in [-300, 20, 640] {
        let (a, b, size) = place_event((x, 29), work);
        window.push(window.id, PLACE, a, b, size);
        window.push(window.id, KEY, 30, 1, 0);
    }
    let events = window.poll();
    let [(KEY, ..), (KEY, ..), (PLACE, a, b, size), (KEY, ..)] = events[..] else {
        panic!("{events:?}")
    };
    let zero = 1 << 20;
    assert_eq!((a, b, size), (zero + 640, zero + 29, 1920 | 1050 << 16));
    assert_eq!(place_event((-300, -30), work).0, zero - 300);
    // A place is no size, so a request for a size still waits for its answer.
    window.push(window.id, RESIZE, LARGE.0, LARGE.1, 0);
    let (a, b, size) = place_event((0, 29), work);
    window.push(window.id, PLACE, a, b, size);
    assert!(matches!(window.poll()[..], [(RESIZE, ..), (PLACE, ..)]));
    assert_eq!(window.show(OWN), None);
}

#[test]
fn a_change_of_the_focus_keeps_a_waiting_request() {
    let mut window = Sized::new(true);
    window.show(SMALL);
    window.answer = window.ask(SMALL, 0);
    window.show(OWN);
    window.push(window.id, RESIZE, LARGE.0, LARGE.1, 0);
    window.push(window.id, FOCUS, 1, 0, 0);
    let events = window.poll();
    let [(RESIZE, w, h, sent), (FOCUS, ..)] = events[..] else {
        panic!("{events:?}")
    };
    assert_eq!((w, h), LARGE);
    assert_eq!(window.show(SMALL), None);
    window.answer = (sent >> REQUEST_SHIFT) as u32;
    assert_eq!(window.show(LARGE), None);
    assert_eq!(window.show(OWN), Some(OWN));
}

#[test]
fn a_full_queue_keeps_the_size_of_each_window() {
    let mut window = Sized::new(true);
    window.show(SMALL);
    window.answer = window.ask(LARGE, 0);
    window.show(LARGE);
    let (other, _) = Sized::map(&mut window.table, 2);

    // The guest takes no events for a while. The keys of the other window fill the queue.
    window.push(window.id, RESIZE, SMALL.0, SMALL.1, 0);
    for _ in 0..2 * MAX_POLL_V2_QUEUE {
        window.push(other, KEY, 30, 1, 0);
    }
    let events = window.poll();
    assert_eq!(events.len(), MAX_POLL_V2_QUEUE);
    let (RESIZE, 300, 200, sent) = events[0] else {
        panic!("{:?}", events[0])
    };
    assert_eq!(window.show(OWN), None);
    window.answer = (sent >> REQUEST_SHIFT) as u32;
    assert_eq!(window.show(SMALL), None);
    assert_eq!(window.show(OWN), Some(OWN));

    // The program changes its size between the changes of the focus. Each of them names the size.
    let mut last = SMALL;
    for step in 0..2 * MAX_POLL_V2_QUEUE as u32 {
        last = (64 + step % 2, 64);
        window.show(last);
        window.push(window.id, FOCUS, step % 2, 0, 0);
    }
    let events = window.poll();
    assert_eq!(events.len(), MAX_POLL_V2_QUEUE);
    let sizes: Vec<_> = events.iter().filter(|event| event.0 == RESIZE).collect();
    assert!(
        matches!(sizes[..], [&(RESIZE, w, h, _)] if (w, h) == last),
        "{sizes:?}"
    );
}

#[test]
fn a_long_drag_passes_the_limit_and_the_end_of_the_numbers() {
    let mut window = Sized::new(true);
    window.show(SMALL);
    let numbers: Vec<u32> = (0..600)
        .map(|step| window.ask((400 + step, 300), 0))
        .collect();
    let mut sorted = numbers.clone();
    sorted.sort_unstable();
    sorted.dedup();
    assert!(sorted.len() == numbers.len() && !numbers.contains(&0));
    assert!(
        numbers.windows(2).any(|pair| pair[1] < pair[0]),
        "the numbers did not wrap around"
    );

    // The list forgot the first request. Its answer must not free the window.
    window.answer = numbers[0];
    assert_eq!(window.show((400, 300)), None);
    assert_eq!(window.show(OWN), None);
    window.answer = numbers[599];
    assert_eq!(window.show((999, 300)), None);
    assert_eq!(window.show(OWN), Some(OWN));

    // The program of an older image never answers during the drag. The first request with this
    // size left the list, so the picture answers the last one.
    let mut window = Sized::new(false);
    window.show(SMALL);
    window.ask(LARGE, 0);
    for step in 0..256 {
        window.ask((400 + step, 300), 0);
    }
    window.ask(LARGE, 0);
    assert_eq!(window.show(LARGE), None);
    assert_eq!(window.show(OWN), Some(OWN));
}

#[test]
fn an_older_image_answers_equal_sizes_in_their_order() {
    let mut window = Sized::new(false);
    window.show(SMALL);
    for size in [LARGE, SMALL, LARGE] {
        window.ask(size, 0);
    }
    for late in [LARGE, SMALL, LARGE] {
        assert_eq!(window.show(late), None);
    }
    assert_eq!(window.show(OWN), Some(OWN));
}

#[test]
fn an_older_image_does_not_wait_for_ever() {
    // The program goes from the first request to the last one in one step. It shows no new size.
    let after = |pictures| {
        let mut window = Sized::new(false);
        window.show(SMALL);
        window.ask(LARGE, 0);
        window.ask(SMALL, 0);
        for _ in 0..pictures {
            assert_eq!(window.show(SMALL), None);
        }
        window.show(OWN)
    };
    assert_eq!(after(29), None);
    assert_eq!(after(30), Some(OWN));

    // An image with numbers says when it has answered, however many pictures it draws before.
    let mut window = Sized::new(true);
    window.show(SMALL);
    window.ask(LARGE, 0);
    let newest = window.ask(SMALL, 0);
    for _ in 0..100 {
        window.show(SMALL);
    }
    assert_eq!(window.show(LARGE), None);
    window.answer = newest;
    assert_eq!(window.show(SMALL), None);
    assert_eq!(window.show(OWN), Some(OWN));
}

#[test]
fn windows_capability_setter_handles_reconnect_pending_resize_downgrade_and_unsent_retire() {
    let mut table = WindowSurfaceTableV2::new(DEFAULT_SESSION_BYTE_BUDGET);
    let (id, token) = Sized::map(&mut table, 1);
    let mut seq = 0u64;
    let mut present = |table: &mut WindowSurfaceTableV2, (w, h): (u32, u32), request: u32| {
        seq += 1;
        let mut pic = make_present(1, token, seq, w, h, (0, 0, w, h), PixelFormatV2::Xrgb8888);
        pic.request = request;
        assert!(matches!(
            table.present(&pic, vec![0; (w * h * 4) as usize]),
            PresentResultV2::Accepted { .. }
        ));
        table.latch_front(id);
        table.by_host_id(id).unwrap().chosen_size()
    };
    let poll_resize = |table: &mut WindowSurfaceTableV2| -> u32 {
        let ev = table.poll_event();
        assert_eq!(ev.kind(), RESIZE);
        (ev.r10 >> REQUEST_SHIFT) as u32
    };

    // 1. Fresh Windows map enables numbered mode explicitly (no Linux AckConfigure needed).
    assert!(table.set_window_numbered_resizes(id, true));
    assert_eq!(present(&mut table, SMALL, 0), Some(SMALL));

    assert!(table.push_event(
        id,
        RESIZE,
        LARGE.0,
        LARGE.1,
        SCALE_1X_MILLI,
        STATE_ACTIVATED
    ));
    let req1 = poll_resize(&mut table);
    assert_ne!(req1, 0);
    // Numbered mode is active from frame 0: 35 still pictures with request=0 never drain req1.
    for _ in 0..35 {
        assert_eq!(present(&mut table, SMALL, 0), None);
    }
    // Dialog snaps 640x480 -> 636x480 and acknowledges req1; own expansion immediately takes effect.
    assert_eq!(present(&mut table, (636, 480), req1), None);
    assert_eq!(present(&mut table, OWN, req1), Some(OWN));

    // 2. Reconnect while a desktop resize is still open: host already dispatched req2 to helper 1,
    //    then helper 1 dies. Reconnecting helper 2 loses req2; host retires req2 on WinMapped so a
    //    real user-driven resize in the surviving dialog works BEFORE any second desktop resize.
    assert!(table.push_event(
        id,
        RESIZE,
        LARGE.0,
        LARGE.1,
        SCALE_1X_MILLI,
        STATE_ACTIVATED
    ));
    let req2 = poll_resize(&mut table);
    assert_ne!(req2, 0);
    assert!(table.set_window_numbered_resizes(id, true));
    assert_eq!(
        present(&mut table, OWN, 0),
        None,
        "unchanged post-reconnect frame is no choice"
    );
    assert_eq!(
        present(&mut table, (380, 290), 0),
        Some((380, 290)),
        "user resize in surviving dialog must work before any second desktop resize"
    );

    // 3. Helper downgrade on reconnect: helper 2 had numbered=true and a pending req3; older
    //    helper 3 reconnects without CAP_FRAME_REQUEST -> numbered clears back to false AND req3
    //    is retired so surviving dialog resize works AND later desktop resizes use legacy fallback.
    assert!(table.push_event(
        id,
        RESIZE,
        LARGE.0,
        LARGE.1,
        SCALE_1X_MILLI,
        STATE_ACTIVATED
    ));
    let req3 = poll_resize(&mut table);
    assert_ne!(req3, 0);
    assert!(table.set_window_numbered_resizes(id, false));
    assert_eq!(present(&mut table, (400, 300), 0), Some((400, 300)));

    assert!(table.push_event(
        id,
        RESIZE,
        LARGE.0,
        LARGE.1,
        SCALE_1X_MILLI,
        STATE_ACTIVATED
    ));
    let _req4 = poll_resize(&mut table);
    for _ in 0..30 {
        assert_eq!(present(&mut table, (400, 300), 0), None);
    }
    assert_eq!(
        present(&mut table, (420, 310), 0),
        Some((420, 310)),
        "cleared numbered mode must fall back to STILL_PICTURES for downgraded helpers"
    );

    // 4. Reconnect also purges any pre-reconnect RESIZE sitting in poll_queue, and explicit
    //    retire_resize_request clears an unsent resize discarded while locked or under TX overflow.
    assert!(table.push_event(
        id,
        RESIZE,
        LARGE.0,
        LARGE.1,
        SCALE_1X_MILLI,
        STATE_ACTIVATED
    ));
    assert!(table.set_window_numbered_resizes(id, true));
    assert_eq!(table.poll_event(), PollEventV2::EMPTY);
    assert_eq!(present(&mut table, (430, 315), 0), Some((430, 315)));

    assert!(table.push_event(
        id,
        RESIZE,
        LARGE.0,
        LARGE.1,
        SCALE_1X_MILLI,
        STATE_ACTIVATED
    ));
    let req6 = poll_resize(&mut table);
    assert!(table.retire_resize_request(id, req6));
    assert!(!table.retire_resize_request(id, req6));
    assert!(!table.retire_resize_request(id, 0));
    assert_eq!(present(&mut table, (440, 320), 0), Some((440, 320)));
}

#[test]
fn fullscreen_state_flag_blocks_focus_size_correction() {
    let mut table = WindowSurfaceTableV2::new(DEFAULT_SESSION_BYTE_BUDGET);
    let mut next_id = 1000u64;
    let MetaResultV2::Mapped {
        host_id: id,
        host_token: token,
    } = table.handle_meta(&zero_meta(MetaOpV2::Map, 1), || {
        let h = HostWindowId(next_id);
        next_id += 1;
        h
    })
    else {
        panic!("map failed");
    };
    let present = |table: &mut WindowSurfaceTableV2, (w, h): (u32, u32), seq: u64, req: u32| {
        let mut p = make_present(1, token, seq, w, h, (0, 0, w, h), PixelFormatV2::Xrgb8888);
        p.request = req;
        let pixels = vec![0u8; (w * h * 4) as usize];
        assert!(matches!(
            table.present(&p, pixels),
            PresentResultV2::Accepted { .. }
        ));
    };
    assert!(table.push_event(
        id,
        RESIZE,
        1920,
        1080,
        SCALE_1X_MILLI,
        STATE_ACTIVATED | STATE_FULLSCREEN,
    ));
    let ev = table.poll_event();
    let req = (ev.r10 >> REQUEST_SHIFT) as u32;
    assert_ne!(req, 0);
    // Acknowledge fullscreen resize, then present a smaller chosen frame; FOCUS must NOT
    // overwrite the fullscreen desktop size with the smaller frame.
    present(&mut table, (1920, 1080), 1, req);
    present(&mut table, (640, 400), 2, req);
    assert_eq!(
        table.by_host_id(id).unwrap().chosen_size(),
        Some((640, 400))
    );
    assert!(table.push_event(id, FOCUS, 1, 0, 0, 0));
    let next_ev = table.poll_event();
    assert_eq!(
        next_ev.kind(),
        FOCUS,
        "fullscreen window must not emit corrective RESIZE on FOCUS"
    );
}

#[test]
fn session_close_targets_preserves_open_child_and_run_modal_dialogs() {
    let mut table = WindowSurfaceTableV2::new(DEFAULT_SESSION_BYTE_BUDGET);
    let mut next_id = 100u64;
    let mut map_win = |table: &mut WindowSurfaceTableV2,
                       local: u32,
                       parent: u32,
                       launch: u32,
                       kind: WindowKind,
                       modal_wire: u32|
     -> (HostWindowId, u64) {
        let mut meta = zero_meta(MetaOpV2::Map, local);
        meta.parent_local_id = parent;
        meta.launch_id = launch;
        meta.kind = kind as u32;
        meta.modal_scope = modal_wire;
        match table.handle_meta(&meta, || {
            let h = HostWindowId(next_id);
            next_id += 1;
            h
        }) {
            MetaResultV2::Mapped {
                host_id,
                host_token,
            } => (host_id, host_token),
            other => panic!("map failed: {other:?}"),
        }
    };

    let (main1, _t1) = map_win(&mut table, 1, 0, 7, WindowKind::Normal, 0);
    let (main2, _t2) = map_win(&mut table, 2, 0, 7, WindowKind::Normal, 0);
    let (other_app, _t3) = map_win(&mut table, 3, 0, 8, WindowKind::Normal, 0);
    let (standalone_dlg, _t4) = map_win(&mut table, 4, 0, 9, WindowKind::Dialog, 0);

    // 1. With no child dialogs, all normal windows and standalone dialogs receive close.
    let mut targets = Vec::new();
    let preserved = table.session_close_targets(|h| targets.push(h));
    assert_eq!(preserved, None);
    assert_eq!(targets, vec![main1, main2, other_app, standalone_dlg]);

    // 2. Parent-scoped child dialog on main1 protects both main1 and dlg; sibling main2 + other_app still close.
    let (dlg1, dlg1_tok) = map_win(&mut table, 5, 1, 7, WindowKind::Dialog, 1);
    targets.clear();
    let preserved = table.session_close_targets(|h| targets.push(h));
    assert_eq!(preserved, Some(dlg1));
    assert_eq!(targets, vec![main2, other_app, standalone_dlg]);

    // 3. Nested child dialog on dlg1 keeps main1, dlg1, and dlg2 protected and surfaces dlg2.
    let (dlg2, dlg2_tok) = map_win(&mut table, 6, 5, 7, WindowKind::Dialog, 1);
    targets.clear();
    let preserved = table.session_close_targets(|h| targets.push(h));
    assert_eq!(preserved, Some(dlg2));
    assert_eq!(targets, vec![main2, other_app, standalone_dlg]);

    // 4. Run-modal dialog for launch 7 blocks main2 as well, while launch 8 and standalone launch 9 still close.
    let (run_dlg, run_tok) = map_win(&mut table, 7, 1, 7, WindowKind::Dialog, 2);
    targets.clear();
    let preserved = table.session_close_targets(|h| targets.push(h));
    assert_eq!(preserved, Some(run_dlg));
    assert_eq!(targets, vec![other_app, standalone_dlg]);

    // 5. After all child dialogs unmap, main1 and main2 close normally again.
    for (local, tok) in [(7, run_tok), (6, dlg2_tok), (5, dlg1_tok)] {
        let mut unmap = zero_meta(MetaOpV2::Unmap, local);
        unmap.host_token = tok;
        assert!(matches!(
            table.handle_meta(&unmap, || unreachable!()),
            MetaResultV2::Unmapped { .. }
        ));
    }
    targets.clear();
    let preserved = table.session_close_targets(|h| targets.push(h));
    assert_eq!(preserved, None);
    assert_eq!(targets, vec![main1, main2, other_app, standalone_dlg]);
}

#[test]
fn present_swap_recycles_buffers_in_place_and_keeps_caller_buffer_on_rejection() {
    let mut table = WindowSurfaceTableV2::new(DEFAULT_SESSION_BYTE_BUDGET);
    let meta = zero_meta(MetaOpV2::Map, 1);
    let MetaResultV2::Mapped {
        host_id,
        host_token,
    } = table.handle_meta(&meta, || HostWindowId(42))
    else {
        panic!("map failed");
    };

    let make_desc = |seq: u64, fmt: PixelFormatV2| PresentV2 {
        version: WM_V2_VERSION,
        local_win_id: 1,
        host_token,
        commit_seq: seq,
        pixels_gva: 0x1000,
        pixel_format: fmt as u32,
        stride_bytes: 64 * 4,
        raster_w: 64,
        raster_h: 64,
        logical_buffer_w: 64,
        logical_buffer_h: 64,
        geom_x: 0,
        geom_y: 0,
        geom_w: 64,
        geom_h: 64,
        opaque_flags: PRESENT_FLAG_OPAQUE,
        request: 0,
    };

    let bytes = 64 * 64 * 4;
    let mut scratch = vec![0x11u8; bytes];
    assert!(matches!(
        table.present_swap(&make_desc(1, PixelFormatV2::Xrgb8888), &mut scratch),
        PresentResultV2::Accepted { commit_seq: 1, .. }
    ));
    assert_eq!(table.latch_front_ref(host_id).unwrap().pixels[0], 0x11);

    // Frame 2 primes the second buffer; latching retires Frame 1 into the recycle pool.
    scratch.resize(bytes, 0x22);
    scratch.fill(0x22);
    assert!(matches!(
        table.present_swap(&make_desc(2, PixelFormatV2::Xrgb8888), &mut scratch),
        PresentResultV2::Accepted { commit_seq: 2, .. }
    ));
    assert_eq!(table.latch_front_ref(host_id).unwrap().pixels[0], 0x22);

    // Frame 3+ swaps back the retired buffer of identical size without dropping its allocation.
    scratch.resize(bytes, 0x33);
    scratch.fill(0x33);
    let cap_before = scratch.capacity();
    assert!(matches!(
        table.present_swap(&make_desc(3, PixelFormatV2::Xrgb8888), &mut scratch),
        PresentResultV2::Accepted { commit_seq: 3, .. }
    ));
    assert_eq!(scratch.len(), bytes);
    assert!(scratch.capacity() >= cap_before);
    assert_eq!(table.latch_front_ref(host_id).unwrap().pixels[0], 0x33);

    // Out-of-order drop leaves caller scratch untouched.
    scratch.fill(0x99);
    assert_eq!(
        table.present_swap(&make_desc(2, PixelFormatV2::Xrgb8888), &mut scratch),
        PresentResultV2::DroppedOutOfOrder
    );
    assert_eq!(scratch[0], 0x99);
    assert_eq!(scratch.len(), bytes);

    // VenusResId (empty pixel buffer) uses recycled_shells and never steals a pixel buffer.
    let mut venus_empty = Vec::new();
    assert!(matches!(
        table.present_swap(&make_desc(4, PixelFormatV2::VenusResId), &mut venus_empty),
        PresentResultV2::Accepted { commit_seq: 4, .. }
    ));
    assert!(venus_empty.is_empty());
    assert_eq!(venus_empty.capacity(), 0);
}
