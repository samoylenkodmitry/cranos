use std::collections::HashMap;

use cranos_runtime::compositor::{
    CompositorScene, PixelRect, SWAPCHAIN_SLOTS, WindowProvider, composite_layer_rgba,
    rebuild_damaged_rect, solid_rgba,
};
use cranos_runtime::focus_contract::{HostWindowId, MenuOwnerId, RunId};

struct TestSurface {
    width: u32,
    height: u32,
    pixels: Vec<u8>,
}

struct SimHarness {
    w: u32,
    h: u32,
    bg: Vec<u8>,
    scene: CompositorScene,
    slots: [Vec<u8>; SWAPCHAIN_SLOTS],
    /// Live window source pixels (keyed by `(HostWindowId, backing_gen)`).
    sources: HashMap<(HostWindowId, u64), TestSurface>,
    /// Retained GPU texture copies (updated ONLY when `layer.needs_upload == true`).
    gpu_textures: HashMap<(HostWindowId, u64), TestSurface>,
    upload_counts: HashMap<HostWindowId, u64>,
}

impl SimHarness {
    fn new(w: u32, h: u32) -> Self {
        let bg = solid_rgba(w, h, [12, 18, 28, 255]);
        let slots = [
            solid_rgba(w, h, [0, 0, 0, 255]),
            solid_rgba(w, h, [0, 0, 0, 255]),
            solid_rgba(w, h, [0, 0, 0, 255]),
        ];
        Self {
            w,
            h,
            bg,
            scene: CompositorScene::new(w, h),
            slots,
            sources: HashMap::new(),
            gpu_textures: HashMap::new(),
            upload_counts: HashMap::new(),
        }
    }

    fn set_source(&mut self, id: HostWindowId, backing_gen: u64, w: u32, h: u32, color: [u8; 4]) {
        self.sources.insert(
            (id, backing_gen),
            TestSurface {
                width: w,
                height: h,
                pixels: solid_rgba(w, h, color),
            },
        );
    }

    /// Runs an independent full-frame redraw from scratch (the ground-truth oracle).
    fn independent_full_redraw(&self) -> Vec<u8> {
        let mut out = self.bg.clone();
        let full = PixelRect::new(0, 0, self.w, self.h);
        for win in self.scene.windows() {
            if !win.visible {
                continue;
            }
            if let Some(src) = self.sources.get(&(win.id, win.backing_gen)) {
                composite_layer_rgba(
                    &mut out,
                    self.w,
                    self.h,
                    full,
                    &src.pixels,
                    src.width,
                    src.height,
                    win.src_crop,
                    win.dst_x,
                    win.dst_y,
                    win.opacity,
                    win.translucent,
                );
            }
        }
        out
    }

    /// Executes one incremental damaged-rect GPU composite + present cycle.
    fn step_frame(&mut self, present_ok: bool) -> Option<cranos_runtime::compositor::FrameSubmission> {
        let (sub, layers) = self.scene.begin_frame()?;
        for layer in &layers {
            if layer.needs_upload {
                let src = self
                    .sources
                    .get(&(layer.window_id, layer.backing_gen))
                    .expect("missing live source pixels for upload");
                self.gpu_textures.insert(
                    (layer.window_id, layer.backing_gen),
                    TestSurface {
                        width: src.width,
                        height: src.height,
                        pixels: src.pixels.clone(),
                    },
                );
                *self.upload_counts.entry(layer.window_id).or_insert(0) += 1;
                assert!(self.scene.mark_layer_uploaded(
                    layer.window_id,
                    layer.backing_gen,
                    layer.content_rev
                ));
            }
        }
        let back = &mut self.slots[sub.back_slot];
        let gpu_textures = &self.gpu_textures;
        rebuild_damaged_rect(
            back,
            self.w,
            self.h,
            sub.damage,
            &self.bg,
            &layers,
            |wid, bgen| {
                gpu_textures
                    .get(&(wid, bgen))
                    .map(|t| (t.pixels.as_slice(), t.width, t.height))
            },
        );
        let freed = self.scene.on_gpu_fence_complete(sub.gpu_fence);
        for r in freed {
            self.gpu_textures.remove(&(r.window_id, r.backing_gen));
        }
        self.scene.commit_present(sub, present_ok);
        Some(sub)
    }

    fn front_pixels(&self) -> &[u8] {
        &self.slots[self.scene.front_slot()]
    }
}

#[test]
fn four_window_acceptance_scene_matches_independent_full_redraw_across_flips_and_lifecycle() {
    let mut h = SimHarness::new(160, 120);

    // 1. Native editor ("Untitled.txt", menu 101)
    let w_editor = h.scene.map_window(
        RunId(1),
        Some(MenuOwnerId(101)),
        WindowProvider::Native { node_id: 10 },
        "Untitled.txt",
        8,
        8,
        48,
        40,
        false,
        255,
    );
    let g_editor = h.scene.window(w_editor).unwrap().backing_gen;
    h.set_source(w_editor, g_editor, 48, 40, [40, 120, 200, 255]);

    // 2. Two apps in ONE shared VM (vm_binding_id = 7), one sharing the exact same title
    //    "Untitled.txt" and guest_window_id = 1000, plus sibling 1001.
    let w_vm_a = h.scene.map_window(
        RunId(2),
        Some(MenuOwnerId(201)),
        WindowProvider::GuestV2 {
            vm_binding_id: 7,
            guest_window_id: 1000,
        },
        "Untitled.txt",
        30,
        20,
        52,
        42,
        false,
        255,
    );
    let g_vm_a = h.scene.window(w_vm_a).unwrap().backing_gen;
    h.set_source(w_vm_a, g_vm_a, 52, 42, [200, 60, 50, 255]);

    let w_vm_b = h.scene.map_window(
        RunId(3),
        Some(MenuOwnerId(202)),
        WindowProvider::GuestV2 {
            vm_binding_id: 7,
            guest_window_id: 1001,
        },
        "KeePassXC",
        70,
        32,
        44,
        38,
        false,
        255,
    );
    let g_vm_b = h.scene.window(w_vm_b).unwrap().backing_gen;
    h.set_source(w_vm_b, g_vm_b, 44, 38, [50, 180, 90, 255]);

    // 3. Dedicated VM app (translucent premultiplied glass overlay)
    let w_ded = h.scene.map_window(
        RunId(4),
        Some(MenuOwnerId(301)),
        WindowProvider::GuestDedicated { vm_binding_id: 9 },
        "Dedicated",
        24,
        16,
        60,
        48,
        true,
        220,
    );
    let g_ded = h.scene.window(w_ded).unwrap().backing_gen;
    // Premultiplied RGBA: alpha=160, color channels <= 160.
    h.set_source(w_ded, g_ded, 60, 48, [100, 140, 150, 160]);

    // 4. Native spoof-title window literally titled "__v2_win_1000" right beside guest 1000!
    let w_spoof = h.scene.map_window(
        RunId(5),
        Some(MenuOwnerId(401)),
        WindowProvider::Native { node_id: 99 },
        "__v2_win_1000",
        105,
        64,
        40,
        36,
        false,
        255,
    );
    let g_spoof = h.scene.window(w_spoof).unwrap().backing_gen;
    h.set_source(w_spoof, g_spoof, 40, 36, [220, 190, 40, 255]);

    // Typed provider lookup must NEVER confuse native "__v2_win_1000" with guest 1000.
    assert_eq!(
        h.scene
            .find_by_provider(WindowProvider::GuestV2 {
                vm_binding_id: 7,
                guest_window_id: 1000
            })
            .unwrap()
            .id,
        w_vm_a
    );
    assert_eq!(
        h.scene
            .find_by_provider(WindowProvider::Native { node_id: 99 })
            .unwrap()
            .id,
        w_spoof
    );
    assert_ne!(w_spoof, w_vm_a);

    // Initial full present.
    assert!(h.step_frame(true).is_some());
    assert_eq!(h.front_pixels(), h.independent_full_redraw().as_slice());
    let uploads_after_init = h.upload_counts.clone();

    // Move overlapping translucent window across 3 consecutive flips -> ZERO re-uploads!
    for (nx, ny) in [(36, 22), (48, 28), (20, 34)] {
        assert!(h.scene.move_window(w_ded, nx, ny));
        assert!(h.step_frame(true).is_some());
        assert_eq!(h.front_pixels(), h.independent_full_redraw().as_slice());
    }
    assert_eq!(
        h.upload_counts, uploads_after_init,
        "pure moves must reuse retained textures with 0 uploads"
    );

    // Click ownership & menu identity on the two identically titled "Untitled.txt" windows:
    // Click exposed corner of w_editor (10, 10) -> focuses w_editor (menu 101), not w_vm_a!
    assert_eq!(h.scene.pointer_down(10, 10, 1), Some(w_editor));
    assert_eq!(h.scene.focused_window(), Some(w_editor));
    assert_eq!(h.scene.focused_menu_owner(), Some(MenuOwnerId(101)));

    // Resize w_editor mid-drag -> backing_gen advances, stale gen rejected, but pointer capture,
    // focus, menu owner, and button-up STILL stay bound to w_editor!
    let old_editor_gen = h.scene.window(w_editor).unwrap().backing_gen;
    let new_editor_gen = h.scene.resize_window(w_editor, 56, 44).unwrap();
    assert_ne!(new_editor_gen, old_editor_gen);
    assert!(!h.scene.mark_content_dirty(w_editor, old_editor_gen, None));
    assert_eq!(h.scene.stale_completions_rejected(), 1);
    assert_eq!(h.scene.focused_window(), Some(w_editor));
    assert_eq!(h.scene.focused_menu_owner(), Some(MenuOwnerId(101)));
    assert_eq!(h.scene.pointer_up(1), Some(w_editor));

    h.set_source(w_editor, new_editor_gen, 56, 44, [60, 150, 230, 255]);
    assert!(h.step_frame(true).is_some());
    assert_eq!(h.front_pixels(), h.independent_full_redraw().as_slice());

    // Click exposed area of translucent overlay (25, 65 is below w_editor's y=52 bottom edge)
    // to raise it back on top, start a drag on it, then unmap with work pending:
    // unmap must cancel pointer grab, retire HostWindowId, damage exposed area, and a remap
    // must receive a brand-new HostWindowId.
    assert_eq!(h.scene.pointer_down(25, 65, 1), Some(w_ded));
    assert_eq!(h.scene.focused_menu_owner(), Some(MenuOwnerId(301)));
    assert!(h.scene.unmap_window(w_ded));
    assert_eq!(h.scene.pointer_capture(), None);
    assert_eq!(h.scene.pointer_up(1), None);
    assert!(h.step_frame(true).is_some());
    assert_eq!(h.front_pixels(), h.independent_full_redraw().as_slice());
    assert!(h.scene.retired_backings().is_empty());

    let w_ded_remapped = h.scene.map_window(
        RunId(4),
        Some(MenuOwnerId(301)),
        WindowProvider::GuestDedicated { vm_binding_id: 9 },
        "Dedicated",
        24,
        16,
        60,
        48,
        true,
        220,
    );
    assert_ne!(w_ded_remapped, w_ded, "remapped window must get a fresh HostWindowId");
}

#[test]
fn late_busy_present_preserves_old_front_and_retains_mid_submit_damage() {
    let mut h = SimHarness::new(128, 96);
    let w1 = h.scene.map_window(
        RunId(1),
        None,
        WindowProvider::Native { node_id: 1 },
        "A",
        10,
        10,
        32,
        24,
        false,
        255,
    );
    let g1 = h.scene.window(w1).unwrap().backing_gen;
    h.set_source(w1, g1, 32, 24, [100, 100, 100, 255]);
    let w2 = h.scene.map_window(
        RunId(2),
        None,
        WindowProvider::Native { node_id: 2 },
        "B",
        70,
        40,
        32,
        24,
        false,
        255,
    );
    let g2 = h.scene.window(w2).unwrap().backing_gen;
    h.set_source(w2, g2, 32, 24, [40, 200, 80, 255]);

    assert!(h.step_frame(true).is_some());
    let stable_front_snapshot = h.front_pixels().to_vec();
    let stable_seq = h.scene.visible_seq();
    let stable_slot = h.scene.front_slot();
    assert_eq!(stable_front_snapshot, h.independent_full_redraw());

    // Change #1: move w1 -> begin_frame (submission in flight).
    assert!(h.scene.move_window(w1, 18, 14));
    let (sub1, layers1) = h.scene.begin_frame().unwrap();
    let back = &mut h.slots[sub1.back_slot];
    let gpu_textures = &h.gpu_textures;
    rebuild_damaged_rect(back, h.w, h.h, sub1.damage, &h.bg, &layers1, |wid, bgen| {
        gpu_textures
            .get(&(wid, bgen))
            .map(|t| (t.pixels.as_slice(), t.width, t.height))
    });

    // Change #2 arrives WHILE submission #1 is waiting to present!
    assert!(h.scene.move_window(w2, 82, 52));

    // GPU finishes fence #1 (releasing GPU holds), THEN display reports late `skipped_busy`!
    let _ = h.scene.on_gpu_fence_complete(sub1.gpu_fence);
    assert_eq!(h.scene.gpu_completed_fence(), sub1.gpu_fence);
    assert!(!h.scene.commit_present(sub1, false));

    // Old front slot, visible_seq, and pixel bytes MUST remain completely untouched & readable!
    assert_eq!(h.scene.visible_seq(), stable_seq);
    assert_eq!(h.scene.front_slot(), stable_slot);
    assert_eq!(h.front_pixels(), stable_front_snapshot.as_slice());
    assert_eq!(h.scene.skipped_presents(), 1);

    // Next successful frame MUST show BOTH change #1 AND change #2!
    assert!(h.step_frame(true).is_some());
    assert_eq!(h.scene.visible_seq(), stable_seq + 1);
    assert_eq!(h.front_pixels(), h.independent_full_redraw().as_slice());
}

#[test]
fn capture_pin_preserves_front_bytes_across_two_subsequent_flips() {
    let mut h = SimHarness::new(96, 64);
    let w1 = h.scene.map_window(
        RunId(1),
        None,
        WindowProvider::Native { node_id: 1 },
        "Canvas",
        8,
        8,
        24,
        20,
        false,
        255,
    );
    let g1 = h.scene.window(w1).unwrap().backing_gen;
    h.set_source(w1, g1, 24, 20, [240, 80, 30, 255]);

    assert!(h.step_frame(true).is_some());
    let pin = h.scene.acquire_capture_pin();
    let captured_bytes = h.slots[pin.slot].clone();
    assert_eq!(captured_bytes, h.independent_full_redraw());

    // Flip #1 while capture pin is held.
    assert!(h.scene.move_window(w1, 32, 16));
    let sub1 = h.step_frame(true).unwrap();
    assert_ne!(sub1.back_slot, pin.slot, "pinned front slot must never be reused");
    assert_eq!(h.slots[pin.slot], captured_bytes);
    assert_eq!(h.front_pixels(), h.independent_full_redraw().as_slice());

    // Flip #2 while capture pin is STILL held.
    assert!(h.scene.move_window(w1, 56, 28));
    let sub2 = h.step_frame(true).unwrap();
    assert_ne!(sub2.back_slot, pin.slot, "pinned front slot must stay immutable across 2 flips");
    assert_eq!(h.slots[pin.slot], captured_bytes);
    assert_eq!(h.front_pixels(), h.independent_full_redraw().as_slice());

    assert!(h.scene.release_capture_pin(pin));
    assert_eq!(h.scene.slot_capture_pins(), [0, 0, 0]);
}

#[test]
fn animated_window_120_commits_causes_zero_uploads_of_static_sibling() {
    let mut h = SimHarness::new(128, 96);
    let w_static = h.scene.map_window(
        RunId(1),
        None,
        WindowProvider::Native { node_id: 1 },
        "StaticDoc",
        6,
        6,
        44,
        44,
        false,
        255,
    );
    let g_static = h.scene.window(w_static).unwrap().backing_gen;
    h.set_source(w_static, g_static, 44, 44, [30, 90, 180, 255]);

    let w_anim = h.scene.map_window(
        RunId(2),
        None,
        WindowProvider::GuestV2 {
            vm_binding_id: 3,
            guest_window_id: 2001,
        },
        "Animated",
        60,
        20,
        48,
        48,
        false,
        255,
    );
    let g_anim = h.scene.window(w_anim).unwrap().backing_gen;
    h.set_source(w_anim, g_anim, 48, 48, [10, 20, 30, 255]);

    assert!(h.step_frame(true).is_some());
    assert_eq!(h.upload_counts[&w_static], 1);
    assert_eq!(h.upload_counts[&w_anim], 1);

    for frame in 1..=120u32 {
        let color = [(frame * 2) as u8, (frame * 3) as u8, 200, 255];
        h.set_source(w_anim, g_anim, 48, 48, color);
        assert!(h.scene.mark_content_dirty(w_anim, g_anim, None));
        assert!(h.step_frame(true).is_some());
    }

    assert_eq!(
        h.upload_counts[&w_static], 1,
        "static sibling must have ZERO uploads across 120 animated sibling commits"
    );
    assert_eq!(h.upload_counts[&w_anim], 121);
    assert_eq!(h.front_pixels(), h.independent_full_redraw().as_slice());
}
