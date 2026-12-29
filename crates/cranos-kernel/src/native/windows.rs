use core::cell::Cell;
use std::rc::Rc;

use cranos_runtime::{
    kernel_audio_acpi_native_hotpath::clamp_native_window_size,
    kernel_dock_native_vr_storage_pass2_hotpath::{
        clamp_native_pointer_pos, native_window_place_step,
    },
    kernel_ui_registry_launcher_hotpath::StackOrSpillList,
    lifecycle::Command,
    surface::{BUTTON, Binding, KEY, MOTION, RESIZE},
};
use cranos_shell::{
    controls::{Action, IconButton},
    icons::Symbol,
};
use cranpose::{prelude::*, rememberWindowStateAt};
use cranpose_ui::{FocusRequester, ImageBitmap, KeyEvent};

use super::app::{apps, dirty};
use super::documents;
use super::host::{bind_window, dispatch, sampled};
use crate::{
    app_window::{AppWindow, HEADER_H, Limits, first_place},
    cpu,
};

fn send_key(id: Binding, key: &KeyEvent) -> bool {
    let Some((scalar, bits)) = cranos_window::encode(key) else {
        return false;
    };
    let mut list = apps();
    let Some(v) = list
        .iter_mut()
        .filter_map(|a| a.view.as_mut())
        .find(|v| v.channel.id == id)
    else {
        return false;
    };
    v.channel.push(id, KEY, scalar, bits, cpu::now_nanos())
}

fn resize(id: Binding, w: f32, h: f32) {
    let mut list = apps();
    let Some(v) = list
        .iter_mut()
        .filter_map(|a| a.view.as_mut())
        .find(|v| v.channel.id == id)
    else {
        return;
    };
    let size = clamp_native_window_size(w, h, HEADER_H);
    if v.requested.unwrap_or((v.width, v.height)) != size {
        v.requested = Some(size);
        v.channel.push(id, RESIZE, size.0, size.1, cpu::now_nanos());
        dirty();
    }
}

fn pointer(id: Binding, kind: PointerEventKind, pos: Point) {
    let mut list = apps();
    let Some(v) = list
        .iter_mut()
        .filter_map(|a| a.view.as_mut())
        .find(|v| v.channel.id == id)
    else {
        return;
    };
    let pressed = match kind {
        PointerEventKind::Down => Some(1),
        PointerEventKind::Up | PointerEventKind::Cancel => Some(0),
        PointerEventKind::Move => None,
        _ => return,
    };
    let Some((px, py)) = clamp_native_pointer_pos(pos.x, pos.y, v.width, v.height) else {
        return;
    };
    let now = cpu::now_nanos();
    v.channel.push(id, MOTION, px, py, now);
    if let Some(down) = pressed {
        v.channel.push(id, BUTTON, 272, down, now);
    }
}

struct NativeWindowSnapshot {
    index: usize,
    adaptive: bool,
    has_files: bool,
    handle: u64,
    name: String,
    id: Binding,
    focus_gen: u64,
    w: f32,
    h: f32,
    image: ImageBitmap,
    seq: u64,
}

#[derive(Clone)]
struct CachedNativeCallbacks {
    key: (u64, Binding),
    on_close: Action,
    on_resized: Rc<dyn Fn(f32, f32)>,
}

#[composable(no_skip)]
pub fn Windows(revision: u64, front: Option<WindowState>) {
    let _ = revision;
    let mut snapshots: StackOrSpillList<NativeWindowSnapshot, 8> = StackOrSpillList::new();
    {
        let list = apps();
        for (n, app) in list.iter().enumerate() {
            let (Some(process), Some(v)) = (app.process.as_ref(), app.view.as_ref()) else {
                continue;
            };
            let Some(front_img) = v.front.clone() else {
                continue;
            };
            let (width, height) = v.requested.unwrap_or((v.width, v.height));
            snapshots.push(NativeWindowSnapshot {
                index: n,
                adaptive: process.adaptive,
                has_files: process.services.files.is_ok(),
                handle: app.life.status().handle,
                name: app.name.clone(),
                id: v.channel.id,
                focus_gen: v.focus_gen,
                w: width as f32,
                h: height as f32,
                image: front_img,
                seq: v.channel.frames,
            });
        }
    }
    for snap in snapshots {
        let NativeWindowSnapshot {
            index,
            adaptive,
            has_files,
            handle,
            name,
            id,
            focus_gen,
            w,
            h,
            image,
            seq,
        } = snap;
        cranpose::key(0x5052_4f43_0000_0000u64 ^ id.surface, move || {
            let place = first_place(native_window_place_step(index), w, h + HEADER_H);
            let state = rememberWindowStateAt(place.x, place.y, w, h + HEADER_H);
            bind_window(id, state);
            let focus = remember(FocusRequester::new).with(Clone::clone);
            let last_focus = remember(|| Cell::new(0u64));
            if adaptive && last_focus.with(Cell::get) != focus_gen {
                last_focus.with(|c| c.set(focus_gen));
                let _ = focus.request_focus();
            }
            let cb_cache = remember(|| {
                std::cell::RefCell::new(CachedNativeCallbacks {
                    key: (handle, id),
                    on_close: Action::new(move || {
                        let _ = dispatch(
                            handle,
                            Command::Close {
                                run: id.instance,
                                surface: id.surface,
                            },
                        );
                    }),
                    on_resized: Rc::new(move |w, h| resize(id, w, h)),
                })
            });
            let (on_close, on_resized) = cb_cache.with(|cell| {
                let mut cb = cell.borrow_mut();
                if cb.key != (handle, id) {
                    cb.key = (handle, id);
                    cb.on_close = Action::new(move || {
                        let _ = dispatch(
                            handle,
                            Command::Close {
                                run: id.instance,
                                surface: id.surface,
                            },
                        );
                    });
                    cb.on_resized = Rc::new(move |w, h| resize(id, w, h));
                }
                (cb.on_close.clone(), Rc::clone(&cb.on_resized))
            });
            let window = AppWindow {
                id: name.clone(),
                title: name,
                detail: String::new(),
                state,
                active: front == Some(state),
                limits: adaptive.then_some(Limits {
                    min: Size::new(300., 120. + HEADER_H),
                    max: Size::new(1920., 1080. + HEADER_H),
                }),
                on_close,
                on_resized,
                inset: 96.,
            };
            AppWindow(
                window,
                Modifier::empty().on_preview_key_event(move |key| adaptive && send_key(id, key)),
                move || {
                    if has_files {
                        IconButton(
                            "app:files".into(),
                            "Files".into(),
                            Symbol::Folder,
                            false,
                            true,
                            move || documents::open(id),
                        );
                    }
                    IconButton(
                        "app:stop".into(),
                        "Stop".into(),
                        Symbol::Power,
                        false,
                        true,
                        move || {
                            let _ = dispatch(handle, Command::Stop { run: id.instance });
                        },
                    );
                },
                move || {
                    let pixels = image.clone();
                    let target = if adaptive {
                        Modifier::empty().focus_requester(&focus).focus_target()
                    } else {
                        Modifier::empty()
                    };
                    let click_focus = focus.clone();
                    Box(
                        target
                            .test_tag("app:view")
                            .size_points(w, h)
                            .clip_to_bounds()
                            .draw_behind(move |scope| {
                                scope.draw_image(pixels.clone());
                                sampled(id, state, seq);
                            })
                            .pointer_input(id.surface, move |scope| {
                                let focus = click_focus.clone();
                                async move {
                                    scope
                                        .await_pointer_event_scope(|events| async move {
                                            loop {
                                                let event = events.await_pointer_event().await;
                                                if adaptive && event.kind == PointerEventKind::Down
                                                {
                                                    let _ = focus.request_focus();
                                                }
                                                pointer(id, event.kind, event.position);
                                            }
                                        })
                                        .await;
                                }
                            }),
                        BoxSpec::default(),
                        || {},
                    );
                },
            );
        });
    }
    documents::Picker(revision, front);
}
