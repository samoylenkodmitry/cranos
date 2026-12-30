use alloc::rc::Rc;

use crate::app_window::{AppWindow, first_place};
use cranos_runtime::kernel_client_tasks_tray_hotpath::{
    write_task_toggle_tag_into, write_task_window_detail_into,
};
use cranos_runtime::kernel_json_worker_fileops_vr_tasks_hotpath::StackTaskName;
use cranos_runtime::kernel_services_hotpath::{
    truncate_task_label_prefix, write_task_window_numbers_into,
};
use cranos_runtime::kernel_ui_registry_launcher_hotpath::StackOrSpillList;
use cranos_runtime::tasks::{Action, Plot};
use cranos_shell::controls::{Action as Click, IconButton, ToggleButton};
use cranos_shell::icons::Symbol;
use cranos_shell::theme::{palette, radius, size, space, strong};
use cranpose::{Stroke, prelude::*, rememberWindowStateAt};

use super::state::{
    bind_window, clear_window_states_if_any, registry, retain_window_states, view_action,
};

/// Buttons that open the tasks. A task with a window has the accent color.
#[composable(no_skip)]
pub fn TaskLauncher(revision: u64) {
    let _ = revision;
    let mut tasks = StackOrSpillList::<(StackTaskName, bool, u64), 12>::new();
    {
        let r = registry();
        for t in r.tasks() {
            tasks.push((
                StackTaskName::from_str_inline(t.name()),
                t.surface().is_some(),
                t.status().handle,
            ));
        }
    }
    let mut iter = tasks.into_iter();
    while let Some(first) = iter.next() {
        let row = [Some(first), iter.next(), iter.next()];
        Row(
            Modifier::empty().fill_max_width(),
            RowSpec::default().horizontal_arrangement(LinearArrangement::spaced_by(space::S)),
            move || {
                for (name, visible, handle) in row.iter().flatten() {
                    let handle = *handle;
                    let name_str = name.as_str();
                    let label = match truncate_task_label_prefix(name_str) {
                        Some(prefix) => {
                            let mut s = String::with_capacity(prefix.len() + 3);
                            s.push_str(prefix);
                            s.push('…');
                            s
                        }
                        None => String::from(name_str),
                    };
                    let mut tag = String::with_capacity(26);
                    write_task_toggle_tag_into(&mut tag, handle);
                    ToggleButton(tag, label, *visible, move || {
                        let _ = crate::applications::open(handle);
                    });
                }
            },
        );
    }
}

#[composable]
pub fn TaskWindows(revision: u64, front: Option<WindowState>) {
    let _ = revision;
    let mut views = StackOrSpillList::<_, 8>::new();
    let mut active_ids = StackOrSpillList::<u64, 8>::new();
    {
        let r = registry();
        for t in r.tasks() {
            if let Some(surface_id) = t.surface() {
                active_ids.push(surface_id);
                views.push((
                    surface_id,
                    StackTaskName::from_str_inline(t.name()),
                    t.program(),
                    t.latest(),
                    t.peak(),
                    Rc::new(t.series()),
                ));
            }
        }
    }
    if views.is_empty() {
        clear_window_states_if_any();
        return;
    }
    retain_window_states(active_ids);
    for (id, name, program, latest, peak, series) in views {
        cranpose::key(0x5441_534b_0000_0000u64 ^ id, move || {
            let place = first_place(70.0 + (id % 8) as f32 * 28.0, 430.0, 256.0);
            let state = rememberWindowStateAt(place.x, place.y, 430.0, 256.0);
            bind_window(id, state);
            let series = Rc::clone(&series);
            let p = palette();
            let accent = p.teal;
            let mut numbers_buf = String::with_capacity(48);
            write_task_window_numbers_into(latest, peak, program.sensor.unit(), &mut numbers_buf);
            let numbers = Rc::new(numbers_buf);
            let stop = Rc::new(move || view_action(id, Action::Stop));
            let mut detail = String::with_capacity(program.sensor.key().len() + 20);
            write_task_window_detail_into(&mut detail, program.sensor.key(), program.mean);
            let name_str = name.as_str();
            let window = AppWindow {
                id: String::from(name_str),
                title: String::from(name_str),
                detail,
                state,
                active: front == Some(state),
                limits: None,
                on_close: Click::new(move || {
                    view_action(id, Action::Close);
                }),
                on_resized: Rc::new(|_, _| {}),
                inset: 80.0,
            };
            AppWindow(
                window,
                Modifier::empty(),
                move || {
                    let stop = Rc::clone(&stop);
                    IconButton(
                        "app:stop".into(),
                        "Stop".into(),
                        Symbol::Power,
                        false,
                        true,
                        move || {
                            stop();
                        },
                    );
                },
                move || {
                    let numbers = Rc::clone(&numbers);
                    let series = Rc::clone(&series);
                    Column(
                        Modifier::empty().fill_max_size().padding(space::M),
                        ColumnSpec::default()
                            .vertical_arrangement(LinearArrangement::spaced_by(space::S)),
                        move || {
                            Text(
                                String::from(numbers.as_str()),
                                Modifier::empty(),
                                strong(p.label, size::HEADING),
                            );
                            let points = Rc::clone(&series);
                            Box(
                                Modifier::empty()
                                    .fill_max_width()
                                    .weight(1.0)
                                    .background(p.content)
                                    .rounded_corners(radius::CONTROL)
                                    .draw_behind(move |scope| {
                                        let size = scope.size();
                                        let bottom = size.height - 5.0;
                                        let max =
                                            points.iter().flatten().copied().fold(1.0f32, f32::max);
                                        let dx = (size.width - 12.0)
                                            / points.len().saturating_sub(1).max(1) as f32;
                                        let mut prev = None;
                                        for (idx, v) in points.iter().enumerate() {
                                            let Some(v) = v else {
                                                prev = None;
                                                continue;
                                            };
                                            let x = 6.0 + idx as f32 * dx;
                                            let pt =
                                                Point::new(x, bottom - *v / max * (bottom - 6.0));
                                            let brush = Brush::solid(accent);
                                            match (program.plot, prev) {
                                                (Plot::Bars, _) => scope.draw_line(
                                                    brush,
                                                    Point::new(x, bottom),
                                                    pt,
                                                    Stroke::new((dx * 0.75).clamp(1.0, 9.0)),
                                                ),
                                                (Plot::Line, Some(a)) => {
                                                    scope.draw_line(brush, a, pt, Stroke::new(2.0))
                                                }
                                                (Plot::Line, None) => {
                                                    scope.draw_circle(brush, pt, 2.0)
                                                }
                                            }
                                            prev = Some(pt);
                                        }
                                    }),
                                BoxSpec::default(),
                                || {},
                            );
                        },
                    );
                },
            );
        });
    }
}
