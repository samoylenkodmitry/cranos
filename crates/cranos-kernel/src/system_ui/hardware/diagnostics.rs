use alloc::rc::Rc;
use alloc::string::String;

use cranos_runtime::health;
use cranos_runtime::kernel_system_ui_vr_host_hotpath::{
    append_cpu_triage_into, append_mem_triage_into, append_u64_suffix_into,
};
use cranos_runtime::snapshot_store_init::StoreInitPhase;
use cranos_runtime::ui_frame_hotpath::{
    ReportMarkKind, report_line_mark, write_drawing_stats_into,
};
use cranos_shell::controls::{Badge, ButtonKind, Details, Group};
use cranos_shell::theme::{palette, size, space, strong, text};
use cranpose::prelude::*;

use crate::ui::UiAction;
use crate::ui_kit::Shared;

use super::super::shell::{Rows, SystemTab, SystemViewProps, button, title};

pub(in crate::system_ui) fn snapshot_store_row(rows: &Rows) {
    let phase = crate::vm_snapshot_store::create::phase();
    let detail = phase.detail();
    match phase {
        StoreInitPhase::Idle => rows.value("Saved program memory", detail),
        StoreInitPhase::Creating { paused: true, .. } => {
            rows.row("Saved program memory", detail, || {
                Badge("Paused".into(), palette().orange)
            });
        }
        StoreInitPhase::Creating { paused: false, .. } => {
            rows.row("Saved program memory", detail, || {
                Badge("Preparing".into(), palette().accent)
            });
        }
        StoreInitPhase::Ready { .. } => {
            rows.row("Saved program memory", detail, || {
                Badge("Ready".into(), palette().green)
            });
        }
        StoreInitPhase::Unavailable { .. } => {
            rows.row("Saved program memory", detail, || {
                Badge("Not saved".into(), palette().orange)
            });
        }
    }
}

pub(in crate::system_ui) fn diagnostics_page(props: &Rc<SystemViewProps>, shared: &Shared) {
    let (sh, has_model) = (Rc::clone(shared), props.has_model);
    title(SystemTab::Triage, move || {
        if has_model {
            button(
                &sh,
                "diagnostics:ask",
                "Ask the AI Model",
                ButtonKind::Normal,
                UiAction::DiagnoseTriageWithLlm,
            );
        }
        button(
            &sh,
            "diagnostics:refresh",
            "Check Again",
            ButtonKind::Normal,
            UiAction::RefreshTriage,
        );
    });
    let (p_mem, sh) = (Rc::clone(props), Rc::clone(shared));
    Group(move || {
        let rows = Rows::default();
        let (runs, sh) = (p_mem.memory.runs, Rc::clone(&sh));
        rows.row(p_mem.memory.line(), p_mem.memory.detail(), move || {
            if !runs {
                button(
                    &sh,
                    "diagnostics:memory",
                    "Check Memory Again",
                    ButtonKind::Normal,
                    UiAction::CheckMemory,
                );
            }
        });
        snapshot_store_row(&rows);
    });
    let p_rep = Rc::clone(props);
    let checking = crate::triage_look::is_running();
    Group(move || {
        let p = palette();
        let rows = Rows::default();
        if p_rep.report.is_empty() || checking {
            rows.note("The check of the hardware runs.");
        }
        for part in health::parts(&p_rep.report) {
            let (word, color) = match part.state {
                health::State::Good => ("Good", p.green),
                health::State::Warning => ("Warning", p.orange),
                health::State::Problem => ("Problem", p.red),
            };
            rows.row(part.name, part.text, move || Badge(word.into(), color));
        }
    });
    let p_det = Rc::clone(props);
    Details("diagnostics:details".into(), move || {
        computer(&p_det);
        let p_lines = Rc::clone(&p_det);
        Group(move || {
            let base = p_lines.report.as_ptr() as usize;
            for line in p_lines.report.lines() {
                if line.trim().is_empty() {
                    continue;
                }
                let start = line.as_ptr() as usize - base;
                let end = start + line.len();
                ReportLine(Rc::clone(&p_lines.report), start, end);
            }
        });
    });
}

fn computer(props: &Rc<SystemViewProps>) {
    let p_sys = Rc::clone(props);
    Group(move || {
        let sys = &p_sys.sys;
        let present = crate::fb::ui_present_stats();
        let mut drawing = String::with_capacity(112);
        write_drawing_stats_into(
            &mut drawing,
            present.mode,
            present.last_us,
            present.avg_us,
            present.gpu_blits,
            present.cpu_blits,
            present.total_bytes,
        );
        let mut proc_line = String::with_capacity(sys.cpu_brand.len() + sys.simd_label.len() + 36);
        append_cpu_triage_into(
            &mut proc_line,
            &sys.cpu_brand,
            sys.logical_cores,
            sys.physical_cores,
            &sys.simd_label,
        );
        let mut handoff = String::with_capacity(24);
        append_u64_suffix_into(&mut handoff, sys.barrier_ns, " ns");
        let mut mem_line = String::with_capacity(56);
        append_mem_triage_into(&mut mem_line, sys.ram_mib, sys.huge_pages_1g, sys.arena_mib);
        let mut boot_line = String::with_capacity(24);
        append_u64_suffix_into(&mut boot_line, sys.boot_ms, " ms");
        let rows = Rows::default();
        rows.row("Processor", proc_line, || {});
        rows.row("Core handoff", handoff, || {});
        rows.row("Memory", mem_line, || {});
        rows.row("Storage", sys.storage_summary.as_str(), || {});
        rows.row("Display", sys.gop_res.as_str(), || {});
        rows.row("Drawing", drawing, || {});
        rows.row("Input", sys.input_summary.as_str(), || {});
        rows.row("Network", sys.net_summary.as_str(), || {});
        rows.row("Sound", sys.audio_summary.as_str(), || {});
        rows.row("Start", boot_line, || {});
    });
}

#[composable]
fn ReportLine(report: Rc<str>, start: usize, end: usize) {
    let p = palette();
    let line_slice = &report[start..end];
    let body = line_slice.trim_start();
    let mark = report_line_mark(line_slice).map(|(kind, name, offset)| {
        let color = match kind {
            ReportMarkKind::Problem => p.red,
            ReportMarkKind::Warning => p.orange,
            ReportMarkKind::Good => p.green,
        };
        (name, color, offset)
    });
    let heading = body.ends_with(':') && !line_slice.starts_with(' ');
    Row(
        Modifier::empty().fill_max_width().padding_symmetric(
            0.0,
            if heading || mark.is_some() {
                space::XS
            } else {
                1.0
            },
        ),
        RowSpec::default()
            .horizontal_arrangement(LinearArrangement::spaced_by(space::S))
            .vertical_alignment(VerticalAlignment::CenterVertically),
        move || {
            let line = &report[start..end];
            match mark {
                Some((name, color, offset)) => {
                    Badge(String::from(name), color);
                    Text(
                        String::from(&line[offset..]),
                        Modifier::empty().weight(1.0),
                        text(p.label, size::BODY),
                    );
                }
                None => {
                    let style = if heading {
                        strong(p.label, size::BODY)
                    } else {
                        text(p.label_secondary, size::CAPTION)
                    };
                    Text(String::from(line), Modifier::empty(), style);
                }
            }
        },
    );
}
