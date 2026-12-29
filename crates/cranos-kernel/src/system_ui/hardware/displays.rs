use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::gpu_protocol::displays::{DisplayInventory, Mode};
use cranos_runtime::kernel_system_ui_vr_host_hotpath::{
    append_screen_dims_into, append_u64_suffix_into,
};
use cranos_runtime::kernel_sysui_fs_intents_hotpath::join2;
use cranos_runtime::system_config::{DisplayLayout, DisplayOutputPref};
use cranos_runtime::ui_frame_hotpath::write_display_mode_into;
use cranos_shell::controls::{Badge, ButtonKind, Group, SectionTitle};
use cranos_shell::theme::palette;

use crate::desktop::AppId;
use crate::ui::UiAction;
use crate::ui_kit::{PopUp, Shared, choice, edit};

use super::super::shell::{Rows, SystemTab, SystemViewProps, button, hint, title};

pub(in crate::system_ui) fn displays_page(props: &Rc<SystemViewProps>, shared: &Shared) {
    let sh = Rc::clone(shared);
    title(SystemTab::Displays, move || {
        button(
            &sh,
            "displays:vr",
            "Open CranVR",
            ButtonKind::Normal,
            UiAction::WinOpen(AppId::CranVr),
        );
        button(
            &sh,
            "displays:refresh",
            "Detect Displays",
            ButtonKind::Normal,
            UiAction::RefreshDisplays,
        );
    });
    let (width, height) = crate::fb::screen_dims();
    Group(move || {
        let mut main_dims = String::with_capacity(24);
        append_screen_dims_into(&mut main_dims, width, height);
        Rows::default().row("Main display", main_dims, || {
            Badge("In use".into(), palette().green);
        });
    });
    SectionTitle("Outputs of the Graphics Card".into());
    let (p_out, sh) = (Rc::clone(props), Rc::clone(shared));
    Group(move || {
        let rows = Rows::default();
        let Some(outputs) = &p_out.display_outputs else {
            rows.note("The graphics service does not run. Open an app with GPU graphics or CranVR, then detect the displays again.");
            return;
        };
        if outputs.items.is_empty() {
            rows.note("The graphics service found no output.");
        }
        for (out_idx, output) in outputs.items.iter().enumerate() {
            output_rows(
                &rows,
                outputs,
                out_idx,
                p_out.cfg.display_pref(&output.name()),
                &sh,
            );
        }
    });
    SectionTitle("Virtual Displays".into());
    let (displays, connected) = (Rc::clone(&props.virtual_displays), props.vr_connected);
    Group(move || {
        let rows = Rows::default();
        if displays.is_empty() {
            rows.note(if connected {
                "The headset is connected and shows no virtual desktop."
            } else {
                "No virtual display is active. CranVR pairs a headset and opens one."
            });
        }
        for d in displays.iter() {
            let mut mode = String::with_capacity(32);
            write_display_mode_into(&mut mode, d.width, d.height, d.fps, None, false);
            rows.row(d.label.clone(), d.transport.clone(), move || hint(&mode));
        }
    });
}

fn output_rows(
    rows: &Rows,
    outputs: &Rc<DisplayInventory>,
    out_idx: usize,
    saved: Option<&DisplayOutputPref>,
    shared: &Shared,
) {
    let Some(output) = outputs.items.get(out_idx) else {
        return;
    };
    let name: Rc<str> = Rc::from(output.name());
    let p = palette();
    let (state, color) = match output.connected {
        Some(true) => ("Connected", p.green),
        Some(false) => ("Not connected", p.gray),
        None => ("Unknown", p.orange),
    };
    let best = output.current.as_ref().or(output.preferred_mode());
    let detail = match best {
        Some(m) => {
            let mut s = String::with_capacity(40);
            write_display_mode_into(
                &mut s,
                m.width,
                m.height,
                m.hz_rounded(),
                Some(output.mode_count as usize),
                false,
            );
            s
        }
        None => {
            let mut s = String::with_capacity(16);
            append_u64_suffix_into(&mut s, u64::from(output.mode_count), " modes");
            s
        }
    };
    let layout = saved.map_or(DisplayLayout::Mirror, |s| s.layout);
    // The present mode comes first, then the saved mode, then the mode that the display prefers.
    let mode = |m: &Mode| (m.width, m.height, m.millihz);
    let now = output
        .current
        .as_ref()
        .map(mode)
        .or(saved.map(|s| (s.width, s.height, s.millihz)))
        .or(output.preferred_mode().map(mode))
        .unwrap_or((1920, 1080, 60_000));
    let ready = output.connected == Some(true) && !output.modes.is_empty();
    let (sh, inv_row, name_row) = (Rc::clone(shared), Rc::clone(outputs), Rc::clone(&name));
    rows.row(&*name, detail, move || {
        Badge(state.into(), color);
        if !ready {
            return;
        }
        let Some(output) = inv_row.items.get(out_idx) else {
            return;
        };
        let mut choices = Vec::with_capacity(output.modes.len());
        for m in &output.modes {
            let mut label = String::with_capacity(32);
            write_display_mode_into(
                &mut label,
                m.width,
                m.height,
                m.hz_rounded(),
                None,
                m.is_preferred(),
            );
            let on = (m.width, m.height, m.hz_rounded()) == (now.0, now.1, (now.2 + 500) / 1000);
            let (width, height, millihz) = (m.width, m.height, m.millihz);
            let nm = Rc::clone(&name_row);
            choices.push(choice(
                label,
                on,
                edit(&sh, move |s| {
                    s.actions.push(UiAction::ApplyDisplayMode {
                        name: String::from(&*nm),
                        enabled: true,
                        width,
                        height,
                        millihz,
                        layout,
                    });
                }),
            ));
        }
        PopUp(
            &sh,
            &join2("display:mode:", &name_row),
            "Resolution",
            choices,
        );
        if !name_row.starts_with("eDP-") {
            let layouts = [
                DisplayLayout::Mirror,
                DisplayLayout::ExtendRight,
                DisplayLayout::ExtendLeft,
                DisplayLayout::Off,
            ];
            let choices = layouts.map(|l| {
                let nm = Rc::clone(&name_row);
                choice(
                    l.label(),
                    layout == l,
                    edit(&sh, move |s| {
                        s.actions.push(UiAction::ApplyDisplayMode {
                            name: String::from(&*nm),
                            enabled: l != DisplayLayout::Off,
                            width: now.0,
                            height: now.1,
                            millihz: now.2,
                            layout: l,
                        });
                    }),
                )
            });
            PopUp(
                &sh,
                &join2("display:layout:", &name_row),
                "Arrangement",
                choices.into(),
            );
        }
    });
}
