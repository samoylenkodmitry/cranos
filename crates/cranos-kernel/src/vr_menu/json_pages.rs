use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;

use cranos_runtime::kernel_json_worker_fileops_vr_tasks_hotpath::{
    VrHandControlsView, VrMenuButtonView, VrMenuControlsView, VrMenuHeadsetView, VrMenuJsonWriter,
    VrMenuOptView, VrMenuPressView,
};
use cranos_runtime::kernel_llm_loader_audio_idt_hotpath::vr_menu_json_buffer_cap;
use cranos_runtime::kernel_mmio_snap_tls_hotpath::write_vr_pairing_title_into;
use cranvr_common::controls::HandControls;
use cranvr_common::menu::{Button, Buttons, ChoiceShape, Item, Page, Press, Style, Tone};
use cranvr_host_core::app_model::{AppModel, AppSettings};
use cranvr_host_core::pages::pages as core_pages;

/// Builds all canonical CranVR pages via `cranvr_host_core::pages::pages`, injecting only a
/// temporary pairing-approval banner at the top of `play` while a new headset awaits approval.
pub fn build_pages(
    settings: &AppSettings,
    model: &AppModel,
    pending_approval: Option<&(String, String)>,
) -> Vec<Page> {
    let mut pages = core_pages(settings, model);
    if let Some((headset_name, code)) = pending_approval
        && let Some(play) = pages
            .iter_mut()
            .find(|p| p.id == cranvr_host_core::pages::PLAY)
    {
        let mut title = String::with_capacity(headset_name.len() + code.len() + 32);
        write_vr_pairing_title_into(&mut title, headset_name, code);
        let banner = [
            Item::Heading {
                text: String::from("Headset Pairing Request"),
            },
            Item::Buttons(Buttons {
                title,
                detail: String::from("Verify this code matches the headset before approving."),
                hint: String::new(),
                buttons: vec![
                    Button::run("Approve Headset", "vr.approve").styled(Style::Primary),
                    Button::run("Deny", "vr.deny").styled(Style::Danger),
                ],
            }),
        ];
        play.items.splice(0..0, banner);
    }
    pages
}

fn hand_controls_view(hand: HandControls) -> VrHandControlsView {
    VrHandControlsView {
        trigger: hand.trigger.key(),
        grip: hand.grip.key(),
        primary: hand.primary.key(),
        secondary: hand.secondary.key(),
        stick_click: hand.stick_click.key(),
        stick_vertical: hand.stick_vertical.key(),
        stick_horizontal: hand.stick_horizontal.key(),
        menu: hand.menu.key(),
    }
}

fn tone_key(tone: Tone) -> &'static str {
    match tone {
        Tone::Normal => "normal",
        Tone::Muted => "muted",
        Tone::Good => "good",
        Tone::Warn => "warn",
    }
}

fn choice_shape_key(shape: ChoiceShape) -> Option<&'static str> {
    match shape {
        ChoiceShape::Keys => None,
        ChoiceShape::Cubes => Some("cubes"),
        ChoiceShape::Gems => Some("gems"),
        ChoiceShape::Petals => Some("petals"),
        ChoiceShape::Arc => Some("arc"),
        ChoiceShape::Stepper => Some("stepper"),
    }
}

fn button_style_key(style: Style) -> &'static str {
    match style {
        Style::Normal => "normal",
        Style::Primary => "primary",
        Style::Danger => "danger",
    }
}

/// Builds the canonical `vr-menu.json` string sent to Quest 3 and served by `GET /vr/menu`.
pub fn build_menu_json(
    settings: &AppSettings,
    model: &AppModel,
    pending_approval: Option<&(String, String)>,
    notice: Option<&str>,
) -> String {
    let pages = build_pages(settings, model, pending_approval);
    let cap = vr_menu_json_buffer_cap(
        pending_approval.is_some(),
        model.games.len(),
        model.desktop_windows.len(),
    );
    let controls = VrMenuControlsView {
        left: hand_controls_view(settings.controls.left),
        right: hand_controls_view(settings.controls.right),
        models_in_game: settings.controls.models_in_game.key(),
        menu_hand: settings.controls.menu_hand.key(),
    };
    let headset = VrMenuHeadsetView {
        room: settings.headset_room.as_deref(),
        volume: settings.headset_volume,
        interface: settings.headset_interface.as_deref(),
        theme: settings.headset_theme.as_deref(),
        super_resolution: settings.headset_super_resolution.as_deref(),
    };
    let mut out = String::with_capacity(cap);
    let mut writer = VrMenuJsonWriter::begin(&mut out, &controls, &headset, notice);
    for page in &pages {
        writer.begin_page(&page.id, &page.title, &page.short, page.listed);
        for item in &page.items {
            match item {
                Item::Heading { text } => writer.push_heading(text),
                Item::Text { text, tone } => writer.push_text(text, tone_key(*tone)),
                Item::Choice(c) => writer.push_choice(
                    &c.id,
                    c.subject.as_deref(),
                    &c.label,
                    c.options.iter().map(|o| VrMenuOptView {
                        value: &o.value,
                        label: &o.label,
                    }),
                    &c.value,
                    &c.hint,
                    c.restarts,
                    choice_shape_key(c.shape),
                ),
                Item::Toggle(t) => writer.push_toggle(
                    &t.id,
                    t.subject.as_deref(),
                    &t.label,
                    t.on,
                    &t.hint,
                    t.restarts,
                ),
                Item::Field(f) => {
                    writer.push_field(&f.id, f.subject.as_deref(), &f.label, &f.value, &f.hint)
                }
                Item::Buttons(row) => writer.push_buttons(
                    &row.title,
                    &row.detail,
                    row.buttons.iter().map(|b| VrMenuButtonView {
                        label: &b.label,
                        press: match &b.press {
                            Press::Run { id, subject } => VrMenuPressView::Run {
                                id,
                                subject: subject.as_deref(),
                            },
                            Press::Open { page } => VrMenuPressView::Open { page },
                        },
                        style: button_style_key(b.style),
                        running: &b.running,
                        busy: b.busy,
                    }),
                    &row.hint,
                ),
            }
        }
        writer.end_page();
    }
    writer.finish();
    out
}
