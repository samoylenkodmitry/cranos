use alloc::rc::Rc;
use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::kernel_io_fs_xhci_ax200_hotpath::ModelSourcePrefix;
use cranos_runtime::ui_apps_drvhost_hotpath::{
    write_counted_header_into, write_model_detail_into, write_model_loading_speed_into,
    write_model_place_into, write_percent_label_into, write_prefixed_str_into,
    write_prefixed_u64_into,
};
use cranos_shell::controls::{
    Badge, ButtonKind, Details, EmptyState, Group, GroupRow, Note, PageTitle, PushButton,
    SectionTitle, Separator,
};
use cranos_shell::icons::Symbol;
use cranos_shell::theme::{palette, radius, size, space, text};
use cranpose::prelude::*;

use crate::desktop::AppId;
use crate::ext4::{DiscoveredModel, ModelSource};
use crate::ui::{ModelLoadProgress, UiAction};
use crate::ui_kit::{Shared, act};

use super::common::page;

/// What the Models window shows.
#[derive(Clone)]
pub struct ModelsState {
    pub models: Rc<Vec<DiscoveredModel>>,
    pub active: Option<usize>,
    pub gpu_ready: bool,
    pub gpu_status: Rc<str>,
    pub loading: Option<ModelLoadProgress>,
    pub error: Option<String>,
    pub scanned: bool,
    pub volume_counts: [usize; 3],
}

pub(crate) fn model_place(model: &DiscoveredModel, volume_counts: [usize; 3]) -> String {
    let (kind, count) = match model.source {
        ModelSource::Ext4 => (ModelSourcePrefix::Ext4, volume_counts[0]),
        ModelSource::Exfat => (ModelSourcePrefix::Exfat, volume_counts[1]),
        ModelSource::Iso => (ModelSourcePrefix::Iso, volume_counts[2]),
    };
    let mut out = String::with_capacity(24 + model.path.len());
    write_model_place_into(kind, model.vol_idx, count, &model.path, &mut out);
    out
}

/// Models on the disks. The page Diagnostics has the facts about the computer that runs them.
#[composable(no_skip)]
pub fn ModelsView(state: Rc<ModelsState>, scroll: ScrollState, shared: Shared) {
    page(
        Modifier::empty().fill_max_size(),
        palette().window,
        scroll,
        space::XS,
        move || {
            let p = palette();
            let (st, sh) = (Rc::clone(&state), Rc::clone(&shared));
            PageTitle(AppId::Models.name().into(), move || {
                if !st.models.is_empty() {
                    Badge(
                        String::from(&*st.gpu_status),
                        if st.gpu_ready {
                            palette().green
                        } else {
                            palette().gray
                        },
                    );
                    PushButton(
                        "models:scan".into(),
                        "Scan Again".into(),
                        ButtonKind::Normal,
                        true,
                        act(&sh, UiAction::RescanModels),
                    );
                }
            });
            if state.loading.is_some() {
                progress(&state);
            }
            if state.error.is_some() {
                Note("The model did not load.".into(), p.red);
                let st_err = Rc::clone(&state);
                Details("models:details".into(), move || {
                    if let Some(error) = &st_err.error {
                        Note(error.clone(), palette().label_secondary);
                    }
                });
            }
            if state.models.is_empty() {
                let (title, help, label) = if state.scanned {
                    (
                        "No Models on the Disks",
                        "Copy a model file with the ending .gguf to a disk. Then scan again.",
                        "Scan Again",
                    )
                } else {
                    (
                        "No Models Yet",
                        "CranOS did not search the disks for models.",
                        "Scan Disks",
                    )
                };
                let sh = Rc::clone(&shared);
                EmptyState(Symbol::Box, title.into(), help.into(), move || {
                    PushButton(
                        "models:scan".into(),
                        label.into(),
                        ButtonKind::Primary,
                        true,
                        act(&sh, UiAction::RescanModels),
                    );
                });
            } else {
                model_rows(&state, &shared);
            }
        },
    );
}

fn progress(state: &Rc<ModelsState>) {
    let Some(loading) = &state.loading else {
        return;
    };
    let part = (loading.done_bytes as f32 / loading.total_bytes.max(1) as f32).clamp(0.0, 1.0);
    let mut title = String::with_capacity(8 + loading.title.len());
    write_prefixed_str_into(&mut title, "Loading ", &loading.title);
    SectionTitle(title);
    let st = Rc::clone(state);
    Group(move || {
        let Some(loading) = &st.loading else {
            return;
        };
        let mut speed = String::with_capacity(48 + loading.stage.len());
        write_model_loading_speed_into(
            &mut speed,
            loading.done_bytes,
            loading.total_bytes,
            loading.mb_per_sec,
            &loading.stage,
        );
        GroupRow(loading.path.clone(), speed, move || {
            let mut pct = String::with_capacity(8);
            write_percent_label_into(&mut pct, u64::from((part * 100.0) as u32));
            Text(pct, Modifier::empty(), text(palette().label, size::BODY));
        });
        let track = Modifier::empty()
            .fill_max_width()
            .height(6.0)
            .rounded_corners(radius::PILL);
        Row(
            track
                .background(palette().control)
                .draw_behind(move |scope| {
                    let extent = scope.size();
                    let done = Rect {
                        x: 0.0,
                        y: 0.0,
                        width: extent.width * part,
                        height: extent.height,
                    };
                    scope.draw_round_rect_at(
                        done,
                        Brush::solid(palette().accent),
                        CornerRadii::uniform(extent.height * 0.5),
                    );
                }),
            RowSpec::default(),
            || {},
        );
        Spacer(Modifier::empty().height(space::M));
    });
}

fn model_rows(state: &Rc<ModelsState>, shared: &Shared) {
    let mut hdr = String::with_capacity(24);
    write_counted_header_into(&mut hdr, "On the Disks", state.models.len());
    SectionTitle(hdr);
    let (st, sh) = (Rc::clone(state), Rc::clone(shared));
    Group(move || {
        for (index, model) in st.models.iter().enumerate() {
            if index > 0 {
                Separator(0.0);
            }
            let title = if model.title.is_empty() {
                model.filename.clone()
            } else {
                model.title.clone()
            };
            let kind = if model.arch.is_empty() {
                "unknown type"
            } else {
                &model.arch
            };
            let place = model_place(model, st.volume_counts);
            let mut detail = String::with_capacity(24 + kind.len() + place.len());
            write_model_detail_into(&mut detail, model.size_bytes, kind, &place);
            let (sh, active) = (Rc::clone(&sh), st.active == Some(index));
            GroupRow(title, detail, move || {
                if active {
                    Badge("Loaded".into(), palette().green);
                    let chat = act(&sh, UiAction::WinOpen(AppId::Chat));
                    PushButton(
                        "models:chat".into(),
                        "Open Chat".into(),
                        ButtonKind::Primary,
                        true,
                        chat,
                    );
                    let unload = act(&sh, UiAction::UnloadModel);
                    PushButton(
                        "models:unload".into(),
                        "Unload".into(),
                        ButtonKind::Normal,
                        true,
                        unload,
                    );
                } else {
                    let load = act(&sh, UiAction::LoadModel(index));
                    let mut tag = String::with_capacity(18);
                    write_prefixed_u64_into(&mut tag, "models:load:", index as u64);
                    PushButton(tag, "Load".into(), ButtonKind::Normal, true, load);
                }
            });
        }
    });
}
