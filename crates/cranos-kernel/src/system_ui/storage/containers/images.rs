use alloc::rc::Rc;
use alloc::string::String;

use cranos_runtime::app_model::is_own_tool;
use cranos_runtime::kernel_sysui_fs_intents_hotpath::join2;
use cranos_runtime::kernel_ui_sys_appviews_crandesk_hotpath::{
    append_image_add_tag_into, append_image_detail_into,
};
use cranos_shell::controls::{Badge, ButtonKind, Group, PushButton, SectionTitle};
use cranos_shell::theme::palette;

use crate::ui::UiAction;
use crate::ui_kit::{Shared, edit};

use super::super::super::shell::{Rows, SystemViewProps, button};

pub(in crate::system_ui::storage) fn image_rows(props: &Rc<SystemViewProps>, shared: &Shared) {
    SectionTitle("Container Images".into());
    let (p_imgs, sh) = (Rc::clone(props), Rc::clone(shared));
    Group(move || {
        let rows = Rows::default();
        if p_imgs.storage.discovered_images.is_empty() {
            let sh = Rc::clone(&sh);
            rows.row(
                "No image was found",
                "App Installer makes one for each new program.",
                move || {
                    button(
                        &sh,
                        "storage:installer",
                        "Open App Installer",
                        ButtonKind::Normal,
                        UiAction::OpenAppInstaller,
                    );
                },
            );
        }
        for (img_idx, image) in p_imgs.storage.discovered_images.iter().enumerate() {
            let warm = crate::vm_snapshot_host::has_base_snapshot(&image.image);
            let mut detail = String::with_capacity(48);
            append_image_detail_into(
                &mut detail,
                image.size_mib,
                image.has_venus_core,
                image.has_audio,
                image.has_home,
                image.has_vfs_ro,
            );
            let (sh, p_row) = (Rc::clone(&sh), Rc::clone(&p_imgs));
            rows.row(image.image.clone(), detail, move || {
                let Some(image) = p_row.storage.discovered_images.get(img_idx) else {
                    return;
                };
                if warm {
                    Badge("Fast start ready".into(), palette().green);
                }
                let label = if warm {
                    "Prepare Again"
                } else {
                    "Prepare Fast Start"
                };
                let p_warm = Rc::clone(&p_row);
                let warm_act = edit(&sh, move |s| {
                    if let Some(img) = p_warm.storage.discovered_images.get(img_idx) {
                        s.actions
                            .push(UiAction::WarmBaseContainer(img.image.clone()));
                    }
                });
                PushButton(
                    join2("image:warm:", &image.image),
                    label.into(),
                    ButtonKind::Normal,
                    true,
                    warm_act,
                );
                for (prog_idx, program) in image.programs.iter().enumerate() {
                    if is_own_tool(program) {
                        continue;
                    }
                    let p_add = Rc::clone(&p_row);
                    let add_act = edit(&sh, move |s| {
                        if let Some(img) = p_add.storage.discovered_images.get(img_idx)
                            && let Some(prog) = img.programs.get(prog_idx)
                        {
                            s.actions.push(UiAction::StartAddContainer {
                                image: img.image.clone(),
                                program: prog.clone(),
                                has_venus: img.has_venus_core,
                                has_audio: img.has_audio,
                                has_vfs_ro: img.has_vfs_ro,
                            });
                        }
                    });
                    let mut tag = String::with_capacity(11 + image.image.len() + program.len());
                    append_image_add_tag_into(&mut tag, &image.image, program);
                    PushButton(
                        tag,
                        join2("Add ", program),
                        ButtonKind::Normal,
                        true,
                        add_act,
                    );
                }
            });
        }
    });
}
