use alloc::rc::Rc;
use alloc::string::String;

use cranos_runtime::clipboard::ClipboardPolicy;
use cranos_runtime::kernel_system_ui_vr_host_hotpath::append_u64_suffix_into;
use cranos_runtime::kernel_sysui_fs_intents_hotpath::{join_u64, join3};
use cranos_runtime::linux_app::OpenVrRuntime;
use cranos_runtime::render::Backend;
use cranos_shell::controls::{ButtonKind, Group, PageTitle, SectionTitle, TextField};
use cranpose::prelude::*;

use crate::desktop::InputTarget;
use crate::ui::{ContainerEditorDraft, UiAction};
use crate::ui_kit::{PopUp, Shared, choice, type_into};

use super::super::shell::{Rows, SystemViewProps, button, draft};
use super::container_mounts::container_mounts_and_home_sections;

pub(in crate::system_ui) fn container_page(
    d: &Rc<ContainerEditorDraft>,
    props: &Rc<SystemViewProps>,
    shared: &Shared,
) {
    let name = if d.index.is_some() {
        "Edit Container"
    } else {
        "Add Container"
    };
    let (sh, index) = (Rc::clone(shared), d.index);
    PageTitle(name.into(), move || {
        if let Some(index) = index {
            button(
                &sh,
                "container:remove",
                "Remove Container",
                ButtonKind::Destructive,
                UiAction::RemoveContainer(index),
            );
        }
        button(
            &sh,
            "container:cancel",
            "Cancel",
            ButtonKind::Normal,
            UiAction::CancelContainerEditor,
        );
        button(
            &sh,
            "container:save",
            "Save",
            ButtonKind::Primary,
            UiAction::SaveContainerDraft,
        );
    });
    let (dr, sh) = (Rc::clone(d), Rc::clone(shared));
    let typing = props.cursor_in(InputTarget::ContainerLabel);
    Group(move || {
        let rows = Rows::default();
        let (dr_lbl, sh2) = (Rc::clone(&dr), Rc::clone(&sh));
        rows.row("Name", "", move || {
            let focus = type_into(&sh2, InputTarget::ContainerLabel);
            TextField(
                "container:label".into(),
                None,
                dr_lbl.label.clone(),
                "Name in the launcher".into(),
                typing,
                Modifier::empty().width(280.0),
                focus,
            );
        });
        rows.value("Program", join3(&dr.program, " in ", &dr.image));
        let (sh2, now, direct_gpu) = (
            Rc::clone(&sh),
            dr.memory_mib,
            dr.render == Some(Backend::DirectGpu),
        );
        let layout = crate::tools::template_size();
        let common_mem = (!direct_gpu && !crate::svm::GUEST_TOOLS.is_empty() && layout.1 >= 2)
            .then_some(layout.0);
        let mut mem_detail = String::with_capacity(64);
        cranos_runtime::linux_base::write_memory_setting_detail_into(
            now,
            common_mem,
            &mut mem_detail,
        );
        rows.row("Memory", mem_detail, move || {
            let choices = [0usize, 512, 1344, 2048, 4096, 6144, 8192].map(|mib| {
                let label = if mib == 0 {
                    String::from("Automatic")
                } else {
                    let mut s = String::with_capacity(12);
                    append_u64_suffix_into(&mut s, mib as u64, " MB");
                    s
                };
                choice(label, now == mib, draft(&sh2, move |d| d.memory_mib = mib))
            });
            PopUp(&sh2, "container:memory", "Memory", choices.into());
        });
        let (sh2, now) = (Rc::clone(&sh), dr.vcpus);
        rows.row("Processor cores", "", move || {
            let choices = [0usize, 1, 2, 4, 6, 8].map(|n| {
                let label = if n == 0 {
                    String::from("Automatic")
                } else {
                    join_u64("", n as u64)
                };
                choice(label, now == n, draft(&sh2, move |d| d.vcpus = n))
            });
            PopUp(&sh2, "container:cores", "Processor cores", choices.into());
        });
        let (sh2, now) = (Rc::clone(&sh), dr.render);
        rows.row("Graphics", "", move || {
            let choices = [
                ("Processor", None),
                ("Venus GPU", Some(Backend::Venus)),
                ("Direct GPU", Some(Backend::DirectGpu)),
            ];
            let choices = choices.map(|(label, backend)| {
                let pick = draft(&sh2, move |d| {
                    d.render = backend;
                    if backend != Some(Backend::Venus) {
                        d.nvenc = false;
                        d.vrbus = false;
                        if d.vr_grant.is_none() {
                            d.openvr = None;
                        }
                    }
                });
                choice(label, now == backend, pick)
            });
            PopUp(&sh2, "container:graphics", "Graphics", choices.into());
        });
    });

    SectionTitle("Access".into());
    let (dr, sh) = (Rc::clone(d), Rc::clone(shared));
    Group(move || {
        let rows = Rows::default();
        let toggle = |change: fn(&mut ContainerEditorDraft)| draft(&sh, change);
        rows.switch_static(
            "container:web",
            "Network",
            "",
            dr.web,
            toggle(|d| {
                d.web = !d.web;
                if !d.web {
                    d.extra = None;
                }
            }),
        );
        rows.switch_static(
            "container:audio",
            "Sound",
            "",
            dr.audio,
            toggle(|d| d.audio = !d.audio),
        );
        rows.switch_static(
            "container:files",
            "Read the files of CranOS",
            "The container cannot change them.",
            dr.vfs_ro,
            toggle(|d| d.vfs_ro = !d.vfs_ro),
        );
        rows.switch_static(
            "container:grants",
            "Open files from the Files app",
            "",
            dr.allow_grants,
            toggle(|d| d.allow_grants = !d.allow_grants),
        );
        let auto = dr.clipboard_policy == ClipboardPolicy::Auto;
        rows.switch_static(
            "container:clipboard",
            "Read the clipboard without a question",
            "",
            auto,
            toggle(|d| {
                let auto = d.clipboard_policy == ClipboardPolicy::Auto;
                d.clipboard_policy = if auto {
                    ClipboardPolicy::Manual
                } else {
                    ClipboardPolicy::Auto
                };
            }),
        );
        rows.switch_static(
            "container:shared",
            "Share the session with other apps",
            "",
            dr.share_group.is_some(),
            toggle(|d| {
                d.share_group = if d.share_group.is_some() {
                    None
                } else {
                    Some("desktop".into())
                };
            }),
        );
        let why = if dr.share_group.is_some() || !dr.mounts.is_empty() {
            "CranOS cannot keep the programs of a shared session or with a folder yet."
        } else {
            "Off: CranOS never saves the memory of the program. Each start is new and takes longer."
        };
        rows.switch_static(
            "container:keep-memory",
            "Keep programs after a close",
            why,
            dr.keep_memory,
            toggle(|d| {
                d.keep_memory = !d.keep_memory;
            }),
        );
        if dr.render == Some(Backend::Venus) {
            rows.switch_static(
                "container:nvenc",
                "Video encoder",
                "NVENC of the graphics card",
                dr.nvenc,
                toggle(|d| {
                    d.nvenc = !d.nvenc;
                    if !d.nvenc {
                        d.vrbus = false;
                        d.openvr = None;
                    }
                }),
            );
            rows.switch_static(
                "container:vr",
                "Virtual reality headset",
                "",
                dr.vrbus,
                toggle(|d| {
                    d.vrbus = !d.vrbus;
                    if d.vrbus {
                        d.nvenc = true;
                        d.audio = true;
                        d.vr_grant = None;
                    } else if d.vr_grant.is_none() {
                        d.openvr = None;
                    }
                }),
            );
        }
        if dr.vrbus || dr.vr_grant.is_some() {
            let (sh2, now) = (Rc::clone(&sh), dr.openvr);
            rows.row("OpenVR runtime", "", move || {
                let choices = [
                    ("None", None),
                    ("OpenComposite", Some(OpenVrRuntime::OpenComposite)),
                    ("SteamVR", Some(OpenVrRuntime::SteamVr)),
                ];
                let choices = choices.map(|(label, rt)| {
                    choice(label, now == rt, draft(&sh2, move |d| d.openvr = rt))
                });
                PopUp(&sh2, "container:openvr", "OpenVR runtime", choices.into());
            });
        }
    });

    container_mounts_and_home_sections(d, props, shared);
}
