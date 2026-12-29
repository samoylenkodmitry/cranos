use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::kernel_boot_s3_search_hotpath::{
    write_install_program_name_into, write_shared_container_name_into,
};
use cranos_runtime::session_end::{Program, Way};
use cranos_runtime::surface::Binding;

use crate::cpu::now_nanos;
use crate::live_window::{self, Running};
use crate::{app_installer, file_ops, svm_uefi, tools, zygote_bridge};

use super::state::{COMPILER, FILES, INSTALL, KEPT, SHADERS, WINDOWS, is_active};

pub(super) fn programs(keeps: bool) -> Vec<Program> {
    let now = now_nanos();
    let without_window = |id, name, way| Program {
        id,
        name,
        way,
        alive_ns: now,
        open: true,
        ignores_end: false,
        picture: None,
    };
    let running = live_window::running();
    let mut out: Vec<Program> = Vec::with_capacity(running.len() + 4);
    for guest in running {
        if app_installer::builder_job_for_session(guest.id.instance) == 0 {
            out.push(program(guest, keeps));
        }
    }
    for (closed_ns, name) in crate::kept_cards::asleep() {
        out.push(without_window(KEPT | closed_ns, name, Way::Nothing));
    }
    if let Some(install) = app_installer::snapshot().active_install {
        let mut name = String::with_capacity(15 + install.package.len());
        write_install_program_name_into(&mut name, &install.package);
        out.push(without_window(INSTALL | install.job_id, name, Way::Nothing));
    }
    if svm_uefi::is_running() && !svm_uefi::is_preparing() {
        let way = if svm_uefi::accepts_graceful_shutdown() {
            Way::Request
        } else {
            Way::Nothing
        };
        let (name, picture) = live_window::fixed_mode_guest().map_or_else(
            || (String::from("Windows"), None),
            |(_, name, frames)| (name, Some(frames)),
        );
        out.push(Program {
            id: WINDOWS,
            name,
            way,
            alive_ns: now,
            open: true,
            ignores_end: false,
            picture,
        });
    }
    if file_ops::is_busy() {
        out.push(without_window(
            FILES,
            "The change in Files".into(),
            Way::Nothing,
        ));
    }
    if tools::is_building() && out.iter().all(|program| program.id != COMPILER) {
        out.push(without_window(
            COMPILER,
            "The compiler".into(),
            Way::Nothing,
        ));
    }
    // The programs that end last also leave compiled shaders.
    if out.is_empty() && is_active() && crate::compiled_shaders::is_busy() {
        out.push(without_window(
            SHADERS,
            crate::compiled_shaders::title(),
            Way::Nothing,
        ));
    }
    out
}

fn program(mut guest: Running, keeps: bool) -> Program {
    let wakes = crate::kept_cards::is_waking(guest.id.surface);
    guest.open |= wakes;
    let copies = || {
        crate::home_mark::can_keep_over_restart(guest.id.surface)
            && crate::vm_snapshot_store::is_open()
    };
    let way = if !guest.app || wakes || crate::svm_smp::waits_for_memory(guest.id.surface) {
        Way::Nothing
    } else if !guest.open {
        Way::Request
    } else if keeps && copies() {
        // The same as a close: the program comes back with its unsaved work, so it asks nothing.
        Way::Snapshot { kept: true }
    } else if guest.asks_windows {
        Way::Request
    } else if zygote_bridge::is_zygote_host(guest.id) {
        // Its supervisor asks each program.
        Way::Signal
    } else {
        Way::Snapshot { kept: false }
    };
    // The window of a build belongs to the compiler.
    let id = if guest.app {
        guest.id.surface
    } else {
        COMPILER
    };
    let name = shared_name(guest.id).unwrap_or(guest.name);
    let picture = guest.app.then_some(guest.picture);
    let alive_ns = if crate::svm_smp::waits_for_disk(guest.id.surface) {
        now_nanos()
    } else {
        guest.alive_ns
    };
    Program {
        id,
        name,
        way,
        alive_ns,
        open: guest.open,
        ignores_end: guest.ignores_end,
        picture,
    }
}

fn shared_name(guest: Binding) -> Option<String> {
    let mut names: Vec<String> = Vec::new();
    for (_, name, _) in zygote_bridge::programs_of(&live_window::catalog(), guest) {
        if !names.contains(&name) {
            names.push(name);
        }
    }
    if names.is_empty() {
        return None;
    }
    let cap: usize = 24 + names.iter().map(|n| n.len() + 2).sum::<usize>();
    let mut out = String::with_capacity(cap);
    write_shared_container_name_into(&mut out, &names).then_some(out)
}
