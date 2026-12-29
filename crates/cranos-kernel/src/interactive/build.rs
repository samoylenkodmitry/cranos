use std::sync::Arc;

use cranos_runtime::application::Package;
use cranos_runtime::kernel_app_reg_launch_zim_dev_hotpath::take_named_output_bytes;
use cranos_runtime::kernel_desktop_reg_wififw_hotpath::write_removed_app_msg_into;
use cranos_runtime::lifecycle::{Command, Lifecycle};
use cranos_runtime::saved_apps::{ELF_MAX, Rollback, SLOTS};

use crate::applications::Entry;
use crate::{build_service, elf_loader};

use super::app::{App, Revision};
use super::storage::{Esp, apps, dirty, has_any, now, sync_visible};

const BUILD: &[u8] = include_bytes!("../../../../scripts/build_rust_app.sh");

pub struct Candidate {
    name: String,
    program: Package,
    base: Option<(u64, Option<u64>)>,
}

pub fn prepare(
    name: &str,
    append: bool,
    source: &str,
    counter: Option<&str>,
) -> Result<Candidate, String> {
    let list = apps();
    let old = list.iter().find(|a| a.name == name);
    if old.is_none() && list.len() >= SLOTS {
        return Err("four apps already installed".into());
    }
    let text: alloc::borrow::Cow<'_, str> = if append {
        let app = old.ok_or("unknown app, use list")?;
        if source.trim().is_empty() {
            return Err("missing additional button".into());
        }
        let mut buf = String::with_capacity(app.current.program.source.len() + 1 + source.len());
        buf.push_str(&app.current.program.source);
        buf.push('\n');
        buf.push_str(source);
        alloc::borrow::Cow::Owned(buf)
    } else {
        alloc::borrow::Cow::Borrowed(source)
    };
    let label = counter
        .or_else(|| old.map(|a| a.current.program.metadata()))
        .unwrap_or("");
    let program = Package::parse(name, &text, label)?;
    if let Some(app) = old {
        program.check_upgrade(&app.session, app.draft.is_some())?;
    }
    Ok(Candidate {
        name: name.into(),
        program,
        base: old.map(|a| (a.current.build, a.life.status().run)),
    })
}

pub async fn install(
    id: u64,
    backend: cranos_runtime::builder::BuildBackend,
    candidate: Candidate,
) -> Result<String, String> {
    let source = candidate.program.rust();
    let linux_files = [(".cmd.sh", BUILD), ("app.rs", source.as_bytes())];
    let native_files = [("app.rs", source.as_bytes())];
    let files: &[(&str, &[u8])] = match backend {
        cranos_runtime::builder::BuildBackend::LinuxGuest => &linux_files,
        cranos_runtime::builder::BuildBackend::NativeProcess => &native_files,
    };
    let mut result =
        build_service::run_workspace(build_service::WorkspaceRequest::sandbox_app(backend, files))
            .await?;
    // The SVM runner has verified this guest's lease. Other applications
    // may still hold independent arena reservations.
    let bytes =
        take_named_output_bytes(&mut result.out_files, "app.elf").map_err(|_| "missing app.elf")?;
    if bytes.len() > ELF_MAX {
        return Err("app ELF exceeds 128 KiB".into());
    }
    let plan = elf_loader::parse_and_validate(&bytes)?;
    let labels = Arc::<[String]>::from(candidate.program.labels());
    let mut next = Revision {
        build: id,
        program: candidate.program,
        labels,
        bytes,
        plan,
        needs_preview: true,
    };
    let mut list = apps();
    let old = list.iter_mut().find(|a| a.name == candidate.name);
    if old.as_ref().map(|a| (a.current.build, a.life.status().run)) != candidate.base {
        return Err("app removed or changed during compilation".into());
    }
    let live = match old.as_ref() {
        Some(a) => next
            .program
            .upgrade(&a.session, a.draft.is_some(), &mut |args, buffer| {
                next.invoke(args, buffer)
            })?,
        None => next.program.initial(),
    };
    next.verify(&live)?;
    // No mutation before validation. Retain the actual state including all
    // button presses that arrived while rustc ran.
    let app = if let Some(app) = old {
        let separate = (live.schema() != app.session.schema()).then(|| app.session.clone());
        if let Some(journal) = &mut app.saved {
            journal.publish(
                &mut Esp,
                &app.name,
                app.instance,
                next.image(),
                Some(Rollback {
                    image: app.current.image(),
                    separate: separate.as_ref().map(|s| s.snapshot(now())),
                }),
                live.snapshot(now()),
            )?;
        }
        app.previous_state = separate;
        app.session = live;
        app.previous = Some(core::mem::replace(&mut app.current, next));
        app.fault = false;
        app
    } else {
        list.push(App {
            name: candidate.name,
            instance: id,
            current: next,
            previous: None,
            session: live,
            previous_state: None,
            draft: None,
            life: Lifecycle::register(),
            fault: false,
            saved: None,
            window: None,
        });
        list.last_mut().unwrap()
    };
    app.show();
    let report = app.report();
    let elf_bytes = app.current.bytes.len();
    sync_visible(&list);
    crate::kprintln!(
        "[rust_app] verified build={} bytes={} arena_bytes_after={}",
        id,
        elf_bytes,
        result.arena_bytes_after
    );
    Ok(report)
}

pub fn action_with_input(
    action: &str,
    name: &str,
    button: &str,
    input: Option<&str>,
) -> Result<String, String> {
    let mut list = apps();
    if action == "list" {
        let t = now();
        let mut out = String::with_capacity(2 + list.len() * 256);
        out.push('[');
        for (idx, app) in list.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            app.write_report_into(t, &mut out);
        }
        out.push(']');
        return Ok(out);
    }
    let pos = list
        .iter()
        .position(|a| a.name == name)
        .ok_or("unknown app, use list")?;
    if action == "remove" {
        if list[pos].draft.is_some() {
            return Err("finish the pending edit in the window".into());
        }
        list[pos].unpin()?;
        list.remove(pos);
        sync_visible(&list);
        dirty();
        let mut msg = String::with_capacity(8 + name.len());
        write_removed_app_msg_into(&mut msg, name);
        return Ok(msg);
    }
    let app = &mut list[pos];
    match action {
        "query" => {}
        "open" => app.control(Command::Open)?,
        "close" => app.hide()?,
        "save" | "pin" => app.save()?,
        "unpin" => app.unpin()?,
        "undo" => app.undo()?,
        "press" => app.invoke_control(button, input)?,
        _ => return Err("unknown rust_app action".into()),
    }
    let report = app.report();
    sync_visible(&list);
    Ok(report)
}

pub fn entries() -> Vec<Entry> {
    if !has_any() {
        return Vec::new();
    }
    let list = apps();
    let mut out = Vec::with_capacity(list.len());
    for app in list.iter() {
        out.push(app.entry());
    }
    out
}

pub fn dispatch(handle: u64, cmd: Command<'_>) -> Option<Result<Entry, String>> {
    let mut list = apps();
    let pos = list.iter().position(|a| a.life.status().handle == handle)?;
    let res = list[pos].control(cmd).map(|()| list[pos].entry());
    sync_visible(&list);
    Some(res)
}
