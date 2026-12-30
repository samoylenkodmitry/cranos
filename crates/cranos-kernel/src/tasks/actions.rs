use crate::applications::Entry;
use cranos_runtime::kernel_client_tasks_tray_hotpath::{
    TaskInvokeSummary, write_task_invoke_action_into, write_task_published_action_into,
};
use cranos_runtime::kernel_json_worker_fileops_vr_tasks_hotpath::StackTaskName;
use cranos_runtime::kernel_services_hotpath::{
    write_task_actions_into, write_task_list_into, write_task_sources_into,
};
use cranos_runtime::lifecycle::{ActionId, Command};
use cranos_runtime::tasks::{Action, ActionCaller, Sensor, Task};

use super::state::{apply_only, change, invoke_action, publish_action, registry, sensor};

fn entry(task: &Task) -> Entry {
    Entry {
        name: task.name().into(),
        status: task.status(),
        kind: "Monitor",
        pinned: task.pinned(),
        controls: Vec::new(),
    }
}

pub fn entries() -> Vec<Entry> {
    let r = registry();
    let tasks = r.tasks();
    let mut out = Vec::with_capacity(tasks.len());
    for task in tasks {
        out.push(entry(task));
    }
    out
}

pub fn dispatch(handle: u64, cmd: Command<'_>) -> Option<Result<Entry, String>> {
    let mut r = registry();
    let task = r
        .tasks()
        .iter()
        .find(|task| task.status().handle == handle)?;
    if let Err(e) = task.status().validate(cmd) {
        return Some(Err(e.into()));
    }
    let action = match cmd {
        Command::Open => Action::Open,
        Command::Start => Action::Start,
        Command::Close { .. } => Action::Close,
        Command::Stop { .. } => Action::Stop,
        Command::Invoke { .. } => return Some(Err("unknown control".into())),
    };
    let name = StackTaskName::from_str_inline(task.name());
    let name_str = name.as_str();
    let res = apply_only(&mut r, name_str, action).and_then(|()| r.get(name_str).map(entry));
    Some(res.map_err(String::from))
}

pub fn value(name: &str, field: &str) -> Result<Option<u32>, &'static str> {
    registry().read_value(name, field)
}

pub fn handle(action: &str, name: &str, source: &str) -> Result<String, &'static str> {
    let cmd = match action {
        "sources" => {
            let readings = [
                (Sensor::Cpu, sensor(Sensor::Cpu)),
                (Sensor::Gpu, sensor(Sensor::Gpu)),
                (Sensor::Clock, sensor(Sensor::Clock)),
                (Sensor::Power, sensor(Sensor::Power)),
                (Sensor::CpuFan, sensor(Sensor::CpuFan)),
                (Sensor::GpuFan, sensor(Sensor::GpuFan)),
            ];
            let mut out = String::with_capacity(128);
            write_task_sources_into(readings, &mut out);
            return Ok(out);
        }
        "list" => {
            let r = registry();
            let mut out = String::with_capacity(r.tasks().len().saturating_mul(224).max(16));
            write_task_list_into(r.tasks(), &mut out);
            return Ok(out);
        }
        "actions" => {
            let r = registry();
            let mut out = String::with_capacity(r.actions().len().saturating_mul(96).max(32));
            write_task_actions_into(r.actions(), &mut out);
            return Ok(out);
        }
        "publish_action" => {
            let key = if name.is_empty() { "default" } else { name };
            let id = publish_action(key, key, key, source, true)?;
            let mut out = String::with_capacity(32 + key.len());
            write_task_published_action_into(&mut out, id.0, key);
            return Ok(out);
        }
        "invoke_action" => {
            let id = if let Ok(raw) = name.parse::<u64>() {
                ActionId(raw)
            } else {
                registry().action_by_key(name).ok_or("unknown action id")?
            };
            let open_surface = source.eq_ignore_ascii_case("open");
            let launch = invoke_action(id, ActionCaller::Chat, open_surface)?;
            let mut out = String::with_capacity(72 + launch.task_name.len());
            write_task_invoke_action_into(
                &mut out,
                TaskInvokeSummary {
                    action_id: launch.action_id.0,
                    task: &launch.task_name,
                    instance: launch.instance.0,
                    reused_sampler: launch.reused_sampler,
                    visible: launch.surface.is_some(),
                },
            );
            return Ok(out);
        }
        "query" => return registry().get(name).map(Task::report),
        "run" => {
            let mut preview = String::new();
            registry().preview_run_into(name, source, &mut preview)?;
            Action::Run(source)
        }
        "open" => Action::Open,
        "start" => Action::Start,
        "close" => Action::Close,
        "stop" => Action::Stop,
        "undo" => Action::Undo,
        "remove" => Action::Remove,
        "pin" => Action::Pin(true),
        "unpin" => Action::Pin(false),
        _ => return Err("unknown task action"),
    };
    change(name, cmd)
}
