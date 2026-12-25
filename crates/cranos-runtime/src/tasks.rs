//! Bounded, read-only tasks. A revision describes the view. A sampler runs even
//! when there is no composition or model. Only an explicit start acquires a source.
use crate::lifecycle::{ActionId, Grant, InstanceId, Lifecycle, Status, SurfaceId, allocate_id};
use alloc::{collections::VecDeque, format, string::String, vec::Vec};
use core::fmt::Write;

pub const MAX_TASKS: usize = 8;
pub const MAX_ACTIONS: usize = 32;
pub type Result<T> = core::result::Result<T, &'static str>;

/// Who invoked a published action.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ActionCaller {
    Launcher,
    Chat,
    GeneratedApp(InstanceId),
}

/// Stable action entry bound to a declarative telemetry sampler specification.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct PublishedAction {
    pub id: ActionId,
    pub key: String,
    pub title: String,
    pub task_name: String,
    pub program: Program,
    pub share_sampler: bool,
}

/// Outcome returned when invoking a published telemetry action.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct ActionLaunch {
    pub action_id: ActionId,
    pub caller: ActionCaller,
    pub task_name: String,
    pub handle: u64,
    pub instance: InstanceId,
    pub surface: Option<SurfaceId>,
    pub sensor: Sensor,
    pub reused_sampler: bool,
    pub pinned: bool,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Sensor {
    Cpu,
    Gpu,
    CpuFan,
    GpuFan,
    Power,
    Clock,
}

impl Sensor {
    pub fn key(self) -> &'static str {
        match self {
            Self::Cpu => "cpu_c",
            Self::Gpu => "gpu_c",
            Self::CpuFan => "cpu_fan_pct",
            Self::GpuFan => "gpu_fan_pct",
            Self::Power => "cpu_w",
            Self::Clock => "cpu_mhz",
        }
    }
    pub fn unit(self) -> &'static str {
        match self {
            Self::Cpu | Self::Gpu => "°C",
            Self::CpuFan | Self::GpuFan => "%",
            Self::Power => "W",
            Self::Clock => "MHz",
        }
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Plot {
    Line,
    Bars,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Program {
    pub sensor: Sensor,
    period_ms: u64,
    count: usize,
    pub mean: usize,
    pub plot: Plot,
}

pub const SYNTAX: &str = "Expected <cpu_c|gpu_c|cpu_fan_pct|gpu_fan_pct|cpu_w|cpu_mhz> <period_ms 250..60000> <samples 2..600> <mean 1..samples> <line|bars>";

impl Program {
    pub fn parse(source: &str) -> Result<Self> {
        let mut fields = source.split_ascii_whitespace();
        let sensor = match fields.next() {
            Some("cpu_c") => Sensor::Cpu,
            Some("gpu_c") => Sensor::Gpu,
            Some("cpu_fan_pct") => Sensor::CpuFan,
            Some("gpu_fan_pct") => Sensor::GpuFan,
            Some("cpu_w") => Sensor::Power,
            Some("cpu_mhz") => Sensor::Clock,
            _ => return Err(SYNTAX),
        };
        let period_ms = fields
            .next()
            .and_then(|s| s.parse().ok())
            .filter(|n| (250..=60_000).contains(n))
            .ok_or(SYNTAX)?;
        let count = fields
            .next()
            .and_then(|s| s.parse().ok())
            .filter(|n| (2..=600).contains(n))
            .ok_or(SYNTAX)?;
        let mean = fields
            .next()
            .and_then(|s| s.parse().ok())
            .filter(|n| (1..=count).contains(n))
            .ok_or(SYNTAX)?;
        let plot = match fields.next() {
            Some("line") => Plot::Line,
            Some("bars") => Plot::Bars,
            _ => return Err(SYNTAX),
        };
        if fields.next().is_some() {
            return Err(SYNTAX);
        }
        Ok(Self {
            sensor,
            period_ms,
            count,
            mean,
            plot,
        })
    }
    pub fn period_ms(self) -> u64 {
        self.period_ms
    }
    pub fn count(self) -> usize {
        self.count
    }
    pub fn source(self) -> String {
        format!(
            "{} {} {} {} {}",
            self.sensor.key(),
            self.period_ms,
            self.count,
            self.mean,
            if self.plot == Plot::Line {
                "line"
            } else {
                "bars"
            }
        )
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Revision {
    id: u64,
    program: Program,
}
#[derive(Clone, Debug)]
struct Instance {
    source: Grant<Sensor>,
    timer: Grant<u64>,
    next_ms: u64,
    pending: Option<u64>,
    samples: VecDeque<Option<u32>>,
    // Count successful reads over the lifetime of this instance. The rolling
    // window also contains gaps and stops growing when it reaches capacity.
    readings: u64,
    peak: Option<u32>,
}

/// A read is issued under the registry lock. The service runs after the
/// caller releases that lock. The registry rechecks the grant on delivery.
#[derive(Debug)]
pub struct Read {
    source: Grant<Sensor>,
    sensor: Sensor,
    ticket: u64,
}

impl Read {
    pub fn sensor(&self) -> Sensor {
        self.sensor
    }
}

#[derive(Clone, Debug)]
pub struct Task {
    name: String,
    current: Revision,
    previous: Option<Revision>,
    instance: Option<Instance>,
    life: Lifecycle,
    pinned: bool,
}

impl Task {
    pub fn name(&self) -> &str {
        &self.name
    }
    pub fn program(&self) -> Program {
        self.current.program
    }
    pub fn revision(&self) -> u64 {
        self.current.id
    }
    pub fn status(&self) -> Status {
        self.life.status()
    }
    pub fn instance(&self) -> Option<u64> {
        self.life.status().run
    }
    pub fn instance_id(&self) -> Option<InstanceId> {
        self.life.status().instance_id()
    }
    pub fn surface(&self) -> Option<u64> {
        self.life.status().surface
    }
    pub fn surface_id(&self) -> Option<SurfaceId> {
        self.life.status().surface_id()
    }
    pub fn peak(&self) -> Option<u32> {
        self.instance.as_ref()?.peak
    }
    pub fn latest(&self) -> Option<u32> {
        self.instance.as_ref()?.samples.back().copied().flatten()
    }
    pub fn pinned(&self) -> bool {
        self.pinned
    }

    /// Use a gap for any missing observation in the rolling window.
    pub fn series(&self) -> Vec<Option<f32>> {
        let Some(i) = &self.instance else {
            return Vec::new();
        };
        let width = self.program().mean;
        let mut out = Vec::with_capacity(i.samples.len());
        let (mut sum, mut missing) = (0u64, 0usize);
        for (idx, &v) in i.samples.iter().enumerate() {
            sum += v.unwrap_or_default() as u64;
            missing += usize::from(v.is_none());
            if idx >= width {
                let prev = i.samples[idx - width];
                sum -= prev.unwrap_or_default() as u64;
                missing -= usize::from(prev.is_none());
            }
            out.push((missing == 0).then(|| sum as f32 / width.min(idx + 1) as f32));
        }
        out
    }
    pub fn report(&self) -> String {
        let value =
            |v: Option<u32>| v.map_or_else(|| String::from("unavailable"), |v| format!("{v}"));
        let smoothing = match self.program().mean {
            1 => String::from("off"),
            // Use the same series as the graph, including partial averages and gaps.
            width => {
                let average = self
                    .series()
                    .last()
                    .copied()
                    .flatten()
                    .map_or_else(|| String::from("unavailable"), |v| format!("{v:.2}"));
                format!("mean({width}) plotted_average={average}")
            }
        };
        // Count raw observations, independent of gaps in the displayed average.
        let (slots, valid, readings) = self.instance.as_ref().map_or((0, 0, 0), |i| {
            (
                i.samples.len(),
                i.samples.iter().flatten().count(),
                i.readings,
            )
        });
        format!(
            "{} rev={} instance={} visible={} pinned={} source='{}' smoothing={smoothing} \
             [raw] latest={} peak={} [window] samples={slots} valid={valid} [since_start] readings={readings}",
            self.name,
            self.revision(),
            self.instance()
                .map_or_else(|| String::from("stopped"), |id| format!("{id}")),
            self.surface().is_some(),
            self.pinned,
            self.program().source(),
            value(self.latest()),
            value(self.peak()),
        )
    }
}

#[derive(Clone, Copy, Debug)]
pub enum Action<'a> {
    Run(&'a str),
    Start,
    Open,
    Close,
    Stop,
    Undo,
    Remove,
    Pin(bool),
}

#[derive(Clone, Debug)]
pub struct Registry {
    tasks: Vec<Task>,
    actions: Vec<PublishedAction>,
    serial: u64,
}
impl Default for Registry {
    fn default() -> Self {
        Self::new()
    }
}

fn valid_task_name(name: &str) -> bool {
    !name.is_empty()
        && name.len() <= 32
        && name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-'))
}

fn valid_action_key(key: &str) -> bool {
    !key.is_empty()
        && key.len() <= 64
        && key
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || matches!(b, b'_' | b'-' | b'.'))
}

impl Registry {
    pub const fn new() -> Self {
        Self {
            tasks: Vec::new(),
            actions: Vec::new(),
            serial: 0,
        }
    }
    pub fn tasks(&self) -> &[Task] {
        &self.tasks
    }
    pub fn actions(&self) -> &[PublishedAction] {
        &self.actions
    }
    pub fn action(&self, id: ActionId) -> Result<&PublishedAction> {
        self.actions
            .iter()
            .find(|a| a.id == id)
            .ok_or("unknown action id")
    }
    pub fn action_by_key(&self, key: &str) -> Option<ActionId> {
        self.actions.iter().find(|a| a.key == key).map(|a| a.id)
    }
    pub fn get(&self, name: &str) -> Result<&Task> {
        self.tasks
            .iter()
            .find(|t| t.name == name)
            .ok_or("task not found")
    }

    /// Stage and validate a task edit on a cloned copy without modifying live state.
    pub fn preview_run(&self, name: &str, source: &str) -> Result<String> {
        let mut preview = self.clone();
        preview.change(name, Action::Run(source), 0)?;
        preview.get(name).map(Task::report)
    }

    /// Read raw telemetry sample (`latest` or `peak`), preserving `None` gaps.
    pub fn read_value(&self, name: &str, field: &str) -> Result<Option<u32>> {
        let task = self.get(name)?;
        match field {
            "peak" => Ok(task.peak()),
            "latest" => Ok(task.latest()),
            _ => Err("expected peak or latest"),
        }
    }

    /// Publish a declared telemetry action returning an immutable `ActionId`.
    /// Republishing the same key updates metadata compatibly while keeping the same ID.
    pub fn publish_action(
        &mut self,
        key: &str,
        title: &str,
        task_name: &str,
        source: &str,
        share_sampler: bool,
    ) -> Result<ActionId> {
        if !valid_action_key(key) {
            return Err("action key must be 1..64 ASCII letters, digits, ., - or _");
        }
        if !valid_task_name(task_name) {
            return Err("task name must be 1..32 ASCII letters, digits, - or _");
        }
        let title = title.trim();
        if title.is_empty() || title.len() > 64 {
            return Err("action title must be 1..64 characters");
        }
        let program = Program::parse(source)?;
        if let Some(existing) = self.actions.iter_mut().find(|a| a.key == key) {
            if let Some(task) = self.tasks.iter().find(|t| t.name == task_name) {
                let old = task.program();
                if (old.sensor, old.period_ms, old.count)
                    != (program.sensor, program.period_ms, program.count)
                {
                    return Err("new sampler requires a new name; existing data retained");
                }
            }
            existing.title = String::from(title);
            existing.task_name = String::from(task_name);
            existing.program = program;
            existing.share_sampler = share_sampler;
            return Ok(existing.id);
        }
        if self.actions.len() >= MAX_ACTIONS {
            return Err("action registry full");
        }
        let id = ActionId(allocate_id());
        self.actions.push(PublishedAction {
            id,
            key: String::from(key),
            title: String::from(title),
            task_name: String::from(task_name),
            program,
            share_sampler,
        });
        Ok(id)
    }

    /// Invoke a declared action by stable `ActionId` from launcher, chat, or a
    /// generated app, reusing an existing compatible running sampler instead of
    /// spawning duplicate samplers on repeated requests.
    pub fn invoke_action(
        &mut self,
        id: ActionId,
        caller: ActionCaller,
        open_surface: bool,
        now: u64,
        save: impl FnOnce(&str) -> Result<()>,
    ) -> Result<ActionLaunch> {
        let spec = self.action(id)?.clone();
        let target_name = if let Some(task) = self.tasks.iter().find(|t| t.name == spec.task_name) {
            let old = task.program();
            if (old.sensor, old.period_ms, old.count)
                != (spec.program.sensor, spec.program.period_ms, spec.program.count)
            {
                return Err("new sampler requires a new name; existing data retained");
            }
            if task.instance.is_none()
                && spec.share_sampler
                && let Some(shared) = self.tasks.iter().find(|t| {
                    t.instance.is_some()
                        && (t.program().sensor, t.program().period_ms, t.program().count)
                            == (spec.program.sensor, spec.program.period_ms, spec.program.count)
                })
            {
                shared.name.clone()
            } else {
                spec.task_name.clone()
            }
        } else if spec.share_sampler
            && let Some(shared) = self.tasks.iter().find(|t| {
                t.instance.is_some()
                    && (t.program().sensor, t.program().period_ms, t.program().count)
                        == (spec.program.sensor, spec.program.period_ms, spec.program.count)
            })
        {
            shared.name.clone()
        } else {
            spec.task_name.clone()
        };

        let existing_running = self
            .tasks
            .iter()
            .find(|t| t.name == target_name)
            .is_some_and(|t| t.instance.is_some());

        if !existing_running {
            let source = spec.program.source();
            self.apply(&target_name, Action::Run(&source), now, save)?;
        }
        if open_surface {
            self.change(&target_name, Action::Open, now)?;
        }

        let task = self.get(&target_name)?;
        let instance = task.instance_id().ok_or("failed to start task sampler")?;
        Ok(ActionLaunch {
            action_id: id,
            caller,
            task_name: target_name,
            handle: task.status().handle,
            instance,
            surface: task.surface_id(),
            sensor: task.program().sensor,
            reused_sampler: existing_running,
            pinned: task.pinned(),
        })
    }

    /// Changes to a pinned definition only take effect after the backing store
    /// accepted the candidate. Sampling and view attachment never write to disk.
    pub fn apply(
        &mut self,
        name: &str,
        action: Action<'_>,
        now: u64,
        save: impl FnOnce(&str) -> Result<()>,
    ) -> Result<()> {
        let disk = matches!(action, Action::Pin(_))
            || (matches!(action, Action::Run(_) | Action::Undo | Action::Remove)
                && self.get(name).is_ok_and(Task::pinned));
        if disk {
            let mut next = self.clone();
            next.change(name, action, now)?;
            let data = next.snapshot();
            if data != self.snapshot() {
                save(&data)?;
            }
            *self = next;
            Ok(())
        } else {
            self.change(name, action, now)
        }
    }

    fn change(&mut self, name: &str, action: Action<'_>, now: u64) -> Result<()> {
        if !valid_task_name(name) {
            return Err("task name must be 1..32 ASCII letters, digits, - or _");
        }
        let mut index = self.tasks.iter().position(|t| t.name == name);
        if let Action::Run(source) = action {
            let program = Program::parse(source)?;
            if let Some(idx) = index {
                let task = &mut self.tasks[idx];
                let old = task.program();
                if (old.sensor, old.period_ms, old.count)
                    != (program.sensor, program.period_ms, program.count)
                {
                    return Err("new sampler requires a new name; existing data retained");
                }
                if old != program {
                    self.serial += 1;
                    task.previous = Some(task.current);
                    task.current = Revision {
                        id: self.serial,
                        program,
                    };
                }
            } else {
                if self.tasks.len() >= MAX_TASKS {
                    return Err("task registry full");
                }
                self.serial += 1;
                index = Some(self.tasks.len());
                self.tasks.push(Task {
                    name: name.into(),
                    current: Revision {
                        id: self.serial,
                        program,
                    },
                    previous: None,
                    instance: None,
                    life: Lifecycle::register(),
                    pinned: false,
                });
            }
        }
        let idx = index.ok_or("task not found")?;
        let task = &mut self.tasks[idx];
        match action {
            Action::Run(_) | Action::Start | Action::Open => {
                task.life.start();
                if task.instance.is_none() {
                    let program = task.program();
                    task.instance = Some(Instance {
                        source: task.life.grant(program.sensor).unwrap(),
                        timer: task.life.grant(program.period_ms).unwrap(),
                        next_ms: now,
                        pending: None,
                        samples: VecDeque::with_capacity(program.count),
                        readings: 0,
                        peak: None,
                    });
                }
                if matches!(action, Action::Open) {
                    task.life.attach();
                }
            }
            Action::Close => task.life.detach(),
            Action::Stop => {
                task.life.stop();
                task.instance = None;
            }
            Action::Pin(pin) => task.pinned = pin,
            Action::Remove => {
                self.tasks.remove(idx);
            }
            Action::Undo => {
                let prev = task.previous.as_mut().ok_or("no previous revision")?;
                core::mem::swap(prev, &mut task.current);
            }
        }
        Ok(())
    }

    /// Reserve at most one sample per task. A missing reply remains a gap.
    /// A newer deadline supersedes any outstanding read for the same run.
    pub fn due(&mut self, now: u64) -> [Option<Read>; MAX_TASKS] {
        core::array::from_fn(|index| {
            let t = self.tasks.get_mut(index)?;
            let p = t.program();
            let i = t.instance.as_mut()?;
            if now < i.next_ms {
                return None;
            }
            let sensor = t.life.resolve(i.source)?;
            let period_ms = t.life.resolve(i.timer)?;
            let skipped = (now - i.next_ms) / period_ms;
            i.next_ms = now.saturating_add(period_ms - (now - i.next_ms) % period_ms);
            for _ in 0..=skipped.min(p.count as u64 - 1) {
                if i.samples.len() == p.count {
                    i.samples.pop_front();
                }
                i.samples.push_back(None);
            }
            let ticket = crate::lifecycle::allocate_id();
            i.pending = Some(ticket);
            Some(Read {
                source: i.source,
                sensor,
                ticket,
            })
        })
    }

    /// Return the redraw flag only for the recipient of a live reply.
    pub fn deliver(&mut self, read: Read, value: Option<u32>) -> Result<bool> {
        let t = self
            .tasks
            .iter_mut()
            .find(|t| t.life.resolve(read.source) == Some(read.sensor))
            .ok_or("revoked telemetry grant")?;
        let i = t.instance.as_mut().ok_or("retired sampler")?;
        if i.pending != Some(read.ticket) {
            return Err("superseded telemetry request");
        }
        i.pending = None;
        *i.samples.back_mut().ok_or("missing sample slot")? = value;
        if value.is_some() {
            i.readings = i.readings.saturating_add(1);
        }
        i.peak = i.peak.max(value);
        Ok(t.surface().is_some())
    }

    pub fn tick(&mut self, now: u64, mut read: impl FnMut(Sensor) -> Option<u32>) -> bool {
        let mut redraw = false;
        for request in self.due(now).into_iter().flatten() {
            let value = read(request.sensor());
            redraw |= self.deliver(request, value).unwrap_or(false);
        }
        redraw
    }

    pub fn snapshot(&self) -> String {
        let mut out = String::from("CRANTASK1\n");
        for t in self.tasks.iter().filter(|t| t.pinned) {
            let _ = writeln!(out, "{} {}", t.name, t.program().source());
        }
        out
    }
    /// Restored tasks stay dormant until a user or agent explicitly starts them.
    pub fn restore(data: &str) -> Result<Self> {
        let mut lines = data.lines();
        if lines.next() != Some("CRANTASK1") {
            return Err("unsupported task store");
        }
        let mut r = Self::new();
        for line in lines {
            let (name, source) = line.split_once(' ').ok_or("bad task record")?;
            if r.get(name).is_ok() {
                return Err("duplicate task");
            }
            r.change(name, Action::Run(source), 0)?;
            r.change(name, Action::Stop, 0)?;
            r.change(name, Action::Pin(true), 0)?;
        }
        Ok(r)
    }
}
