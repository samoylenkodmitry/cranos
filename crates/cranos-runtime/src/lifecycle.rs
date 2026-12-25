//! Boot-local routing for hosted programs. A handle identifies a registration,
//! a run identifies one activation, and a surface identifies one attachment.
//! The public numbers are addresses, never credentials.
use core::sync::atomic::{AtomicU64, Ordering};

static NEXT: AtomicU64 = AtomicU64::new(1);

pub fn allocate_id() -> u64 {
    NEXT.try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1))
        .expect("boot identifier space exhausted")
}

/// Immutable activation identifier for a running app or background task.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct InstanceId(pub u64);

/// Immutable surface attachment identifier distinguishing same-title windows.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct SurfaceId(pub u64);

/// Stable identifier for a published action callable across launcher, chat, and generated apps.
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct ActionId(pub u64);

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Grant<T> {
    run: u64,
    resource: T,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Status {
    pub handle: u64,
    pub run: Option<u64>,
    pub surface: Option<u64>,
}

impl Status {
    pub const fn instance_id(&self) -> Option<InstanceId> {
        match self.run {
            Some(id) => Some(InstanceId(id)),
            None => None,
        }
    }

    pub const fn surface_id(&self) -> Option<SurfaceId> {
        match self.surface {
            Some(id) => Some(SurfaceId(id)),
            None => None,
        }
    }
}

#[derive(Debug, Clone)]
pub struct Lifecycle(Status);

impl Lifecycle {
    pub fn register() -> Self {
        Self(Status {
            handle: allocate_id(),
            run: None,
            surface: None,
        })
    }
    pub fn status(&self) -> Status {
        self.0
    }
    pub fn start(&mut self) -> u64 {
        *self.0.run.get_or_insert_with(allocate_id)
    }
    pub fn attach(&mut self) -> u64 {
        self.start();
        *self.0.surface.get_or_insert_with(allocate_id)
    }
    pub fn detach(&mut self) {
        self.0.surface = None;
    }
    pub fn stop(&mut self) {
        self.detach();
        self.0.run = None;
    }
    pub fn grant<T>(&self, resource: T) -> Option<Grant<T>> {
        Some(Grant {
            run: self.0.run?,
            resource,
        })
    }
    pub fn resolve<T: Copy>(&self, grant: Grant<T>) -> Option<T> {
        (self.0.run == Some(grant.run)).then_some(grant.resource)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Command<'a> {
    Start,
    Open,
    Close {
        run: u64,
        surface: u64,
    },
    Stop {
        run: u64,
    },
    Invoke {
        run: u64,
        surface: u64,
        control: &'a str,
        input: Option<&'a str>,
    },
}

impl Status {
    /// A close from a retired view must not affect the replacement view.
    /// A stop from an earlier activation must not stop a restarted program.
    pub fn validate(&self, command: Command<'_>) -> Result<(), &'static str> {
        match command {
            Command::Open | Command::Start => Ok(()),
            Command::Close { run, surface } | Command::Invoke { run, surface, .. }
                if self.run == Some(run) && self.surface == Some(surface) =>
            {
                Ok(())
            }
            Command::Stop { run } if self.run == Some(run) => Ok(()),
            _ => Err("retired run or surface"),
        }
    }
}
