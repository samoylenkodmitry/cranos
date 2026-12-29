use alloc::string::String;
use alloc::vec::Vec;
use core::cell::RefCell;

use cranos_runtime::net_tasks::{BoundedTaskQueue, CoalescedTask, NetTaskSlot};
use cranos_runtime::sntp::{NtpTarget, SntpSample, SntpSchedule};

use crate::{app_installer, local_time, ui::UiShared, web};

pub(super) const MAX_CONCURRENT_HTTP_JOBS: usize = 8;
pub(super) const MAX_CONFIG_STATUS_WAITERS: usize = 24;

pub(super) enum WebReaderOutcome {
    Fetch {
        started_ns: u64,
        result: Result<(u16, String, String), String>,
    },
    Search {
        started_ns: u64,
        result: Result<(Vec<web::SearchResult>, String), String>,
    },
}

pub(super) struct InstallerSearchOutcome {
    pub(super) search_gen: u64,
    pub(super) query: String,
    pub(super) hits: Vec<app_installer::PackageSearchHit>,
    pub(super) errors: Vec<String>,
}

pub(super) enum HttpJobOutcome {
    WebSearch {
        query: String,
        result: Result<(Vec<web::SearchResult>, String), String>,
    },
    WebFetch {
        result: Result<(u16, String, String), String>,
    },
    AppSearch {
        query: String,
        hits: Vec<app_installer::PackageSearchHit>,
        errors: Vec<String>,
    },
    Json(Result<String, String>),
}

pub(super) enum SntpOutcome {
    Synced { sample: SntpSample, server: String },
    Failed { reason: String },
}

pub struct NetTasks {
    pub(super) web_reader: NetTaskSlot<WebReaderOutcome>,
    pub(super) installer_search: NetTaskSlot<InstallerSearchOutcome>,
    pub(super) http_jobs: BoundedTaskQueue<(usize, u64), HttpJobOutcome, MAX_CONCURRENT_HTTP_JOBS>,
    pub(super) config_status:
        CoalescedTask<(usize, u64), Result<String, String>, MAX_CONFIG_STATUS_WAITERS>,
    pub(super) sntp: NetTaskSlot<SntpOutcome>,
    pub(super) sntp_schedule: SntpSchedule,
    pub(super) sntp_cfg_loaded: bool,
    pub(super) sntp_cfg: Option<Vec<NtpTarget>>,
}

impl NetTasks {
    pub const fn new() -> Self {
        Self {
            web_reader: NetTaskSlot::new(),
            installer_search: NetTaskSlot::new(),
            http_jobs: BoundedTaskQueue::new(),
            config_status: CoalescedTask::new(),
            sntp: NetTaskSlot::new(),
            sntp_schedule: SntpSchedule::new(),
            sntp_cfg_loaded: false,
            sntp_cfg: None,
        }
    }

    /// Advances every active network future once without blocking the desktop loop.
    pub fn poll(&mut self, shared: &RefCell<UiShared>) {
        self.poll_desktop(shared);
        self.poll_http();
        local_time::follow_hardware_clock();
        self.poll_sntp(shared);
    }
}
