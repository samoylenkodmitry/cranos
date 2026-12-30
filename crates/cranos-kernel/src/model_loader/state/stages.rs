use alloc::boxed::Box;
use alloc::string::String;
use alloc::vec::Vec;

use cranos_llm::{InferenceState, Model};
use cranos_runtime::boot_profile::BootProfile;

use crate::ext4::DiscoveredModel;
use crate::model_stream::DiskModelStreamer;
use crate::net::HttpClient;
use crate::nvgpu::GspInitJob;
use crate::nvgpu_card::{SharedCardLeaveJob, SharedCardOpenJob};
use crate::nvgpu_llm::{DenseUploadJob, GpuUploadJob};
use crate::read_later::Look;

use super::super::parse_ap::ParseApJob;
use super::profile::LoadProfile;

pub(in crate::model_loader) const STOP_IDLE_GPU_TIMEOUT_NS: u64 = 2_500_000_000;
pub(in crate::model_loader) const UI_PROGRESS_INTERVAL_NS: u64 = 50_000_000;
pub(in crate::model_loader) const CARD_OPEN_DISCOVER_BUDGET_NS: u64 = 2_000_000;
pub(in crate::model_loader) const CARD_OPEN_STREAM_BUDGET_NS: u64 = 500_000;
pub(in crate::model_loader) const EARLY_UPLOAD_STREAM_BUDGET_NS: u64 = 1_000_000;
pub(in crate::model_loader) const EARLY_UPLOAD_PARSE_BUDGET_NS: u64 = 2_000_000;
pub(in crate::model_loader) const KV_ZERO_CHUNK_ELEMS: usize = 2_097_152; // 4 MiB of f16 (u16) per sub-step
pub(in crate::model_loader) const KV_ZERO_STEP_BUDGET_NS: u64 = 3_000_000;

pub(in crate::model_loader) enum PostCloseAction {
    OpenAndStream {
        idx: usize,
        model: DiscoveredModel,
    },
    ReopenAndUpload {
        idx: usize,
        model_meta: DiscoveredModel,
        model: Box<Model<'static>>,
        state: Box<InferenceState>,
        parse_ms: u64,
        load_ms: u64,
    },
}

pub(in crate::model_loader) struct EarlyGpuUploadError {
    pub(in crate::model_loader) job: Option<Box<DenseUploadJob>>,
    pub(in crate::model_loader) err: String,
}

pub(in crate::model_loader) enum EarlyGpuUpload {
    NotProbed { last_probe_ready: u64 },
    Skipped,
    Active(Box<DenseUploadJob>),
    Ready(bool),
    Failed(Box<EarlyGpuUploadError>),
}

pub(in crate::model_loader) enum LoadStage {
    Discovering {
        look: Look<Vec<DiscoveredModel>>,
        selector: String,
        card_open: Option<Box<SharedCardOpenJob>>,
    },
    DrainingPreviousArena {
        idx: usize,
        model: DiscoveredModel,
    },
    ProbingGpuPolicy {
        idx: usize,
        model: DiscoveredModel,
        look: Look<bool>,
    },
    StoppingIdleGpuService {
        idx: usize,
        model: DiscoveredModel,
        deadline_ns: u64,
    },
    InitializingGsp {
        idx: usize,
        model: DiscoveredModel,
        job: GspInitJob,
    },
    ClosingLostCard {
        leave_job: SharedCardLeaveJob,
        after: PostCloseAction,
    },
    StreamingDisk {
        idx: usize,
        model: DiscoveredModel,
        arena_phys: u64,
        streamer: Box<DiskModelStreamer>,
        card_open: Option<Box<SharedCardOpenJob>>,
        early_upload: EarlyGpuUpload,
        t_start: u64,
        last_ui_ns: u64,
    },
    ParsingModel {
        idx: usize,
        model: DiscoveredModel,
        arena_phys: u64,
        job: ParseApJob,
        card_open: Option<Box<SharedCardOpenJob>>,
        early_upload: EarlyGpuUpload,
        load_ms: u64,
    },
    ZeroingKv {
        idx: usize,
        model_meta: DiscoveredModel,
        model: Box<Model<'static>>,
        slice: &'static mut [u16],
        offset: usize,
        parse_ms: u64,
        load_ms: u64,
    },
    WaitingSharedGpuService {
        idx: usize,
        model_meta: DiscoveredModel,
        model: Box<Model<'static>>,
        state: Box<InferenceState>,
        parse_ms: u64,
        load_ms: u64,
        deadline_ns: u64,
    },
    InitializingGspAfterParse {
        idx: usize,
        model_meta: DiscoveredModel,
        model: Box<Model<'static>>,
        state: Box<InferenceState>,
        job: GspInitJob,
        parse_ms: u64,
        load_ms: u64,
    },
    ReopeningSharedCard {
        idx: usize,
        model_meta: DiscoveredModel,
        model: Box<Model<'static>>,
        state: Box<InferenceState>,
        job: SharedCardOpenJob,
        parse_ms: u64,
        load_ms: u64,
    },
    UploadingGpu {
        idx: usize,
        model_meta: DiscoveredModel,
        model: Box<Model<'static>>,
        state: Box<InferenceState>,
        job: GpuUploadJob,
        parse_ms: u64,
        load_ms: u64,
        last_ui_ns: u64,
    },
    MappingWeightsWindow {
        idx: usize,
        model_meta: DiscoveredModel,
        model: Box<Model<'static>>,
        state: Box<InferenceState>,
        parse_ms: u64,
        load_ms: u64,
    },
    Empty,
}

impl LoadStage {
    pub(in crate::model_loader) fn label(&self) -> &'static str {
        match self {
            Self::Discovering { .. } => "discover",
            Self::DrainingPreviousArena { .. } => "drain_prev_arena",
            Self::ProbingGpuPolicy { .. } => "probe_gpu_policy",
            Self::StoppingIdleGpuService { .. } => "stop_idle_gpu",
            Self::InitializingGsp { .. } => "init_gsp",
            Self::ClosingLostCard { .. } => "close_lost_card",
            Self::StreamingDisk { .. } => "stream_disk",
            Self::ParsingModel { .. } => "parse",
            Self::ZeroingKv { .. } => "zero_kv",
            Self::WaitingSharedGpuService { .. } => "wait_shared_gpu",
            Self::InitializingGspAfterParse { .. } => "init_gsp_after_parse",
            Self::ReopeningSharedCard { .. } => "reopen_card",
            Self::MappingWeightsWindow { .. } => "map_window",
            Self::UploadingGpu { .. } => "upload_gpu",
            Self::Empty => "empty",
        }
    }
}

pub(in crate::model_loader) struct LoadTask {
    pub(in crate::model_loader) max_seq_len: usize,
    pub(in crate::model_loader) profile: BootProfile,
    pub(in crate::model_loader) http_client: Option<HttpClient>,
    pub(in crate::model_loader) arena_acquired: bool,
    pub(in crate::model_loader) shared_card_retried: bool,
    pub(in crate::model_loader) await_shared_service: bool,
    pub(in crate::model_loader) load_prof: LoadProfile,
    pub(in crate::model_loader) stage: LoadStage,
}
