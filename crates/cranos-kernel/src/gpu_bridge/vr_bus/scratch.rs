use alloc::vec::Vec;

use cranos_runtime::live_surface_batch::ScatterGatherIndex;
use cranos_runtime::surface::Binding;
use cranos_runtime::vr_bus::{
    Codec as BusCodec, GameAttach as BusGameAttach, SessionState as BusSessionState,
};
use cranvr_proto::message::{InputHold, Recenter, Tracking, Views};

use crate::sync::SpinMutex;
use crate::vr_runtime::SubmittedEyeFrame;

pub(super) enum HostVrAction {
    GameAttach(BusGameAttach, Option<Binding>),
    GameDetach,
    EyeConfig(cranvr_proto::wire::Codec, Vec<u8>),
    EyeFrame(SubmittedEyeFrame),
    RequestEyeIdr,
    GameAudio(Vec<u8>),
    Haptic(cranvr_proto::message::Haptics),
    GameScreen(Option<cranvr_proto::message::GameScreen>),
    MicWanted(bool),
    TrackingWish(cranvr_proto::tracking::Features),
}

pub(super) fn bus_codec_to_proto(codec: BusCodec) -> cranvr_proto::wire::Codec {
    match codec {
        BusCodec::Hevc => cranvr_proto::wire::Codec::Hevc,
        BusCodec::H264 => cranvr_proto::wire::Codec::H264,
    }
}

pub(super) fn pose_from_bus(arr: [f32; 7]) -> cranvr_proto::wire::Pose {
    cranvr_proto::wire::Pose {
        orientation: [arr[0], arr[1], arr[2], arr[3]],
        position: [arr[4], arr[5], arr[6]],
    }
}

pub(in crate::gpu_bridge) static DRM_SCANOUT_SG_SCRATCH: SpinMutex<ScatterGatherIndex> =
    SpinMutex::new(ScatterGatherIndex::new());

pub(super) struct BusHostView<'a> {
    pub(super) connected: bool,
    pub(super) session_epoch: u64,
    pub(super) session_state: BusSessionState,
    pub(super) tracking: Option<(u64, &'a Tracking)>,
    pub(super) input_hold: Option<(u64, &'a InputHold)>,
    pub(super) views: Option<(u64, &'a Views)>,
    pub(super) recenter: Option<(u64, &'a Recenter)>,
    pub(super) floor: Option<(u64, f32)>,
    pub(super) request_idr: bool,
    pub(super) mic_chunks: &'a [Vec<u8>],
}

pub(super) struct EncodeFlags {
    pub(super) tracking: Option<bool>,
    pub(super) input_hold: Option<bool>,
    pub(super) views: Option<bool>,
    pub(super) recenter: Option<bool>,
}

impl EncodeFlags {
    pub(super) const fn new() -> Self {
        Self {
            tracking: None,
            input_hold: None,
            views: None,
            recenter: None,
        }
    }
}

macro_rules! cached_encode {
    ($state:expr, $buf:expr, $val:expr) => {{
        if $state.is_none() {
            $buf.clear();
            $state = Some(cranvr_proto::wire::encode($val, &mut $buf).is_ok());
        }
        if $state == Some(true) {
            Some($buf.as_slice())
        } else {
            None
        }
    }};
}

pub(super) use cached_encode;

pub(super) struct VrBusPumpScratch {
    pub(super) tracking: Vec<u8>,
    pub(super) input_hold: Vec<u8>,
    pub(super) views: Vec<u8>,
    pub(super) recenter: Vec<u8>,
    pub(super) actions: Vec<HostVrAction>,
}

impl VrBusPumpScratch {
    pub(super) const fn new() -> Self {
        Self {
            tracking: Vec::new(),
            input_hold: Vec::new(),
            views: Vec::new(),
            recenter: Vec::new(),
            actions: Vec::new(),
        }
    }

    pub(super) fn take(&mut self) -> Self {
        core::mem::replace(self, Self::new())
    }

    pub(super) fn put(&mut self, mut returned: Self) {
        const MAX_BUF_CAP: usize = 4096;
        const MAX_ACTIONS_CAP: usize = 32;
        returned.tracking.clear();
        returned.input_hold.clear();
        returned.views.clear();
        returned.recenter.clear();
        returned.actions.clear();
        if returned.tracking.capacity() > MAX_BUF_CAP {
            returned.tracking.shrink_to(MAX_BUF_CAP);
        }
        if returned.input_hold.capacity() > MAX_BUF_CAP {
            returned.input_hold.shrink_to(MAX_BUF_CAP);
        }
        if returned.views.capacity() > MAX_BUF_CAP {
            returned.views.shrink_to(MAX_BUF_CAP);
        }
        if returned.recenter.capacity() > MAX_BUF_CAP {
            returned.recenter.shrink_to(MAX_BUF_CAP);
        }
        if returned.actions.capacity() > MAX_ACTIONS_CAP {
            returned.actions.shrink_to(MAX_ACTIONS_CAP);
        }
        if self.actions.capacity() <= returned.actions.capacity() {
            *self = returned;
        }
    }
}

pub(super) static VR_BUS_PUMP_SCRATCH: SpinMutex<VrBusPumpScratch> =
    SpinMutex::new(VrBusPumpScratch::new());
