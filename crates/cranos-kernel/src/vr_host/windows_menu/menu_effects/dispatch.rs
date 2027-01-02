use alloc::string::String;
use alloc::vec::Vec;

use cranvr_host_core::pages::Effect;

use crate::vr_host::state::{Ipv4Outbox, VrHostState};

impl VrHostState {
    pub(in super::super) fn apply_menu_effect(
        &mut self,
        effect: Effect,
        out_tcp: &mut Vec<u8>,
        now_ns: u64,
        outbox: &mut Ipv4Outbox,
    ) -> Option<String> {
        match effect {
            Effect::Play(entry) => self.effect_play(entry),
            Effect::OpenSteam => self.effect_open_steam(),
            Effect::StopAll => self.effect_stop_all(),
            Effect::TestRecommendedSettings => self.effect_test_recommended(),
            Effect::ToggleRecording => self.effect_toggle_recording(now_ns, out_tcp),
            Effect::StartCropRecording { stream, bounds_uv } => {
                self.start_crop_recording(stream, bounds_uv, out_tcp);
                None
            }
            Effect::TakeScreenshot => self.effect_take_screenshot(out_tcp),
            Effect::SetCaptureConfig(src, sync) => {
                self.effect_set_capture_config(src, sync, out_tcp);
                None
            }
            Effect::LiftWindow(win_id) => self.effect_lift_window(win_id, now_ns, outbox),
            Effect::DropWindow(win_id) => self.effect_drop_window(win_id, now_ns, outbox),
            Effect::FocusWindow(win_id) => self.effect_focus_window(win_id),
            Effect::ToggleDesktopLayout => self.effect_toggle_desktop_layout(),
            Effect::SwitchWorkspace(ws) => self.effect_switch_workspace(ws),
            Effect::SetFloorHeightCm(cm) => self.effect_set_floor_height(cm),
            Effect::SetPredictPoses(on) => self.effect_set_predict_poses(on),
            Effect::ToHeadset(hreq) => {
                self.effect_to_headset(hreq, out_tcp);
                None
            }
            Effect::WatchLog => {
                self.log_watching = !self.log_watching;
                None
            }
            Effect::ForgetPairing(key_hex) => self.effect_forget_pairing(&key_hex),
            Effect::RestartHost => self.effect_restart_host(),
            Effect::ResetBrokenSettings => self.effect_reset_broken_settings(),
            Effect::TellGameScale(_) => {
                self.effect_tell_game_scale();
                None
            }
            Effect::TellAudioOutput(output) => self.effect_tell_audio_output(output),
            Effect::TellConnection(_)
            | Effect::SetHeadsetCounters(_)
            | Effect::ForgetSizes
            | Effect::ForgetGameSize(_)
            | Effect::SyncGameSizes
            | Effect::Setup
            | Effect::InstallSteamVr
            | Effect::DownloadUsb
            | Effect::AskPermission(_)
            | Effect::PermissionSettings(_)
            | Effect::AddProgram(_)
            | Effect::RunProgram(_)
            | Effect::RemoveAddedGame(_) => None,
        }
    }
}
