use alloc::string::String;

use cranos_runtime::vr_presentation::StreamPreferences;
use cranvr_host_core::app_model::GameEntry;
use cranvr_host_core::recommend::RecommendState;

use crate::vr_bench::{BENCH_CHANNEL, RecommendBench};
use crate::vr_host::helpers::detected_gpu_name;
use crate::vr_host::state::VrHostState;
use crate::vr_menu;

impl VrHostState {
    pub(super) fn effect_play(&mut self, entry: GameEntry) -> Option<String> {
        let program_key = entry.program.unwrap_or_else(|| entry.app_id.clone());
        let opts = self
            .vr_settings
            .launch
            .get(&program_key)
            .cloned()
            .unwrap_or_default();
        let target = if entry.app_id.is_empty() {
            program_key.as_str()
        } else {
            entry.app_id.as_str()
        };
        let prev_game_prefs = self.active_game_prefs.take();
        if opts.refresh_rate.is_some() || opts.render_scale.is_some() {
            let mut game_prefs = self.stream_prefs;
            if let Some(game_fps) = opts.refresh_rate {
                game_prefs.refresh_hz = game_fps;
            }
            if let Some(game_scale) = opts.render_scale {
                game_prefs.scale_pct = StreamPreferences::snap_scale_pct(game_scale);
            }
            self.active_game_prefs = Some(game_prefs);
        }
        if self.active_game_prefs != prev_game_prefs {
            let _ = self.apply_stream_prefs();
        }
        let msg = match crate::vr_games::launch_vr_game_with_options(
            target,
            &opts,
            &self.vr_settings.wine,
        ) {
            Ok(m) => {
                self.vr_settings.game = program_key;
                let _ = vr_menu::save_vr_settings(&self.vr_settings);
                m
            }
            Err(e) => {
                if self.active_game_prefs != prev_game_prefs {
                    self.active_game_prefs = prev_game_prefs;
                    let _ = self.apply_stream_prefs();
                }
                e
            }
        };
        self.push_menu_log(msg.clone());
        Some(msg)
    }

    pub(super) fn effect_open_steam(&mut self) -> Option<String> {
        let msg = match crate::vr_games::open_steam_container() {
            Ok(m) | Err(m) => m,
        };
        self.push_menu_log(msg.clone());
        Some(msg)
    }

    pub(super) fn effect_stop_all(&mut self) -> Option<String> {
        if self.active_game_prefs.take().is_some() {
            let _ = self.apply_stream_prefs();
        }
        let msg = match crate::vr_games::stop_vr_container() {
            Ok(m) | Err(m) => m,
        };
        self.push_menu_log(msg.clone());
        Some(msg)
    }

    pub(super) fn effect_test_recommended(&mut self) -> Option<String> {
        if self.recommend_bench.is_some() {
            Some(String::from(
                "Recommended settings test is already running.",
            ))
        } else if self
            .session
            .as_ref()
            .is_some_and(|s| s.active_recording.is_some())
        {
            Some(String::from(
                "Stop active recording before running the encoder benchmark.",
            ))
        } else {
            let link = self.build_link_snapshot();
            let gpu_name = detected_gpu_name();
            self.recommend = RecommendState::Running;
            self.begin_channel_close(BENCH_CHANNEL);
            self.recommend_bench = Some(RecommendBench::start(gpu_name, link));
            let msg = String::from("Testing RTX NVENC profiles for recommended settings...");
            self.push_menu_log(msg.clone());
            Some(msg)
        }
    }
}
