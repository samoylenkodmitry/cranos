use alloc::string::String;
use alloc::vec::Vec;

use crate::sync::SpinMutex;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DiscoveredVrGame {
    pub app_id: String,
    pub name: String,
    pub install_dir: String,
    pub library_root: String,
    pub exe_rel: String,
    pub eye_per_pass_recommended: bool,
}

#[derive(Clone, Debug, Default)]
struct VrGamesState {
    games: Vec<DiscoveredVrGame>,
}

static STATE: SpinMutex<VrGamesState> = SpinMutex::new(VrGamesState { games: Vec::new() });

pub fn show(found: Vec<DiscoveredVrGame>) {
    STATE.lock().games = found;
}

/// The VR games of the last look at the disks.
pub fn list() -> Vec<DiscoveredVrGame> {
    STATE.lock().games.clone()
}

pub(super) fn find_game(app_id: &str) -> Option<DiscoveredVrGame> {
    let st = STATE.lock();
    st.games
        .iter()
        .find(|g| g.app_id == app_id || g.exe_rel.eq_ignore_ascii_case(app_id))
        .cloned()
}
