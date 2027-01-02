use alloc::collections::BTreeMap;
use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::kernel_apps_bridge_hotpath::write_string_map_json_into;
use cranos_runtime::kernel_json_worker_fileops_vr_tasks_hotpath::parse_string_map_json_into;
use cranos_runtime::kernel_ui_registry_launcher_hotpath::{
    apply_pref_batch_in_map, remove_pref_in_map, upsert_pref_in_map,
};
use cranpose_services::{PreferencesError, PreferencesStore};

use crate::fat32;
use crate::sync::SpinMutex;

const PREFS_ESP_PATH: &str = "/esp/CRANPREF.JSN";
const MAX_PREFS_BYTES: usize = 64 * 1024;

pub(super) struct CranosPreferences {
    data: SpinMutex<BTreeMap<String, String>>,
}

impl CranosPreferences {
    pub(super) fn load() -> Self {
        let mut map = BTreeMap::new();
        if let Ok(bytes) = fat32::read_file(PREFS_ESP_PATH, MAX_PREFS_BYTES) {
            let _ = parse_string_map_json_into(&bytes, &mut map);
        }
        Self {
            data: SpinMutex::new(map),
        }
    }

    fn persist_locked(map: &BTreeMap<String, String>) -> Result<(), PreferencesError> {
        let est: usize = 2 + map
            .iter()
            .map(|(k, v)| k.len() + v.len() + 8)
            .sum::<usize>();
        let mut out = String::with_capacity(est);
        write_string_map_json_into(&mut out, map);
        fat32::save(PREFS_ESP_PATH, out.as_bytes())
            .map_err(|e| PreferencesError::Io(String::from(e)))
    }
}

impl PreferencesStore for CranosPreferences {
    fn get(&self, key: &str) -> Option<String> {
        self.data.lock().get(key).cloned()
    }

    fn set(&self, key: &str, value: &str) -> Result<(), PreferencesError> {
        let mut map = self.data.lock();
        if upsert_pref_in_map(&mut map, key, value) {
            let _ = Self::persist_locked(&map);
        }
        Ok(())
    }

    fn update_many(
        &self,
        values: &BTreeMap<String, String>,
        removed: &[String],
    ) -> Result<(), PreferencesError> {
        let mut map = self.data.lock();
        if apply_pref_batch_in_map(&mut map, values, removed) {
            let _ = Self::persist_locked(&map);
        }
        Ok(())
    }

    fn remove(&self, key: &str) -> Result<(), PreferencesError> {
        let mut map = self.data.lock();
        if remove_pref_in_map(&mut map, key) {
            let _ = Self::persist_locked(&map);
        }
        Ok(())
    }

    fn keys(&self) -> Vec<String> {
        let map = self.data.lock();
        let mut out = Vec::with_capacity(map.len());
        for key in map.keys() {
            out.push(key.clone());
        }
        out
    }

    fn clear(&self) -> Result<(), PreferencesError> {
        let mut map = self.data.lock();
        if !map.is_empty() {
            map.clear();
            let _ = Self::persist_locked(&map);
        }
        Ok(())
    }
}
