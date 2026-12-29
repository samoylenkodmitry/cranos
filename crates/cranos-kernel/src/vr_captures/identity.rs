use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::kernel_cranpose_clip_search_hotpath::parse_paired_keys_hex_into;
use cranos_runtime::live_surface_batch::write_hex_lower;
use cranvr_proto::identity::{Identity, KEY_LEN};

use crate::{cpu, fat32, kprintln};

const IDENTITY_ESP_PATH: &str = "/esp/CRANVR.ID";
const PAIRED_ESP_PATH: &str = "/esp/CRANVR.KEY";

/// Loads CranOS's persistent CranVR Ed25519 identity from ESP FAT32, generating and saving a
/// fresh RDRAND-seeded key if none exists yet.
pub fn load_or_create_identity() -> Identity {
    if let Ok(raw) = fat32::read_file(IDENTITY_ESP_PATH, 128)
        && raw.len() == KEY_LEN
    {
        let mut seed = [0u8; KEY_LEN];
        seed.copy_from_slice(&raw);
        return Identity::from_seed(seed);
    }
    let identity = Identity::generate().unwrap_or_else(|_| {
        // Fallback entropy from monotonic TSC if RDRAND is unavailable.
        let mut seed = [0u8; KEY_LEN];
        let mut x = cpu::now_nanos() ^ 0x9E37_79B9_7F4A_7C15;
        for chunk in seed.as_chunks_mut::<8>().0 {
            x = x.wrapping_add(0x9E37_79B9_7F4A_7C15);
            let mut z = x;
            z = (z ^ (z >> 30)).wrapping_mul(0xBF58_476D_1CE4_E5B9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94D0_49BB_1331_11EB);
            z ^= z >> 31;
            *chunk = z.to_le_bytes();
        }
        Identity::from_seed(seed)
    });
    match fat32::save(IDENTITY_ESP_PATH, &identity.seed()) {
        Ok(()) => kprintln!("[vr] saves the new host identity"),
        Err(err) => kprintln!("[vr] host identity ephemeral (ESP write skipped: {err})"),
    }
    identity
}

/// Loads all previously approved Quest 3 Ed25519 public keys from ESP FAT32.
pub fn load_paired_keys() -> Vec<[u8; KEY_LEN]> {
    let Ok(raw) = fat32::read_file(PAIRED_ESP_PATH, 16 * 1024) else {
        return Vec::new();
    };
    let Ok(text) = core::str::from_utf8(&raw) else {
        return Vec::new();
    };
    let mut keys = Vec::new();
    parse_paired_keys_hex_into(text, &mut keys);
    keys
}

/// Persists the list of approved headset Ed25519 public keys to ESP FAT32.
pub fn save_paired_keys(keys: &[[u8; KEY_LEN]]) {
    let mut text = String::with_capacity(keys.len().saturating_mul(KEY_LEN * 2 + 1));
    for key in keys {
        write_hex_lower(&mut text, key);
        text.push('\n');
    }
    match fat32::save(PAIRED_ESP_PATH, text.as_bytes()) {
        Ok(()) => kprintln!("[vr] saves {} paired key(s)", keys.len()),
        Err(err) => kprintln!("[vr] paired key persistence skipped ({err})"),
    }
}
