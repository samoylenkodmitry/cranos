use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::kernel_adb_ui_openai_snap_hotpath::adb_rsa_pub_exponent_le;
use cranos_runtime::stbridge_vfs_iommu_hotpath::{
    write_adb_ext4_vol_path_into, write_adb_home_key_path_into, write_storage_text_parts_into,
};
use cranos_runtime::usb_adb::{decode_pem_der, encode_android_rsa_pubkey};
use rsa::RsaPrivateKey;
use rsa::pkcs1::DecodeRsaPrivateKey;
use rsa::pkcs8::DecodePrivateKey;
use rsa::traits::PublicKeyParts;

use super::state::{AdbKeyMaterial, AdbState, MAX_KEY_BYTES, STATE};

fn parse_key_pair(
    priv_pem: &[u8],
    pub_bytes: Option<&[u8]>,
    source: String,
) -> Result<AdbKeyMaterial, String> {
    let (label, der) = decode_pem_der(priv_pem).map_err(String::from)?;
    let private = if label.contains("RSA PRIVATE KEY") {
        RsaPrivateKey::from_pkcs1_der(&der).map_err(|_| String::from("invalid PKCS#1 RSA key"))?
    } else {
        RsaPrivateKey::from_pkcs8_der(&der)
            .or_else(|_| RsaPrivateKey::from_pkcs1_der(&der))
            .map_err(|_| String::from("invalid PKCS#8/PKCS#1 RSA key"))?
    };
    let pubkey_wire = if let Some(raw_pub) = pub_bytes {
        let trimmed = core::str::from_utf8(raw_pub)
            .map_err(|_| String::from("adbkey.pub is not UTF-8"))?
            .trim();
        let mut out = Vec::with_capacity(trimmed.len() + 1);
        out.extend_from_slice(trimmed.as_bytes());
        out.push(0);
        out
    } else {
        let n_be = private.n().to_bytes_be();
        let e_le = private.e().to_bytes_le();
        let exp = adb_rsa_pub_exponent_le(&e_le);
        encode_android_rsa_pubkey(&n_be, exp, "cranos@baremetal").map_err(String::from)?
    };
    Ok(AdbKeyMaterial {
        private,
        pubkey_wire,
        source,
    })
}

fn try_load_ext4_key(path: &str, pub_path: &mut String) -> Option<AdbKeyMaterial> {
    let pem = crate::ext4::read_file_all(path, MAX_KEY_BYTES).ok()?;
    write_storage_text_parts_into(path, ".pub", "", pub_path);
    let pub_bytes = crate::ext4::read_file_all(pub_path, MAX_KEY_BYTES).ok();
    parse_key_pair(&pem, pub_bytes.as_deref(), String::from(path)).ok()
}

fn push_unique_key(keys: &mut Vec<AdbKeyMaterial>, mat: AdbKeyMaterial) {
    if !keys.iter().any(|k| k.pubkey_wire == mat.pubkey_wire) {
        keys.push(mat);
    }
}

pub(super) fn ensure_key_loaded(st: &mut AdbState) {
    if !st.keys.is_empty() || st.key_searched {
        return;
    }
    st.key_searched = true;

    let mut path_buf = String::with_capacity(64);
    let mut pub_buf = String::with_capacity(68);

    // 1. Explicit persistent ESP keys (`/EFI/cranos/adbkey`, `/ADBKEY`).
    for esp_path in ["/EFI/cranos/adbkey", "/ADBKEY"] {
        if let Ok(pem) = crate::fat32::read_file(esp_path, MAX_KEY_BYTES) {
            write_storage_text_parts_into(esp_path, ".pub", "", &mut pub_buf);
            let pub_bytes = crate::fat32::read_file(&pub_buf, MAX_KEY_BYTES).ok();
            let mut src = String::with_capacity(4 + esp_path.len());
            write_storage_text_parts_into("esp:", esp_path, "", &mut src);
            if let Ok(mat) = parse_key_pair(&pem, pub_bytes.as_deref(), src) {
                push_unique_key(&mut st.keys, mat);
            }
        }
    }

    // 2. Host ext4 volumes: explicit `/cranos/adbkey`, then user homes (`/home/*/.android/adbkey`),
    //    and `/root/.android/adbkey` last so user-authorized workstation keys are always tried first.
    if let Some(mat) = try_load_ext4_key("/cranos/adbkey", &mut pub_buf) {
        push_unique_key(&mut st.keys, mat);
    }
    let vols = crate::ext4::volume_count();
    for vol_idx in 0..vols {
        write_adb_ext4_vol_path_into(vol_idx, "/cranos/adbkey", &mut path_buf);
        if let Some(mat) = try_load_ext4_key(&path_buf, &mut pub_buf) {
            push_unique_key(&mut st.keys, mat);
        }
    }
    let mut home_dir = String::with_capacity(24);
    for vol_idx in 0..vols {
        write_adb_ext4_vol_path_into(vol_idx, "/home", &mut home_dir);
        if let Ok(entries) = crate::ext4::list_dir(&home_dir) {
            for e in entries {
                if e.is_dir && e.name != "." && e.name != ".." {
                    write_adb_home_key_path_into(vol_idx, &e.name, &mut path_buf);
                    if let Some(mat) = try_load_ext4_key(&path_buf, &mut pub_buf) {
                        push_unique_key(&mut st.keys, mat);
                    }
                }
            }
        }
    }
    if let Some(mat) = try_load_ext4_key("/root/.android/adbkey", &mut pub_buf) {
        push_unique_key(&mut st.keys, mat);
    }
    for vol_idx in 0..vols {
        write_adb_ext4_vol_path_into(vol_idx, "/root/.android/adbkey", &mut path_buf);
        if let Some(mat) = try_load_ext4_key(&path_buf, &mut pub_buf) {
            push_unique_key(&mut st.keys, mat);
        }
    }
    if !st.keys.is_empty() {
        crate::kprintln!(
            "[adb] Loaded {} RSA key(s); primary={}",
            st.keys.len(),
            st.keys[0].source
        );
    }
}

/// Installs an RSA private key (PEM) as the highest-priority key in memory for ADB authentication.
pub fn set_key_pem(priv_pem: &[u8], pub_bytes: Option<&[u8]>) -> Result<String, String> {
    const API_MEMORY_SOURCE: &str = "api:memory";
    let mat = parse_key_pair(priv_pem, pub_bytes, String::from(API_MEMORY_SOURCE))?;
    let mut st = STATE.lock().unwrap_or_else(|e| e.into_inner());
    st.keys.retain(|k| k.pubkey_wire != mat.pubkey_wire);
    st.keys.insert(0, mat);
    st.active_key_idx = 0;
    st.key_searched = true;
    st.connected_to = None;
    Ok(String::from(API_MEMORY_SOURCE))
}
