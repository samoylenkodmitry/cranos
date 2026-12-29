use alloc::borrow::Cow;
use alloc::string::String;
use alloc::vec::Vec;
use cranos_runtime::tool_json_hotpath::{
    extract_json_bool as rt_extract_json_bool, extract_json_str_cow,
    extract_json_u64 as rt_extract_json_u64, extract_json_usize as rt_extract_json_usize,
};
use cranos_runtime::tools_script_mload_hotpath::parse_optional_json_str_field_into;

pub(in crate::tools) fn extract_optional_str_field(
    json: &str,
    key: &str,
) -> Result<Option<String>, &'static str> {
    let mut out = String::new();
    let mut key_scratch = String::new();
    if parse_optional_json_str_field_into(json, key, &mut out, &mut key_scratch)? {
        Ok(Some(out))
    } else {
        Ok(None)
    }
}

pub(crate) fn selected_output(payload: &str, kernel: bool) -> Result<(String, Vec<u8>), String> {
    let id = extract_json_u64(payload, "build_id");
    let name = extract_json_str_cow(payload, "artifact");
    if (payload.contains("\"build_id\"") && id.is_none())
        || (payload.contains("\"artifact\"") && name.is_none())
    {
        return Err(String::from("invalid build_id or artifact"));
    }
    crate::build_service::build_output(id, name.as_deref(), kernel)
}

pub(in crate::tools) fn parse_build_backend(
    json: &str,
) -> Result<cranos_runtime::builder::BuildBackend, String> {
    let raw = extract_optional_str_field(json, "backend")
        .map_err(|_| String::from("invalid 'backend' parameter: expected string"))?;
    cranos_runtime::builder::BuildBackend::resolve(
        raw.as_deref(),
        crate::build_service::default_backend(),
    )
}

pub(crate) fn extract_json_str(json: &str, key: &str) -> Option<String> {
    extract_json_str_cow(json, key).map(Cow::into_owned)
}

pub(crate) fn extract_json_u64(json: &str, key: &str) -> Option<u64> {
    rt_extract_json_u64(json, key)
}

pub(crate) fn extract_json_usize(json: &str, key: &str) -> Option<usize> {
    rt_extract_json_usize(json, key)
}

pub(crate) fn extract_json_bool(json: &str, key: &str) -> Option<bool> {
    rt_extract_json_bool(json, key)
}

pub(in crate::tools) fn parse_accent_color(s: &str) -> Option<(u8, u8, u8)> {
    let t = s.trim();
    if let Some(hex) = t.strip_prefix('#').or_else(|| t.strip_prefix("0x"))
        && hex.len() == 6
    {
        let v = u32::from_str_radix(hex, 16).ok()?;
        return Some((
            ((v >> 16) & 0xFF) as u8,
            ((v >> 8) & 0xFF) as u8,
            (v & 0xFF) as u8,
        ));
    }
    if t.eq_ignore_ascii_case("cyan") || t.eq_ignore_ascii_case("blue") {
        Some((56, 189, 248))
    } else if t.eq_ignore_ascii_case("green") || t.eq_ignore_ascii_case("emerald") {
        Some((34, 197, 94))
    } else if t.eq_ignore_ascii_case("amber")
        || t.eq_ignore_ascii_case("gold")
        || t.eq_ignore_ascii_case("orange")
    {
        Some((251, 191, 36))
    } else if t.eq_ignore_ascii_case("rose")
        || t.eq_ignore_ascii_case("red")
        || t.eq_ignore_ascii_case("pink")
    {
        Some((244, 63, 94))
    } else if t.eq_ignore_ascii_case("violet") || t.eq_ignore_ascii_case("purple") {
        Some((167, 139, 250))
    } else {
        None
    }
}
