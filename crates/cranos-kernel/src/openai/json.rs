use alloc::string::String;
use alloc::vec::Vec;
use cranos_runtime::desktop_host_openai_hotpath::{JsonArena, JsonRef};

/// Compact recursive JSON DOM (`#![no_std]`, zero external dependencies).
#[derive(Clone, Debug)]
pub enum JsonVal {
    Null,
    Bool,
    Num(Option<u64>),
    Str(String),
    Arr(Vec<JsonVal>),
    Obj(Vec<(String, JsonVal)>),
}

impl JsonVal {
    pub fn get(&self, key: &str) -> Option<&JsonVal> {
        match self {
            JsonVal::Obj(entries) => entries.iter().find(|(k, _)| k == key).map(|(_, v)| v),
            _ => None,
        }
    }

    pub fn as_str(&self) -> Option<&str> {
        match self {
            JsonVal::Str(s) => Some(s.as_str()),
            _ => None,
        }
    }

    pub fn as_u64(&self) -> Option<u64> {
        match self {
            JsonVal::Num(n) => *n,
            _ => None,
        }
    }

    pub fn as_arr(&self) -> Option<&[JsonVal]> {
        match self {
            JsonVal::Arr(v) => Some(v.as_slice()),
            _ => None,
        }
    }
}

fn json_ref_to_val(v: JsonRef<'_>) -> JsonVal {
    if v.is_null() {
        JsonVal::Null
    } else if v.as_bool().is_some() {
        JsonVal::Bool
    } else if let Some(s) = v.as_str() {
        JsonVal::Str(String::from(s))
    } else if v.as_f64().is_some() {
        JsonVal::Num(v.as_u64())
    } else if let Some(arr) = v.arr_iter() {
        let mut items = Vec::with_capacity(v.arr_len().unwrap_or(0));
        for elem in arr {
            items.push(json_ref_to_val(elem));
        }
        JsonVal::Arr(items)
    } else if let Some(obj) = v.obj_iter() {
        let mut entries = Vec::with_capacity(v.obj_len().unwrap_or(0));
        for (k, val) in obj {
            entries.push((String::from(k), json_ref_to_val(val)));
        }
        JsonVal::Obj(entries)
    } else {
        JsonVal::Null
    }
}

/// Parses a JSON value from `input`.
pub fn parse_json(input: &str) -> Option<JsonVal> {
    let mut arena = JsonArena::with_capacity_for(input.len());
    let root = arena.parse(input)?;
    Some(json_ref_to_val(root))
}
