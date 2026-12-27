#![cfg(target_os = "linux")]

use std::ffi::{CStr, CString, c_char, c_int, c_void};

use cranos_runtime::keyboard::Layout;

unsafe extern "C" {
    fn dlopen(name: *const c_char, flags: c_int) -> *mut c_void;
    fn dlsym(library: *mut c_void, name: *const c_char) -> *mut c_void;
}

#[repr(C)]
struct Names([*const c_char; 5]);

type Pointer = *mut c_void;

struct Xkb {
    keymap: unsafe extern "C" fn(Pointer, *const Names, c_int) -> Pointer,
    state: unsafe extern "C" fn(Pointer) -> Pointer,
    modifier: unsafe extern "C" fn(Pointer, *const c_char) -> u32,
    update: unsafe extern "C" fn(Pointer, u32, u32, u32, u32, u32, u32) -> c_int,
    symbol: unsafe extern "C" fn(Pointer, u32) -> u32,
    character: unsafe extern "C" fn(Pointer, u32) -> u32,
    context: Pointer,
}

fn load() -> Option<Xkb> {
    unsafe {
        let library = dlopen(c"libxkbcommon.so.0".as_ptr(), 2);
        if library.is_null() {
            return None;
        }
        let find = |name: &CStr| {
            let call = dlsym(library, name.as_ptr());
            assert!(!call.is_null(), "{name:?}");
            call
        };
        let context: unsafe extern "C" fn(c_int) -> Pointer =
            std::mem::transmute(find(c"xkb_context_new"));
        Some(Xkb {
            keymap: std::mem::transmute(find(c"xkb_keymap_new_from_names")),
            state: std::mem::transmute(find(c"xkb_state_new")),
            modifier: std::mem::transmute(find(c"xkb_keymap_mod_get_index")),
            update: std::mem::transmute(find(c"xkb_state_update_mask")),
            symbol: std::mem::transmute(find(c"xkb_state_key_get_one_sym")),
            character: std::mem::transmute(find(c"xkb_state_key_get_utf32")),
            context: context(0),
        })
    }
}

const LETTERS_AND_DIGITS: [u32; 36] = [
    30, 48, 46, 32, 18, 33, 34, 35, 23, 36, 37, 38, 50, 49, 24, 25, 16, 19, 31, 20, 22, 47, 17, 45,
    21, 44, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11,
];
const OTHERS: [(u8, u32); 13] = [
    (0x2C, 57),
    (0x2D, 12),
    (0x2E, 13),
    (0x2F, 26),
    (0x30, 27),
    (0x31, 43),
    (0x33, 39),
    (0x34, 40),
    (0x35, 41),
    (0x36, 51),
    (0x37, 52),
    (0x38, 53),
    (0x64, 86),
];

#[test]
fn the_table_is_the_same_as_in_xkb() {
    let Some(xkb) = load().filter(|xkb| !xkb.context.is_null()) else {
        println!("skipped: this computer has no libxkbcommon with keyboard data");
        return;
    };
    let keys: Vec<_> = (0x04..).zip(LETTERS_AND_DIGITS).chain(OTHERS).collect();
    let (mut compared, mut plain, mut third) = (0, Vec::new(), Vec::new());
    for layout in Layout::all() {
        let (rules, model) = (
            CString::new("evdev").unwrap(),
            CString::new("pc105").unwrap(),
        );
        let (id, none) = (
            CString::new(layout.id()).unwrap(),
            CString::new("").unwrap(),
        );
        let names = Names([
            rules.as_ptr(),
            model.as_ptr(),
            id.as_ptr(),
            none.as_ptr(),
            none.as_ptr(),
        ]);
        unsafe {
            let keymap = (xkb.keymap)(xkb.context, &names, 0);
            assert!(!keymap.is_null(), "xkb has no layout {}", layout.id());
            let state = (xkb.state)(keymap);
            let bit = |name: &CStr| 1 << (xkb.modifier)(keymap, name.as_ptr());
            let (shift_bit, caps_bit, third_bit) = (bit(c"Shift"), bit(c"Lock"), bit(c"Mod5"));
            assert_eq!(
                (xkb.symbol)(state, 100 + 8) == 0xFE03,
                layout.alt_gr(),
                "AltGr of {}",
                layout.id()
            );
            for case in 0..8u32 {
                let (shift, alt_gr, caps) = (case & 1 != 0, case & 2 != 0, case & 4 != 0);
                let held = if shift { shift_bit } else { 0 } | if alt_gr { third_bit } else { 0 };
                (xkb.update)(state, held, 0, if caps { caps_bit } else { 0 }, 0, 0, 0);
                for &(usage, code) in &keys {
                    let symbol = (xkb.symbol)(state, code + 8);
                    let theirs = match symbol {
                        0xFE50..=0xFE8F => layout
                            .key(usage, shift, alt_gr)
                            .filter(|c| ('\u{300}'..'\u{370}').contains(c)),
                        _ => char::from_u32((xkb.character)(state, code + 8))
                            .filter(|c| !c.is_control()),
                    };
                    let ours = layout.typed(usage, shift, alt_gr, caps);
                    compared += 1;
                    if ours != theirs {
                        let text = format!(
                            "{} {usage:02x} shift {shift} caps {caps}: {ours:?}, xkb {theirs:?}",
                            layout.id()
                        );
                        if alt_gr {
                            third.push(text)
                        } else {
                            plain.push(text)
                        }
                    }
                }
            }
        }
    }
    println!(
        "compared {compared} characters. Different: {plain:#?}. Different with AltGr: {third:#?}"
    );
    assert_eq!(plain, [""; 0]);
    // A release of xkeyboard-config changes rare characters behind AltGr.
    let strict = std::env::var_os("CRANOS_XKB_STRICT").is_some();
    assert!(
        third.len() <= if strict { 0 } else { 100 },
        "{} differences with AltGr",
        third.len()
    );
}
