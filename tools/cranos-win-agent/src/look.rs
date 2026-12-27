//! Shows the look of the desktop, dark or light, to the programs of Windows.
//!
//! CranOS names its look before the first program starts and at each change. The values are those of the
//! Windows settings for colors. Windows keeps them in this container only.
use core::ffi::c_void;
use core::ptr::{null, null_mut};

use crate::proto::ascii_to_utf16_nul;

const USER: isize = 0x8000_0001_u32 as i32 as isize;
const KEY: &str = r"Software\Microsoft\Windows\CurrentVersion\Themes\Personalize";
const KEY_W: [u16; KEY.len() + 1] = ascii_to_utf16_nul(KEY.as_bytes());
const VALUE_APPS_W: [u16; "AppsUseLightTheme".len() + 1] = ascii_to_utf16_nul(b"AppsUseLightTheme");
const VALUE_SYS_W: [u16; "SystemUsesLightTheme".len() + 1] =
    ascii_to_utf16_nul(b"SystemUsesLightTheme");
const IMMERSIVE_W: [u16; "ImmersiveColorSet".len() + 1] = ascii_to_utf16_nul(b"ImmersiveColorSet");
const NUMBER: u32 = 4;
const ONLY_NUMBERS: u32 = 0x10;
const ALL_WINDOWS: isize = 0xffff;
const SETTING_CHANGED: u32 = 0x1a;
const SKIP_HANGING: u32 = 2;

#[link(name = "advapi32")]
unsafe extern "system" {
    fn RegGetValueW(
        root: isize,
        key: *const u16,
        value: *const u16,
        kinds: u32,
        kind: *mut u32,
        data: *mut c_void,
        size: *mut u32,
    ) -> i32;
    fn RegSetKeyValueW(
        root: isize,
        key: *const u16,
        value: *const u16,
        kind: u32,
        data: *const c_void,
        size: u32,
    ) -> i32;
}

#[link(name = "user32")]
unsafe extern "system" {
    fn SendMessageTimeoutW(
        window: isize,
        message: u32,
        number: usize,
        text: *const u16,
        how: u32,
        millis: u32,
        result: *mut usize,
    ) -> isize;
}

/// Returns whether the setting had another value.
fn set(key: &[u16], name: &[u16], wanted: u32) -> bool {
    let (mut now, mut size) = (0_u32, 4_u32);
    let read = unsafe {
        RegGetValueW(
            USER,
            key.as_ptr(),
            name.as_ptr(),
            ONLY_NUMBERS,
            null_mut(),
            (&raw mut now).cast(),
            &mut size,
        )
    };
    if read == 0 && now == wanted {
        return false;
    }
    unsafe {
        RegSetKeyValueW(
            USER,
            key.as_ptr(),
            name.as_ptr(),
            NUMBER,
            (&raw const wanted).cast(),
            4,
        ) == 0
    }
}

pub fn show(dark: bool) {
    let wanted = u32::from(!dark);
    let apps_changed = set(&KEY_W, &VALUE_APPS_W, wanted);
    let sys_changed = set(&KEY_W, &VALUE_SYS_W, wanted);
    if !apps_changed && !sys_changed {
        return;
    }
    // A program can be slow to answer, and the agent must go on.
    std::thread::spawn(|| unsafe {
        SendMessageTimeoutW(
            ALL_WINDOWS,
            SETTING_CHANGED,
            0,
            IMMERSIVE_W.as_ptr(),
            SKIP_HANGING,
            200,
            null::<usize>().cast_mut(),
        );
    });
}
