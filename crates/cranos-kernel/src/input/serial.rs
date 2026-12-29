use cranos_runtime::kernel_naga_net_input_pal_hotpath::{SerialKeyTarget, decode_com1_serial_byte};

use super::keys::{InputEvent, KeyCode};
use super::queue::push;

/// Polls COM1 serial input so headless QEMU testing or serial terminals can type into CranOS.
pub fn poll_serial() {
    for _ in 0..32 {
        let Some(b) = crate::serial::try_read_byte() else {
            break;
        };
        if let Some(action) = decode_com1_serial_byte(b) {
            let key = match action.key {
                SerialKeyTarget::Char(c) => KeyCode::Char(c),
                SerialKeyTarget::Named(tag) => KeyCode::from_named_tag(tag),
            };
            push(InputEvent::KeyDown {
                key,
                shift: false,
                ctrl: action.ctrl_alt,
                alt: action.ctrl_alt,
            });
            push(InputEvent::KeyUp { key });
        }
    }
}
