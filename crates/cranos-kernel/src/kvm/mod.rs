//! Bare-metal Remote KVM: RFB 3.8 VNC Server (`:5900`) & HTTP KVM Console (`:8080/kvm`).
//!
//! Reads directly from CranOS's RAM-backed framebuffer shadow (`fb::tile_hash`,
//! `fb::encode_rect_rfb`, `fb::encode_screen_bmp`) and injects keyboard/mouse events
//! straight into `crate::input` with zero external libraries or Linux userspace.

mod console;
mod http_input;
mod vnc;
mod vnc_fbu;
mod vnc_input;

pub use console::kvm_html_page;
pub use http_input::{handle_input_json, parse_scale_param};
pub use vnc::VncSession;
