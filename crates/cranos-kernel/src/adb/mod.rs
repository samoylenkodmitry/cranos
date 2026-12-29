//! Native bare-metal USB Android Debug Bridge (ADB) client over xHCI Bulk IN/OUT.
//!
//! Works directly on any USB-connected Android/Horizon OS device (such as Meta Quest 3
//! in both standalone `2833:5013` and composite NCM+ADB `2833:5018` modes) without
//! needing Linux or a host `adb` server.

mod cli;
mod keys;
mod services;
mod state;
mod transport;

pub use cli::{exec_cli, status_json};
pub use keys::set_key_pem;
pub use services::{connect, push_host_file, shell};
pub use state::on_usb_detached;
