//! Preinstalled native CranDesk application for CranOS.
//!
//! Speaks the full encrypted `CRDK` v1 protocol directly over CranOS's bare-metal
//! Ethernet/Wi-Fi stack (`AsyncTcpStream` + `net::subscribe_udp` / `net::udp_send_batch`)
//! using `cranvr_proto::secure` (X25519 + Ed25519 + HKDF-SHA256 + AES-256-GCM) and
//! `cranos_runtime::crandesk_wire` (`CodecMode::Tiles` with `lz4_flex`), with zero Linux VM
//! or hardware video decoder required.
//!
//! Supports viewing and controlling macOS, Linux, Android (both standalone in-app host and
//! bare-metal xHCI USB ADB Variant 2 launcher via [`crate::adb`]), and iOS (ReplayKit `Tiles`
//! + Bluetooth HID bridge).

mod discovery;
mod input;
mod session;
mod state;
mod ui;

pub use state::{poll, register};
