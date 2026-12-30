// GPU-service VM TX/RX frame transport, guest NVENC rings, and VR-bus guest queues.

mod guest_queues;
mod service_rx;
mod service_tx;

pub use guest_queues::{
    drain_guest_nvenc_tx_into, drain_guest_vr_bus_tx_into, has_guest_nvenc_tx, has_guest_vr_bus_tx,
    has_vr_bus_clients, push_guest_nvenc_rx, push_guest_vr_bus_rx,
};
pub use service_rx::{push_service_rx, push_service_rx_raw};
pub use service_tx::{
    drain_service_tx_into, drain_service_tx_into_raw, poll_waiting_fences, service_needs_poll,
};
