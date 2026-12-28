//! Pure-Rust `#![no_std]` (`alloc`) `#![forbid(unsafe_code)]` networking stack for CranOS.
//!
//! Provides hardware-agnostic L2/L3/L4 wire framing (Ethernet II, ARP, IPv4, ICMP, UDP, TCP,
//! Wake-on-LAN, DNS, PCAP), RFC 2131 DHCPv4 client and LAN audit state machines, HTTP/1.1
//! request/response/SSE wire helpers, TCP stream reassembly and diagnostics, and the
//! multi-interface [`engine::NetEngine`] driving any [`device::NetDevice`].

#![no_std]
#![forbid(unsafe_code)]
#![warn(missing_docs)]

extern crate alloc;

pub mod device;
pub mod dhcp;
pub mod engine;
pub mod http;
pub mod nic_regs;
pub mod tcp_stream;
pub mod wire;
