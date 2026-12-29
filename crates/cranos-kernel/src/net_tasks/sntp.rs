use alloc::string::String;
use alloc::vec::Vec;
use core::cell::RefCell;
use core::task::Poll;

use cranos_runtime::kernel_apps_bridge_hotpath::{write_ntp_endpoint_into, write_ntp_host_into};
use cranos_runtime::kernel_boot_s3_search_hotpath::write_sntp_verdict_error_into;
use cranos_runtime::sntp::{self, Judge, NtpTarget, Verdict};

use crate::{cpu, desktop, fat32, kprintln, local_time, net, system_config, ui::UiShared};

use super::tasks::{NetTasks, SntpOutcome};

const SNTP_QUERY_TIMEOUT_MS: u64 = 4_500;
const SAME_SERVER_GAP_NS: u64 = 2_000_000_000;
const NET_CFG_ESP_PATH: &str = "/esp/EFI/cranos/NET.CFG";

impl NetTasks {
    pub(super) fn poll_sntp(&mut self, shared: &RefCell<UiShared>) {
        if let Some((_, outcome)) = self.sntp.poll() {
            let now = cpu::now_nanos();
            match outcome {
                SntpOutcome::Synced { sample, server } => {
                    local_time::apply_network_sample(sample, server);
                    let clk = local_time::clock_text();
                    {
                        let mut s = shared.borrow_mut();
                        // The settings show the time of the last answer.
                        if s.desktop.clock_text != clk
                            || s.desktop.is_visible(desktop::AppId::Triage)
                        {
                            s.desktop.clock_text = clk;
                            s.notify();
                        }
                    }
                    self.sntp_schedule.mark_succeeded(now);
                }
                SntpOutcome::Failed { reason } => {
                    self.sntp_schedule.mark_failed(now);
                    kprintln!("[time] SNTP sync skipped/failed ({reason})");
                }
            }
        }

        if self.sntp.is_busy() {
            return;
        }
        let airgap = net::is_airgap();
        let online = !airgap && net::is_ready() && net::primary_ipv4().is_some();
        if online && !self.sntp_cfg_loaded {
            self.sntp_cfg_loaded = true;
            if let Ok(bytes) = fat32::read_file(NET_CFG_ESP_PATH, 512)
                && let Ok(text) = core::str::from_utf8(&bytes)
            {
                match sntp::parse_net_cfg_ntp(text) {
                    None => {}
                    Some(Ok(servers)) => self.sntp_cfg = Some(servers),
                    Some(Err(err)) => {
                        kprintln!(
                            "[time] invalid ntp= in {} ({}); network time disabled",
                            NET_CFG_ESP_PATH,
                            err
                        );
                        self.sntp_cfg = Some(Vec::new());
                    }
                }
            }
        }
        let no_servers = self.sntp_cfg.as_ref().is_some_and(Vec::is_empty);
        if no_servers {
            local_time::set_no_servers();
        }
        let disabled = no_servers || !system_config::time().network;
        let now = cpu::now_nanos();
        let iface_rev = net::interfaces_revision();
        if self
            .sntp_schedule
            .should_start(now, online, airgap, disabled, iface_rev)
        {
            self.sntp_schedule.mark_started(iface_rev);
            let mut servers = self.sntp_cfg.clone().unwrap_or_else(default_time_servers);
            let one_server = servers.len() == 1;
            if one_server {
                servers.push(servers[0].clone());
            }
            self.sntp
                .start(run_sntp_sync_async(servers, local_time::judge(one_server)));
        }
    }
}

fn format_ntp_endpoint(ip: [u8; 4], port: u16) -> String {
    let mut out = String::with_capacity(22);
    write_ntp_endpoint_into(&mut out, ip, port, sntp::DEFAULT_PORT);
    out
}

fn format_ntp_host(host: &str, port: u16) -> String {
    let mut out = String::with_capacity(host.len() + 6);
    write_ntp_host_into(&mut out, host, port, sntp::DEFAULT_PORT);
    out
}

fn default_time_servers() -> Vec<NtpTarget> {
    let local = net::dhcp_ntp_server();
    let mut out = Vec::with_capacity(usize::from(local.is_some()) + sntp::DEFAULT_SERVERS.len());
    if let Some(ip) = local {
        out.push(NtpTarget::Ip(ip, sntp::DEFAULT_PORT));
    }
    for host in sntp::DEFAULT_SERVERS {
        out.push(NtpTarget::Host(String::from(host), sntp::DEFAULT_PORT));
    }
    out
}

async fn run_sntp_sync_async(servers: Vec<NtpTarget>, mut judge: Judge) -> SntpOutcome {
    let mut last_err = String::new();
    for i in 0..servers.len() {
        // A server can refuse a client that asks again at once.
        if i > 0 && servers[i] == servers[i - 1] {
            let until = cpu::now_nanos() + SAME_SERVER_GAP_NS;
            core::future::poll_fn(|_| {
                if cpu::now_nanos() < until {
                    Poll::Pending
                } else {
                    Poll::Ready(())
                }
            })
            .await;
        }
        if net::is_airgap() {
            return SntpOutcome::Failed {
                reason: String::from("airgap mode active"),
            };
        }
        let (ip, port, server) = match &servers[i] {
            NtpTarget::Disabled => continue,
            &NtpTarget::Ip(ip, port) => (ip, port, format_ntp_endpoint(ip, port)),
            NtpTarget::Host(host, port) => match net::dns_resolve_async(host).await {
                Ok(ip) => (ip, *port, format_ntp_host(host, *port)),
                Err(err) => {
                    last_err.clear();
                    last_err.push_str(err);
                    if matches!(
                        err,
                        "DNS query timed out"
                            | "no Ethernet NIC ready"
                            | "no IP/DNS configured (run DHCP first)"
                            | "ARP resolve for DNS failed"
                    ) {
                        break;
                    }
                    continue;
                }
            },
        };
        let sample = match net::sntp_query_async(ip, port, SNTP_QUERY_TIMEOUT_MS).await {
            Ok(sample) => sample,
            Err(err) => {
                last_err.clear();
                last_err.push_str(err);
                continue;
            }
        };
        match judge.hear((ip, port), &sample) {
            Verdict::Good => return SntpOutcome::Synced { sample, server },
            Verdict::Far => {
                write_sntp_verdict_error_into(&mut last_err, &server, sample.unix_secs(), true);
            }
            Verdict::Old => {
                local_time::record_sntp_rejection();
                write_sntp_verdict_error_into(&mut last_err, &server, sample.unix_secs(), false);
            }
        }
        kprintln!("[time] {last_err}");
    }
    if last_err.is_empty() {
        last_err.push_str("no SNTP server reachable");
    }
    SntpOutcome::Failed { reason: last_err }
}
