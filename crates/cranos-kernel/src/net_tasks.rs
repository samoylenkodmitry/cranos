//! Desktop-loop coordinator for non-blocking Web Reader, App Installer search,
//! SNTP network time sync, and HTTP control-API network requests.

use alloc::string::String;
use alloc::vec::Vec;
use core::cell::RefCell;
use core::task::Poll;

use cranos_runtime::kernel_apps_bridge_hotpath::{
    write_json_error_joined_loose_into, write_json_error_strict_into, write_ntp_endpoint_into,
    write_ntp_host_into, write_web_fetch_json_into,
};
use cranos_runtime::kernel_boot_s3_search_hotpath::{
    write_installer_error_toast_into, write_installer_found_toast_into,
    write_sntp_verdict_error_into, write_web_loaded_status_into, write_web_loading_status_into,
    write_web_search_done_status_into, write_web_searching_status_into,
};
use cranos_runtime::kernel_cranpose_clip_search_hotpath::trim_string_in_place;
use cranos_runtime::net_tasks::{BoundedTaskQueue, CoalescedTask, NetTaskSlot};
use cranos_runtime::sntp::{self, Judge, NtpTarget, SntpSample, SntpSchedule, Verdict};
use cranos_runtime::user_message::NetFailure;

use crate::{
    app_installer, cpu, desktop, fat32, kprintln, local_time, net, system_config, ui::UiShared, web,
};

const MAX_CONCURRENT_HTTP_JOBS: usize = 8;
const MAX_CONFIG_STATUS_WAITERS: usize = 24;
const SNTP_QUERY_TIMEOUT_MS: u64 = 4_500;
const SAME_SERVER_GAP_NS: u64 = 2_000_000_000;
const NET_CFG_ESP_PATH: &str = "/esp/EFI/cranos/NET.CFG";

enum WebReaderOutcome {
    Fetch {
        started_ns: u64,
        result: Result<(u16, String, String), String>,
    },
    Search {
        started_ns: u64,
        result: Result<(Vec<web::SearchResult>, String), String>,
    },
}

struct InstallerSearchOutcome {
    search_gen: u64,
    query: String,
    hits: Vec<app_installer::PackageSearchHit>,
    errors: Vec<String>,
}

enum HttpJobOutcome {
    WebSearch {
        query: String,
        result: Result<(Vec<web::SearchResult>, String), String>,
    },
    WebFetch {
        result: Result<(u16, String, String), String>,
    },
    AppSearch {
        query: String,
        hits: Vec<app_installer::PackageSearchHit>,
        errors: Vec<String>,
    },
    Json(Result<String, String>),
}

enum SntpOutcome {
    Synced { sample: SntpSample, server: String },
    Failed { reason: String },
}

pub struct NetTasks {
    web_reader: NetTaskSlot<WebReaderOutcome>,
    installer_search: NetTaskSlot<InstallerSearchOutcome>,
    http_jobs: BoundedTaskQueue<(usize, u64), HttpJobOutcome, MAX_CONCURRENT_HTTP_JOBS>,
    config_status: CoalescedTask<(usize, u64), Result<String, String>, MAX_CONFIG_STATUS_WAITERS>,
    sntp: NetTaskSlot<SntpOutcome>,
    sntp_schedule: SntpSchedule,
    sntp_cfg_loaded: bool,
    sntp_cfg: Option<Vec<NtpTarget>>,
}

impl NetTasks {
    pub const fn new() -> Self {
        Self {
            web_reader: NetTaskSlot::new(),
            installer_search: NetTaskSlot::new(),
            http_jobs: BoundedTaskQueue::new(),
            config_status: CoalescedTask::new(),
            sntp: NetTaskSlot::new(),
            sntp_schedule: SntpSchedule::new(),
            sntp_cfg_loaded: false,
            sntp_cfg: None,
        }
    }

    pub fn start_web_fetch(&mut self, shared: &RefCell<UiShared>, url: String) {
        let started_ns = cpu::now_nanos();
        {
            let mut s = shared.borrow_mut();
            write_web_loading_status_into(&mut s.web.status, &url);
            s.web.failure = None;
            s.notify();
        }
        self.web_reader.start(async move {
            let result = web::web_fetch_markdown_async(url, 16_000).await;
            WebReaderOutcome::Fetch { started_ns, result }
        });
    }

    pub fn start_web_search(&mut self, shared: &RefCell<UiShared>, query: String, engine: String) {
        let started_ns = cpu::now_nanos();
        {
            let mut s = shared.borrow_mut();
            write_web_searching_status_into(&mut s.web.status, &query);
            s.web.failure = None;
            s.notify();
        }
        self.web_reader.start(async move {
            let result = web::web_search_async(query, 10, Some(engine)).await;
            WebReaderOutcome::Search { started_ns, result }
        });
    }

    pub fn start_installer_search(&mut self, shared: &RefCell<UiShared>, raw_query: &str) {
        match app_installer::begin_search(raw_query) {
            Ok(Some((search_gen, query))) => {
                shared.borrow_mut().notify();
                self.installer_search.start(async move {
                    let (hits, errors) = app_installer::fetch_packages_async(&query).await;
                    InstallerSearchOutcome {
                        search_gen,
                        query,
                        hits,
                        errors,
                    }
                });
            }
            Ok(None) => {
                self.installer_search.cancel();
                let mut s = shared.borrow_mut();
                s.desktop.show_toast(
                    String::from("App Installer shows its suggestions again"),
                    cpu::now_nanos(),
                );
                s.notify();
            }
            Err(e) => {
                let mut msg = String::with_capacity(40 + e.len());
                write_installer_error_toast_into(&mut msg, &e);
                let mut s = shared.borrow_mut();
                s.desktop.show_toast(msg, cpu::now_nanos());
                s.notify();
            }
        }
    }

    fn prune_disconnected_http_jobs(&mut self) {
        self.http_jobs
            .retain_keys(|&(conn_idx, token)| net::http_conn_waiting(conn_idx, token));
    }

    fn enqueue_config_status(&mut self, conn_idx: usize, restart: bool) {
        let Some(token) = net::http_conn_token(conn_idx) else {
            return;
        };
        let keep = |&(idx, tok): &(usize, u64)| net::http_conn_waiting(idx, tok);
        let result = if restart {
            self.config_status
                .restart_with((conn_idx, token), keep, system_config::status_reply)
        } else {
            self.config_status
                .attach_or_start((conn_idx, token), keep, system_config::status_reply)
        };
        if result.is_err() {
            let body = b"{\"ok\":false,\"error\":\"too many requests run now\"}\n";
            net::finish_http_response_for(
                conn_idx,
                token,
                "503 Service Unavailable",
                "application/json",
                body,
            );
        }
    }

    pub fn spawn_config_status(&mut self, conn_idx: usize) {
        self.enqueue_config_status(conn_idx, false);
    }

    pub fn refresh_config_status(&mut self, conn_idx: usize) {
        self.enqueue_config_status(conn_idx, true);
    }

    pub fn spawn_http_web_search(
        &mut self,
        conn_idx: usize,
        query: String,
        limit: usize,
        engine: Option<String>,
    ) {
        let Some(token) = net::http_conn_token(conn_idx) else {
            return;
        };
        self.prune_disconnected_http_jobs();
        let q_for_reply = query.clone();
        let spawned = self.http_jobs.spawn((conn_idx, token), async move {
            let result = web::web_search_async(query, limit, engine).await;
            HttpJobOutcome::WebSearch {
                query: q_for_reply,
                result,
            }
        });
        if spawned.is_err() {
            net::finish_http_response_for(
                conn_idx,
                token,
                "503 Service Unavailable",
                "application/json",
                b"{\"ok\":false,\"error\":\"too many concurrent network requests\"}\n",
            );
        }
    }

    /// Runs a long request while the desktop goes on. The answer is a JSON text.
    pub fn spawn_http(
        &mut self,
        conn_idx: usize,
        job: impl Future<Output = Result<String, String>> + 'static,
    ) {
        let Some(token) = net::http_conn_token(conn_idx) else {
            return;
        };
        self.prune_disconnected_http_jobs();
        if self
            .http_jobs
            .spawn(
                (conn_idx, token),
                async move { HttpJobOutcome::Json(job.await) },
            )
            .is_err()
        {
            let body = b"{\"ok\":false,\"error\":\"too many requests run now\"}\n";
            net::finish_http_response_for(
                conn_idx,
                token,
                "503 Service Unavailable",
                "application/json",
                body,
            );
        }
    }

    pub fn spawn_http_web_fetch(&mut self, conn_idx: usize, url: String, max_chars: usize) {
        let Some(token) = net::http_conn_token(conn_idx) else {
            return;
        };
        self.prune_disconnected_http_jobs();
        let spawned = self.http_jobs.spawn((conn_idx, token), async move {
            let result = web::web_fetch_markdown_async(url, max_chars).await;
            HttpJobOutcome::WebFetch { result }
        });
        if spawned.is_err() {
            net::finish_http_response_for(
                conn_idx,
                token,
                "503 Service Unavailable",
                "application/json",
                b"{\"ok\":false,\"error\":\"too many concurrent network requests\"}\n",
            );
        }
    }

    pub fn spawn_http_app_search(&mut self, conn_idx: usize, mut raw_query: String) {
        let Some(token) = net::http_conn_token(conn_idx) else {
            return;
        };
        trim_string_in_place(&mut raw_query);
        if raw_query.is_empty() {
            app_installer::answer_search(
                net::HttpClient { conn_idx, token },
                String::new(),
                Vec::new(),
                Vec::new(),
            );
            return;
        }
        if raw_query.len() > 64 {
            let body = "{\"ok\":false,\"error\":\"Search query too long\"}\n";
            net::finish_http_response_for(
                conn_idx,
                token,
                "400 Bad Request",
                "application/json",
                body.as_bytes(),
            );
            return;
        }
        self.prune_disconnected_http_jobs();
        let query = raw_query;
        let spawned = self.http_jobs.spawn((conn_idx, token), async move {
            let (hits, errors) = app_installer::fetch_packages_async(&query).await;
            HttpJobOutcome::AppSearch {
                query,
                hits,
                errors,
            }
        });
        if spawned.is_err() {
            net::finish_http_response_for(
                conn_idx,
                token,
                "503 Service Unavailable",
                "application/json",
                b"{\"ok\":false,\"error\":\"too many concurrent network requests\"}\n",
            );
        }
    }

    /// Advances every active network future once without blocking the desktop loop.
    pub fn poll(&mut self, shared: &RefCell<UiShared>) {
        if let Some((_, outcome)) = self.web_reader.poll() {
            match outcome {
                WebReaderOutcome::Fetch { started_ns, result } => match result {
                    Ok((code, final_url, md)) => {
                        let ms = cpu::now_nanos().saturating_sub(started_ns) / 1_000_000;
                        let mut s = shared.borrow_mut();
                        write_web_loaded_status_into(&mut s.web.status, code, ms);
                        s.web.page_url = final_url;
                        s.web.page_text = md;
                        s.scroll_app_to_top(desktop::AppId::Web);
                        s.notify();
                    }
                    Err(e) => {
                        let mut s = shared.borrow_mut();
                        s.web.failed(&e);
                        s.notify();
                    }
                },
                WebReaderOutcome::Search { started_ns, result } => match result {
                    Ok((res, _)) => {
                        let ms = cpu::now_nanos().saturating_sub(started_ns) / 1_000_000;
                        let mut s = shared.borrow_mut();
                        write_web_search_done_status_into(&mut s.web.status, res.len(), ms);
                        s.web.results = res;
                        s.web.page_text.clear();
                        s.scroll_app_to_top(desktop::AppId::Web);
                        s.notify();
                    }
                    Err(e) => {
                        let mut s = shared.borrow_mut();
                        s.web.failed(&e);
                        s.notify();
                    }
                },
            }
        }

        if let Some((_, out)) = self.installer_search.poll()
            && let Some(res) =
                app_installer::finish_search(out.search_gen, &out.query, out.hits, out.errors)
        {
            let note = match res {
                Ok(hits) => {
                    let mut buf = String::with_capacity(32);
                    write_installer_found_toast_into(&mut buf, hits.len());
                    buf
                }
                Err(e) => String::from(NetFailure::new(&e).text),
            };
            let mut s = shared.borrow_mut();
            s.desktop.show_toast(note, cpu::now_nanos());
            s.notify();
        }

        // Prune disconnected HTTP API clients immediately so their TCP/DNS slots release.
        self.prune_disconnected_http_jobs();
        self.config_status
            .retain_waiters(|&(conn_idx, token)| net::http_conn_waiting(conn_idx, token));

        self.config_status.poll_into(|waiters, result| {
            let body = format_json_result(result);
            for &(conn_idx, token) in waiters {
                net::finish_http_response_for(
                    conn_idx,
                    token,
                    "200 OK",
                    "application/json",
                    body.as_bytes(),
                );
            }
        });

        self.http_jobs
            .poll_each(|(conn_idx, token), outcome| match outcome {
                HttpJobOutcome::Json(result) => {
                    let body = format_json_result(result);
                    net::finish_http_response_for(
                        conn_idx,
                        token,
                        "200 OK",
                        "application/json",
                        body.as_bytes(),
                    );
                }
                HttpJobOutcome::WebSearch { query, result } => {
                    let (status, body) = match result {
                        Ok((results, note)) => {
                            ("200 OK", web::format_results_json(&query, &note, &results))
                        }
                        Err(e) => {
                            let mut buf = String::with_capacity(28 + e.len());
                            write_json_error_strict_into(&mut buf, &e);
                            ("502 Bad Gateway", buf)
                        }
                    };
                    net::finish_http_response_for(
                        conn_idx,
                        token,
                        status,
                        "application/json",
                        body.as_bytes(),
                    );
                }
                HttpJobOutcome::WebFetch { result } => {
                    let (status, body) = match result {
                        Ok((code, final_url, md)) => {
                            let mut buf = String::with_capacity(48 + final_url.len() + md.len());
                            write_web_fetch_json_into(&mut buf, code, &final_url, &md);
                            ("200 OK", buf)
                        }
                        Err(e) => {
                            let mut buf = String::with_capacity(28 + e.len());
                            write_json_error_strict_into(&mut buf, &e);
                            ("502 Bad Gateway", buf)
                        }
                    };
                    net::finish_http_response_for(
                        conn_idx,
                        token,
                        status,
                        "application/json",
                        body.as_bytes(),
                    );
                }
                HttpJobOutcome::AppSearch {
                    query,
                    hits,
                    errors,
                } => {
                    if hits.is_empty() && !errors.is_empty() {
                        let est: usize = errors.iter().map(|e| e.len() + 2).sum();
                        let mut body = String::with_capacity(28 + est);
                        write_json_error_joined_loose_into(&mut body, &errors);
                        net::finish_http_response_for(
                            conn_idx,
                            token,
                            "502 Bad Gateway",
                            "application/json",
                            body.as_bytes(),
                        );
                    } else {
                        app_installer::answer_search(
                            net::HttpClient { conn_idx, token },
                            query,
                            hits,
                            errors,
                        );
                    }
                }
            });
        local_time::follow_hardware_clock();
        self.poll_sntp(shared);
    }

    fn poll_sntp(&mut self, shared: &RefCell<UiShared>) {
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

fn format_json_result(result: Result<String, String>) -> String {
    match result {
        Ok(body) => body,
        Err(why) => {
            let mut buf = String::with_capacity(28 + why.len());
            write_json_error_strict_into(&mut buf, &why);
            buf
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
