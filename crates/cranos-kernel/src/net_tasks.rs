//! Desktop-loop coordinator for non-blocking Web Reader, App Installer search,
//! SNTP network time sync, and HTTP control-API network requests.

use alloc::format;
use alloc::string::String;
use alloc::vec::Vec;
use core::cell::RefCell;

use cranos_runtime::net_tasks::{BoundedTaskQueue, NetTaskSlot};
use cranos_runtime::sntp::{self, NtpTarget, SntpSample, SntpSchedule};
use cranos_runtime::user_message::NetFailure;

use crate::{
    app_installer, cpu, desktop, fat32, kprintln, local_time, net, openai, tools, ui::UiShared,
    ui_kit, web,
};

const MAX_CONCURRENT_HTTP_JOBS: usize = 8;
const SNTP_QUERY_TIMEOUT_MS: u64 = 4_500;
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
    sntp: NetTaskSlot<SntpOutcome>,
    sntp_schedule: SntpSchedule,
    sntp_cfg_loaded: bool,
    sntp_cfg: Option<NtpTarget>,
}

impl NetTasks {
    pub const fn new() -> Self {
        Self {
            web_reader: NetTaskSlot::new(),
            installer_search: NetTaskSlot::new(),
            http_jobs: BoundedTaskQueue::new(),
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
            s.web.status = format!("Loading {url}...");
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
            s.web.status = format!("Searching '{query}'...");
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
                    let (hits, errors) = app_installer::fetch_packages_async(query.clone()).await;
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
                let mut s = shared.borrow_mut();
                s.desktop
                    .show_toast(format!("App Installer cannot search for this: {e}"), cpu::now_nanos());
                s.notify();
            }
        }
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
    pub fn spawn_http(&mut self, conn_idx: usize, job: impl Future<Output = Result<String, String>> + 'static) {
        let Some(token) = net::http_conn_token(conn_idx) else { return };
        if self.http_jobs.spawn((conn_idx, token), async move { HttpJobOutcome::Json(job.await) }).is_err() {
            let body = b"{\"ok\":false,\"error\":\"too many requests run now\"}\n";
            net::finish_http_response_for(conn_idx, token, "503 Service Unavailable", "application/json", body);
        }
    }

    pub fn spawn_http_web_fetch(&mut self, conn_idx: usize, url: String, max_chars: usize) {
        let Some(token) = net::http_conn_token(conn_idx) else {
            return;
        };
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

    pub fn spawn_http_app_search(&mut self, conn_idx: usize, raw_query: String) {
        let Some(token) = net::http_conn_token(conn_idx) else {
            return;
        };
        let trimmed = raw_query.trim();
        if trimmed.is_empty() {
            let body = format!("{}\n", app_installer::http_search_json("", &[], &[]));
            net::finish_http_response_for(
                conn_idx,
                token,
                "200 OK",
                "application/json",
                body.as_bytes(),
            );
            return;
        }
        if trimmed.len() > 64 {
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
        let query = String::from(trimmed);
        let spawned = self.http_jobs.spawn((conn_idx, token), async move {
            let (hits, errors) = app_installer::fetch_packages_async(query.clone()).await;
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
                        s.web.status = match code {
                            200..300 => format!("Loaded in {ms} ms"),
                            _ => format!("The site answered with the error {code}"),
                        };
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
                        s.web.status = format!("{} in {ms} ms", ui_kit::counted(res.len(), "result", "results"));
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
                Ok(hits) => format!("Found {}", ui_kit::counted(hits.len(), "package", "packages")),
                Err(e) => String::from(NetFailure::new(&e).text),
            };
            let mut s = shared.borrow_mut();
            s.desktop.show_toast(note, cpu::now_nanos());
            s.notify();
        }

        // Prune disconnected HTTP API clients immediately so their TCP/DNS slots release.
        self.http_jobs
            .retain_keys(|&(conn_idx, token)| net::http_conn_waiting(conn_idx, token));

        for ((conn_idx, token), outcome) in self.http_jobs.poll_all() {
            match outcome {
                HttpJobOutcome::Json(result) => {
                    let body = result.unwrap_or_else(|why| format!("{{\"ok\":false,\"error\":{why:?}}}\n"));
                    net::finish_http_response_for(conn_idx, token, "200 OK", "application/json", body.as_bytes());
                }
                HttpJobOutcome::WebSearch { query, result } => {
                    let (status, body) = match result {
                        Ok((results, note)) => {
                            ("200 OK", web::format_results_json(&query, &note, &results))
                        }
                        Err(e) => (
                            "502 Bad Gateway",
                            format!(
                                "{{\"ok\":false,\"error\":\"{}\"}}\n",
                                openai::json_escape_strict(&e)
                            ),
                        ),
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
                        Ok((code, final_url, md)) => (
                            "200 OK",
                            format!(
                                "{{\"ok\":true,\"status\":{},\"url\":\"{}\",\"content\":\"{}\"}}\n",
                                code,
                                openai::json_escape_strict(&final_url),
                                openai::json_escape_strict(&md),
                            ),
                        ),
                        Err(e) => (
                            "502 Bad Gateway",
                            format!(
                                "{{\"ok\":false,\"error\":\"{}\"}}\n",
                                openai::json_escape_strict(&e)
                            ),
                        ),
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
                        let msg = errors.join("; ");
                        let body = format!(
                            "{{\"ok\":false,\"error\":\"{}\"}}\n",
                            tools::json_escape(&msg)
                        );
                        net::finish_http_response_for(
                            conn_idx,
                            token,
                            "502 Bad Gateway",
                            "application/json",
                            body.as_bytes(),
                        );
                    } else {
                        let body = format!(
                            "{}\n",
                            app_installer::http_search_json(&query, &hits, &errors)
                        );
                        net::finish_http_response_for(
                            conn_idx,
                            token,
                            "200 OK",
                            "application/json",
                            body.as_bytes(),
                        );
                    }
                }
            }
        }
        self.poll_sntp(shared);
    }

    fn poll_sntp(&mut self, shared: &RefCell<UiShared>) {
        if let Some((_, outcome)) = self.sntp.poll() {
            let now = cpu::now_nanos();
            match outcome {
                SntpOutcome::Synced { sample, server } => {
                    let prev_rtc = local_time::rtc_unix_now();
                    let synced_unix = sample.unix_secs();
                    local_time::apply_network_sample(sample, server.clone());
                    let clk = local_time::clock_text();
                    {
                        let mut s = shared.borrow_mut();
                        if s.desktop.clock_text != clk {
                            s.desktop.clock_text = clk;
                            s.notify();
                        }
                    }
                    self.sntp_schedule.mark_succeeded(now);
                    kprintln!(
                        "[time] SNTP synced via {} (stratum {}, rtt {}ms, unix={}, rtc={:?})",
                        server,
                        sample.stratum,
                        sample.delay_ns / 1_000_000,
                        synced_unix,
                        prev_rtc
                    );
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
                    Some(Ok(target)) => self.sntp_cfg = Some(target),
                    Some(Err(err)) => {
                        kprintln!(
                            "[time] invalid ntp= in {} ({}); network time disabled",
                            NET_CFG_ESP_PATH,
                            err
                        );
                        self.sntp_cfg = Some(NtpTarget::Disabled);
                    }
                }
            }
        }
        let disabled = matches!(self.sntp_cfg, Some(NtpTarget::Disabled));
        let now = cpu::now_nanos();
        let iface_rev = net::interfaces_revision();
        if self
            .sntp_schedule
            .should_start(now, online, airgap, disabled, iface_rev)
        {
            self.sntp_schedule.mark_started(iface_rev);
            let cfg = self.sntp_cfg.clone();
            let dhcp_ntp = net::dhcp_ntp_server();
            self.sntp.start(run_sntp_sync_async(cfg, dhcp_ntp));
        }
    }
}

fn format_ntp_endpoint(ip: [u8; 4], port: u16) -> String {
    if port == sntp::DEFAULT_PORT {
        format!("{}.{}.{}.{}", ip[0], ip[1], ip[2], ip[3])
    } else {
        format!("{}.{}.{}.{}:{port}", ip[0], ip[1], ip[2], ip[3])
    }
}

fn format_ntp_host(host: &str, port: u16) -> String {
    if port == sntp::DEFAULT_PORT {
        String::from(host)
    } else {
        format!("{host}:{port}")
    }
}

async fn run_sntp_sync_async(cfg: Option<NtpTarget>, dhcp_ntp: Option<[u8; 4]>) -> SntpOutcome {
    match cfg {
        Some(NtpTarget::Disabled) => SntpOutcome::Failed {
            reason: String::from("disabled"),
        },
        Some(NtpTarget::Ip(ip, port)) => {
            match net::sntp_query_async(ip, port, SNTP_QUERY_TIMEOUT_MS).await {
                Ok(sample) => SntpOutcome::Synced {
                    sample,
                    server: format_ntp_endpoint(ip, port),
                },
                Err(err) => SntpOutcome::Failed {
                    reason: String::from(err),
                },
            }
        }
        Some(NtpTarget::Host(host, port)) => match net::dns_resolve_async(&host).await {
            Ok(ip) => match net::sntp_query_async(ip, port, SNTP_QUERY_TIMEOUT_MS).await {
                Ok(sample) => SntpOutcome::Synced {
                    sample,
                    server: format_ntp_host(&host, port),
                },
                Err(err) => SntpOutcome::Failed {
                    reason: String::from(err),
                },
            },
            Err(err) => SntpOutcome::Failed {
                reason: String::from(err),
            },
        },
        None => {
            let mut last_err = "no SNTP server reachable";
            if let Some(ip) = dhcp_ntp {
                match net::sntp_query_async(ip, sntp::DEFAULT_PORT, SNTP_QUERY_TIMEOUT_MS).await {
                    Ok(sample) => {
                        return SntpOutcome::Synced {
                            sample,
                            server: format_ntp_endpoint(ip, sntp::DEFAULT_PORT),
                        };
                    }
                    Err(err) => last_err = err,
                }
            }
            for host in sntp::DEFAULT_SERVERS {
                if net::is_airgap() {
                    return SntpOutcome::Failed {
                        reason: String::from("airgap mode active"),
                    };
                }
                match net::dns_resolve_async(host).await {
                    Ok(ip) => {
                        match net::sntp_query_async(ip, sntp::DEFAULT_PORT, SNTP_QUERY_TIMEOUT_MS)
                            .await
                        {
                            Ok(sample) => {
                                return SntpOutcome::Synced {
                                    sample,
                                    server: String::from(host),
                                };
                            }
                            Err(err) => last_err = err,
                        }
                    }
                    Err(err) => {
                        last_err = err;
                        if matches!(
                            err,
                            "DNS query timed out"
                                | "no Ethernet NIC ready"
                                | "no IP/DNS configured (run DHCP first)"
                                | "ARP resolve for DNS failed"
                        ) {
                            break;
                        }
                    }
                }
            }
            SntpOutcome::Failed {
                reason: String::from(last_err),
            }
        }
    }
}
