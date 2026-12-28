//! System health, diagnostics, KVM, logs, tools, scripts, filesystem, and GPU/boot endpoints.

use super::api_server::{PendingHttpAction, RemoteEnd};
use super::listener::ApiConnState;
use super::stack::{NetStack, WATCHDOG_LEFT_S, is_airgap};
use super::telemetry::{
    MODEL_LOADING_ACTIVE, write_inference_json_into, write_milestones_json_into,
    zero_block_boot_json,
};
use crate::cpu;
use crate::fb;
use crate::mem;
use crate::power;
use alloc::borrow::Cow;
use alloc::string::String;
use alloc::vec::Vec;
use core::fmt::Write as _;
use core::sync::atomic::Ordering;
use cranos_net::http::{
    HttpRequestContext, append_http_response_head, dev_http_status, extract_json_object_field,
    query_param, query_param_cow, write_json_escaped,
};
use cranos_net::wire::{write_ipv4, write_mac};
use cranos_runtime::http_wire::StackStr;
use cranos_runtime::kernel_net_process_hotpath::{
    extract_json_uint_ref, write_dir_list_entry_into, write_dir_list_header_into,
    write_disk_raw_headers_into, write_fs_range_headers_into,
};
use cranos_runtime::kernel_pass3_net_snap_nvexec_ext4_hotpath::parse_net_opt_bool_field;
use cranos_runtime::openai_sse::push_u64_dec;
use cranos_runtime::session_end::Goal;

impl NetStack {
    pub(super) fn try_dispatch_system(
        &mut self,
        conn_idx: usize,
        ctx: HttpRequestContext<'_>,
    ) -> bool {
        let HttpRequestContext {
            method,
            path,
            path_base,
            hdr_part: _,
            body_part,
        } = ctx;

        if method == "GET" && (path_base == "/health" || path_base == "/") {
            let pwr = power::snapshot();
            let mst = mem::stats();
            let (nic_name, up, mbps, ip, mac) = match self.engine.router.primary_interface() {
                Some(iface) => {
                    let drv = self
                        .engine
                        .iface_by_id(iface.id)
                        .map_or("none", |k| k.hw.driver_name());
                    (drv, iface.link_up, iface.speed_mbps, iface.ip(), iface.mac)
                }
                None => ("none", false, 0, [0; 4], [0; 6]),
            };
            let (sw, sh) = fb::screen_dims();
            let esp_info = crate::fat32::summary_line();
            let ntfs_info = crate::ntfs::summary_line();
            let exfat_info = crate::exfat::summary_line();
            let ventoy_info = crate::iso9660::ventoy_status();
            let fan_cpu_pct = pwr.fan_duty.map_or(0, |d| (d as u32 * 100) / 255);
            let fan_gpu_pct = pwr.gpu_fan_duty.map_or(0, |d| (d as u32 * 100) / 255);
            let loading = MODEL_LOADING_ACTIVE.load(Ordering::Acquire);
            let mut body = core::mem::take(&mut self.api_body_scratch);
            body.clear();
            body.reserve(1536 + self.engine.router.interfaces().len() * 256);
            let _ = write!(
                body,
                "{{\"status\":\"ok\",\"os\":\"{}\",\"nic\":\"{}\",\"link_up\":{},\"speed_mbps\":{},\"ip\":\"",
                crate::RELEASE,
                nic_name,
                up,
                mbps,
            );
            let _ = write_ipv4(&mut body, ip);
            body.push_str("\",\"mac\":\"");
            let _ = write_mac(&mut body, mac);
            body.push_str("\",\"interfaces\":");
            self.write_interfaces_json_into(&mut body);
            let _ = write!(
                body,
                ",\"cpu_c\":{},\"gpu_c\":{},\"cpu_mhz\":{},\"cpu_w\":",
                pwr.temp_c.unwrap_or(0),
                pwr.gpu_temp_c.unwrap_or(0),
                pwr.pstate_mhz,
            );
            match pwr.cpu_w {
                Some(watts) => {
                    let _ = write!(body, "{watts}");
                }
                None => body.push_str("null"),
            }
            if let Some(c) = crate::nvgpu::sensor_c() {
                let _ = write!(body, ",\"gpu_sensor_c\":{c:.1}");
            }
            let (share, rests_ms) = crate::power::model_pace();
            let _ = write!(
                body,
                ",\"model_share_percent\":{share},\"model_rests_ms\":{rests_ms}"
            );
            let _ = write!(
                body,
                ",\"pstate\":{},\"boost\":{},\"thermal_tier\":{},\"fan_cpu_pct\":{},\"fan_gpu_pct\":{},\"supply\":",
                pwr.pstate,
                pwr.boost_enabled,
                power::thermal_tier(),
                fan_cpu_pct,
                fan_gpu_pct,
            );
            match crate::battery::supply() {
                Some(s) => body.push_str(&cranos_runtime::battery::json(s)),
                None => body.push_str("null"),
            }
            let _ = write!(
                body,
                ",\"ram_mib\":{},\"screen\":\"{}x{}\",\"vnc_port\":{},\"model\":\"",
                mst.total_bytes / (1024 * 1024),
                sw,
                sh,
                self.vnc_port(),
            );
            let _ = write_json_escaped(&mut body, &self.active_model_name);
            let _ = write!(body, "\",\"loading\":{},\"inference\":", loading);
            write_inference_json_into(&mut body, self.inference);
            body.push_str(",\"milestones\":");
            write_milestones_json_into(&mut body, self.pending_api_prompt.is_some());
            let _ = write!(
                body,
                ",\"clock\":{},\"gpu\":{},\"gpu_llm\":{},\"sata_disks\":{},\"usb_disks\":{},\"exfat_vols\":{},\"iso_vols\":{},\"zim_archives\":{},\"esp\":\"",
                cpu::clock_json(),
                crate::nvgpu::is_ready(),
                crate::nvgpu_llm::is_active(),
                crate::ahci::disk_count(),
                crate::xhci::attached_count(),
                crate::exfat::volume_count(),
                crate::iso9660::volume_count(),
                crate::zim::archive_count(),
            );
            let _ = write_json_escaped(&mut body, &esp_info);
            body.push_str("\",\"ntfs\":\"");
            let _ = write_json_escaped(&mut body, &ntfs_info);
            body.push_str("\",\"exfat\":\"");
            let _ = write_json_escaped(&mut body, &exfat_info);
            body.push_str("\",\"ventoy\":\"");
            let _ = write_json_escaped(&mut body, &ventoy_info);
            let _ = writeln!(
                body,
                "\",\"sandbox\":{},\"auth_required\":{},\"airgap\":{},\"uptime_s\":{},\"watchdog_left_s\":{},\"api_served\":{},\"tcp_rx\":{{\"syn_retries\":{},\"late_syns\":{},\"overlaps\":{},\"gaps\":{},\"full\":{}}},\"memory_check\":{}}}",
                crate::sandbox::is_ready(),
                !self.auth_token.is_empty(),
                is_airgap(),
                cpu::now_nanos() / 1_000_000_000,
                WATCHDOG_LEFT_S.load(Ordering::Acquire),
                self.api_requests_served,
                self.receive.syn_retries,
                self.receive.late_syns,
                self.receive.overlaps,
                self.receive.gaps,
                self.receive.full,
                crate::memory_check::report().json()
            );
            self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
        } else if method == "GET" && (path_base == "/kvm" || path_base == "/ui") {
            self.send_api_http_response(
                conn_idx,
                "200 OK",
                "text/html; charset=utf-8",
                crate::kvm::kvm_html_page(),
            );
        } else if method == "GET" && path_base == "/screen.bmp" {
            let scale = crate::kvm::parse_scale_param(path);
            if let Some(bmp) = fb::encode_screen_bmp(scale) {
                self.send_api_http_bytes(conn_idx, "200 OK", "image/bmp", &bmp);
            } else {
                self.send_api_http_response(
                    conn_idx,
                    "503 Service Unavailable",
                    "text/plain",
                    "framebuffer unavailable\n",
                );
            }
        } else if method == "GET" && path_base == "/logs" {
            let logs = crate::serial::recent_logs(49152);
            self.send_api_http_response(conn_idx, "200 OK", "text/plain; charset=utf-8", &logs);
        } else if method == "GET" && path_base == "/tools" {
            let tools_json = if query_param(path, "scope").as_deref() == Some("core") {
                crate::tools::build_core_tools_declare_json()
            } else {
                crate::tools::build_tools_declare_json()
            };
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &tools_json);
        } else if method == "POST" && path_base == "/tool" {
            let name = crate::tools::extract_json_str(body_part, "name")
                .or_else(|| crate::tools::extract_json_str(body_part, "tool"))
                .unwrap_or_default();
            if name.trim().is_empty() {
                self.send_api_http_response(
                    conn_idx,
                    "400 Bad Request",
                    "application/json",
                    "{\"ok\":false,\"error\":\"missing tool 'name'\"}\n",
                );
                return true;
            }
            let payload = extract_json_object_field(body_part, "args")
                .unwrap_or_else(|| String::from(body_part));
            let as_llm = parse_net_opt_bool_field(body_part, "as_llm", false);
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions.push(PendingHttpAction::Tool {
                conn_idx,
                name,
                payload,
                as_llm,
            });
        } else if method == "POST" && path_base == "/script" {
            let trimmed = body_part.trim();
            let (code, arg) = if trimmed.starts_with('{') {
                let c = crate::tools::extract_json_str(trimmed, "code").unwrap_or_default();
                let a = crate::tools::extract_json_str(trimmed, "arg");
                (c, a)
            } else {
                (String::from(body_part), query_param(path, "arg"))
            };
            if code.trim().is_empty() {
                self.send_api_http_response(
                    conn_idx,
                    "400 Bad Request",
                    "application/json",
                    "{\"ok\":false,\"error\":\"missing CranScript 'code'\"}\n",
                );
                return true;
            }
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions.push(PendingHttpAction::Script {
                conn_idx,
                code,
                arg,
            });
        } else if method == "POST" && path_base == "/sandbox" {
            let trimmed = body_part.trim();
            let (code, a0, a1, a2, a3, timeout_ms) = if trimmed.starts_with('{') {
                let c = crate::tools::extract_json_str(trimmed, "code")
                    .or_else(|| crate::tools::extract_json_str(trimmed, "asm"))
                    .unwrap_or_default();
                let a0 = crate::tools::extract_json_u64(trimmed, "a0").unwrap_or(0);
                let a1 = crate::tools::extract_json_u64(trimmed, "a1").unwrap_or(0);
                let a2 = crate::tools::extract_json_u64(trimmed, "a2").unwrap_or(0);
                let a3 = crate::tools::extract_json_u64(trimmed, "a3").unwrap_or(0);
                let timeout_ms = crate::tools::extract_json_u64(trimmed, "timeout_ms")
                    .unwrap_or(crate::sandbox::DEFAULT_TIMEOUT_MS);
                (c, a0, a1, a2, a3, timeout_ms)
            } else {
                (
                    String::from(body_part),
                    0,
                    0,
                    0,
                    0,
                    crate::sandbox::DEFAULT_TIMEOUT_MS,
                )
            };
            if code.trim().is_empty() {
                self.send_api_http_response(
                    conn_idx,
                    "400 Bad Request",
                    "application/json",
                    "{\"ok\":false,\"error\":\"missing x86_64 assembly or hex 'code'\"}\n",
                );
                return true;
            }
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions.push(PendingHttpAction::Sandbox {
                conn_idx,
                code,
                a0,
                a1,
                a2,
                a3,
                timeout_ms,
            });
        } else if method == "GET" && path_base == "/triage" {
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions
                .push(PendingHttpAction::Triage { conn_idx });
        } else if method == "GET" && path_base == "/bundle.json" {
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions
                .push(PendingHttpAction::Bundle { conn_idx });
        } else if method == "GET" && path_base == "/diagnostics/flight-recorder/status" {
            let body = crate::flight_recorder::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/diagnostics/flight-recorder/selftest" {
            match crate::flight_recorder::selftest_json() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "GET" && path_base == "/diagnostics/profiler/status" {
            let body = crate::perf_profiler_policy::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/diagnostics/profiler/selftest" {
            match crate::perf_profiler_policy::selftest_json() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "GET" && path_base == "/capture.pcap" {
            let ms = query_param(path, "ms")
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(2000)
                .clamp(100, 5000);
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions.push(PendingHttpAction::Pcap {
                conn_idx,
                duration_ms: ms,
            });
        } else if method == "GET" && path_base == "/boot/entries" {
            let body = crate::forensics::uefi_boot_entries_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/boot/trace" {
            let body = crate::boot_trace::trace_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/boot/budget" {
            let profile = query_param_cow(path, "profile");
            let persist = query_param_cow(path, "persist")
                .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
            match crate::boot_budget::budget_json(profile.as_deref(), persist) {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(error) => {
                    self.send_api_serde_err(conn_idx, "400 Bad Request", false, &error, false)
                }
            }
        } else if method == "POST" && path_base == "/boot/budget/compare" {
            let profile = query_param_cow(path, "profile");
            let pct = query_param_cow(path, "max_regression_pct");
            let us = query_param_cow(path, "max_regression_us");
            match crate::boot_budget::compare_json(
                body_part,
                profile.as_deref(),
                pct.as_deref(),
                us.as_deref(),
            ) {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(error) => {
                    self.send_api_serde_err(conn_idx, "400 Bad Request", false, &error, false)
                }
            }
        } else if matches!(
            (method, path_base),
            (
                "POST",
                "/build/toolchain/verify" | "/build/toolchain/cancel"
            ) | ("GET", "/build/toolchain/status")
        ) {
            let result = if path_base == "/build/toolchain/verify" {
                crate::toolchain::start(body_part)
            } else {
                let id = query_param_cow(path, "id")
                    .and_then(|s| s.parse().ok())
                    .unwrap_or(0);
                crate::toolchain::status(id, method == "POST")
            };
            match result {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(error) => self.send_api_serde_err(
                    conn_idx,
                    "422 Unprocessable Entity",
                    false,
                    error,
                    false,
                ),
            }
        } else if method == "GET" && path_base == "/build/status" {
            let body = crate::build_service::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/build/graph/status" {
            let body = crate::build_graph::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/build/graph/selftest" {
            match crate::build_graph::selftest_json() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "GET" && path_base == "/build/backends/capabilities" {
            let body = crate::build_service::backend_capabilities_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/build/llvm_lld_shader/verify" {
            match crate::build_service::run_llvm_lld_shader_provenance_verify_json(body_part) {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "POST" && path_base == "/build/stage3/verify" {
            match crate::build_service::run_stage3_frozen_verify_json(body_part) {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "POST"
            && matches!(
                path_base,
                "/build/cargo_pipeline/probe" | "/api/build/cargo_pipeline_probe"
            )
        {
            match crate::build_service::run_native_cargo_pipeline_probe_json() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "GET" && path_base == "/build/bootstrap/status" {
            let body = crate::toolchain_bootstrap::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/build/ddc/status" {
            let body = crate::ddc_bootstrap::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/build/ddc/selftest" {
            let body = crate::ddc_bootstrap::selftest_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if matches!(
            (method, path_base),
            (
                "POST",
                "/build/bootstrap/verify"
                    | "/build/bootstrap/promote"
                    | "/build/bootstrap/rollback"
            )
        ) {
            let result = match path_base {
                "/build/bootstrap/verify" => crate::toolchain_bootstrap::verify_json(body_part),
                "/build/bootstrap/promote" => crate::toolchain_bootstrap::promote_json(body_part),
                _ => crate::toolchain_bootstrap::rollback_json(body_part),
            };
            match result {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
                }
                Err((code, body)) => {
                    self.send_api_http_response(
                        conn_idx,
                        dev_http_status(code),
                        "application/json",
                        &body,
                    );
                }
            }
        } else if method == "GET" && path_base == "/models" {
            let rescan = query_param(path, "rescan")
                .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions
                .push(PendingHttpAction::ListModels { conn_idx, rescan });
        } else if method == "GET" && path_base == "/boot/zero_block" {
            let body = zero_block_boot_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/models/load" {
            let selector = query_param(path, "index")
                .or_else(|| query_param(path, "name"))
                .or_else(|| crate::tools::extract_json_str(body_part, "index"))
                .or_else(|| crate::tools::extract_json_str(body_part, "name"))
                .unwrap_or_else(|| String::from("0"));
            let backend = query_param(path, "backend")
                .or_else(|| crate::tools::extract_json_str(body_part, "backend"));
            let fallback = query_param(path, "fallback")
                .or_else(|| crate::tools::extract_json_str(body_part, "fallback"));
            let open_chat = query_param_cow(path, "open_chat")
                .is_some_and(|v| matches!(v.as_ref(), "1" | "true" | "on"))
                || crate::tools::extract_json_bool(body_part, "open_chat").unwrap_or(false);
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions
                .push(PendingHttpAction::LoadModel {
                    conn_idx,
                    selector,
                    backend,
                    fallback,
                    open_chat,
                });
        } else if method == "POST" && path_base == "/models/cancel" {
            let loading = MODEL_LOADING_ACTIVE.load(Ordering::Acquire);
            if loading {
                crate::input::request_live_cancel();
            }
            let mut body = core::mem::take(&mut self.api_body_scratch);
            body.clear();
            let _ = writeln!(
                body,
                "{{\"ok\":true,\"cancel_requested\":{loading},\"loading\":{loading}}}"
            );
            self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
        } else if method == "POST" && path_base == "/models/unload" {
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions
                .push(PendingHttpAction::UnloadModel { conn_idx });
        } else if method == "GET" && path_base == "/llm/policy/status" {
            let body = crate::llm_runtime_policy::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/llm/policy/selftest" {
            match crate::llm_runtime_policy::selftest_json() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "GET" && path_base == "/llm/sandbox/policy" {
            let body = crate::llm_agent_sandbox::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/llm/sandbox/selftest" {
            let body = crate::llm_agent_sandbox::selftest_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/fs" {
            let Some(fpath) = query_param_cow(path, "path") else {
                self.send_api_http_response(
                    conn_idx,
                    "400 Bad Request",
                    "application/json",
                    "{\"error\":\"missing ?path=...\"}\n",
                );
                return true;
            };
            let offset = query_param_cow(path, "offset")
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(0);
            let len = query_param_cow(path, "len")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(262_144)
                .clamp(1, 2 * 1024 * 1024);
            let res: Result<(Vec<u8>, u64), &'static str> = if fpath.starts_with("/ram/") {
                match crate::cranscript::ram_read(&fpath) {
                    Some(text) => {
                        let b = text.as_bytes();
                        let tot = b.len() as u64;
                        let st = (offset as usize).min(b.len());
                        let en = st.saturating_add(len).min(b.len());
                        Ok((b[st..en].to_vec(), tot))
                    }
                    None => Err("file not found in /ram"),
                }
            } else if fpath.starts_with("/esp/") {
                if crate::wifi::is_restricted_secret_path(&fpath) {
                    self.send_api_http_response(
                        conn_idx,
                        "403 Forbidden",
                        "application/json",
                        "{\"error\":\"access denied: reserved credential file\"}\n",
                    );
                    return true;
                }
                crate::fat32::read_file(&fpath, 4 * 1024 * 1024).map(|b| {
                    let tot = b.len() as u64;
                    let st = (offset as usize).min(b.len());
                    let en = st.saturating_add(len).min(b.len());
                    (b[st..en].to_vec(), tot)
                })
            } else if fpath.starts_with("/ntfs") || fpath.starts_with("ntfs") {
                crate::ntfs::read_file_range(&fpath, offset, len)
            } else {
                crate::ext4::read_file_range(&fpath, offset, len)
            };
            match res {
                Ok((data, total)) => {
                    let mut extra = StackStr::<96>::new();
                    write_fs_range_headers_into(&mut extra, total, offset);
                    self.send_api_http_bytes_extra(
                        conn_idx,
                        "200 OK",
                        "application/octet-stream",
                        extra.as_str(),
                        &data,
                    );
                }
                Err(e) => self.send_api_json_err(conn_idx, "404 Not Found", e),
            }
        } else if method == "GET" && path_base == "/disk/raw" {
            let disk = query_param_cow(path, "disk")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(0);
            let lba = query_param_cow(path, "lba")
                .and_then(|s| s.parse::<u64>().ok())
                .unwrap_or(0);
            let count = query_param_cow(path, "count")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(64)
                .clamp(1, 4096);
            match crate::block::read_raw_sectors(disk, lba, count) {
                Ok(data) => {
                    let mut extra = StackStr::<96>::new();
                    if let Some(info) = crate::block::disk_info(disk) {
                        write_disk_raw_headers_into(
                            &mut extra,
                            info.total_sectors,
                            u32::try_from(info.sector_size).unwrap_or(u32::MAX),
                        );
                    }
                    self.send_api_http_bytes_extra(
                        conn_idx,
                        "200 OK",
                        "application/octet-stream",
                        extra.as_str(),
                        &data,
                    );
                }
                Err(e) => self.send_api_json_err(conn_idx, "400 Bad Request", e),
            }
        } else if method == "GET" && path_base == "/ntfs/list" {
            let p = query_param_cow(path, "path").unwrap_or(Cow::Borrowed("/ntfs"));
            match crate::ntfs::list_dir(&p) {
                Ok(items) => {
                    let mut body = core::mem::take(&mut self.api_body_scratch);
                    body.clear();
                    body.reserve(64 + p.len() + items.len() * 64);
                    write_dir_list_header_into(&mut body, &p);
                    for (i, e) in items.iter().enumerate() {
                        write_dir_list_entry_into(&mut body, i, &e.name, e.is_dir, e.size);
                    }
                    body.push_str("]}\n");
                    self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
                }
                Err(e) => self.send_api_json_err(conn_idx, "404 Not Found", e),
            }
        } else if method == "GET" && path_base == "/esp/list" {
            let p = query_param_cow(path, "path").unwrap_or(Cow::Borrowed("/"));
            match crate::fat32::list_dir(&p) {
                Ok(items) => {
                    let mut body = core::mem::take(&mut self.api_body_scratch);
                    body.clear();
                    body.reserve(64 + p.len() + items.len() * 64);
                    write_dir_list_header_into(&mut body, &p);
                    let mut emitted = 0usize;
                    for (name, is_dir, size) in items.iter() {
                        if crate::wifi::is_restricted_secret_path(name) {
                            continue;
                        }
                        write_dir_list_entry_into(
                            &mut body,
                            emitted,
                            name,
                            *is_dir,
                            u64::from(*size),
                        );
                        emitted += 1;
                    }
                    body.push_str("]}\n");
                    self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
                }
                Err(e) => self.send_api_json_err(conn_idx, "404 Not Found", e),
            }
        } else if method == "GET" && path_base == "/esp/read" {
            let Some(p) = query_param_cow(path, "path") else {
                self.send_api_http_response(
                    conn_idx,
                    "400 Bad Request",
                    "application/json",
                    "{\"error\":\"missing ?path=...\"}\n",
                );
                return true;
            };
            if crate::wifi::is_restricted_secret_path(&p) {
                self.send_api_http_response(
                    conn_idx,
                    "403 Forbidden",
                    "application/json",
                    "{\"error\":\"access denied: reserved credential file\"}\n",
                );
                return true;
            }
            match crate::fat32::read_file(&p, 512 * 1024) {
                Ok(data) => {
                    self.send_api_http_bytes(conn_idx, "200 OK", "application/octet-stream", &data);
                }
                Err(e) => self.send_api_json_err(conn_idx, "404 Not Found", e),
            }
        } else if method == "POST" && path_base == "/esp/write" {
            let confirm = crate::tools::extract_json_bool(body_part, "confirm").unwrap_or(false);
            if !confirm {
                self.send_api_http_response(
                    conn_idx,
                    "400 Bad Request",
                    "application/json",
                    "{\"ok\":false,\"error\":\"ESP write requires confirm:true\"}\n",
                );
                return true;
            }
            let p = crate::tools::extract_json_str(body_part, "path").unwrap_or_default();
            if crate::wifi::is_restricted_secret_write_path(&p) {
                self.send_api_http_response(
                    conn_idx,
                    "403 Forbidden",
                    "application/json",
                    "{\"ok\":false,\"error\":\"access denied: reserved credential file\"}\n",
                );
                return true;
            }
            let content = crate::tools::extract_json_str(body_part, "content").unwrap_or_default();
            // The answer leaves after the file is on the disk. See `waits_for_change`.
            match crate::fat32::save(&p, content.as_bytes()) {
                Ok(()) => {
                    let mut body = core::mem::take(&mut self.api_body_scratch);
                    body.clear();
                    body.push_str("{\"ok\":true,\"message\":\"wrote ");
                    push_u64_dec(&mut body, content.len() as u64);
                    body.push_str(" bytes to '");
                    let _ = write_json_escaped(&mut body, &p);
                    body.push_str("' with readback verified\"}\n");
                    self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
                }
                Err(e) => self.send_api_json_ok_err(conn_idx, "400 Bad Request", e),
            }
        } else if method == "GET" && path_base == "/api/net" {
            let mut body = core::mem::take(&mut self.api_body_scratch);
            body.clear();
            self.write_api_net_json_into(&mut body);
            self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
        } else if method == "GET" && path_base == "/net/routes/policy" {
            let body = crate::net_route_policy::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/net/routes/policy/selftest" {
            let body = crate::net_route_policy::selftest_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/net/firewall/policy" {
            let body = crate::container_net_firewall::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/net/firewall/selftest" {
            let body = crate::container_net_firewall::selftest_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/net/discovery/policy" {
            let body = crate::lan_discovery_policy::policy_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/net/discovery/selftest" {
            let (ok, body) = crate::lan_discovery_policy::selftest_json();
            let code = if ok {
                "200 OK"
            } else {
                "500 Internal Server Error"
            };
            self.send_api_http_response(conn_idx, code, "application/json", &body);
        } else if method == "GET" && path_base == "/bluetooth/policy/status" {
            let body = crate::bluetooth_device_policy::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/bluetooth/policy/selftest" {
            match crate::bluetooth_device_policy::selftest_json() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(body) => self.send_api_http_response(
                    conn_idx,
                    "422 Unprocessable Entity",
                    "application/json",
                    &body,
                ),
            }
        } else if method == "GET" && path_base == "/wifi/status" {
            let status = crate::wifi::status_json();
            self.send_api_json_line(conn_idx, "200 OK", &status);
        } else if method == "POST" && path_base == "/wifi/scan" {
            match crate::wifi::request_scan() {
                Ok(()) => {
                    let wifi = crate::wifi::status_json();
                    let mut body = core::mem::take(&mut self.api_body_scratch);
                    body.clear();
                    body.reserve(wifi.len() + 20);
                    let _ = writeln!(body, "{{\"ok\":true,\"wifi\":{wifi}}}");
                    self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
                }
                Err(e) => self.send_api_json_ok_err(conn_idx, "503 Service Unavailable", &e),
            }
        } else if method == "POST" && path_base == "/wifi/connect" {
            let ssid = crate::tools::extract_json_str(body_part, "ssid").unwrap_or_default();
            let saved = crate::tools::extract_json_bool(body_part, "saved").unwrap_or(false);
            let open = crate::tools::extract_json_bool(body_part, "open").unwrap_or(false);
            let save = crate::tools::extract_json_bool(body_part, "save").unwrap_or(false);
            let auto_connect =
                crate::tools::extract_json_bool(body_part, "auto_connect").unwrap_or(false);
            let op = if saved {
                crate::wifi::connect_saved(&ssid)
            } else if open {
                crate::wifi::connect_open(&ssid, save, auto_connect)
            } else if let Some(passphrase) = crate::tools::extract_json_str(body_part, "passphrase")
            {
                crate::wifi::connect_wpa2(&ssid, &passphrase, save, auto_connect)
            } else {
                Err(String::from("specify passphrase, open:true, or saved:true"))
            };
            match op {
                Ok(()) => {
                    let wifi = crate::wifi::status_json();
                    let mut body = core::mem::take(&mut self.api_body_scratch);
                    body.clear();
                    body.reserve(wifi.len() + 20);
                    let _ = writeln!(body, "{{\"ok\":true,\"wifi\":{wifi}}}");
                    self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
                }
                Err(e) => self.send_api_json_ok_err(conn_idx, "400 Bad Request", &e),
            }
        } else if method == "POST" && path_base == "/wifi/disconnect" {
            match crate::wifi::disconnect() {
                Ok(()) => {
                    let wifi = crate::wifi::status_json();
                    let mut body = core::mem::take(&mut self.api_body_scratch);
                    body.clear();
                    body.reserve(wifi.len() + 20);
                    let _ = writeln!(body, "{{\"ok\":true,\"wifi\":{wifi}}}");
                    self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
                }
                Err(e) => self.send_api_json_ok_err(conn_idx, "503 Service Unavailable", &e),
            }
        } else if method == "POST" && path_base == "/wifi/forget" {
            let ssid = crate::tools::extract_json_str(body_part, "ssid").unwrap_or_default();
            match crate::wifi::forget_profile(&ssid) {
                Ok(removed) => {
                    let wifi = crate::wifi::status_json();
                    let mut body = core::mem::take(&mut self.api_body_scratch);
                    body.clear();
                    body.reserve(wifi.len() + 36);
                    let _ = writeln!(
                        body,
                        "{{\"ok\":true,\"removed\":{removed},\"wifi\":{wifi}}}"
                    );
                    self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
                }
                Err(e) => self.send_api_json_ok_err(conn_idx, "400 Bad Request", &e),
            }
        } else if method == "GET" && path_base == "/bench.bin" {
            let mb = query_param_cow(path, "mb")
                .and_then(|s| s.parse::<usize>().ok())
                .unwrap_or(2)
                .clamp(1, 8);
            let total = mb * 1024 * 1024;
            let keep_alive = Self::http_response_keep_alive(&self.api_conns[conn_idx], "200 OK");
            let mut pattern = [0u8; 256];
            for (i, b) in pattern.iter_mut().enumerate() {
                *b = ((i as u32).wrapping_mul(31) ^ 0xA5) as u8;
            }
            let c = &mut self.api_conns[conn_idx];
            c.state = ApiConnState::Established;
            append_http_response_head(
                &mut c.tx_buf,
                "200 OK",
                "application/octet-stream",
                "",
                total,
                keep_alive,
            );
            let body_start = c.tx_buf.len();
            c.tx_buf.resize(body_start + total, 0);
            let (chunks, _) = c.tx_buf[body_start..].as_chunks_mut::<256>();
            for chunk in chunks {
                chunk.copy_from_slice(&pattern);
            }
            c.close_after_tx = !keep_alive;
            if !keep_alive {
                c.rx_buf.clear();
            }
            c.waits_for_change = None;
            self.api_requests_served += 1;
            self.pump_tx(conn_idx);
        } else if method == "GET" && path_base == "/input/policy/status" {
            let body = crate::input_device_policy::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/input/policy/selftest" {
            let (ok, body) = crate::input_device_policy::selftest_json();
            let code = if ok {
                "200 OK"
            } else {
                "500 Internal Server Error"
            };
            self.send_api_http_response(conn_idx, code, "application/json", &body);
        } else if method == "GET" && path_base == "/input/controllers/policy" {
            let body = crate::controller_input_policy::policy_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/input/controllers/selftest" {
            let body = crate::controller_input_policy::selftest_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/input" {
            match crate::kvm::handle_input_json(body_part) {
                Ok(want_reboot) => {
                    if want_reboot {
                        self.end_session(conn_idx, RemoteEnd::Begin(Goal::Restart { entry: None }));
                    } else {
                        self.send_api_http_response(
                            conn_idx,
                            "200 OK",
                            "application/json",
                            "{\"ok\":true}\n",
                        );
                    }
                }
                Err(msg) => self.send_api_json_ok_err(conn_idx, "400 Bad Request", msg),
            }
        } else if (method == "GET" || method == "POST") && path_base == "/gpu/config" {
            if method == "POST" {
                let parse_b = |k: &str| -> Option<bool> {
                    query_param_cow(path, k)
                        .and_then(|v| match v.as_ref() {
                            "1" | "true" | "yes" | "on" => Some(true),
                            "0" | "false" | "no" | "off" => Some(false),
                            _ => None,
                        })
                        .or_else(|| crate::tools::extract_json_bool(body_part, k))
                };
                let parse_u = |k: &str| -> Option<usize> {
                    query_param_cow(path, k)
                        .and_then(|v| v.parse::<usize>().ok())
                        .or_else(|| extract_json_uint_ref(body_part, k))
                };
                crate::nvgpu_qwen4::set_config(crate::nvgpu_qwen4::Qwen4ConfigUpdate {
                    dense_q4: parse_b("dense_q4"),
                    promote_min_freq: parse_u("promote_min_freq")
                        .map(|v| v.min(u16::MAX as usize) as u16),
                    max_promote_per_layer: parse_u("max_promote"),
                    max_inflight_ce: parse_u("max_inflight"),
                    ctx_override: parse_u("ctx"),
                    moe_spec_budget: parse_u("moe_spec"),
                    dflash_enabled: parse_b("dflash"),
                    dflash_q4: parse_b("df_q4"),
                    dflash_adaptive: parse_b("df_adapt"),
                    dflash_draft_max: parse_u("draft_max"),
                    dflash_p_min_x100: parse_u("p_min"),
                    mtp_enabled: parse_b("mtp"),
                    mtp_draft_max: parse_u("mtp_k"),
                    cpu_workers: parse_u("cpu_workers"),
                    qmd_prof: parse_b("qmd_prof"),
                    cache_mib: parse_u("cache_mib"),
                });
                if parse_b("reset_prof") == Some(true) {
                    crate::nvgpu_qwen4::reset_prof();
                }
            }
            let c = crate::nvgpu_qwen4::get_config();
            let prof = crate::nvgpu_qwen4::prof_line().unwrap_or_default();
            let status_line = crate::nvgpu_llm::status_line();
            let mut body = core::mem::take(&mut self.api_body_scratch);
            body.clear();
            body.reserve(512 + status_line.len() + prof.len());
            let _ = write!(
                body,
                "{{\"dense_q4\":{},\"promote_min_freq\":{},\"max_promote\":{},\"max_inflight\":{},\"ctx\":{},\"moe_spec\":{},\"dflash\":{},\"df_q4\":{},\"df_adapt\":{},\"draft_max\":{},\"p_min\":{},\"mtp\":{},\"mtp_k\":{},\"cpu_workers\":{},\"qmd_prof\":{},\"cache_mib\":{},\"status\":\"",
                c.dense_q4,
                c.promote_min_freq,
                c.max_promote_per_layer,
                c.max_inflight_ce,
                c.ctx_override,
                c.moe_spec_budget,
                c.dflash_enabled,
                c.dflash_q4,
                c.dflash_adaptive,
                c.dflash_draft_max,
                c.dflash_p_min_x100,
                c.mtp_enabled,
                c.mtp_draft_max,
                c.cpu_workers,
                c.qmd_prof,
                c.cache_mib,
            );
            let _ = write_json_escaped(&mut body, &status_line);
            body.push_str("\",\"prof\":\"");
            let _ = write_json_escaped(&mut body, &prof);
            body.push_str("\"}\n");
            self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
        } else if method == "GET" && path_base == "/gpu/qmd_prof" {
            let body = crate::nvgpu_qwen4::qmd_prof_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && (path_base == "/gpu/hal" || path_base == "/gpu/hal/status") {
            let body = crate::gpu_hal::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/gpu/hal/arch_selftest" {
            let body = crate::gpu_hal::arch_selftest_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/gpu/vas/status" {
            let body = crate::nvgpu_exec::vas_status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/gpu/vas/clients" {
            let body = crate::nvgpu_exec::vas_clients_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/gpu/vas/selftest" {
            let body = crate::nvgpu_exec::vas_selftest_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/gpu/faults/status" {
            let body = crate::gpu_fault_recovery::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/gpu/faults/selftest" {
            let body = crate::gpu_fault_recovery::run_selftest_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/gpu/wgpu" {
            #[cfg(feature = "wgpu-custom")]
            let body = crate::wgpu_custom::status_json();
            #[cfg(not(feature = "wgpu-custom"))]
            let body = String::from("{\"enabled\":false}\n");
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "GET" && path_base == "/gpu/shaders/store" {
            let body = crate::shader_pack_store::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/gpu/shaders/store/verify" {
            match crate::shader_pack_store::verify_self_check_json() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err),
            }
        } else if method == "POST" && path_base == "/gpu/virtio_probe" {
            match crate::virtio_gpu::run_probe() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "501 Not Implemented", &err),
            }
        } else if method == "POST" && path_base == "/demo/gpu_screenshot" {
            #[cfg(all(feature = "desktop-demo", feature = "wgpu-custom"))]
            {
                let tab = query_param_cow(path, "tab");
                let w = query_param_cow(path, "w")
                    .and_then(|s| s.parse::<u32>().ok())
                    .unwrap_or(640);
                let h = query_param_cow(path, "h")
                    .and_then(|s| s.parse::<u32>().ok())
                    .unwrap_or(360);
                match crate::demo_host::render_wgpu_demo_bmp(tab.as_deref(), w, h) {
                    Ok(bmp) => self.send_api_http_bytes(conn_idx, "200 OK", "image/bmp", &bmp),
                    Err(err) => {
                        self.send_api_json_ok_err(conn_idx, "500 Internal Server Error", &err)
                    }
                }
            }
            #[cfg(not(all(feature = "desktop-demo", feature = "wgpu-custom")))]
            self.send_api_http_response(
                conn_idx,
                "501 Not Implemented",
                "application/json",
                "{\"ok\":false,\"error\":\"built without desktop-demo,wgpu-custom features\"}\n",
            );
        } else if method == "POST" && path_base == "/gpu/load_shader_pack" {
            #[cfg(feature = "wgpu-custom")]
            {
                let pack_path = query_param_cow(path, "path")
                    .unwrap_or(Cow::Borrowed("/EFI/cranos/SHADERS.CRNP"));
                match crate::wgpu_custom::load_shader_pack_from_path(&pack_path) {
                    Ok(entries) => {
                        let mut body = core::mem::take(&mut self.api_body_scratch);
                        body.clear();
                        body.reserve(pack_path.len() + 48);
                        body.push_str("{\"ok\":true,\"path\":\"");
                        let _ = write_json_escaped(&mut body, &pack_path);
                        body.push_str("\",\"entries\":");
                        push_u64_dec(&mut body, entries as u64);
                        body.push_str("}\n");
                        self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
                    }
                    Err(err) => {
                        self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err)
                    }
                }
            }
            #[cfg(not(feature = "wgpu-custom"))]
            self.send_api_http_response(
                conn_idx,
                "501 Not Implemented",
                "application/json",
                "{\"ok\":false,\"error\":\"built without wgpu-custom feature\"}\n",
            );
        } else if method == "POST" && path_base == "/gpu/compile_spirv" {
            #[cfg(feature = "wgpu-custom")]
            {
                let spv_path = query_param(path, "path").unwrap_or_default();
                let stage = query_param(path, "stage").unwrap_or_default();
                let entry = query_param(path, "entry").unwrap_or_else(|| String::from("main"));
                let sm = match query_param(path, "sm") {
                    Some(raw) => match raw.parse::<u32>() {
                        Ok(val) => Some(val),
                        Err(_) => {
                            self.send_api_http_response(
                                conn_idx,
                                "422 Unprocessable Entity",
                                "application/json",
                                "{\"ok\":false,\"error\":\"invalid sm parameter\"}\n",
                            );
                            return true;
                        }
                    },
                    None => None,
                };
                let hash_raw = query_param(path, "wgsl_hash").unwrap_or_default();
                let hash_hex = hash_raw.strip_prefix("0x").unwrap_or(&hash_raw);
                let wgsl_hash = match u64::from_str_radix(hash_hex, 16) {
                    Ok(val) => val,
                    Err(_) => {
                        self.send_api_http_response(
                            conn_idx,
                            "422 Unprocessable Entity",
                            "application/json",
                            "{\"ok\":false,\"error\":\"invalid hex wgsl_hash parameter\"}\n",
                        );
                        return true;
                    }
                };
                let surface_id = match query_param(path, "surface_id") {
                    Some(raw) => match raw.parse::<u64>().ok().filter(|&v| v != 0) {
                        Some(val) => val,
                        None => {
                            self.send_api_http_response(
                                conn_idx,
                                "422 Unprocessable Entity",
                                "application/json",
                                "{\"ok\":false,\"error\":\"invalid surface_id parameter\"}\n",
                            );
                            return true;
                        }
                    },
                    None => {
                        self.send_api_http_response(
                            conn_idx,
                            "422 Unprocessable Entity",
                            "application/json",
                            "{\"ok\":false,\"error\":\"missing surface_id parameter\"}\n",
                        );
                        return true;
                    }
                };
                if spv_path.is_empty() {
                    self.send_api_http_response(
                        conn_idx,
                        "422 Unprocessable Entity",
                        "application/json",
                        "{\"ok\":false,\"error\":\"missing path parameter\"}\n",
                    );
                    return true;
                }
                match crate::wgpu_custom::compile_spirv_from_path(
                    surface_id, &spv_path, wgsl_hash, &stage, &entry, sm,
                ) {
                    Ok((pack_id, target_sm, crnv_bytes)) => {
                        let mut body = core::mem::take(&mut self.api_body_scratch);
                        body.clear();
                        let _ = writeln!(
                            body,
                            "{{\"ok\":true,\"pack_id\":{pack_id},\"surface_id\":{surface_id},\"sm\":{target_sm},\"crnv_bytes\":{crnv_bytes}}}"
                        );
                        self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
                    }
                    Err(err) => {
                        self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err)
                    }
                }
            }
            #[cfg(not(feature = "wgpu-custom"))]
            self.send_api_http_response(
                conn_idx,
                "501 Not Implemented",
                "application/json",
                "{\"ok\":false,\"error\":\"built without wgpu-custom feature\"}\n",
            );
        } else if method == "POST" && path_base == "/gpu/compile_wgsl" {
            #[cfg(feature = "wgpu-custom")]
            {
                match crate::wgpu_custom::compile_wgsl_http_request(path, body_part) {
                    Ok(body) => {
                        self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                    }
                    Err(err) => {
                        let body = err.to_http_422_json();
                        self.send_api_http_response(
                            conn_idx,
                            err.http_status(),
                            "application/json",
                            &body,
                        );
                    }
                }
            }
            #[cfg(not(feature = "wgpu-custom"))]
            self.send_api_http_response(
                conn_idx,
                "501 Not Implemented",
                "application/json",
                "{\"ok\":false,\"error\":\"built without wgpu-custom feature\"}\n",
            );
        } else if method == "GET" && path_base == "/gpu/compiler/status" {
            let body = crate::shader_compiler_ring3::status_json();
            self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
        } else if method == "POST" && path_base == "/gpu/compiler/selftest" {
            let (ok, body) = crate::shader_compiler_ring3::run_fault_recovery_selftest_json();
            let status = if ok {
                "200 OK"
            } else {
                "500 Internal Server Error"
            };
            self.send_api_http_response(conn_idx, status, "application/json", &body);
        } else if method == "POST" && path_base == "/gpu/revoke_surface" {
            #[cfg(feature = "wgpu-custom")]
            {
                match crate::wgpu_custom::revoke_surface_http_request(path, body_part) {
                    Ok(body) => {
                        self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                    }
                    Err(err) => {
                        self.send_api_json_ok_err(conn_idx, "422 Unprocessable Entity", &err)
                    }
                }
            }
            #[cfg(not(feature = "wgpu-custom"))]
            self.send_api_http_response(
                conn_idx,
                "501 Not Implemented",
                "application/json",
                "{\"ok\":false,\"error\":\"built without wgpu-custom feature\"}\n",
            );
        } else if method == "POST" && path_base == "/gpu/bench_keys" {
            #[cfg(feature = "wgpu-custom")]
            {
                let keys = query_param_cow(path, "keys")
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(40)
                    .clamp(1, 200);
                let frames = query_param_cow(path, "frames")
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(8)
                    .clamp(1, 64);
                match crate::render_bench::run_json(keys, frames) {
                    Ok(body) => {
                        self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                    }
                    Err(err) => {
                        self.send_api_json_ok_err(conn_idx, "500 Internal Server Error", &err)
                    }
                }
            }
            #[cfg(not(feature = "wgpu-custom"))]
            self.send_api_http_response(
                conn_idx,
                "501 Not Implemented",
                "application/json",
                "{\"ok\":false,\"error\":\"built without wgpu-custom feature\"}\n",
            );
        } else if method == "POST" && path_base == "/gpu/wgpu_demo_probe" {
            #[cfg(all(feature = "desktop-demo", feature = "wgpu-custom"))]
            {
                let tab = query_param_cow(path, "tab");
                let w = query_param_cow(path, "w")
                    .and_then(|s| s.parse::<u32>().ok())
                    .unwrap_or(640);
                let h = query_param_cow(path, "h")
                    .and_then(|s| s.parse::<u32>().ok())
                    .unwrap_or(360);
                let present =
                    query_param_cow(path, "present").is_some_and(|v| v == "1" || v == "true");
                match crate::demo_host::run_wgpu_demo_probe(tab.as_deref(), w, h, present) {
                    Ok(body) => {
                        self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                    }
                    Err(err) => {
                        self.send_api_json_ok_err(conn_idx, "500 Internal Server Error", &err)
                    }
                }
            }
            #[cfg(not(all(feature = "desktop-demo", feature = "wgpu-custom")))]
            self.send_api_http_response(
                conn_idx,
                "501 Not Implemented",
                "application/json",
                "{\"ok\":false,\"error\":\"built without desktop-demo,wgpu-custom features\"}\n",
            );
        } else if method == "POST" && path_base == "/gpu/wgpu_shader_security_probe" {
            #[cfg(feature = "wgpu-custom")]
            match crate::wgpu_custom::run_shader_security_probe() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "500 Internal Server Error", &err),
            }
            #[cfg(not(feature = "wgpu-custom"))]
            self.send_api_http_response(
                conn_idx,
                "501 Not Implemented",
                "application/json",
                "{\"ok\":false,\"error\":\"built without wgpu-custom feature\"}\n",
            );
        } else if method == "POST" && path_base == "/gpu/wgpu_3d_ext_probe" {
            #[cfg(feature = "wgpu-custom")]
            match crate::wgpu_custom::run_ext_3d_probe() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "500 Internal Server Error", &err),
            }
            #[cfg(not(feature = "wgpu-custom"))]
            self.send_api_http_response(
                conn_idx,
                "501 Not Implemented",
                "application/json",
                "{\"ok\":false,\"error\":\"built without wgpu-custom feature\"}\n",
            );
        } else if method == "POST" && path_base == "/gpu/wgpu_3d_probe" {
            #[cfg(feature = "wgpu-custom")]
            match crate::wgpu_custom::run_3d_probe() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "500 Internal Server Error", &err),
            }
            #[cfg(not(feature = "wgpu-custom"))]
            self.send_api_http_response(
                conn_idx,
                "501 Not Implemented",
                "application/json",
                "{\"ok\":false,\"error\":\"built without wgpu-custom feature\"}\n",
            );
        } else if method == "POST" && path_base == "/gpu/wgpu_probe" {
            #[cfg(feature = "wgpu-custom")]
            match crate::wgpu_custom::run_probe() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "500 Internal Server Error", &err),
            }
            #[cfg(not(feature = "wgpu-custom"))]
            self.send_api_http_response(
                conn_idx,
                "501 Not Implemented",
                "application/json",
                "{\"ok\":false,\"error\":\"rebuild cranos-kernel with --features wgpu-custom\"}\n",
            );
        } else if method == "POST" && path_base == "/gpu/probe_3d" {
            match crate::nvgpu_exec::probe_turing_3d() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
                }
                Err(err) => {
                    self.send_api_json_ok_err_squote(conn_idx, "500 Internal Server Error", &err)
                }
            }
        } else if method == "POST" && path_base == "/gpu/3d_clear" {
            match crate::nvgpu_3d::run_clear_and_tex_probe() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
                }
                Err(err) => {
                    self.send_api_json_ok_err_squote(conn_idx, "500 Internal Server Error", &err)
                }
            }
        } else if method == "POST" && path_base == "/gpu/3d_triangle" {
            match crate::nvgpu_3d::run_triangle_probe() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
                }
                Err(err) => {
                    self.send_api_json_ok_err_squote(conn_idx, "500 Internal Server Error", &err)
                }
            }
        } else if method == "POST" && path_base == "/gpu/3d_wgsl" {
            match crate::nvgpu_3d::run_cranpose_wgsl_probe() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
                }
                Err(err) => {
                    self.send_api_json_ok_err_squote(conn_idx, "500 Internal Server Error", &err)
                }
            }
        } else if method == "GET" && path_base == "/boot/slots" {
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions
                .push(PendingHttpAction::BootSlots {
                    conn_idx,
                    op: crate::boot_slots::HttpOp::Status,
                });
        } else if method == "GET" && path_base == "/boot/last_crash" {
            let body = crate::crash_log::read_last();
            self.send_api_http_response(conn_idx, "200 OK", "text/plain; charset=utf-8", &body);
        } else if method == "POST" && path_base == "/boot/arm_b" {
            let tries = query_param(path, "tries")
                .and_then(|s| s.parse::<u32>().ok())
                .unwrap_or(1);
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions
                .push(PendingHttpAction::BootSlots {
                    conn_idx,
                    op: crate::boot_slots::HttpOp::ArmB { tries },
                });
        } else if method == "POST" && path_base == "/boot/promote" {
            self.api_conns[conn_idx].state = ApiConnState::WaitingLlm;
            self.pending_http_actions
                .push(PendingHttpAction::BootSlots {
                    conn_idx,
                    op: crate::boot_slots::HttpOp::Promote,
                });
        } else {
            return false;
        }
        true
    }
}
