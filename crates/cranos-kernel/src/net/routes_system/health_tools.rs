use super::super::api_server::PendingHttpAction;
use super::super::listener::ApiConnState;
use super::super::stack::{NetStack, WATCHDOG_LEFT_S, is_airgap};
use super::super::telemetry::{
    MODEL_LOADING_ACTIVE, write_inference_json_into, write_milestones_json_into,
};
use crate::cpu;
use crate::fb;
use crate::mem;
use crate::power;
use alloc::string::String;
use core::fmt::Write as _;
use core::sync::atomic::Ordering;
use cranos_net::http::{
    HttpRequestContext, extract_json_object_field, query_param, write_json_escaped,
};
use cranos_net::wire::{write_ipv4, write_mac};
use cranos_runtime::kernel_pass3_net_snap_nvexec_ext4_hotpath::parse_net_opt_bool_field;

impl NetStack {
    pub(super) fn try_dispatch_health_tools(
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
        } else {
            return false;
        }
        true
    }
}
