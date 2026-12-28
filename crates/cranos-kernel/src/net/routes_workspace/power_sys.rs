use super::super::api_server::RemoteEnd;
use super::super::stack::NetStack;
use crate::cpu;
use crate::nvme;
use alloc::borrow::Cow;
use alloc::vec::Vec;
use core::fmt::Write as _;
use cranos_net::http::{HttpRequestContext, query_param_cow, write_json_escaped};
use cranos_net::wire::{format_ipv4_buf, format_mac_buf};
use cranos_runtime::kernel_net_process_hotpath::parse_boot_hex_u16;
use cranos_runtime::session_end::Goal;

impl NetStack {
    pub(super) fn try_dispatch_power_sys(
        &mut self,
        conn_idx: usize,
        ctx: &HttpRequestContext<'_>,
    ) -> bool {
        let &HttpRequestContext {
            method,
            path,
            path_base,
            hdr_part: _,
            body_part,
        } = ctx;

        match (method, path_base) {
            ("GET", "/power/sleep/status") => {
                let body = crate::s3_sleep::status_json();
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("POST", "/power/sleep") => {
                let dry_run =
                    crate::tools::extract_json_bool(body_part, "dry_run").unwrap_or(false);
                let delay_ms = crate::tools::extract_json_u64(body_part, "delay_ms")
                    .unwrap_or(200)
                    .clamp(50, 5_000);
                match crate::s3_sleep::preflight_check() {
                    Ok(pf) => {
                        if dry_run {
                            let mut body = core::mem::take(&mut self.api_body_scratch);
                            body.clear();
                            let _ = writeln!(
                                body,
                                "{{\"ok\":true,\"dry_run\":true,\"entering_s3\":false,\"supported\":true,\"ready\":true,\"pm1a_cnt\":\"{:#x}\",\"facs_addr\":\"{:#x}\",\"trampoline_phys\":\"{:#x}\",\"s3_slp_typ_a\":{},\"s3_slp_typ_b\":{}}}",
                                pf.plan.ports.control_a,
                                pf.plan.facs_phys,
                                pf.trampoline_phys,
                                pf.plan.sleep.a,
                                pf.plan.sleep.b
                            );
                            self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
                        } else {
                            self.pending_sleep = Some(
                                cpu::now_nanos().saturating_add(delay_ms.saturating_mul(1_000_000)),
                            );
                            let mut body = core::mem::take(&mut self.api_body_scratch);
                            body.clear();
                            let _ = writeln!(
                                body,
                                "{{\"ok\":true,\"entering_s3\":true,\"delay_ms\":{delay_ms},\"pm1a_cnt\":\"{:#x}\",\"facs_addr\":\"{:#x}\",\"trampoline_phys\":\"{:#x}\"}}",
                                pf.plan.ports.control_a, pf.plan.facs_phys, pf.trampoline_phys
                            );
                            self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
                        }
                    }
                    Err(rej) => {
                        let status = if rej.supported {
                            "409 Conflict"
                        } else {
                            "501 Not Implemented"
                        };
                        let blockers = crate::s3_sleep::blockers_json(&rej.active_blockers);
                        let mut body = core::mem::take(&mut self.api_body_scratch);
                        body.clear();
                        body.reserve(blockers.len() + rej.reason.len() + 80);
                        let _ = write!(
                            body,
                            "{{\"ok\":false,\"entering_s3\":false,\"supported\":{},\"active_blockers\":{blockers},\"error\":\"",
                            rej.supported
                        );
                        let _ = write_json_escaped(&mut body, &rej.reason);
                        body.push_str("\"}\n");
                        self.finish_api_scratch(conn_idx, status, "application/json", body);
                    }
                }
            }
            ("GET", "/power/sleep/policy") => {
                let target = query_param_cow(path, "target");
                match crate::s3_device_policy::policy_json(target.as_deref()) {
                    Ok(body) => {
                        self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                    }
                    Err(err) => {
                        self.send_api_serde_err(conn_idx, "400 Bad Request", true, &err, false)
                    }
                }
            }
            ("POST", "/power/sleep/policy") => {
                let target = query_param_cow(path, "target");
                match crate::s3_device_policy::update_policy_json(body_part, target.as_deref()) {
                    Ok(body) => {
                        self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                    }
                    Err(err) => {
                        self.send_api_serde_err(conn_idx, "400 Bad Request", true, &err, false)
                    }
                }
            }
            ("POST", "/power/sleep/selftest") => {
                let (ok, body) = crate::s3_device_policy::selftest_json();
                let code = if ok {
                    "200 OK"
                } else {
                    "500 Internal Server Error"
                };
                self.send_api_http_response(conn_idx, code, "application/json", &body);
            }
            ("GET", "/power/battery/policy") => {
                let body = crate::battery_power_policy::policy_json();
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("POST", "/power/battery/selftest") => {
                match crate::battery_power_policy::selftest_json() {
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
            }
            ("GET", "/power/idle/policy") => {
                let body = crate::session_idle_policy::policy_json();
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("POST", "/power/idle/selftest") => {
                let body = crate::session_idle_policy::selftest_json();
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("GET", "/reboot") => {
                let body = crate::session_end::status_json();
                self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
            }
            ("POST", "/reboot") | ("POST", "/poweroff") => {
                let goal = if path_base == "/poweroff" {
                    Goal::PowerOff
                } else {
                    let entry = query_param_cow(path, "entry").or_else(|| {
                        crate::tools::extract_json_str(body_part, "entry").map(Cow::Owned)
                    });
                    Goal::Restart {
                        entry: entry.as_deref().and_then(parse_boot_hex_u16),
                    }
                };
                let wants = |key| crate::tools::extract_json_bool(body_part, key) == Some(true);
                if wants("force") {
                    self.pending_end = Some((cpu::now_nanos() + 250_000_000, goal));
                    let body = crate::session_end::remote_answer(goal, Vec::new());
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body);
                } else if wants("cancel") {
                    self.end_session(conn_idx, RemoteEnd::Cancel);
                } else {
                    self.end_session(conn_idx, RemoteEnd::Begin(goal));
                }
            }
            ("GET", "/sys") => self.send_sys_report(conn_idx),
            _ => return false,
        }
        true
    }

    fn send_sys_report(&mut self, conn_idx: usize) {
        let mut body = core::mem::take(&mut self.api_body_scratch);
        body.clear();
        body.reserve(2048);
        body.push_str(crate::RELEASE);
        body.push_str(" Bare-Metal Rescue, Sandbox, Network & KVM Node\n");
        let vnc_port = self.vnc_port();
        for iface in self.engine.router.interfaces() {
            let drv = self
                .engine
                .iface_by_id(iface.id)
                .map_or("none", |k| k.hw.driver_name());
            let lease = iface.ipv4;
            let mut mac_buf = [0u8; 17];
            format_mac_buf(iface.mac, &mut mac_buf);
            let mac_s = core::str::from_utf8(&mac_buf).unwrap_or("00:00:00:00:00:00");
            let mut ip_b = [0u8; 15];
            let mut mask_b = [0u8; 15];
            let mut gw_b = [0u8; 15];
            let mut dns_b = [0u8; 15];
            let ip_n = format_ipv4_buf(lease.map_or([0; 4], |l| l.ip), &mut ip_b);
            let mask_n = format_ipv4_buf(lease.map_or([0; 4], |l| l.mask), &mut mask_b);
            let gw_n = format_ipv4_buf(lease.map_or([0; 4], |l| l.gw), &mut gw_b);
            let dns_n = format_ipv4_buf(lease.map_or([0; 4], |l| l.dns), &mut dns_b);
            let _ = writeln!(
                body,
                "NIC {}: {} [{}] ({}) link={}({}Mbps) IP={} Mask={} GW={} DNS={} VNC=:{}",
                iface.name,
                drv,
                iface.kind.as_str(),
                mac_s,
                if iface.link_up { "UP" } else { "DOWN" },
                iface.speed_mbps,
                core::str::from_utf8(&ip_b[..ip_n]).unwrap_or("0.0.0.0"),
                core::str::from_utf8(&mask_b[..mask_n]).unwrap_or("0.0.0.0"),
                core::str::from_utf8(&gw_b[..gw_n]).unwrap_or("0.0.0.0"),
                core::str::from_utf8(&dns_b[..dns_n]).unwrap_or("0.0.0.0"),
                vnc_port
            );
        }
        let _ = writeln!(body, "ESP: {}", crate::fat32::summary_line());
        let _ = writeln!(body, "NTFS: {}", crate::ntfs::summary_line());
        let _ = writeln!(body, "Sandbox: {}", crate::sandbox::summary_line());
        let _ = writeln!(
            body,
            "GPU: {} | LLM: {}",
            crate::nvgpu::summary_line(),
            crate::nvgpu_llm::status_line()
        );
        if let Some(pl) = crate::nvgpu_qwen4::prof_line() {
            let _ = writeln!(body, "Qwen4Prof: {pl}");
        }
        let _ = write!(body, "Model: {}\n\n", self.active_model_name);
        body.push_str(&nvme::smart_and_gpt_report());
        body.push('\n');
        body.push_str(&crate::ring0::gpu_report());
        self.finish_api_scratch(conn_idx, "200 OK", "text/plain", body);
    }
}
