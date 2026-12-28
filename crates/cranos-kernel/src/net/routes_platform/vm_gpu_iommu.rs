use super::super::api_server::RemoteEnd;
use super::super::stack::NetStack;
use alloc::string::String;
use core::fmt::Write as _;
use cranos_net::http::{HttpRequestContext, query_param, query_param_cow};

impl NetStack {
    pub(super) fn try_dispatch_vm_gpu_iommu(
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
            ("POST", "/vm/window_probe") => match crate::svm::run_window_probe() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "501 Not Implemented", &err),
            },
            ("POST", "/vm/virtio_probe") => match crate::svm::run_virtio_probe() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "501 Not Implemented", &err),
            },
            ("POST", "/vm/pci_probe") => match crate::svm::run_pci_passthrough_probe() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "501 Not Implemented", &err),
            },
            ("POST", "/vm/venus_probe") => match crate::svm::run_venus_probe() {
                Ok(body) => {
                    self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                }
                Err(err) => self.send_api_json_ok_err(conn_idx, "501 Not Implemented", &err),
            },
            ("GET", "/gpu/service/status") => {
                let status = crate::gpu_bridge::status_json();
                self.send_api_json_line(conn_idx, "200 OK", &status);
            }
            ("POST", "/gpu/service/bar1_race_selftest") => {
                let body = crate::gpu_bridge::bar1_race_selftest_json();
                self.send_api_json_line(conn_idx, "200 OK", &body);
            }
            ("POST", "/gpu/service/stop") => {
                let force = query_param_cow(path, "force")
                    .is_some_and(|v| matches!(v.as_ref(), "1" | "true" | "yes"))
                    || crate::tools::extract_json_bool(body_part, "force").unwrap_or(false);
                match crate::gpu_bridge::stop_idle_service(force) {
                    Ok(stopping) => {
                        let mut body = core::mem::take(&mut self.api_body_scratch);
                        body.clear();
                        let _ = writeln!(body, "{{\"ok\":true,\"stopping\":{stopping}}}");
                        self.finish_api_scratch(conn_idx, "200 OK", "application/json", body);
                    }
                    Err(err) => self.send_api_json_ok_err(conn_idx, "409 Conflict", &err),
                }
            }
            ("POST", "/vm/boot_linux") => {
                let img_path = query_param(path, "path")
                    .unwrap_or_else(|| String::from(crate::build_service::DEFAULT_LINUX_KERNEL));
                let initrd_path = query_param(path, "initrd");
                let blk_path = query_param(path, "blk");
                let mem_mib = query_param(path, "mem_mib")
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(256);
                let max_exits = query_param(path, "max_exits")
                    .and_then(|s| s.parse::<u32>().ok())
                    .unwrap_or(50_000);
                let cmdline = crate::tools::extract_json_str(body_part.trim(), "cmdline");
                let gpu_pt = query_param(path, "gpu_passthrough")
                    .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
                if !crate::svm::is_supported() && crate::vtx::is_supported() && !gpu_pt {
                    let (status, body) = crate::vtx::boot_linux_bzimage_vtx(
                        &img_path,
                        initrd_path.as_deref(),
                        mem_mib,
                        max_exits,
                        cmdline.as_deref(),
                    );
                    self.send_api_http_response(conn_idx, status, "application/json", &body);
                } else {
                    match crate::svm::boot_linux_bzimage_from_ext4(
                        &img_path,
                        initrd_path.as_deref(),
                        blk_path.as_deref(),
                        mem_mib,
                        max_exits,
                        cmdline.as_deref(),
                        if gpu_pt {
                            crate::svm::TestCard::Given
                        } else {
                            crate::svm::TestCard::None
                        },
                        None,
                    ) {
                        Ok(body) => {
                            self.send_api_http_response(
                                conn_idx,
                                "200 OK",
                                "application/json",
                                &body,
                            );
                        }
                        Err(err) => {
                            let status = if err.contains("AMD SVM") || err.contains("AMD-Vi") {
                                "501 Not Implemented"
                            } else {
                                "422 Unprocessable Entity"
                            };
                            self.send_api_json_ok_err(conn_idx, status, &err);
                        }
                    }
                }
            }
            ("POST", "/vm/card_smoke") => match crate::nvgpu_card::run_card_link_smoke() {
                Ok(msg) => self.send_ok_escaped_field(conn_idx, "smoke", &msg),
                Err(msg) => self.send_api_json_ok_err(conn_idx, "500 Internal Server Error", &msg),
            },
            ("POST", "/vm/card_test") => {
                let number = |name| query_param(path, name).and_then(|s| s.parse::<u64>().ok());
                let seconds = number("seconds").unwrap_or(400).min(900);
                let request = crate::card_test::Request {
                    image: query_param(path, "image")
                        .unwrap_or_else(|| "vol0:/cranos/suspend-test.img".into()),
                    seconds,
                    limit: number("limit").unwrap_or(seconds + 120).min(1_200),
                };
                self.end_session(conn_idx, RemoteEnd::TestCard(request));
            }
            ("GET", "/vm/iommu") => {
                let body = crate::iommu::status_json();
                let status = if body.contains("\"ok\":true") {
                    "200 OK"
                } else {
                    "501 Not Implemented"
                };
                self.send_api_http_response(conn_idx, status, "application/json", &body);
            }
            ("POST", "/vm/iommu/driver_probe") => {
                let b_raw = query_param(path, "bus");
                let d_raw = query_param(path, "dev");
                let f_raw = query_param(path, "func");
                let target_res: Result<Option<(u8, u8, u8)>, String> = if b_raw.is_none()
                    && d_raw.is_none()
                    && f_raw.is_none()
                {
                    Ok(None)
                } else {
                    match (
                        b_raw.and_then(|s| s.parse::<u8>().ok()),
                        d_raw.and_then(|s| s.parse::<u8>().ok()).filter(|&d| d < 32),
                        f_raw.and_then(|s| s.parse::<u8>().ok()).filter(|&f| f < 8),
                    ) {
                        (Some(b), Some(d), Some(f)) => Ok(Some((b, d, f))),
                        _ => Err(String::from(
                            "expected bus (0..=255), dev (0..=31), and func (0..=7) query parameters",
                        )),
                    }
                };
                match target_res.and_then(crate::iommu::driver_domain_roundtrip_probe) {
                    Ok(body) => {
                        let status = if body.contains("\"ok\":true") {
                            "200 OK"
                        } else {
                            "500 Internal Server Error"
                        };
                        self.send_api_http_response(conn_idx, status, "application/json", &body);
                    }
                    Err(err) => {
                        let status = if err.contains("AMD-Vi unavailable")
                            || err.contains("IOMMU unavailable")
                        {
                            "501 Not Implemented"
                        } else {
                            "422 Unprocessable Entity"
                        };
                        self.send_api_json_ok_err(conn_idx, status, &err);
                    }
                }
            }
            ("POST", "/vm/gpu_handoff") => {
                let mem_mib = query_param_cow(path, "mem_mib")
                    .and_then(|s| s.parse::<usize>().ok())
                    .unwrap_or(64);
                let do_flr = query_param_cow(path, "flr")
                    .is_none_or(|v| v != "0" && !v.eq_ignore_ascii_case("false"));
                let reinit = query_param_cow(path, "reinit")
                    .is_none_or(|v| v != "0" && !v.eq_ignore_ascii_case("false"));
                match crate::iommu::handoff_gpu_roundtrip(mem_mib, do_flr, reinit) {
                    Ok(body) => {
                        self.send_api_http_response(conn_idx, "200 OK", "application/json", &body)
                    }
                    Err(err) => {
                        let status = if err.contains("AMD-Vi unavailable")
                            || err.contains("IOMMU unavailable")
                        {
                            "501 Not Implemented"
                        } else {
                            "422 Unprocessable Entity"
                        };
                        self.send_api_json_ok_err(conn_idx, status, &err);
                    }
                }
            }
            _ => return false,
        }
        true
    }
}
