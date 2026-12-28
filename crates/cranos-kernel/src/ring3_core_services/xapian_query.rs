use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::kernel_gpu_vulkan_livewin_hotpath::write_u64_dec_into;
use cranos_runtime::ring3_services::{
    RING3_XAPIAN_MAX_LIMIT, RING3_XAPIAN_MAX_QUERY_BYTES, Ring3FaultInjection, Ring3XapianDocInput,
    Ring3XapianRankReply, push_json_hex_u64 as push_hex_u64_0x16,
};
use cranos_runtime::tool_json_hotpath::{extract_json_str_cow, extract_json_u64};
use cranos_runtime::wgsl_pipeline::json_escape_into;

use super::lifecycle::format_fault_probe_reply;
use super::slot::{FAULT_TIMEOUT_PROBE_NS, XAPIAN_SVC};

const DEFAULT_XAPIAN_CORPUS: [(u32, u32, &str); 6] = [
    (101, 10, "A/Rust_programming_language"),
    (102, 15, "A/Rust_Ring3_Kernel_Isolation"),
    (103, 5, "A/Xapian_Glass_Search_Engine"),
    (104, 12, "A/Kernel_Memory_Paging_CR3"),
    (105, 8, "A/Qwen_Bounded_GPU_Scheduling"),
    (106, 20, "A/Ring3_Isolation_Architecture"),
];

pub(crate) fn xapian_query_json(body: &str) -> (u16, String) {
    let fault_tag = extract_json_str_cow(body, "fault");
    let fault = match fault_tag.as_deref() {
        Some(tag) => match Ring3FaultInjection::parse(tag) {
            Some(f) => f,
            None => {
                return (
                    400,
                    String::from("{\"ok\":false,\"error\":\"unknown fault mode\"}\n"),
                );
            }
        },
        None => Ring3FaultInjection::None,
    };

    if fault == Ring3FaultInjection::OversizedPayload {
        XAPIAN_SVC.lock().sup.record_oversized_rejected();
        return (
            200,
            String::from(
                "{\"ok\":true,\"service\":\"xapian\",\"oversized_rejected\":true,\"leaked_bytes\":0,\"active_grants_after\":0}\n",
            ),
        );
    }

    if let Some(op) = fault.wire_op() {
        let timeout_override = if fault == Ring3FaultInjection::InfiniteLoopTimeout {
            Some(FAULT_TIMEOUT_PROBE_NS)
        } else {
            None
        };
        let res = XAPIAN_SVC.lock().call_ring3(&[op], timeout_override);
        return format_fault_probe_reply("xapian", res);
    }

    let query_cow = extract_json_str_cow(body, "query");
    let query = query_cow.as_deref().unwrap_or("rust ring3 isolation");
    let limit = extract_json_u64(body, "limit")
        .map_or(5, |v| (v as usize).clamp(1, RING3_XAPIAN_MAX_LIMIT));
    if query.len() > RING3_XAPIAN_MAX_QUERY_BYTES {
        XAPIAN_SVC.lock().sup.record_oversized_rejected();
        return (
            200,
            String::from(
                "{\"ok\":true,\"service\":\"xapian\",\"oversized_rejected\":true,\"leaked_bytes\":0}\n",
            ),
        );
    }
    let docs: [Ring3XapianDocInput<'_>; 6] = [
        Ring3XapianDocInput {
            doc_id: DEFAULT_XAPIAN_CORPUS[0].0,
            base_score: DEFAULT_XAPIAN_CORPUS[0].1,
            path: DEFAULT_XAPIAN_CORPUS[0].2.as_bytes(),
        },
        Ring3XapianDocInput {
            doc_id: DEFAULT_XAPIAN_CORPUS[1].0,
            base_score: DEFAULT_XAPIAN_CORPUS[1].1,
            path: DEFAULT_XAPIAN_CORPUS[1].2.as_bytes(),
        },
        Ring3XapianDocInput {
            doc_id: DEFAULT_XAPIAN_CORPUS[2].0,
            base_score: DEFAULT_XAPIAN_CORPUS[2].1,
            path: DEFAULT_XAPIAN_CORPUS[2].2.as_bytes(),
        },
        Ring3XapianDocInput {
            doc_id: DEFAULT_XAPIAN_CORPUS[3].0,
            base_score: DEFAULT_XAPIAN_CORPUS[3].1,
            path: DEFAULT_XAPIAN_CORPUS[3].2.as_bytes(),
        },
        Ring3XapianDocInput {
            doc_id: DEFAULT_XAPIAN_CORPUS[4].0,
            base_score: DEFAULT_XAPIAN_CORPUS[4].1,
            path: DEFAULT_XAPIAN_CORPUS[4].2.as_bytes(),
        },
        Ring3XapianDocInput {
            doc_id: DEFAULT_XAPIAN_CORPUS[5].0,
            base_score: DEFAULT_XAPIAN_CORPUS[5].1,
            path: DEFAULT_XAPIAN_CORPUS[5].2.as_bytes(),
        },
    ];
    let mut wire = Vec::new();
    if Ring3XapianRankReply::encode_request(query.as_bytes(), limit, &docs, &mut wire).is_err() {
        return (
            400,
            String::from("{\"ok\":false,\"error\":\"invalid xapian request\"}\n"),
        );
    }
    match XAPIAN_SVC.lock().call_ring3(&wire, None) {
        Ok(ok) => {
            let Some(rank) = Ring3XapianRankReply::decode(&ok.payload) else {
                return (
                    500,
                    String::from("{\"ok\":false,\"error\":\"malformed xapian reply\"}\n"),
                );
            };
            let mut out = String::with_capacity(512);
            out.push_str("{\"ok\":true,\"service\":\"xapian\",\"instance_id\":");
            write_u64_dec_into(&mut out, ok.instance_id);
            out.push_str(",\"cr3\":\"");
            push_hex_u64_0x16(&mut out, ok.cr3);
            out.push_str("\",\"cpl\":");
            write_u64_dec_into(&mut out, u64::from(rank.cpl));
            out.push_str(",\"token_count\":");
            write_u64_dec_into(&mut out, u64::from(rank.token_count));
            out.push_str(",\"docs_scanned\":");
            write_u64_dec_into(&mut out, u64::from(rank.docs_scanned));
            out.push_str(",\"hits\":[");
            for (idx, h) in rank.hits.iter().enumerate() {
                if idx > 0 {
                    out.push(',');
                }
                let path = DEFAULT_XAPIAN_CORPUS
                    .iter()
                    .find(|(id, _, _)| *id == h.doc_id)
                    .map_or("", |(_, _, p)| *p);
                out.push_str("{\"doc_id\":");
                write_u64_dec_into(&mut out, u64::from(h.doc_id));
                out.push_str(",\"score\":");
                write_u64_dec_into(&mut out, u64::from(h.score));
                out.push_str(",\"path\":\"");
                json_escape_into(path, &mut out);
                out.push_str("\"}");
            }
            out.push_str("],\"leaked_bytes\":");
            write_u64_dec_into(&mut out, ok.leaked_bytes as u64);
            out.push_str(",\"active_grants_after\":");
            write_u64_dec_into(&mut out, ok.active_grants_after as u64);
            out.push_str("}\n");
            (200, out)
        }
        Err(_) => (
            503,
            String::from("{\"ok\":false,\"error\":\"xapian service call failed\"}\n"),
        ),
    }
}
