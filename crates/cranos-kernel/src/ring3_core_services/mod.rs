// Isolated Ring-3 host for CranOS core services: HTTP request parser, Xapian search ranker,
// and Qwen inference orchestration with bounded, chunked Ring-0 GPU submissions (#2).

#![forbid(unsafe_code)]

mod http_test;
mod lifecycle;
mod qwen_dispatch;
mod rpc;
mod slot;
mod xapian_query;

pub(crate) use http_test::http_test_json;
pub(crate) use lifecycle::{
    start_persistent_services_json, status_json, stop_persistent_services_json,
};
pub(crate) use qwen_dispatch::qwen_dispatch_json;
pub(crate) use rpc::{
    Ring3HttpParseErr, cancel_all_qwen_gpu_jobs, parse_http_request_ring3,
    plan_qwen_inference_chunk, rank_xapian_candidates_ring3,
};
pub(crate) use slot::ring3_ready;
pub(crate) use xapian_query::xapian_query_json;
