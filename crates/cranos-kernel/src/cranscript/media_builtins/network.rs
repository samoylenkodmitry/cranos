use alloc::string::String;

use cranos_runtime::cranscript::Val;

use crate::net;

pub(super) fn call(name: &str, args: &[Val]) -> Option<Result<Val, String>> {
    let res = match name {
        "net_ip" => Ok(Val::Str(net::ip_string())),
        "net_info" => Ok(Val::Str(net::info_report())),
        "net_ping" => (|| {
            let target = args.first().ok_or("net_ping(target[,count])")?.as_str_cow();
            let cnt = args.get(1).and_then(|v| v.as_i64().ok()).unwrap_or(2) as usize;
            Ok(Val::Str(net::ping(&target, cnt).map_err(String::from)?))
        })(),
        "net_arp_scan" => net::arp_scan_lan().map(Val::Str).map_err(String::from),
        "net_sniff" => (|| {
            let ms = args
                .first()
                .and_then(|v| v.as_i64().ok())
                .unwrap_or(800)
                .clamp(100, 3000) as u64;
            Ok(Val::Str(net::sniff_wire(ms).map_err(String::from)?))
        })(),
        "net_http_get" => (|| {
            let url = args.first().ok_or("net_http_get(url)")?.as_str_cow();
            Ok(Val::Str(net::http_get(&url).map_err(String::from)?))
        })(),
        _ => return None,
    };
    Some(res)
}
