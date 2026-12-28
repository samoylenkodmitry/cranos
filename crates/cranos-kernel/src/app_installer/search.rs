use alloc::string::String;
use alloc::vec::Vec;

use cranos_runtime::app_config_bridge_hotpath::{
    starts_with_ascii_ignore_case, write_percent_encoded_into,
};
use cranos_runtime::kernel_compose_vfs_nvqwen_hotpath::{
    scan_arch_official_results, scan_aur_rpc_results,
};
use cranos_runtime::kernel_pass4_reg_inst_zim_host_hotpath::TopAurSlots;
use cranos_runtime::ui_apps_drvhost_hotpath::{write_api_http_err_into, write_prefixed_str_into};

use crate::web;

use super::state::{PackageSearchHit, PackageSource, STATE, featured_packages};

fn percent_encode(s: &str) -> String {
    let mut out = String::with_capacity(s.len());
    write_percent_encoded_into(s, &mut out);
    out
}

/// Validates `raw_query`, sets immediate UI searching state, clears any prior selection, and
/// returns a generation + trimmed query for [`fetch_packages_async`], or `Ok(None)` when reset
/// to featured packages.
pub fn begin_search(raw_query: &str) -> Result<Option<(u64, String)>, String> {
    STATE
        .lock()
        .search
        .begin(raw_query, featured_packages)
        .map_err(String::from)
}

/// Queries live Arch Official JSON API and AUR RPC v5 concurrently over non-blocking TLS 1.3.
pub async fn fetch_packages_async(query: &str) -> (Vec<PackageSearchHit>, Vec<String>) {
    let encoded = percent_encode(query);
    let mut official_url = String::with_capacity(48 + encoded.len());
    write_prefixed_str_into(
        &mut official_url,
        "https://archlinux.org/packages/search/json/?q=",
        &encoded,
    );
    let mut aur_url = String::with_capacity(48 + encoded.len());
    write_prefixed_str_into(
        &mut aur_url,
        "https://aur.archlinux.org/rpc/v5/search/",
        &encoded,
    );
    let (official_res, aur_res) = cranos_runtime::net_tasks::join2(
        web::fetch_url_async(&official_url, 256 * 1024, 6000),
        web::fetch_url_async(&aur_url, 256 * 1024, 6000),
    )
    .await;

    let mut hits: Vec<PackageSearchHit> = Vec::with_capacity(24);
    let mut errors: Vec<String> = Vec::new();

    match official_res {
        Ok(resp) if resp.status == 200 => {
            scan_arch_official_results(&resp.body, 24, |name, repo, ver, desc| {
                if hits.iter().any(|h| h.name == name) {
                    return;
                }
                hits.push(PackageSearchHit {
                    name: String::from(name),
                    version: String::from(ver),
                    repo: String::from(repo),
                    source: PackageSource::Official,
                    description: String::from(desc),
                    votes: 0,
                });
            });
        }
        Ok(resp) => {
            let mut err = String::with_capacity(20);
            write_api_http_err_into(&mut err, "Arch", resp.status);
            errors.push(err);
        }
        Err(e) => {
            let mut err = String::with_capacity(10 + e.len());
            write_prefixed_str_into(&mut err, "Arch API: ", &e);
            errors.push(err);
        }
    }

    match aur_res {
        Ok(resp) if resp.status == 200 => {
            let mut top_aur: TopAurSlots<12> = TopAurSlots::new();
            scan_aur_rpc_results(&resp.body, 48, |name, ver, desc, votes| {
                if hits.iter().any(|h| h.name == name) {
                    return;
                }
                top_aur.push(name, ver, desc, votes);
            });
            hits.reserve(top_aur.len());
            top_aur.drain_each(|hit| {
                hits.push(PackageSearchHit {
                    name: hit.name,
                    version: hit.version,
                    repo: String::from("aur"),
                    source: PackageSource::Aur,
                    description: hit.description,
                    votes: hit.votes,
                });
            });
        }
        Ok(resp) => {
            let mut err = String::with_capacity(20);
            write_api_http_err_into(&mut err, "AUR", resp.status);
            errors.push(err);
        }
        Err(e) => {
            let mut err = String::with_capacity(9 + e.len());
            write_prefixed_str_into(&mut err, "AUR API: ", &e);
            errors.push(err);
        }
    }

    // Prioritize exact package name match first.
    hits.sort_by_key(|h| {
        let exact = h.name.eq_ignore_ascii_case(query);
        let prefix = starts_with_ascii_ignore_case(&h.name, query);
        let official = h.source == PackageSource::Official;
        (!exact, !prefix, !official)
    });
    hits.truncate(24);
    (hits, errors)
}

/// Applies completed desktop search results only if `search_gen` is still active.
pub fn finish_search(
    search_gen: u64,
    query: &str,
    hits: Vec<PackageSearchHit>,
    errors: Vec<String>,
) -> Option<Result<Vec<PackageSearchHit>, String>> {
    let mut st = STATE.lock();
    let found = st.search.finish(search_gen, query, hits, errors, |h| {
        (h.name.clone(), h.source)
    })?;
    st.package_selected();
    Some(found)
}
