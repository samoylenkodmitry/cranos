use alloc::string::String;
use alloc::vec::Vec;

use cranos_fs::zim::{ZimArchiveInfo, ZimArticle, ZimSearchHit};
use cranos_runtime::kernel_zim_config_hotpath::{ZimSearchMode, select_top_zim_archives_by};

use super::archive::with_open_zim;
use super::catalog::{
    catalog_entry_view, catalog_snapshot, ensure_catalog_later, ensure_catalog_ready,
    resolve_in_catalog_ref,
};
use crate::cpu;

fn search_in_catalog(
    cat: &[ZimArchiveInfo],
    query: &str,
    archive: Option<&str>,
    mode: Option<&str>,
    limit: usize,
    t0: u64,
) -> Result<(Vec<ZimSearchHit>, String, u64), String> {
    let q = query.trim();
    if q.is_empty() {
        return Err(String::from("empty ZIM search query"));
    }
    let m = ZimSearchMode::parse(mode);
    let lim = limit.clamp(1, 25);

    let sel = archive.unwrap_or("").trim();
    if sel.eq_ignore_ascii_case("all") {
        if cat.is_empty() {
            return Err(String::from("no .zim Kiwix archives discovered"));
        }
        let mut top = [0usize; 5];
        let picked_len = select_top_zim_archives_by(cat, &mut top, catalog_entry_view);
        let per = (lim / picked_len.max(1)).max(2);
        let mut all_hits = Vec::with_capacity(picked_len.saturating_mul(per));
        for &idx in &top[..picked_len] {
            let z = &cat[idx];
            let _ = with_open_zim(z, |oz| {
                oz.search_into(q, m, per, &mut all_hits);
                Ok(())
            });
        }
        all_hits.sort_by(|a, b| {
            b.score
                .partial_cmp(&a.score)
                .unwrap_or(core::cmp::Ordering::Equal)
        });
        all_hits.truncate(lim);
        let us = cpu::now_nanos().saturating_sub(t0) / 1000;
        return Ok((all_hits, String::from("all"), us));
    }

    let target = resolve_in_catalog_ref(cat, sel)?;
    let hits = with_open_zim(target, |oz| Ok(oz.search(q, m, lim)))?;
    let us = cpu::now_nanos().saturating_sub(t0) / 1000;
    Ok((hits, target.filename.clone(), us))
}

pub fn search(
    query: &str,
    archive: Option<&str>,
    mode: Option<&str>,
    limit: usize,
) -> Result<(Vec<ZimSearchHit>, String, u64), String> {
    let t0 = cpu::now_nanos();
    ensure_catalog_ready();
    let cat = catalog_snapshot();
    search_in_catalog(
        cat.as_deref().unwrap_or(&[]),
        query,
        archive,
        mode,
        limit,
        t0,
    )
}

/// Cooperative zero-clone variant of [`search`] borrowing caller query and selector slices.
pub async fn search_later_borrowed(
    query: &str,
    archive: Option<&str>,
    mode: Option<&str>,
    limit: usize,
) -> Result<(Vec<ZimSearchHit>, String, u64), String> {
    ensure_catalog_later().await;
    let t0 = cpu::now_nanos();
    crate::read_later::read_later(|| {
        let cat = catalog_snapshot();
        search_in_catalog(
            cat.as_deref().unwrap_or(&[]),
            query,
            archive,
            mode,
            limit,
            t0,
        )
    })
    .await
}

/// Cooperative variant of [`search`] that keeps the desktop responsive while reading ZIM indices.
pub async fn search_later(
    query: String,
    archive: Option<String>,
    mode: Option<String>,
    limit: usize,
) -> Result<(Vec<ZimSearchHit>, String, u64), String> {
    search_later_borrowed(&query, archive.as_deref(), mode.as_deref(), limit).await
}

fn read_article_in_catalog(
    cat: &[ZimArchiveInfo],
    archive: &str,
    path: &str,
    max_chars: usize,
    offset: usize,
    raw: bool,
    t0: u64,
) -> Result<(ZimArticle, u64), String> {
    let target = resolve_in_catalog_ref(cat, archive)?;
    let art = with_open_zim(target, |oz| oz.read_article(path, max_chars, offset, raw))?;
    let us = cpu::now_nanos().saturating_sub(t0) / 1000;
    Ok((art, us))
}

pub fn read_article(
    archive: &str,
    path: &str,
    max_chars: usize,
    offset: usize,
    raw: bool,
) -> Result<(ZimArticle, u64), String> {
    let t0 = cpu::now_nanos();
    ensure_catalog_ready();
    let cat = catalog_snapshot();
    read_article_in_catalog(
        cat.as_deref().unwrap_or(&[]),
        archive,
        path,
        max_chars,
        offset,
        raw,
        t0,
    )
}

/// Cooperative variant of [`read_article`] that keeps the desktop responsive while reading ZIM clusters.
pub async fn read_article_later(
    archive: String,
    path: String,
    max_chars: usize,
    offset: usize,
    raw: bool,
) -> Result<(ZimArticle, u64), String> {
    ensure_catalog_later().await;
    let t0 = cpu::now_nanos();
    crate::read_later::read_later(|| {
        let cat = catalog_snapshot();
        read_article_in_catalog(
            cat.as_deref().unwrap_or(&[]),
            &archive,
            &path,
            max_chars,
            offset,
            raw,
            t0,
        )
    })
    .await
}
