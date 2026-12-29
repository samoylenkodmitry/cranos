use alloc::string::String;

use cranos_fs::zim::{ZimArchiveInfo, ZimArticle, ZimSearchHit};
use cranos_runtime::kernel_app_reg_launch_zim_dev_hotpath::{
    zim_article_json_capacity, zim_catalog_json_capacity, zim_catalog_text_capacity,
    zim_hits_json_capacity, zim_hits_text_capacity,
};
use cranos_runtime::kernel_tools_devloop_zim_hotpath::{
    ZimArticleJsonView, ZimCatalogJsonView, ZimHitJsonView, write_zim_article_json_into,
    write_zim_catalog_json_into, write_zim_catalog_text_into, write_zim_hits_json_into,
    write_zim_hits_text_into,
};

fn catalog_json_view(z: &ZimArchiveInfo) -> ZimCatalogJsonView<'_> {
    ZimCatalogJsonView {
        filename: &z.filename,
        path: &z.path,
        size_bytes: z.size_bytes,
        major: z.major,
        minor: z.minor,
        article_count: z.article_count,
        cluster_count: z.cluster_count,
        title: &z.title,
        date: &z.date,
        language: &z.language,
        description: &z.description,
        has_title_xapian: z.has_title_xapian,
        has_fulltext_xapian: z.has_fulltext_xapian,
        has_title_listing_v1: z.has_title_listing_v1,
    }
}

pub fn format_catalog_json(list: &[ZimArchiveInfo]) -> String {
    let mut out = String::with_capacity(zim_catalog_json_capacity(list.len()));
    write_zim_catalog_json_into(&mut out, list.iter().map(catalog_json_view));
    out
}

pub fn format_catalog_text(list: &[ZimArchiveInfo]) -> String {
    let mut out = String::with_capacity(zim_catalog_text_capacity(list.len()));
    write_zim_catalog_text_into(&mut out, list.iter().map(catalog_json_view));
    out
}

pub fn format_hits_json(
    query: &str,
    archive: &str,
    mode: &str,
    us: u64,
    hits: &[ZimSearchHit],
) -> String {
    let mut out = String::with_capacity(zim_hits_json_capacity(
        query.len(),
        archive.len(),
        hits.len(),
    ));
    write_zim_hits_json_into(
        &mut out,
        query,
        archive,
        mode,
        us,
        hits.iter().map(|h| ZimHitJsonView {
            archive: &h.archive,
            path: &h.path,
            title: &h.title,
            score: h.score,
            source: h.source,
        }),
    );
    out
}

pub fn format_hits_text(query: &str, archive: &str, us: u64, hits: &[ZimSearchHit]) -> String {
    let mut out = String::with_capacity(zim_hits_text_capacity(
        query.len(),
        archive.len(),
        hits.len(),
    ));
    write_zim_hits_text_into(
        &mut out,
        query,
        archive,
        us,
        hits.iter().map(|h| ZimHitJsonView {
            archive: &h.archive,
            path: &h.path,
            title: &h.title,
            score: h.score,
            source: h.source,
        }),
    );
    out
}

pub fn format_article_json(art: &ZimArticle, us: u64) -> String {
    let mut out = String::with_capacity(zim_article_json_capacity(
        art.archive.len(),
        art.path.len(),
        art.title.len(),
        art.mime.len(),
        art.content.len(),
    ));
    write_zim_article_json_into(
        &mut out,
        &ZimArticleJsonView {
            archive: &art.archive,
            path: &art.path,
            title: &art.title,
            mime: &art.mime,
            total_chars: art.total_chars,
            offset: art.offset,
            content: &art.content,
        },
        us,
    );
    out
}

pub const BROWSE_HTML: &str = r#"<!doctype html><html><head><meta charset="utf-8"><title>CranOS Offline Kiwix</title>
<style>body{background:#0b1020;color:#e2e8f0;font:14px/1.5 system-ui,sans-serif;max-width:980px;margin:24px auto;padding:0 16px}
input,select,button{background:#151d33;color:#e2e8f0;border:1px solid #334155;border-radius:6px;padding:8px 10px;font-size:14px}
button{background:#0284c7;border-color:#0284c7;cursor:pointer}.row{display:flex;gap:8px;flex-wrap:wrap;margin:12px 0}
.hit{padding:8px 10px;border-bottom:1px solid #1e293b;cursor:pointer}.hit:hover{background:#151d33}
pre{white-space:pre-wrap;background:#0f172a;border:1px solid #1e293b;padding:14px;border-radius:8px;max-height:70vh;overflow:auto}
.meta{color:#94a3b8;font-size:12px}</style></head><body>
<h2>CranOS Offline Kiwix Library</h2>
<div class="row"><select id="arch"></select><select id="mode"><option value="auto">Title + Xapian</option><option value="fulltext">Fulltext Xapian</option><option value="prefix">Prefix Binary Search</option></select>
<input id="q" style="flex:1;min-width:220px" placeholder="Search offline Wikipedia, StackOverflow, ArchWiki..." onkeydown="if(event.key==='Enter')go()">
<button onclick="go()">Search</button></div>
<div id="stat" class="meta">Loading catalog...</div><div id="hits"></div><pre id="art" style="display:none"></pre>
<script>
fetch('/zim/list').then(r=>r.json()).then(d=>{
  const s=document.getElementById('arch');
  s.innerHTML='<option value="all">Top 5 (newest)</option>'+d.archives.map(a=>`<option value="${a.filename}">${a.filename} (${(a.size_bytes/1e9).toFixed(2)} GB)</option>`).join('');
  document.getElementById('stat').textContent=`${d.count} archive(s) discovered on bare-metal storage`;
});
function go(){
  const a=encodeURIComponent(arch.value),q=encodeURIComponent(document.getElementById('q').value),m=mode.value;
  stat.textContent='Searching...';art.style.display='none';
  fetch(`/zim/search?archive=${a}&q=${q}&mode=${m}&limit=15`).then(r=>r.json()).then(d=>{
    if(!d.ok){stat.textContent='Error: '+d.error;return;}
    stat.textContent=`${d.count} hit(s) in ${(d.query_us/1000).toFixed(2)} ms (${d.archive})`;
    hits.innerHTML=d.hits.map(h=>`<div class="hit" onclick="openArt('${encodeURIComponent(h.archive)}','${encodeURIComponent(h.path)}')"><b>${h.title}</b> <span class="meta">[${h.archive} | ${h.path} | ${h.source}]</span></div>`).join('');
  });
}
function openArt(a,p){
  stat.textContent='Loading article...';
  fetch(`/zim/read?archive=${a}&path=${p}&max=24000`).then(r=>r.json()).then(d=>{
    if(!d.ok){stat.textContent='Error: '+d.error;return;}
    stat.innerHTML=`<b>${d.title}</b> (${d.total_chars} chars, ${(d.read_us/1000).toFixed(2)} ms) — <a style="color:#38bdf8" target="_blank" href="/zim/read?archive=${a}&path=${p}&raw=1">Raw HTML</a>`;
    art.textContent=d.content;art.style.display='block';
  });
}
</script></body></html>"#;
