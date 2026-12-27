// Isolated Ring-3 proc-macro execution for the native CranOS rustc host.
//
// Each expansion writes a bounded `CRNMAC1` token request into the compiler
// workspace, spawns the verified static worker ELF via `SYS_SPAWN_WAIT` (which
// the kernel runs in a fresh, read-only Ring-3 address space with no child
// spawning), validates the `CRNMAC1` reply, and re-parses the expanded Rust
// tokens with the invocation's call-site hygiene context.

use std::fmt::Write as _;
use std::path::{Path, PathBuf};
use std::process::Command;

use rustc_ast as ast;
use rustc_ast::token as tk;
use rustc_ast::tokenstream::{self, DelimSpacing, Spacing, TokenStream};
use rustc_ast_pretty::pprust;
use rustc_errors::{Diag, ErrorGuaranteed};
use rustc_parse::parser::{AllowConstBlockItems, ForceCollect, Parser};
use rustc_parse::source_str_to_stream;
use rustc_span::{FileName, Span, Symbol};

use crate::base::{self as expand_base, Annotatable, ExpandResult, ExtCtxt, MultiItemModifier};
use crate::diagnostics as expand_diag;

const MAX_REQUEST_BYTES: usize = 512 * 1024;
const MAX_REPLY_BYTES: usize = 4000 * 1024;
const MAX_GROUP_DEPTH: usize = 256;
const REQ_FILE_PATH: &str = "/tmp/cranos_macro_req";
const REQ_ARG_PATH: &str = "tmp/cranos_macro_req";

const FORWARDED_ENV_KEYS: &[&str] = &[
    "CARGO_MANIFEST_DIR",
    "CARGO_PKG_NAME",
    "CARGO_CRATE_NAME",
    "CARGO_PKG_VERSION",
    "CARGO_PKG_VERSION_MAJOR",
    "CARGO_PKG_VERSION_MINOR",
    "CARGO_PKG_VERSION_PATCH",
    "CARGO_PKG_VERSION_PRE",
    "CARGO_PKG_DESCRIPTION",
    "CARGO_PKG_HOMEPAGE",
    "CARGO_PKG_REPOSITORY",
    "CARGO_PKG_LICENSE",
    "CARGO_PKG_AUTHORS",
    "OUT_DIR",
    "ISLE_DIR",
    "STD_ENV_ARCH",
    "CFG_RELEASE",
    "CFG_RELEASE_CHANNEL",
    "CFG_VERSION",
    "CFG_VER_HASH",
    "CFG_VER_DATE",
    "CFG_COMPILER_HOST_TRIPLE",
    "CFG_DEFAULT_CODEGEN_BACKEND",
    "CFG_LIBDIR_RELATIVE",
    "RUSTC_INSTALL_BINDIR",
    "REAL_LIBRARY_PATH_VAR",
];

struct ReqFileGuard;

impl Drop for ReqFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(REQ_FILE_PATH);
    }
}

enum DecodedReply {
    V1(String),
    V2 { buf: String, body_start: usize },
}

fn format_usize_dec(mut n: usize, buf: &mut [u8; 20]) -> &str {
    let mut idx = buf.len();
    loop {
        idx -= 1;
        buf[idx] = b'0' + (n % 10) as u8;
        n /= 10;
        if n == 0 {
            break;
        }
    }
    std::str::from_utf8(&buf[idx..]).unwrap_or("0")
}

fn push_usize_dec(out: &mut String, n: usize) {
    let mut buf = [0u8; 20];
    out.push_str(format_usize_dec(n, &mut buf));
}

#[cold]
fn err_with_usize(prefix: &str, value: usize) -> String {
    let mut msg = String::with_capacity(prefix.len() + 20);
    msg.push_str(prefix);
    push_usize_dec(&mut msg, value);
    msg
}

#[cold]
fn err_request_limit(total: usize) -> String {
    let mut msg = String::with_capacity(72);
    msg.push_str("proc-macro request (");
    push_usize_dec(&mut msg, total);
    msg.push_str(" bytes) exceeds ");
    push_usize_dec(&mut msg, MAX_REQUEST_BYTES);
    msg.push_str("-byte limit");
    msg
}

#[cold]
fn err_write_req(err: &std::io::Error) -> String {
    let mut msg = String::with_capacity(64);
    let _ = write!(&mut msg, "failed to write proc-macro request: {err}");
    msg
}

#[cold]
fn err_worker_run(worker_path: &Path, err: &std::io::Error) -> String {
    let mut msg = String::with_capacity(96);
    let _ = write!(
        &mut msg,
        "proc-macro worker '{}' failed to run: {err}",
        worker_path.display()
    );
    msg
}

#[cold]
fn err_worker_exit(status: std::process::ExitStatus) -> String {
    let mut msg = String::with_capacity(48);
    let _ = write!(&mut msg, "proc-macro worker exited with {status}");
    msg
}

#[cold]
fn err_unknown_tag(tag: &str) -> String {
    let mut msg = String::with_capacity(30 + tag.len());
    msg.push_str("unknown CRNMAC2 record tag '");
    msg.push_str(tag);
    msg.push('\'');
    msg
}

fn parse_reply_body_start(text: &str, prefix: &str) -> Result<Option<usize>, String> {
    let Some(rest) = text.strip_prefix(prefix) else {
        return Ok(None);
    };
    let (len_str, body) = rest
        .split_once('\n')
        .ok_or_else(|| String::from("missing proc-macro reply length"))?;
    if len_str.is_empty()
        || len_str.len() > 7
        || !len_str.bytes().all(|b| b.is_ascii_digit())
        || (len_str.len() > 1 && len_str.starts_with('0'))
    {
        return Err(String::from("invalid proc-macro reply length"));
    }
    let len = len_str
        .parse::<usize>()
        .map_err(|_| String::from("invalid proc-macro reply length"))?;
    if len > MAX_REPLY_BYTES || body.len() != len {
        return Err(String::from(
            "proc-macro reply length mismatch or exceeds limit",
        ));
    }
    Ok(Some(text.len() - body.len()))
}

fn decode_reply(stdout: Vec<u8>) -> Result<DecodedReply, String> {
    let mut text = String::from_utf8(stdout)
        .map_err(|_| String::from("proc-macro reply is not valid UTF-8"))?;
    if let Some(body_start) = parse_reply_body_start(&text, "CRNMAC2\n")? {
        return Ok(DecodedReply::V2 {
            buf: text,
            body_start,
        });
    }
    if let Some(body_start) = parse_reply_body_start(&text, "CRNMAC1\n")? {
        text.drain(..body_start);
        return Ok(DecodedReply::V1(text));
    }
    Err(String::from("invalid proc-macro reply protocol"))
}

fn encode_request_into(
    out: &mut String,
    prefix: &str,
    slot: usize,
    attr: &str,
    input: &str,
) -> Result<(), String> {
    let mut slot_buf = [0u8; 20];
    let slot_dec = format_usize_dec(slot, &mut slot_buf);
    let mut attr_buf = [0u8; 20];
    let attr_dec = format_usize_dec(attr.len(), &mut attr_buf);
    let header_len = prefix
        .len()
        .saturating_add(2)
        .saturating_add(slot_dec.len())
        .saturating_add(1)
        .saturating_add(attr_dec.len())
        .saturating_add(1);
    let total = header_len
        .saturating_add(attr.len())
        .saturating_add(input.len());
    if total > MAX_REQUEST_BYTES {
        return Err(err_request_limit(total));
    }
    out.clear();
    if out.capacity() < total {
        out.reserve(total - out.len());
    }
    out.push_str(prefix);
    out.push_str("\n#");
    out.push_str(slot_dec);
    out.push('\n');
    out.push_str(attr_dec);
    out.push('\n');
    out.push_str(attr);
    out.push_str(input);
    Ok(())
}

fn invoke_worker_with_prefix(
    worker_path: &Path,
    prefix: &str,
    slot: usize,
    attr: &str,
    input: &str,
    payload: &mut String,
) -> Result<DecodedReply, String> {
    encode_request_into(payload, prefix, slot, attr, input)?;

    std::fs::write(REQ_FILE_PATH, payload.as_bytes()).map_err(|e| err_write_req(&e))?;
    let _guard = ReqFileGuard;

    let mut cmd = Command::new(worker_path);
    cmd.arg(REQ_ARG_PATH);
    cmd.env_clear();
    for &key in FORWARDED_ENV_KEYS {
        if let Ok(val) = std::env::var(key) {
            cmd.env(key, val);
        }
    }
    let output = cmd.output().map_err(|e| err_worker_run(worker_path, &e))?;
    if !output.status.success() || !output.stderr.is_empty() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let detail = stderr.trim();
        return Err(if detail.is_empty() {
            err_worker_exit(output.status)
        } else {
            String::from(detail)
        });
    }
    decode_reply(output.stdout)
}

fn invoke_worker(
    worker_path: &Path,
    slot: usize,
    attr: &str,
    input: &str,
) -> Result<DecodedReply, String> {
    let mut payload = String::new();
    match invoke_worker_with_prefix(worker_path, "CRNMAC2", slot, attr, input, &mut payload) {
        Ok(reply) => Ok(reply),
        Err(err) if err == "invalid protocol" => {
            invoke_worker_with_prefix(worker_path, "CRNMAC1", slot, attr, input, &mut payload)
        }
        Err(err) => Err(err),
    }
}

struct SpanTable {
    call_site: Span,
    def_site: Span,
    mixed_site: Span,
    caller: Span,
}

impl SpanTable {
    fn resolve(&self, code: u8) -> Result<Span, String> {
        match code {
            1 => Ok(self.call_site),
            2 => Ok(self.def_site),
            3 => Ok(self.mixed_site),
            4 => Ok(self.caller),
            _ => Err(err_with_usize(
                "invalid proc-macro span code ",
                usize::from(code),
            )),
        }
    }
}

struct V2Reader<'a> {
    rest: &'a str,
}

impl<'a> V2Reader<'a> {
    fn next_line(&mut self) -> Result<&'a str, String> {
        let (line, tail) = self
            .rest
            .split_once('\n')
            .ok_or_else(|| String::from("truncated CRNMAC2 token stream"))?;
        self.rest = tail;
        Ok(line)
    }

    fn take_exact(&mut self, len: usize) -> Result<&'a str, String> {
        let (chunk, tail) = self
            .rest
            .split_at_checked(len)
            .ok_or_else(|| String::from("truncated CRNMAC2 payload"))?;
        self.rest = tail;
        Ok(chunk)
    }

    fn eat_newline(&mut self) -> Result<(), String> {
        self.rest = self
            .rest
            .strip_prefix('\n')
            .ok_or_else(|| String::from("missing CRNMAC2 record terminator"))?;
        Ok(())
    }
}

fn parse_u8(tok: Option<&str>) -> Result<u8, String> {
    tok.ok_or_else(|| String::from("missing CRNMAC2 field"))?
        .parse::<u8>()
        .map_err(|_| String::from("invalid CRNMAC2 u8 field"))
}

fn parse_usize(tok: Option<&str>) -> Result<usize, String> {
    tok.ok_or_else(|| String::from("missing CRNMAC2 field"))?
        .parse::<usize>()
        .map_err(|_| String::from("invalid CRNMAC2 usize field"))
}

fn punct_kind(ch: u8) -> Result<tk::TokenKind, String> {
    Ok(match ch {
        b'=' => tk::Eq,
        b'<' => tk::Lt,
        b'>' => tk::Gt,
        b'!' => tk::Bang,
        b'~' => tk::Tilde,
        b'+' => tk::Plus,
        b'-' => tk::Minus,
        b'*' => tk::Star,
        b'/' => tk::Slash,
        b'%' => tk::Percent,
        b'^' => tk::Caret,
        b'&' => tk::And,
        b'|' => tk::Or,
        b'@' => tk::At,
        b'.' => tk::Dot,
        b',' => tk::Comma,
        b';' => tk::Semi,
        b':' => tk::Colon,
        b'#' => tk::Pound,
        b'$' => tk::Dollar,
        b'?' => tk::Question,
        b'\'' => tk::SingleQuote,
        _ => return Err(err_with_usize("invalid CRNMAC2 punct byte ", usize::from(ch))),
    })
}

fn decode_v2_items(
    ecx: &ExtCtxt<'_>,
    spans: &SpanTable,
    reader: &mut V2Reader<'_>,
    count: usize,
    depth: usize,
) -> Result<TokenStream, String> {
    if depth >= MAX_GROUP_DEPTH {
        return Err(String::from("CRNMAC2 group nesting exceeds limit"));
    }
    let mut stream = TokenStream::default();
    for _ in 0..count {
        let line = reader.next_line()?;
        let mut fields = line.split(' ');
        let tag = fields
            .next()
            .ok_or_else(|| String::from("empty CRNMAC2 record"))?;
        match tag {
            "G" => {
                let delim_tag = parse_u8(fields.next())?;
                let open = spans.resolve(parse_u8(fields.next())?)?;
                let close = spans.resolve(parse_u8(fields.next())?)?;
                let child_count = parse_usize(fields.next())?;
                if fields.next().is_some() {
                    return Err(String::from("trailing CRNMAC2 group fields"));
                }
                let delim = match delim_tag {
                    0 => tk::Delimiter::Parenthesis,
                    1 => tk::Delimiter::Brace,
                    2 => tk::Delimiter::Bracket,
                    3 => tk::Delimiter::Invisible(tk::InvisibleOrigin::ProcMacro),
                    _ => {
                        return Err(err_with_usize(
                            "invalid CRNMAC2 delimiter ",
                            usize::from(delim_tag),
                        ));
                    }
                };
                let inner = decode_v2_items(ecx, spans, reader, child_count, depth + 1)?;
                stream.push_tree_with_gluing(tokenstream::TokenTree::Delimited(
                    tokenstream::DelimSpan { open, close },
                    DelimSpacing::new(Spacing::Alone, Spacing::Alone),
                    delim,
                    inner,
                ));
            }
            "I" => {
                let span = spans.resolve(parse_u8(fields.next())?)?;
                let kind_tag = parse_u8(fields.next())?;
                let len = parse_usize(fields.next())?;
                if fields.next().is_some() {
                    return Err(String::from("trailing CRNMAC2 ident fields"));
                }
                let text = reader.take_exact(len)?;
                reader.eat_newline()?;
                let kind = match kind_tag {
                    0 => tk::IdentKind::Normal,
                    1 => tk::IdentKind::Raw,
                    2 => tk::IdentKind::ForcedKeyword,
                    _ => {
                        return Err(err_with_usize(
                            "invalid CRNMAC2 ident kind ",
                            usize::from(kind_tag),
                        ));
                    }
                };
                let sym = Symbol::intern(text);
                ecx.sess.psess.symbol_gallery.insert(sym, span);
                stream.push_tree_with_gluing(tokenstream::TokenTree::token_alone(
                    tk::Ident(sym, kind),
                    span,
                ));
            }
            "P" => {
                let span = spans.resolve(parse_u8(fields.next())?)?;
                let ch = parse_u8(fields.next())?;
                let joint = parse_u8(fields.next())?;
                if fields.next().is_some() {
                    return Err(String::from("trailing CRNMAC2 punct fields"));
                }
                let kind = punct_kind(ch)?;
                stream.push_tree_with_gluing(match joint {
                    0 => tokenstream::TokenTree::token_alone(kind, span),
                    1 => tokenstream::TokenTree::token_joint(kind, span),
                    _ => {
                        return Err(err_with_usize(
                            "invalid CRNMAC2 punct spacing ",
                            usize::from(joint),
                        ));
                    }
                });
            }
            "L" => {
                let span = spans.resolve(parse_u8(fields.next())?)?;
                let kind_tag = parse_u8(fields.next())?;
                let hashes = parse_u8(fields.next())?;
                let sym_len = parse_usize(fields.next())?;
                let suf_len = parse_usize(fields.next())?;
                if fields.next().is_some() {
                    return Err(String::from("trailing CRNMAC2 literal fields"));
                }
                let sym_text = reader.take_exact(sym_len)?;
                let suf_text = reader.take_exact(suf_len)?;
                reader.eat_newline()?;
                let lit_kind = match kind_tag {
                    0 => tk::Byte,
                    1 => tk::Char,
                    2 => tk::Integer,
                    3 => tk::Float,
                    4 => tk::Str,
                    5 => tk::StrRaw(hashes),
                    6 => tk::ByteStr,
                    7 => tk::ByteStrRaw(hashes),
                    8 => tk::CStr,
                    9 => tk::CStrRaw(hashes),
                    _ => {
                        return Err(err_with_usize(
                            "invalid CRNMAC2 literal kind ",
                            usize::from(kind_tag),
                        ));
                    }
                };
                let suffix = if suf_text.is_empty() {
                    None
                } else {
                    Some(Symbol::intern(suf_text))
                };
                if matches!(lit_kind, tk::Integer | tk::Float)
                    && let Some(unsigned) = sym_text.strip_prefix('-')
                {
                    let sym = Symbol::intern(unsigned);
                    stream.push_tree_with_gluing(tokenstream::TokenTree::token_joint_hidden(
                        tk::Minus,
                        span,
                    ));
                    stream.push_tree_with_gluing(tokenstream::TokenTree::token_alone(
                        tk::TokenKind::lit(lit_kind, sym, suffix),
                        span,
                    ));
                } else {
                    let sym = Symbol::intern(sym_text);
                    stream.push_tree_with_gluing(tokenstream::TokenTree::token_alone(
                        tk::TokenKind::lit(lit_kind, sym, suffix),
                        span,
                    ));
                }
            }
            _ => return Err(err_unknown_tag(tag)),
        }
    }
    Ok(stream)
}

fn cancel_diags_into_string(diags: Vec<Diag<'_>>) -> String {
    let mut messages = diags.into_iter().flat_map(Diag::cancel_into_message);
    let msg = messages
        .next()
        .unwrap_or_else(|| String::from("proc-macro expansion produced unparsable tokens"));
    messages.for_each(|_| ());
    msg
}

fn expand_to_stream(
    ecx: &mut ExtCtxt<'_>,
    worker_path: &Path,
    slot: usize,
    attr: &str,
    input: &str,
) -> Result<TokenStream, String> {
    let reply = invoke_worker(worker_path, slot, attr, input)?;
    let expn_data = ecx.current_expansion.id.expn_data();
    match reply {
        DecodedReply::V2 { buf, body_start } => {
            let spans = SpanTable {
                call_site: ecx.with_call_site_ctxt(expn_data.call_site),
                def_site: ecx.with_def_site_ctxt(expn_data.call_site),
                mixed_site: ecx.with_mixed_site_ctxt(expn_data.call_site),
                caller: expn_data.call_site,
            };
            let mut reader = V2Reader {
                rest: &buf[body_start..],
            };
            let root_count = parse_usize(Some(reader.next_line()?))?;
            let stream = decode_v2_items(ecx, &spans, &mut reader, root_count, 0)?;
            if !reader.rest.is_empty() {
                return Err(String::from("trailing bytes after CRNMAC2 token stream"));
            }
            Ok(stream)
        }
        DecodedReply::V1(expanded) => {
            let call_site = ecx.with_call_site_ctxt(expn_data.call_site);
            let file_name = FileName::proc_macro_source_code(&expanded);
            rustc_errors::catch_fatal_errors(|| {
                source_str_to_stream(&ecx.sess.psess, file_name, expanded, Some(call_site))
            })
            .map_err(|_| String::from("proc-macro expansion caused fatal parse error"))?
            .map_err(cancel_diags_into_string)
        }
    }
}

pub struct CranosBangProcMacro {
    pub worker_path: PathBuf,
    pub slot: usize,
}

impl expand_base::BangProcMacro for CranosBangProcMacro {
    fn expand(
        &self,
        ecx: &mut ExtCtxt<'_>,
        span: Span,
        input: TokenStream,
    ) -> Result<TokenStream, ErrorGuaranteed> {
        let input_src = pprust::tts_to_string(&input);
        expand_to_stream(ecx, &self.worker_path, self.slot, "", &input_src).map_err(|message| {
            ecx.dcx().emit_err(expand_diag::ProcMacroPanicked {
                span,
                message: Some(expand_diag::ProcMacroPanickedHelp { message }),
            })
        })
    }
}

pub struct CranosAttrProcMacro {
    pub worker_path: PathBuf,
    pub slot: usize,
}

impl expand_base::AttrProcMacro for CranosAttrProcMacro {
    fn expand(
        &self,
        ecx: &mut ExtCtxt<'_>,
        span: Span,
        annotation: TokenStream,
        annotated: TokenStream,
    ) -> Result<TokenStream, ErrorGuaranteed> {
        let attr_src = pprust::tts_to_string(&annotation);
        let input_src = pprust::tts_to_string(&annotated);
        expand_to_stream(ecx, &self.worker_path, self.slot, &attr_src, &input_src).map_err(
            |message| {
                ecx.dcx().emit_err(expand_diag::CustomAttributePanicked {
                    span,
                    message: Some(expand_diag::CustomAttributePanickedHelp { message }),
                })
            },
        )
    }
}

pub struct CranosDeriveProcMacro {
    pub worker_path: PathBuf,
    pub slot: usize,
}

impl MultiItemModifier for CranosDeriveProcMacro {
    fn expand(
        &self,
        ecx: &mut ExtCtxt<'_>,
        span: Span,
        _meta_item: &ast::MetaItem,
        item: Annotatable,
        _is_derive_const: bool,
    ) -> ExpandResult<Vec<Annotatable>, Annotatable> {
        let is_stmt = matches!(item, Annotatable::Stmt(..));
        let input_src = pprust::tts_to_string(&item.to_tokens());
        let output = match expand_to_stream(ecx, &self.worker_path, self.slot, "", &input_src) {
            Ok(stream) => stream,
            Err(message) => {
                ecx.dcx().emit_err(expand_diag::ProcMacroDerivePanicked {
                    span,
                    message: Some(expand_diag::ProcMacroDerivePanickedHelp { message }),
                });
                return ExpandResult::Ready(vec![]);
            }
        };

        let error_count_before = ecx.dcx().err_count();
        let mut parser = Parser::new(&ecx.sess.psess, output, Some("proc-macro derive"));
        let mut items = vec![];
        loop {
            match parser.parse_item(
                ForceCollect::No,
                if is_stmt {
                    AllowConstBlockItems::No
                } else {
                    AllowConstBlockItems::Yes
                },
            ) {
                Ok(None) => break,
                Ok(Some(item)) => {
                    if is_stmt {
                        items.push(Annotatable::Stmt(Box::new(ecx.stmt_item(span, item))));
                    } else {
                        items.push(Annotatable::Item(item));
                    }
                }
                Err(err) => {
                    err.emit();
                    break;
                }
            }
        }
        if ecx.dcx().err_count() > error_count_before {
            ecx.dcx().emit_err(expand_diag::ProcMacroDeriveTokens { span });
        }
        ExpandResult::Ready(items)
    }
}
