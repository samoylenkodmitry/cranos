//! Isolated Ring-3 proc-macro execution for the native CranOS rustc host.
//!
//! Each expansion writes a bounded `CRNMAC1` token request into the compiler
//! workspace, spawns the verified static worker ELF via `SYS_SPAWN_WAIT` (which
//! the kernel runs in a fresh, read-only Ring-3 address space with no child
//! spawning), validates the `CRNMAC1` reply, and re-parses the expanded Rust
//! tokens with the invocation's call-site hygiene context.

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

use crate::base::{self, Annotatable, ExpandResult, ExtCtxt, MultiItemModifier};
use crate::diagnostics;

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
    V2(String),
}

fn decode_reply_payload(rest: &str) -> Result<String, String> {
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
        return Err(String::from("proc-macro reply length mismatch or exceeds limit"));
    }
    Ok(String::from(body))
}

fn decode_reply(stdout: &[u8]) -> Result<DecodedReply, String> {
    let text = std::str::from_utf8(stdout)
        .map_err(|_| String::from("proc-macro reply is not valid UTF-8"))?;
    if let Some(rest) = text.strip_prefix("CRNMAC2\n") {
        Ok(DecodedReply::V2(decode_reply_payload(rest)?))
    } else if let Some(rest) = text.strip_prefix("CRNMAC1\n") {
        Ok(DecodedReply::V1(decode_reply_payload(rest)?))
    } else {
        Err(String::from("invalid proc-macro reply protocol"))
    }
}

fn invoke_worker_with_prefix(
    worker_path: &Path,
    prefix: &str,
    slot: usize,
    attr: &str,
    input: &str,
) -> Result<DecodedReply, String> {
    let header = format!("{prefix}\n#{slot}\n{}\n", attr.len());
    let total = header.len() + attr.len() + input.len();
    if total > MAX_REQUEST_BYTES {
        return Err(format!(
            "proc-macro request ({total} bytes) exceeds {MAX_REQUEST_BYTES}-byte limit"
        ));
    }
    let mut payload = String::with_capacity(total);
    payload.push_str(&header);
    payload.push_str(attr);
    payload.push_str(input);

    std::fs::write(REQ_FILE_PATH, payload.as_bytes())
        .map_err(|e| format!("failed to write proc-macro request: {e}"))?;
    let _guard = ReqFileGuard;

    let mut cmd = Command::new(worker_path);
    cmd.arg(REQ_ARG_PATH);
    cmd.env_clear();
    for &key in FORWARDED_ENV_KEYS {
        if let Ok(val) = std::env::var(key) {
            cmd.env(key, val);
        }
    }
    let output = cmd
        .output()
        .map_err(|e| format!("proc-macro worker '{}' failed to run: {e}", worker_path.display()))?;
    if !output.status.success() || !output.stderr.is_empty() {
        let stderr = String::from_utf8_lossy(&output.stderr);
        let detail = stderr.trim();
        return Err(if detail.is_empty() {
            format!("proc-macro worker exited with {}", output.status)
        } else {
            String::from(detail)
        });
    }
    decode_reply(&output.stdout)
}

fn invoke_worker(
    worker_path: &Path,
    slot: usize,
    attr: &str,
    input: &str,
) -> Result<DecodedReply, String> {
    match invoke_worker_with_prefix(worker_path, "CRNMAC2", slot, attr, input) {
        Ok(reply) => Ok(reply),
        Err(err) if err == "invalid protocol" => {
            invoke_worker_with_prefix(worker_path, "CRNMAC1", slot, attr, input)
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
            _ => Err(format!("invalid proc-macro span code {code}")),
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
        _ => return Err(format!("invalid CRNMAC2 punct byte {ch}")),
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
                    _ => return Err(format!("invalid CRNMAC2 delimiter {delim_tag}")),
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
                    _ => return Err(format!("invalid CRNMAC2 ident kind {kind_tag}")),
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
                    _ => return Err(format!("invalid CRNMAC2 punct spacing {joint}")),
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
                    _ => return Err(format!("invalid CRNMAC2 literal kind {kind_tag}")),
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
            _ => return Err(format!("unknown CRNMAC2 record tag '{tag}'")),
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
        DecodedReply::V2(body) => {
            let spans = SpanTable {
                call_site: ecx.with_call_site_ctxt(expn_data.call_site),
                def_site: ecx.with_def_site_ctxt(expn_data.call_site),
                mixed_site: ecx.with_mixed_site_ctxt(expn_data.call_site),
                caller: expn_data.call_site,
            };
            let mut reader = V2Reader { rest: &body };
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

impl base::BangProcMacro for CranosBangProcMacro {
    fn expand(
        &self,
        ecx: &mut ExtCtxt<'_>,
        span: Span,
        input: TokenStream,
    ) -> Result<TokenStream, ErrorGuaranteed> {
        let input_src = pprust::tts_to_string(&input);
        expand_to_stream(ecx, &self.worker_path, self.slot, "", &input_src).map_err(|message| {
            ecx.dcx().emit_err(diagnostics::ProcMacroPanicked {
                span,
                message: Some(diagnostics::ProcMacroPanickedHelp { message }),
            })
        })
    }
}

pub struct CranosAttrProcMacro {
    pub worker_path: PathBuf,
    pub slot: usize,
}

impl base::AttrProcMacro for CranosAttrProcMacro {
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
                ecx.dcx().emit_err(diagnostics::CustomAttributePanicked {
                    span,
                    message: Some(diagnostics::CustomAttributePanickedHelp { message }),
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
                ecx.dcx().emit_err(diagnostics::ProcMacroDerivePanicked {
                    span,
                    message: Some(diagnostics::ProcMacroDerivePanickedHelp { message }),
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
            ecx.dcx().emit_err(diagnostics::ProcMacroDeriveTokens { span });
        }
        ExpandResult::Ready(items)
    }
}
