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
use rustc_ast::tokenstream::TokenStream;
use rustc_ast_pretty::pprust;
use rustc_errors::{Diag, ErrorGuaranteed};
use rustc_parse::parser::{AllowConstBlockItems, ForceCollect, Parser};
use rustc_parse::source_str_to_stream;
use rustc_span::{FileName, Span};

use crate::base::{self, Annotatable, ExpandResult, ExtCtxt, MultiItemModifier};
use crate::diagnostics;

const MAX_REQUEST_BYTES: usize = 512 * 1024;
const MAX_REPLY_BYTES: usize = 4000 * 1024;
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
    "OUT_DIR",
];

struct ReqFileGuard;

impl Drop for ReqFileGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_file(REQ_FILE_PATH);
    }
}

fn decode_reply(stdout: &[u8]) -> Result<String, String> {
    let text = std::str::from_utf8(stdout)
        .map_err(|_| String::from("proc-macro reply is not valid UTF-8"))?;
    let rest = text
        .strip_prefix("CRNMAC1\n")
        .ok_or_else(|| String::from("invalid proc-macro reply protocol"))?;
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

fn invoke_worker(
    worker_path: &Path,
    slot: usize,
    attr: &str,
    input: &str,
) -> Result<String, String> {
    let header = format!("CRNMAC1\n#{slot}\n{}\n", attr.len());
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
    let expanded = invoke_worker(worker_path, slot, attr, input)?;
    let expn_data = ecx.current_expansion.id.expn_data();
    let call_site = ecx.with_call_site_ctxt(expn_data.call_site);
    let file_name = FileName::proc_macro_source_code(&expanded);
    rustc_errors::catch_fatal_errors(|| {
        source_str_to_stream(&ecx.sess.psess, file_name, expanded, Some(call_site))
    })
    .map_err(|_| String::from("proc-macro expansion caused fatal parse error"))?
    .map_err(cancel_diags_into_string)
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
