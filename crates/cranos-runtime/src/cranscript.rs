#![forbid(unsafe_code)]
//! Pure-safe CranScript parser, revision-keyed parse-once cache, explicit hosted
//! effect providers, resource-bounded evaluator, and side-effect-free preview sandbox.
//!
//! Hosted execution (`exec_program_hosted`, `exec_function_hosted`,
//! `invoke_closure_hosted`, and [`HostedCranScriptEvaluator`]) NEVER falls through
//! to the general bare-metal systems interpreter. Every non-pure effect must be
//! resolved through an explicit [`HostedEffectProvider`] or fail closed immediately.

use alloc::borrow::Cow;
use alloc::boxed::Box;
use alloc::rc::Rc;
use alloc::string::String;
use alloc::sync::Arc;
use alloc::vec;
use alloc::vec::Vec;
use core::cell::Cell;

use crate::compose_shell_files_hotpath::{parse_compose_sensor_key, write_compose_cell_key_into};
use crate::generated_app::{
    AppEvaluator, AppHost, AppId, AppRights, AppStateSnapshot, EvaluatedFrame, PlacedSemanticNode,
    PreviewDiagnostic, PreviewServices, RevisionId, SemanticRect, SemanticRole, StateValue,
    authorize_intrinsic_into, is_ambient_denied_primitive,
};
use crate::kernel_compose_vfs_nvqwen_hotpath::{
    write_compose_action_grant_err_into, write_compose_control_not_found_into,
    write_compose_sensor_grant_err_into, write_compose_unknown_sensor_into,
};
use crate::kernel_gpu_vulkan_livewin_hotpath::format_debug_err;
use crate::kernel_pass3_drv_script_tools_cfg_hotpath::{
    CowFuncTable, build_closure_scopes, flatten_scopes_into,
};
use crate::kernel_tools_cranscript_snaphost_hotpath::{
    format_parser_expected_err, write_host_field_err_into, write_host_method_err_into,
    write_quoted_suffix_err_into, write_unknown_script_fn_err_into,
};
use crate::kernel_tools_devloop_zim_hotpath::{
    write_index_oob_err_into, write_step_limit_err_into, write_undefined_var_err_into,
    write_unexpected_char_err_into, write_unknown_control_err_into,
};
use crate::lifecycle::{ActionId, InstanceId};
use crate::openai_sse::push_u64_dec;
use crate::tasks::{ActionCaller, Sensor};
use crate::tool_json_hotpath::{
    parse_underscored_f64, parse_underscored_i64_or_u64, parse_underscored_u64_radix,
    write_cranscript_float_into, write_i64_dec_into,
};
use crate::tools_script_mload_hotpath::{
    append_cranscript_print_line_into, write_cranscript_hex_into,
};
use crate::ui_frame_hotpath::write_prefixed_u64_into;

/// Built-in declarative UI constructors recognized by static control validation.
pub const COMPOSE_CONTROL_CONSTRUCTORS: &[&str] = &[
    "Modifier",
    "TextStyle",
    "Column",
    "Row",
    "Box",
    "Card",
    "Surface",
    "Spacer",
    "Divider",
    "Text",
    "Button",
    "TextField",
    "ProgressBar",
    "Slider",
    "Switch",
    "Checkbox",
    "Canvas",
    "ShaderRect",
    "LazyColumn",
];

const VAL_UNIT_BYTES: usize = 32;
const DEFAULT_CACHE_CAPACITY: usize = 64;

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

fn push_resource_err(kind: &str, limit: usize) -> String {
    let mut msg = String::with_capacity(kind.len() + 36);
    msg.push_str("[resource_limit] ");
    msg.push_str(kind);
    msg.push_str(" (limit ");
    push_u64_dec(&mut msg, limit as u64);
    msg.push(')');
    msg
}

fn push_unhandled_hosted_effect_err(name: &str) -> String {
    let mut msg = String::with_capacity(64 + name.len());
    msg.push_str("[hosted:effect] unhandled hosted effect '");
    msg.push_str(name);
    msg.push_str("' (no explicit provider)");
    msg
}

fn push_denied_ambient_err(name: &str) -> String {
    let mut msg = String::with_capacity(88 + name.len());
    msg.push_str("[preview:rights] permission denied: '");
    msg.push_str(name);
    msg.push_str("' has no ambient hardware or storage authority");
    msg
}

// ============================================================================
// Resource Limits & Shared Budget
// ============================================================================

/// Hard resource limits enforced during CranScript evaluation and preview.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ResourceLimits {
    pub max_steps: usize,
    pub max_call_depth: usize,
    pub max_list_len: usize,
    pub max_string_bytes: usize,
    pub max_memory_bytes: usize,
    pub max_output_bytes: usize,
}

impl ResourceLimits {
    /// Default limits for a live hosted composition frame.
    pub const fn hosted_frame() -> Self {
        Self {
            max_steps: 100_000,
            max_call_depth: 32,
            max_list_len: 4_096,
            max_string_bytes: 65_536,
            max_memory_bytes: 512 * 1024,
            max_output_bytes: 4_096,
        }
    }

    /// Default limits for a hosted interaction or action callback.
    pub const fn hosted_event() -> Self {
        Self {
            max_steps: 50_000,
            max_call_depth: 32,
            max_list_len: 4_096,
            max_string_bytes: 65_536,
            max_memory_bytes: 256 * 1024,
            max_output_bytes: 4_096,
        }
    }

    /// Default limits for a hosted Canvas draw callback.
    pub const fn hosted_draw() -> Self {
        Self {
            max_steps: 40_000,
            max_call_depth: 24,
            max_list_len: 1_024,
            max_string_bytes: 16_384,
            max_memory_bytes: 128 * 1024,
            max_output_bytes: 0,
        }
    }

    /// Tight limits for isolated candidate previews.
    pub const fn preview() -> Self {
        Self {
            max_steps: 50_000,
            max_call_depth: 24,
            max_list_len: 2_048,
            max_string_bytes: 32_768,
            max_memory_bytes: 256 * 1024,
            max_output_bytes: 4_096,
        }
    }

    /// Higher limits for explicit bare-metal `/script` systems execution.
    pub const fn systems_kernel() -> Self {
        Self {
            max_steps: 2_000_000,
            max_call_depth: 32,
            max_list_len: 65_536,
            max_string_bytes: 512 * 1024,
            max_memory_bytes: 16 * 1024 * 1024,
            max_output_bytes: 3_200,
        }
    }
}

/// Shared execution budget accounting steps, recursion depth, and memory growth
/// across top-level calls and nested hosted closures.
#[derive(Debug)]
pub struct ResourceBudget {
    limits: ResourceLimits,
    steps: Cell<usize>,
    depth: Cell<usize>,
    memory_bytes: Cell<usize>,
}

impl ResourceBudget {
    /// Creates a fresh zeroed budget with the given [`ResourceLimits`].
    pub fn new(limits: ResourceLimits) -> Self {
        Self {
            limits,
            steps: Cell::new(0),
            depth: Cell::new(0),
            memory_bytes: Cell::new(0),
        }
    }

    /// Returns the configured limits.
    #[inline]
    pub fn limits(&self) -> ResourceLimits {
        self.limits
    }

    /// Resets step, depth, and memory counters for a new frame or callback.
    #[inline]
    pub fn reset(&self) {
        self.steps.set(0);
        self.depth.set(0);
        self.memory_bytes.set(0);
    }

    /// Resets the step counter alone (used by interactive systems framebuffer loops).
    #[inline]
    pub fn reset_steps(&self) {
        self.steps.set(0);
    }

    /// Returns steps consumed so far.
    #[inline]
    pub fn steps(&self) -> usize {
        self.steps.get()
    }

    /// Returns estimated memory bytes accounted so far.
    #[inline]
    pub fn memory_bytes(&self) -> usize {
        self.memory_bytes.get()
    }

    /// Returns current nested call depth.
    #[inline]
    pub fn depth(&self) -> usize {
        self.depth.get()
    }

    #[inline]
    fn charge_step(&self) -> Result<usize, String> {
        let next = self.steps.get().saturating_add(1);
        self.steps.set(next);
        if next > self.limits.max_steps {
            let mut msg = String::new();
            write_step_limit_err_into(&mut msg, self.limits.max_steps);
            return Err(msg);
        }
        Ok(next)
    }

    #[inline]
    fn charge_memory(&self, bytes: usize) -> Result<(), String> {
        if bytes == 0 {
            return Ok(());
        }
        let next = self.memory_bytes.get().saturating_add(bytes);
        if next > self.limits.max_memory_bytes {
            return Err(push_resource_err(
                "memory budget exceeded",
                self.limits.max_memory_bytes,
            ));
        }
        self.memory_bytes.set(next);
        Ok(())
    }

    #[inline]
    fn release_memory(&self, bytes: usize) {
        self.memory_bytes
            .set(self.memory_bytes.get().saturating_sub(bytes));
    }

    #[inline]
    fn check_string_len(&self, len: usize) -> Result<(), String> {
        if len > self.limits.max_string_bytes {
            return Err(push_resource_err(
                "string size limit exceeded",
                self.limits.max_string_bytes,
            ));
        }
        self.charge_memory(len)
    }

    #[inline]
    fn check_list_len(&self, len: usize) -> Result<(), String> {
        if len > self.limits.max_list_len {
            return Err(push_resource_err(
                "list length limit exceeded",
                self.limits.max_list_len,
            ));
        }
        self.charge_memory(len.saturating_mul(VAL_UNIT_BYTES))
    }

    #[inline]
    fn enter_call(&self) -> Result<(), String> {
        let next = self.depth.get().saturating_add(1);
        if next > self.limits.max_call_depth {
            return Err(String::from("recursion depth exceeded"));
        }
        self.depth.set(next);
        Ok(())
    }

    #[inline]
    fn leave_call(&self) {
        self.depth.set(self.depth.get().saturating_sub(1));
    }
}

// ============================================================================
// Lexer, Parser & Immutable Send+Sync AST (`ScriptProgram`)
// ============================================================================

#[derive(Clone, Debug, PartialEq)]
enum Tok<'a> {
    Int(i64),
    Float(f64),
    Str(Cow<'a, str>),
    Ident(&'a str),
    KwLet,
    KwFn,
    KwIf,
    KwElse,
    KwWhile,
    KwFor,
    KwIn,
    KwReturn,
    KwBreak,
    KwContinue,
    KwTrue,
    KwFalse,
    KwNull,
    LParen,
    RParen,
    LBrace,
    RBrace,
    LBracket,
    RBracket,
    Comma,
    Semi,
    Dot,
    DotDot,
    Plus,
    Minus,
    Star,
    Slash,
    PlusEq,
    MinusEq,
    StarEq,
    SlashEq,
    Percent,
    Amp,
    Pipe,
    Caret,
    Shl,
    Shr,
    AndAnd,
    OrOr,
    Bang,
    Eq,
    EqEq,
    BangEq,
    Lt,
    Le,
    Gt,
    Ge,
    Eof,
}

fn lex<'a>(src: &'a str) -> Result<Vec<Tok<'a>>, String> {
    let b = src.as_bytes();
    let mut i = 0usize;
    let mut out = Vec::with_capacity(b.len() / 4 + 4);
    while i < b.len() {
        let c = b[i];
        if c.is_ascii_whitespace() {
            i += 1;
            continue;
        }
        if c == b'/' && b.get(i + 1) == Some(&b'/') {
            while i < b.len() && b[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if c == b'#' {
            while i < b.len() && b[i] != b'\n' {
                i += 1;
            }
            continue;
        }
        if c == b'"' || c == b'\'' {
            let q = c;
            i += 1;
            let fast_start = i;
            while i < b.len() && b[i] != q && b[i] != b'\\' {
                i += 1;
            }
            if i < b.len() && b[i] == q {
                out.push(Tok::Str(Cow::Borrowed(&src[fast_start..i])));
                i += 1;
                continue;
            }
            let mut s = String::with_capacity((i - fast_start) + 16);
            if i > fast_start {
                s.push_str(&src[fast_start..i]);
            }
            while i < b.len() && b[i] != q {
                if b[i] == b'\\' && i + 1 < b.len() {
                    i += 1;
                    match b[i] {
                        b'n' => s.push('\n'),
                        b'r' => s.push('\r'),
                        b't' => s.push('\t'),
                        b'\\' => s.push('\\'),
                        b'"' => s.push('"'),
                        b'\'' => s.push('\''),
                        other => s.push(other as char),
                    }
                    i += 1;
                } else {
                    let span_start = i;
                    while i < b.len() && b[i] != q && b[i] != b'\\' {
                        i += 1;
                    }
                    s.push_str(&src[span_start..i]);
                }
            }
            if i >= b.len() {
                return Err(String::from("unterminated string literal"));
            }
            i += 1;
            out.push(Tok::Str(Cow::Owned(s)));
            continue;
        }
        if c == b'0' && matches!(b.get(i + 1), Some(b'x' | b'X' | b'b' | b'B')) {
            let radix = if matches!(b[i + 1], b'x' | b'X') {
                16
            } else {
                2
            };
            i += 2;
            let start = i;
            while i < b.len()
                && (b[i] == b'_'
                    || (radix == 16 && b[i].is_ascii_hexdigit())
                    || (radix == 2 && (b[i] == b'0' || b[i] == b'1')))
            {
                i += 1;
            }
            let v = parse_underscored_u64_radix(&src[start..i], radix)
                .ok_or_else(|| String::from("invalid hex/bin literal"))?;
            out.push(Tok::Int(v as i64));
            continue;
        }
        if c.is_ascii_digit() {
            let start = i;
            let mut is_float = false;
            while i < b.len() && (b[i].is_ascii_digit() || b[i] == b'_') {
                i += 1;
            }
            if i < b.len() && b[i] == b'.' && b.get(i + 1).is_some_and(|n| n.is_ascii_digit()) {
                is_float = true;
                i += 1;
                while i < b.len() && (b[i].is_ascii_digit() || b[i] == b'_') {
                    i += 1;
                }
            }
            let raw = &src[start..i];
            if is_float {
                let v = parse_underscored_f64(raw).ok_or_else(|| String::from("bad float"))?;
                out.push(Tok::Float(v));
            } else {
                let v =
                    parse_underscored_i64_or_u64(raw).ok_or_else(|| String::from("bad integer"))?;
                out.push(Tok::Int(v));
            }
            continue;
        }
        if c.is_ascii_alphabetic() || c == b'_' {
            let start = i;
            while i < b.len() && (b[i].is_ascii_alphanumeric() || b[i] == b'_') {
                i += 1;
            }
            let ident = &src[start..i];
            let tok = match ident {
                "let" | "var" => Tok::KwLet,
                "fn" | "def" | "function" => Tok::KwFn,
                "if" => Tok::KwIf,
                "else" => Tok::KwElse,
                "while" => Tok::KwWhile,
                "for" => Tok::KwFor,
                "in" => Tok::KwIn,
                "return" => Tok::KwReturn,
                "break" => Tok::KwBreak,
                "continue" => Tok::KwContinue,
                "true" => Tok::KwTrue,
                "false" => Tok::KwFalse,
                "null" | "none" => Tok::KwNull,
                _ => Tok::Ident(ident),
            };
            out.push(tok);
            continue;
        }
        let next = b.get(i + 1).copied();
        let (tok, adv) = match (c, next) {
            (b'.', Some(b'.')) => (Tok::DotDot, 2),
            (b'.', _) => (Tok::Dot, 1),
            (b'=', Some(b'=')) => (Tok::EqEq, 2),
            (b'!', Some(b'=')) => (Tok::BangEq, 2),
            (b'<', Some(b'=')) => (Tok::Le, 2),
            (b'>', Some(b'=')) => (Tok::Ge, 2),
            (b'<', Some(b'<')) => (Tok::Shl, 2),
            (b'>', Some(b'>')) => (Tok::Shr, 2),
            (b'&', Some(b'&')) => (Tok::AndAnd, 2),
            (b'|', Some(b'|')) => (Tok::OrOr, 2),
            (b'+', Some(b'=')) => (Tok::PlusEq, 2),
            (b'-', Some(b'=')) => (Tok::MinusEq, 2),
            (b'*', Some(b'=')) => (Tok::StarEq, 2),
            (b'/', Some(b'=')) => (Tok::SlashEq, 2),
            (b'(', _) => (Tok::LParen, 1),
            (b')', _) => (Tok::RParen, 1),
            (b'{', _) => (Tok::LBrace, 1),
            (b'}', _) => (Tok::RBrace, 1),
            (b'[', _) => (Tok::LBracket, 1),
            (b']', _) => (Tok::RBracket, 1),
            (b',', _) => (Tok::Comma, 1),
            (b';', _) => (Tok::Semi, 1),
            (b'+', _) => (Tok::Plus, 1),
            (b'-', _) => (Tok::Minus, 1),
            (b'*', _) => (Tok::Star, 1),
            (b'/', _) => (Tok::Slash, 1),
            (b'%', _) => (Tok::Percent, 1),
            (b'&', _) => (Tok::Amp, 1),
            (b'|', _) => (Tok::Pipe, 1),
            (b'^', _) => (Tok::Caret, 1),
            (b'!', _) => (Tok::Bang, 1),
            (b'=', _) => (Tok::Eq, 1),
            (b'<', _) => (Tok::Lt, 1),
            (b'>', _) => (Tok::Gt, 1),
            _ => {
                let mut msg = String::new();
                write_unexpected_char_err_into(&mut msg, c as char);
                return Err(msg);
            }
        };
        out.push(tok);
        i += adv;
    }
    out.push(Tok::Eof);
    Ok(out)
}

#[derive(Clone, Copy, Debug)]
enum BinOp {
    Add,
    Sub,
    Mul,
    Div,
    Mod,
    BitAnd,
    BitOr,
    BitXor,
    Shl,
    Shr,
    Eq,
    Ne,
    Lt,
    Le,
    Gt,
    Ge,
    And,
    Or,
}

#[derive(Clone, Copy, Debug)]
enum UnOp {
    Neg,
    Not,
}

#[derive(Clone, Debug)]
enum Expr {
    Int(i64),
    Float(f64),
    Str(String),
    Bool(bool),
    Null,
    Var(String),
    List(Vec<Expr>),
    Index(Box<Expr>, Box<Expr>),
    Unary(UnOp, Box<Expr>),
    Binary(BinOp, Box<Expr>, Box<Expr>),
    Call(String, Vec<Expr>),
    MethodCall(Box<Expr>, String, Vec<Expr>),
    Field(Box<Expr>, String),
    Closure(Arc<Vec<String>>, Arc<Vec<Stmt>>),
    If(Box<Expr>, Vec<Stmt>, Vec<Stmt>),
}

impl Expr {
    #[inline]
    fn is_side_effect_free(&self) -> bool {
        match self {
            Expr::Int(_)
            | Expr::Float(_)
            | Expr::Str(_)
            | Expr::Bool(_)
            | Expr::Null
            | Expr::Var(_) => true,
            Expr::Unary(_, inner) => inner.is_side_effect_free(),
            Expr::Binary(_, lhs, rhs) => lhs.is_side_effect_free() && rhs.is_side_effect_free(),
            _ => false,
        }
    }
}

#[derive(Clone, Debug)]
enum Stmt {
    Let(String, Expr),
    Assign(String, Expr),
    IndexAssign(String, Expr, Expr),
    Expr(Expr),
    If(Expr, Vec<Stmt>, Vec<Stmt>),
    While(Expr, Vec<Stmt>),
    ForRange(String, Expr, Expr, Vec<Stmt>),
    FnDef(String, Arc<Vec<String>>, Arc<Vec<Stmt>>),
    Return(Option<Expr>),
    Break,
    Continue,
}

/// Immutable, `Send + Sync` parsed CranScript AST suitable for revision-keyed caching.
#[derive(Clone, Debug)]
pub struct ScriptProgram {
    stmts: Arc<Vec<Stmt>>,
    source_hash: u64,
    source_len: usize,
}

impl ScriptProgram {
    /// Returns the number of top-level statements in this program.
    pub fn stmt_count(&self) -> usize {
        self.stmts.len()
    }

    /// Returns the 64-bit content hash computed at parse time.
    pub fn source_hash(&self) -> u64 {
        self.source_hash
    }

    /// Returns the byte length of the parsed source text.
    pub fn source_len(&self) -> usize {
        self.source_len
    }

    /// Returns `true` if a top-level function named `name` is declared.
    pub fn has_function(&self, name: &str) -> bool {
        self.stmts
            .iter()
            .any(|st| matches!(st, Stmt::FnDef(n, _, _) if n == name))
    }

    /// Validates that every direct PascalCase constructor call is either locally bound
    /// or listed in `known`, without executing any statement.
    pub fn check_constructors(&self, known: &[&str]) -> Result<(), String> {
        #[derive(Default)]
        struct Names<'a> {
            bound: Vec<&'a str>,
            called: Vec<&'a str>,
        }
        impl<'a> Names<'a> {
            fn insert_bound(&mut self, name: &'a str) {
                if !self.bound.contains(&name) {
                    self.bound.push(name);
                }
            }
            fn insert_called(&mut self, name: &'a str) {
                if !self.called.contains(&name) {
                    self.called.push(name);
                }
            }
            fn block(&mut self, body: &'a [Stmt]) {
                for stmt in body {
                    match stmt {
                        Stmt::FnDef(name, args, body) => {
                            self.insert_bound(name);
                            for arg in args.iter() {
                                self.insert_bound(arg.as_str());
                            }
                            self.block(body);
                        }
                        Stmt::Let(name, e) | Stmt::Assign(name, e) => {
                            self.insert_bound(name);
                            self.expr(e);
                        }
                        Stmt::Expr(e) | Stmt::Return(Some(e)) => self.expr(e),
                        Stmt::IndexAssign(_, a, b) => {
                            self.expr(a);
                            self.expr(b);
                        }
                        Stmt::If(e, a, b) => {
                            self.expr(e);
                            self.block(a);
                            self.block(b);
                        }
                        Stmt::While(e, body) => {
                            self.expr(e);
                            self.block(body);
                        }
                        Stmt::ForRange(_, a, b, body) => {
                            self.expr(a);
                            self.expr(b);
                            self.block(body);
                        }
                        Stmt::Return(None) | Stmt::Break | Stmt::Continue => {}
                    }
                }
            }
            fn expr(&mut self, expr: &'a Expr) {
                match expr {
                    Expr::Call(name, args) => {
                        if name.starts_with(|c: char| c.is_ascii_uppercase()) {
                            self.insert_called(name);
                        }
                        for e in args {
                            self.expr(e);
                        }
                    }
                    Expr::MethodCall(receiver, _, args) => {
                        self.expr(receiver);
                        for e in args {
                            self.expr(e);
                        }
                    }
                    Expr::List(items) => {
                        for e in items {
                            self.expr(e);
                        }
                    }
                    Expr::Closure(params, body) => {
                        for p in params.iter() {
                            self.insert_bound(p.as_str());
                        }
                        self.block(body);
                    }
                    Expr::Unary(_, e) | Expr::Field(e, _) => self.expr(e),
                    Expr::Index(a, b) | Expr::Binary(_, a, b) => {
                        self.expr(a);
                        self.expr(b);
                    }
                    Expr::If(e, a, b) => {
                        self.expr(e);
                        self.block(a);
                        self.block(b);
                    }
                    Expr::Var(_)
                    | Expr::Int(_)
                    | Expr::Float(_)
                    | Expr::Str(_)
                    | Expr::Bool(_)
                    | Expr::Null => {}
                }
            }
        }
        let mut names = Names::default();
        names.block(&self.stmts);
        for name in &names.called {
            if !names.bound.contains(name) && !known.contains(name) {
                let mut msg = String::with_capacity(32 + name.len());
                write_unknown_control_err_into(&mut msg, name);
                return Err(msg);
            }
        }
        Ok(())
    }
}

struct Parser<'a> {
    toks: Vec<Tok<'a>>,
    pos: usize,
    depth: usize,
}

const MAX_PARSE_DEPTH: usize = 64;

impl<'a> Parser<'a> {
    fn peek(&self) -> &Tok<'a> {
        self.toks.get(self.pos).unwrap_or(&Tok::Eof)
    }

    #[inline]
    fn bump(&mut self) {
        if self.pos < self.toks.len() {
            self.pos += 1;
        }
    }

    fn eat(&mut self, want: &Tok<'a>) -> bool {
        if self.peek() == want {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn expect(&mut self, want: &Tok<'a>) -> Result<(), String> {
        if self.eat(want) {
            Ok(())
        } else {
            Err(format_parser_expected_err(want, self.peek()))
        }
    }

    fn expect_ident(&mut self) -> Result<String, String> {
        match *self.peek() {
            Tok::Ident(s) => {
                self.pos += 1;
                Ok(String::from(s))
            }
            ref other => Err(format_debug_err("expected identifier, got ", other)),
        }
    }

    fn enter(&mut self) -> Result<(), String> {
        if self.depth >= MAX_PARSE_DEPTH {
            return Err(String::from("parser nesting depth exceeded"));
        }
        self.depth += 1;
        Ok(())
    }

    fn leave(&mut self) {
        self.depth = self.depth.saturating_sub(1);
    }

    fn parse_program(&mut self) -> Result<Vec<Stmt>, String> {
        let mut stmts = Vec::new();
        while *self.peek() != Tok::Eof {
            while self.eat(&Tok::Semi) {}
            if *self.peek() == Tok::Eof {
                break;
            }
            stmts.push(self.parse_stmt()?);
        }
        Ok(stmts)
    }

    fn parse_block(&mut self) -> Result<Vec<Stmt>, String> {
        self.enter()?;
        let res = (|| {
            self.expect(&Tok::LBrace)?;
            let mut stmts = Vec::new();
            while *self.peek() != Tok::RBrace && *self.peek() != Tok::Eof {
                while self.eat(&Tok::Semi) {}
                if *self.peek() == Tok::RBrace {
                    break;
                }
                stmts.push(self.parse_stmt()?);
            }
            self.expect(&Tok::RBrace)?;
            Ok(stmts)
        })();
        self.leave();
        res
    }

    fn parse_stmt(&mut self) -> Result<Stmt, String> {
        match self.peek() {
            Tok::KwLet => {
                self.bump();
                let name = self.expect_ident()?;
                self.expect(&Tok::Eq)?;
                let e = self.parse_expr()?;
                self.eat(&Tok::Semi);
                Ok(Stmt::Let(name, e))
            }
            Tok::KwFn => {
                self.bump();
                let name = self.expect_ident()?;
                self.expect(&Tok::LParen)?;
                let mut params = Vec::new();
                while *self.peek() != Tok::RParen && *self.peek() != Tok::Eof {
                    params.push(self.expect_ident()?);
                    if !self.eat(&Tok::Comma) {
                        break;
                    }
                }
                self.expect(&Tok::RParen)?;
                let body = self.parse_block()?;
                Ok(Stmt::FnDef(name, Arc::new(params), Arc::new(body)))
            }
            Tok::KwIf => {
                self.bump();
                let cond = self.parse_expr()?;
                let then_b = self.parse_block()?;
                let else_b = if self.eat(&Tok::KwElse) {
                    if *self.peek() == Tok::KwIf {
                        vec![self.parse_stmt()?]
                    } else {
                        self.parse_block()?
                    }
                } else {
                    Vec::new()
                };
                Ok(Stmt::If(cond, then_b, else_b))
            }
            Tok::KwWhile => {
                self.bump();
                let cond = self.parse_expr()?;
                let body = self.parse_block()?;
                Ok(Stmt::While(cond, body))
            }
            Tok::KwFor => {
                self.bump();
                let var = self.expect_ident()?;
                self.expect(&Tok::KwIn)?;
                let start = self.parse_expr()?;
                self.expect(&Tok::DotDot)?;
                let end = self.parse_expr()?;
                let body = self.parse_block()?;
                Ok(Stmt::ForRange(var, start, end, body))
            }
            Tok::KwReturn => {
                self.bump();
                if matches!(self.peek(), Tok::Semi | Tok::RBrace | Tok::Eof) {
                    self.eat(&Tok::Semi);
                    Ok(Stmt::Return(None))
                } else {
                    let e = self.parse_expr()?;
                    self.eat(&Tok::Semi);
                    Ok(Stmt::Return(Some(e)))
                }
            }
            Tok::KwBreak => {
                self.bump();
                self.eat(&Tok::Semi);
                Ok(Stmt::Break)
            }
            Tok::KwContinue => {
                self.bump();
                self.eat(&Tok::Semi);
                Ok(Stmt::Continue)
            }
            Tok::Ident(_) => {
                let compound_op = match self.toks.get(self.pos + 1) {
                    Some(Tok::PlusEq) => Some(BinOp::Add),
                    Some(Tok::MinusEq) => Some(BinOp::Sub),
                    Some(Tok::StarEq) => Some(BinOp::Mul),
                    Some(Tok::SlashEq) => Some(BinOp::Div),
                    _ => None,
                };
                if let Some(op) = compound_op {
                    let name = self.expect_ident()?;
                    self.pos += 1;
                    let rhs = self.parse_expr()?;
                    self.eat(&Tok::Semi);
                    let lhs = Expr::Var(name.clone());
                    return Ok(Stmt::Assign(
                        name,
                        Expr::Binary(op, Box::new(lhs), Box::new(rhs)),
                    ));
                }
                if self.toks.get(self.pos + 1) == Some(&Tok::Eq) {
                    let name = self.expect_ident()?;
                    self.pos += 1;
                    let e = self.parse_expr()?;
                    self.eat(&Tok::Semi);
                    return Ok(Stmt::Assign(name, e));
                }
                if self.toks.get(self.pos + 1) == Some(&Tok::LBracket) {
                    let save = self.pos;
                    self.pos += 2;
                    let idx_e = self.parse_expr()?;
                    if self.eat(&Tok::RBracket) {
                        if self.eat(&Tok::Eq) {
                            let name = match &self.toks[save] {
                                Tok::Ident(s) => String::from(*s),
                                _ => unreachable!(),
                            };
                            let val_e = self.parse_expr()?;
                            self.eat(&Tok::Semi);
                            return Ok(Stmt::IndexAssign(name, idx_e, val_e));
                        }
                        let idx_op = match self.peek() {
                            Tok::PlusEq => Some(BinOp::Add),
                            Tok::MinusEq => Some(BinOp::Sub),
                            Tok::StarEq => Some(BinOp::Mul),
                            Tok::SlashEq => Some(BinOp::Div),
                            _ => None,
                        };
                        if let Some(op) = idx_op {
                            let name = match &self.toks[save] {
                                Tok::Ident(s) => String::from(*s),
                                _ => unreachable!(),
                            };
                            self.bump();
                            let rhs = self.parse_expr()?;
                            self.eat(&Tok::Semi);
                            let cur = Expr::Index(
                                Box::new(Expr::Var(name.clone())),
                                Box::new(idx_e.clone()),
                            );
                            return Ok(Stmt::IndexAssign(
                                name,
                                idx_e,
                                Expr::Binary(op, Box::new(cur), Box::new(rhs)),
                            ));
                        }
                    }
                    self.pos = save;
                }
                let e = self.parse_expr()?;
                self.eat(&Tok::Semi);
                Ok(Stmt::Expr(e))
            }
            _ => {
                let e = self.parse_expr()?;
                self.eat(&Tok::Semi);
                Ok(Stmt::Expr(e))
            }
        }
    }

    fn parse_expr(&mut self) -> Result<Expr, String> {
        self.enter()?;
        let res = self.parse_or();
        self.leave();
        res
    }

    fn parse_or(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_and()?;
        while self.eat(&Tok::OrOr) {
            lhs = Expr::Binary(BinOp::Or, Box::new(lhs), Box::new(self.parse_and()?));
        }
        Ok(lhs)
    }

    fn parse_and(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_bitor()?;
        while self.eat(&Tok::AndAnd) {
            lhs = Expr::Binary(BinOp::And, Box::new(lhs), Box::new(self.parse_bitor()?));
        }
        Ok(lhs)
    }

    fn parse_bitor(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_bitxor()?;
        while self.eat(&Tok::Pipe) {
            lhs = Expr::Binary(BinOp::BitOr, Box::new(lhs), Box::new(self.parse_bitxor()?));
        }
        Ok(lhs)
    }

    fn parse_bitxor(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_bitand()?;
        while self.eat(&Tok::Caret) {
            lhs = Expr::Binary(BinOp::BitXor, Box::new(lhs), Box::new(self.parse_bitand()?));
        }
        Ok(lhs)
    }

    fn parse_bitand(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_eq()?;
        while self.eat(&Tok::Amp) {
            lhs = Expr::Binary(BinOp::BitAnd, Box::new(lhs), Box::new(self.parse_eq()?));
        }
        Ok(lhs)
    }

    fn parse_eq(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_cmp()?;
        loop {
            let op = match self.peek() {
                Tok::EqEq => BinOp::Eq,
                Tok::BangEq => BinOp::Ne,
                _ => break,
            };
            self.bump();
            lhs = Expr::Binary(op, Box::new(lhs), Box::new(self.parse_cmp()?));
        }
        Ok(lhs)
    }

    fn parse_cmp(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_shift()?;
        loop {
            let op = match self.peek() {
                Tok::Lt => BinOp::Lt,
                Tok::Le => BinOp::Le,
                Tok::Gt => BinOp::Gt,
                Tok::Ge => BinOp::Ge,
                _ => break,
            };
            self.bump();
            lhs = Expr::Binary(op, Box::new(lhs), Box::new(self.parse_shift()?));
        }
        Ok(lhs)
    }

    fn parse_shift(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_add()?;
        loop {
            let op = match self.peek() {
                Tok::Shl => BinOp::Shl,
                Tok::Shr => BinOp::Shr,
                _ => break,
            };
            self.bump();
            lhs = Expr::Binary(op, Box::new(lhs), Box::new(self.parse_add()?));
        }
        Ok(lhs)
    }

    fn parse_add(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_mul()?;
        loop {
            let op = match self.peek() {
                Tok::Plus => BinOp::Add,
                Tok::Minus => BinOp::Sub,
                _ => break,
            };
            self.bump();
            lhs = Expr::Binary(op, Box::new(lhs), Box::new(self.parse_mul()?));
        }
        Ok(lhs)
    }

    fn parse_mul(&mut self) -> Result<Expr, String> {
        let mut lhs = self.parse_unary()?;
        loop {
            let op = match self.peek() {
                Tok::Star => BinOp::Mul,
                Tok::Slash => BinOp::Div,
                Tok::Percent => BinOp::Mod,
                _ => break,
            };
            self.bump();
            lhs = Expr::Binary(op, Box::new(lhs), Box::new(self.parse_unary()?));
        }
        Ok(lhs)
    }

    fn parse_unary(&mut self) -> Result<Expr, String> {
        if self.eat(&Tok::Minus) {
            return Ok(Expr::Unary(UnOp::Neg, Box::new(self.parse_unary()?)));
        }
        if self.eat(&Tok::Bang) {
            return Ok(Expr::Unary(UnOp::Not, Box::new(self.parse_unary()?)));
        }
        self.parse_postfix()
    }

    fn parse_postfix(&mut self) -> Result<Expr, String> {
        let mut expr = self.parse_primary()?;
        loop {
            if self.eat(&Tok::LBracket) {
                let idx = self.parse_expr()?;
                self.expect(&Tok::RBracket)?;
                expr = Expr::Index(Box::new(expr), Box::new(idx));
            } else if self.eat(&Tok::Dot) {
                let member = self.expect_ident()?;
                if self.eat(&Tok::LParen) {
                    let mut args = Vec::new();
                    while *self.peek() != Tok::RParen && *self.peek() != Tok::Eof {
                        args.push(self.parse_expr()?);
                        if !self.eat(&Tok::Comma) {
                            break;
                        }
                    }
                    self.expect(&Tok::RParen)?;
                    expr = Expr::MethodCall(Box::new(expr), member, args);
                } else {
                    expr = Expr::Field(Box::new(expr), member);
                }
            } else {
                break;
            }
        }
        Ok(expr)
    }

    fn parse_closure_body(&mut self) -> Result<Arc<Vec<Stmt>>, String> {
        let body = if *self.peek() == Tok::LBrace {
            self.parse_block()?
        } else {
            vec![Stmt::Expr(self.parse_expr()?)]
        };
        Ok(Arc::new(body))
    }

    fn parse_primary(&mut self) -> Result<Expr, String> {
        match *self.peek() {
            Tok::Int(v) => {
                self.pos += 1;
                Ok(Expr::Int(v))
            }
            Tok::Float(v) => {
                self.pos += 1;
                Ok(Expr::Float(v))
            }
            Tok::Str(ref s) => {
                let out = String::from(s.as_ref());
                self.pos += 1;
                Ok(Expr::Str(out))
            }
            Tok::KwTrue => {
                self.pos += 1;
                Ok(Expr::Bool(true))
            }
            Tok::KwFalse => {
                self.pos += 1;
                Ok(Expr::Bool(false))
            }
            Tok::KwNull => {
                self.pos += 1;
                Ok(Expr::Null)
            }
            Tok::LParen => {
                self.pos += 1;
                let e = self.parse_expr()?;
                self.expect(&Tok::RParen)?;
                Ok(e)
            }
            Tok::LBracket => {
                self.pos += 1;
                let mut items = Vec::new();
                while *self.peek() != Tok::RBracket && *self.peek() != Tok::Eof {
                    items.push(self.parse_expr()?);
                    if !self.eat(&Tok::Comma) {
                        break;
                    }
                }
                self.expect(&Tok::RBracket)?;
                Ok(Expr::List(items))
            }
            Tok::OrOr => {
                self.pos += 1;
                Ok(Expr::Closure(
                    Arc::new(Vec::new()),
                    self.parse_closure_body()?,
                ))
            }
            Tok::Pipe => {
                self.pos += 1;
                let mut params = Vec::new();
                while *self.peek() != Tok::Pipe && *self.peek() != Tok::Eof {
                    params.push(self.expect_ident()?);
                    if !self.eat(&Tok::Comma) {
                        break;
                    }
                }
                self.expect(&Tok::Pipe)?;
                Ok(Expr::Closure(Arc::new(params), self.parse_closure_body()?))
            }
            Tok::KwIf => {
                self.pos += 1;
                let cond = self.parse_expr()?;
                let then_b = self.parse_block()?;
                let else_b = if self.eat(&Tok::KwElse) {
                    if *self.peek() == Tok::KwIf {
                        vec![Stmt::Expr(self.parse_primary()?)]
                    } else {
                        self.parse_block()?
                    }
                } else {
                    Vec::new()
                };
                Ok(Expr::If(Box::new(cond), then_b, else_b))
            }
            Tok::Ident(ident) => {
                self.pos += 1;
                let name = String::from(ident);
                if self.eat(&Tok::LParen) {
                    let mut args = Vec::new();
                    while *self.peek() != Tok::RParen && *self.peek() != Tok::Eof {
                        args.push(self.parse_expr()?);
                        if !self.eat(&Tok::Comma) {
                            break;
                        }
                    }
                    self.expect(&Tok::RParen)?;
                    Ok(Expr::Call(name, args))
                } else {
                    Ok(Expr::Var(name))
                }
            }
            ref other => Err(format_debug_err("unexpected token ", other)),
        }
    }
}

/// Lexes and parses CranScript source into a reusable, `Send + Sync` [`ScriptProgram`].
pub fn parse_program(code: &str) -> Result<Arc<ScriptProgram>, String> {
    let toks = lex(code)?;
    let mut parser = Parser {
        toks,
        pos: 0,
        depth: 0,
    };
    let stmts = parser.parse_program()?;
    Ok(Arc::new(ScriptProgram {
        stmts: Arc::new(stmts),
        source_hash: fnv1a64(code.as_bytes()),
        source_len: code.len(),
    }))
}

// ============================================================================
// Parse-Once Revision Program Cache
// ============================================================================

/// Cache identity for a parsed [`ScriptProgram`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum ProgramCacheKey {
    /// Committed app revision keyed by `(AppId, RevisionId)`.
    Revision { app_id: AppId, revision: RevisionId },
    /// Pre-commit staged candidate keyed by `(content_hash, byte_len)`.
    Staged { content_hash: u64, byte_len: usize },
}

#[derive(Clone, Debug)]
struct CachedProgramEntry {
    key: ProgramCacheKey,
    source_hash: u64,
    source_len: usize,
    staged_source: Option<String>,
    controls_checked: bool,
    program: Arc<ScriptProgram>,
}

/// Parse-once cache storing compiled [`ScriptProgram`] ASTs keyed by `(AppId, RevisionId)`
/// or staged content fingerprint, invalidated cleanly when revisions change.
#[derive(Clone, Debug)]
pub struct RevisionProgramCache {
    entries: Vec<CachedProgramEntry>,
    max_entries: usize,
    parse_count: u64,
    cache_hits: u64,
}

impl Default for RevisionProgramCache {
    fn default() -> Self {
        Self::new()
    }
}

impl RevisionProgramCache {
    /// Creates an empty cache suitable for `static Mutex` initialization.
    pub const fn new() -> Self {
        Self {
            entries: Vec::new(),
            max_entries: DEFAULT_CACHE_CAPACITY,
            parse_count: 0,
            cache_hits: 0,
        }
    }

    /// Creates an empty cache with a custom maximum entry bound.
    pub const fn with_capacity(max_entries: usize) -> Self {
        Self {
            entries: Vec::new(),
            max_entries,
            parse_count: 0,
            cache_hits: 0,
        }
    }

    /// Total number of actual source parses performed by this cache.
    pub fn parse_count(&self) -> u64 {
        self.parse_count
    }

    /// Total number of cache hits served without re-parsing.
    pub fn cache_hits(&self) -> u64 {
        self.cache_hits
    }

    /// Number of currently cached programs.
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Returns `true` when no programs are cached.
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }

    /// Looks up or parses a committed `(app_id, revision)` program once.
    ///
    /// If the revision is already cached with matching content fingerprint, returns the
    /// existing `Arc<ScriptProgram>` without re-parsing. If a staged candidate with the
    /// exact same source is already cached, promotes it without re-parsing.
    pub fn get_or_parse_revision(
        &mut self,
        app_id: AppId,
        revision: RevisionId,
        code: &str,
        known_controls: Option<&[&str]>,
    ) -> Result<Arc<ScriptProgram>, String> {
        let hash = fnv1a64(code.as_bytes());
        let len = code.len();
        let key = ProgramCacheKey::Revision { app_id, revision };
        if let Some(pos) = self
            .entries
            .iter()
            .position(|e| e.key == key && e.source_hash == hash && e.source_len == len)
        {
            if let Some(known) = known_controls
                && !self.entries[pos].controls_checked
            {
                self.entries[pos].program.check_constructors(known)?;
                self.entries[pos].controls_checked = true;
            }
            self.cache_hits = self.cache_hits.saturating_add(1);
            return Ok(Arc::clone(&self.entries[pos].program));
        }

        // Reuse an already-parsed staged entry if the committed code matches byte-for-byte.
        let staged_key = ProgramCacheKey::Staged {
            content_hash: hash,
            byte_len: len,
        };
        if let Some(pos) = self
            .entries
            .iter()
            .position(|e| e.key == staged_key && e.staged_source.as_deref() == Some(code))
        {
            if let Some(known) = known_controls
                && !self.entries[pos].controls_checked
            {
                self.entries[pos].program.check_constructors(known)?;
                self.entries[pos].controls_checked = true;
            }
            let prog = Arc::clone(&self.entries[pos].program);
            let checked = self.entries[pos].controls_checked;
            self.cache_hits = self.cache_hits.saturating_add(1);
            self.insert_entry(CachedProgramEntry {
                key,
                source_hash: hash,
                source_len: len,
                staged_source: None,
                controls_checked: checked,
                program: Arc::clone(&prog),
            });
            return Ok(prog);
        }

        let prog = parse_program(code)?;
        self.parse_count = self.parse_count.saturating_add(1);
        let controls_checked = if let Some(known) = known_controls {
            prog.check_constructors(known)?;
            true
        } else {
            false
        };
        self.insert_entry(CachedProgramEntry {
            key,
            source_hash: hash,
            source_len: len,
            staged_source: None,
            controls_checked,
            program: Arc::clone(&prog),
        });
        Ok(prog)
    }

    /// Looks up or parses a pre-commit staged candidate once per unique source text.
    pub fn get_or_parse_staged(
        &mut self,
        code: &str,
        known_controls: Option<&[&str]>,
    ) -> Result<Arc<ScriptProgram>, String> {
        let hash = fnv1a64(code.as_bytes());
        let len = code.len();
        let key = ProgramCacheKey::Staged {
            content_hash: hash,
            byte_len: len,
        };
        if let Some(pos) = self
            .entries
            .iter()
            .position(|e| e.key == key && e.staged_source.as_deref() == Some(code))
        {
            if let Some(known) = known_controls
                && !self.entries[pos].controls_checked
            {
                self.entries[pos].program.check_constructors(known)?;
                self.entries[pos].controls_checked = true;
            }
            self.cache_hits = self.cache_hits.saturating_add(1);
            return Ok(Arc::clone(&self.entries[pos].program));
        }

        let prog = parse_program(code)?;
        self.parse_count = self.parse_count.saturating_add(1);
        let controls_checked = if let Some(known) = known_controls {
            prog.check_constructors(known)?;
            true
        } else {
            false
        };
        self.insert_entry(CachedProgramEntry {
            key,
            source_hash: hash,
            source_len: len,
            staged_source: Some(String::from(code)),
            controls_checked,
            program: Arc::clone(&prog),
        });
        Ok(prog)
    }

    /// Promotes an already-parsed program directly into a committed `(app_id, revision)` slot.
    pub fn promote_revision(
        &mut self,
        app_id: AppId,
        revision: RevisionId,
        program: Arc<ScriptProgram>,
        controls_checked: bool,
    ) {
        let key = ProgramCacheKey::Revision { app_id, revision };
        let source_hash = program.source_hash();
        let source_len = program.source_len();
        self.insert_entry(CachedProgramEntry {
            key,
            source_hash,
            source_len,
            staged_source: None,
            controls_checked,
            program,
        });
    }

    /// Retains only the specified committed revisions for `app_id` (for example `[current, previous]`
    /// so commit + undo both hit the cache without re-parsing).
    pub fn retain_revisions(&mut self, app_id: AppId, keep: &[RevisionId]) {
        self.entries.retain(|e| {
            !matches!(
                e.key,
                ProgramCacheKey::Revision {
                    app_id: id,
                    revision,
                } if id == app_id && !keep.contains(&revision)
            )
        });
    }

    /// Invalidates all cached revisions belonging to `app_id`.
    pub fn invalidate_app(&mut self, app_id: AppId) {
        self.entries.retain(|e| {
            !matches!(
                e.key,
                ProgramCacheKey::Revision { app_id: id, .. } if id == app_id
            )
        });
    }

    /// Invalidates a single `(app_id, revision)` entry.
    pub fn invalidate_revision(&mut self, app_id: AppId, revision: RevisionId) {
        let key = ProgramCacheKey::Revision { app_id, revision };
        self.entries.retain(|e| e.key != key);
    }

    /// Evicts all cached entries while preserving cumulative metrics.
    pub fn clear(&mut self) {
        self.entries.clear();
    }

    fn insert_entry(&mut self, entry: CachedProgramEntry) {
        if let Some(existing) = self.entries.iter_mut().find(|e| e.key == entry.key) {
            *existing = entry;
            return;
        }
        let cap = self.max_entries.max(1);
        if self.entries.len() >= cap {
            self.entries.remove(0);
        }
        self.entries.push(entry);
    }
}

// ============================================================================
// Runtime Values, Closures & Explicit Effect Provider Traits
// ============================================================================

type ScriptFuncEntry = (String, Arc<Vec<String>>, Arc<Vec<Stmt>>);

/// Captured CranScript closure value carrying its lexical environment and function table.
#[derive(Clone, Debug)]
pub struct ScriptClosure {
    params: Arc<Vec<String>>,
    body: Arc<Vec<Stmt>>,
    captured: Rc<Vec<(String, Val)>>,
    funcs: CowFuncTable<ScriptFuncEntry>,
}

/// Dynamic CranScript value.
#[derive(Clone, Debug)]
pub enum Val {
    Int(i64),
    Float(f64),
    Bool(bool),
    Str(String),
    List(Vec<Val>),
    Opaque(u32),
    Closure(ScriptClosure),
    Null,
}

impl Val {
    /// Converts numeric or boolean values to `i64`.
    pub fn as_i64(&self) -> Result<i64, String> {
        match self {
            Val::Int(v) => Ok(*v),
            Val::Float(v) => Ok(*v as i64),
            Val::Bool(b) => Ok(if *b { 1 } else { 0 }),
            _ => {
                let mut msg = String::with_capacity(28);
                msg.push_str("expected int, got ");
                self.write_display_into(&mut msg);
                Err(msg)
            }
        }
    }

    /// Converts numeric values to `f64`.
    pub fn as_f64(&self) -> Result<f64, String> {
        match self {
            Val::Float(v) => Ok(*v),
            Val::Int(v) => Ok(*v as f64),
            _ => {
                let mut msg = String::with_capacity(32);
                msg.push_str("expected number, got ");
                self.write_display_into(&mut msg);
                Err(msg)
            }
        }
    }

    /// Converts numeric values to `f32`.
    pub fn as_f32(&self) -> Result<f32, String> {
        self.as_f64().map(|v| v as f32)
    }

    /// Extracts an opaque handle ID if present.
    pub fn as_opaque(&self) -> Option<u32> {
        match self {
            Val::Opaque(id) => Some(*id),
            _ => None,
        }
    }

    /// Clones a captured closure if present.
    pub fn as_closure(&self) -> Option<ScriptClosure> {
        match self {
            Val::Closure(c) => Some(c.clone()),
            _ => None,
        }
    }

    /// Evaluates CranScript truthiness.
    pub fn is_truthy(&self) -> bool {
        match self {
            Val::Bool(b) => *b,
            Val::Int(v) => *v != 0,
            Val::Float(v) => *v != 0.0,
            Val::Str(s) => !s.is_empty(),
            Val::List(v) => !v.is_empty(),
            Val::Opaque(_) | Val::Closure(_) => true,
            Val::Null => false,
        }
    }

    /// Appends the formatted textual representation into `out`.
    pub fn write_display_into(&self, out: &mut String) {
        match self {
            Val::Int(v) => write_i64_dec_into(out, *v),
            Val::Float(v) => write_cranscript_float_into(out, *v),
            Val::Bool(b) => out.push_str(if *b { "true" } else { "false" }),
            Val::Str(s) => out.push_str(s),
            Val::List(items) => {
                out.push('[');
                for (i, item) in items.iter().enumerate() {
                    if i > 0 {
                        out.push_str(", ");
                    }
                    item.write_display_into(out);
                }
                out.push(']');
            }
            Val::Opaque(id) => {
                out.push_str("<handle:");
                push_u64_dec(out, u64::from(*id));
                out.push('>');
            }
            Val::Closure(_) => out.push_str("<closure>"),
            Val::Null => out.push_str("null"),
        }
    }

    /// Borrows string values directly and formats other values into an owned string.
    #[inline]
    pub fn as_str_cow(&self) -> Cow<'_, str> {
        match self {
            Val::Str(s) => Cow::Borrowed(s.as_str()),
            Val::Bool(b) => Cow::Borrowed(if *b { "true" } else { "false" }),
            Val::Closure(_) => Cow::Borrowed("<closure>"),
            Val::Null => Cow::Borrowed("null"),
            other => {
                let mut out = String::with_capacity(24);
                other.write_display_into(&mut out);
                Cow::Owned(out)
            }
        }
    }

    /// Converts this value into a display `String`.
    pub fn to_display(&self) -> String {
        match self {
            Val::Str(s) => s.clone(),
            Val::Bool(b) => String::from(if *b { "true" } else { "false" }),
            Val::Closure(_) => String::from("<closure>"),
            Val::Null => String::from("null"),
            other => {
                let mut out = String::with_capacity(24);
                other.write_display_into(&mut out);
                out
            }
        }
    }

    /// Converts serializable script values into a persistent [`StateValue`].
    pub fn to_state_value(&self) -> Option<StateValue> {
        match self {
            Val::Null => Some(StateValue::Null),
            Val::Bool(b) => Some(StateValue::Bool(*b)),
            Val::Int(i) => Some(StateValue::Int(*i)),
            Val::Float(f) => Some(StateValue::Float(*f)),
            Val::Str(s) => Some(StateValue::Str(s.clone())),
            Val::List(items) => {
                let mut out = Vec::with_capacity(items.len());
                for item in items {
                    out.push(item.to_state_value()?);
                }
                Some(StateValue::List(out))
            }
            Val::Opaque(_) | Val::Closure(_) => None,
        }
    }

    /// Hydrates a [`Val`] from a persistent [`StateValue`].
    pub fn from_state_value(sv: &StateValue) -> Self {
        match sv {
            StateValue::Null => Val::Null,
            StateValue::Bool(b) => Val::Bool(*b),
            StateValue::Int(i) => Val::Int(*i),
            StateValue::Float(f) => Val::Float(*f),
            StateValue::Str(s) => Val::Str(s.clone()),
            StateValue::List(items) => {
                Val::List(items.iter().map(Self::from_state_value).collect())
            }
        }
    }
}

/// Dispatch result returned by [`HostedEffectProvider::call_effect`].
pub enum EffectDispatch {
    /// The explicit provider handled this effect call.
    Handled(Result<Val, String>),
    /// This name is not a provider-handled effect; the VM may only check user
    /// functions/closures and pure language intrinsics, failing closed otherwise.
    NotAnEffect,
}

/// Explicit effect provider for hosted CranScript views, generated actions, and previews.
///
/// Hosted execution NEVER falls through to the bare-metal systems interpreter. Any
/// non-pure call not explicitly handled by this provider fails closed via `deny_unhandled`.
pub trait HostedEffectProvider {
    /// Resolves a host-provided global symbol (for example `Modifier`, `Color`).
    fn resolve_global(&mut self, name: &str) -> Option<Val>;
    /// Dispatches an explicit hosted effect call.
    fn call_effect(&mut self, name: &str, args: &mut Vec<Val>) -> EffectDispatch;
    /// Dispatches a method call on a host-owned opaque value.
    fn call_method(&mut self, recv: Val, name: &str, args: Vec<Val>) -> Result<Val, String>;
    /// Dispatches a field read on a host-owned opaque value.
    fn read_field(&mut self, recv: Val, name: &str) -> Result<Val, String>;
    /// Formats the fail-closed diagnostic returned when a hosted script invokes an
    /// unhandled non-pure function or denied ambient OS primitive.
    fn deny_unhandled(&self, name: &str) -> String {
        if is_ambient_denied_primitive(name) {
            push_denied_ambient_err(name)
        } else {
            push_unhandled_hosted_effect_err(name)
        }
    }
}

/// Execution context exposed strictly to [`SystemsEffectProvider`] for `/script` CLI runs.
pub struct SystemsExecCtx {
    rng_state: u64,
    interactive_frames: u64,
    reset_steps: bool,
}

impl SystemsExecCtx {
    /// Advances and returns the next deterministic xorshift64 value.
    pub fn next_rand(&mut self) -> u64 {
        let mut x = self.rng_state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.rng_state = x;
        x
    }

    /// Marks one interactive framebuffer frame presented and resets the per-frame step count.
    pub fn record_interactive_frame(&mut self) {
        self.interactive_frames = self.interactive_frames.saturating_add(1);
        self.reset_steps = true;
    }

    /// Returns total interactive frames presented so far.
    pub fn interactive_frames(&self) -> u64 {
        self.interactive_frames
    }
}

/// Bare-metal systems intrinsic provider used ONLY by [`exec_program_systems`].
///
/// Hosted views and previews never receive or invoke a [`SystemsEffectProvider`].
pub trait SystemsEffectProvider {
    /// Periodic step hook (e.g. pumping framebuffer UI during long `/script` runs).
    fn on_step(&mut self, _step: usize) {}
    /// Handles a bare-metal systems intrinsic call.
    fn call_system(
        &mut self,
        name: &str,
        args: &[Val],
        ctx: &mut SystemsExecCtx,
    ) -> Option<Result<Val, String>>;
}

/// Result returned by [`exec_program_systems`].
pub struct SystemsExecOutput {
    pub output: String,
    pub return_val: String,
    pub steps: usize,
    pub interactive_frames: u64,
}

// ============================================================================
// Resource-Bounded CranScript VM (Hosted Mode Structurally Isolated)
// ============================================================================

enum Flow {
    Normal(Val),
    Return(Val),
    Break,
    Continue,
}

enum Dispatch<'h> {
    Hosted(&'h mut (dyn HostedEffectProvider + 'h)),
    Systems {
        provider: &'h mut (dyn SystemsEffectProvider + 'h),
        ctx: &'h mut SystemsExecCtx,
    },
}

impl Dispatch<'_> {
    fn reborrow(&mut self) -> Dispatch<'_> {
        match self {
            Dispatch::Hosted(h) => Dispatch::Hosted(&mut **h),
            Dispatch::Systems { provider, ctx } => Dispatch::Systems {
                provider: &mut **provider,
                ctx,
            },
        }
    }

    #[inline]
    fn is_hosted(&self) -> bool {
        matches!(self, Dispatch::Hosted(_))
    }
}

struct Vm {
    scopes: Vec<Vec<(String, Val)>>,
    scope_pool: Vec<Vec<(String, Val)>>,
    closure_scopes_pool: Vec<Vec<Vec<(String, Val)>>>,
    args_pool: Vec<Vec<Val>>,
    funcs: CowFuncTable<ScriptFuncEntry>,
    output: String,
    budget: Rc<ResourceBudget>,
}

impl Vm {
    fn new(budget: Rc<ResourceBudget>) -> Self {
        Self {
            scopes: vec![Vec::new()],
            scope_pool: Vec::new(),
            closure_scopes_pool: Vec::new(),
            args_pool: Vec::new(),
            funcs: CowFuncTable::new(),
            output: String::new(),
            budget,
        }
    }

    fn new_with_math_constants(budget: Rc<ResourceBudget>) -> Self {
        let mut vm = Self::new(budget);
        vm.set_local_unchecked(String::from("PI"), Val::Float(core::f64::consts::PI));
        vm.set_local_unchecked(String::from("pi"), Val::Float(core::f64::consts::PI));
        vm.set_local_unchecked(String::from("TAU"), Val::Float(core::f64::consts::TAU));
        vm
    }

    fn new_closure(
        budget: Rc<ResourceBudget>,
        funcs: CowFuncTable<ScriptFuncEntry>,
        scopes: Vec<Vec<(String, Val)>>,
    ) -> Self {
        Self {
            scopes,
            scope_pool: Vec::new(),
            closure_scopes_pool: Vec::new(),
            args_pool: Vec::new(),
            funcs,
            output: String::new(),
            budget,
        }
    }

    #[inline]
    fn take_args(&mut self, cap: usize) -> Vec<Val> {
        if let Some(mut v) = self.args_pool.pop() {
            v.clear();
            v
        } else {
            Vec::with_capacity(cap)
        }
    }

    #[inline]
    fn recycle_args(&mut self, mut args: Vec<Val>) {
        if args.capacity() > 0 && self.args_pool.len() < 16 {
            args.clear();
            self.args_pool.push(args);
        }
    }

    fn capture_env(&self) -> Result<Rc<Vec<(String, Val)>>, String> {
        let mut flat = Vec::new();
        flatten_scopes_into(&self.scopes, &mut flat);
        self.budget
            .charge_memory(flat.len().saturating_mul(VAL_UNIT_BYTES))?;
        Ok(Rc::new(flat))
    }

    #[inline]
    fn tick(&mut self, dispatch: &mut Dispatch<'_>) -> Result<(), String> {
        let cur = self.budget.charge_step()?;
        if let Dispatch::Systems { provider, .. } = dispatch {
            provider.on_step(cur);
        }
        Ok(())
    }

    #[inline]
    fn borrow_var(&self, name: &str) -> Option<&Val> {
        for scope in self.scopes.iter().rev() {
            if let Some((_, v)) = scope.iter().find(|(n, _)| n == name) {
                return Some(v);
            }
        }
        None
    }

    fn set_local_unchecked(&mut self, name: String, val: Val) {
        if let Some(top) = self.scopes.last_mut() {
            if let Some((_, slot)) = top.iter_mut().find(|(n, _)| n == &name) {
                *slot = val;
            } else {
                top.push((name, val));
            }
        }
    }

    fn set_local_str(&mut self, name: &str, val: Val) -> Result<(), String> {
        if let Some(top) = self.scopes.last_mut() {
            if let Some((_, slot)) = top.iter_mut().find(|(n, _)| n == name) {
                *slot = val;
            } else {
                self.budget.charge_memory(VAL_UNIT_BYTES + name.len())?;
                top.push((String::from(name), val));
            }
        }
        Ok(())
    }

    fn assign_var(&mut self, name: &str, val: Val) -> Result<(), String> {
        for scope in self.scopes.iter_mut().rev() {
            if let Some((_, slot)) = scope.iter_mut().find(|(n, _)| n == name) {
                *slot = val;
                return Ok(());
            }
        }
        self.set_local_str(name, val)
    }

    fn get_var(&self, name: &str) -> Result<Val, String> {
        if let Some(v) = self.borrow_var(name) {
            return Ok(v.clone());
        }
        let mut msg = String::new();
        write_undefined_var_err_into(&mut msg, name);
        Err(msg)
    }

    fn push_scope(&mut self) {
        let scope = self.scope_pool.pop().unwrap_or_default();
        self.scopes.push(scope);
    }

    fn pop_scope(&mut self) {
        if let Some(mut scope) = self.scopes.pop() {
            let mut released = 0usize;
            for (name, _) in &scope {
                released = released.saturating_add(VAL_UNIT_BYTES + name.len());
            }
            self.budget.release_memory(released);
            scope.clear();
            if self.scope_pool.len() < 32 {
                self.scope_pool.push(scope);
            }
        }
    }

    fn exec_block(
        &mut self,
        stmts: &[Stmt],
        new_scope: bool,
        mut dispatch: Dispatch<'_>,
    ) -> Result<Flow, String> {
        if new_scope {
            self.push_scope();
        }
        let mut last = Val::Null;
        for st in stmts {
            match self.exec_stmt(st, dispatch.reborrow()) {
                Ok(Flow::Normal(v)) => last = v,
                Ok(other) => {
                    if new_scope {
                        self.pop_scope();
                    }
                    return Ok(other);
                }
                Err(err) => {
                    if new_scope {
                        self.pop_scope();
                    }
                    return Err(err);
                }
            }
        }
        if new_scope {
            self.pop_scope();
        }
        Ok(Flow::Normal(last))
    }

    fn exec_stmt(&mut self, st: &Stmt, mut dispatch: Dispatch<'_>) -> Result<Flow, String> {
        self.tick(&mut dispatch)?;
        match st {
            Stmt::Let(name, expr) => {
                let v = self.eval(expr, dispatch)?;
                self.set_local_str(name, v)?;
                Ok(Flow::Normal(Val::Null))
            }
            Stmt::Assign(name, expr) => {
                let v = self.eval(expr, dispatch)?;
                self.assign_var(name, v)?;
                Ok(Flow::Normal(Val::Null))
            }
            Stmt::IndexAssign(name, idx_e, val_e) => {
                let idx = self.eval(idx_e, dispatch.reborrow())?.as_i64()?;
                let val = self.eval(val_e, dispatch)?;
                for scope in self.scopes.iter_mut().rev() {
                    if let Some((_, Val::List(items))) = scope.iter_mut().find(|(n, _)| n == name) {
                        if idx < 0 || (idx as usize) >= items.len() {
                            let mut msg = String::new();
                            write_index_oob_err_into(&mut msg, "index ", idx, " out of bounds");
                            return Err(msg);
                        }
                        items[idx as usize] = val;
                        return Ok(Flow::Normal(Val::Null));
                    }
                }
                let mut msg = String::new();
                write_quoted_suffix_err_into(&mut msg, name, " is not a list");
                Err(msg)
            }
            Stmt::Expr(expr) => Ok(Flow::Normal(self.eval(expr, dispatch)?)),
            Stmt::If(cond, then_b, else_b) => {
                if self.eval(cond, dispatch.reborrow())?.is_truthy() {
                    self.exec_block(then_b, true, dispatch)
                } else if !else_b.is_empty() {
                    self.exec_block(else_b, true, dispatch)
                } else {
                    Ok(Flow::Normal(Val::Null))
                }
            }
            Stmt::While(cond, body) => {
                while self.eval(cond, dispatch.reborrow())?.is_truthy() {
                    self.tick(&mut dispatch)?;
                    match self.exec_block(body, true, dispatch.reborrow())? {
                        Flow::Break => break,
                        Flow::Return(v) => return Ok(Flow::Return(v)),
                        Flow::Continue | Flow::Normal(_) => {}
                    }
                }
                Ok(Flow::Normal(Val::Null))
            }
            Stmt::ForRange(var, start_e, end_e, body) => {
                let start = self.eval(start_e, dispatch.reborrow())?.as_i64()?;
                let end = self.eval(end_e, dispatch.reborrow())?.as_i64()?;
                if start < end {
                    let mut scope = self.scope_pool.pop().unwrap_or_default();
                    scope.push((var.clone(), Val::Int(start)));
                    self.scopes.push(scope);
                    let mut cur = start;
                    while cur < end {
                        if let Err(err) = self.tick(&mut dispatch) {
                            self.pop_scope();
                            return Err(err);
                        }
                        if let Some(top) = self.scopes.last_mut() {
                            top.truncate(1);
                            top[0].1 = Val::Int(cur);
                        }
                        let res = self.exec_block(body, false, dispatch.reborrow());
                        match res {
                            Ok(Flow::Break) => break,
                            Ok(Flow::Return(v)) => {
                                self.pop_scope();
                                return Ok(Flow::Return(v));
                            }
                            Ok(Flow::Continue | Flow::Normal(_)) => {}
                            Err(err) => {
                                self.pop_scope();
                                return Err(err);
                            }
                        }
                        cur += 1;
                    }
                    self.pop_scope();
                }
                Ok(Flow::Normal(Val::Null))
            }
            Stmt::FnDef(name, params, body) => {
                self.funcs.upsert_cow(
                    |(n, _, _)| n == name,
                    |slot| {
                        slot.1 = Arc::clone(params);
                        slot.2 = Arc::clone(body);
                    },
                    || (name.clone(), Arc::clone(params), Arc::clone(body)),
                );
                Ok(Flow::Normal(Val::Null))
            }
            Stmt::Return(opt) => {
                let v = match opt {
                    Some(e) => self.eval(e, dispatch)?,
                    None => Val::Null,
                };
                Ok(Flow::Return(v))
            }
            Stmt::Break => Ok(Flow::Break),
            Stmt::Continue => Ok(Flow::Continue),
        }
    }

    fn eval(&mut self, expr: &Expr, mut dispatch: Dispatch<'_>) -> Result<Val, String> {
        self.tick(&mut dispatch)?;
        match expr {
            Expr::Int(v) => Ok(Val::Int(*v)),
            Expr::Float(v) => Ok(Val::Float(*v)),
            Expr::Str(s) => Ok(Val::Str(s.clone())),
            Expr::Bool(b) => Ok(Val::Bool(*b)),
            Expr::Null => Ok(Val::Null),
            Expr::Var(n) => self.get_var(n).or_else(|err| match &mut dispatch {
                Dispatch::Hosted(h) => h.resolve_global(n).ok_or(err),
                Dispatch::Systems { .. } => Err(err),
            }),
            Expr::List(items) => {
                self.budget.check_list_len(items.len())?;
                let mut out = Vec::with_capacity(items.len());
                for it in items {
                    out.push(self.eval(it, dispatch.reborrow())?);
                }
                Ok(Val::List(out))
            }
            Expr::Index(base_e, idx_e) => {
                let index_val = |base: &Val, idx: i64| -> Result<Val, String> {
                    match base {
                        Val::List(v) => {
                            if idx < 0 || (idx as usize) >= v.len() {
                                let mut msg = String::new();
                                write_index_oob_err_into(
                                    &mut msg,
                                    "list index ",
                                    idx,
                                    " out of bounds",
                                );
                                return Err(msg);
                            }
                            Ok(v[idx as usize].clone())
                        }
                        Val::Str(s) => {
                            if idx < 0 || (idx as usize) >= s.len() {
                                let mut msg = String::new();
                                write_index_oob_err_into(
                                    &mut msg,
                                    "string index ",
                                    idx,
                                    " out of bounds",
                                );
                                return Err(msg);
                            }
                            Ok(Val::Int(s.as_bytes()[idx as usize] as i64))
                        }
                        _ => Err(String::from("cannot index non-list/string")),
                    }
                };
                if let Expr::Var(vname) = base_e.as_ref()
                    && idx_e.is_side_effect_free()
                {
                    self.tick(&mut dispatch)?;
                    if self.borrow_var(vname).is_some() {
                        let idx = self.eval(idx_e, dispatch.reborrow())?.as_i64()?;
                        if let Some(base) = self.borrow_var(vname) {
                            return index_val(base, idx);
                        }
                    } else if let Dispatch::Hosted(h) = &mut dispatch
                        && let Some(global) = h.resolve_global(vname)
                    {
                        let idx = self.eval(idx_e, dispatch.reborrow())?.as_i64()?;
                        return index_val(&global, idx);
                    } else {
                        let mut msg = String::new();
                        write_undefined_var_err_into(&mut msg, vname);
                        return Err(msg);
                    }
                }
                let base = self.eval(base_e, dispatch.reborrow())?;
                let idx = self.eval(idx_e, dispatch)?.as_i64()?;
                index_val(&base, idx)
            }
            Expr::Unary(op, inner) => {
                let v = self.eval(inner, dispatch)?;
                match op {
                    UnOp::Neg => match v {
                        Val::Int(x) => Ok(Val::Int(x.wrapping_neg())),
                        Val::Float(x) => Ok(Val::Float(-x)),
                        _ => Err(String::from("cannot negate non-number")),
                    },
                    UnOp::Not => Ok(Val::Bool(!v.is_truthy())),
                }
            }
            Expr::Binary(op, l_e, r_e) => {
                if matches!(op, BinOp::And) {
                    let l = self.eval(l_e, dispatch.reborrow())?;
                    return Ok(Val::Bool(
                        l.is_truthy() && self.eval(r_e, dispatch)?.is_truthy(),
                    ));
                }
                if matches!(op, BinOp::Or) {
                    let l = self.eval(l_e, dispatch.reborrow())?;
                    return Ok(Val::Bool(
                        l.is_truthy() || self.eval(r_e, dispatch)?.is_truthy(),
                    ));
                }
                let l = self.eval(l_e, dispatch.reborrow())?;
                let r = self.eval(r_e, dispatch)?;
                self.eval_binary(*op, l, r)
            }
            Expr::Call(name, arg_exprs) => {
                if name == "len"
                    && arg_exprs.len() == 1
                    && !dispatch.is_hosted()
                    && !self.funcs.iter().any(|(n, _, _)| n == "len")
                    && !matches!(self.borrow_var("len"), Some(Val::Closure(_)))
                    && let Expr::Var(vname) = &arg_exprs[0]
                {
                    self.tick(&mut dispatch)?;
                    return match self.borrow_var(vname) {
                        Some(Val::List(v)) => Ok(Val::Int(v.len() as i64)),
                        Some(Val::Str(s)) => Ok(Val::Int(s.len() as i64)),
                        Some(_) => Ok(Val::Int(0)),
                        None => {
                            let mut msg = String::new();
                            write_undefined_var_err_into(&mut msg, vname);
                            Err(msg)
                        }
                    };
                }
                let mut args = if arg_exprs.is_empty() {
                    Vec::new()
                } else {
                    self.take_args(arg_exprs.len())
                };
                for a in arg_exprs {
                    args.push(self.eval(a, dispatch.reborrow())?);
                }
                self.eval_call(name, args, dispatch)
            }
            Expr::MethodCall(recv_e, name, arg_exprs) => {
                if name == "len"
                    && arg_exprs.is_empty()
                    && let Expr::Var(vname) = recv_e.as_ref()
                    && let Some(val) = self.borrow_var(vname)
                    && matches!(val, Val::List(_) | Val::Str(_))
                {
                    self.tick(&mut dispatch)?;
                    return match self.borrow_var(vname) {
                        Some(Val::List(items)) => Ok(Val::Int(items.len() as i64)),
                        Some(Val::Str(s)) => Ok(Val::Int(s.len() as i64)),
                        _ => unreachable!(),
                    };
                }
                let recv = self.eval(recv_e, dispatch.reborrow())?;
                let mut args = Vec::with_capacity(arg_exprs.len());
                for a in arg_exprs {
                    args.push(self.eval(a, dispatch.reborrow())?);
                }
                match recv {
                    Val::List(ref items) if name == "len" => Ok(Val::Int(items.len() as i64)),
                    Val::Str(ref s) if name == "len" => Ok(Val::Int(s.len() as i64)),
                    other => match dispatch {
                        Dispatch::Hosted(h) => h.call_method(other, name, args),
                        Dispatch::Systems { .. } => {
                            let mut msg = String::new();
                            write_host_method_err_into(&mut msg, name);
                            Err(msg)
                        }
                    },
                }
            }
            Expr::Field(recv_e, name) => {
                let recv = self.eval(recv_e, dispatch.reborrow())?;
                match dispatch {
                    Dispatch::Hosted(h) => h.read_field(recv, name),
                    Dispatch::Systems { .. } => {
                        let mut msg = String::new();
                        write_host_field_err_into(&mut msg, name);
                        Err(msg)
                    }
                }
            }
            Expr::Closure(params, body) => Ok(Val::Closure(ScriptClosure {
                params: Arc::clone(params),
                body: Arc::clone(body),
                captured: self.capture_env()?,
                funcs: self.funcs.clone_handle(),
            })),
            Expr::If(cond, then_b, else_b) => {
                let flow = if self.eval(cond, dispatch.reborrow())?.is_truthy() {
                    self.exec_block(then_b, true, dispatch)?
                } else if !else_b.is_empty() {
                    self.exec_block(else_b, true, dispatch)?
                } else {
                    Flow::Normal(Val::Null)
                };
                match flow {
                    Flow::Normal(v) | Flow::Return(v) => Ok(v),
                    Flow::Break | Flow::Continue => Ok(Val::Null),
                }
            }
        }
    }

    fn eval_binary(&self, op: BinOp, l: Val, r: Val) -> Result<Val, String> {
        match (op, l, r) {
            (BinOp::Add, Val::List(mut a), Val::List(b)) => {
                let total = a.len().saturating_add(b.len());
                self.budget.check_list_len(total)?;
                a.extend(b);
                Ok(Val::List(a))
            }
            (BinOp::Add, Val::Str(mut a), b) => {
                let before = a.len();
                b.write_display_into(&mut a);
                self.budget.check_string_len(a.len())?;
                let _ = before;
                Ok(Val::Str(a))
            }
            (BinOp::Add, a, Val::Str(b)) => {
                let mut out = String::with_capacity(b.len().min(256) + 24);
                a.write_display_into(&mut out);
                out.push_str(&b);
                self.budget.check_string_len(out.len())?;
                Ok(Val::Str(out))
            }
            (BinOp::Add, Val::Int(a), Val::Int(b)) => Ok(Val::Int(a.wrapping_add(b))),
            (BinOp::Sub, Val::Int(a), Val::Int(b)) => Ok(Val::Int(a.wrapping_sub(b))),
            (BinOp::Mul, Val::Int(a), Val::Int(b)) => Ok(Val::Int(a.wrapping_mul(b))),
            (BinOp::Div, Val::Int(a), Val::Int(b)) => {
                if b == 0 {
                    Err(String::from("division by zero"))
                } else {
                    Ok(Val::Int(a / b))
                }
            }
            (BinOp::Mod, Val::Int(a), Val::Int(b)) => {
                if b == 0 {
                    Err(String::from("modulo by zero"))
                } else {
                    Ok(Val::Int(a % b))
                }
            }
            (BinOp::BitAnd, a, b) => Ok(Val::Int(a.as_i64()? & b.as_i64()?)),
            (BinOp::BitOr, a, b) => Ok(Val::Int(a.as_i64()? | b.as_i64()?)),
            (BinOp::BitXor, a, b) => Ok(Val::Int(a.as_i64()? ^ b.as_i64()?)),
            (BinOp::Shl, a, b) => Ok(Val::Int(a.as_i64()?.wrapping_shl(b.as_i64()? as u32))),
            (BinOp::Shr, a, b) => Ok(Val::Int(
                ((a.as_i64()? as u64).wrapping_shr(b.as_i64()? as u32)) as i64,
            )),
            (BinOp::Eq, Val::Int(a), Val::Int(b)) => Ok(Val::Bool(a == b)),
            (BinOp::Ne, Val::Int(a), Val::Int(b)) => Ok(Val::Bool(a != b)),
            (BinOp::Eq, Val::Str(a), Val::Str(b)) => Ok(Val::Bool(a == b)),
            (BinOp::Ne, Val::Str(a), Val::Str(b)) => Ok(Val::Bool(a != b)),
            (BinOp::Eq, Val::Bool(a), Val::Bool(b)) => Ok(Val::Bool(a == b)),
            (BinOp::Ne, Val::Bool(a), Val::Bool(b)) => Ok(Val::Bool(a != b)),
            (BinOp::Eq, Val::Null, Val::Null) => Ok(Val::Bool(true)),
            (BinOp::Ne, Val::Null, Val::Null) => Ok(Val::Bool(false)),
            (BinOp::Eq, Val::Null, _) | (BinOp::Eq, _, Val::Null) => Ok(Val::Bool(false)),
            (BinOp::Ne, Val::Null, _) | (BinOp::Ne, _, Val::Null) => Ok(Val::Bool(true)),
            (BinOp::Lt, Val::Int(a), Val::Int(b)) => Ok(Val::Bool(a < b)),
            (BinOp::Le, Val::Int(a), Val::Int(b)) => Ok(Val::Bool(a <= b)),
            (BinOp::Gt, Val::Int(a), Val::Int(b)) => Ok(Val::Bool(a > b)),
            (BinOp::Ge, Val::Int(a), Val::Int(b)) => Ok(Val::Bool(a >= b)),
            (op, a, b) => {
                let fa = a.as_f64()?;
                let fb = b.as_f64()?;
                match op {
                    BinOp::Add => Ok(Val::Float(fa + fb)),
                    BinOp::Sub => Ok(Val::Float(fa - fb)),
                    BinOp::Mul => Ok(Val::Float(fa * fb)),
                    BinOp::Div => {
                        if fb == 0.0 {
                            Err(String::from("division by zero"))
                        } else {
                            Ok(Val::Float(fa / fb))
                        }
                    }
                    BinOp::Mod => Ok(Val::Float(fa % fb)),
                    BinOp::Eq => Ok(Val::Bool(libm::fabs(fa - fb) < 1e-12)),
                    BinOp::Ne => Ok(Val::Bool(libm::fabs(fa - fb) >= 1e-12)),
                    BinOp::Lt => Ok(Val::Bool(fa < fb)),
                    BinOp::Le => Ok(Val::Bool(fa <= fb)),
                    BinOp::Gt => Ok(Val::Bool(fa > fb)),
                    BinOp::Ge => Ok(Val::Bool(fa >= fb)),
                    _ => Err(String::from("unsupported binary op")),
                }
            }
        }
    }

    fn eval_pure_intrinsic(
        &mut self,
        name: &str,
        args: &mut Vec<Val>,
    ) -> Option<Result<Val, String>> {
        let res = match name {
            "print" | "println" => {
                let limit = self.budget.limits().max_output_bytes;
                if limit > 0 {
                    append_cranscript_print_line_into(&mut self.output, limit, args, |val, dst| {
                        val.write_display_into(dst);
                    });
                    if self.output.len() > limit {
                        let boundary = self.output.floor_char_boundary(limit);
                        self.output.truncate(boundary);
                    }
                }
                Ok(Val::Null)
            }
            "hex" => {
                let v = match args
                    .first()
                    .ok_or_else(|| String::from("hex(n)"))
                    .and_then(Val::as_i64)
                {
                    Ok(n) => n as u64,
                    Err(e) => return Some(Err(e)),
                };
                let mut out = String::with_capacity(18);
                write_cranscript_hex_into(&mut out, v);
                if let Err(e) = self.budget.check_string_len(out.len()) {
                    return Some(Err(e));
                }
                Ok(Val::Str(out))
            }
            "str" => {
                let s = args.first().map(Val::to_display).unwrap_or_default();
                if let Err(e) = self.budget.check_string_len(s.len()) {
                    return Some(Err(e));
                }
                Ok(Val::Str(s))
            }
            "int" => match args.first() {
                Some(Val::Str(s)) => s
                    .trim()
                    .parse::<i64>()
                    .map(Val::Int)
                    .map_err(|_| String::from("int(x): invalid integer string")),
                Some(v) => v.as_i64().map(Val::Int),
                None => Err(String::from("int(x)")),
            },
            "float" => match args.first() {
                Some(Val::Str(s)) => s
                    .trim()
                    .parse::<f64>()
                    .map(Val::Float)
                    .map_err(|_| String::from("float(x): invalid float string")),
                Some(v) => v.as_f64().map(Val::Float),
                None => Err(String::from("float(x)")),
            },
            "len" => match args.first() {
                Some(Val::List(v)) => Ok(Val::Int(v.len() as i64)),
                Some(Val::Str(s)) => Ok(Val::Int(s.len() as i64)),
                _ => Ok(Val::Int(0)),
            },
            "push" => {
                let mut iter = args.drain(..);
                let mut list = match iter.next() {
                    Some(Val::List(v)) => v,
                    _ => return Some(Err(String::from("push(list, val) expects list"))),
                };
                let next_len = list.len().saturating_add(1);
                if let Err(e) = self.budget.check_list_len(next_len) {
                    return Some(Err(e));
                }
                let val = iter.next().unwrap_or(Val::Null);
                list.push(val);
                Ok(Val::List(list))
            }
            "pop" => {
                let mut list = match args.drain(..).next() {
                    Some(Val::List(v)) => v,
                    _ => return Some(Err(String::from("pop(list) expects list"))),
                };
                list.pop();
                Ok(Val::List(list))
            }
            "zeros" | "list_fill" => {
                let raw = match args
                    .first()
                    .ok_or_else(|| String::from("zeros(n[, val])"))
                    .and_then(Val::as_i64)
                {
                    Ok(n) => n,
                    Err(e) => return Some(Err(e)),
                };
                let n = raw.max(0) as usize;
                if let Err(e) = self.budget.check_list_len(n) {
                    return Some(Err(e));
                }
                let fill = args.get(1).cloned().unwrap_or(Val::Int(0));
                Ok(Val::List(vec![fill; n]))
            }
            "sqrt" => args
                .first()
                .ok_or_else(|| String::from("sqrt(x)"))
                .and_then(Val::as_f64)
                .map(|x| Val::Float(libm::sqrt(x))),
            "abs" => match args.first() {
                Some(Val::Int(v)) => Ok(Val::Int(v.wrapping_abs())),
                Some(v) => v.as_f64().map(|x| Val::Float(libm::fabs(x))),
                None => Err(String::from("abs(x)")),
            },
            "sin" => args
                .first()
                .ok_or_else(|| String::from("sin(x)"))
                .and_then(Val::as_f64)
                .map(|x| Val::Float(libm::sin(x))),
            "cos" => args
                .first()
                .ok_or_else(|| String::from("cos(x)"))
                .and_then(Val::as_f64)
                .map(|x| Val::Float(libm::cos(x))),
            "tan" => args
                .first()
                .ok_or_else(|| String::from("tan(x)"))
                .and_then(Val::as_f64)
                .map(|x| Val::Float(libm::tan(x))),
            "ln" => args
                .first()
                .ok_or_else(|| String::from("ln(x)"))
                .and_then(Val::as_f64)
                .map(|x| Val::Float(libm::log(x))),
            "floor" => args
                .first()
                .ok_or_else(|| String::from("floor(x)"))
                .and_then(Val::as_f64)
                .map(|x| Val::Int(libm::floor(x) as i64)),
            "ceil" => args
                .first()
                .ok_or_else(|| String::from("ceil(x)"))
                .and_then(Val::as_f64)
                .map(|x| Val::Int(libm::ceil(x) as i64)),
            "min" => match (args.first(), args.get(1)) {
                (Some(Val::Int(x)), Some(Val::Int(y))) => Ok(Val::Int((*x).min(*y))),
                (Some(a), Some(b)) => a
                    .as_f64()
                    .and_then(|fa| b.as_f64().map(|fb| Val::Float(fa.min(fb)))),
                _ => Err(String::from("min(a,b)")),
            },
            "max" => match (args.first(), args.get(1)) {
                (Some(Val::Int(x)), Some(Val::Int(y))) => Ok(Val::Int((*x).max(*y))),
                (Some(a), Some(b)) => a
                    .as_f64()
                    .and_then(|fa| b.as_f64().map(|fb| Val::Float(fa.max(fb)))),
                _ => Err(String::from("max(a,b)")),
            },
            "clamp" => match (args.first(), args.get(1), args.get(2)) {
                (Some(x), Some(lo), Some(hi)) => x.as_i64().and_then(|xv| {
                    lo.as_i64()
                        .and_then(|lov| hi.as_i64().map(|hiv| Val::Int(xv.clamp(lov, hiv))))
                }),
                _ => Err(String::from("clamp(x,lo,hi)")),
            },
            _ => return None,
        };
        Some(res)
    }

    fn eval_call(
        &mut self,
        name: &str,
        mut args: Vec<Val>,
        mut dispatch: Dispatch<'_>,
    ) -> Result<Val, String> {
        // 0. Explicit hosted effect provider (zero args clone!).
        if let Dispatch::Hosted(ref mut h) = dispatch
            && let EffectDispatch::Handled(res) = h.call_effect(name, &mut args)
        {
            self.recycle_args(args);
            return res;
        }

        // 1. User-defined functions and local closures (bounded call depth).
        if let Some((_, params, body)) = self
            .funcs
            .iter()
            .find(|(n, _, _)| n == name)
            .map(|(n, p, b)| (n, Arc::clone(p), Arc::clone(b)))
        {
            self.budget.enter_call()?;
            let mut frame = self.scope_pool.pop().unwrap_or_default();
            frame.reserve(params.len().saturating_sub(frame.len()));
            {
                let mut arg_iter = args.drain(..);
                for p in params.iter() {
                    frame.push((p.clone(), arg_iter.next().unwrap_or(Val::Null)));
                }
            }
            self.recycle_args(args);
            self.scopes.push(frame);
            let res = self.exec_block(&body, false, dispatch);
            self.pop_scope();
            self.budget.leave_call();
            return match res? {
                Flow::Return(v) | Flow::Normal(v) => Ok(v),
                Flow::Break | Flow::Continue => Ok(Val::Null),
            };
        }
        if let Some(Val::Closure(cl_ref)) = self.borrow_var(name) {
            let cl = cl_ref.clone();
            self.budget.enter_call()?;
            let mut cap_scope = self.scope_pool.pop().unwrap_or_default();
            cap_scope.extend(cl.captured.iter().cloned());
            let mut frame = self.scope_pool.pop().unwrap_or_default();
            frame.reserve(cl.params.len().saturating_sub(frame.len()));
            {
                let mut arg_iter = args.drain(..);
                for p in cl.params.iter() {
                    frame.push((p.clone(), arg_iter.next().unwrap_or(Val::Null)));
                }
            }
            self.recycle_args(args);
            let mut closure_scopes = self.closure_scopes_pool.pop().unwrap_or_default();
            closure_scopes.push(cap_scope);
            closure_scopes.push(frame);
            let saved_scopes = core::mem::replace(&mut self.scopes, closure_scopes);
            let res = self.exec_block(&cl.body, false, dispatch);
            self.pop_scope();
            self.pop_scope();
            self.budget.leave_call();
            let mut recycled = core::mem::replace(&mut self.scopes, saved_scopes);
            if self.closure_scopes_pool.len() < 8 {
                recycled.clear();
                self.closure_scopes_pool.push(recycled);
            }
            return match res? {
                Flow::Return(v) | Flow::Normal(v) => Ok(v),
                Flow::Break | Flow::Continue => Ok(Val::Null),
            };
        }

        // 2. Strict pure-language allowlist (zero OS, clock, RNG, or hardware access).
        if let Some(res) = self.eval_pure_intrinsic(name, &mut args) {
            self.recycle_args(args);
            return res;
        }

        // 3. Branch strictly by execution mode: hosted execution ALWAYS fails closed
        //    and NEVER falls through to the general bare-metal systems interpreter.
        let result = match dispatch {
            Dispatch::Hosted(h) => Err(h.deny_unhandled(name)),
            Dispatch::Systems { provider, ctx } => {
                if let Some(res) = provider.call_system(name, &args, ctx) {
                    if ctx.reset_steps {
                        ctx.reset_steps = false;
                        self.budget.reset_steps();
                    }
                    res
                } else {
                    let mut msg = String::new();
                    write_unknown_script_fn_err_into(&mut msg, name);
                    Err(msg)
                }
            }
        };
        self.recycle_args(args);
        result
    }
}

// ============================================================================
// Public Hosted & Systems Execution Entry Points
// ============================================================================

/// Evaluates a parsed [`ScriptProgram`] against an explicit [`HostedEffectProvider`],
/// invoking `App()` if defined. Never falls through to systems intrinsics.
pub fn exec_program_hosted(
    program: &ScriptProgram,
    budget: Rc<ResourceBudget>,
    provider: &mut dyn HostedEffectProvider,
) -> Result<Val, String> {
    let mut vm = Vm::new_with_math_constants(budget);
    let flow = vm.exec_block(&program.stmts, false, Dispatch::Hosted(provider))?;
    if vm.funcs.iter().any(|(n, _, _)| n == "App") {
        return vm.eval_call("App", Vec::new(), Dispatch::Hosted(provider));
    }
    Ok(match flow {
        Flow::Normal(v) | Flow::Return(v) => v,
        Flow::Break | Flow::Continue => Val::Null,
    })
}

/// Evaluates a named top-level function inside a parsed [`ScriptProgram`] against an
/// explicit [`HostedEffectProvider`]. Used for shared generated action handlers.
pub fn exec_function_hosted(
    program: &ScriptProgram,
    fn_name: &str,
    args: Vec<Val>,
    budget: Rc<ResourceBudget>,
    provider: &mut dyn HostedEffectProvider,
) -> Result<Val, String> {
    let mut vm = Vm::new_with_math_constants(budget);
    let _ = vm.exec_block(&program.stmts, false, Dispatch::Hosted(provider))?;
    if !vm.funcs.iter().any(|(n, _, _)| n == fn_name) {
        let mut msg = String::with_capacity(32 + fn_name.len());
        msg.push_str("action function '");
        msg.push_str(fn_name);
        msg.push_str("' not defined");
        return Err(msg);
    }
    vm.eval_call(fn_name, args, Dispatch::Hosted(provider))
}

/// Invokes a captured [`ScriptClosure`] against an explicit [`HostedEffectProvider`]
/// sharing the caller's [`ResourceBudget`]. Never falls through to systems intrinsics.
pub fn invoke_closure_hosted(
    closure: &ScriptClosure,
    args: Vec<Val>,
    budget: Rc<ResourceBudget>,
    provider: &mut dyn HostedEffectProvider,
) -> Result<Val, String> {
    budget.enter_call()?;
    let scopes = build_closure_scopes(&closure.captured, &closure.params, args, || Val::Null);
    let mut vm = Vm::new_closure(Rc::clone(&budget), closure.funcs.clone_handle(), scopes);
    let flow = vm.exec_block(&closure.body, false, Dispatch::Hosted(provider));
    budget.leave_call();
    Ok(match flow? {
        Flow::Normal(v) | Flow::Return(v) => v,
        Flow::Break | Flow::Continue => Val::Null,
    })
}

/// Executes a parsed [`ScriptProgram`] in bare-metal systems mode (`/script` CLI and custom tools).
///
/// Hosted views and previews must never call this function.
pub fn exec_program_systems(
    program: &ScriptProgram,
    limits: ResourceLimits,
    globals: &[(&str, Val)],
    rng_seed: u64,
    provider: &mut dyn SystemsEffectProvider,
) -> Result<SystemsExecOutput, String> {
    let budget = Rc::new(ResourceBudget::new(limits));
    let mut vm = Vm::new_with_math_constants(Rc::clone(&budget));
    for (name, val) in globals {
        vm.set_local_unchecked(String::from(*name), val.clone());
    }
    let mut ctx = SystemsExecCtx {
        rng_state: if rng_seed == 0 { 0xCAFE_BABE } else { rng_seed },
        interactive_frames: 0,
        reset_steps: false,
    };
    let flow = vm.exec_block(
        &program.stmts,
        false,
        Dispatch::Systems {
            provider,
            ctx: &mut ctx,
        },
    )?;
    let return_val = match flow {
        Flow::Normal(v) | Flow::Return(v) => v.to_display(),
        Flow::Break | Flow::Continue => String::from("null"),
    };
    Ok(SystemsExecOutput {
        output: vm.output,
        return_val,
        steps: budget.steps(),
        interactive_frames: ctx.interactive_frames,
    })
}

// ============================================================================
// Host-Testable CranScript Evaluator, Shared State & Isolated Preview Sandbox
// ============================================================================

const H_NS_MODIFIER: u32 = 0xFFFF_0001;
const H_NS_COLOR: u32 = 0xFFFF_0002;
const H_NS_BRUSH: u32 = 0xFFFF_0003;
const H_NS_ARRANGEMENT: u32 = 0xFFFF_0004;
const H_NS_ALIGNMENT: u32 = 0xFFFF_0005;
const H_TAG_MASK: u32 = 0xFF00_0000;
const H_IDX_MASK: u32 = 0x00FF_FFFF;
const H_TAG_STATE: u32 = 0x0100_0000;
const H_TAG_ANIM: u32 = 0x0200_0000;
const H_TAG_SCROLL: u32 = 0x0300_0000;
const H_TAG_TEXT: u32 = 0x0400_0000;
const H_TAG_MOD: u32 = 0x1100_0000;
const H_TAG_COLOR: u32 = 0x1200_0000;
const H_TAG_BRUSH: u32 = 0x1300_0000;
const H_TAG_STYLE: u32 = 0x1400_0000;
const H_TAG_ARR: u32 = 0x1500_0000;
const H_TAG_ALIGN: u32 = 0x1600_0000;
const H_TAG_SPEC: u32 = 0x1700_0000;
const H_TAG_DRAW: u32 = 0x1800_0000;

#[inline]
fn h_tag(tag: u32, idx: usize) -> Val {
    Val::Opaque(tag | ((idx as u32) & H_IDX_MASK))
}

fn format_hosted_diagnostic(err: String) -> PreviewDiagnostic {
    if err.contains("[preview:rights]")
        || err.contains("[hosted:effect]")
        || err.contains("permission denied:")
    {
        PreviewDiagnostic::rights(err)
    } else if err.contains("unknown control") {
        PreviewDiagnostic::controls(err)
    } else {
        PreviewDiagnostic::first_frame(err)
    }
}

fn format_interaction_diagnostic(control: &str, err: String) -> PreviewDiagnostic {
    if err.contains("[preview:rights]")
        || err.contains("[hosted:effect]")
        || err.contains("permission denied:")
    {
        PreviewDiagnostic::rights(err).with_control(control)
    } else {
        PreviewDiagnostic::interaction(Some(String::from(control)), err)
    }
}

fn cell_slot_key(raw: &str) -> String {
    let mut out = String::with_capacity(7 + raw.len());
    write_compose_cell_key_into(raw, &mut out);
    out
}

/// Formats `"__cell:<key>"` into a stack buffer with zero heap allocation when it fits.
pub fn format_cell_slot_key_stack<'a>(key: &str, buf: &'a mut [u8; 96]) -> Option<&'a str> {
    const PREFIX: &[u8] = b"__cell:";
    let total = PREFIX.len().checked_add(key.len())?;
    if total > buf.len() {
        return None;
    }
    buf[..PREFIX.len()].copy_from_slice(PREFIX);
    buf[PREFIX.len()..total].copy_from_slice(key.as_bytes());
    core::str::from_utf8(&buf[..total]).ok()
}

/// Reads a shared state slot from `snap`, transparently checking reactive cell storage
/// (`__cell:<key>`) before plain slot storage (`<key>`).
pub fn read_shared_state<'a>(snap: &'a AppStateSnapshot, key: &str) -> Option<&'a StateValue> {
    let mut stack_buf = [0u8; 96];
    if let Some(cell_k) = format_cell_slot_key_stack(key, &mut stack_buf)
        && let Some(sv) = snap.slot(cell_k)
    {
        return Some(sv);
    } else if key.len() + 7 > stack_buf.len() {
        let cell_k = cell_slot_key(key);
        if let Some(sv) = snap.slot(&cell_k) {
            return Some(sv);
        }
    }
    snap.slot(key)
}

/// Writes a shared state slot into `snap`, updating `__cell:<key>` in place when a
/// reactive cell exists, updating plain `<key>` if already stored as a plain value,
/// or storing under `__cell:<key>` for brand-new keys so views calling
/// `remember(key, || mutable_state(...))` hydrate seamlessly even when an action ran first.
pub fn write_shared_state(snap: &mut AppStateSnapshot, key: &str, value: StateValue) {
    let cell_k = cell_slot_key(key);
    if snap.slot(&cell_k).is_some() {
        snap.set_slot(cell_k, value);
    } else if snap.slot(key).is_some() {
        snap.set_slot(String::from(key), value);
    } else {
        snap.set_slot(cell_k, value);
    }
}

struct RecordedControl {
    label: String,
    kind: RecordedControlKind,
}

enum RecordedControlKind {
    Button(ScriptClosure),
    Toggle { cl: ScriptClosure, next: bool },
    Slider { cl: ScriptClosure, value: f64 },
    TextField(usize),
    Clickable(ScriptClosure),
}

struct LayoutCursor {
    x: f32,
    y: f32,
    horizontal: bool,
    spacing: f32,
}

#[derive(Clone, Copy, Default)]
struct ModifierLayoutHint {
    width: Option<f32>,
    height: Option<f32>,
}

struct HeadlessCranScriptProvider<'a> {
    snap: &'a mut AppStateSnapshot,
    host: &'a mut dyn AppHost,
    budget: Rc<ResourceBudget>,
    remembers: Vec<(String, Val)>,
    cells: Vec<(String, StateValue)>,
    text_keys: Vec<String>,
    scroll_keys: Vec<String>,
    anims: Vec<f64>,
    mod_hints: Vec<ModifierLayoutHint>,
    layout_stack: Vec<LayoutCursor>,
    semantics: Vec<PlacedSemanticNode>,
    next_sem_id: u64,
    node_count: usize,
    texts: Vec<String>,
    controls: Vec<RecordedControl>,
    draws: Vec<ScriptClosure>,
    slot_seq: u32,
    key_prefix: Vec<String>,
    in_compose: bool,
}

impl<'a> HeadlessCranScriptProvider<'a> {
    fn new(
        snap: &'a mut AppStateSnapshot,
        host: &'a mut dyn AppHost,
        budget: Rc<ResourceBudget>,
        in_compose: bool,
    ) -> Self {
        Self {
            snap,
            host,
            budget,
            remembers: Vec::new(),
            cells: Vec::new(),
            text_keys: Vec::new(),
            scroll_keys: Vec::new(),
            anims: Vec::new(),
            mod_hints: vec![ModifierLayoutHint::default()],
            layout_stack: vec![LayoutCursor {
                x: 0.0,
                y: 0.0,
                horizontal: false,
                spacing: 8.0,
            }],
            semantics: Vec::new(),
            next_sem_id: 1,
            node_count: 0,
            texts: Vec::new(),
            controls: Vec::new(),
            draws: Vec::new(),
            slot_seq: 0,
            key_prefix: Vec::new(),
            in_compose,
        }
    }

    fn mod_hint_from_val(&self, v: &Val) -> Option<ModifierLayoutHint> {
        let id = v.as_opaque()?;
        if (id & H_TAG_MASK) == H_TAG_MOD {
            self.mod_hints.get((id & H_IDX_MASK) as usize).copied()
        } else {
            None
        }
    }

    fn mod_hint_in_args(&self, args: &[Val]) -> ModifierLayoutHint {
        args.iter()
            .find_map(|v| self.mod_hint_from_val(v))
            .unwrap_or_default()
    }

    fn push_mod_hint(&mut self, hint: ModifierLayoutHint) -> Val {
        let idx = self.mod_hints.len();
        self.mod_hints.push(hint);
        h_tag(H_TAG_MOD, idx)
    }

    fn place_semantic(
        &mut self,
        role: SemanticRole,
        label: String,
        default_size: (f32, f32),
        hint: ModifierLayoutHint,
        clickable: bool,
        value_text: Option<String>,
    ) -> SemanticRect {
        let width = hint.width.unwrap_or(default_size.0);
        let height = hint.height.unwrap_or(default_size.1);
        let (x, y) = if let Some(cur) = self.layout_stack.last_mut() {
            let pos = (cur.x, cur.y);
            if cur.horizontal {
                cur.x += width.max(0.0) + cur.spacing;
            } else {
                cur.y += height.max(0.0) + cur.spacing;
            }
            pos
        } else {
            (0.0, 0.0)
        };
        let bounds = SemanticRect::new(x, y, width, height);
        let id = self.next_sem_id;
        self.next_sem_id = self.next_sem_id.saturating_add(1);
        self.semantics.push(PlacedSemanticNode {
            id,
            role,
            label,
            bounds,
            clickable,
            value_text,
        });
        bounds
    }

    fn scoped_key(&mut self, raw: &str) -> String {
        if self.key_prefix.is_empty() {
            String::from(raw)
        } else {
            let mut out = String::with_capacity(raw.len() + self.key_prefix.len() * 8);
            for seg in &self.key_prefix {
                out.push_str(seg);
                out.push('/');
            }
            out.push_str(raw);
            out
        }
    }

    fn auto_key(&mut self, prefix: &str) -> String {
        self.slot_seq = self.slot_seq.wrapping_add(1);
        let mut out = String::with_capacity(prefix.len() + 12 + self.key_prefix.len() * 8);
        for seg in &self.key_prefix {
            out.push_str(seg);
            out.push('/');
        }
        write_prefixed_u64_into(&mut out, prefix, u64::from(self.slot_seq));
        out
    }

    fn lookup_remember(&mut self, key: &str) -> Option<Val> {
        if let Some((_, existing)) = self.remembers.iter().find(|(k, _)| k == key) {
            return Some(existing.clone());
        }
        let cell_k = cell_slot_key(key);
        if let Some(sv) = self.snap.slot(&cell_k).cloned() {
            let idx = self.cells.len();
            self.cells.push((cell_k, sv));
            let handle = h_tag(H_TAG_STATE, idx);
            self.remembers.push((String::from(key), handle.clone()));
            return Some(handle);
        }
        if let Some(sv) = self.snap.slot(key) {
            let val = Val::from_state_value(sv);
            self.remembers.push((String::from(key), val.clone()));
            return Some(val);
        }
        None
    }

    fn store_remember(&mut self, key: String, val: Val) {
        if let Val::Opaque(id) = val
            && (id & H_TAG_MASK) == H_TAG_STATE
        {
            let idx = (id & H_IDX_MASK) as usize;
            let cell_k = cell_slot_key(&key);
            let sv = self
                .cells
                .get(idx)
                .map(|(_, s)| s.clone())
                .unwrap_or(StateValue::Null);
            if let Some(slot) = self.cells.get_mut(idx) {
                slot.0 = cell_k.clone();
            }
            self.snap.set_slot(cell_k, sv);
        } else if let Some(sv) = val.to_state_value() {
            self.snap.set_slot(key.clone(), sv);
        }
        if let Some((_, slot)) = self.remembers.iter_mut().find(|(k, _)| k == &key) {
            *slot = val;
        } else {
            self.remembers.push((key, val));
        }
    }

    fn read_sensor(&self, sensor: Sensor) -> Result<Val, String> {
        let reading = self.host.read_sensor(sensor).map_err(|d| {
            let mut s = String::new();
            d.write_display_into(&mut s);
            s
        })?;
        Ok(reading.map_or(Val::Null, |v| Val::Int(i64::from(v))))
    }

    fn read_task(&self, name: &str, field: &str) -> Result<Val, String> {
        let reading = self.host.read_task_value(name, field).map_err(|d| {
            let mut s = String::new();
            d.write_display_into(&mut s);
            s
        })?;
        Ok(reading.map_or(Val::Null, |v| Val::Int(i64::from(v))))
    }

    fn read_state_slot(&self, key: &str, default: Val) -> Val {
        read_shared_state(self.snap, key)
            .map(Val::from_state_value)
            .unwrap_or(default)
    }

    fn write_state_slot(&mut self, key: &str, val: Val) {
        let sv = val.to_state_value().unwrap_or(StateValue::Null);
        let cell_k = cell_slot_key(key);
        let mut updated_cell = false;
        for (ck, cell_val) in &mut self.cells {
            if ck == &cell_k || ck == key {
                *cell_val = sv.clone();
                updated_cell = true;
            }
        }
        if updated_cell || self.snap.slot(&cell_k).is_some() {
            self.snap.set_slot(cell_k, sv);
        } else if self.snap.slot(key).is_some() {
            self.snap.set_slot(String::from(key), sv);
            if let Some((_, slot)) = self.remembers.iter_mut().find(|(k, _)| k == key) {
                *slot = val;
            }
        } else {
            self.snap.set_slot(cell_k, sv);
        }
    }

    fn invoke_nested(&mut self, cl: &ScriptClosure, args: Vec<Val>) -> Result<Val, String> {
        invoke_closure_hosted(cl, args, Rc::clone(&self.budget), self)
    }
}

impl HostedEffectProvider for HeadlessCranScriptProvider<'_> {
    fn resolve_global(&mut self, name: &str) -> Option<Val> {
        match name {
            "Modifier" => Some(Val::Opaque(H_NS_MODIFIER)),
            "Color" => Some(Val::Opaque(H_NS_COLOR)),
            "Brush" => Some(Val::Opaque(H_NS_BRUSH)),
            "Arrangement" => Some(Val::Opaque(H_NS_ARRANGEMENT)),
            "Alignment" => Some(Val::Opaque(H_NS_ALIGNMENT)),
            _ => None,
        }
    }

    fn deny_unhandled(&self, name: &str) -> String {
        let mut err = String::new();
        if !authorize_intrinsic_into(name, self.host.rights(), &mut err) {
            let mut out = String::with_capacity(18 + err.len());
            out.push_str("[preview:rights] ");
            out.push_str(&err);
            return out;
        }
        push_unhandled_hosted_effect_err(name)
    }

    fn read_field(&mut self, recv: Val, name: &str) -> Result<Val, String> {
        let Some(id) = recv.as_opaque() else {
            let mut msg = String::new();
            write_host_field_err_into(&mut msg, name);
            return Err(msg);
        };
        match id {
            H_NS_MODIFIER if name == "empty" => Ok(h_tag(H_TAG_MOD, 0)),
            H_NS_COLOR => Ok(h_tag(H_TAG_COLOR, 0)),
            H_NS_ARRANGEMENT => Ok(h_tag(H_TAG_ARR, 0)),
            H_NS_ALIGNMENT => Ok(h_tag(H_TAG_ALIGN, 0)),
            x if (x & H_TAG_MASK) == H_TAG_STATE && name == "value" => {
                let idx = (x & H_IDX_MASK) as usize;
                Ok(self
                    .cells
                    .get(idx)
                    .map(|(_, sv)| Val::from_state_value(sv))
                    .unwrap_or(Val::Null))
            }
            x if (x & H_TAG_MASK) == H_TAG_ANIM && name == "value" => {
                let idx = (x & H_IDX_MASK) as usize;
                Ok(Val::Float(*self.anims.get(idx).unwrap_or(&0.0)))
            }
            x if (x & H_TAG_MASK) == H_TAG_DRAW && name == "width" => Ok(Val::Float(320.0)),
            x if (x & H_TAG_MASK) == H_TAG_DRAW && name == "height" => Ok(Val::Float(140.0)),
            _ => {
                let mut msg = String::new();
                write_host_field_err_into(&mut msg, name);
                Err(msg)
            }
        }
    }

    fn call_method(&mut self, recv: Val, name: &str, args: Vec<Val>) -> Result<Val, String> {
        let Some(id) = recv.as_opaque() else {
            let mut msg = String::new();
            write_host_method_err_into(&mut msg, name);
            return Err(msg);
        };
        match id {
            x if x == H_NS_MODIFIER || (x & H_TAG_MASK) == H_TAG_MOD => {
                let mut hint = if x == H_NS_MODIFIER {
                    ModifierLayoutHint::default()
                } else {
                    self.mod_hints
                        .get((x & H_IDX_MASK) as usize)
                        .copied()
                        .unwrap_or_default()
                };
                match name {
                    "width" | "required_width" => {
                        if let Some(Ok(w)) = args.first().map(Val::as_f32) {
                            hint.width = Some(w);
                        }
                    }
                    "height" | "required_height" => {
                        if let Some(Ok(h)) = args.first().map(Val::as_f32) {
                            hint.height = Some(h);
                        }
                    }
                    "size" | "size_points" | "required_size" => {
                        if let Some(Ok(w)) = args.first().map(Val::as_f32) {
                            let h = args.get(1).and_then(|v| v.as_f32().ok()).unwrap_or(w);
                            hint.width = Some(w);
                            hint.height = Some(h);
                        }
                    }
                    "clickable" | "clickable_xy" | "clickable_on_press" => {
                        if let Some(cl) = args.first().and_then(Val::as_closure) {
                            let lbl = self.auto_key("click");
                            self.place_semantic(
                                SemanticRole::Button,
                                lbl.clone(),
                                (88.0, 32.0),
                                hint,
                                true,
                                None,
                            );
                            self.controls.push(RecordedControl {
                                label: lbl,
                                kind: RecordedControlKind::Clickable(cl),
                            });
                        }
                    }
                    "draw_behind" | "draw_with_content" => {
                        if let Some(cl) = args.first().and_then(Val::as_closure) {
                            self.draws.push(cl);
                        }
                    }
                    _ => {}
                }
                Ok(self.push_mod_hint(hint))
            }
            H_NS_COLOR => Ok(h_tag(H_TAG_COLOR, 0)),
            H_NS_BRUSH => Ok(h_tag(H_TAG_BRUSH, 0)),
            H_NS_ARRANGEMENT => Ok(h_tag(H_TAG_ARR, 0)),
            x if (x & H_TAG_MASK) == H_TAG_COLOR && name == "alpha" => Ok(h_tag(H_TAG_COLOR, 0)),
            x if (x & H_TAG_MASK) == H_TAG_STATE => {
                let idx = (x & H_IDX_MASK) as usize;
                match name {
                    "get" => Ok(self
                        .cells
                        .get(idx)
                        .map(|(_, sv)| Val::from_state_value(sv))
                        .unwrap_or(Val::Null)),
                    "set" => {
                        let v = args.into_iter().next().unwrap_or(Val::Null);
                        let sv = v.to_state_value().unwrap_or(StateValue::Null);
                        if let Some((slot_key, cell)) = self.cells.get_mut(idx) {
                            *cell = sv.clone();
                            if !slot_key.is_empty() {
                                let k = slot_key.clone();
                                self.snap.set_slot(k, sv);
                            }
                        }
                        Ok(Val::Null)
                    }
                    _ => {
                        let mut msg = String::new();
                        write_host_method_err_into(&mut msg, name);
                        Err(msg)
                    }
                }
            }
            x if (x & H_TAG_MASK) == H_TAG_ANIM => {
                let idx = (x & H_IDX_MASK) as usize;
                match name {
                    "value" | "target" => Ok(Val::Float(*self.anims.get(idx).unwrap_or(&0.0))),
                    "is_running" => Ok(Val::Bool(false)),
                    "snap_to" => {
                        let v = args.first().ok_or("snap_to(v)")?.as_f64()?;
                        if let Some(slot) = self.anims.get_mut(idx) {
                            *slot = v;
                        }
                        Ok(Val::Null)
                    }
                    "animate_to" => {
                        let v = args.first().ok_or("animate_to(v)")?.as_f64()?;
                        self.host.schedule_timer(16).map_err(|d| {
                            let mut s = String::new();
                            d.write_display_into(&mut s);
                            s
                        })?;
                        if let Some(slot) = self.anims.get_mut(idx) {
                            *slot = v;
                        }
                        Ok(Val::Null)
                    }
                    _ => {
                        let mut msg = String::new();
                        write_host_method_err_into(&mut msg, name);
                        Err(msg)
                    }
                }
            }
            x if (x & H_TAG_MASK) == H_TAG_SCROLL => {
                let idx = (x & H_IDX_MASK) as usize;
                let key = self
                    .scroll_keys
                    .get(idx)
                    .cloned()
                    .ok_or("invalid ScrollState")?;
                match name {
                    "value" => Ok(Val::Float(f64::from(self.snap.scroll(&key).unwrap_or(0.0)))),
                    "scroll_to" => {
                        let px = args.first().ok_or("scroll_to(px)")?.as_f32()?;
                        self.snap.set_scroll(key, px);
                        Ok(Val::Null)
                    }
                    _ => {
                        let mut msg = String::new();
                        write_host_method_err_into(&mut msg, name);
                        Err(msg)
                    }
                }
            }
            x if (x & H_TAG_MASK) == H_TAG_TEXT => {
                let idx = (x & H_IDX_MASK) as usize;
                let key = self
                    .text_keys
                    .get(idx)
                    .cloned()
                    .ok_or("invalid TextFieldState")?;
                match name {
                    "text" => Ok(Val::Str(String::from(self.snap.text(&key).unwrap_or("")))),
                    "set" => {
                        let txt = args
                            .into_iter()
                            .next()
                            .map(|v| v.to_display())
                            .unwrap_or_default();
                        self.snap.set_text(key, txt);
                        Ok(Val::Null)
                    }
                    _ => {
                        let mut msg = String::new();
                        write_host_method_err_into(&mut msg, name);
                        Err(msg)
                    }
                }
            }
            x if (x & H_TAG_MASK) == H_TAG_DRAW => match name {
                "width" => Ok(Val::Float(320.0)),
                "height" => Ok(Val::Float(140.0)),
                "rect" | "round_rect" | "stroke_rect" | "stroke_round_rect" | "circle"
                | "stroke_circle" | "line" | "draw_content" => Ok(Val::Null),
                _ => {
                    let mut msg = String::new();
                    write_host_method_err_into(&mut msg, name);
                    Err(msg)
                }
            },
            _ => {
                let mut msg = String::new();
                write_host_method_err_into(&mut msg, name);
                Err(msg)
            }
        }
    }

    fn call_effect(&mut self, name: &str, args: &mut Vec<Val>) -> EffectDispatch {
        let res = match name {
            "Modifier" => Ok(h_tag(H_TAG_MOD, 0)),
            "TextStyle" => Ok(h_tag(H_TAG_STYLE, 0)),
            "spring" | "tween" => Ok(h_tag(H_TAG_SPEC, 0)),
            "frame_time_secs" => Ok(Val::Float((self.host.now_ms() as f64) * 1e-3)),
            "now_ms" => Ok(Val::Int(self.host.now_ms() as i64)),
            "now_us" => Ok(Val::Int((self.host.now_ms().saturating_mul(1000)) as i64)),
            "state_get" => match args.first() {
                Some(k) => {
                    let key = k.as_str_cow();
                    let default = args.get(1).cloned().unwrap_or(Val::Null);
                    Ok(self.read_state_slot(&key, default))
                }
                None => Err(String::from("state_get(key[, default])")),
            },
            "state_set" => match (args.first(), args.get(1)) {
                (Some(k), Some(v)) => {
                    let key = String::from(k.as_str_cow().as_ref());
                    let val = v.clone();
                    self.write_state_slot(&key, val);
                    Ok(Val::Null)
                }
                _ => Err(String::from("state_set(key, value)")),
            },
            "query_set" => {
                let key = args.first().map(Val::to_display).unwrap_or_default();
                let val = args
                    .get(1)
                    .and_then(Val::to_state_value)
                    .unwrap_or(StateValue::Null);
                self.snap.set_query(key, val);
                Ok(Val::Null)
            }
            "sensor_value" => match args.first() {
                Some(k_val) => {
                    let k = k_val.as_str_cow();
                    match parse_compose_sensor_key(&k) {
                        Some(sensor) => self.read_sensor(sensor),
                        None => {
                            let mut err = String::with_capacity(20 + k.len());
                            write_compose_unknown_sensor_into(&mut err, &k);
                            Err(err)
                        }
                    }
                }
                None => Err(String::from("sensor_value(key)")),
            },
            "temp_cpu" => self.read_sensor(Sensor::Cpu),
            "temp_gpu" => self.read_sensor(Sensor::Gpu),
            "fan_cpu" => self.read_sensor(Sensor::CpuFan),
            "fan_gpu" => self.read_sensor(Sensor::GpuFan),
            "cpu_mhz" => self.read_sensor(Sensor::Clock),
            "task_value" => match (args.first(), args.get(1)) {
                (Some(n), Some(f)) => {
                    let name_s = n.as_str_cow();
                    let field_s = f.as_str_cow();
                    self.read_task(&name_s, &field_s)
                }
                (None, _) => Err(String::from("task_value(name, field)")),
                (_, None) => Err(String::from("expected peak or latest")),
            },
            "timer_after" => {
                let ms = args
                    .first()
                    .and_then(|v| v.as_i64().ok())
                    .unwrap_or(16)
                    .clamp(1, 60_000) as u64;
                self.host
                    .schedule_timer(ms)
                    .map(|_| Val::Bool(true))
                    .map_err(|d| {
                        let mut s = String::new();
                        d.write_display_into(&mut s);
                        s
                    })
            }
            "timer_every" => match (args.first(), args.get(1)) {
                (Some(ms_v), Some(handler_v)) => {
                    let ms = ms_v.as_i64().unwrap_or(250).clamp(1, 3_600_000) as u64;
                    let handler = handler_v.as_str_cow();
                    let arg = args.get(2).map(Val::to_display);
                    self.host
                        .schedule_periodic_action(ms, &handler, arg.as_deref())
                        .map(|id| Val::Int(id as i64))
                        .map_err(|d| {
                            let mut s = String::new();
                            d.write_display_into(&mut s);
                            s
                        })
                }
                _ => Err(String::from("timer_every(interval_ms, handler[, arg])")),
            },
            "invoke_action" => match args.first().map(Val::as_i64) {
                Some(Ok(raw)) if raw > 0 => {
                    let id = ActionId(raw as u64);
                    let caller = ActionCaller::GeneratedApp(
                        self.host.caller_instance().unwrap_or(InstanceId(0)),
                    );
                    let arg = args.get(1).map(Val::to_display);
                    self.host
                        .invoke_action_with_arg(id, caller, arg.as_deref())
                        .map(|()| Val::Bool(true))
                        .map_err(|d| {
                            let mut s = String::new();
                            d.write_display_into(&mut s);
                            s
                        })
                }
                _ => Err(String::from("invoke_action expects positive ActionId")),
            },
            "mutable_state" => {
                let init = args.first().cloned().unwrap_or(Val::Null);
                let idx = self.cells.len();
                self.cells.push((
                    String::new(),
                    init.to_state_value().unwrap_or(StateValue::Null),
                ));
                Ok(h_tag(H_TAG_STATE, idx))
            }
            "animatable" => {
                let init = args.first().and_then(|v| v.as_f64().ok()).unwrap_or(0.0);
                let idx = self.anims.len();
                self.anims.push(init);
                Ok(h_tag(H_TAG_ANIM, idx))
            }
            "remember" => {
                let (key, rest_idx) =
                    if args.len() > 1 && matches!(args.first(), Some(Val::Str(_) | Val::Int(_))) {
                        let raw = args[0].to_display();
                        (self.scoped_key(&raw), 1usize)
                    } else {
                        (self.auto_key("rem"), 0usize)
                    };
                if let Some(existing) = self.lookup_remember(&key) {
                    Ok(existing)
                } else if let Some(cl) = args.get(rest_idx).and_then(Val::as_closure) {
                    self.invoke_nested(&cl, Vec::new()).inspect(|val| {
                        self.store_remember(key, val.clone());
                    })
                } else {
                    let val = args.get(rest_idx).cloned().unwrap_or(Val::Null);
                    self.store_remember(key, val.clone());
                    Ok(val)
                }
            }
            "derived_state" => {
                let rest_idx = usize::from(
                    args.len() > 1 && matches!(args.first(), Some(Val::Str(_) | Val::Int(_))),
                );
                if let Some(cl) = args.get(rest_idx).and_then(Val::as_closure) {
                    self.invoke_nested(&cl, Vec::new())
                } else {
                    Ok(args.get(rest_idx).cloned().unwrap_or(Val::Null))
                }
            }
            "launched_effect" => {
                let (slot_k, dep_val, cl_opt) = if args.len() >= 3 {
                    let raw = args[0].to_display();
                    (
                        self.scoped_key(&raw),
                        args[1].to_display(),
                        args[2].as_closure(),
                    )
                } else if args.len() == 2 {
                    (
                        self.auto_key("eff"),
                        args[0].to_display(),
                        args[1].as_closure(),
                    )
                } else {
                    return EffectDispatch::Handled(Err(String::from(
                        "launched_effect(key, || { ... })",
                    )));
                };
                let differs = self.snap.effect(&slot_k) != Some(dep_val.as_str());
                if differs {
                    self.snap.set_effect(slot_k, dep_val);
                    if let Some(cl) = cl_opt {
                        self.invoke_nested(&cl, Vec::new())
                    } else {
                        Ok(Val::Null)
                    }
                } else {
                    Ok(Val::Null)
                }
            }
            "remember_scroll_state" => {
                let key = match args.first() {
                    Some(v) => {
                        let raw = v.to_display();
                        self.scoped_key(&raw)
                    }
                    None => self.auto_key("scr"),
                };
                if let Some(existing) = self.lookup_remember(&key) {
                    Ok(existing)
                } else {
                    if self.snap.scroll(&key).is_none() {
                        self.snap.set_scroll(key.clone(), 0.0);
                    }
                    let idx = self.scroll_keys.len();
                    self.scroll_keys.push(key.clone());
                    let handle = h_tag(H_TAG_SCROLL, idx);
                    self.remembers.push((key, handle.clone()));
                    Ok(handle)
                }
            }
            "remember_text_state" => {
                let has_key = args.len() >= 2;
                let key = if has_key {
                    let raw = args[0].to_display();
                    self.scoped_key(&raw)
                } else {
                    self.auto_key("txt")
                };
                if let Some(existing) = self.lookup_remember(&key) {
                    Ok(existing)
                } else {
                    let init = args
                        .get(usize::from(has_key))
                        .map(Val::to_display)
                        .unwrap_or_default();
                    if self.snap.text(&key).is_none() {
                        self.snap.set_text(key.clone(), init);
                    }
                    let idx = self.text_keys.len();
                    self.text_keys.push(key.clone());
                    let handle = h_tag(H_TAG_TEXT, idx);
                    self.remembers.push((key, handle.clone()));
                    Ok(handle)
                }
            }
            "animate_float" => {
                let target_idx = usize::from(matches!(args.first(), Some(Val::Str(_))));
                match args
                    .get(target_idx)
                    .ok_or_else(|| String::from("animate_float(target, spec?)"))
                    .and_then(Val::as_f64)
                {
                    Ok(v) => Ok(Val::Float(v)),
                    Err(e) => Err(e),
                }
            }
            "animate_color" => Ok(h_tag(H_TAG_COLOR, 0)),
            "key" => {
                if !self.in_compose {
                    return EffectDispatch::Handled(Err(String::from(
                        "key is only valid during composition",
                    )));
                }
                let Some(cl) = args.get(1).and_then(Val::as_closure) else {
                    return EffectDispatch::Handled(Err(String::from("key(id, || { ... })")));
                };
                let seg = args.first().map(Val::to_display).unwrap_or_default();
                self.key_prefix.push(seg);
                let out = self.invoke_nested(&cl, Vec::new()).map(|_| Val::Null);
                self.key_prefix.pop();
                out
            }
            "Column" | "Row" | "Box" | "Card" | "Surface" => {
                if !self.in_compose {
                    return EffectDispatch::Handled(Err(String::from(
                        "layout container is only valid during composition",
                    )));
                }
                self.node_count += 1;
                let hint = self.mod_hint_in_args(args);
                let bounds = self.place_semantic(
                    SemanticRole::Container,
                    String::from(name),
                    (320.0, 48.0),
                    hint,
                    false,
                    None,
                );
                if let Some(cl) = args.iter().find_map(Val::as_closure) {
                    self.layout_stack.push(LayoutCursor {
                        x: bounds.x,
                        y: bounds.y,
                        horizontal: name == "Row",
                        spacing: 8.0,
                    });
                    let out = self.invoke_nested(&cl, Vec::new()).map(|_| Val::Null);
                    self.layout_stack.pop();
                    out
                } else {
                    Ok(Val::Null)
                }
            }
            "Spacer" | "Divider" | "ProgressBar" => {
                if !self.in_compose {
                    return EffectDispatch::Handled(Err(String::from(
                        "control is only valid during composition",
                    )));
                }
                self.node_count += 1;
                let hint = self.mod_hint_in_args(args);
                let _ = self.place_semantic(
                    SemanticRole::Container,
                    String::from(name),
                    (120.0, 12.0),
                    hint,
                    false,
                    None,
                );
                Ok(Val::Null)
            }
            "Text" => {
                if !self.in_compose {
                    return EffectDispatch::Handled(Err(String::from(
                        "Text is only valid during composition",
                    )));
                }
                let Some(txt) = args.first().map(Val::to_display) else {
                    return EffectDispatch::Handled(Err(String::from("Text(str, ...)")));
                };
                self.node_count += 1;
                let hint = self.mod_hint_in_args(args);
                let est_w = ((txt.len().max(1) as f32) * 8.0).clamp(24.0, 480.0);
                let _ = self.place_semantic(
                    SemanticRole::Text,
                    txt.clone(),
                    (est_w, 20.0),
                    hint,
                    false,
                    Some(txt.clone()),
                );
                self.texts.push(txt);
                Ok(Val::Null)
            }
            "Button" => {
                if !self.in_compose {
                    return EffectDispatch::Handled(Err(String::from(
                        "Button is only valid during composition",
                    )));
                }
                self.node_count += 1;
                let hint = self.mod_hint_in_args(args);
                let mut on_click = None;
                let mut content = None;
                let mut label = None;
                for v in args.iter() {
                    if let Some(cl) = v.as_closure() {
                        if on_click.is_none() {
                            on_click = Some(cl);
                        } else if content.is_none() {
                            content = Some(cl);
                        }
                    } else if let Val::Str(s) = v
                        && label.is_none()
                    {
                        label = Some(s.clone());
                    }
                }
                let ctrl_label = label.clone().unwrap_or_else(|| {
                    let mut out = String::with_capacity(16);
                    write_prefixed_u64_into(&mut out, "button#", (self.controls.len() + 1) as u64);
                    out
                });
                let est_w = ((ctrl_label.len().max(2) as f32) * 9.0 + 24.0).clamp(56.0, 280.0);
                let _ = self.place_semantic(
                    SemanticRole::Button,
                    ctrl_label.clone(),
                    (est_w, 32.0),
                    hint,
                    true,
                    label.clone(),
                );
                if let Some(s) = label {
                    self.texts.push(s);
                }
                if let Some(cl) = on_click {
                    self.controls.push(RecordedControl {
                        label: ctrl_label,
                        kind: RecordedControlKind::Button(cl),
                    });
                }
                if let Some(cl) = content {
                    self.invoke_nested(&cl, Vec::new()).map(|_| Val::Null)
                } else {
                    Ok(Val::Null)
                }
            }
            "TextField" => {
                if !self.in_compose {
                    return EffectDispatch::Handled(Err(String::from(
                        "TextField is only valid during composition",
                    )));
                }
                let Some(id) = args.first().and_then(Val::as_opaque) else {
                    return EffectDispatch::Handled(Err(String::from(
                        "TextField expects remember_text_state(...)",
                    )));
                };
                if (id & H_TAG_MASK) != H_TAG_TEXT {
                    return EffectDispatch::Handled(Err(String::from(
                        "TextField expects remember_text_state(...)",
                    )));
                }
                let idx = (id & H_IDX_MASK) as usize;
                let Some(lbl) = self.text_keys.get(idx).cloned() else {
                    return EffectDispatch::Handled(Err(String::from("invalid TextFieldState")));
                };
                self.node_count += 1;
                let hint = self.mod_hint_in_args(args);
                let cur_text = self.snap.text(&lbl).map(String::from);
                let _ = self.place_semantic(
                    SemanticRole::TextField,
                    lbl.clone(),
                    (200.0, 32.0),
                    hint,
                    true,
                    cur_text,
                );
                self.controls.push(RecordedControl {
                    label: lbl,
                    kind: RecordedControlKind::TextField(idx),
                });
                Ok(Val::Null)
            }
            "Slider" => {
                if !self.in_compose {
                    return EffectDispatch::Handled(Err(String::from(
                        "Slider is only valid during composition",
                    )));
                }
                self.node_count += 1;
                let hint = self.mod_hint_in_args(args);
                if let Some(cl) = args.iter().find_map(Val::as_closure) {
                    let mut lbl = String::with_capacity(16);
                    write_prefixed_u64_into(&mut lbl, "slider#", (self.controls.len() + 1) as u64);
                    let _ = self.place_semantic(
                        SemanticRole::Slider,
                        lbl.clone(),
                        (180.0, 28.0),
                        hint,
                        true,
                        args.first().map(Val::to_display),
                    );
                    self.controls.push(RecordedControl {
                        label: lbl,
                        kind: RecordedControlKind::Slider { cl, value: 0.5 },
                    });
                }
                Ok(Val::Null)
            }
            "Switch" => {
                if !self.in_compose {
                    return EffectDispatch::Handled(Err(String::from(
                        "Switch is only valid during composition",
                    )));
                }
                self.node_count += 1;
                let hint = self.mod_hint_in_args(args);
                let checked = args.first().is_some_and(Val::is_truthy);
                if let Some(cl) = args.iter().find_map(Val::as_closure) {
                    let mut lbl = String::with_capacity(16);
                    write_prefixed_u64_into(&mut lbl, "switch#", (self.controls.len() + 1) as u64);
                    let _ = self.place_semantic(
                        SemanticRole::Switch,
                        lbl.clone(),
                        (48.0, 28.0),
                        hint,
                        true,
                        Some(String::from(if checked { "on" } else { "off" })),
                    );
                    self.controls.push(RecordedControl {
                        label: lbl,
                        kind: RecordedControlKind::Toggle { cl, next: !checked },
                    });
                }
                Ok(Val::Null)
            }
            "Checkbox" => {
                if !self.in_compose {
                    return EffectDispatch::Handled(Err(String::from(
                        "Checkbox is only valid during composition",
                    )));
                }
                self.node_count += 1;
                let hint = self.mod_hint_in_args(args);
                let checked = args.first().is_some_and(Val::is_truthy);
                let label = args.iter().find_map(|v| match v {
                    Val::Str(s) => Some(s.clone()),
                    _ => None,
                });
                if let Some(ref s) = label {
                    self.texts.push(s.clone());
                }
                if let Some(cl) = args.iter().find_map(Val::as_closure) {
                    let lbl = label.unwrap_or_else(|| {
                        let mut out = String::with_capacity(20);
                        write_prefixed_u64_into(
                            &mut out,
                            "checkbox#",
                            (self.controls.len() + 1) as u64,
                        );
                        out
                    });
                    let _ = self.place_semantic(
                        SemanticRole::Checkbox,
                        lbl.clone(),
                        (120.0, 24.0),
                        hint,
                        true,
                        Some(String::from(if checked { "checked" } else { "unchecked" })),
                    );
                    self.controls.push(RecordedControl {
                        label: lbl,
                        kind: RecordedControlKind::Toggle { cl, next: !checked },
                    });
                }
                Ok(Val::Null)
            }
            "Canvas" => {
                if !self.in_compose {
                    return EffectDispatch::Handled(Err(String::from(
                        "Canvas is only valid during composition",
                    )));
                }
                let Some(cl) = args.iter().find_map(Val::as_closure) else {
                    return EffectDispatch::Handled(Err(String::from(
                        "Canvas(modifier, |c| { ... })",
                    )));
                };
                self.node_count += 1;
                let hint = self.mod_hint_in_args(args);
                let _ = self.place_semantic(
                    SemanticRole::Canvas,
                    String::from("Canvas"),
                    (320.0, 140.0),
                    hint,
                    false,
                    None,
                );
                self.draws.push(cl);
                Ok(Val::Null)
            }
            "ShaderRect" => {
                if !self.in_compose {
                    return EffectDispatch::Handled(Err(String::from(
                        "ShaderRect is only valid during composition",
                    )));
                }
                let handle_arg = if args.len() >= 2 {
                    args.get(1)
                } else {
                    args.first()
                };
                let handle_id = match handle_arg.and_then(|v| v.as_i64().ok()) {
                    Some(v) if v > 0 => v as u64,
                    _ => {
                        return EffectDispatch::Handled(Err(String::from(
                            "ShaderRect(modifier?, handle_id) requires a positive integer shader handle",
                        )));
                    }
                };
                self.node_count += 1;
                let hint = self.mod_hint_in_args(args);
                let mut label = String::with_capacity(32);
                write_prefixed_u64_into(&mut label, "ShaderRect#", handle_id);
                let _ = self.place_semantic(
                    SemanticRole::Canvas,
                    label,
                    (160.0, 120.0),
                    hint,
                    false,
                    None,
                );
                Ok(Val::Null)
            }
            "LazyColumn" => {
                if !self.in_compose {
                    return EffectDispatch::Handled(Err(String::from(
                        "LazyColumn is only valid during composition",
                    )));
                }
                let count = args
                    .first()
                    .and_then(|v| v.as_i64().ok())
                    .unwrap_or(0)
                    .clamp(0, 8) as usize;
                let Some(cl) = args.iter().find_map(Val::as_closure) else {
                    return EffectDispatch::Handled(Err(String::from(
                        "LazyColumn(count, modifier?, spacing?, |i| { ... })",
                    )));
                };
                self.node_count += 1;
                let hint = self.mod_hint_in_args(args);
                let bounds = self.place_semantic(
                    SemanticRole::List,
                    String::from("LazyColumn"),
                    (320.0, 160.0),
                    hint,
                    false,
                    None,
                );
                let sk = self.auto_key("lazy_scr");
                if self.snap.scroll(&sk).is_none() {
                    self.snap.set_scroll(sk, 0.0);
                }
                self.layout_stack.push(LayoutCursor {
                    x: bounds.x,
                    y: bounds.y,
                    horizontal: false,
                    spacing: 6.0,
                });
                for i in 0..count {
                    let mut seg = String::with_capacity(12);
                    push_u64_dec(&mut seg, i as u64);
                    self.key_prefix.push(seg);
                    let res = self.invoke_nested(&cl, vec![Val::Int(i as i64)]);
                    self.key_prefix.pop();
                    if let Err(err) = res {
                        self.layout_stack.pop();
                        return EffectDispatch::Handled(Err(err));
                    }
                }
                self.layout_stack.pop();
                Ok(Val::Null)
            }
            _ => return EffectDispatch::NotAnEffect,
        };
        EffectDispatch::Handled(res)
    }
}

/// Real CranScript [`AppEvaluator`] backed by a parse-once [`RevisionProgramCache`],
/// explicit [`AppHost`] effect dispatch, shared action/view state, and hard [`ResourceLimits`].
pub struct HostedCranScriptEvaluator {
    cache: RevisionProgramCache,
    frame_limits: ResourceLimits,
    event_limits: ResourceLimits,
    draw_limits: ResourceLimits,
    bound_revision: Option<(AppId, RevisionId)>,
    last_semantics: Vec<PlacedSemanticNode>,
}

impl Default for HostedCranScriptEvaluator {
    fn default() -> Self {
        Self::new(
            ResourceLimits::hosted_frame(),
            ResourceLimits::hosted_event(),
            ResourceLimits::hosted_draw(),
        )
    }
}

impl HostedCranScriptEvaluator {
    /// Creates an evaluator with explicit frame, event/action, and draw resource limits.
    pub const fn new(
        frame_limits: ResourceLimits,
        event_limits: ResourceLimits,
        draw_limits: ResourceLimits,
    ) -> Self {
        Self {
            cache: RevisionProgramCache::new(),
            frame_limits,
            event_limits,
            draw_limits,
            bound_revision: None,
            last_semantics: Vec::new(),
        }
    }

    /// Creates an evaluator configured with tighter preview resource limits.
    pub const fn for_preview() -> Self {
        Self::new(
            ResourceLimits::preview(),
            ResourceLimits::preview(),
            ResourceLimits::hosted_draw(),
        )
    }

    /// Returns total source parses performed so far.
    pub fn parse_count(&self) -> u64 {
        self.cache.parse_count()
    }

    /// Returns total cache hits served without re-parsing.
    pub fn cache_hits(&self) -> u64 {
        self.cache.cache_hits()
    }

    /// Exposes the underlying [`RevisionProgramCache`] for promotion or invalidation.
    pub fn cache_mut(&mut self) -> &mut RevisionProgramCache {
        &mut self.cache
    }

    /// Reads the underlying [`RevisionProgramCache`].
    pub fn cache(&self) -> &RevisionProgramCache {
        &self.cache
    }

    fn resolve_program(&mut self, code: &str) -> Result<Arc<ScriptProgram>, PreviewDiagnostic> {
        let res = match self.bound_revision {
            Some((app_id, revision)) => self.cache.get_or_parse_revision(
                app_id,
                revision,
                code,
                Some(COMPOSE_CONTROL_CONSTRUCTORS),
            ),
            None => self
                .cache
                .get_or_parse_staged(code, Some(COMPOSE_CONTROL_CONSTRUCTORS)),
        };
        res.map_err(|msg| {
            if msg.contains("unknown control") {
                PreviewDiagnostic::controls(msg)
            } else {
                PreviewDiagnostic::parse(msg)
            }
        })
    }

    /// Runs a side-effect-free preview of an optional action handler + view frame on an
    /// isolated clone of `live_state`, leaving `live_state` untouched and tearing down
    /// all preview timers and grants automatically.
    pub fn preview_action_and_view(
        &mut self,
        code: &str,
        action: Option<(&str, Option<&str>)>,
        live_state: &AppStateSnapshot,
        services: &mut PreviewServices,
    ) -> Result<(Option<StateValue>, EvaluatedFrame, AppStateSnapshot), PreviewDiagnostic> {
        let mut isolated_state = live_state.clone();
        let saved_frame = self.frame_limits;
        let saved_event = self.event_limits;
        self.frame_limits = ResourceLimits::preview();
        self.event_limits = ResourceLimits::preview();
        let outcome = (|| {
            self.parse_and_check_controls(code)?;
            let action_ret = if let Some((handler, arg)) = action {
                Some(self.invoke_action_handler(
                    code,
                    handler,
                    arg,
                    &mut isolated_state,
                    services,
                )?)
            } else {
                None
            };
            let frame = self.eval_frame(code, &mut isolated_state, services)?;
            Ok((action_ret, frame, isolated_state))
        })();
        self.frame_limits = saved_frame;
        self.event_limits = saved_event;
        services.teardown();
        outcome
    }
}

impl AppEvaluator for HostedCranScriptEvaluator {
    fn bind_revision(&mut self, app_id: AppId, revision: RevisionId) {
        self.bound_revision = Some((app_id, revision));
    }

    fn unbind_revision(&mut self) {
        self.bound_revision = None;
    }

    fn placed_semantics(&self) -> &[PlacedSemanticNode] {
        &self.last_semantics
    }

    fn parse_and_check_controls(&mut self, code: &str) -> Result<(), PreviewDiagnostic> {
        self.resolve_program(code).map(|_| ())
    }

    fn eval_frame(
        &mut self,
        code: &str,
        state: &mut AppStateSnapshot,
        host: &mut dyn AppHost,
    ) -> Result<EvaluatedFrame, PreviewDiagnostic> {
        let prog = self.resolve_program(code)?;
        let budget = Rc::new(ResourceBudget::new(self.frame_limits));
        let mut provider = HeadlessCranScriptProvider::new(state, host, Rc::clone(&budget), true);
        exec_program_hosted(&prog, Rc::clone(&budget), &mut provider)
            .map_err(format_hosted_diagnostic)?;

        let draws = core::mem::take(&mut provider.draws);
        provider.in_compose = false;
        let draw_budget = Rc::new(ResourceBudget::new(self.draw_limits));
        for draw_cl in draws {
            draw_budget.reset();
            provider.budget = Rc::clone(&draw_budget);
            invoke_closure_hosted(
                &draw_cl,
                vec![h_tag(H_TAG_DRAW, 0)],
                Rc::clone(&draw_budget),
                &mut provider,
            )
            .map_err(format_hosted_diagnostic)?;
        }

        self.last_semantics = provider.semantics;
        Ok(EvaluatedFrame {
            node_count: provider.node_count,
            interactive_controls: provider.controls.into_iter().map(|c| c.label).collect(),
            texts: provider.texts,
            queries: provider.snap.query_outputs.clone(),
        })
    }

    fn invoke_control(
        &mut self,
        code: &str,
        control: &str,
        input: Option<&str>,
        state: &mut AppStateSnapshot,
        host: &mut dyn AppHost,
    ) -> Result<EvaluatedFrame, PreviewDiagnostic> {
        let prog = self.resolve_program(code)?;
        let budget = Rc::new(ResourceBudget::new(self.frame_limits));
        let mut provider = HeadlessCranScriptProvider::new(state, host, Rc::clone(&budget), true);
        exec_program_hosted(&prog, Rc::clone(&budget), &mut provider)
            .map_err(format_hosted_diagnostic)?;

        let controls = core::mem::take(&mut provider.controls);
        let found = controls
            .into_iter()
            .find(|c| c.label == control || c.label.eq_ignore_ascii_case(control))
            .ok_or_else(|| {
                let mut msg = String::with_capacity(20 + control.len());
                write_compose_control_not_found_into(&mut msg, control);
                PreviewDiagnostic::interaction(Some(String::from(control)), msg)
            })?;

        provider.in_compose = false;
        let event_budget = Rc::new(ResourceBudget::new(self.event_limits));
        provider.budget = Rc::clone(&event_budget);
        match found.kind {
            RecordedControlKind::Button(cl) | RecordedControlKind::Clickable(cl) => {
                invoke_closure_hosted(&cl, Vec::new(), event_budget, &mut provider)
                    .map_err(|e| format_interaction_diagnostic(control, e))?;
            }
            RecordedControlKind::Toggle { cl, next } => {
                invoke_closure_hosted(&cl, vec![Val::Bool(next)], event_budget, &mut provider)
                    .map_err(|e| format_interaction_diagnostic(control, e))?;
            }
            RecordedControlKind::Slider { cl, value } => {
                let parsed = input.and_then(|s| s.parse::<f64>().ok()).unwrap_or(value);
                invoke_closure_hosted(&cl, vec![Val::Float(parsed)], event_budget, &mut provider)
                    .map_err(|e| format_interaction_diagnostic(control, e))?;
            }
            RecordedControlKind::TextField(idx) => {
                let key = provider.text_keys.get(idx).cloned().ok_or_else(|| {
                    PreviewDiagnostic::interaction(
                        Some(String::from(control)),
                        "invalid TextFieldState",
                    )
                })?;
                provider
                    .snap
                    .set_text(key, String::from(input.unwrap_or("preview")));
            }
        }

        Ok(EvaluatedFrame {
            node_count: provider.node_count,
            interactive_controls: Vec::new(),
            texts: provider.texts,
            queries: provider.snap.query_outputs.clone(),
        })
    }

    fn invoke_action_handler(
        &mut self,
        code: &str,
        handler: &str,
        arg: Option<&str>,
        state: &mut AppStateSnapshot,
        host: &mut dyn AppHost,
    ) -> Result<StateValue, PreviewDiagnostic> {
        let prog = self.resolve_program(code)?;
        let event_budget = Rc::new(ResourceBudget::new(self.event_limits));
        let mut provider =
            HeadlessCranScriptProvider::new(state, host, Rc::clone(&event_budget), false);
        let call_args = match arg {
            Some(a) => vec![Val::Str(String::from(a))],
            None => Vec::new(),
        };
        let ret = exec_function_hosted(&prog, handler, call_args, event_budget, &mut provider)
            .map_err(|e| format_interaction_diagnostic(handler, e))?;
        Ok(ret.to_state_value().unwrap_or(StateValue::Null))
    }

    fn invoke_leaf_function(
        &mut self,
        code: &str,
        function_name: &str,
        args: &[i64],
    ) -> Result<i64, PreviewDiagnostic> {
        let prog = self.resolve_program(code)?;
        let mut empty_state = AppStateSnapshot::new(0);
        let mut services = PreviewServices::new(
            AppRights::default(),
            crate::generated_app::FakeClock::new(0),
            crate::generated_app::RecordedTelemetry::default(),
        );
        let event_budget = Rc::new(ResourceBudget::new(self.event_limits));
        let mut provider = HeadlessCranScriptProvider::new(
            &mut empty_state,
            &mut services,
            Rc::clone(&event_budget),
            false,
        );
        let mut call_args = Vec::with_capacity(args.len());
        for &a in args {
            call_args.push(Val::Int(a));
        }
        let ret =
            exec_function_hosted(&prog, function_name, call_args, event_budget, &mut provider)
                .map_err(|e| format_interaction_diagnostic(function_name, e))?;
        services.teardown();
        ret.as_i64().map_err(|_| {
            PreviewDiagnostic::interaction(
                Some(String::from(function_name)),
                "pure leaf function must return an integer value",
            )
        })
    }

    fn query_output(
        &mut self,
        _code: &str,
        state: &AppStateSnapshot,
        frame: &EvaluatedFrame,
        _host: &mut dyn AppHost,
    ) -> Result<Vec<(String, StateValue)>, PreviewDiagnostic> {
        if frame.node_count == 0 && frame.queries.is_empty() && state.query_outputs.is_empty() {
            return Err(PreviewDiagnostic::query(
                "app emitted no view nodes or query values",
            ));
        }
        let mut out = if state.query_outputs.is_empty() {
            frame.queries.clone()
        } else {
            state.query_outputs.clone()
        };
        if !frame.texts.is_empty() {
            out.push((
                String::from("texts"),
                StateValue::List(frame.texts.iter().cloned().map(StateValue::Str).collect()),
            ));
        }
        Ok(out)
    }
}

/// Formats a denied rights diagnostic for a hosted intrinsic or effect using `rights`.
pub fn format_hosted_denial(name: &str, rights: &AppRights) -> String {
    let mut err = String::new();
    if !authorize_intrinsic_into(name, rights, &mut err) {
        let mut out = String::with_capacity(18 + err.len());
        out.push_str("[preview:rights] ");
        out.push_str(&err);
        return out;
    }
    if name == "invoke_action" {
        let mut msg = String::with_capacity(64);
        write_compose_action_grant_err_into(&mut msg, 0);
        return msg;
    }
    if let Some(sensor) = parse_compose_sensor_key(name)
        && !rights.allowed_sensors.contains(sensor)
    {
        let mut msg = String::with_capacity(56 + sensor.key().len());
        write_compose_sensor_grant_err_into(&mut msg, sensor.key());
        return msg;
    }
    push_unhandled_hosted_effect_err(name)
}
