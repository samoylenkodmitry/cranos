//! CranScript: in-kernel bare-metal systems scripting engine, `/ram` virtual filesystem,
//! and self-registered dynamic tool registry for CranOS.
//!
//! Gives the bare-metal LLM a real, expressive C/Rust-style language with direct fault-trapped
//! Ring-0 hardware bindings (PCIe, MMIO, GPU BAR0/1, MSR, I/O ports, x86_64 JIT) and live GOP
//! framebuffer drawing so it can write, run, debug, and register its own OS programs live.

use alloc::boxed::Box;
use alloc::format;
use alloc::string::String;
use alloc::vec;
use alloc::vec::Vec;
use core::sync::atomic::{AtomicU64, Ordering};

use crate::cpu;
use crate::ext4;
use crate::fb;
use crate::hda;
use crate::input::{self, InputEvent, KeyCode};
use crate::power;
use crate::ps2;
use crate::ring0;
use crate::xhci;

// ============================================================================
// In-RAM Virtual Filesystem (`/ram/...`) & Self-Registered Dynamic Tools
// ============================================================================

const MAX_RAM_FILES: usize = 64;
const MAX_RAM_FILE_BYTES: usize = 64 * 1024;
const MAX_CUSTOM_TOOLS: usize = 16;

#[derive(Clone, Debug)]
pub struct CustomTool {
    pub name: String,
    pub description: String,
    pub script: String,
}

static mut RAM_FILES: Vec<(String, String)> = Vec::new();
static mut CUSTOM_TOOLS: Vec<CustomTool> = Vec::new();
static CUSTOM_TOOLS_REV: AtomicU64 = AtomicU64::new(0);

fn norm_ram_path(raw: &str) -> String {
    let t = raw.trim();
    let stripped = t
        .strip_prefix("/ram/")
        .or_else(|| t.strip_prefix("ram/"))
        .or_else(|| t.strip_prefix('/'))
        .unwrap_or(t);
    format!("/ram/{}", stripped)
}

pub fn ram_write(path: &str, content: &str) -> Result<usize, &'static str> {
    let norm = norm_ram_path(path);
    if norm == "/ram/" {
        return Err("filename cannot be empty");
    }
    if content.len() > MAX_RAM_FILE_BYTES {
        return Err("file exceeds 64 KiB /ram limit");
    }
    unsafe {
        let files = &mut *(&raw mut RAM_FILES);
        if let Some((_, body)) = files.iter_mut().find(|(p, _)| p == &norm) {
            *body = String::from(content);
            return Ok(body.len());
        }
        if files.len() >= MAX_RAM_FILES {
            return Err("/ram directory full (max 64 files)");
        }
        files.push((norm, String::from(content)));
    }
    Ok(content.len())
}

pub fn ram_read(path: &str) -> Option<String> {
    let norm = norm_ram_path(path);
    unsafe {
        let files = &*(&raw const RAM_FILES);
        files.iter().find(|(p, _)| p == &norm).map(|(_, c)| c.clone())
    }
}

pub fn ram_list() -> Vec<(String, usize)> {
    unsafe {
        let files = &*(&raw const RAM_FILES);
        files.iter().map(|(p, c)| (p.clone(), c.len())).collect()
    }
}

pub fn register_custom_tool(name: &str, description: &str, script: &str) -> Result<(), &'static str> {
    let clean_name = name.trim();
    if clean_name.is_empty()
        || clean_name.len() > 32
        || !clean_name
            .bytes()
            .all(|b| b.is_ascii_alphanumeric() || b == b'_')
    {
        return Err("tool name must be 1..32 ASCII alphanumeric/underscore chars");
    }
    if script.trim().is_empty() || script.len() > MAX_RAM_FILE_BYTES {
        return Err("script must be non-empty and <= 64 KiB");
    }
    let clean_desc = if description.trim().is_empty() {
        "Custom CranScript tool"
    } else {
        description.trim()
    };
    unsafe {
        let list = &mut *(&raw mut CUSTOM_TOOLS);
        if let Some(existing) = list.iter_mut().find(|t| t.name == clean_name) {
            existing.description = String::from(clean_desc);
            existing.script = String::from(script);
        } else {
            if list.len() >= MAX_CUSTOM_TOOLS {
                return Err("max 16 custom tools registered");
            }
            list.push(CustomTool {
                name: String::from(clean_name),
                description: String::from(clean_desc),
                script: String::from(script),
            });
        }
    }
    CUSTOM_TOOLS_REV.fetch_add(1, Ordering::AcqRel);
    Ok(())
}

pub fn custom_tools() -> Vec<CustomTool> {
    unsafe { (*(&raw const CUSTOM_TOOLS)).clone() }
}

pub fn custom_tools_rev() -> u64 {
    CUSTOM_TOOLS_REV.load(Ordering::Acquire)
}

pub fn find_custom_tool(name: &str) -> Option<CustomTool> {
    unsafe {
        let list = &*(&raw const CUSTOM_TOOLS);
        list.iter().find(|t| t.name == name).cloned()
    }
}

// ============================================================================
// CranScript Lexer & AST
// ============================================================================

#[derive(Clone, Debug, PartialEq)]
enum Tok {
    Int(i64),
    Float(f64),
    Str(String),
    Ident(String),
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
    DotDot,
    Plus,
    Minus,
    Star,
    Slash,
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

fn lex(src: &str) -> Result<Vec<Tok>, String> {
    let b = src.as_bytes();
    let mut i = 0usize;
    let mut out = Vec::new();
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
            let mut s = String::new();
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
                } else if let Some(ch) = src[i..].chars().next() {
                    s.push(ch);
                    i += ch.len_utf8();
                } else {
                    break;
                }
            }
            if i >= b.len() {
                return Err(String::from("unterminated string literal"));
            }
            i += 1;
            out.push(Tok::Str(s));
            continue;
        }
        if c == b'0' && matches!(b.get(i + 1), Some(b'x' | b'X' | b'b' | b'B')) {
            let radix = if matches!(b[i + 1], b'x' | b'X') { 16 } else { 2 };
            i += 2;
            let start = i;
            while i < b.len()
                && (b[i] == b'_'
                    || (radix == 16 && b[i].is_ascii_hexdigit())
                    || (radix == 2 && (b[i] == b'0' || b[i] == b'1')))
            {
                i += 1;
            }
            let clean: String = src[start..i].chars().filter(|&ch| ch != '_').collect();
            let v = u64::from_str_radix(&clean, radix)
                .map_err(|_| String::from("invalid hex/bin literal"))?;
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
            let clean: String = src[start..i].chars().filter(|&ch| ch != '_').collect();
            if is_float {
                let v = clean.parse::<f64>().map_err(|_| String::from("bad float"))?;
                out.push(Tok::Float(v));
            } else {
                let v = clean
                    .parse::<i64>()
                    .or_else(|_| clean.parse::<u64>().map(|u| u as i64))
                    .map_err(|_| String::from("bad integer"))?;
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
                _ => Tok::Ident(String::from(ident)),
            };
            out.push(tok);
            continue;
        }
        let next = b.get(i + 1).copied();
        let (tok, adv) = match (c, next) {
            (b'.', Some(b'.')) => (Tok::DotDot, 2),
            (b'=', Some(b'=')) => (Tok::EqEq, 2),
            (b'!', Some(b'=')) => (Tok::BangEq, 2),
            (b'<', Some(b'=')) => (Tok::Le, 2),
            (b'>', Some(b'=')) => (Tok::Ge, 2),
            (b'<', Some(b'<')) => (Tok::Shl, 2),
            (b'>', Some(b'>')) => (Tok::Shr, 2),
            (b'&', Some(b'&')) => (Tok::AndAnd, 2),
            (b'|', Some(b'|')) => (Tok::OrOr, 2),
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
            _ => return Err(format!("unexpected character '{}'", c as char)),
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
    FnDef(String, Vec<String>, Vec<Stmt>),
    Return(Option<Expr>),
    Break,
    Continue,
}

struct Parser {
    toks: Vec<Tok>,
    pos: usize,
}

impl Parser {
    fn peek(&self) -> &Tok {
        self.toks.get(self.pos).unwrap_or(&Tok::Eof)
    }

    fn next(&mut self) -> Tok {
        let t = self.peek().clone();
        if self.pos < self.toks.len() {
            self.pos += 1;
        }
        t
    }

    fn eat(&mut self, want: &Tok) -> bool {
        if self.peek() == want {
            self.pos += 1;
            true
        } else {
            false
        }
    }

    fn expect(&mut self, want: &Tok) -> Result<(), String> {
        if self.eat(want) {
            Ok(())
        } else {
            Err(format!("expected {:?}, got {:?}", want, self.peek()))
        }
    }

    fn expect_ident(&mut self) -> Result<String, String> {
        match self.next() {
            Tok::Ident(s) => Ok(s),
            other => Err(format!("expected identifier, got {:?}", other)),
        }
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
    }

    fn parse_stmt(&mut self) -> Result<Stmt, String> {
        match self.peek().clone() {
            Tok::KwLet => {
                self.next();
                let name = self.expect_ident()?;
                self.expect(&Tok::Eq)?;
                let e = self.parse_expr()?;
                self.eat(&Tok::Semi);
                Ok(Stmt::Let(name, e))
            }
            Tok::KwFn => {
                self.next();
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
                Ok(Stmt::FnDef(name, params, body))
            }
            Tok::KwIf => {
                self.next();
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
                self.next();
                let cond = self.parse_expr()?;
                let body = self.parse_block()?;
                Ok(Stmt::While(cond, body))
            }
            Tok::KwFor => {
                self.next();
                let var = self.expect_ident()?;
                self.expect(&Tok::KwIn)?;
                let start = self.parse_expr()?;
                self.expect(&Tok::DotDot)?;
                let end = self.parse_expr()?;
                let body = self.parse_block()?;
                Ok(Stmt::ForRange(var, start, end, body))
            }
            Tok::KwReturn => {
                self.next();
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
                self.next();
                self.eat(&Tok::Semi);
                Ok(Stmt::Break)
            }
            Tok::KwContinue => {
                self.next();
                self.eat(&Tok::Semi);
                Ok(Stmt::Continue)
            }
            Tok::Ident(name) => {
                // Check assignment `x = expr` or `x[i] = expr`
                if self.toks.get(self.pos + 1) == Some(&Tok::Eq) {
                    self.pos += 2;
                    let e = self.parse_expr()?;
                    self.eat(&Tok::Semi);
                    return Ok(Stmt::Assign(name, e));
                }
                if self.toks.get(self.pos + 1) == Some(&Tok::LBracket) {
                    let save = self.pos;
                    self.pos += 2;
                    let idx_e = self.parse_expr()?;
                    if self.eat(&Tok::RBracket) && self.eat(&Tok::Eq) {
                        let val_e = self.parse_expr()?;
                        self.eat(&Tok::Semi);
                        return Ok(Stmt::IndexAssign(name, idx_e, val_e));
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
        self.parse_or()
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
            self.next();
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
            self.next();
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
            self.next();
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
            self.next();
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
            self.next();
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
        while self.eat(&Tok::LBracket) {
            let idx = self.parse_expr()?;
            self.expect(&Tok::RBracket)?;
            expr = Expr::Index(Box::new(expr), Box::new(idx));
        }
        Ok(expr)
    }

    fn parse_primary(&mut self) -> Result<Expr, String> {
        match self.next() {
            Tok::Int(v) => Ok(Expr::Int(v)),
            Tok::Float(v) => Ok(Expr::Float(v)),
            Tok::Str(s) => Ok(Expr::Str(s)),
            Tok::KwTrue => Ok(Expr::Bool(true)),
            Tok::KwFalse => Ok(Expr::Bool(false)),
            Tok::KwNull => Ok(Expr::Null),
            Tok::LParen => {
                let e = self.parse_expr()?;
                self.expect(&Tok::RParen)?;
                Ok(e)
            }
            Tok::LBracket => {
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
            Tok::Ident(name) => {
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
            other => Err(format!("unexpected token {:?}", other)),
        }
    }
}

// ============================================================================
// CranScript Runtime Values & Evaluator
// ============================================================================

#[derive(Clone, Debug)]
enum Val {
    Int(i64),
    Float(f64),
    Bool(bool),
    Str(String),
    List(Vec<Val>),
    Null,
}

impl Val {
    fn as_i64(&self) -> Result<i64, String> {
        match self {
            Val::Int(v) => Ok(*v),
            Val::Float(v) => Ok(*v as i64),
            Val::Bool(b) => Ok(if *b { 1 } else { 0 }),
            _ => Err(format!("expected int, got {}", self.to_display())),
        }
    }

    fn as_f64(&self) -> Result<f64, String> {
        match self {
            Val::Float(v) => Ok(*v),
            Val::Int(v) => Ok(*v as f64),
            _ => Err(format!("expected number, got {}", self.to_display())),
        }
    }

    fn is_truthy(&self) -> bool {
        match self {
            Val::Bool(b) => *b,
            Val::Int(v) => *v != 0,
            Val::Float(v) => *v != 0.0,
            Val::Str(s) => !s.is_empty(),
            Val::List(v) => !v.is_empty(),
            Val::Null => false,
        }
    }

    fn to_display(&self) -> String {
        match self {
            Val::Int(v) => format!("{}", v),
            Val::Float(v) => format!("{:.6}", v)
                .trim_end_matches('0')
                .trim_end_matches('.')
                .into(),
            Val::Bool(b) => String::from(if *b { "true" } else { "false" }),
            Val::Str(s) => s.clone(),
            Val::List(items) => {
                let parts: Vec<String> = items.iter().map(Val::to_display).collect();
                format!("[{}]", parts.join(", "))
            }
            Val::Null => String::from("null"),
        }
    }
}

enum Flow {
    Normal(Val),
    Return(Val),
    Break,
    Continue,
}

struct Vm {
    scopes: Vec<Vec<(String, Val)>>,
    funcs: Vec<(String, Vec<String>, Vec<Stmt>)>,
    output: String,
    steps: usize,
    max_steps: usize,
    depth: usize,
    rng_state: u64,
    interactive_frames: u64,
}

impl Vm {
    fn new(max_steps: usize) -> Self {
        let seed = cpu::now_nanos() ^ 0x9E37_79B9_7F4A_7C15;
        Self {
            scopes: vec![Vec::new()],
            funcs: Vec::new(),
            output: String::new(),
            steps: 0,
            max_steps,
            depth: 0,
            rng_state: if seed == 0 { 0xCAFE_BABE } else { seed },
            interactive_frames: 0,
        }
    }

    fn next_rand(&mut self) -> u64 {
        let mut x = self.rng_state;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.rng_state = x;
        x
    }

    fn tick(&mut self) -> Result<(), String> {
        self.steps += 1;
        if (self.steps & 0x1FFF) == 0 {
            fb::pump_live_mid_inference();
        }
        if self.steps > self.max_steps {
            return Err(format!("step limit exceeded ({} steps)", self.max_steps));
        }
        Ok(())
    }

    fn set_local(&mut self, name: String, val: Val) {
        if let Some(top) = self.scopes.last_mut() {
            if let Some((_, slot)) = top.iter_mut().find(|(n, _)| n == &name) {
                *slot = val;
            } else {
                top.push((name, val));
            }
        }
    }

    fn assign_var(&mut self, name: &str, val: Val) {
        for scope in self.scopes.iter_mut().rev() {
            if let Some((_, slot)) = scope.iter_mut().find(|(n, _)| n == name) {
                *slot = val;
                return;
            }
        }
        self.set_local(String::from(name), val);
    }

    fn get_var(&self, name: &str) -> Result<Val, String> {
        for scope in self.scopes.iter().rev() {
            if let Some((_, v)) = scope.iter().find(|(n, _)| n == name) {
                return Ok(v.clone());
            }
        }
        Err(format!("undefined variable '{}'", name))
    }

    fn exec_block(&mut self, stmts: &[Stmt], new_scope: bool) -> Result<Flow, String> {
        if new_scope {
            self.scopes.push(Vec::new());
        }
        let mut last = Val::Null;
        for st in stmts {
            match self.exec_stmt(st)? {
                Flow::Normal(v) => last = v,
                other => {
                    if new_scope {
                        self.scopes.pop();
                    }
                    return Ok(other);
                }
            }
        }
        if new_scope {
            self.scopes.pop();
        }
        Ok(Flow::Normal(last))
    }

    fn exec_stmt(&mut self, st: &Stmt) -> Result<Flow, String> {
        self.tick()?;
        match st {
            Stmt::Let(name, expr) => {
                let v = self.eval(expr)?;
                self.set_local(name.clone(), v);
                Ok(Flow::Normal(Val::Null))
            }
            Stmt::Assign(name, expr) => {
                let v = self.eval(expr)?;
                self.assign_var(name, v);
                Ok(Flow::Normal(Val::Null))
            }
            Stmt::IndexAssign(name, idx_e, val_e) => {
                let idx = self.eval(idx_e)?.as_i64()?;
                let val = self.eval(val_e)?;
                for scope in self.scopes.iter_mut().rev() {
                    if let Some((_, Val::List(items))) = scope.iter_mut().find(|(n, _)| n == name) {
                        if idx < 0 || (idx as usize) >= items.len() {
                            return Err(format!("index {} out of bounds", idx));
                        }
                        items[idx as usize] = val;
                        return Ok(Flow::Normal(Val::Null));
                    }
                }
                Err(format!("'{}' is not a list", name))
            }
            Stmt::Expr(expr) => Ok(Flow::Normal(self.eval(expr)?)),
            Stmt::If(cond, then_b, else_b) => {
                if self.eval(cond)?.is_truthy() {
                    self.exec_block(then_b, true)
                } else if !else_b.is_empty() {
                    self.exec_block(else_b, true)
                } else {
                    Ok(Flow::Normal(Val::Null))
                }
            }
            Stmt::While(cond, body) => {
                while self.eval(cond)?.is_truthy() {
                    self.tick()?;
                    match self.exec_block(body, true)? {
                        Flow::Break => break,
                        Flow::Return(v) => return Ok(Flow::Return(v)),
                        Flow::Continue | Flow::Normal(_) => {}
                    }
                }
                Ok(Flow::Normal(Val::Null))
            }
            Stmt::ForRange(var, start_e, end_e, body) => {
                let start = self.eval(start_e)?.as_i64()?;
                let end = self.eval(end_e)?.as_i64()?;
                let mut cur = start;
                while cur < end {
                    self.tick()?;
                    self.scopes.push(vec![(var.clone(), Val::Int(cur))]);
                    let res = self.exec_block(body, false);
                    self.scopes.pop();
                    match res? {
                        Flow::Break => break,
                        Flow::Return(v) => return Ok(Flow::Return(v)),
                        Flow::Continue | Flow::Normal(_) => {}
                    }
                    cur += 1;
                }
                Ok(Flow::Normal(Val::Null))
            }
            Stmt::FnDef(name, params, body) => {
                if let Some(slot) = self.funcs.iter_mut().find(|(n, _, _)| n == name) {
                    slot.1 = params.clone();
                    slot.2 = body.clone();
                } else {
                    self.funcs.push((name.clone(), params.clone(), body.clone()));
                }
                Ok(Flow::Normal(Val::Null))
            }
            Stmt::Return(opt) => {
                let v = match opt {
                    Some(e) => self.eval(e)?,
                    None => Val::Null,
                };
                Ok(Flow::Return(v))
            }
            Stmt::Break => Ok(Flow::Break),
            Stmt::Continue => Ok(Flow::Continue),
        }
    }

    fn eval(&mut self, expr: &Expr) -> Result<Val, String> {
        self.tick()?;
        match expr {
            Expr::Int(v) => Ok(Val::Int(*v)),
            Expr::Float(v) => Ok(Val::Float(*v)),
            Expr::Str(s) => Ok(Val::Str(s.clone())),
            Expr::Bool(b) => Ok(Val::Bool(*b)),
            Expr::Null => Ok(Val::Null),
            Expr::Var(n) => self.get_var(n),
            Expr::List(items) => {
                let mut out = Vec::with_capacity(items.len());
                for it in items {
                    out.push(self.eval(it)?);
                }
                Ok(Val::List(out))
            }
            Expr::Index(base_e, idx_e) => {
                let base = self.eval(base_e)?;
                let idx = self.eval(idx_e)?.as_i64()?;
                match base {
                    Val::List(v) => {
                        if idx < 0 || (idx as usize) >= v.len() {
                            return Err(format!("list index {} out of bounds", idx));
                        }
                        Ok(v[idx as usize].clone())
                    }
                    Val::Str(s) => {
                        if idx < 0 || (idx as usize) >= s.len() {
                            return Err(format!("string index {} out of bounds", idx));
                        }
                        Ok(Val::Int(s.as_bytes()[idx as usize] as i64))
                    }
                    _ => Err(String::from("cannot index non-list/string")),
                }
            }
            Expr::Unary(op, inner) => {
                let v = self.eval(inner)?;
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
                    let l = self.eval(l_e)?;
                    return Ok(Val::Bool(l.is_truthy() && self.eval(r_e)?.is_truthy()));
                }
                if matches!(op, BinOp::Or) {
                    let l = self.eval(l_e)?;
                    return Ok(Val::Bool(l.is_truthy() || self.eval(r_e)?.is_truthy()));
                }
                let l = self.eval(l_e)?;
                let r = self.eval(r_e)?;
                self.eval_binary(*op, l, r)
            }
            Expr::Call(name, arg_exprs) => {
                let mut args = Vec::with_capacity(arg_exprs.len());
                for a in arg_exprs {
                    args.push(self.eval(a)?);
                }
                self.eval_call(name, args)
            }
        }
    }

    fn eval_binary(&self, op: BinOp, l: Val, r: Val) -> Result<Val, String> {
        match (op, l, r) {
            (BinOp::Add, Val::Str(a), b) => Ok(Val::Str(format!("{}{}", a, b.to_display()))),
            (BinOp::Add, a, Val::Str(b)) => Ok(Val::Str(format!("{}{}", a.to_display(), b))),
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

    fn poll_key_string() -> String {
        ps2::poll();
        xhci::poll_transfers_only();
        input::poll_serial();
        while let Some(ev) = input::pop() {
            if let InputEvent::KeyDown { key, .. } = ev {
                return match key {
                    KeyCode::Escape => String::from("ESC"),
                    KeyCode::Enter => String::from("ENTER"),
                    KeyCode::Up => String::from("UP"),
                    KeyCode::Down => String::from("DOWN"),
                    KeyCode::Left => String::from("LEFT"),
                    KeyCode::Right => String::from("RIGHT"),
                    KeyCode::Char(' ') => String::from("SPACE"),
                    KeyCode::Char(c) => format!("{}", c),
                    _ => String::new(),
                };
            }
        }
        String::new()
    }

    fn eval_call(&mut self, name: &str, args: Vec<Val>) -> Result<Val, String> {
        // 1. User-defined functions
        if let Some((_, params, body)) = self.funcs.iter().find(|(n, _, _)| n == name).cloned() {
            if self.depth >= 32 {
                return Err(String::from("recursion depth exceeded"));
            }
            self.depth += 1;
            let mut frame = Vec::new();
            for (i, p) in params.iter().enumerate() {
                frame.push((p.clone(), args.get(i).cloned().unwrap_or(Val::Null)));
            }
            self.scopes.push(frame);
            let res = self.exec_block(&body, false);
            self.scopes.pop();
            self.depth -= 1;
            return match res? {
                Flow::Return(v) | Flow::Normal(v) => Ok(v),
                Flow::Break | Flow::Continue => Ok(Val::Null),
            };
        }

        // 2. Built-in bare-metal kernel intrinsics
        match name {
            "print" | "println" => {
                let line: Vec<String> = args.iter().map(Val::to_display).collect();
                if self.output.len() < 3200 {
                    self.output.push_str(&line.join(" "));
                    self.output.push('\n');
                }
                Ok(Val::Null)
            }
            "hex" => {
                let v = args.first().ok_or("hex(n)")?.as_i64()? as u64;
                Ok(Val::Str(format!("{:#x}", v)))
            }
            "str" => Ok(Val::Str(
                args.first().map(Val::to_display).unwrap_or_default(),
            )),
            "int" => Ok(Val::Int(args.first().ok_or("int(x)")?.as_i64()?)),
            "float" => Ok(Val::Float(args.first().ok_or("float(x)")?.as_f64()?)),
            "len" => match args.first() {
                Some(Val::List(v)) => Ok(Val::Int(v.len() as i64)),
                Some(Val::Str(s)) => Ok(Val::Int(s.len() as i64)),
                _ => Ok(Val::Int(0)),
            },
            "sqrt" => Ok(Val::Float(libm::sqrt(args.first().ok_or("sqrt(x)")?.as_f64()?))),
            "abs" => match args.first() {
                Some(Val::Int(v)) => Ok(Val::Int(v.abs())),
                Some(v) => Ok(Val::Float(libm::fabs(v.as_f64()?))),
                None => Err(String::from("abs(x)")),
            },
            "sin" => Ok(Val::Float(libm::sin(args.first().ok_or("sin(x)")?.as_f64()?))),
            "cos" => Ok(Val::Float(libm::cos(args.first().ok_or("cos(x)")?.as_f64()?))),
            "tan" => Ok(Val::Float(libm::tan(args.first().ok_or("tan(x)")?.as_f64()?))),
            "ln" => Ok(Val::Float(libm::log(args.first().ok_or("ln(x)")?.as_f64()?))),
            "floor" => Ok(Val::Int(
                libm::floor(args.first().ok_or("floor(x)")?.as_f64()?) as i64,
            )),
            "ceil" => Ok(Val::Int(
                libm::ceil(args.first().ok_or("ceil(x)")?.as_f64()?) as i64,
            )),
            "min" => {
                let a = args.first().ok_or("min(a,b)")?;
                let b = args.get(1).ok_or("min(a,b)")?;
                match (a, b) {
                    (Val::Int(x), Val::Int(y)) => Ok(Val::Int((*x).min(*y))),
                    _ => Ok(Val::Float(a.as_f64()?.min(b.as_f64()?))),
                }
            }
            "max" => {
                let a = args.first().ok_or("max(a,b)")?;
                let b = args.get(1).ok_or("max(a,b)")?;
                match (a, b) {
                    (Val::Int(x), Val::Int(y)) => Ok(Val::Int((*x).max(*y))),
                    _ => Ok(Val::Float(a.as_f64()?.max(b.as_f64()?))),
                }
            }
            "now_us" => Ok(Val::Int((cpu::now_nanos() / 1_000) as i64)),
            "now_ms" => Ok(Val::Int((cpu::now_nanos() / 1_000_000) as i64)),
            "sleep_ms" => {
                let ms = args.first().ok_or("sleep_ms(ms)")?.as_i64()?.clamp(0, 5000) as u64;
                let until = cpu::now_nanos() + ms * 1_000_000;
                while cpu::now_nanos() < until {
                    fb::pump_live_mid_inference();
                    cpu::busy_wait_us(500);
                }
                Ok(Val::Null)
            }
            // /ram virtual filesystem & read-only ext4 SSD
            "file_write" => {
                let p = args.first().ok_or("file_write(path, text)")?.to_display();
                let c = args.get(1).ok_or("file_write(path, text)")?.to_display();
                let n = ram_write(&p, &c).map_err(String::from)?;
                Ok(Val::Int(n as i64))
            }
            "file_read" => {
                let p = args.first().ok_or("file_read(path)")?.to_display();
                Ok(Val::Str(ram_read(&p).ok_or("file not found in /ram")?))
            }
            "file_list" => {
                let items = ram_list()
                    .into_iter()
                    .map(|(p, _)| Val::Str(p))
                    .collect();
                Ok(Val::List(items))
            }
            "ssd_list" => {
                let p = args.first().map(Val::to_display).unwrap_or_else(|| String::from("/"));
                let entries = ext4::list_dir(&p).map_err(String::from)?;
                Ok(Val::List(
                    entries.into_iter().take(64).map(|e| Val::Str(e.name)).collect(),
                ))
            }
            "ssd_read" => {
                let p = args.first().ok_or("ssd_read(path)")?.to_display();
                let start = args.get(1).and_then(|v| v.as_i64().ok()).unwrap_or(1).max(1) as usize;
                let max_l = args.get(2).and_then(|v| v.as_i64().ok()).unwrap_or(40).clamp(1, 120) as usize;
                let text = ext4::read_text_file(&p, start, max_l, 2400).map_err(String::from)?;
                Ok(Val::Str(text))
            }
            // Direct Ring-0 hardware & GPU bring-up bindings (all fault-trapped!)
            "gpu_bar0" => Ok(Val::Int(ring0::primary_gpu_bars().map(|b| b.0).unwrap_or(0) as i64)),
            "gpu_bar1" => Ok(Val::Int(ring0::primary_gpu_bars().map(|b| b.1).unwrap_or(0) as i64)),
            "gpu_bar3" => Ok(Val::Int(ring0::primary_gpu_bars().map(|b| b.2).unwrap_or(0) as i64)),
            "jit_arena" => Ok(Val::Int(ring0::jit_arena_phys() as i64)),
            "pci_read32" => {
                let b = args.first().ok_or("pci_read32(b,d,f,off)")?.as_i64()? as u8;
                let d = args.get(1).ok_or("pci_read32(b,d,f,off)")?.as_i64()? as u8;
                let f = args.get(2).ok_or("pci_read32(b,d,f,off)")?.as_i64()? as u8;
                let o = args.get(3).ok_or("pci_read32(b,d,f,off)")?.as_i64()? as u8;
                Ok(Val::Int(ring0::pci_read32(b, d, f, o) as i64))
            }
            "pci_write32" => {
                let b = args.first().ok_or("pci_write32(b,d,f,off,val)")?.as_i64()? as u8;
                let d = args.get(1).ok_or("pci_write32")?.as_i64()? as u8;
                let f = args.get(2).ok_or("pci_write32")?.as_i64()? as u8;
                let o = args.get(3).ok_or("pci_write32")?.as_i64()? as u8;
                let v = args.get(4).ok_or("pci_write32")?.as_i64()? as u32;
                ring0::pci_write32(b, d, f, o, v).map_err(String::from)?;
                Ok(Val::Bool(true))
            }
            "mmio_map_uc" => {
                let p = args.first().ok_or("mmio_map_uc(phys,size)")?.as_i64()? as u64;
                let s = args.get(1).ok_or("mmio_map_uc(phys,size)")?.as_i64()? as u64;
                ring0::map_mmio_uc(p, s).map_err(String::from)?;
                Ok(Val::Bool(true))
            }
            "mmio_read32" => {
                let p = args.first().ok_or("mmio_read32(phys)")?.as_i64()? as u64;
                Ok(Val::Int(ring0::safe_mmio_read32(p)? as i64))
            }
            "mmio_write32" => {
                let p = args.first().ok_or("mmio_write32(phys,val)")?.as_i64()? as u64;
                let v = args.get(1).ok_or("mmio_write32(phys,val)")?.as_i64()? as u32;
                ring0::safe_mmio_write32(p, v)?;
                Ok(Val::Bool(true))
            }
            "mem_read64" => {
                let p = args.first().ok_or("mem_read64(phys)")?.as_i64()? as u64;
                Ok(Val::Int(ring0::safe_mem_read64(p)? as i64))
            }
            "mem_write64" => {
                let p = args.first().ok_or("mem_write64(phys,val)")?.as_i64()? as u64;
                let v = args.get(1).ok_or("mem_write64(phys,val)")?.as_i64()? as u64;
                ring0::safe_mem_write64(p, v)?;
                Ok(Val::Bool(true))
            }
            "rdmsr" => {
                let m = args.first().ok_or("rdmsr(msr)")?.as_i64()? as u32;
                Ok(Val::Int(ring0::safe_rdmsr(m)? as i64))
            }
            "wrmsr" => {
                let m = args.first().ok_or("wrmsr(msr,val)")?.as_i64()? as u32;
                let v = args.get(1).ok_or("wrmsr(msr,val)")?.as_i64()? as u64;
                ring0::safe_wrmsr(m, v)?;
                Ok(Val::Bool(true))
            }
            "io_in8" => {
                let p = args.first().ok_or("io_in8(port)")?.as_i64()? as u16;
                Ok(Val::Int(ring0::safe_io_in(p, 1)? as i64))
            }
            "io_in32" => {
                let p = args.first().ok_or("io_in32(port)")?.as_i64()? as u16;
                Ok(Val::Int(ring0::safe_io_in(p, 4)? as i64))
            }
            "io_out8" => {
                let p = args.first().ok_or("io_out8(port,val)")?.as_i64()? as u16;
                let v = args.get(1).ok_or("io_out8(port,val)")?.as_i64()? as u32;
                ring0::safe_io_out(p, 1, v)?;
                Ok(Val::Bool(true))
            }
            "io_out32" => {
                let p = args.first().ok_or("io_out32(port,val)")?.as_i64()? as u16;
                let v = args.get(1).ok_or("io_out32(port,val)")?.as_i64()? as u32;
                ring0::safe_io_out(p, 4, v)?;
                Ok(Val::Bool(true))
            }
            "cpuid" => {
                let leaf = args.first().ok_or("cpuid(leaf)")?.as_i64()? as u32;
                let sub = args.get(1).and_then(|v| v.as_i64().ok()).unwrap_or(0) as u32;
                let (a, b, c, d) = ring0::cpuid_read(leaf, sub);
                Ok(Val::List(vec![
                    Val::Int(a as i64),
                    Val::Int(b as i64),
                    Val::Int(c as i64),
                    Val::Int(d as i64),
                ]))
            }
            "exec_x86" => {
                let code = args.first().ok_or("exec_x86(code, ...)")?.to_display();
                let a0 = args.get(1).and_then(|v| v.as_i64().ok()).unwrap_or(0) as u64;
                let a1 = args.get(2).and_then(|v| v.as_i64().ok()).unwrap_or(0) as u64;
                let a2 = args.get(3).and_then(|v| v.as_i64().ok()).unwrap_or(0) as u64;
                let a3 = args.get(4).and_then(|v| v.as_i64().ok()).unwrap_or(0) as u64;
                let (rax, _, _) = ring0::exec_x86(&code, a0, a1, a2, a3)?;
                Ok(Val::Int(rax as i64))
            }
            // Live GOP Framebuffer Canvas primitives (with short aliases for LLM scripts!)
            "fb_width" | "width" => Ok(Val::Int(fb::canvas_dims().0 as i64)),
            "fb_height" | "height" => Ok(Val::Int(fb::canvas_dims().1 as i64)),
            "fb_begin" | "begin_frame" => {
                fb::canvas_begin_doublebuf();
                Ok(Val::Null)
            }
            "fb_present" | "present" => {
                fb::canvas_present();
                self.interactive_frames += 1;
                self.steps = 0;
                Ok(Val::Null)
            }
            "fb_cursor" | "cursor" => {
                let show = args.first().map(Val::is_truthy).unwrap_or(true);
                fb::canvas_set_cursor(show);
                Ok(Val::Null)
            }
            "fb_rgb" | "rgb" => {
                let r = args.first().ok_or("fb_rgb(r,g,b)")?.as_i64()?.clamp(0, 255) as u32;
                let g = args.get(1).ok_or("fb_rgb(r,g,b)")?.as_i64()?.clamp(0, 255) as u32;
                let b = args.get(2).ok_or("fb_rgb(r,g,b)")?.as_i64()?.clamp(0, 255) as u32;
                Ok(Val::Int(((r << 16) | (g << 8) | b) as i64))
            }
            "fb_clear" | "clear" => {
                let rgb = args.first().and_then(|v| v.as_i64().ok()).unwrap_or(0x0A0E17) as u32;
                fb::canvas_clear(rgb);
                Ok(Val::Null)
            }
            "fb_pixel" | "pixel" => {
                let x = args.first().ok_or("fb_pixel(x,y,rgb)")?.as_i64()?;
                let y = args.get(1).ok_or("fb_pixel(x,y,rgb)")?.as_i64()?;
                let rgb = args.get(2).ok_or("fb_pixel(x,y,rgb)")?.as_i64()? as u32;
                fb::canvas_pixel(x, y, rgb);
                Ok(Val::Null)
            }
            "fb_rect" | "rect" => {
                let x = args.first().ok_or("fb_rect(x,y,w,h,rgb)")?.as_i64()?;
                let y = args.get(1).ok_or("fb_rect")?.as_i64()?;
                let w = args.get(2).ok_or("fb_rect")?.as_i64()?;
                let h = args.get(3).ok_or("fb_rect")?.as_i64()?;
                let rgb = args.get(4).ok_or("fb_rect")?.as_i64()? as u32;
                fb::canvas_rect(x, y, w, h, rgb);
                Ok(Val::Null)
            }
            "fb_grad_v" | "grad_v" => {
                let x = args.first().ok_or("fb_grad_v(x,y,w,h,c0,c1)")?.as_i64()?;
                let y = args.get(1).ok_or("fb_grad_v")?.as_i64()?;
                let w = args.get(2).ok_or("fb_grad_v")?.as_i64()?;
                let h = args.get(3).ok_or("fb_grad_v")?.as_i64()?;
                let c0 = args.get(4).ok_or("fb_grad_v")?.as_i64()? as u32;
                let c1 = args.get(5).ok_or("fb_grad_v")?.as_i64()? as u32;
                fb::canvas_grad_v(x, y, w, h, c0, c1);
                Ok(Val::Null)
            }
            "fb_line" | "line" => {
                let x0 = args.first().ok_or("fb_line(x0,y0,x1,y1,rgb)")?.as_i64()?;
                let y0 = args.get(1).ok_or("fb_line")?.as_i64()?;
                let x1 = args.get(2).ok_or("fb_line")?.as_i64()?;
                let y1 = args.get(3).ok_or("fb_line")?.as_i64()?;
                let rgb = args.get(4).ok_or("fb_line")?.as_i64()? as u32;
                fb::canvas_line(x0, y0, x1, y1, rgb);
                Ok(Val::Null)
            }
            "fb_circle" | "circle" => {
                let cx = args.first().ok_or("fb_circle(cx,cy,r,rgb)")?.as_i64()?;
                let cy = args.get(1).ok_or("fb_circle")?.as_i64()?;
                let r = args.get(2).ok_or("fb_circle")?.as_i64()?;
                let rgb = args.get(3).ok_or("fb_circle")?.as_i64()? as u32;
                fb::canvas_circle(cx, cy, r, rgb);
                Ok(Val::Null)
            }
            "fb_fill_circle" | "fill_circle" => {
                let cx = args.first().ok_or("fb_fill_circle(cx,cy,r,rgb)")?.as_i64()?;
                let cy = args.get(1).ok_or("fb_fill_circle")?.as_i64()?;
                let r = args.get(2).ok_or("fb_fill_circle")?.as_i64()?;
                let rgb = args.get(3).ok_or("fb_fill_circle")?.as_i64()? as u32;
                fb::canvas_fill_circle(cx, cy, r, rgb);
                Ok(Val::Null)
            }
            "fb_tri" | "tri" => {
                let x0 = args.first().ok_or("fb_tri(x0,y0,x1,y1,x2,y2,rgb)")?.as_i64()?;
                let y0 = args.get(1).ok_or("fb_tri")?.as_i64()?;
                let x1 = args.get(2).ok_or("fb_tri")?.as_i64()?;
                let y1 = args.get(3).ok_or("fb_tri")?.as_i64()?;
                let x2 = args.get(4).ok_or("fb_tri")?.as_i64()?;
                let y2 = args.get(5).ok_or("fb_tri")?.as_i64()?;
                let rgb = args.get(6).ok_or("fb_tri")?.as_i64()? as u32;
                fb::canvas_tri(x0, y0, x1, y1, x2, y2, rgb);
                Ok(Val::Null)
            }
            "fb_fill_tri" | "fill_tri" => {
                let x0 = args.first().ok_or("fb_fill_tri(x0,y0,x1,y1,x2,y2,rgb)")?.as_i64()?;
                let y0 = args.get(1).ok_or("fb_fill_tri")?.as_i64()?;
                let x1 = args.get(2).ok_or("fb_fill_tri")?.as_i64()?;
                let y1 = args.get(3).ok_or("fb_fill_tri")?.as_i64()?;
                let x2 = args.get(4).ok_or("fb_fill_tri")?.as_i64()?;
                let y2 = args.get(5).ok_or("fb_fill_tri")?.as_i64()?;
                let rgb = args.get(6).ok_or("fb_fill_tri")?.as_i64()? as u32;
                fb::canvas_fill_tri(x0, y0, x1, y1, x2, y2, rgb);
                Ok(Val::Null)
            }
            "fb_raycast" | "raycast" => {
                let px = args.first().ok_or("fb_raycast(px,py,ang,map,mw,mh,vx,vy,vw,vh)")?.as_f64()?;
                let py = args.get(1).ok_or("fb_raycast")?.as_f64()?;
                let ang = args.get(2).ok_or("fb_raycast")?.as_f64()?;
                let map = args.get(3).ok_or("fb_raycast")?.to_display();
                let mw = args.get(4).ok_or("fb_raycast")?.as_i64()?.clamp(1, 64) as usize;
                let mh = args.get(5).ok_or("fb_raycast")?.as_i64()?.clamp(1, 64) as usize;
                let vx = args.get(6).and_then(|v| v.as_i64().ok()).unwrap_or(0);
                let vy = args.get(7).and_then(|v| v.as_i64().ok()).unwrap_or(0);
                let (fw, fh) = fb::canvas_dims();
                let vw = args.get(8).and_then(|v| v.as_i64().ok()).unwrap_or(fw as i64);
                let vh = args.get(9).and_then(|v| v.as_i64().ok()).unwrap_or(fh as i64);
                fb::canvas_raycast(px, py, ang, &map, mw, mh, vx, vy, vw, vh);
                Ok(Val::Null)
            }
            "fb_text" | "text" => {
                let x = args.first().ok_or("fb_text(x,y,text,rgb,scale)")?.as_i64()?;
                let y = args.get(1).ok_or("fb_text")?.as_i64()?;
                let text = args.get(2).ok_or("fb_text")?.to_display();
                let rgb = args.get(3).and_then(|v| v.as_i64().ok()).unwrap_or(0xF8FAFC) as u32;
                let sc = args.get(4).and_then(|v| v.as_i64().ok()).unwrap_or(2);
                fb::canvas_text(x, y, &text, rgb, sc);
                Ok(Val::Null)
            }
            // Bare-Metal Intel HD Audio Polyphonic & Drum Synthesizer builtins
            "audio_ready" => Ok(Val::Bool(hda::is_ready())),
            "audio_beep" => {
                let freq = args.first().ok_or("audio_beep(freq,ms)")?.as_f64()?;
                let ms = args.get(1).and_then(|v| v.as_i64().ok()).unwrap_or(180).clamp(15, 3000) as u32;
                let dur = hda::play_tone_blocking(freq, ms, hda::WaveKind::Sine)
                    .map_err(String::from)?;
                Ok(Val::Int(dur as i64))
            }
            "audio_wave" => {
                let freq = args.first().ok_or("audio_wave(freq,ms,wave)")?.as_f64()?;
                let ms = args.get(1).and_then(|v| v.as_i64().ok()).unwrap_or(180).clamp(15, 3000) as u32;
                let w = args.get(2).map(Val::to_display).unwrap_or_else(|| String::from("sine"));
                let dur = hda::play_tone_blocking(freq, ms, hda::WaveKind::parse(&w))
                    .map_err(String::from)?;
                Ok(Val::Int(dur as i64))
            }
            "audio_sfx" => {
                let freq = args.first().ok_or("audio_sfx(freq,ms,wave)")?.as_f64()?;
                let ms = args.get(1).and_then(|v| v.as_i64().ok()).unwrap_or(80).clamp(15, 2000) as u32;
                let w = args.get(2).map(Val::to_display).unwrap_or_else(|| String::from("square"));
                Ok(Val::Bool(hda::play_sfx_async(freq, ms, hda::WaveKind::parse(&w))))
            }
            "audio_chord" => {
                let spec = args.first().ok_or("audio_chord(spec,ms,wave)")?.to_display();
                let ms = args.get(1).and_then(|v| v.as_i64().ok()).unwrap_or(180).clamp(15, 2000) as u32;
                let w = args.get(2).map(Val::to_display).unwrap_or_else(|| String::from("sine"));
                Ok(Val::Bool(hda::play_chord_async(&spec, ms, hda::WaveKind::parse(&w))))
            }
            "audio_drum" => {
                let kind = args.first().ok_or("audio_drum(kick|snare|hihat|clap|tom)")?.to_display();
                Ok(Val::Bool(hda::play_drum_async(&kind)))
            }
            "audio_play" => {
                let melody = args.first().ok_or("audio_play(melody)")?.to_display();
                let w = args.get(1).map(Val::to_display).unwrap_or_else(|| String::from("sine"));
                let (n, dur) = hda::play_melody(&melody, hda::WaveKind::parse(&w))
                    .map_err(String::from)?;
                Ok(Val::Str(format!("played {} steps ({}ms)", n, dur)))
            }
            "audio_stop" => {
                hda::stop();
                Ok(Val::Null)
            }
            // Live hardware telemetry & math helpers
            "temp_cpu" => Ok(Val::Int(power::snapshot().temp_c.unwrap_or(0) as i64)),
            "temp_gpu" => Ok(Val::Int(power::snapshot().gpu_temp_c.unwrap_or(0) as i64)),
            "cpu_mhz" => Ok(Val::Int(power::snapshot().pstate_mhz as i64)),
            "fan_cpu" => Ok(Val::Int(
                power::snapshot().fan_duty.map(|d| ((d as u32 * 100) / 255) as i64).unwrap_or(0),
            )),
            "fan_gpu" => Ok(Val::Int(
                power::snapshot().gpu_fan_duty.map(|d| ((d as u32 * 100) / 255) as i64).unwrap_or(0),
            )),
            "rand" => {
                let max = args.first().and_then(|v| v.as_i64().ok()).unwrap_or(1000).max(1) as u64;
                Ok(Val::Int((self.next_rand() % max) as i64))
            }
            "clamp" => {
                let x = args.first().ok_or("clamp(x,lo,hi)")?.as_i64()?;
                let lo = args.get(1).ok_or("clamp(x,lo,hi)")?.as_i64()?;
                let hi = args.get(2).ok_or("clamp(x,lo,hi)")?.as_i64()?;
                Ok(Val::Int(x.clamp(lo, hi)))
            }
            "key_poll" => Ok(Val::Str(Self::poll_key_string())),
            "wait_key" => {
                let ms = args.first().and_then(|v| v.as_i64().ok()).unwrap_or(3000).clamp(0, 15000) as u64;
                let until = cpu::now_nanos() + ms * 1_000_000;
                loop {
                    let k = Self::poll_key_string();
                    if !k.is_empty() || cpu::now_nanos() >= until {
                        return Ok(Val::Str(k));
                    }
                    fb::pump_live_mid_inference();
                    cpu::busy_wait_us(2_000);
                }
            }
            "mouse_x" => Ok(Val::Int(fb::live_cursor_pos().0 as i64)),
            "mouse_y" => Ok(Val::Int(fb::live_cursor_pos().1 as i64)),
            "mouse_btn" => Ok(Val::Int(input::live_mouse_buttons() as i64)),
            _ => Err(format!("unknown function '{}'", name)),
        }
    }
}

pub struct ScriptRunResult {
    pub output: String,
    pub return_val: String,
    pub steps: usize,
    pub elapsed_us: u64,
    pub drew_canvas: bool,
    pub interactive_canvas: bool,
}

pub struct ScriptRunError {
    pub message: String,
    pub drew_canvas: bool,
    pub interactive_canvas: bool,
}

/// Runs a CranScript program with an optional `arg` variable pre-bound in global scope.
/// Always reports canvas dirty flags on both Ok and Err so the UI repaints cleanly.
pub fn run_script(code: &str, arg_str: Option<&str>) -> Result<ScriptRunResult, ScriptRunError> {
    let toks = lex(code).map_err(|message| ScriptRunError {
        message,
        drew_canvas: false,
        interactive_canvas: false,
    })?;
    let mut parser = Parser { toks, pos: 0 };
    let stmts = parser.parse_program().map_err(|message| ScriptRunError {
        message,
        drew_canvas: false,
        interactive_canvas: false,
    })?;
    let mut vm = Vm::new(2_000_000);
    vm.set_local(
        String::from("arg"),
        Val::Str(String::from(arg_str.unwrap_or(""))),
    );
    fb::canvas_begin_script();
    let t0 = cpu::now_nanos();
    let flow_res = vm.exec_block(&stmts, false);
    hda::stop();
    let elapsed_us = cpu::now_nanos().saturating_sub(t0) / 1_000;
    let (drew_canvas, interactive_canvas) = fb::canvas_end_script();
    let flow = flow_res.map_err(|message| ScriptRunError {
        message,
        drew_canvas,
        interactive_canvas,
    })?;
    let ret = match flow {
        Flow::Normal(v) | Flow::Return(v) => v.to_display(),
        Flow::Break | Flow::Continue => String::from("null"),
    };
    Ok(ScriptRunResult {
        output: vm.output,
        return_val: ret,
        steps: vm.steps,
        elapsed_us,
        drew_canvas,
        interactive_canvas,
    })
}

/// Verifies a CranScript source string lexes and parses cleanly (used by boot self-tests).
pub fn syntax_check(code: &str) -> Result<usize, String> {
    let toks = lex(code)?;
    let mut parser = Parser { toks, pos: 0 };
    let stmts = parser.parse_program()?;
    Ok(stmts.len())
}

pub const DEMO_SCOPE_PATH: &str = "/ram/demos/hardware_scope.cs";
pub const DEMO_PONG_PATH: &str = "/ram/demos/pong.cs";
pub const DEMO_SYNTH_PATH: &str = "/ram/demos/synth.cs";
pub const DEMO_MAZE3D_PATH: &str = "/ram/demos/maze3d.cs";
pub const DEMO_BEATS_PATH: &str = "/ram/demos/beats.cs";

/// Installs the pre-built interactive bare-metal demo apps into `/ram/demos/`.
pub fn install_builtin_demos() -> usize {
    let demos: [(&str, &str); 5] = [
        (DEMO_SCOPE_PATH, DEMO_SCOPE_SRC),
        (DEMO_PONG_PATH, DEMO_PONG_SRC),
        (DEMO_SYNTH_PATH, DEMO_SYNTH_SRC),
        (DEMO_MAZE3D_PATH, DEMO_MAZE3D_SRC),
        (DEMO_BEATS_PATH, DEMO_BEATS_SRC),
    ];
    let mut ok = 0usize;
    for (path, src) in demos {
        if syntax_check(src).is_ok() && ram_write(path, src).is_ok() {
            ok += 1;
        }
    }
    ok
}

const DEMO_SCOPE_SRC: &str = r#"// CranOS v0.5 Live Hardware Oscilloscope & GPU BAR0 Monitor
let w = fb_width();
let h = fb_height();
let bar0 = gpu_bar0();
let boot0 = 0;
if bar0 > 0 { boot0 = mmio_read32(bar0); }
let hda_ok = audio_ready();
let cpu_h = [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0];
let gpu_h = [0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0];
let n = len(cpu_h);
let head = 0;
let last_sample = 0;
let phase = 0;
let running = true;
fb_begin();
if hda_ok { audio_sfx(523, 90, "triangle"); }
while running {
    let k = key_poll();
    if k == "ESC" || k == "q" || k == "Q" { running = false; break; }
    if k == "1" { audio_sfx(440, 140, "sine"); }
    if k == "2" { audio_sfx(554, 140, "triangle"); }
    if k == "3" { audio_sfx(659, 180, "square"); }

    let now = now_ms();
    let ct = temp_cpu();
    let gt = temp_gpu();
    if bar0 > 0 && gt == 0 && ((boot0 >> 20) & 0x1FF) >= 0x100 {
        let th = mmio_read32(bar0 + 0x20400);
        gt = th & 0xFF;
    }
    if now - last_sample >= 200 {
        last_sample = now;
        cpu_h[head] = ct;
        gpu_h[head] = gt;
        head = (head + 1) % n;
    }

    fb_grad_v(0, 0, w, h, 0x070D19, 0x0F172A);
    fb_rect(0, 0, w, 58, 0x0B1324);
    fb_rect(0, 56, w, 2, 0x38BDF8);
    fb_text(24, 18, "CRANOS V0.5 | LIVE RING-0 HARDWARE OSCILLOSCOPE", 0x38BDF8, 3);
    fb_text(w - 430, 22, "1/2/3: HDA TONE | ESC: EXIT", 0x94A3B8, 2);

    // Top telemetry cards
    let cw = (w - 96) / 3;
    fb_rect(24, 80, cw, 110, 0x111C33);
    fb_rect(24, 80, cw, 4, 0xF59E0B);
    fb_text(40, 96, "CPU SENSOR + CLOCK", 0x94A3B8, 2);
    fb_text(40, 126, str(ct) + " C  |  " + str(cpu_mhz()) + " MHZ", 0xF8FAFC, 3);
    fb_text(40, 162, "CPU FAN: " + str(fan_cpu()) + "%", 0xF59E0B, 2);

    let x2 = 48 + cw;
    fb_rect(x2, 80, cw, 110, 0x111C33);
    fb_rect(x2, 80, cw, 4, 0x22C55E);
    fb_text(x2 + 16, 96, "GPU BAR0 MMIO", 0x94A3B8, 2);
    fb_text(x2 + 16, 126, str(gt) + " C  |  PMC " + hex(boot0), 0xF8FAFC, 2);
    fb_text(x2 + 16, 162, "BAR0: " + hex(bar0) + "  FAN: " + str(fan_gpu()) + "%", 0x22C55E, 2);

    let x3 = 72 + cw * 2;
    fb_rect(x3, 80, cw, 110, 0x111C33);
    fb_rect(x3, 80, cw, 4, 0xA78BFA);
    fb_text(x3 + 16, 96, "BARE-METAL AUDIO + INPUT", 0x94A3B8, 2);
    let audio_lbl = "HDA: OFFLINE";
    if hda_ok { audio_lbl = "HDA: 48KHZ DMA READY"; }
    fb_text(x3 + 16, 126, audio_lbl, 0xF8FAFC, 2);
    fb_text(x3 + 16, 162, "MOUSE: " + str(mouse_x()) + "," + str(mouse_y()) + "  UP: " + str(now / 1000) + "S", 0xA78BFA, 2);

    // Thermal Oscilloscope Panel
    let gx = 24;
    let gy = 214;
    let gw = w - 48;
    let gh = (h - 270) / 2;
    fb_rect(gx, gy, gw, gh, 0x0A1120);
    for row in 0..5 {
        let ly = gy + (gh * row) / 4;
        fb_line(gx, ly, gx + gw, ly, 0x1E293B);
    }
    fb_text(gx + 14, gy + 12, "LIVE THERMAL TRACE (AMBER=CPU, GREEN=GPU)  [20C..105C]", 0xCBD5E1, 2);
    let step_x = (gw - 40) / (n - 1);
    for i in 1..n {
        let i0 = (head + i - 1) % n;
        let i1 = (head + i) % n;
        let px0 = gx + 20 + (i - 1) * step_x;
        let px1 = gx + 20 + i * step_x;
        let cy0 = gy + gh - 20 - (clamp(cpu_h[i0] - 20, 0, 85) * (gh - 60)) / 85;
        let cy1 = gy + gh - 20 - (clamp(cpu_h[i1] - 20, 0, 85) * (gh - 60)) / 85;
        fb_line(px0, cy0, px1, cy1, 0xF59E0B);
        fb_line(px0, cy0 + 1, px1, cy1 + 1, 0xF59E0B);
        let gy0 = gy + gh - 20 - (clamp(gpu_h[i0] - 20, 0, 85) * (gh - 60)) / 85;
        let gy1 = gy + gh - 20 - (clamp(gpu_h[i1] - 20, 0, 85) * (gh - 60)) / 85;
        fb_line(px0, gy0, px1, gy1, 0x22C55E);
    }

    // Live Animated Harmonic Wave Panel (reacts to mouse position!)
    let wy = gy + gh + 20;
    let wh = h - wy - 24;
    fb_rect(gx, wy, gw, wh, 0x0A1120);
    fb_text(gx + 14, wy + 12, "LIVE 60 FPS RING-0 HARMONIC WAVE (MOVE MOUSE TO MODULATE)", 0x38BDF8, 2);
    let mid_y = wy + wh / 2 + 10;
    let mx_mod = 1.0 + (float(mouse_x()) / float(max(w, 1))) * 3.0;
    let amp = float(wh / 3) * (0.35 + (float(mouse_y()) / float(max(h, 1))) * 0.65);
    let segs = 96;
    let dx = (gw - 40) / segs;
    let prev_x = gx + 20;
    let prev_y = mid_y;
    for s in 0..segs {
        let sx = gx + 20 + s * dx;
        let ang = float(s) * 0.14 * mx_mod + float(phase) * 0.16;
        let sy = mid_y + int(sin(ang) * amp * 0.72 + cos(ang * 2.0) * amp * 0.28);
        if s > 0 {
            let col = fb_rgb(40 + (s * 2) % 200, 180, 248);
            fb_line(prev_x, prev_y, sx, sy, col);
            fb_line(prev_x, prev_y + 1, sx, sy + 1, col);
        }
        prev_x = sx;
        prev_y = sy;
    }

    // Mouse crosshair
    let mx = mouse_x();
    let my = mouse_y();
    fb_circle(mx, my, 10, 0x38BDF8);
    fb_line(mx - 16, my, mx + 16, my, 0xF8FAFC);
    fb_line(mx, my - 16, mx, my + 16, 0xF8FAFC);

    fb_present();
    if arg == "selftest" { break; }
    phase = phase + 1;
    sleep_ms(16);
}
return "scope exited cleanly";
"#;

const DEMO_PONG_SRC: &str = r#"// CranOS v0.5 Tear-Free 60 FPS Ring-0 Pong with Intel HDA Sound Effects
let w = fb_width();
let h = fb_height();
let pad_w = 18;
let pad_h = h / 6;
let py = (h - pad_h) / 2;
let ay = (h - pad_h) / 2;
let bx = w / 2;
let by = h / 2;
let vx = 11;
let vy = 7;
let p_score = 0;
let ai_score = 0;
let last_my = mouse_y();
let running = true;
fb_begin();
if audio_ready() { audio_sfx(440, 80, "square"); }
while running {
    let k = key_poll();
    if k == "ESC" || k == "q" || k == "Q" { running = false; break; }
    if k == "UP" || k == "w" || k == "W" { py = py - 38; }
    if k == "DOWN" || k == "s" || k == "S" { py = py + 38; }
    let my = mouse_y();
    if my != last_my {
        py = my - pad_h / 2;
        last_my = my;
    }
    py = clamp(py, 72, h - pad_h - 16);

    // AI tracks ball smoothly
    let target_ai = by - pad_h / 2;
    if ay + 8 < target_ai { ay = ay + 9; }
    else if ay - 8 > target_ai { ay = ay - 9; }
    ay = clamp(ay, 72, h - pad_h - 16);

    // Move ball
    bx = bx + vx;
    by = by + vy;
    if by <= 74 {
        by = 74;
        vy = abs(vy);
        audio_sfx(320, 35, "triangle");
    }
    if by >= h - 22 {
        by = h - 22;
        vy = -abs(vy);
        audio_sfx(320, 35, "triangle");
    }

    // Left (player) paddle bounce
    if bx <= 64 + pad_w && bx >= 48 && by >= py - 12 && by <= py + pad_h + 12 {
        bx = 64 + pad_w + 2;
        vx = abs(vx) + 1;
        if vx > 22 { vx = 22; }
        vy = clamp((by - (py + pad_h / 2)) / 8, -14, 14);
        audio_sfx(587, 45, "square");
    }
    // Right (AI) paddle bounce
    if bx >= w - 64 - pad_w && bx <= w - 48 && by >= ay - 12 && by <= ay + pad_h + 12 {
        bx = w - 64 - pad_w - 2;
        vx = -(abs(vx) + 1);
        if vx < -22 { vx = -22; }
        vy = clamp((by - (ay + pad_h / 2)) / 8, -14, 14);
        audio_sfx(440, 45, "square");
    }

    // Score reset
    if bx < 10 {
        ai_score = ai_score + 1;
        bx = w / 2; by = h / 2; vx = 10; vy = (rand(11) - 5);
        if vy == 0 { vy = 5; }
        audio_sfx(220, 180, "saw");
    }
    if bx > w - 10 {
        p_score = p_score + 1;
        bx = w / 2; by = h / 2; vx = -10; vy = (rand(11) - 5);
        if vy == 0 { vy = -5; }
        audio_sfx(880, 160, "triangle");
    }

    // Render frame into RAM backbuffer
    fb_clear(0x070D19);
    fb_rect(0, 0, w, 58, 0x0F172A);
    fb_rect(0, 56, w, 2, 0x22C55E);
    fb_text(24, 18, "RING-0 PONG  |  YOU " + str(p_score) + " - " + str(ai_score) + " CPU", 0xF8FAFC, 3);
    fb_text(w - 490, 22, "MOUSE / W,S / ARROWS | ESC: EXIT", 0x94A3B8, 2);

    // Center dashed court line
    let dy = 74;
    while dy < h - 20 {
        fb_rect(w / 2 - 2, dy, 4, 18, 0x1E293B);
        dy = dy + 34;
    }

    // Paddles & glowing ball
    fb_rect(48, py, pad_w, pad_h, 0x38BDF8);
    fb_rect(w - 48 - pad_w, ay, pad_w, pad_h, 0xF43F5E);
    fb_fill_circle(bx, by, 14, 0x1E3A5F);
    fb_fill_circle(bx, by, 10, 0xFDE047);

    fb_present();
    if arg == "selftest" { break; }
    sleep_ms(14);
}
return "pong score " + str(p_score) + "-" + str(ai_score);
"#;

const DEMO_SYNTH_SRC: &str = r#"// CranOS v0.6 Clickable Polyphonic HDA Piano & Chord Synthesizer
let w = fb_width();
let h = fb_height();
let wave = "sine";
let chord_mode = false;
let active_idx = -1;
let active_freq = 440;
let active_label = "A4";
let active_until = 0;
let phase = 0;
let prev_btn = 1;
let notes_hz = [262, 294, 330, 349, 392, 440, 494, 523];
let notes_single = ["C4", "D4", "E4", "F4", "G4", "A4", "B4", "C5"];
let notes_chord = ["C4+E4+G4", "D4+F4+A4", "E4+G4+B4", "F4+A4+C5", "G4+B4+D5", "A4+C5+E5", "B4+D5+F5", "C5+E5+G5"];
let notes_lbl = ["C4 (A)", "D4 (S)", "E4 (D)", "F4 (F)", "G4 (G)", "A4 (H)", "B4 (J)", "C5 (K)"];
let running = true;
fb_begin();
fb_cursor(true);
while running {
    let k = key_poll();
    let now = now_ms();
    let mx = mouse_x();
    let my = mouse_y();
    let btn = mouse_btn() & 1;
    let clicked = (btn == 1) && (prev_btn == 0);
    prev_btn = btn;

    if k == "ESC" || k == "q" || k == "Q" { running = false; break; }
    if k == "1" { wave = "sine"; }
    if k == "2" { wave = "square"; }
    if k == "3" { wave = "triangle"; }
    if k == "4" { wave = "saw"; }
    if k == "c" || k == "C" { chord_mode = !chord_mode; }
    if k == "SPACE" {
        audio_play(wave + ": K+C4+E4+G4:180 H+G4:120 S+F4+A4+C5:180 H+A4:120 K+G4+B4+D5:180 S+C5+E5+G5:320");
    }

    let ox = 36;
    let oy = 128;
    let ow = w - 72;
    let oh = h / 2 - 134;
    let ky = oy + oh + 32;
    let kh = h - ky - 36;
    let kw = (ow - 7 * 14) / 8;

    // Clickable control bar (y=72..112)
    if clicked && my >= 72 && my <= 112 {
        if mx >= 36 && mx < 166 { wave = "sine"; }
        else if mx >= 176 && mx < 306 { wave = "square"; }
        else if mx >= 316 && mx < 446 { wave = "triangle"; }
        else if mx >= 456 && mx < 586 { wave = "saw"; }
        else if mx >= 606 && mx < 796 { chord_mode = !chord_mode; }
        else if mx >= 810 && mx < 1030 {
            audio_play(wave + ": K+C4+E4+G4:180 H+G4:120 S+F4+A4+C5:180 H+A4:120 K+G4+B4+D5:180 S+C5+E5+G5:320");
        }
    }

    let idx = -1;
    if k == "a" || k == "A" { idx = 0; }
    if k == "s" || k == "S" { idx = 1; }
    if k == "d" || k == "D" { idx = 2; }
    if k == "f" || k == "F" { idx = 3; }
    if k == "g" || k == "G" { idx = 4; }
    if k == "h" || k == "H" { idx = 5; }
    if k == "j" || k == "J" { idx = 6; }
    if k == "k" || k == "K" { idx = 7; }
    if clicked && my >= ky && my <= ky + kh {
        for i in 0..8 {
            let kx = ox + i * (kw + 14);
            if mx >= kx && mx <= kx + kw { idx = i; }
        }
    }
    if idx >= 0 {
        active_idx = idx;
        active_freq = notes_hz[idx];
        active_until = now + 360;
        if chord_mode {
            active_label = notes_chord[idx];
            audio_chord(notes_chord[idx], 320, wave);
        } else {
            active_label = notes_single[idx];
            audio_sfx(active_freq, 260, wave);
        }
    }

    fb_grad_v(0, 0, w, h, 0x090D1C, 0x16122B);
    fb_rect(0, 0, w, 58, 0x0F172A);
    fb_rect(0, 56, w, 2, 0xA78BFA);
    fb_text(24, 18, "HDA POLY SYNTH | " + wave + " | " + active_label, 0xF8FAFC, 3);
    fb_text(w - 650, 22, "CLICK OR A..K | C: CHORDS | SPACE: SONG | ESC: EXIT", 0x94A3B8, 2);

    // Control buttons row
    let waves = ["sine", "square", "triangle", "saw"];
    let wlbls = ["1 SINE", "2 SQUARE", "3 TRI", "4 SAW"];
    for wi in 0..4 {
        let bx = 36 + wi * 140;
        let bg = 0x1E293B;
        if wave == waves[wi] { bg = 0x7C3AED; }
        fb_rect(bx, 72, 130, 40, bg);
        fb_text(bx + 14, 85, wlbls[wi], 0xF8FAFC, 2);
    }
    let cbg = 0x1E293B;
    let clbl = "MODE: SINGLE";
    if chord_mode { cbg = 0x0E7490; clbl = "MODE: CHORDS"; }
    fb_rect(606, 72, 190, 40, cbg);
    fb_text(622, 85, clbl, 0xF8FAFC, 2);
    fb_rect(810, 72, 220, 40, 0x15803D);
    fb_text(826, 85, "PLAY DEMO SONG", 0xF8FAFC, 2);

    // Live Oscilloscope Waveform Display
    fb_rect(ox, oy, ow, oh, 0x0A1020);
    let mid = oy + oh / 2;
    fb_line(ox, mid, ox + ow, mid, 0x1E293B);
    let energy = 0.22;
    if now < active_until { energy = 0.85; }
    let segs = 120;
    let step = (ow - 32) / segs;
    let px = ox + 16;
    let py = mid;
    let freq_scale = float(active_freq) / 260.0;
    for i in 0..segs {
        let sx = ox + 16 + i * step;
        let t = float(i) * 0.09 * freq_scale + float(phase) * 0.25;
        let s = sin(t);
        if chord_mode { s = (s + sin(t * 1.25) * 0.65 + sin(t * 1.5) * 0.55) * 0.55; }
        if wave == "square" {
            if s >= 0.0 { s = 0.85; } else { s = -0.85; }
        }
        let sy = mid + int(s * float(oh / 2 - 24) * energy);
        if i > 0 {
            let col = 0x38BDF8;
            if now < active_until { col = 0xC084FC; }
            fb_line(px, py, sx, sy, col);
            fb_line(px, py + 1, sx, sy + 1, col);
        }
        px = sx;
        py = sy;
    }

    // 8 Clickable Interactive Piano Keys
    for i in 0..8 {
        let kx = ox + i * (kw + 14);
        let is_lit = (i == active_idx) && (now < active_until);
        let is_hov = (mx >= kx) && (mx <= kx + kw) && (my >= ky) && (my <= ky + kh);
        let bg = 0x1E293B;
        let fg = 0xE2E8F0;
        if is_hov { bg = 0x334155; }
        if is_lit { bg = 0x7C3AED; fg = 0xFFFFFF; }
        fb_rect(kx, ky, kw, kh, bg);
        fb_rect(kx, ky, kw, 6, 0xA78BFA);
        fb_text(kx + 18, ky + kh - 56, notes_lbl[i], fg, 2);
        let sub = str(notes_hz[i]) + " HZ";
        if chord_mode { sub = notes_chord[i]; }
        fb_text(kx + 18, ky + 24, sub, 0x94A3B8, 2);
    }

    fb_present();
    if arg == "selftest" { break; }
    phase = phase + 1;
    sleep_ms(16);
}
return "synth exited";
"#;

const DEMO_MAZE3D_SRC: &str = r#"// CranOS v0.6 Bare-Metal 60 FPS 3D Raycaster Dungeon (Zero Linux!)
let w = fb_width();
let h = fb_height();
let mw = 16;
let mh = 16;
let map =
    "1111111111111111" +
    "1..2.....3.....1" +
    "1..2.222.3.55..1" +
    "1....2.....5...1" +
    "1.1112.111.5.221" +
    "1......1.....2.1" +
    "1.33.111.222...1" +
    "1.3........2.3.1" +
    "1.3..5555..2.3.1" +
    "1....5..5....3.1" +
    "1.2225..5.1113.1" +
    "1.........1....1" +
    "1.11.3333.1.22.1" +
    "1.1..3......24.1" +
    "1....3....1..4.1" +
    "1111111111111111";

let px = 1.5;
let py = 1.5;
let ang = 0.0;
let last_mx = mouse_x();
let steps_taken = 0;
let won = false;
let running = true;
fb_begin();
fb_cursor(false);
audio_chord("C4+E4+G4", 180, "triangle");
while running {
    let k = key_poll();
    if k == "ESC" || k == "q" || k == "Q" { running = false; break; }

    let mx = mouse_x();
    if mx != last_mx {
        ang = ang + float(mx - last_mx) * 0.0045;
        last_mx = mx;
    }
    if k == "LEFT" || k == "a" || k == "A" { ang = ang - 0.14; }
    if k == "RIGHT" || k == "d" || k == "D" { ang = ang + 0.14; }

    let move_d = 0.0;
    if k == "UP" || k == "w" || k == "W" { move_d = 0.24; }
    if k == "DOWN" || k == "s" || k == "S" { move_d = -0.20; }
    if move_d != 0.0 {
        let nx = px + cos(ang) * move_d;
        let ny = py + sin(ang) * move_d;
        let cx = clamp(int(nx), 0, 15);
        let cy = clamp(int(ny), 0, 15);
        let cell_x = map[clamp(int(py), 0, 15) * 16 + cx];
        let cell_y = map[cy * 16 + clamp(int(px), 0, 15)];
        let bumped = false;
        if cell_x == 46 { px = nx; } else { bumped = true; }
        if cell_y == 46 { py = ny; } else { bumped = true; }
        if cell_x == 52 || cell_y == 52 {
            won = true;
            audio_play("triangle: C4+E4+G4:140 E4+G4+B4:140 G4+B4+D5:160 C5+E5+G5:360");
            px = 1.5; py = 1.5; ang = 0.0;
        } else if bumped {
            audio_drum("kick");
        } else {
            steps_taken = steps_taken + 1;
            if (steps_taken % 3) == 0 { audio_drum("hihat"); }
        }
    }

    // Native compiled Ring-0 DDA 3D Raycaster!
    fb_raycast(px, py, ang, map, mw, mh, 0, 58, w, h - 58);

    // Top HUD bar
    fb_rect(0, 0, w, 58, 0x0B1324);
    fb_rect(0, 56, w, 2, 0x22D3EE);
    let title = "CRANOS 3D RAYCASTER | FIND THE GREEN PORTAL";
    if won { title = "CRANOS 3D RAYCASTER | PORTAL REACHED! EXPLORE AGAIN"; }
    fb_text(24, 18, title, 0xF8FAFC, 3);
    fb_text(w - 570, 22, "W/A/S/D + ARROWS + MOUSE LOOK | ESC: EXIT", 0x94A3B8, 2);

    // Center glowing reticle
    let rx = w / 2;
    let ry = 58 + (h - 58) / 2;
    fb_line(rx - 10, ry, rx + 10, ry, 0x38BDF8);
    fb_line(rx, ry - 10, rx, ry + 10, 0x38BDF8);

    // 2D Radar Minimap (top-right corner)
    let tile = 11;
    let mm_x = w - mw * tile - 24;
    let mm_y = 76;
    fb_rect(mm_x - 6, mm_y - 6, mw * tile + 12, mh * tile + 12, 0x0A1120);
    for my_i in 0..mh {
        for mx_i in 0..mw {
            let c = map[my_i * mw + mx_i];
            if c != 46 {
                let mc = 0x3B82F6;
                if c == 50 { mc = 0x22D3EE; }
                else if c == 51 { mc = 0xF59E0B; }
                else if c == 52 { mc = 0x22C55E; }
                else if c == 53 { mc = 0xF43F5E; }
                fb_rect(mm_x + mx_i * tile, mm_y + my_i * tile, tile - 1, tile - 1, mc);
            }
        }
    }
    let dot_x = mm_x + int(px * float(tile));
    let dot_y = mm_y + int(py * float(tile));
    fb_fill_circle(dot_x, dot_y, 4, 0xFDE047);
    fb_line(dot_x, dot_y, dot_x + int(cos(ang) * 14.0), dot_y + int(sin(ang) * 14.0), 0xFDE047);

    fb_present();
    if arg == "selftest" { break; }
    sleep_ms(14);
}
return "maze3d exited";
"#;

const DEMO_BEATS_SRC: &str = r#"// CranOS v0.6 Clickable 16-Step Polyphonic Drum Machine & Bass Sequencer
let w = fb_width();
let h = fb_height();
let k_row = [1,0,0,0, 1,0,0,0, 1,0,0,0, 1,0,1,0];
let s_row = [0,0,0,0, 1,0,0,0, 0,0,0,0, 1,0,0,0];
let h_row = [1,0,1,0, 1,0,1,0, 1,0,1,0, 1,0,1,1];
let p_row = [0,0,0,0, 0,0,0,0, 0,0,0,0, 1,0,0,1];
let b_row = [1,0,0,1, 0,0,1,0, 1,0,0,1, 0,1,0,0];
let bass_notes = ["C3","C3","Eb3","C3", "F3","F3","Eb3","F3", "G3","G3","F3","G3", "Bb3","G3","F3","Eb3"];
let track_names = ["KICK", "SNARE", "HIHAT", "CLAP", "BASS"];
let track_cols  = [0xF43F5E, 0xF59E0B, 0x38BDF8, 0xA78BFA, 0x22C55E];

let playing = true;
let bpm = 124;
let cur_step = 0;
let last_tick = now_ms();
let prev_btn = 1;
let running = true;
fb_begin();
fb_cursor(true);
while running {
    let k = key_poll();
    let now = now_ms();
    let mx = mouse_x();
    let my = mouse_y();
    let btn = mouse_btn() & 1;
    let clicked = (btn == 1) && (prev_btn == 0);
    prev_btn = btn;

    if k == "ESC" || k == "q" || k == "Q" { running = false; break; }
    if k == "SPACE" { playing = !playing; }
    if k == "+" || k == "=" { bpm = clamp(bpm + 6, 70, 180); }
    if k == "-" || k == "_" { bpm = clamp(bpm - 6, 70, 180); }
    if k == "c" || k == "C" {
        for i in 0..16 { k_row[i]=0; s_row[i]=0; h_row[i]=0; p_row[i]=0; b_row[i]=0; }
    }

    // Top control bar clicks (y=72..114)
    if clicked && my >= 72 && my <= 114 {
        if mx >= 36 && mx < 206 { playing = !playing; }
        else if mx >= 220 && mx < 320 { bpm = clamp(bpm - 6, 70, 180); }
        else if mx >= 330 && mx < 430 { bpm = clamp(bpm + 6, 70, 180); }
        else if mx >= 450 && mx < 630 {
            // Synthwave preset
            k_row = [1,0,0,0, 1,0,0,0, 1,0,0,0, 1,0,1,0];
            s_row = [0,0,0,0, 1,0,0,0, 0,0,0,0, 1,0,0,0];
            h_row = [1,0,1,0, 1,0,1,0, 1,0,1,0, 1,0,1,1];
            p_row = [0,0,0,0, 0,0,0,0, 0,0,0,0, 1,0,0,1];
            b_row = [1,0,0,1, 0,0,1,0, 1,0,0,1, 0,1,0,0];
        } else if mx >= 644 && mx < 824 {
            // Breakbeat preset
            k_row = [1,0,0,0, 0,0,1,0, 0,0,1,0, 0,0,0,0];
            s_row = [0,0,0,0, 1,0,0,0, 0,0,0,0, 1,0,0,1];
            h_row = [1,1,1,1, 1,1,1,1, 1,1,1,1, 1,1,1,1];
            p_row = [0,0,0,0, 1,0,0,0, 0,0,0,0, 1,0,0,0];
            b_row = [1,0,1,0, 0,0,1,0, 1,0,0,0, 0,1,1,0];
        } else if mx >= 838 && mx < 978 {
            for i in 0..16 { k_row[i]=0; s_row[i]=0; h_row[i]=0; p_row[i]=0; b_row[i]=0; }
        }
    }

    // Sequencer grid geometry
    let gx = 160;
    let gy = 148;
    let gw = w - gx - 36;
    let gh = h - gy - 64;
    let cell_w = (gw - 15 * 8) / 16;
    let row_h = (gh - 4 * 16) / 5;

    if clicked && mx >= gx && my >= gy {
        for r in 0..5 {
            let ry = gy + r * (row_h + 16);
            if my >= ry && my <= ry + row_h {
                for c in 0..16 {
                    let cx = gx + c * (cell_w + 8);
                    if mx >= cx && mx <= cx + cell_w {
                        if r == 0 { k_row[c] = 1 - k_row[c]; }
                        else if r == 1 { s_row[c] = 1 - s_row[c]; }
                        else if r == 2 { h_row[c] = 1 - h_row[c]; }
                        else if r == 3 { p_row[c] = 1 - p_row[c]; }
                        else { b_row[c] = 1 - b_row[c]; }
                    }
                }
            }
        }
    }

    // Advance 16th-note clock and fire polyphonic HDA beat step!
    let step_ms = 15000 / bpm;
    if playing && (now - last_tick >= step_ms) {
        last_tick = now;
        let mix = "";
        if k_row[cur_step] == 1 { mix = mix + "+K"; }
        if s_row[cur_step] == 1 { mix = mix + "+S"; }
        if h_row[cur_step] == 1 { mix = mix + "+H"; }
        if p_row[cur_step] == 1 { mix = mix + "+P"; }
        if b_row[cur_step] == 1 { mix = mix + "+" + bass_notes[cur_step]; }
        if len(mix) > 0 {
            audio_chord(mix, step_ms - 8, "saw");
        }
        cur_step = (cur_step + 1) % 16;
    }

    // Render Drum Machine UI
    fb_grad_v(0, 0, w, h, 0x070B16, 0x111827);
    fb_rect(0, 0, w, 58, 0x0F172A);
    fb_rect(0, 56, w, 2, 0xF43F5E);
    fb_text(24, 18, "CRANOS BEAT STUDIO  |  " + str(bpm) + " BPM  |  POLYPHONIC HDA", 0xF8FAFC, 3);
    fb_text(w - 570, 22, "CLICK PADS | SPACE: PLAY | +/-: BPM | ESC: EXIT", 0x94A3B8, 2);

    // Control buttons
    let pbg = 0x15803D;
    let plbl = "PAUSE (SPACE)";
    if !playing { pbg = 0x0E7490; plbl = "PLAY (SPACE)"; }
    fb_rect(36, 72, 170, 42, pbg);
    fb_text(50, 86, plbl, 0xF8FAFC, 2);
    fb_rect(220, 72, 100, 42, 0x1E293B);
    fb_text(240, 86, "BPM -", 0xF8FAFC, 2);
    fb_rect(330, 72, 100, 42, 0x1E293B);
    fb_text(350, 86, "BPM +", 0xF8FAFC, 2);
    fb_rect(450, 72, 180, 42, 0x4C1D95);
    fb_text(468, 86, "SYNTHWAVE", 0xF8FAFC, 2);
    fb_rect(644, 72, 180, 42, 0x1E3A8A);
    fb_text(666, 86, "BREAKBEAT", 0xF8FAFC, 2);
    fb_rect(838, 72, 140, 42, 0x7F1D1D);
    fb_text(868, 86, "CLEAR", 0xF8FAFC, 2);

    // Draw 5x16 pads + active playhead column
    let head_col = (cur_step + 15) % 16;
    for r in 0..5 {
        let ry = gy + r * (row_h + 16);
        fb_rect(36, ry, 108, row_h, 0x111C33);
        fb_rect(36, ry, 6, row_h, track_cols[r]);
        fb_text(52, ry + row_h / 2 - 7, track_names[r], 0xF8FAFC, 2);

        for c in 0..16 {
            let cx = gx + c * (cell_w + 8);
            let on = 0;
            if r == 0 { on = k_row[c]; }
            else if r == 1 { on = s_row[c]; }
            else if r == 2 { on = h_row[c]; }
            else if r == 3 { on = p_row[c]; }
            else { on = b_row[c]; }

            let is_beat = (c % 4) == 0;
            let bg = 0x162033;
            if is_beat { bg = 0x1E293B; }
            if on == 1 { bg = track_cols[r]; }
            if playing && c == head_col {
                if on == 1 { bg = 0xF8FAFC; } else { bg = 0x334155; }
            }
            fb_rect(cx, ry, cell_w, row_h, bg);
            if r == 4 && on == 1 {
                fb_text(cx + 8, ry + row_h / 2 - 7, bass_notes[c], 0x090D1C, 2);
            }
        }
    }

    // Bottom step indicator LEDs
    for c in 0..16 {
        let cx = gx + c * (cell_w + 8);
        let lcol = 0x1E293B;
        if playing && c == head_col { lcol = 0x38BDF8; }
        fb_rect(cx, h - 40, cell_w, 12, lcol);
    }

    fb_present();
    if arg == "selftest" { break; }
    sleep_ms(12);
}
return "beats exited";
"#;
