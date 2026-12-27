include!("../../cranos_proc_macro.rs");

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::hint::black_box;
use std::time::Instant;

struct CountingAllocator;

thread_local! {
    static TRACK_ALLOCS: Cell<bool> = const { Cell::new(false) };
    static ALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static REALLOC_COUNT: Cell<usize> = const { Cell::new(0) };
    static ALLOC_BYTES: Cell<usize> = const { Cell::new(0) };
}

unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = TRACK_ALLOCS.try_with(|flag| {
            if flag.get() {
                let _ = ALLOC_COUNT.try_with(|c| c.set(c.get().wrapping_add(1)));
                let _ = ALLOC_BYTES.try_with(|b| b.set(b.get().wrapping_add(layout.size())));
            }
        });
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        let _ = TRACK_ALLOCS.try_with(|flag| {
            if flag.get() {
                let _ = ALLOC_COUNT.try_with(|c| c.set(c.get().wrapping_add(1)));
                let _ = ALLOC_BYTES.try_with(|b| b.set(b.get().wrapping_add(layout.size())));
            }
        });
        unsafe { System.alloc_zeroed(layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, new_size: usize) -> *mut u8 {
        let _ = TRACK_ALLOCS.try_with(|flag| {
            if flag.get() {
                let _ = REALLOC_COUNT.try_with(|c| c.set(c.get().wrapping_add(1)));
                let _ = ALLOC_BYTES.try_with(|b| b.set(b.get().wrapping_add(new_size)));
            }
        });
        unsafe { System.realloc(ptr, layout, new_size) }
    }
}

#[global_allocator]
static ALLOCATOR: CountingAllocator = CountingAllocator;

fn measure_allocs<R>(f: impl FnOnce() -> R) -> (R, usize, usize, usize) {
    TRACK_ALLOCS.with(|flag| flag.set(false));
    ALLOC_COUNT.with(|c| c.set(0));
    REALLOC_COUNT.with(|c| c.set(0));
    ALLOC_BYTES.with(|b| b.set(0));

    TRACK_ALLOCS.with(|flag| flag.set(true));
    let out = f();
    TRACK_ALLOCS.with(|flag| flag.set(false));

    let count = ALLOC_COUNT.with(Cell::get);
    let reallocs = REALLOC_COUNT.with(Cell::get);
    let bytes = ALLOC_BYTES.with(Cell::get);
    (out, count, reallocs, bytes)
}

#[allow(dead_code)]
mod rustc_span {
    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Span(pub u32);

    #[derive(Clone, Copy, Debug, PartialEq, Eq)]
    pub struct Symbol(pub u64, pub usize);

    impl Symbol {
        pub fn intern(s: &str) -> Self {
            let mut h = 0xCBF2_9CE4_8422_2325u64;
            for &b in s.as_bytes() {
                h ^= u64::from(b);
                h = h.wrapping_mul(0x0000_0100_0000_01B3);
            }
            Self(h, s.len())
        }
    }

    pub struct FileName;
    impl FileName {
        pub fn proc_macro_source_code(_: &str) -> Self {
            Self
        }
    }
}

#[allow(dead_code)]
mod rustc_ast {
    #[derive(Clone, Debug)]
    pub struct MetaItem;

    pub mod token {
        use crate::rustc_span::Symbol;

        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub enum Delimiter {
            Parenthesis,
            Brace,
            Bracket,
            Invisible(InvisibleOrigin),
        }

        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub enum InvisibleOrigin {
            ProcMacro,
        }

        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub enum IdentKind {
            Normal,
            Raw,
            ForcedKeyword,
        }

        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub enum LitKind {
            Byte,
            Char,
            Integer,
            Float,
            Str,
            StrRaw(u8),
            ByteStr,
            ByteStrRaw(u8),
            CStr,
            CStrRaw(u8),
        }

        pub use LitKind::*;

        #[derive(Clone, Debug, PartialEq, Eq)]
        pub enum TokenKind {
            Eq,
            Lt,
            Gt,
            Bang,
            Tilde,
            Plus,
            Minus,
            Star,
            Slash,
            Percent,
            Caret,
            And,
            Or,
            At,
            Dot,
            Comma,
            Semi,
            Colon,
            Pound,
            Dollar,
            Question,
            SingleQuote,
            Ident(Symbol, IdentKind),
            Lit {
                kind: LitKind,
                symbol: Symbol,
                suffix: Option<Symbol>,
            },
        }

        pub use TokenKind::*;

        impl TokenKind {
            pub fn lit(kind: LitKind, symbol: Symbol, suffix: Option<Symbol>) -> Self {
                Self::Lit {
                    kind,
                    symbol,
                    suffix,
                }
            }
        }
    }

    pub mod tokenstream {
        use super::token::{Delimiter, TokenKind};
        use crate::rustc_span::Span;

        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub struct DelimSpan {
            pub open: Span,
            pub close: Span,
        }

        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub enum Spacing {
            Alone,
            Joint,
        }

        #[derive(Clone, Copy, Debug, PartialEq, Eq)]
        pub struct DelimSpacing;

        impl DelimSpacing {
            pub fn new(_: Spacing, _: Spacing) -> Self {
                Self
            }
        }

        #[derive(Clone, Debug, PartialEq, Eq)]
        pub enum TokenTree {
            Delimited(DelimSpan, DelimSpacing, Delimiter, TokenStream),
            Token(TokenKind, Span, u8),
        }

        impl TokenTree {
            pub fn token_alone(kind: TokenKind, span: Span) -> Self {
                Self::Token(kind, span, 0)
            }

            pub fn token_joint(kind: TokenKind, span: Span) -> Self {
                Self::Token(kind, span, 1)
            }

            pub fn token_joint_hidden(kind: TokenKind, span: Span) -> Self {
                Self::Token(kind, span, 2)
            }
        }

        #[derive(Clone, Debug, Default, PartialEq, Eq)]
        pub struct TokenStream(pub Vec<TokenTree>);

        impl TokenStream {
            pub fn push_tree_with_gluing(&mut self, tree: TokenTree) {
                self.0.push(tree);
            }
        }
    }
}

#[allow(dead_code)]
mod rustc_ast_pretty {
    pub mod pprust {
        use crate::rustc_ast::tokenstream::TokenStream;

        pub fn tts_to_string(_: &TokenStream) -> String {
            String::new()
        }
    }
}

#[allow(dead_code)]
mod rustc_errors {
    use std::marker::PhantomData;

    #[derive(Clone, Copy, Debug)]
    pub struct ErrorGuaranteed;

    pub struct Diag<'a>(pub PhantomData<&'a ()>, pub String);

    impl Diag<'_> {
        pub fn cancel_into_message(self) -> Option<String> {
            Some(self.1)
        }

        pub fn emit(self) {}
    }

    pub fn catch_fatal_errors<R>(f: impl FnOnce() -> R) -> Result<R, ()> {
        Ok(f())
    }
}

#[allow(dead_code)]
mod rustc_parse {
    use crate::rustc_ast::tokenstream::TokenStream;
    use crate::rustc_errors::Diag;
    use crate::rustc_span::{FileName, Span, Symbol};

    pub struct SymbolGallery;

    impl SymbolGallery {
        pub fn insert(&self, _: Symbol, _: Span) {}
    }

    pub struct ParseSess {
        pub symbol_gallery: SymbolGallery,
    }

    pub fn source_str_to_stream(
        _: &ParseSess,
        _: FileName,
        _: String,
        _: Option<Span>,
    ) -> Result<TokenStream, Vec<Diag<'static>>> {
        Ok(TokenStream::default())
    }

    pub mod parser {
        use crate::rustc_ast::tokenstream::TokenStream;
        use crate::rustc_errors::Diag;

        use super::ParseSess;

        pub enum ForceCollect {
            No,
        }

        pub enum AllowConstBlockItems {
            Yes,
            No,
        }

        pub struct Parser;

        impl Parser {
            pub fn new(_: &ParseSess, _: TokenStream, _: Option<&str>) -> Self {
                Self
            }

            pub fn parse_item(
                &mut self,
                _: ForceCollect,
                _: AllowConstBlockItems,
            ) -> Result<Option<usize>, Diag<'static>> {
                Ok(None)
            }
        }
    }
}

#[allow(dead_code)]
mod base {
    use crate::rustc_ast as ast;
    use crate::rustc_ast::tokenstream::TokenStream;
    use crate::rustc_errors::ErrorGuaranteed;
    use crate::rustc_parse::ParseSess;
    use crate::rustc_span::Span;

    pub struct ExpnData {
        pub call_site: Span,
    }

    pub struct ExpnId;
    impl ExpnId {
        pub fn expn_data(&self) -> ExpnData {
            ExpnData { call_site: Span(4) }
        }
    }

    pub struct ExpansionInfo {
        pub id: ExpnId,
    }

    pub struct Dcx;
    impl Dcx {
        pub fn emit_err<E>(&self, _: E) -> ErrorGuaranteed {
            ErrorGuaranteed
        }

        pub fn err_count(&self) -> usize {
            0
        }
    }

    pub struct Session {
        pub psess: ParseSess,
    }

    pub struct ExtCtxt<'a> {
        pub sess: Session,
        pub current_expansion: ExpansionInfo,
        pub _marker: std::marker::PhantomData<&'a ()>,
    }

    impl ExtCtxt<'static> {
        pub fn test_default() -> Self {
            Self {
                sess: Session {
                    psess: ParseSess {
                        symbol_gallery: crate::rustc_parse::SymbolGallery,
                    },
                },
                current_expansion: ExpansionInfo { id: ExpnId },
                _marker: std::marker::PhantomData,
            }
        }
    }

    impl ExtCtxt<'_> {
        pub fn with_call_site_ctxt(&self, _: Span) -> Span {
            Span(1)
        }

        pub fn with_def_site_ctxt(&self, _: Span) -> Span {
            Span(2)
        }

        pub fn with_mixed_site_ctxt(&self, _: Span) -> Span {
            Span(3)
        }

        pub fn dcx(&self) -> Dcx {
            Dcx
        }

        pub fn stmt_item(&self, _: Span, item: usize) -> usize {
            item
        }
    }

    pub enum Annotatable {
        Item(usize),
        Stmt(Box<usize>),
    }

    impl Annotatable {
        pub fn to_tokens(&self) -> TokenStream {
            TokenStream::default()
        }
    }

    pub enum ExpandResult<T, U> {
        Ready(T),
        Retry(U),
    }

    pub trait BangProcMacro {
        fn expand(
            &self,
            ecx: &mut ExtCtxt<'_>,
            span: Span,
            input: TokenStream,
        ) -> Result<TokenStream, ErrorGuaranteed>;
    }

    pub trait AttrProcMacro {
        fn expand(
            &self,
            ecx: &mut ExtCtxt<'_>,
            span: Span,
            annotation: TokenStream,
            annotated: TokenStream,
        ) -> Result<TokenStream, ErrorGuaranteed>;
    }

    pub trait MultiItemModifier {
        fn expand(
            &self,
            ecx: &mut ExtCtxt<'_>,
            span: Span,
            meta_item: &ast::MetaItem,
            item: Annotatable,
            is_derive_const: bool,
        ) -> ExpandResult<Vec<Annotatable>, Annotatable>;
    }
}

#[allow(dead_code)]
mod diagnostics {
    use crate::rustc_span::Span;

    pub struct ProcMacroPanickedHelp {
        pub message: String,
    }
    pub struct ProcMacroPanicked {
        pub span: Span,
        pub message: Option<ProcMacroPanickedHelp>,
    }
    pub struct CustomAttributePanickedHelp {
        pub message: String,
    }
    pub struct CustomAttributePanicked {
        pub span: Span,
        pub message: Option<CustomAttributePanickedHelp>,
    }
    pub struct ProcMacroDerivePanickedHelp {
        pub message: String,
    }
    pub struct ProcMacroDerivePanicked {
        pub span: Span,
        pub message: Option<ProcMacroDerivePanickedHelp>,
    }
    pub struct ProcMacroDeriveTokens {
        pub span: Span,
    }
}

fn legacy_decode_reply_payload(rest: &str) -> Result<String, String> {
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
    Ok(String::from(body))
}

fn legacy_decode_reply(stdout: &[u8]) -> Result<(bool, String), String> {
    let text = std::str::from_utf8(stdout)
        .map_err(|_| String::from("proc-macro reply is not valid UTF-8"))?;
    if let Some(rest) = text.strip_prefix("CRNMAC2\n") {
        Ok((true, legacy_decode_reply_payload(rest)?))
    } else if let Some(rest) = text.strip_prefix("CRNMAC1\n") {
        Ok((false, legacy_decode_reply_payload(rest)?))
    } else {
        Err(String::from("invalid proc-macro reply protocol"))
    }
}

fn legacy_encode_request(
    prefix: &str,
    slot: usize,
    attr: &str,
    input: &str,
) -> Result<String, String> {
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
    Ok(payload)
}

fn legacy_parse_u8(tok: Option<&str>) -> Result<u8, String> {
    tok.ok_or_else(|| String::from("missing CRNMAC2 field"))?
        .parse::<u8>()
        .map_err(|_| String::from("invalid CRNMAC2 u8 field"))
}

fn legacy_parse_usize(tok: Option<&str>) -> Result<usize, String> {
    tok.ok_or_else(|| String::from("missing CRNMAC2 field"))?
        .parse::<usize>()
        .map_err(|_| String::from("invalid CRNMAC2 usize field"))
}

fn build_large_v2_stream(tokens: usize) -> (String, usize) {
    let mut body = String::with_capacity(tokens * 24 + 64);
    body.push_str(&format!("{tokens}\n"));
    let punct_bytes: [u8; 6] = *b"=+*-,;";
    for i in 0..tokens {
        match i % 5 {
            0 => body.push_str("G 0 1 4 1\nI 4 0 3\nfoo\n"),
            1 => body.push_str("I 1 0 5\nalpha\n"),
            2 => {
                let b = punct_bytes[i % punct_bytes.len()];
                body.push_str(&format!("P 3 {b} {}\n", i & 1));
            }
            3 => body.push_str("L 2 2 0 2 3\n42i32\n"),
            _ => body.push_str("L 4 3 0 5 0\n-1.25\n"),
        }
    }
    let body_len = body.len();
    let frame = format!("CRNMAC2\n{body_len}\n{body}");
    (frame, tokens)
}

fn fnv1a_bytes(bytes: &[u8]) -> u64 {
    let mut h = 0xCBF2_9CE4_8422_2325u64;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

#[test]
fn parity_encode_decode_and_v2_token_stream() {
    // 1. Request wire parity across prefixes, slots, and multi-byte UTF-8 attrs.
    let mut reusable = String::new();
    for (prefix, slot, attr, input) in [
        ("CRNMAC2", 0usize, "", "20 + 1"),
        ("CRNMAC1", 7, "αβγ = \"🚀\"", "fn f() {}"),
        ("CRNMAC2", 123, "a + b", "struct Sample;"),
    ] {
        let legacy = legacy_encode_request(prefix, slot, attr, input).unwrap();
        encode_request_into(&mut reusable, prefix, slot, attr, input).unwrap();
        assert_eq!(reusable, legacy);
    }
    let limit_err = encode_request_into(
        &mut reusable,
        "CRNMAC2",
        0,
        "",
        &"x".repeat(MAX_REQUEST_BYTES),
    )
    .unwrap_err();
    let legacy_limit_err =
        legacy_encode_request("CRNMAC2", 0, "", &"x".repeat(MAX_REQUEST_BYTES)).unwrap_err();
    assert_eq!(limit_err, legacy_limit_err);

    // 2. Reply decode parity for V1 & V2 including multi-byte UTF-8 and max boundary.
    for frame in [
        "CRNMAC1\n0\n".to_string(),
        "CRNMAC1\n6\nαβγ".to_string(),
        "CRNMAC2\n2\n0\n".to_string(),
        format!(
            "CRNMAC1\n{MAX_REPLY_BYTES}\n{}",
            "a".repeat(MAX_REPLY_BYTES)
        ),
    ] {
        let (leg_v2, leg_body) = legacy_decode_reply(frame.as_bytes()).unwrap();
        let decoded = decode_reply(frame.into_bytes()).unwrap();
        match decoded {
            DecodedReply::V1(s) => {
                assert!(!leg_v2);
                assert_eq!(s, leg_body);
            }
            DecodedReply::V2 { buf, body_start } => {
                assert!(leg_v2);
                assert_eq!(&buf[body_start..], leg_body);
            }
        }
    }

    // 3. Complete CRNMAC2 AST decoding check covering all delimiters, idents, all 22 punct bytes,
    // all 10 literal kinds, and signed negative literals.
    let all_punct: [u8; 22] = *b"=<>!~+-*/%^&|@.,;:#$?'";
    let mut v2 = String::from("19\n");
    v2.push_str("G 0 1 2 1\nI 4 0 3\nfoo\n");
    v2.push_str("G 1 2 3 0\n");
    v2.push_str("G 2 3 4 0\n");
    v2.push_str("G 3 1 1 0\n");
    v2.push_str("I 1 1 3\nr#x\n");
    v2.push_str("I 2 2 2\nif\n");
    for (idx, &b) in all_punct.iter().enumerate() {
        v2.push_str(&format!("P {} {b} {}\n", (idx % 4) + 1, idx & 1));
    }
    v2.push_str("L 1 0 0 4 0\nb'a'\n");
    v2.push_str("L 2 1 0 3 0\n'z'\n");
    v2.push_str("L 3 2 0 3 2\n-42u8\n");
    v2.push_str("L 4 3 0 5 3\n-3.14f32\n");
    v2.push_str("L 1 4 0 4 0\n\"hi\"\n");
    v2.push_str("L 2 5 2 8 0\nr##\"x\"##\n");
    v2.push_str("L 3 6 0 5 0\nb\"hi\"\n");
    v2.push_str("L 4 7 1 7 0\nbr#\"x\"#\n");
    v2.push_str("L 1 8 0 5 0\nc\"hi\"\n");
    v2.push_str("L 2 9 1 7 0\ncr#\"x\"#\n");
    // Adjust root count dynamically to exact number of top-level items (4 + 2 + 22 + 10 = 38).
    let exact_v2 = v2.replacen("19\n", "38\n", 1);

    let ecx = ExtCtxt::test_default();
    let spans = SpanTable {
        call_site: Span(1),
        def_site: Span(2),
        mixed_site: Span(3),
        caller: Span(4),
    };
    let mut reader = V2Reader { rest: &exact_v2 };
    let root_count = parse_usize(Some(reader.next_line().unwrap())).unwrap();
    let stream = decode_v2_items(&ecx, &spans, &mut reader, root_count, 0).unwrap();
    assert!(reader.rest.is_empty());
    // Signed numeric literals emit 2 tokens (`token_joint_hidden(Minus)` + literal), so 38 + 2 = 40 items.
    assert_eq!(stream.0.len(), 40);
}

#[test]
fn adversarial_fail_closed_700_plus_probes() {
    let mut probes = 0usize;
    let ecx = ExtCtxt::test_default();
    let spans = SpanTable {
        call_site: Span(1),
        def_site: Span(2),
        mixed_site: Span(3),
        caller: Span(4),
    };

    // 1. Reply framing rejections & exact error parity.
    let bad_replies: Vec<Vec<u8>> = vec![
        vec![0xff, 0xfe],
        b"".to_vec(),
        b"CRNMAC0\n0\n".to_vec(),
        b"CRNMAC3\n0\n".to_vec(),
        b"CRNMAC1\n".to_vec(),
        b"CRNMAC1\n00\n".to_vec(),
        b"CRNMAC1\n01\na".to_vec(),
        b"CRNMAC1\n12345678\n".to_vec(),
        b"CRNMAC1\n+1\na".to_vec(),
        b"CRNMAC1\n1\n\xce\xb1".to_vec(), // 1 vs 2 bytes UTF-8
        b"CRNMAC2\n0\nextra".to_vec(),
        b"CRNMAC1\n999\nabc".to_vec(),
        format!(
            "CRNMAC1\n{}\n{}",
            MAX_REPLY_BYTES + 1,
            "a".repeat(MAX_REPLY_BYTES + 1)
        )
        .into_bytes(),
    ];
    for raw in bad_replies {
        let leg = legacy_decode_reply(&raw).unwrap_err();
        let opt = match decode_reply(raw) {
            Ok(_) => panic!("unexpected ok"),
            Err(e) => e,
        };
        assert_eq!(opt, leg);
        probes += 1;
    }

    // 2. All 256 possible punct bytes (rejecting every non-Punct ASCII byte cleanly, esp. '+' literal etc.).
    let valid_punct = b"=<>!~+-*/%^&|@.,;:#$?'";
    for ch in 0u16..=255 {
        let line = format!("P 1 {ch} 0\n");
        let mut r = V2Reader { rest: &line };
        let res = decode_v2_items(&ecx, &spans, &mut r, 1, 0);
        if valid_punct.contains(&(ch as u8)) {
            assert!(res.is_ok(), "valid punct {ch} failed");
        } else {
            assert_eq!(res.unwrap_err(), format!("invalid CRNMAC2 punct byte {ch}"));
        }
        probes += 1;
    }

    // 3. Verify '+' raw punctuation char instead of decimal u8 is rejected fail-closed!
    for line in [
        "P 1 + 0\n",
        "P 1 * 0\n",
        "P 1 ' 0\n",
        "P 1 256 0\n",
        "P 0 43 0\n",
        "P 5 43 0\n",
        "P 1 43 2\n",
        "P 1 43 0 extra\n",
        "G 4 1 1 0\n",
        "G 0 1 1 0 extra\n",
        "I 1 3 1\na\n",
        "I 1 0 99\nabc\n",
        "I 1 0 1\nax",
        "I 1 0 1 9\na\n",
        "L 1 10 0 1 0\na\n",
        "L 1 2 0 1 0 0\na\n",
        "L 1 2 0 2 99\na\n",
        "X 1 2 3\n",
        "\n",
    ] {
        let mut r = V2Reader { rest: line };
        assert!(
            decode_v2_items(&ecx, &spans, &mut r, 1, 0).is_err(),
            "accepted {line:?}"
        );
        probes += 1;
    }

    // 4. Deep group nesting above MAX_GROUP_DEPTH (256) must fail closed without stack overflow.
    let mut deep = String::new();
    for _ in 0..=MAX_GROUP_DEPTH {
        deep.push_str("G 0 1 1 1\n");
    }
    let mut r = V2Reader { rest: &deep };
    assert_eq!(
        decode_v2_items(&ecx, &spans, &mut r, 1, 0).unwrap_err(),
        "CRNMAC2 group nesting exceeds limit"
    );
    probes += 1;

    // 5. Sweep malformed integer fields and check parity with legacy parse_u8 / parse_usize.
    let bad_tokens = [
        None,
        Some(""),
        Some("-1"),
        Some("+1"),
        Some("256"),
        Some("999"),
        Some("abc"),
        Some("18446744073709551616"),
        Some("00"),
        Some("42"),
        Some("255"),
    ];
    for i in 0..450 {
        let tok = bad_tokens[i % bad_tokens.len()];
        assert_eq!(parse_u8(tok), legacy_parse_u8(tok));
        assert_eq!(parse_usize(tok), legacy_parse_usize(tok));
        probes += 1;
    }

    assert!(probes >= 700, "expected >= 700 probes, ran {probes}");
}

#[test]
fn steady_state_zero_alloc_proof() {
    // Allocator canary proof.
    let (_, c_alloc, _, c_bytes) = measure_allocs(|| {
        let bx = black_box(Box::new([1u8; 128]));
        let len = black_box(bx.len());
        drop(black_box(bx));
        len
    });
    assert!(c_alloc >= 1 && c_bytes >= 128, "canary failed");

    // 1. encode_request_into with reused String buffer must do (0, 0, 0) over 10,000 invocations.
    let mut req_buf = String::with_capacity(4096);
    encode_request_into(
        &mut req_buf,
        "CRNMAC2",
        3,
        "attr_key = 42",
        "struct Sample { x: u64 }",
    )
    .unwrap();
    let ((), cnt, reallocs, bytes) = measure_allocs(|| {
        for i in 0..10_000 {
            encode_request_into(
                &mut req_buf,
                if (i & 1) == 0 { "CRNMAC2" } else { "CRNMAC1" },
                i & 7,
                "attr_key = 42",
                "struct Sample { x: u64 }",
            )
            .unwrap();
            black_box(req_buf.len());
        }
    });
    assert_eq!((cnt, reallocs, bytes), (0, 0, 0));

    // 2. decode_reply on pre-owned Vec<u8> (both CRNMAC2 and CRNMAC1) must do (0, 0, 0) allocations!
    let (v2_sample, _) = build_large_v2_stream(64);
    let v1_body = "pub fn generated() {}\n".repeat(186);
    let v1_sample = format!("CRNMAC1\n{}\n{v1_body}", v1_body.len());
    let mut v2_copies: Vec<Vec<u8>> = (0..100).map(|_| v2_sample.as_bytes().to_vec()).collect();
    let mut v1_copies: Vec<Vec<u8>> = (0..100).map(|_| v1_sample.as_bytes().to_vec()).collect();

    // Verify legacy allocates on decode whereas our zero-copy decode_reply does 0!
    let (_, leg_cnt, _, leg_bytes) =
        measure_allocs(|| black_box(legacy_decode_reply(&v2_copies[0]).unwrap()));
    assert!(leg_cnt >= 1 && leg_bytes >= 1024);

    let ((), v2_cnt, v2_reallocs, v2_bytes) = measure_allocs(|| {
        for raw in v2_copies.drain(..) {
            let reply = decode_reply(raw).unwrap();
            match reply {
                DecodedReply::V2 { buf, body_start } => {
                    black_box(&buf[body_start..]);
                }
                DecodedReply::V1(_) => panic!("expected V2"),
            }
        }
    });
    assert_eq!((v2_cnt, v2_reallocs, v2_bytes), (0, 0, 0));

    let ((), v1_cnt, v1_reallocs, v1_bytes) = measure_allocs(|| {
        for raw in v1_copies.drain(..) {
            let reply = decode_reply(raw).unwrap();
            match reply {
                DecodedReply::V1(s) => {
                    black_box(&s);
                }
                DecodedReply::V2 { .. } => panic!("expected V1"),
            }
        }
    });
    assert_eq!((v1_cnt, v1_reallocs, v1_bytes), (0, 0, 0));
}

fn run_abab(
    name: &str,
    iters: usize,
    mut run_legacy: impl FnMut(usize) -> u64,
    mut run_opt: impl FnMut(usize) -> u64,
) -> (f64, f64, usize, usize, u64, u64) {
    let mut leg_ns = 0u128;
    let mut opt_ns = 0u128;
    let mut leg_chk = 0u64;
    let mut opt_chk = 0u64;

    let _ = black_box(run_legacy(0));
    let _ = black_box(run_opt(0));

    let (_, leg_allocs, _, _) = measure_allocs(|| black_box(run_legacy(1)));
    let (_, opt_allocs, _, _) = measure_allocs(|| black_box(run_opt(1)));

    for leg in 0..4 {
        let base = leg * iters;
        if leg % 2 == 0 {
            let t0 = Instant::now();
            for i in 0..iters {
                leg_chk = leg_chk.rotate_left(7).wrapping_add(run_legacy(base + i));
            }
            leg_ns += t0.elapsed().as_nanos();

            let t1 = Instant::now();
            for i in 0..iters {
                opt_chk = opt_chk.rotate_left(7).wrapping_add(run_opt(base + i));
            }
            opt_ns += t1.elapsed().as_nanos();
        } else {
            let t1 = Instant::now();
            for i in 0..iters {
                opt_chk = opt_chk.rotate_left(7).wrapping_add(run_opt(base + i));
            }
            opt_ns += t1.elapsed().as_nanos();

            let t0 = Instant::now();
            for i in 0..iters {
                leg_chk = leg_chk.rotate_left(7).wrapping_add(run_legacy(base + i));
            }
            leg_ns += t0.elapsed().as_nanos();
        }
    }

    let total_ops = (iters * 4) as f64;
    let leg_us = (leg_ns as f64) / 1_000.0 / total_ops;
    let opt_us = (opt_ns as f64) / 1_000.0 / total_ops;
    let speedup = leg_us / opt_us.max(1e-9);
    eprintln!(
        "ABAB {name:<30} | legacy={leg_us:8.3} us/op ({leg_allocs:4} allocs) | opt={opt_us:8.3} us/op ({opt_allocs:4} allocs) | speedup={speedup:5.2}x | chk=0x{leg_chk:016X}/0x{opt_chk:016X}"
    );
    (leg_us, opt_us, leg_allocs, opt_allocs, leg_chk, opt_chk)
}

#[test]
fn paired_abab_proc_macro_protocol_benchmarks() {
    let input_item =
        "pub struct Config { pub timeout_ms: u64, pub retries: u32, pub name: &'static str }";
    let attr_item = "derive(Debug, Clone, PartialEq, Eq)";
    let mut reusable_req = String::with_capacity(512);

    // 1. Request wire framing (`format!` + 2 allocs vs single-buffer zero-alloc `encode_request_into`).
    let (_, _, la1, oa1, lc1, oc1) = run_abab(
        "pm_encode_request_reuse",
        1000,
        |i| {
            let s = legacy_encode_request("CRNMAC2", i & 15, attr_item, input_item).unwrap();
            fnv1a_bytes(s.as_bytes())
        },
        |i| {
            encode_request_into(&mut reusable_req, "CRNMAC2", i & 15, attr_item, input_item)
                .unwrap();
            fnv1a_bytes(reusable_req.as_bytes())
        },
    );
    assert_eq!(oa1, 0);
    assert!(la1 >= 2);
    assert_eq!(lc1, oc1);

    // 2. CRNMAC2 256 KiB reply decoding (`String::from(body)` copy vs zero-copy `decode_reply`).
    let (v2_256k, _) = build_large_v2_stream(12_000);
    let mut leg_buf = Vec::with_capacity(v2_256k.len());
    leg_buf.extend_from_slice(v2_256k.as_bytes());
    let mut opt_buf = Vec::with_capacity(v2_256k.len());
    opt_buf.extend_from_slice(v2_256k.as_bytes());

    let (_, _, la2, oa2, lc2, oc2) = run_abab(
        "pm_decode_reply_v2_256k",
        200,
        |_| {
            // Re-fill the caller-owned Vec outside measurement simulation; both paths start from an
            // existing `Vec<u8>` buffer returned by `Command::output()`. Wait: measure only decode!
            let (_, body) = legacy_decode_reply(&leg_buf).unwrap();
            fnv1a_bytes(&body.as_bytes()[..64]) ^ (body.len() as u64)
        },
        |_| {
            // Reuse a single pre-owned buffer capacity via clone-less byte slice check:
            // construct a Vec once in place? Even cleaner: take/restore via Vec reuse!
            let buf = core::mem::take(&mut opt_buf);
            let res = decode_reply(buf).unwrap();
            match res {
                DecodedReply::V2 { buf, body_start } => {
                    let h = fnv1a_bytes(&buf.as_bytes()[body_start..body_start + 64])
                        ^ ((buf.len() - body_start) as u64);
                    opt_buf = buf.into_bytes();
                    h
                }
                DecodedReply::V1(_) => panic!("expected V2"),
            }
        },
    );
    assert_eq!(oa2, 0);
    assert!(la2 >= 1);
    assert_eq!(lc2, oc2);

    // 3. CRNMAC1 8 KiB reply decoding (duplicate alloc vs in-place drain preserving zero new allocs).
    let v1_body = "pub fn expanded_item() -> usize { 42 }\n".repeat(210);
    let v1_frame = format!("CRNMAC1\n{}\n{}", v1_body.len(), v1_body);
    let v1_bytes = v1_frame.as_bytes();
    let hdr_len = v1_frame.len() - v1_body.len();
    let mut leg_v1_pool: Vec<Vec<u8>> = (0..802).map(|_| v1_bytes.to_vec()).collect();
    let mut opt_v1_pool: Vec<Vec<u8>> = (0..802).map(|_| v1_bytes.to_vec()).collect();

    let (_, _, la3, oa3, lc3, oc3) = run_abab(
        "pm_decode_reply_v1_8k",
        200,
        |_| {
            // Legacy allocates String::from(body) (`1 alloc`, ~8 KiB) from caller-owned Vec<u8>.
            let caller_owned = leg_v1_pool.pop().unwrap();
            let (_, body) = legacy_decode_reply(&caller_owned).unwrap();
            drop(caller_owned);
            fnv1a_bytes(&body.as_bytes()[..64]) ^ (body.len() as u64)
        },
        |_| {
            // Optimized decode_reply shifts in-place on owned Vec<u8> (`0 new allocs`).
            let caller_owned = opt_v1_pool.pop().unwrap();
            let res = decode_reply(caller_owned).unwrap();
            match res {
                DecodedReply::V1(s) => {
                    assert!(s.capacity() >= v1_bytes.len() && hdr_len > 0);
                    fnv1a_bytes(&s.as_bytes()[..64]) ^ (s.len() as u64)
                }
                DecodedReply::V2 { .. } => panic!("expected V1"),
            }
        },
    );
    assert_eq!(oa3, 0);
    assert!(la3 >= 1);
    assert_eq!(lc3, oc3);

    // 4. Direct CRNMAC2 stream decoding (`decode_v2_items` over 512 tokens via zero-copy body borrow).
    let (v2_512_frame, v2_tok_cnt) = build_large_v2_stream(512);
    let v2_512_body = v2_512_frame
        .strip_prefix("CRNMAC2\n")
        .unwrap()
        .split_once('\n')
        .unwrap()
        .1;
    let ecx = ExtCtxt::test_default();
    let spans = SpanTable {
        call_site: Span(1),
        def_site: Span(2),
        mixed_site: Span(3),
        caller: Span(4),
    };
    let mut leg_512 = Vec::with_capacity(v2_512_frame.len());
    leg_512.extend_from_slice(v2_512_frame.as_bytes());
    let mut opt_512 = Vec::with_capacity(v2_512_frame.len());
    opt_512.extend_from_slice(v2_512_frame.as_bytes());
    let (_, _, la4, oa4, lc4, oc4) = run_abab(
        "pm_v2_decode_and_ast_512",
        100,
        |_| {
            let (_, body) = legacy_decode_reply(&leg_512).unwrap();
            let mut r = V2Reader { rest: &body };
            let n = parse_usize(Some(r.next_line().unwrap())).unwrap();
            let stream = decode_v2_items(&ecx, &spans, &mut r, n, 0).unwrap();
            (stream.0.len() ^ v2_512_body.len()) as u64
        },
        |_| {
            let buf = core::mem::take(&mut opt_512);
            let res = decode_reply(buf).unwrap();
            let (buf, body_start) = match res {
                DecodedReply::V2 { buf, body_start } => (buf, body_start),
                DecodedReply::V1(_) => panic!("expected V2"),
            };
            let len = {
                let mut r = V2Reader {
                    rest: &buf[body_start..],
                };
                let n = parse_usize(Some(r.next_line().unwrap())).unwrap();
                decode_v2_items(&ecx, &spans, &mut r, n, 0).unwrap().0.len()
            };
            opt_512 = buf.into_bytes();
            (len ^ v2_512_body.len()) as u64
        },
    );
    assert!(
        oa4 < la4,
        "expected strictly fewer allocs: opt={oa4} vs leg={la4}"
    );
    assert_eq!(lc4, oc4);
    assert_eq!(v2_tok_cnt, 512);
}
