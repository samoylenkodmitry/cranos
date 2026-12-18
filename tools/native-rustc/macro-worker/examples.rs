//! Test crate for scripts/test_macro_worker_boot.py.
extern crate proc_macro;
use proc_macro::{Delimiter, Group, Literal, Punct, Spacing, Span, TokenStream, TokenTree};

#[proc_macro]
pub fn twice(input: TokenStream) -> TokenStream {
    format!("({input}) * 2").parse().unwrap()
}

#[proc_macro_attribute]
pub fn offset(attr: TokenStream, item: TokenStream) -> TokenStream {
    format!("{item} const SHIFTED: i32 = BASE + ({attr});")
        .parse()
        .unwrap()
}

#[proc_macro_derive(HasTag)]
pub fn tag(item: TokenStream) -> TokenStream {
    let mut tokens = item.into_iter();
    assert!(matches!(tokens.next(), Some(TokenTree::Ident(id)) if id.to_string() == "struct"));
    let Some(TokenTree::Ident(name)) = tokens.next() else {
        panic!("missing identifier")
    };
    format!("impl {name} {{ const TAG: &'static str = \"{name}\"; }}")
        .parse()
        .unwrap()
}

#[proc_macro]
pub fn repeat(_: TokenStream) -> TokenStream {
    let mut ident = String::with_capacity(1025);
    for _ in 0..1024 {
        ident.push('a');
    }
    ident.push(' ');
    ident.repeat(4100).parse().unwrap()
}

#[proc_macro]
pub fn wrap_caller(input: TokenStream) -> TokenStream {
    let mut two = Literal::i32_unsuffixed(2);
    two.set_span(Span::mixed_site());
    TokenStream::from_iter([
        TokenTree::Group(Group::new(Delimiter::Parenthesis, input)),
        TokenTree::Punct(Punct::new('*', Spacing::Alone)),
        TokenTree::Literal(two),
    ])
}

#[proc_macro]
pub fn spin(_: TokenStream) -> TokenStream {
    loop {
        core::hint::spin_loop();
    }
}
