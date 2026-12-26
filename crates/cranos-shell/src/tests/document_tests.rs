use super::*;

#[test]
fn a_document_keeps_the_order_and_the_kind_of_its_blocks() {
    let source = "# Title\n\nOne *line*\nof text.\n\n- **Lead:** body\n2. second\n\n> quoted\n\n\
                      | A | B |\n|---|---|\n| 1 | 2 |\n\n---\n\n```asm\nmov rax, 1\nret\n```\n";
    assert_eq!(
        parse_markdown(source),
        vec![
            Block::Heading {
                level: 1,
                text: "Title".into()
            },
            Block::Paragraph("One line of text.".into()),
            Block::Bullet {
                marker: "*".into(),
                lead: Some("Lead:".into()),
                body: "body".into()
            },
            Block::Bullet {
                marker: "2.".into(),
                lead: None,
                body: "second".into()
            },
            Block::Quote("quoted".into()),
            Block::Table {
                headers: vec!["A".into(), "B".into()],
                rows: vec![vec!["1".into(), "2".into()]]
            },
            Block::Rule,
            Block::Code {
                lang: "asm".into(),
                code: "mov rax, 1\nret".into()
            },
        ]
    );
}

#[test]
fn a_code_block_without_an_end_keeps_the_text_that_arrived() {
    assert_eq!(
        parse_markdown("```rust\nfn main() {"),
        vec![Block::Code {
            lang: "rust".into(),
            code: "fn main() {".into()
        }]
    );
}

#[test]
fn a_link_keeps_its_label() {
    assert_eq!(
        strip_inline_md("see [the **page**](https://example.org) now"),
        "see the page now"
    );
}
