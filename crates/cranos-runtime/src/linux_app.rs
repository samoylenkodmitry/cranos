//! A boot-owned list of Linux launch targets. Names carry no authority.
//! Each entry selects a read-only image and one entry point inside that image.
use alloc::{format, string::String, vec::Vec};

pub const MAX_BYTES: usize = 4096;
const MAX_ENTRIES: usize = 4;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    image: String,
    program: String,
    pub label: String,
    pub web: bool,
}

impl Entry {
    pub fn disk(&self) -> String {
        format!("vol0:/cranos/{}.img", self.image)
    }

    pub fn script(&self) -> String {
        let grant = if self.web {
            "export CRANOS_WEB=1\n"
        } else {
            ""
        };
        format!(
            "#!/usr/bin/bash\n{grant}exec bash /mnt/launch.sh {}\n",
            self.program
        )
    }
}

fn identifier(word: &str) -> bool {
    !word.is_empty()
        && word.len() <= 48
        && word.as_bytes()[0].is_ascii_alphanumeric()
        && word
            .bytes()
            .all(|c| c.is_ascii_alphanumeric() || matches!(c, b'_' | b'-'))
}

pub fn parse(data: &[u8]) -> Result<Vec<Entry>, &'static str> {
    if data.len() > MAX_BYTES {
        return Err("Linux catalog too large");
    }
    let mut entries: Vec<Entry> = Vec::new();
    for line in core::str::from_utf8(data)
        .map_err(|_| "invalid Linux catalog encoding")?
        .lines()
    {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let (image, rest) = line.split_once(' ').ok_or("missing Linux program")?;
        let (program, label) = rest
            .trim_start()
            .split_once(' ')
            .ok_or("missing Linux label")?;
        let web = program.ends_with("+web");
        let program = program.strip_suffix("+web").unwrap_or(program);
        let label = label.trim();
        if !identifier(image)
            || !identifier(program)
            || label.is_empty()
            || label.chars().count() > 36
            || label.chars().any(char::is_control)
        {
            return Err("invalid Linux entry");
        }
        if entries.len() == MAX_ENTRIES {
            return Err("too many Linux entries");
        }
        if entries
            .iter()
            .any(|e| e.label == label || (e.image == image && e.program == program))
        {
            return Err("duplicate Linux entry");
        }
        entries.push(Entry {
            image: image.into(),
            program: program.into(),
            label: label.into(),
            web,
        });
    }
    Ok(entries)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn launch_selects_the_installed_image_without_importing_workspace_files() {
        let entries =
            parse(b"# two clients\r\ndesktop web+web Web browser\ndesktop reader Documents\n")
                .unwrap();
        assert!(entries[0].web);
        assert!(!entries[1].web);
        assert_eq!(entries[0].label, "Web browser");
        assert_eq!(entries[0].disk(), "vol0:/cranos/desktop.img");
        assert_eq!(entries[0].disk(), entries[1].disk());
        assert_eq!(
            entries[1].script(),
            "#!/usr/bin/bash\nexec bash /mnt/launch.sh reader\n"
        );
        assert_ne!(entries[0].script(), entries[1].script());
    }

    #[test]
    fn bad_rows_reject_the_entire_catalog() {
        for row in [
            "../root a A",
            "disk a;id A",
            "disk a+unknown A",
            "disk a+web+web A",
            "disk a+web Alias",
            "disk -x A",
            "disk a/A A",
            "disk a",
            "disk a Foo",
            "disk z Original",
            "x y A\tB",
        ] {
            let text = format!("disk a Original\n{row}");
            assert!(parse(text.as_bytes()).is_err(), "{row}");
        }
        assert!(parse(&[0xff]).is_err());
        assert!(parse(&[b' '; MAX_BYTES + 1]).is_err());
        assert!(parse(b"one a A\none b B\none c C\none d D\none e E").is_err());
    }
}
