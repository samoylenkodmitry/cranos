//! A boot-owned list of Linux launch targets. Names carry no authority.
//! Each entry selects a read-only image and one entry point inside that image.
use crate::guest_net::Ports;
use crate::render::Backend;
use alloc::{format, string::String, vec::Vec};

pub const MAX_BYTES: usize = 4096;
const MAX_ENTRIES: usize = 5;

#[derive(Clone, Debug, PartialEq, Eq)]
pub struct Entry {
    image: String,
    program: String,
    pub label: String,
    pub web: bool,
    pub home: Option<crate::block_volume::Id>,
    pub render: Option<Backend>,
    pub extra: Option<Ports>,
    pub memory_mib: usize,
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
        let home = if self.home.is_some() {
            "test -f /mnt/etc/cran-home-v1 || exit 70\nexport CRANOS_HOME=1\n"
        } else {
            ""
        };
        let render = match self.render {
            Some(Backend::Venus) => {
                "export CRANOS_VENUS=1\nexport CRANOS_WAYLAND=1\nbash /render.sh || exit 1\n"
            }
            Some(_) => "bash /render.sh || exit 1\n",
            None => "",
        };
        format!(
            "#!/usr/bin/bash\nexport CRANOS_XRGB=1\n{grant}{home}{render}exec bash /mnt/launch.sh {}\n",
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
        let mut parameters = program.split('+');
        let program = parameters.next().unwrap_or_default();
        let mut web = false;
        let mut home = None;
        let mut extra = None;
        let mut memory = None;
        let mut render = None;
        for parameter in parameters {
            let decimal = |value: &str| {
                if !value.bytes().all(|c| c.is_ascii_digit()) {
                    return Err("invalid application parameter");
                }
                value
                    .parse::<u16>()
                    .map_err(|_| "invalid application parameter")
            };
            match parameter.split_once('=') {
                None if parameter == "web" && !web => web = true,
                Some(("home", value)) if home.is_none() => {
                    let id =
                        crate::block_volume::Id::parse(value).ok_or("invalid Linux home ID")?;
                    if entries.iter().any(|entry| entry.home == Some(id)) {
                        return Err("home already belongs to another installation");
                    }
                    home = Some(id);
                }
                Some(("ports", value)) if extra.is_none() => {
                    let (first, last) = value.split_once('-').ok_or("missing port range")?;
                    extra = Some(
                        Ports::new(decimal(first)?, decimal(last)?)
                            .ok_or("invalid public port range")?,
                    );
                }
                Some(("render", "gpu")) if render.is_none() => render = Some(Backend::Hardware),
                Some(("render", "cpu")) if render.is_none() => render = Some(Backend::Reference),
                Some(("render", "venus")) if render.is_none() => render = Some(Backend::Venus),
                Some(("ram", value)) if memory.is_none() => {
                    let mib = decimal(value)? as usize;
                    // Keep guest RAM below the virtual device windows at 0xd0000000.
                    if !(256..=3072).contains(&mib) || mib % 2 != 0 {
                        return Err("invalid guest memory size");
                    }
                    memory = Some(mib);
                }
                _ => return Err("unknown or repeated Linux application option"),
            }
        }
        if extra.is_some() && !web {
            return Err("additional ports require a network grant");
        }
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
            home,
            web,
            render,
            extra,
            memory_mib: memory.unwrap_or(1344),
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
            "#!/usr/bin/bash\nexport CRANOS_XRGB=1\nexec bash /mnt/launch.sh reader\n"
        );
        assert_ne!(entries[0].script(), entries[1].script());
    }

    #[test]
    fn render_backend_requires_a_single_explicit_grant() {
        let entries = parse(b"d a+render=gpu A\nd b+render=cpu B\nd c C\nd v+render=venus V").unwrap();
        assert_eq!(entries[0].render, Some(Backend::Hardware));
        assert_eq!(entries[1].render, Some(Backend::Reference));
        assert!(entries[1].script().contains("/render.sh"));
        assert!(!entries[1].script().contains("CRANOS_VENUS=1"));
        assert_eq!(entries[2].render, None);
        assert!(!entries[2].script().contains("/render.sh"));
        assert_eq!(entries[3].render, Some(Backend::Venus));
        assert!(entries[3].script().contains("CRANOS_VENUS=1"));
        assert!(entries[3].script().contains("CRANOS_WAYLAND=1"));
        assert!(entries[3].script().contains("/render.sh"));
        assert!(parse(b"d a+render=cpu+render=gpu A").is_err());
        assert!(parse(b"d a+render=venus+render=gpu A").is_err());
        assert!(parse(b"d a+render=bad A").is_err());
    }

    #[test]
    fn additional_ports_are_local_to_the_requested_client() {
        let entries =
            parse(b"disk shop+web+ports=27015-27050+ram=3072 Store\ndisk browser+web Web").unwrap();
        assert_eq!(entries[0].extra, Ports::new(27015, 27050));
        assert!(entries[0].web && entries[1].web);
        assert!(entries[1].extra.is_none());
        assert_eq!(entries[0].memory_mib, 3072);
        assert_eq!(entries[1].memory_mib, 1344);
        let offline = parse(b"disk calc+ram=512 Calculator").unwrap();
        assert_eq!(offline[0].memory_mib, 512);
        assert!(!offline[0].web);
        assert!(!entries[0].script().contains("27015"));
    }

    #[test]
    fn homes_are_optional_and_exclusive_to_an_installation() {
        let id = "abcdef1234567890abcdef1234567890";
        let rows = format!("disk a+home={id} A\ndisk b B");
        let parsed = parse(rows.as_bytes()).unwrap();
        assert!(parsed[0].script().contains("CRANOS_HOME=1"));
        assert!(!parsed[1].script().contains("CRANOS_HOME"));
        assert!(!parsed[0].script().contains(id));
        assert!(parse(format!("{rows}\ndisk c+home={id} C").as_bytes()).is_err());
        assert!(parse(format!("disk a+home={id}+home={id} A").as_bytes()).is_err());
        assert!(parse(b"disk a+home=xxx A").is_err());
    }

    #[test]
    fn bad_rows_reject_the_entire_catalog() {
        for row in [
            "../root a A",
            "disk a;id A",
            "disk a+unknown A",
            "disk x+ram=4096 A",
            "disk x+ram=255 A",
            "disk x+ram=511 A",
            "disk x+ram=512+ram=1024 A",
            "disk x+ram= A",
            "disk x++web A",
            "disk x+ports=27015-27050 A",
            "disk x+web+ports=1023-1024 A",
            "disk x+web+ports=27050-27015 A",
            "disk x+web+ports=1024-1088 A",
            "disk x+web+ports=65535-65536 A",
            "disk x+web+ports=9- A",
            "disk x+web+ports=1024-1024+ports=1024-1024 A",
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
        assert!(parse(b"one a A\none b B\none c C\none d D\none e E").is_ok());
        assert!(parse(b"one a A\none b B\none c C\none d D\none e E\none f F").is_err());
    }
}
