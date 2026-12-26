//! Mixed-DPI font fallback chain, subpixel antialiasing selection, multi-script Unicode
//! classification, WCAG AA/AAA accessibility visual policy, and CRC32 persistence (`CRNTXT01`).

#![forbid(unsafe_code)]

use alloc::string::String;
use alloc::vec::Vec;

use crate::block_volume::crc32_ieee;
use crate::notices::push_u64_dec;

/// Binary magic header identifying persisted display text & accessibility configs (`CRNTXT01`).
pub const DISPLAY_TEXT_MAGIC: [u8; 8] = *b"CRNTXT01";
/// Binary wire format version for [`DisplayTextPolicyConfig`].
pub const DISPLAY_TEXT_VERSION: u8 = 1;

/// Maximum font faces tracked in [`FallbackResolver`] without heap allocation.
pub const MAX_FONT_FACES: usize = 24;
/// Maximum per-monitor text profiles tracked cleanly without heap allocation.
pub const MAX_MONITOR_PROFILES: usize = 16;
/// Maximum ASCII length of a font family identifier.
pub const MAX_FAMILY_NAME_LEN: usize = 32;
/// Maximum ASCII length of a connector name (e.g. `eDP-1`, `HDMI-A-1`).
pub const MAX_CONNECTOR_NAME_LEN: usize = 32;

/// Minimum allowed accessibility text scale percentage (`75%`).
pub const MIN_TEXT_SCALE_PCT: u16 = 75;
/// Maximum allowed accessibility text scale percentage (`250%`).
pub const MAX_TEXT_SCALE_PCT: u16 = 250;
/// Minimum allowed per-monitor HiDPI scale percentage (`100%`).
pub const MIN_MONITOR_SCALE_PCT: u16 = 100;
/// Maximum allowed per-monitor HiDPI scale percentage (`300%`).
pub const MAX_MONITOR_SCALE_PCT: u16 = 300;
/// Scale percentage at or above which subpixel stripes switch automatically to grayscale AA.
pub const HIDPI_GRAYSCALE_THRESHOLD_PCT: u16 = 200;
/// Maximum glyph atlas raster size in hundredths of a pixel (`256.00 px`).
pub const MAX_GLYPH_ATLAS_PX_X100: u32 = 25_600;
/// Minimum readable glyph raster size in hundredths of a pixel (`6.00 px`).
pub const MIN_GLYPH_ATLAS_PX_X100: u32 = 600;

/// WCAG 2.1 AA minimum contrast ratio x100 for normal body text (`4.50:1`).
pub const WCAG_AA_NORMAL_X100: u32 = 450;
/// WCAG 2.1 AA minimum contrast ratio x100 for large/heading text (`3.00:1`).
pub const WCAG_AA_LARGE_X100: u32 = 300;
/// WCAG 2.1 AAA minimum contrast ratio x100 for normal text (`7.00:1`).
pub const WCAG_AAA_NORMAL_X100: u32 = 700;
/// WCAG 2.1 AAA minimum contrast ratio x100 for large text (`4.50:1`).
pub const WCAG_AAA_LARGE_X100: u32 = 450;

const ROLE_COUNT: usize = 4;
const MONITOR_RECORD_BYTES: usize = 41;

// Exact IEC 61966-2-1 sRGB [0..255] -> linear light luminance [0..1_000_000] LUT.
#[rustfmt::skip]
const SRGB_TO_LINEAR_E6: [u32; 256] = [
          0,     304,     607,     911,    1214,    1518,    1821,    2125,
       2428,    2732,    3035,    3347,    3677,    4025,    4391,    4777,
       5182,    5605,    6049,    6512,    6995,    7499,    8023,    8568,
       9134,    9721,   10330,   10960,   11612,   12286,   12983,   13702,
      14444,   15209,   15996,   16807,   17642,   18500,   19382,   20289,
      21219,   22174,   23153,   24158,   25187,   26241,   27321,   28426,
      29557,   30713,   31896,   33105,   34340,   35601,   36889,   38204,
      39546,   40915,   42311,   43735,   45186,   46665,   48172,   49707,
      51269,   52861,   54480,   56128,   57805,   59511,   61246,   63010,
      64803,   66626,   68478,   70360,   72272,   74214,   76185,   78187,
      80220,   82283,   84376,   86500,   88656,   90842,   93059,   95307,
      97587,   99899,  102242,  104616,  107023,  109462,  111932,  114435,
     116971,  119538,  122139,  124772,  127438,  130136,  132868,  135633,
     138432,  141263,  144128,  147027,  149960,  152926,  155926,  158961,
     162029,  165132,  168269,  171441,  174647,  177888,  181164,  184475,
     187821,  191202,  194618,  198069,  201556,  205079,  208637,  212231,
     215861,  219526,  223228,  226966,  230740,  234551,  238398,  242281,
     246201,  250158,  254152,  258183,  262251,  266356,  270498,  274677,
     278894,  283149,  287441,  291771,  296138,  300544,  304987,  309469,
     313989,  318547,  323143,  327778,  332452,  337164,  341914,  346704,
     351533,  356400,  361307,  366253,  371238,  376262,  381326,  386429,
     391572,  396755,  401978,  407240,  412543,  417885,  423268,  428690,
     434154,  439657,  445201,  450786,  456411,  462077,  467784,  473531,
     479320,  485150,  491021,  496933,  502886,  508881,  514918,  520996,
     527115,  533276,  539479,  545724,  552011,  558340,  564712,  571125,
     577580,  584078,  590619,  597202,  603827,  610496,  617207,  623960,
     630757,  637597,  644480,  651406,  658375,  665387,  672443,  679542,
     686685,  693872,  701102,  708376,  715694,  723055,  730461,  737910,
     745404,  752942,  760525,  768151,  775822,  783538,  791298,  799103,
     806952,  814847,  822786,  830770,  838799,  846873,  854993,  863157,
     871367,  879622,  887923,  896269,  904661,  913099,  921582,  930111,
     938686,  947307,  955973,  964686,  973445,  982251,  991102, 1000000,
];

/// Unicode writing system / symbol bucket used for deterministic zero-allocation fallback selection.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum ScriptClass {
    /// Basic Latin, Latin-1 Supplement letters, and European Latin extensions.
    Latin = 0,
    /// Cyrillic script including Russian, Ukrainian (`Є/І/Ї/Ґ`), and extended blocks.
    Cyrillic = 1,
    /// Greek and Coptic blocks.
    Greek = 2,
    /// Hanzi, Kanji, Kana, Bopomofo, and Hangul syllables.
    CjkUnified = 3,
    /// Arabic and Hebrew RTL scripts.
    ArabicHebrew = 4,
    /// Pictographic emoji and UI dingbat codepoints.
    Emoji = 5,
    /// Mathematical operators, arrows, and currency/technical symbols.
    MathSymbols = 6,
    /// Terminal box-drawing and block-element glyphs (`U+2500..=U+259F`).
    BoxDrawing = 7,
}

impl ScriptClass {
    /// Lowercase JSON identifier.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Latin => "latin",
            Self::Cyrillic => "cyrillic",
            Self::Greek => "greek",
            Self::CjkUnified => "cjk_unified",
            Self::ArabicHebrew => "arabic_hebrew",
            Self::Emoji => "emoji",
            Self::MathSymbols => "math_symbols",
            Self::BoxDrawing => "box_drawing",
        }
    }

    /// Single-bit representation inside [`ScriptMask`].
    pub const fn bit(self) -> u16 {
        1u16 << (self as u8)
    }
}

/// Bitmask summarizing which [`ScriptClass`] buckets a font face supports cleanly.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct ScriptMask(pub u16);

impl ScriptMask {
    /// Empty script coverage bitmask.
    pub const EMPTY: Self = Self(0);
    /// Latin-only coverage.
    pub const LATIN: Self = Self(ScriptClass::Latin.bit());
    /// Latin + Cyrillic (covers English, Russian, Ukrainian, etc.).
    pub const LATIN_CYRILLIC: Self = Self(ScriptClass::Latin.bit() | ScriptClass::Cyrillic.bit());
    /// Coverage across all eight built-in script buckets.
    pub const ALL: Self = Self(0x00FF);

    /// Returns a combined mask containing every script in `scripts`.
    pub const fn from_scripts(scripts: &[ScriptClass]) -> Self {
        let mut mask = 0u16;
        let mut i = 0usize;
        while i < scripts.len() {
            mask |= scripts[i].bit();
            i += 1;
        }
        Self(mask & 0x00FF)
    }

    /// Returns `true` when `script` is present in this mask.
    pub const fn contains(self, script: ScriptClass) -> bool {
        (self.0 & script.bit()) != 0
    }

    /// Returns the union of two script masks.
    pub const fn union(self, other: Self) -> Self {
        Self((self.0 | other.0) & 0x00FF)
    }
}

/// Classifies any Unicode scalar value into its fallback [`ScriptClass`] in `O(1)` time.
pub const fn classify_codepoint(ch: char) -> ScriptClass {
    let cp = ch as u32;
    if cp < 0x80 {
        return ScriptClass::Latin;
    }
    match cp {
        0x0370..=0x03FF | 0x1F00..=0x1FFF => ScriptClass::Greek,
        0x0400..=0x052F | 0x2DE0..=0x2DFF | 0xA640..=0xA69F => ScriptClass::Cyrillic,
        0x0590..=0x08FF | 0xFB1D..=0xFDFF | 0xFE70..=0xFEFF => ScriptClass::ArabicHebrew,
        0x2500..=0x259F => ScriptClass::BoxDrawing,
        0x00D7 | 0x00F7 | 0x2030..=0x20CF | 0x2190..=0x22FF | 0x27C0..=0x27EF | 0x2900..=0x2BFF => {
            ScriptClass::MathSymbols
        }
        0x2300..=0x23FF | 0x2600..=0x27BF | 0xFE0E..=0xFE0F | 0x1F000..=0x1FAFF => {
            ScriptClass::Emoji
        }
        0x2E80..=0x31FF
        | 0x3400..=0x4DBF
        | 0x4E00..=0x9FFF
        | 0xAC00..=0xD7AF
        | 0xF900..=0xFAFF
        | 0x20000..=0x2FA1F => ScriptClass::CjkUnified,
        _ => ScriptClass::Latin,
    }
}

/// Semantic UI / document font slot requested by callers.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum FontRole {
    /// Primary proportional UI sans-serif font.
    UiSans = 0,
    /// Fixed-width terminal and source-code monospace font.
    CodeMono = 1,
    /// Long-form reading serif font.
    ReadingSerif = 2,
    /// Large display/heading lockscreen and clock font.
    SystemDisplay = 3,
}

impl FontRole {
    /// All four semantic font roles in canonical order.
    pub const ALL: [Self; ROLE_COUNT] = [
        Self::UiSans,
        Self::CodeMono,
        Self::ReadingSerif,
        Self::SystemDisplay,
    ];

    /// Lowercase JSON label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::UiSans => "ui_sans",
            Self::CodeMono => "code_mono",
            Self::ReadingSerif => "reading_serif",
            Self::SystemDisplay => "system_display",
        }
    }

    /// Fixed array slot (`0..4`).
    pub const fn index(self) -> usize {
        self as usize
    }
}

/// Fixed-capacity ASCII font family name (`Copy`, zero heap allocation).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FontFamilyName {
    bytes: [u8; MAX_FAMILY_NAME_LEN],
    len: u8,
}

impl Default for FontFamilyName {
    fn default() -> Self {
        Self::new("cran-ui-sans")
    }
}

impl FontFamilyName {
    /// Truncating `const` constructor storing sanitized printable ASCII bytes.
    pub const fn new(raw: &str) -> Self {
        let mut bytes = [0u8; MAX_FAMILY_NAME_LEN];
        let src = raw.as_bytes();
        let max = if src.len() < MAX_FAMILY_NAME_LEN {
            src.len()
        } else {
            MAX_FAMILY_NAME_LEN
        };
        let mut len = 0usize;
        while len < max {
            let b = src[len];
            bytes[len] = if b >= 0x20 && b < 0x7F { b } else { b'-' };
            len += 1;
        }
        Self {
            bytes,
            len: len as u8,
        }
    }

    /// Parses and validates a non-empty ASCII font family name (`1..=32` printable ASCII bytes).
    pub fn parse(raw: &str) -> Result<Self, &'static str> {
        let trimmed = raw.trim();
        let src = trimmed.as_bytes();
        if src.is_empty() || src.len() > MAX_FAMILY_NAME_LEN {
            return Err("font family name must be 1..=32 ASCII bytes");
        }
        let mut bytes = [0u8; MAX_FAMILY_NAME_LEN];
        for (idx, &b) in src.iter().enumerate() {
            if !(0x20..0x7F).contains(&b) {
                return Err("font family name must contain printable ASCII");
            }
            bytes[idx] = b;
        }
        Ok(Self {
            bytes,
            len: src.len() as u8,
        })
    }

    /// Returns the family name as `&str`.
    pub fn as_str(&self) -> &str {
        core::str::from_utf8(&self.bytes[..self.len as usize]).unwrap_or("")
    }

    /// ASCII case-insensitive comparison against another family name.
    pub fn eq_ignore_ascii_case(&self, other: &Self) -> bool {
        self.len == other.len
            && self.bytes[..self.len as usize]
                .eq_ignore_ascii_case(&other.bytes[..other.len as usize])
    }
}

/// Unique registered font face identifier inside [`FallbackResolver`].
#[derive(Clone, Copy, Debug, PartialEq, Eq, PartialOrd, Ord, Hash)]
pub struct FontFaceId(pub u16);

/// Metadata for one registered font face participating in fallback lookup.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FontFaceMeta {
    /// Unique face id.
    pub id: FontFaceId,
    /// Human-readable font family name.
    pub family: FontFamilyName,
    /// Semantic role served natively by this face.
    pub role: FontRole,
    /// Selection priority (higher wins within the same tier).
    pub priority: u16,
    /// Primary Unicode script blocks natively covered by this face.
    pub script_mask: ScriptMask,
    /// Secondary fallback script blocks supported via this face's glyph set.
    pub fallback_mask: ScriptMask,
    /// Whether this face supplies bold or synthetic heavy weight safely.
    pub supports_bold: bool,
    /// Whether this face renders color emoji glyphs.
    pub is_color_emoji: bool,
    /// Explicit catch-all / system fallback designation when primary & cross-role faces miss.
    pub is_system_fallback: bool,
    /// Whether this face is currently enabled for resolution.
    pub enabled: bool,
}

impl FontFaceMeta {
    /// Convenience constructor for an enabled face with `script_mask` primary coverage.
    pub const fn new(
        id: FontFaceId,
        family: FontFamilyName,
        role: FontRole,
        priority: u16,
        script_mask: ScriptMask,
    ) -> Self {
        Self {
            id,
            family,
            role,
            priority,
            script_mask,
            fallback_mask: ScriptMask::EMPTY,
            supports_bold: true,
            is_color_emoji: false,
            is_system_fallback: false,
            enabled: true,
        }
    }

    const fn covers_script(self, script: ScriptClass) -> bool {
        self.script_mask.contains(script) || self.fallback_mask.contains(script)
    }
}

/// Tier at which [`FallbackResolver::resolve_codepoint_face`] satisfied a codepoint query.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ResolutionTier {
    /// Satisfied directly by a face matching the requested [`FontRole`] and script.
    PrimaryRole,
    /// Primary role lacked script coverage; satisfied by a non-system secondary/cross-role face.
    FallbackChain,
    /// Satisfied by an explicit [`FontFaceMeta::is_system_fallback`] catch-all face.
    SystemFallback,
    /// No enabled face declared coverage for this script (missing-glyph tofu recorded).
    MissingTofu,
}

impl ResolutionTier {
    /// Lowercase JSON identifier.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::PrimaryRole => "primary_role",
            Self::FallbackChain => "fallback_chain",
            Self::SystemFallback => "system_fallback",
            Self::MissingTofu => "missing_tofu",
        }
    }
}

/// Zero-allocation result emitted by [`FallbackResolver::resolve_codepoint_face`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct FontResolution {
    /// Classified script of the queried codepoint.
    pub script: ScriptClass,
    /// Original role requested by caller.
    pub requested_role: FontRole,
    /// Resolved font face id (`None` only if no matching face nor fallback exists).
    pub face_id: Option<FontFaceId>,
    /// Resolved family name (empty if `face_id` is `None`).
    pub family: FontFamilyName,
    /// Resolution tier (`PrimaryRole`, `FallbackChain`, `SystemFallback`, or `MissingTofu`).
    pub tier: ResolutionTier,
    /// `true` whenever fallback beyond the primary requested role was required.
    pub used_fallback: bool,
    /// `true` when resolved face renders color emoji glyphs.
    pub is_color_emoji: bool,
    /// `true` when no registered face covered `script` (missing glyph tofu).
    pub is_tofu: bool,
}

const SCRIPT_BUCKET_COUNT: usize = 8;
const RESOLVE_CACHE_LEN: usize = ROLE_COUNT * SCRIPT_BUCKET_COUNT;

const CACHE_EMPTY: u8 = 0;
const CACHE_PRIMARY: u8 = 1;
const CACHE_FALLBACK: u8 = 2;
const CACHE_SYSTEM: u8 = 3;
const CACHE_MISSING: u8 = 4;

#[derive(Clone, Copy, Debug)]
struct CachedResolution {
    tag: u8,
    slot: u8,
}

const EMPTY_CACHED_RESOLUTION: CachedResolution = CachedResolution {
    tag: CACHE_EMPTY,
    slot: 0,
};

/// Deterministic, fixed-capacity multi-script font fallback engine (`0` hot-path allocations).
#[derive(Clone, Copy, Debug)]
pub struct FallbackResolver {
    faces: [FontFaceMeta; MAX_FONT_FACES],
    used: [bool; MAX_FONT_FACES],
    active_len: usize,
    preferred_families: [FontFamilyName; ROLE_COUNT],
    cache: [CachedResolution; RESOLVE_CACHE_LEN],
    resolutions_total: u64,
    fallback_resolutions: u64,
    system_fallback_resolutions: u64,
    tofu_events: u64,
    last_missing_codepoint: Option<u32>,
}

impl Default for FallbackResolver {
    fn default() -> Self {
        Self::cranos_default()
    }
}

impl FallbackResolver {
    /// Creates an empty font fallback resolver with zero faces (useful for minimal custom tests).
    pub const fn empty() -> Self {
        let placeholder = FontFaceMeta::new(
            FontFaceId(0),
            FontFamilyName::new(""),
            FontRole::UiSans,
            0,
            ScriptMask::EMPTY,
        );
        Self {
            faces: [placeholder; MAX_FONT_FACES],
            used: [false; MAX_FONT_FACES],
            active_len: 0,
            preferred_families: default_role_families(),
            cache: [EMPTY_CACHED_RESOLUTION; RESOLVE_CACHE_LEN],
            resolutions_total: 0,
            fallback_resolutions: 0,
            system_fallback_resolutions: 0,
            tofu_events: 0,
            last_missing_codepoint: None,
        }
    }

    /// Creates CranOS's default multi-script font stack covering Latin, Cyrillic (including
    /// Ukrainian), Greek, CJK, Arabic/Hebrew, Emoji, Math, and terminal Box Drawing without tofu.
    pub const fn cranos_default() -> Self {
        let mut r = Self::empty();
        let ui_scripts = ScriptMask::from_scripts(&[
            ScriptClass::Latin,
            ScriptClass::Cyrillic,
            ScriptClass::Greek,
            ScriptClass::MathSymbols,
        ]);
        let mono_scripts = ScriptMask::from_scripts(&[
            ScriptClass::Latin,
            ScriptClass::Cyrillic,
            ScriptClass::BoxDrawing,
            ScriptClass::MathSymbols,
        ]);
        let serif_scripts = ScriptMask::from_scripts(&[
            ScriptClass::Latin,
            ScriptClass::Cyrillic,
            ScriptClass::Greek,
        ]);

        let mut cjk = FontFaceMeta::new(
            FontFaceId(5),
            FontFamilyName::new("cran-cjk"),
            FontRole::UiSans,
            80,
            ScriptMask::EMPTY,
        );
        cjk.fallback_mask = ScriptMask::from_scripts(&[ScriptClass::CjkUnified]);

        let mut rtl = FontFaceMeta::new(
            FontFaceId(6),
            FontFamilyName::new("cran-arabic-hebrew"),
            FontRole::UiSans,
            80,
            ScriptMask::EMPTY,
        );
        rtl.fallback_mask = ScriptMask::from_scripts(&[ScriptClass::ArabicHebrew]);

        let mut emoji = FontFaceMeta::new(
            FontFaceId(7),
            FontFamilyName::new("cran-emoji"),
            FontRole::UiSans,
            90,
            ScriptMask::EMPTY,
        );
        emoji.fallback_mask = ScriptMask::from_scripts(&[ScriptClass::Emoji]);
        emoji.is_color_emoji = true;
        emoji.supports_bold = false;

        let mut sys_fb = FontFaceMeta::new(
            FontFaceId(8),
            FontFamilyName::new("cran-system-fallback"),
            FontRole::SystemDisplay,
            10,
            ScriptMask::EMPTY,
        );
        sys_fb.fallback_mask = ScriptMask::ALL;
        sys_fb.is_system_fallback = true;

        r.used[0] = true;
        r.faces[0] = FontFaceMeta::new(
            FontFaceId(1),
            FontFamilyName::new("cran-ui-sans"),
            FontRole::UiSans,
            120,
            ui_scripts,
        );
        r.used[1] = true;
        r.faces[1] = FontFaceMeta::new(
            FontFaceId(2),
            FontFamilyName::new("cran-mono"),
            FontRole::CodeMono,
            120,
            mono_scripts,
        );
        r.used[2] = true;
        r.faces[2] = FontFaceMeta::new(
            FontFaceId(3),
            FontFamilyName::new("cran-serif"),
            FontRole::ReadingSerif,
            120,
            serif_scripts,
        );
        r.used[3] = true;
        r.faces[3] = FontFaceMeta::new(
            FontFaceId(4),
            FontFamilyName::new("cran-display"),
            FontRole::SystemDisplay,
            120,
            ui_scripts,
        );
        r.used[4] = true;
        r.faces[4] = cjk;
        r.used[5] = true;
        r.faces[5] = rtl;
        r.used[6] = true;
        r.faces[6] = emoji;
        r.used[7] = true;
        r.faces[7] = sys_fb;
        r.active_len = 8;
        r
    }

    fn invalidate_cache(&mut self) {
        self.cache = [EMPTY_CACHED_RESOLUTION; RESOLVE_CACHE_LEN];
    }

    /// Registers or replaces a font face by [`FontFaceMeta::id`].
    pub fn register_face(&mut self, face: FontFaceMeta) -> Result<(), &'static str> {
        if face.family.as_str().is_empty() {
            return Err("font face family name must not be empty");
        }
        for idx in 0..self.active_len {
            if self.used[idx] && self.faces[idx].id == face.id {
                self.faces[idx] = face;
                self.invalidate_cache();
                return Ok(());
            }
        }
        for idx in 0..MAX_FONT_FACES {
            if !self.used[idx] {
                self.used[idx] = true;
                self.faces[idx] = face;
                if idx + 1 > self.active_len {
                    self.active_len = idx + 1;
                }
                self.invalidate_cache();
                return Ok(());
            }
        }
        Err("font face registry full")
    }

    /// Sets or updates the preferred family name associated with `role`.
    pub fn set_role_preference(&mut self, role: FontRole, family: FontFamilyName) {
        self.preferred_families[role.index()] = family;
        let base = role.index() * SCRIPT_BUCKET_COUNT;
        self.cache[base..base + SCRIPT_BUCKET_COUNT].fill(EMPTY_CACHED_RESOLUTION);
    }

    /// Returns the preferred family name for `role`.
    pub const fn role_preference(&self, role: FontRole) -> FontFamilyName {
        self.preferred_families[role.index()]
    }

    /// Resolves `ch` for `role` strictly in fixed memory with zero heap allocations.
    pub fn resolve_codepoint_face(&mut self, role: FontRole, ch: char) -> FontResolution {
        self.resolutions_total += 1;
        let script = classify_codepoint(ch);
        let cache_key = role.index() * SCRIPT_BUCKET_COUNT + (script as usize);
        let cached = self.cache[cache_key];
        if cached.tag != CACHE_EMPTY {
            return self.build_cached_resolution(role, script, cached, ch);
        }
        self.resolve_codepoint_uncached(role, script, cache_key, ch)
    }

    #[inline]
    fn build_cached_resolution(
        &mut self,
        role: FontRole,
        script: ScriptClass,
        cached: CachedResolution,
        ch: char,
    ) -> FontResolution {
        match cached.tag {
            CACHE_PRIMARY => {
                let f = self.faces[cached.slot as usize];
                FontResolution {
                    script,
                    requested_role: role,
                    face_id: Some(f.id),
                    family: f.family,
                    tier: ResolutionTier::PrimaryRole,
                    used_fallback: false,
                    is_color_emoji: f.is_color_emoji,
                    is_tofu: false,
                }
            }
            CACHE_FALLBACK => {
                self.fallback_resolutions += 1;
                let f = self.faces[cached.slot as usize];
                FontResolution {
                    script,
                    requested_role: role,
                    face_id: Some(f.id),
                    family: f.family,
                    tier: ResolutionTier::FallbackChain,
                    used_fallback: true,
                    is_color_emoji: f.is_color_emoji,
                    is_tofu: false,
                }
            }
            CACHE_SYSTEM => {
                self.fallback_resolutions += 1;
                self.system_fallback_resolutions += 1;
                let f = self.faces[cached.slot as usize];
                FontResolution {
                    script,
                    requested_role: role,
                    face_id: Some(f.id),
                    family: f.family,
                    tier: ResolutionTier::SystemFallback,
                    used_fallback: true,
                    is_color_emoji: f.is_color_emoji,
                    is_tofu: false,
                }
            }
            _ => {
                self.tofu_events += 1;
                self.last_missing_codepoint = Some(ch as u32);
                FontResolution {
                    script,
                    requested_role: role,
                    face_id: None,
                    family: FontFamilyName::new(""),
                    tier: ResolutionTier::MissingTofu,
                    used_fallback: true,
                    is_color_emoji: false,
                    is_tofu: true,
                }
            }
        }
    }

    fn resolve_codepoint_uncached(
        &mut self,
        role: FontRole,
        script: ScriptClass,
        cache_key: usize,
        ch: char,
    ) -> FontResolution {
        let pref = &self.preferred_families[role.index()];
        let mut best_primary: Option<(usize, FontFaceMeta, bool)> = None;
        let mut best_fallback: Option<(usize, FontFaceMeta)> = None;
        let mut best_sys: Option<(usize, FontFaceMeta)> = None;

        for idx in 0..self.active_len {
            if !self.used[idx] {
                continue;
            }
            let f = self.faces[idx];
            if !f.enabled {
                continue;
            }
            if f.is_system_fallback {
                if best_primary.is_none() && best_fallback.is_none() && f.covers_script(script) {
                    let better = match best_sys {
                        None => true,
                        Some((_, cur)) => {
                            f.priority > cur.priority
                                || (f.priority == cur.priority && f.id.0 < cur.id.0)
                        }
                    };
                    if better {
                        best_sys = Some((idx, f));
                    }
                }
                continue;
            }

            if f.role == role && f.script_mask.contains(script) {
                let is_pref = f.family.eq_ignore_ascii_case(pref);
                let better = match best_primary {
                    None => true,
                    Some((_, cur, cur_pref)) => {
                        (is_pref && !cur_pref)
                            || (is_pref == cur_pref
                                && (f.priority > cur.priority
                                    || (f.priority == cur.priority && f.id.0 < cur.id.0)))
                    }
                };
                if better {
                    best_primary = Some((idx, f, is_pref));
                }
            }

            if best_primary.is_none() && f.covers_script(script) {
                let better = match best_fallback {
                    None => true,
                    Some((_, cur)) => {
                        f.priority > cur.priority
                            || (f.priority == cur.priority && f.id.0 < cur.id.0)
                    }
                };
                if better {
                    best_fallback = Some((idx, f));
                }
            }
        }

        let entry = if let Some((slot, _, _)) = best_primary {
            CachedResolution {
                tag: CACHE_PRIMARY,
                slot: slot as u8,
            }
        } else if let Some((slot, _)) = best_fallback {
            CachedResolution {
                tag: CACHE_FALLBACK,
                slot: slot as u8,
            }
        } else if let Some((slot, _)) = best_sys {
            CachedResolution {
                tag: CACHE_SYSTEM,
                slot: slot as u8,
            }
        } else {
            CachedResolution {
                tag: CACHE_MISSING,
                slot: 0,
            }
        };
        self.cache[cache_key] = entry;
        self.build_cached_resolution(role, script, entry, ch)
    }

    /// Count of registered active or disabled faces.
    pub fn face_count(&self) -> usize {
        self.used[..self.active_len].iter().filter(|&&u| u).count()
    }

    /// Total glyph fallback queries processed.
    pub const fn resolutions_total(&self) -> u64 {
        self.resolutions_total
    }

    /// Queries satisfied via secondary or system fallback beyond primary role.
    pub const fn fallback_resolutions(&self) -> u64 {
        self.fallback_resolutions
    }

    /// Queries satisfied via explicit `SystemFallback` catch-all faces.
    pub const fn system_fallback_resolutions(&self) -> u64 {
        self.system_fallback_resolutions
    }

    /// Missing-glyph tofu occurrences observed.
    pub const fn tofu_events(&self) -> u64 {
        self.tofu_events
    }

    /// Most recent uncovered Unicode codepoint recorded alongside a tofu event.
    pub const fn last_missing_codepoint(&self) -> Option<u32> {
        self.last_missing_codepoint
    }
}

/// Physical LCD subpixel stripe arrangement or grayscale coverage AA.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum SubpixelLayout {
    /// Horizontal red-green-blue subpixel stripes (common desktop & laptop panels).
    #[default]
    RgbHorizontal = 0,
    /// Horizontal blue-green-red subpixel stripes.
    BgrHorizontal = 1,
    /// Vertical red-green-blue stripes.
    RgbVertical = 2,
    /// Vertical blue-green-red stripes.
    BgrVertical = 3,
    /// Crisp grayscale coverage AA without RGB chromatic fringing.
    GrayscaleOnly = 4,
}

impl SubpixelLayout {
    /// Lowercase JSON label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::RgbHorizontal => "rgb_h",
            Self::BgrHorizontal => "bgr_h",
            Self::RgbVertical => "rgb_v",
            Self::BgrVertical => "bgr_v",
            Self::GrayscaleOnly => "grayscale",
        }
    }

    const fn from_u8(raw: u8) -> Result<Self, &'static str> {
        match raw {
            0 => Ok(Self::RgbHorizontal),
            1 => Ok(Self::BgrHorizontal),
            2 => Ok(Self::RgbVertical),
            3 => Ok(Self::BgrVertical),
            4 => Ok(Self::GrayscaleOnly),
            _ => Err("invalid SubpixelLayout tag"),
        }
    }
}

/// Panel physical rotation state used when picking subpixel vs grayscale AA.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum MonitorOrientation {
    /// Unrotated landscape panel (`0 deg`).
    #[default]
    Normal0 = 0,
    /// Clockwise 90-degree pivot.
    Rotate90 = 1,
    /// Inverted 180-degree mount.
    Rotate180 = 2,
    /// Counter-clockwise 270-degree pivot.
    Rotate270 = 3,
}

impl MonitorOrientation {
    /// Lowercase JSON identifier.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Normal0 => "normal",
            Self::Rotate90 => "rotate_90",
            Self::Rotate180 => "rotate_180",
            Self::Rotate270 => "rotate_270",
        }
    }

    const fn from_u8(raw: u8) -> Result<Self, &'static str> {
        match raw {
            0 => Ok(Self::Normal0),
            1 => Ok(Self::Rotate90),
            2 => Ok(Self::Rotate180),
            3 => Ok(Self::Rotate270),
            _ => Err("invalid MonitorOrientation tag"),
        }
    }
}

/// Display device category influencing automatic AA & hinting mode.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
#[repr(u8)]
pub enum DisplayKind {
    /// External desktop LCD/OLED monitor.
    #[default]
    DesktopMonitor = 0,
    /// Integrated laptop panel.
    LaptopPanel = 1,
    /// Head-mounted VR optics (distorted warp makes subpixel fringing visible -> grayscale).
    VrHeadset = 2,
    /// Monochrome / E-Ink / grayscale surface.
    GrayscaleDisplay = 3,
}

impl DisplayKind {
    /// Lowercase JSON identifier.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::DesktopMonitor => "desktop",
            Self::LaptopPanel => "laptop_panel",
            Self::VrHeadset => "vr_headset",
            Self::GrayscaleDisplay => "grayscale_display",
        }
    }

    const fn from_u8(raw: u8) -> Result<Self, &'static str> {
        match raw {
            0 => Ok(Self::DesktopMonitor),
            1 => Ok(Self::LaptopPanel),
            2 => Ok(Self::VrHeadset),
            3 => Ok(Self::GrayscaleDisplay),
            _ => Err("invalid DisplayKind tag"),
        }
    }
}

/// Hinting strategy matched to pixel density and subpixel geometry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum HintingMode {
    /// Crisp subpixel grid alignment for low/1x desktop panels.
    SubpixelGridFit,
    /// Gentle vertical auto-hinting preserving glyph shapes cleanly on HiDPI/rotated displays.
    LightVertical,
}

impl HintingMode {
    /// Lowercase JSON label.
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::SubpixelGridFit => "subpixel_grid_fit",
            Self::LightVertical => "light_vertical",
        }
    }
}

/// Fixed-capacity ASCII monitor connector identifier (`eDP-1`, `HDMI-A-1`, `DP-1`, etc.).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ConnectorName {
    bytes: [u8; MAX_CONNECTOR_NAME_LEN],
    len: u8,
}

impl Default for ConnectorName {
    fn default() -> Self {
        Self::new("eDP-1")
    }
}

impl ConnectorName {
    /// Truncating `const` constructor from printable ASCII.
    pub const fn new(raw: &str) -> Self {
        let mut bytes = [0u8; MAX_CONNECTOR_NAME_LEN];
        let src = raw.as_bytes();
        let max = if src.len() < MAX_CONNECTOR_NAME_LEN {
            src.len()
        } else {
            MAX_CONNECTOR_NAME_LEN
        };
        let mut len = 0usize;
        while len < max {
            let b = src[len];
            bytes[len] = if b > 0x20 && b < 0x7F { b } else { b'-' };
            len += 1;
        }
        Self {
            bytes,
            len: len as u8,
        }
    }

    /// Parses and validates a non-empty connector name (`1..=32` printable non-space ASCII bytes).
    pub fn parse(raw: &str) -> Result<Self, &'static str> {
        let trimmed = raw.trim();
        let src = trimmed.as_bytes();
        if src.is_empty() || src.len() > MAX_CONNECTOR_NAME_LEN {
            return Err("connector name must be 1..=32 ASCII bytes");
        }
        let mut bytes = [0u8; MAX_CONNECTOR_NAME_LEN];
        for (idx, &b) in src.iter().enumerate() {
            if !(0x21..0x7F).contains(&b) {
                return Err("connector name must contain printable non-space ASCII");
            }
            bytes[idx] = b;
        }
        Ok(Self {
            bytes,
            len: src.len() as u8,
        })
    }

    /// Returns connector label slice.
    pub fn as_str(&self) -> &str {
        core::str::from_utf8(&self.bytes[..self.len as usize]).unwrap_or("")
    }
}

/// Per-monitor DPI scaling and subpixel rendering descriptor.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct MonitorTextProfile {
    /// Connector identifier (e.g. `eDP-1`, `HDMI-A-1`).
    pub connector: ConnectorName,
    /// Per-monitor HiDPI scale percentage (`100..=300`).
    pub scale_pct: u16,
    /// Physical panel stripe layout (`RgbHorizontal`, etc.).
    pub physical_subpixel: SubpixelLayout,
    /// Optional owner override ignoring automatic rotated/HiDPI grayscale promotion.
    pub override_subpixel: Option<SubpixelLayout>,
    /// Current physical panel orientation.
    pub orientation: MonitorOrientation,
    /// Display hardware class.
    pub display_kind: DisplayKind,
    /// Nominal physical panel DPI (`72..=600`).
    pub native_dpi: u16,
}

impl Default for MonitorTextProfile {
    fn default() -> Self {
        Self {
            connector: ConnectorName::new("eDP-1"),
            scale_pct: 100,
            physical_subpixel: SubpixelLayout::RgbHorizontal,
            override_subpixel: None,
            orientation: MonitorOrientation::Normal0,
            display_kind: DisplayKind::LaptopPanel,
            native_dpi: 141,
        }
    }
}

impl MonitorTextProfile {
    /// Returns a copy clamped within safe hardware bounds.
    pub const fn sanitized(self) -> Self {
        Self {
            connector: self.connector,
            scale_pct: clamp_u16(self.scale_pct, MIN_MONITOR_SCALE_PCT, MAX_MONITOR_SCALE_PCT),
            physical_subpixel: self.physical_subpixel,
            override_subpixel: self.override_subpixel,
            orientation: self.orientation,
            display_kind: self.display_kind,
            native_dpi: clamp_u16(self.native_dpi, 72, 600),
        }
    }

    /// Resolves effective antialiasing geometry: auto-selects `GrayscaleOnly` on rotated panels,
    /// VR headsets, grayscale displays, or HiDPI scales (`>= 200%`) unless explicitly overridden.
    pub const fn effective_subpixel(self) -> SubpixelLayout {
        if let Some(forced) = self.override_subpixel {
            return forced;
        }
        let scale = clamp_u16(self.scale_pct, MIN_MONITOR_SCALE_PCT, MAX_MONITOR_SCALE_PCT);
        if scale >= HIDPI_GRAYSCALE_THRESHOLD_PCT
            || !matches!(self.orientation, MonitorOrientation::Normal0)
            || matches!(
                self.display_kind,
                DisplayKind::VrHeadset | DisplayKind::GrayscaleDisplay
            )
        {
            SubpixelLayout::GrayscaleOnly
        } else {
            self.physical_subpixel
        }
    }
}

/// Global accessibility visual, contrast, spacing, and motion preferences.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct AccessibilityProfile {
    /// Global UI/text scale percentage (`75..=250`, default `100`).
    pub text_scale_pct: u16,
    /// Enforce WCAG AAA (`>= 7.0:1`) foreground contrast and thick focus indicators.
    pub high_contrast: bool,
    /// Disable spring/parallax UI transitions cleanly.
    pub reduce_motion: bool,
    /// Replace translucent Liquid Glass panels with solid high-legibility tinted fills.
    pub reduce_transparency: bool,
    /// Boost base UI text stroke weight and stem darkening.
    pub bold_ui_text: bool,
    /// Extra tracking between characters in thousandths of an em (`0..=250`).
    pub letter_spacing_milli_em: u16,
    /// Keyboard focus outline thickness in logical pixels (`1..=8`).
    pub focus_ring_px: u8,
}

impl Default for AccessibilityProfile {
    fn default() -> Self {
        Self {
            text_scale_pct: 100,
            high_contrast: false,
            reduce_motion: false,
            reduce_transparency: false,
            bold_ui_text: false,
            letter_spacing_milli_em: 0,
            focus_ring_px: 2,
        }
    }
}

impl AccessibilityProfile {
    /// Returns a dyslexia-friendly preset raising letter spacing, focus clarity, and calm motion.
    pub const fn dyslexia_friendly() -> Self {
        Self {
            text_scale_pct: 120,
            high_contrast: false,
            reduce_motion: true,
            reduce_transparency: true,
            bold_ui_text: false,
            letter_spacing_milli_em: 80,
            focus_ring_px: 3,
        }
    }

    /// Clamps scaling, letter spacing, and focus ring width into safe bounds.
    pub const fn sanitized(self) -> Self {
        Self {
            text_scale_pct: clamp_u16(self.text_scale_pct, MIN_TEXT_SCALE_PCT, MAX_TEXT_SCALE_PCT),
            high_contrast: self.high_contrast,
            reduce_motion: self.reduce_motion,
            reduce_transparency: self.reduce_transparency,
            bold_ui_text: self.bold_ui_text,
            letter_spacing_milli_em: clamp_u16(self.letter_spacing_milli_em, 0, 250),
            focus_ring_px: clamp_u8(self.focus_ring_px, 1, 8),
        }
    }
}

/// Deterministic rasterization parameters emitted per monitor + accessibility state.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct TextRasterParams {
    /// Final scaled pixel size in hundredths of a pixel, clamped to `[600, 25_600]`.
    pub scaled_px_x100: u32,
    /// Combined monitor x accessibility scale percentage (`scale_pct * text_scale_pct / 100`).
    pub combined_scale_pct: u32,
    /// Effective subpixel or grayscale AA mode.
    pub subpixel: SubpixelLayout,
    /// Grid hinting mode matched to DPI and subpixel selection.
    pub hinting: HintingMode,
    /// Stem darkening enabled for thin small/grayscale glyphs or bold UI mode.
    pub stem_darkening: bool,
    /// Effective synthetic weight boost (`0` normal, `+120` when `bold_ui_text`).
    pub bold_weight_offset: i16,
    /// Character tracking in thousandths of an em (`0..=250`).
    pub letter_spacing_milli_em: u16,
    /// Recommended line-height percentage (`125` standard, `150` when dyslexia spacing active).
    pub line_height_pct: u16,
    /// Effective focus ring width in logical px (boosted to `>= 3` under `high_contrast`).
    pub focus_ring_px: u8,
}

/// Computes exact fixed-point rasterization parameters (`0` allocations).
pub const fn compute_raster_params(
    base_pt: u16,
    monitor: MonitorTextProfile,
    a11y: AccessibilityProfile,
) -> TextRasterParams {
    let pt = clamp_u16(base_pt, 4, 144) as u64;
    let mon = monitor.sanitized();
    let acc = a11y.sanitized();

    let combined = ((mon.scale_pct as u64) * (acc.text_scale_pct as u64)) / 100;
    let raw_px_x100 = (pt * (mon.scale_pct as u64) * (acc.text_scale_pct as u64)) / 100;
    let scaled_px_x100 = if raw_px_x100 < (MIN_GLYPH_ATLAS_PX_X100 as u64) {
        MIN_GLYPH_ATLAS_PX_X100
    } else if raw_px_x100 > (MAX_GLYPH_ATLAS_PX_X100 as u64) {
        MAX_GLYPH_ATLAS_PX_X100
    } else {
        raw_px_x100 as u32
    };

    let subpixel = mon.effective_subpixel();
    let hinting = match subpixel {
        SubpixelLayout::GrayscaleOnly
        | SubpixelLayout::RgbVertical
        | SubpixelLayout::BgrVertical => HintingMode::LightVertical,
        SubpixelLayout::RgbHorizontal | SubpixelLayout::BgrHorizontal => {
            HintingMode::SubpixelGridFit
        }
    };
    let stem_darkening = acc.bold_ui_text
        || matches!(subpixel, SubpixelLayout::GrayscaleOnly)
        || scaled_px_x100 < 1800;
    let line_height_pct = if acc.letter_spacing_milli_em >= 40 {
        150
    } else {
        125
    };
    let focus_ring_px = if acc.high_contrast && acc.focus_ring_px < 3 {
        3
    } else {
        acc.focus_ring_px
    };

    TextRasterParams {
        scaled_px_x100,
        combined_scale_pct: combined as u32,
        subpixel,
        hinting,
        stem_darkening,
        bold_weight_offset: if acc.bold_ui_text { 120 } else { 0 },
        letter_spacing_milli_em: acc.letter_spacing_milli_em,
        line_height_pct,
        focus_ring_px,
    }
}

/// 8-bit sRGB color triple used for deterministic WCAG AA/AAA contrast checking.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SrgbColor {
    /// Red channel (`0..=255`).
    pub r: u8,
    /// Green channel (`0..=255`).
    pub g: u8,
    /// Blue channel (`0..=255`).
    pub b: u8,
}

impl SrgbColor {
    /// Pure black (`#000000`).
    pub const BLACK: Self = Self::new(0, 0, 0);
    /// Pure white (`#FFFFFF`).
    pub const WHITE: Self = Self::new(255, 255, 255);

    /// `const` constructor.
    pub const fn new(r: u8, g: u8, b: u8) -> Self {
        Self { r, g, b }
    }

    /// Relative luminance scaled to `10^10` (`0` = black, `10_000_000_000` = white).
    pub const fn luminance_e10(self) -> u64 {
        let lr = SRGB_TO_LINEAR_E6[self.r as usize] as u64;
        let lg = SRGB_TO_LINEAR_E6[self.g as usize] as u64;
        let lb = SRGB_TO_LINEAR_E6[self.b as usize] as u64;
        2126 * lr + 7152 * lg + 722 * lb
    }
}

/// Exact integer WCAG 2.1 contrast ratio multiplied by `100` (e.g. `450` = `4.50:1`, `2100` = `21.00:1`).
pub const fn contrast_ratio_x100(fg: SrgbColor, bg: SrgbColor) -> u32 {
    let l1 = fg.luminance_e10();
    let l2 = bg.luminance_e10();
    let (hi, lo) = if l1 >= l2 { (l1, l2) } else { (l2, l1) };
    let offset = 500_000_000u64; // 0.05 * 10^10
    let num = (hi + offset) * 100;
    let den = lo + offset;
    ((num + den / 2) / den) as u32
}

/// Outcome of validating foreground/background colors against WCAG AA/AAA rules.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct ContrastCheck {
    /// Measured contrast ratio x100.
    pub ratio_x100: u32,
    /// Satisfies WCAG AA (`>= 4.50:1` normal, `>= 3.00:1` large).
    pub passes_aa: bool,
    /// Satisfies WCAG AAA (`>= 7.00:1` normal, `>= 4.50:1` large).
    pub passes_aaa: bool,
    /// Satisfies active policy (`passes_aaa` when `high_contrast` else `passes_aa`).
    pub passes_policy: bool,
    /// Suggested contrast-safe foreground color (`fg` if already passing, else `#000000` or `#FFFFFF`).
    pub resolved_fg: SrgbColor,
}

/// Checks `(fg, bg)` contrast against WCAG AA / AAA and enforces `>= 7:1` AAA when `high_contrast` is set.
pub const fn evaluate_contrast(
    fg: SrgbColor,
    bg: SrgbColor,
    is_large_text: bool,
    a11y: AccessibilityProfile,
) -> ContrastCheck {
    let ratio_x100 = contrast_ratio_x100(fg, bg);
    let aa_req = if is_large_text {
        WCAG_AA_LARGE_X100
    } else {
        WCAG_AA_NORMAL_X100
    };
    let aaa_req = if is_large_text {
        WCAG_AAA_LARGE_X100
    } else {
        WCAG_AAA_NORMAL_X100
    };
    let passes_aa = ratio_x100 >= aa_req;
    let passes_aaa = ratio_x100 >= aaa_req;
    let passes_policy = if a11y.high_contrast {
        passes_aaa
    } else {
        passes_aa
    };

    let resolved_fg = if !a11y.high_contrast || passes_aaa {
        fg
    } else {
        let r_black = contrast_ratio_x100(SrgbColor::BLACK, bg);
        let r_white = contrast_ratio_x100(SrgbColor::WHITE, bg);
        if r_black >= r_white {
            SrgbColor::BLACK
        } else {
            SrgbColor::WHITE
        }
    };

    ContrastCheck {
        ratio_x100,
        passes_aa,
        passes_aaa,
        passes_policy,
        resolved_fg,
    }
}

/// Derived Liquid Glass vs solid high-legibility surface configuration driven by [`AccessibilityProfile`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct SurfaceVisualPolicy {
    /// Whether translucent backdrop blur / Liquid Glass surfaces are active.
    pub use_translucent_glass: bool,
    /// Blur radius in pixels (`0` when transparency reduced).
    pub backdrop_blur_radius_px: u8,
    /// Background opacity in percent (`100` solid when transparency reduced or high contrast enabled).
    pub background_alpha_pct: u8,
    /// Motion duration multiplier (`0` when `reduce_motion`, else `100`).
    pub animation_duration_scale_pct: u16,
    /// Focus indicator stroke width in logical px.
    pub focus_ring_px: u8,
}

/// Maps accessibility flags cleanly onto Liquid Glass translucency and motion policies.
pub const fn resolve_surface_policy(a11y: AccessibilityProfile) -> SurfaceVisualPolicy {
    let acc = a11y.sanitized();
    let solid = acc.reduce_transparency || acc.high_contrast;
    let focus_ring_px = if acc.high_contrast && acc.focus_ring_px < 3 {
        3
    } else {
        acc.focus_ring_px
    };
    SurfaceVisualPolicy {
        use_translucent_glass: !solid,
        backdrop_blur_radius_px: if solid { 0 } else { 18 },
        background_alpha_pct: if solid { 100 } else { 72 },
        animation_duration_scale_pct: if acc.reduce_motion { 0 } else { 100 },
        focus_ring_px,
    }
}

/// Serializable CRC32-authenticated `CRNTXT01` display text & accessibility configuration.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct DisplayTextPolicyConfig {
    /// Semantic family preferences for `[UiSans, CodeMono, ReadingSerif, SystemDisplay]`.
    pub role_families: [FontFamilyName; ROLE_COUNT],
    /// Accessibility scale, contrast, motion, transparency, and spacing preferences.
    pub accessibility: AccessibilityProfile,
    /// Persisted per-monitor DPI & subpixel overrides (`0..=16`).
    pub monitors: Vec<MonitorTextProfile>,
}

impl Default for DisplayTextPolicyConfig {
    fn default() -> Self {
        Self {
            role_families: default_role_families(),
            accessibility: AccessibilityProfile::default(),
            monitors: Vec::new(),
        }
    }
}

impl DisplayTextPolicyConfig {
    /// Encodes this configuration into caller-owned `out` (`0` heap allocations once sized).
    pub fn encode_into(&self, out: &mut Vec<u8>) -> Result<(), &'static str> {
        encode_parts_into(&self.role_families, self.accessibility, &self.monitors, out)
    }

    /// Encodes this configuration as a CRC32-authenticated `CRNTXT01` binary payload.
    pub fn encode(&self) -> Result<Vec<u8>, &'static str> {
        let mut out = Vec::with_capacity(
            32 + ROLE_COUNT * (1 + MAX_FAMILY_NAME_LEN)
                + self.monitors.len() * MONITOR_RECORD_BYTES,
        );
        self.encode_into(&mut out)?;
        Ok(out)
    }

    /// Decodes a `CRNTXT01` payload into `self`, reusing `self.monitors` capacity when sized.
    pub fn decode_into(&mut self, bytes: &[u8]) -> Result<(), &'static str> {
        let (accessibility, role_families, mon_recs) = decode_config_header_and_roles(bytes)?;
        let mon_count = mon_recs.len() / MONITOR_RECORD_BYTES;
        self.monitors.clear();
        for idx in 0..mon_count {
            let rec = &mon_recs[idx * MONITOR_RECORD_BYTES..(idx + 1) * MONITOR_RECORD_BYTES];
            let profile = parse_monitor_record(rec)?;
            if self
                .monitors
                .iter()
                .any(|m| m.connector == profile.connector)
            {
                return Err("duplicate monitor connector");
            }
            self.monitors.push(profile);
        }
        self.role_families = role_families;
        self.accessibility = accessibility;
        Ok(())
    }

    /// Decodes a `CRNTXT01` payload fail-closed on invalid magic, bounds, tags, padding, or CRC32.
    pub fn decode(bytes: &[u8]) -> Result<Self, &'static str> {
        let mut out = Self::default();
        out.decode_into(bytes)?;
        Ok(out)
    }

    /// Decodes persisted bytes or falls back cleanly to safe defaults alongside the error cause.
    pub fn decode_or_default(bytes: &[u8]) -> (Self, Option<&'static str>) {
        match Self::decode(bytes) {
            Ok(cfg) => (cfg, None),
            Err(err) => (Self::default(), Some(err)),
        }
    }
}

fn encode_parts_into(
    role_families: &[FontFamilyName; ROLE_COUNT],
    accessibility: AccessibilityProfile,
    monitors: &[MonitorTextProfile],
    out: &mut Vec<u8>,
) -> Result<(), &'static str> {
    if monitors.len() > MAX_MONITOR_PROFILES {
        return Err("too many monitor text profiles");
    }
    for fam in role_families {
        if fam.as_str().is_empty() {
            return Err("role family name must not be empty");
        }
    }
    for (idx, m) in monitors.iter().enumerate() {
        if m.connector.as_str().is_empty() {
            return Err("monitor connector name must not be empty");
        }
        if monitors[..idx]
            .iter()
            .any(|prev| prev.connector == m.connector)
        {
            return Err("duplicate monitor connector in config");
        }
    }

    out.clear();
    let acc = accessibility.sanitized();
    let needed =
        16 + ROLE_COUNT * (1 + MAX_FAMILY_NAME_LEN) + 1 + monitors.len() * MONITOR_RECORD_BYTES + 4;
    out.reserve(needed);
    out.extend_from_slice(&DISPLAY_TEXT_MAGIC);
    out.push(DISPLAY_TEXT_VERSION);
    out.push(0);

    out.extend_from_slice(&acc.text_scale_pct.to_le_bytes());
    let a11y_flags = u8::from(acc.high_contrast)
        | (u8::from(acc.reduce_motion) << 1)
        | (u8::from(acc.reduce_transparency) << 2)
        | (u8::from(acc.bold_ui_text) << 3);
    out.push(a11y_flags);
    out.extend_from_slice(&acc.letter_spacing_milli_em.to_le_bytes());
    out.push(acc.focus_ring_px);

    for fam in role_families {
        out.push(fam.len);
        out.extend_from_slice(&fam.bytes);
    }

    out.push(monitors.len() as u8);
    for raw_mon in monitors {
        let m = raw_mon.sanitized();
        out.push(m.connector.len);
        out.extend_from_slice(&m.connector.bytes);
        out.extend_from_slice(&m.scale_pct.to_le_bytes());
        out.push(m.physical_subpixel as u8);
        out.push(match m.override_subpixel {
            None => 0xFF,
            Some(s) => s as u8,
        });
        out.push(m.orientation as u8);
        out.push(m.display_kind as u8);
        out.extend_from_slice(&m.native_dpi.to_le_bytes());
    }

    let crc = crc32_ieee(out);
    out.extend_from_slice(&crc.to_le_bytes());
    Ok(())
}

fn decode_config_header_and_roles(
    bytes: &[u8],
) -> Result<(AccessibilityProfile, [FontFamilyName; ROLE_COUNT], &[u8]), &'static str> {
    // Header(10) + a11y(6) + 4 role_families(4*33) + mon_count(1) + crc(4) = 153 min.
    let min_len = 10 + 6 + ROLE_COUNT * (1 + MAX_FAMILY_NAME_LEN) + 1 + 4;
    if bytes.len() < min_len || bytes.len() > 2048 {
        return Err("invalid display text policy length");
    }
    if bytes[..8] != DISPLAY_TEXT_MAGIC {
        return Err("invalid display text policy magic");
    }
    if bytes[8] != DISPLAY_TEXT_VERSION {
        return Err("unsupported display text policy version");
    }
    if bytes[9] != 0 {
        return Err("non-zero reserved display text policy byte");
    }

    let body = &bytes[..bytes.len() - 4];
    let want_crc = u32::from_le_bytes([
        bytes[bytes.len() - 4],
        bytes[bytes.len() - 3],
        bytes[bytes.len() - 2],
        bytes[bytes.len() - 1],
    ]);
    if crc32_ieee(body) != want_crc {
        return Err("display text policy CRC32 mismatch");
    }

    let text_scale_pct = u16::from_le_bytes([body[10], body[11]]);
    if !(MIN_TEXT_SCALE_PCT..=MAX_TEXT_SCALE_PCT).contains(&text_scale_pct) {
        return Err("accessibility text scale out of bounds");
    }
    let a11y_flags = body[12];
    if (a11y_flags & !0x0F) != 0 {
        return Err("corrupt accessibility flags byte");
    }
    let letter_spacing_milli_em = u16::from_le_bytes([body[13], body[14]]);
    if letter_spacing_milli_em > 250 {
        return Err("letter spacing out of bounds");
    }
    let focus_ring_px = body[15];
    if !(1..=8).contains(&focus_ring_px) {
        return Err("focus ring width out of bounds");
    }
    let accessibility = AccessibilityProfile {
        text_scale_pct,
        high_contrast: (a11y_flags & 0x01) != 0,
        reduce_motion: (a11y_flags & 0x02) != 0,
        reduce_transparency: (a11y_flags & 0x04) != 0,
        bold_ui_text: (a11y_flags & 0x08) != 0,
        letter_spacing_milli_em,
        focus_ring_px,
    };

    let mut cursor = 16usize;
    let mut role_families = default_role_families();
    for fam_slot in &mut role_families {
        let len = body[cursor] as usize;
        cursor += 1;
        if !(1..=MAX_FAMILY_NAME_LEN).contains(&len) {
            return Err("corrupt font family length");
        }
        let raw = &body[cursor..cursor + MAX_FAMILY_NAME_LEN];
        cursor += MAX_FAMILY_NAME_LEN;
        if raw[len..].iter().any(|&b| b != 0) {
            return Err("non-zero font family padding");
        }
        let s = core::str::from_utf8(&raw[..len]).map_err(|_| "invalid UTF-8 in font family")?;
        *fam_slot = FontFamilyName::parse(s)?;
    }

    let mon_count = body[cursor] as usize;
    cursor += 1;
    if mon_count > MAX_MONITOR_PROFILES {
        return Err("monitor profile count exceeds maximum");
    }
    if body.len() != cursor + mon_count * MONITOR_RECORD_BYTES {
        return Err("display text policy trailing byte mismatch");
    }
    Ok((accessibility, role_families, &body[cursor..]))
}

fn parse_monitor_record(rec: &[u8]) -> Result<MonitorTextProfile, &'static str> {
    let clen = rec[0] as usize;
    if !(1..=MAX_CONNECTOR_NAME_LEN).contains(&clen) {
        return Err("corrupt monitor connector length");
    }
    let raw_conn = &rec[1..1 + MAX_CONNECTOR_NAME_LEN];
    if raw_conn[clen..].iter().any(|&b| b != 0) {
        return Err("non-zero connector name padding");
    }
    let cname =
        core::str::from_utf8(&raw_conn[..clen]).map_err(|_| "invalid UTF-8 in connector name")?;
    let connector = ConnectorName::parse(cname)?;
    let scale_pct = u16::from_le_bytes([rec[33], rec[34]]);
    if !(MIN_MONITOR_SCALE_PCT..=MAX_MONITOR_SCALE_PCT).contains(&scale_pct) {
        return Err("monitor scale percentage out of bounds");
    }
    let physical_subpixel = SubpixelLayout::from_u8(rec[35])?;
    let override_subpixel = match rec[36] {
        0xFF => None,
        tag => Some(SubpixelLayout::from_u8(tag)?),
    };
    let orientation = MonitorOrientation::from_u8(rec[37])?;
    let display_kind = DisplayKind::from_u8(rec[38])?;
    let native_dpi = u16::from_le_bytes([rec[39], rec[40]]);
    if !(72..=600).contains(&native_dpi) {
        return Err("monitor native DPI out of bounds");
    }
    Ok(MonitorTextProfile {
        connector,
        scale_pct,
        physical_subpixel,
        override_subpixel,
        orientation,
        display_kind,
        native_dpi,
    })
}

/// Complete, allocation-free hot-path orchestrator for display scaling, font fallback, and
/// accessibility visual rules.
pub struct DisplayTextPolicyEngine {
    resolver: FallbackResolver,
    accessibility: AccessibilityProfile,
    monitors: [Option<MonitorTextProfile>; MAX_MONITOR_PROFILES],
}

impl Default for DisplayTextPolicyEngine {
    fn default() -> Self {
        Self::new()
    }
}

impl DisplayTextPolicyEngine {
    /// Creates an engine seeded with CranOS default multi-script fonts and accessibility defaults.
    pub const fn new() -> Self {
        Self {
            resolver: FallbackResolver::cranos_default(),
            accessibility: AccessibilityProfile {
                text_scale_pct: 100,
                high_contrast: false,
                reduce_motion: false,
                reduce_transparency: false,
                bold_ui_text: false,
                letter_spacing_milli_em: 0,
                focus_ring_px: 2,
            },
            monitors: [None; MAX_MONITOR_PROFILES],
        }
    }

    /// Reconstructs an engine deterministically from a validated [`DisplayTextPolicyConfig`].
    pub fn from_config(cfg: &DisplayTextPolicyConfig) -> Result<Self, &'static str> {
        let mut engine = Self::new();
        engine.accessibility = cfg.accessibility.sanitized();
        for role in FontRole::ALL {
            engine
                .resolver
                .set_role_preference(role, cfg.role_families[role.index()]);
        }
        for mon in &cfg.monitors {
            engine.upsert_monitor(*mon)?;
        }
        Ok(engine)
    }

    /// Exports current configuration into caller-owned `out` without reallocating when sized.
    pub fn export_config_into(&self, out: &mut DisplayTextPolicyConfig) {
        for role in FontRole::ALL {
            out.role_families[role.index()] = self.resolver.role_preference(role);
        }
        out.accessibility = self.accessibility;
        out.monitors.clear();
        for m in self.monitors.iter().flatten() {
            out.monitors.push(*m);
        }
    }

    /// Exports current configuration into a [`DisplayTextPolicyConfig`] for `CRNTXT01` storage.
    pub fn export_config(&self) -> DisplayTextPolicyConfig {
        let mut cfg = DisplayTextPolicyConfig::default();
        self.export_config_into(&mut cfg);
        cfg
    }

    /// Encodes the active configuration directly into caller-owned `out` (`0` extra allocations).
    pub fn encode_config_into(&self, out: &mut Vec<u8>) -> Result<(), &'static str> {
        let mut role_families = default_role_families();
        for role in FontRole::ALL {
            role_families[role.index()] = self.resolver.role_preference(role);
        }
        let mut monitors = [MonitorTextProfile {
            connector: ConnectorName::new(""),
            scale_pct: 100,
            physical_subpixel: SubpixelLayout::RgbHorizontal,
            override_subpixel: None,
            orientation: MonitorOrientation::Normal0,
            display_kind: DisplayKind::DesktopMonitor,
            native_dpi: 141,
        }; MAX_MONITOR_PROFILES];
        let mut count = 0usize;
        for m in self.monitors.iter().flatten() {
            monitors[count] = *m;
            count += 1;
        }
        encode_parts_into(&role_families, self.accessibility, &monitors[..count], out)
    }

    /// Applies a persisted `CRNTXT01` frame atomically with zero heap allocations.
    pub fn apply_codec(&mut self, bytes: &[u8]) -> Result<(), &'static str> {
        let (accessibility, role_families, mon_recs) = decode_config_header_and_roles(bytes)?;
        let mon_count = mon_recs.len() / MONITOR_RECORD_BYTES;
        let mut parsed: [Option<MonitorTextProfile>; MAX_MONITOR_PROFILES] =
            [None; MAX_MONITOR_PROFILES];
        for idx in 0..mon_count {
            let rec = &mon_recs[idx * MONITOR_RECORD_BYTES..(idx + 1) * MONITOR_RECORD_BYTES];
            let profile = parse_monitor_record(rec)?;
            if parsed[..idx]
                .iter()
                .flatten()
                .any(|m| m.connector == profile.connector)
            {
                return Err("duplicate monitor connector");
            }
            parsed[idx] = Some(profile);
        }
        self.accessibility = accessibility;
        for role in FontRole::ALL {
            self.resolver
                .set_role_preference(role, role_families[role.index()]);
        }
        self.monitors = parsed;
        Ok(())
    }

    /// Immutable reference to the font fallback resolver.
    pub const fn resolver(&self) -> &FallbackResolver {
        &self.resolver
    }

    /// Mutable reference to the font fallback resolver.
    pub const fn resolver_mut(&mut self) -> &mut FallbackResolver {
        &mut self.resolver
    }

    /// Current sanitized accessibility profile.
    pub const fn accessibility(&self) -> AccessibilityProfile {
        self.accessibility
    }

    /// Applies updated accessibility preferences (clamped to safe bounds).
    pub fn set_accessibility(&mut self, profile: AccessibilityProfile) {
        self.accessibility = profile.sanitized();
    }

    /// Registers or updates a monitor's DPI and subpixel configuration (`0` heap allocations).
    pub fn upsert_monitor(&mut self, raw: MonitorTextProfile) -> Result<(), &'static str> {
        let profile = raw.sanitized();
        if profile.connector.as_str().is_empty() {
            return Err("monitor connector name must not be empty");
        }
        for existing in self.monitors.iter_mut().flatten() {
            if existing.connector == profile.connector {
                *existing = profile;
                return Ok(());
            }
        }
        for slot in &mut self.monitors {
            if slot.is_none() {
                *slot = Some(profile);
                return Ok(());
            }
        }
        Err("monitor text profile table full")
    }

    /// Removes monitor profile by `connector` (returns `true` if removed).
    pub fn remove_monitor(&mut self, connector: ConnectorName) -> bool {
        for slot in &mut self.monitors {
            if let Some(m) = slot
                && m.connector == connector
            {
                *slot = None;
                return true;
            }
        }
        false
    }

    /// Looks up monitor profile by connector (`None` when not explicitly registered).
    pub fn monitor(&self, connector: ConnectorName) -> Option<MonitorTextProfile> {
        self.monitors
            .iter()
            .flatten()
            .find(|m| m.connector == connector)
            .copied()
    }

    /// Resolves fallback font face for `(role, ch)` on the hot path (`0` allocations).
    pub fn resolve_codepoint(&mut self, role: FontRole, ch: char) -> FontResolution {
        self.resolver.resolve_codepoint_face(role, ch)
    }

    /// Computes rasterization parameters for `connector` (or default laptop panel if unknown).
    pub fn raster_params_for_connector(
        &self,
        connector: ConnectorName,
        base_pt: u16,
    ) -> TextRasterParams {
        let mon = self.monitor(connector).unwrap_or_default();
        compute_raster_params(base_pt, mon, self.accessibility)
    }

    /// Resolves active Liquid Glass vs solid legibility policy.
    pub const fn surface_policy(&self) -> SurfaceVisualPolicy {
        resolve_surface_policy(self.accessibility)
    }

    /// Writes live policy telemetry JSON into `out` (`0` allocations once `out` has capacity).
    pub fn write_status_json_into(&self, out: &mut String) {
        out.clear();
        let surface = self.surface_policy();
        let a11y = self.accessibility;
        out.reserve(1024);
        out.push_str("{\"text_scale_pct\":");
        push_u64_dec(out, u64::from(a11y.text_scale_pct));
        out.push_str(",\"high_contrast\":");
        push_bool(out, a11y.high_contrast);
        out.push_str(",\"reduce_motion\":");
        push_bool(out, a11y.reduce_motion);
        out.push_str(",\"reduce_transparency\":");
        push_bool(out, a11y.reduce_transparency);
        out.push_str(",\"bold_ui_text\":");
        push_bool(out, a11y.bold_ui_text);
        out.push_str(",\"letter_spacing_milli_em\":");
        push_u64_dec(out, u64::from(a11y.letter_spacing_milli_em));
        out.push_str(",\"focus_ring_px\":");
        push_u64_dec(out, u64::from(surface.focus_ring_px));
        out.push_str(",\"surface\":{\"translucent_glass\":");
        push_bool(out, surface.use_translucent_glass);
        out.push_str(",\"blur_radius_px\":");
        push_u64_dec(out, u64::from(surface.backdrop_blur_radius_px));
        out.push_str(",\"alpha_pct\":");
        push_u64_dec(out, u64::from(surface.background_alpha_pct));
        out.push_str(",\"animation_scale_pct\":");
        push_u64_dec(out, u64::from(surface.animation_duration_scale_pct));
        out.push_str("},\"resolver\":{\"face_count\":");
        push_u64_dec(out, self.resolver.face_count() as u64);
        out.push_str(",\"resolutions_total\":");
        push_u64_dec(out, self.resolver.resolutions_total());
        out.push_str(",\"fallback_resolutions\":");
        push_u64_dec(out, self.resolver.fallback_resolutions());
        out.push_str(",\"system_fallback_resolutions\":");
        push_u64_dec(out, self.resolver.system_fallback_resolutions());
        out.push_str(",\"tofu_events\":");
        push_u64_dec(out, self.resolver.tofu_events());
        out.push_str("},\"role_families\":{");
        for (idx, role) in FontRole::ALL.iter().enumerate() {
            if idx > 0 {
                out.push(',');
            }
            out.push('"');
            out.push_str(role.as_str());
            out.push_str("\":");
            push_json_str(out, self.resolver.role_preference(*role).as_str());
        }
        out.push_str("},\"monitors\":[");
        let mut first = true;
        for m in self.monitors.iter().flatten() {
            if !first {
                out.push(',');
            }
            first = false;
            out.push_str("{\"connector\":\"");
            out.push_str(m.connector.as_str());
            out.push_str("\",\"scale_pct\":");
            push_u64_dec(out, u64::from(m.scale_pct));
            out.push_str(",\"physical_subpixel\":\"");
            out.push_str(m.physical_subpixel.as_str());
            out.push_str("\",\"effective_subpixel\":\"");
            out.push_str(m.effective_subpixel().as_str());
            out.push_str("\",\"orientation\":\"");
            out.push_str(m.orientation.as_str());
            out.push_str("\",\"display_kind\":\"");
            out.push_str(m.display_kind.as_str());
            out.push_str("\",\"native_dpi\":");
            push_u64_dec(out, u64::from(m.native_dpi));
            out.push('}');
        }
        out.push_str("]}\n");
    }

    /// Serializes live policy telemetry JSON (used by `GET /desktop/text/policy`).
    pub fn status_json(&self) -> String {
        let mut out = String::with_capacity(1024);
        self.write_status_json_into(&mut out);
        out
    }
}

/// Runs a concise selftest validating mixed-script fallback, mixed-DPI subpixel rules,
/// WCAG AAA contrast enforcement, and `CRNTXT01` round-trip/tamper rejection.
pub fn run_selftest() -> (bool, String) {
    let mut engine = DisplayTextPolicyEngine::new();
    let edp = ConnectorName::new("eDP-1");
    let hdmi_4k = ConnectorName::new("HDMI-A-1");
    let _ = engine.upsert_monitor(MonitorTextProfile {
        connector: edp,
        scale_pct: 100,
        physical_subpixel: SubpixelLayout::RgbHorizontal,
        override_subpixel: None,
        orientation: MonitorOrientation::Normal0,
        display_kind: DisplayKind::LaptopPanel,
        native_dpi: 141,
    });
    let _ = engine.upsert_monitor(MonitorTextProfile {
        connector: hdmi_4k,
        scale_pct: 200,
        physical_subpixel: SubpixelLayout::RgbHorizontal,
        override_subpixel: None,
        orientation: MonitorOrientation::Normal0,
        display_kind: DisplayKind::DesktopMonitor,
        native_dpi: 163,
    });

    let mut fallback_ok = true;
    for ch in ['A', 'Ї', 'Ω', '你', 'ا', '🚀', '∑', '┌'] {
        let res = engine.resolve_codepoint(FontRole::UiSans, ch);
        if res.is_tofu || res.face_id.is_none() {
            fallback_ok = false;
        }
    }
    let tofu_free = engine.resolver().tofu_events() == 0;

    let rp_1080 = engine.raster_params_for_connector(edp, 14);
    let rp_4k = engine.raster_params_for_connector(hdmi_4k, 14);
    let dpi_ok = rp_1080.subpixel == SubpixelLayout::RgbHorizontal
        && rp_4k.subpixel == SubpixelLayout::GrayscaleOnly
        && rp_4k.scaled_px_x100 == 2800;

    let low = evaluate_contrast(
        SrgbColor::new(140, 140, 140),
        SrgbColor::BLACK,
        false,
        AccessibilityProfile {
            high_contrast: true,
            ..AccessibilityProfile::default()
        },
    );
    let wcag_ok = !low.passes_aaa && low.resolved_fg == SrgbColor::WHITE;

    let mut encoded = Vec::with_capacity(256);
    let enc_ok = engine.encode_config_into(&mut encoded).is_ok();
    let crc_ok = enc_ok && DisplayTextPolicyConfig::decode(&encoded).is_ok();
    if let Some(b) = encoded.last_mut() {
        *b ^= 0x3C;
    }
    let reject_ok = enc_ok && DisplayTextPolicyConfig::decode(&encoded).is_err();

    let passed = fallback_ok && tofu_free && dpi_ok && wcag_ok && crc_ok && reject_ok;
    let mut json = String::with_capacity(192);
    json.push_str("{\"ok\":");
    push_bool(&mut json, passed);
    json.push_str(",\"passed\":");
    push_bool(&mut json, passed);
    json.push_str(",\"fallback_ok\":");
    push_bool(&mut json, fallback_ok);
    json.push_str(",\"tofu_events\":");
    push_u64_dec(&mut json, engine.resolver().tofu_events());
    json.push_str(",\"dpi_ok\":");
    push_bool(&mut json, dpi_ok);
    json.push_str(",\"wcag_ok\":");
    push_bool(&mut json, wcag_ok);
    json.push_str(",\"crntxt01_ok\":");
    push_bool(&mut json, crc_ok);
    json.push_str(",\"corrupt_rejected\":");
    push_bool(&mut json, reject_ok);
    json.push_str("}\n");
    (passed, json)
}

#[inline]
fn push_bool(out: &mut String, val: bool) {
    out.push_str(if val { "true" } else { "false" });
}

const fn default_role_families() -> [FontFamilyName; ROLE_COUNT] {
    [
        FontFamilyName::new("cran-ui-sans"),
        FontFamilyName::new("cran-mono"),
        FontFamilyName::new("cran-serif"),
        FontFamilyName::new("cran-display"),
    ]
}

#[inline]
const fn clamp_u16(val: u16, lo: u16, hi: u16) -> u16 {
    if val < lo {
        lo
    } else if val > hi {
        hi
    } else {
        val
    }
}

#[inline]
const fn clamp_u8(val: u8, lo: u8, hi: u8) -> u8 {
    if val < lo {
        lo
    } else if val > hi {
        hi
    } else {
        val
    }
}

fn push_json_str(out: &mut String, s: &str) {
    out.push('"');
    for ch in s.chars() {
        match ch {
            '"' => out.push_str("\\\""),
            '\\' => out.push_str("\\\\"),
            '\n' => out.push_str("\\n"),
            '\r' => out.push_str("\\r"),
            '\t' => out.push_str("\\t"),
            c if (c as u32) < 0x20 => out.push(' '),
            c => out.push(c),
        }
    }
    out.push('"');
}
