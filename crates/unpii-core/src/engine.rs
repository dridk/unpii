use crate::category::PiiCategory;
use crate::keywords::{lowercase_same_offsets, parse_keyword_file, KeywordSet, WhitelistSet};
use crate::masker::{apply_mask, MaskMode};
use crate::rules::{ParsedRules, RuleSet};
use crate::span::{resolve_overlaps, Span};
use std::collections::HashSet;
use std::sync::OnceLock;

// Embedded default language: French
const FR_RULES: &str = include_str!("../../../lang/fr/rules.yaml");
const FR_NAMES: &str = include_str!("../../../lang/fr/names.txt");
const FR_CITIES: &str = include_str!("../../../lang/fr/cities.txt");
const FR_REGIONS: &str = include_str!("../../../lang/fr/regions.txt");
const FR_WHITELIST: &str = include_str!("../../../lang/fr/whitelist.txt");

/// The compiled anonymization engine. Thread-safe, immutable after init.
pub struct Engine {
    rules: RuleSet,
    blacklists: Vec<KeywordSet>,
    whitelist: Option<WhitelistSet>,
}

static DEFAULT_ENGINE: OnceLock<Engine> = OnceLock::new();

/// Options for a mask/find_spans call.
pub struct MaskOptions {
    pub mode: MaskMode,
    pub paranoid: bool,
    pub ignore_groups: HashSet<PiiCategory>,
    pub mask: Vec<String>,
}

impl Default for MaskOptions {
    fn default() -> Self {
        MaskOptions {
            mode: MaskMode::Placeholder,
            paranoid: false,
            ignore_groups: HashSet::new(),
            mask: Vec::new(),
        }
    }
}

impl Engine {
    /// Get the default engine (French, embedded). Compiled once on first call.
    pub fn default_engine() -> &'static Engine {
        DEFAULT_ENGINE.get_or_init(|| {
            Self::build_fr().expect("Failed to build default French engine")
        })
    }

    fn build_fr() -> Result<Engine, String> {
        let parsed = ParsedRules::from_yaml(FR_RULES)?;
        let rules = RuleSet::compile(&parsed)?;

        // Build blacklists from the parsed group definitions
        let mut blacklists = Vec::new();
        let file_contents = resolve_files_fr();

        for group in &parsed.groups {
            let mut words = Vec::new();
            // Standard blacklist files
            for file_name in &group.standard_blacklist_files {
                if let Some(content) = file_contents.get(file_name.as_str()) {
                    for word in parse_keyword_file(content) {
                        words.push((word, group.category.clone()));
                    }
                }
            }
            // Paranoid blacklist files
            for file_name in &group.paranoid_blacklist_files {
                if let Some(content) = file_contents.get(file_name.as_str()) {
                    for word in parse_keyword_file(content) {
                        words.push((word, group.category.clone()));
                    }
                }
            }
            if let Some(ks) = KeywordSet::build(words) {
                blacklists.push(ks);
            }
        }

        // Build whitelist
        let mut whitelist_words = Vec::new();
        for file_name in &parsed.whitelist_files {
            if let Some(content) = file_contents.get(file_name.as_str()) {
                whitelist_words.extend(parse_keyword_file(content));
            }
        }
        let whitelist = WhitelistSet::build(whitelist_words);

        Ok(Engine {
            rules,
            blacklists,
            whitelist,
        })
    }

    /// Detect all PII spans in text.
    pub fn find_spans(&self, text: &str, opts: &MaskOptions) -> Vec<Span> {
        let mut spans = Vec::new();

        // 1. Regex detection
        spans.extend(self.rules.find_spans(text, opts.paranoid));

        // 2. Blacklist detection
        for ks in &self.blacklists {
            spans.extend(ks.find_spans(text));
        }

        // 3. Extra words (case-insensitive, word boundary)
        if !opts.mask.is_empty() {
            // Same byte offsets as `text`, so matches can be applied to it directly.
            let text_lower = lowercase_same_offsets(text);
            for word in &opts.mask {
                let word_lower = lowercase_same_offsets(word);
                if word_lower.is_empty() {
                    continue;
                }
                let mut start = 0;
                while let Some(pos) = text_lower[start..].find(&word_lower) {
                    let abs_start = start + pos;
                    let abs_end = abs_start + word_lower.len();
                    // Check word boundaries
                    if is_extra_word_boundary(text, abs_start, abs_end) {
                        spans.push(Span::new(
                            abs_start,
                            abs_end,
                            PiiCategory::Custom("PII".to_string()),
                        ));
                    }
                    start = abs_end;
                }
            }
        }

        // 4. Whitelist: remove spans that overlap with protected words
        if let Some(ref ws) = self.whitelist {
            let protected = ws.find_protected_spans(text);
            spans.retain(|span| {
                !protected
                    .iter()
                    .any(|(ws, we)| span.start < *we && span.end > *ws)
            });
        }

        // 5. Filter by ignore_groups
        if !opts.ignore_groups.is_empty() {
            spans.retain(|s| !opts.ignore_groups.contains(&s.category));
        }

        // 6. Resolve overlaps
        resolve_overlaps(&mut spans)
    }

    /// Detect and mask PII in text.
    pub fn mask(&self, text: &str, opts: &MaskOptions) -> String {
        let spans = self.find_spans(text, opts);
        apply_mask(text, &spans, &opts.mode)
    }

    /// Like [`Engine::find_spans`], but a panic is returned as an `Err` with its message.
    pub fn try_find_spans(&self, text: &str, opts: &MaskOptions) -> Result<Vec<Span>, String> {
        catch_panic(|| self.find_spans(text, opts))
    }

    /// Like [`Engine::mask`], but a panic is returned as an `Err` with its message.
    ///
    /// Lets callers processing many texts fail a single one instead of the whole
    /// batch. On `Err` the text was NOT masked: never fall back to the input.
    pub fn try_mask(&self, text: &str, opts: &MaskOptions) -> Result<String, String> {
        catch_panic(|| self.mask(text, opts))
    }
}

/// Word boundary for extra `mask` words: not glued to a letter or digit
/// (accented letters included).
fn is_extra_word_boundary(text: &str, start: usize, end: usize) -> bool {
    let before_ok = text[..start].chars().next_back().map_or(true, |c| !c.is_alphanumeric());
    let after_ok = text[end..].chars().next().map_or(true, |c| !c.is_alphanumeric());
    before_ok && after_ok
}

/// Run `f`, turning a panic into an `Err` holding the panic message.
fn catch_panic<T>(f: impl FnOnce() -> T) -> Result<T, String> {
    // The engine is immutable after init, so a panic cannot leave it half-updated.
    std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).map_err(|payload| {
        if let Some(msg) = payload.downcast_ref::<&str>() {
            msg.to_string()
        } else if let Some(msg) = payload.downcast_ref::<String>() {
            msg.clone()
        } else {
            "unknown panic".to_string()
        }
    })
}

/// Map embedded file names to their content for French.
fn resolve_files_fr() -> std::collections::HashMap<&'static str, &'static str> {
    let mut m = std::collections::HashMap::new();
    m.insert("names.txt", FR_NAMES);
    m.insert("cities.txt", FR_CITIES);
    m.insert("regions.txt", FR_REGIONS);
    m.insert("whitelist.txt", FR_WHITELIST);
    m
}

#[cfg(test)]
mod catch_panic_tests {
    use super::*;

    #[test]
    fn returns_value_when_no_panic() {
        assert_eq!(catch_panic(|| 42), Ok(42));
    }

    #[test]
    fn returns_panic_message() {
        let r: Result<(), String> = catch_panic(|| panic!("boom {}", 1));
        assert_eq!(r, Err("boom 1".to_string()));
        let r: Result<(), String> = catch_panic(|| panic!("static"));
        assert_eq!(r, Err("static".to_string()));
    }

    #[test]
    fn try_mask_matches_mask() {
        let opts = MaskOptions::default();
        let engine = Engine::default_engine();
        let text = "Dr Martin à Besançon";
        assert_eq!(engine.try_mask(text, &opts), Ok(engine.mask(text, &opts)));
    }
}

#[cfg(test)]
mod case_offset_tests {
    use super::*;

    fn mask(text: &str, extra: &[&str]) -> String {
        let opts = MaskOptions {
            mask: extra.iter().map(|s| s.to_string()).collect(),
            ..Default::default()
        };
        Engine::default_engine().mask(text, &opts)
    }

    // U+2126 OHM SIGN is 3 bytes in UTF-8, its lowercase U+03C9 is 2 bytes.
    #[test]
    fn ohm_sign_before_blacklist_keyword_does_not_panic() {
        assert_eq!(mask("\u{2126}\u{2126} é Besançon", &[]), "\u{2126}\u{2126} é <LOCATION>");
    }

    #[test]
    fn ohm_sign_before_blacklist_keyword_does_not_shift_mask() {
        assert_eq!(mask("586 \u{2126} Dr Hélène Martin", &[]), "586 \u{2126} Dr <PERSON>");
    }

    // U+0130 is 2 bytes in UTF-8, its lowercase "i\u{307}" is 3 bytes.
    #[test]
    fn dotted_capital_i_before_blacklist_keyword_does_not_panic() {
        assert_eq!(mask("\u{130} Besançon", &[]), "\u{130} <LOCATION>");
    }

    #[test]
    fn ohm_sign_before_extra_mask_word() {
        assert_eq!(mask("\u{2126} é", &["é"]), "\u{2126} <PII>");
        assert_eq!(mask("\u{2126} x Dupont", &["Dupont"]), "\u{2126} x <PII>");
    }

    // Prefixing a text with any character must not change how the rest is masked.
    // Exhaustive over Unicode, slow in a debug build: run with `cargo test -- --ignored`.
    #[test]
    #[ignore]
    fn no_char_prefix_changes_masking_of_what_follows() {
        let tail = " é Dupont, vu à l’hôpital par le Dr Hélène Martin à Besançon";
        let expected = mask(tail, &["Dupont"]);
        for c in (0x80u32..0x110000).filter_map(char::from_u32) {
            if c.is_alphabetic() {
                let out = mask(&format!("{c}{c} .{tail}"), &["Dupont"]);
                assert_eq!(out, format!("{c}{c} .{expected}"), "U+{:04X}", c as u32);
            }
        }
    }
}
