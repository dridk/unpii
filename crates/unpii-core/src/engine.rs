use crate::category::PiiCategory;
use crate::keywords::{
    extend_left_over_uppercase_name, extend_right_over_names, lowercase_same_offsets,
    parse_keyword_file, KeywordSet, WhitelistSet,
};
use crate::masker::{apply_mask, MaskMode};
use crate::rules::{ParsedRules, RuleSet};
use crate::span::{resolve_overlaps, Span};
use std::collections::{HashMap, HashSet};
use std::sync::OnceLock;

/// Capitalized words that a known name takes after it in standard mode
/// (two: "Sabine De Sousa").
const STANDARD_NAME_WORDS: usize = 2;

// Embedded default language: French
/// One language embedded in the binary: its rules, keyword files and the
/// engine compiled from them on first use.
struct Language {
    code: &'static str,
    rules: &'static str,
    /// (file name as referenced in rules.yaml, content)
    files: &'static [(&'static str, &'static str)],
    engine: OnceLock<Engine>,
}

static LANGUAGES: [Language; 2] = [
    Language {
        code: "fr",
        rules: include_str!("../../../lang/fr/rules.yaml"),
        files: &[
            ("names.txt", include_str!("../../../lang/fr/names.txt")),
            ("cities.txt", include_str!("../../../lang/fr/cities.txt")),
            ("regions.txt", include_str!("../../../lang/fr/regions.txt")),
            ("countries.txt", include_str!("../../../lang/fr/countries.txt")),
            ("common_words.txt", include_str!("../../../lang/fr/common_words.txt")),
            ("whitelist.txt", include_str!("../../../lang/fr/whitelist.txt")),
        ],
        engine: OnceLock::new(),
    },
    Language {
        code: "en",
        rules: include_str!("../../../lang/en/rules.yaml"),
        files: &[],
        engine: OnceLock::new(),
    },
];

/// Language used when none is given.
pub const DEFAULT_LANG: &str = "fr";

/// The compiled PII masking engine. Thread-safe, immutable after init.
pub struct Engine {
    rules: RuleSet,
    blacklists: Vec<KeywordSet>,
    whitelist: Option<WhitelistSet>,
    /// Categories declared by the language rules, sorted by label.
    groups: Vec<PiiCategory>,
}

/// Options for a mask/find_spans call.
#[derive(Clone)]
pub struct MaskOptions {
    pub mode: MaskMode,
    pub paranoid: bool,
    pub ignore_groups: HashSet<PiiCategory>,
    pub extra: Vec<String>,
    /// Text written in place of a category instead of what `mode` gives
    /// (`PERSON` → "Dupont"). Categories not listed follow `mode`.
    pub replacements: HashMap<PiiCategory, String>,
}

impl Default for MaskOptions {
    fn default() -> Self {
        MaskOptions {
            mode: MaskMode::Placeholder,
            paranoid: false,
            ignore_groups: HashSet::new(),
            extra: Vec::new(),
            replacements: HashMap::new(),
        }
    }
}

impl Engine {
    /// Get the default engine (French, embedded). Compiled once on first call.
    pub fn default_engine() -> &'static Engine {
        Self::for_lang(DEFAULT_LANG).expect("default language is embedded")
    }

    /// Get the engine of an embedded language by its code ("fr", "en"; case
    /// insensitive). Compiled once per language on first call.
    pub fn for_lang(code: &str) -> Result<&'static Engine, String> {
        let lang = LANGUAGES
            .iter()
            .find(|l| l.code.eq_ignore_ascii_case(code))
            .ok_or_else(|| {
                format!(
                    "unknown language {:?} (available: {})",
                    code,
                    Self::languages().join(", ")
                )
            })?;
        Ok(lang.engine.get_or_init(|| {
            Self::build(lang.rules, lang.files)
                .unwrap_or_else(|e| panic!("Failed to build embedded engine {:?}: {}", lang.code, e))
        }))
    }

    /// Codes of the embedded languages.
    pub fn languages() -> Vec<&'static str> {
        LANGUAGES.iter().map(|l| l.code).collect()
    }

    /// Categories this engine can detect, sorted by label.
    pub fn groups(&self) -> &[PiiCategory] {
        &self.groups
    }

    fn build(rules_yaml: &str, files: &[(&str, &str)]) -> Result<Engine, String> {
        let parsed = ParsedRules::from_yaml(rules_yaml)?;
        let rules = RuleSet::compile(&parsed)?;
        let file = |name: &str| -> Result<&str, String> {
            files
                .iter()
                .find(|(n, _)| *n == name)
                .map(|(_, content)| *content)
                .ok_or_else(|| format!("keyword file {:?} is referenced by the rules but not embedded", name))
        };

        let mut groups: Vec<PiiCategory> = parsed.groups.iter().map(|g| g.category.clone()).collect();
        groups.sort_by_key(|c| c.label());

        let mut common_words = HashSet::new();
        for file_name in &parsed.common_words_files {
            for word in parse_keyword_file(file(file_name)?) {
                common_words.insert(lowercase_same_offsets(&word));
            }
        }

        let mut blacklists = Vec::new();
        for group in &parsed.groups {
            let mut words = Vec::new();
            for file_name in group
                .standard_blacklist_files
                .iter()
                .chain(&group.paranoid_blacklist_files)
            {
                for word in parse_keyword_file(file(file_name)?) {
                    words.push((word, group.category.clone()));
                }
            }
            if let Some(ks) = KeywordSet::build(words, &common_words) {
                blacklists.push(ks);
            }
        }

        let mut whitelist_words = Vec::new();
        for file_name in &parsed.whitelist_files {
            whitelist_words.extend(parse_keyword_file(file(file_name)?));
        }
        let whitelist = WhitelistSet::build(whitelist_words);

        Ok(Engine {
            rules,
            blacklists,
            whitelist,
            groups,
        })
    }

    /// Detect all PII spans in text.
    pub fn find_spans(&self, text: &str, opts: &MaskOptions) -> Vec<Span> {
        // 1. Regex detection. Standard patterns carry an explicit context
        // ("Dr X", "Nom : X", an address): the whitelist does not apply to them.
        let explicit = self.rules.find_standard_spans(text);
        let mut spans = Vec::new();
        if opts.paranoid {
            spans.extend(self.rules.find_paranoid_spans(text));
        }

        // 2. Blacklist detection (capitalized words only, unless paranoid)
        for ks in &self.blacklists {
            spans.extend(ks.find_spans(text, opts.paranoid));
        }

        // 3. Extra words (case-insensitive, word boundary)
        if !opts.extra.is_empty() {
            // Same byte offsets as `text`, so matches can be applied to it directly.
            let text_lower = lowercase_same_offsets(text);
            for word in &opts.extra {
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
        // (keyword lists, extra words and paranoid patterns)
        let protected = match self.whitelist {
            Some(ref ws) => ws.find_protected_spans(text),
            None => Vec::new(),
        };
        let is_protected =
            |start: usize, end: usize| protected.iter().any(|(ws, we)| start < *we && end > *ws);
        spans.retain(|span| !is_protected(span.start, span.end));

        // Standard: a known name takes the capitalized words that follow it
        // ("Interne : Adrien Leclerc") and the all-uppercase word before it
        // ("LECLERC Adrien"), unless the whitelist protects them or
        // the name is part of a detection of another group ("Sierra Leone" is
        // a country, not the first name Sierra and a surname).
        // Paranoid already did it on the keyword match.
        if !opts.paranoid {
            let others: Vec<(usize, usize)> = spans
                .iter()
                .chain(&explicit)
                .filter(|s| s.category != PiiCategory::Person)
                .map(|s| (s.start, s.end))
                .collect();
            for span in spans.iter_mut().filter(|s| s.category == PiiCategory::Person) {
                // The name itself belongs to a longer detection of another group.
                let len = span.end - span.start;
                if others.iter().any(|(s, e)| span.start < *e && span.end > *s && e - s > len) {
                    continue;
                }
                // Fewer words when the last one is a field label ("PRENOM : Zoé Sexe : F").
                let end = (1..=STANDARD_NAME_WORDS)
                    .rev()
                    .map(|words| extend_right_over_names(text, span.end, words))
                    .find(|end| !text[*end..].trim_start_matches([' ', '\t']).starts_with(':'))
                    .unwrap_or(span.end);
                if end > span.end && !is_protected(span.end, end) {
                    span.end = end;
                }
                // "NOM Prénom": the all-uppercase word before the name, unless
                // it is whitelisted or detected as another group ("BREST Adrien").
                // Not for a name in capitals itself: in a line of capitals the
                // word before says nothing ("HOPITAL DE MASSY").
                let start = extend_left_over_uppercase_name(text, span.start);
                if start < span.start
                    && text[span.start..span.end].chars().any(char::is_lowercase)
                    && !is_protected(start, span.start)
                    && !others.iter().any(|(s, e)| start < *e && span.start > *s)
                {
                    span.start = start;
                }
            }
        }

        spans.extend(explicit);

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
        apply_mask(text, &spans, &opts.mode, &opts.replacements)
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

/// Word boundary for `extra` words: not glued to a letter or digit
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

#[cfg(test)]
mod language_tests {
    use super::*;

    fn labels(engine: &Engine) -> Vec<String> {
        engine.groups().iter().map(|c| c.label()).collect()
    }

    #[test]
    fn default_engine_is_french() {
        assert!(std::ptr::eq(Engine::default_engine(), Engine::for_lang("fr").unwrap()));
    }

    #[test]
    fn code_is_case_insensitive() {
        assert!(std::ptr::eq(Engine::for_lang("FR").unwrap(), Engine::for_lang("fr").unwrap()));
    }

    #[test]
    fn unknown_language_lists_the_available_ones() {
        let err = Engine::for_lang("xx").err().unwrap();
        assert!(err.contains("\"xx\""), "{err}");
        assert!(err.contains("fr, en"), "{err}");
    }

    #[test]
    fn languages_lists_embedded_codes() {
        assert_eq!(Engine::languages(), vec!["fr", "en"]);
    }

    #[test]
    fn every_embedded_language_builds() {
        for code in Engine::languages() {
            assert!(!Engine::for_lang(code).unwrap().groups().is_empty(), "{code}");
        }
    }

    #[test]
    fn languages_do_not_share_rules() {
        let opts = MaskOptions::default();
        let text = "Raymond habite Besançon, mail john.doe@example.org, seen on March 12, 2024";
        assert_eq!(
            Engine::for_lang("en").unwrap().mask(text, &opts),
            "Raymond habite Besançon, mail <EMAIL>, seen on <DATE>"
        );
        assert_eq!(
            Engine::for_lang("fr").unwrap().mask(text, &opts),
            "<PERSON> habite <LOCATION>, mail <EMAIL>, seen on March 12, 2024"
        );
    }

    #[test]
    fn groups_are_per_language_and_sorted() {
        let fr = labels(Engine::for_lang("fr").unwrap());
        let en = labels(Engine::for_lang("en").unwrap());
        assert_eq!(
            fr,
            ["BIRTH_DATE", "DATE", "EMAIL", "IBAN", "LOCATION", "NUMBER", "PERSON", "PHONE", "SSN", "URL", "ZIP_CODE"]
        );
        assert_eq!(en, ["BIRTH_DATE", "DATE", "EMAIL", "IBAN", "LOCATION", "PERSON", "PHONE", "URL"]);
    }

    #[test]
    fn whitelist_yields_to_an_explicit_context() {
        let engine = Engine::for_lang("fr").unwrap();
        let opts = MaskOptions::default();
        assert_eq!(engine.mask("nodosités de Bouchard", &opts), "nodosités de Bouchard");
        assert_eq!(engine.mask("vu par le Dr Bouchard", &opts), "vu par le Dr <PERSON>");
        assert_eq!(engine.mask("Nom : Fournier", &opts), "Nom : <PERSON>");
        let paranoid = MaskOptions { paranoid: true, ..Default::default() };
        assert_eq!(engine.mask("maladie de Parkinson", &paranoid), "maladie de Parkinson");
    }

    #[test]
    fn paranoid_keeps_a_name_followed_by_a_whitelisted_word() {
        let engine = Engine::default_engine();
        let paranoid = MaskOptions { paranoid: true, ..Default::default() };
        let text = "Marie-Louise Bouchard";
        assert_eq!(engine.mask(text, &MaskOptions::default()), "<PERSON> Bouchard");
        assert_eq!(engine.mask(text, &paranoid), "<PERSON> Bouchard");
    }

    #[test]
    fn replacements_override_the_mode_per_category() {
        let engine = Engine::for_lang("fr").unwrap();
        let mut opts = MaskOptions::default();
        opts.replacements.insert(PiiCategory::Person, "Dupont".to_string());
        assert_eq!(engine.mask("Dr Martin à Besançon", &opts), "Dr Dupont à <LOCATION>");
        opts.replacements.insert(PiiCategory::Custom("PII".to_string()), "X".to_string());
        opts.extra.push("scanner".to_string());
        assert_eq!(engine.mask("Dr Martin, scanner", &opts), "Dr Dupont, X");
        // Detection is unchanged.
        assert_eq!(engine.find_spans("Dr Martin à Besançon", &opts).len(), 2);
    }

    #[test]
    fn missing_keyword_file_is_an_error() {
        let yaml = "PERSON:\n  standard:\n    blacklist_files:\n      - absent.txt\n";
        let err = Engine::build(yaml, &[]).err().unwrap();
        assert!(err.contains("absent.txt"), "{err}");
    }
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
            extra: extra.iter().map(|s| s.to_string()).collect(),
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
