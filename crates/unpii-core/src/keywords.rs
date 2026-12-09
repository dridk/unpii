use aho_corasick::{AhoCorasick, AhoCorasickBuilder, MatchKind};
use crate::category::PiiCategory;
use crate::span::Span;

/// A compiled keyword set for blacklist or whitelist matching.
pub struct KeywordSet {
    ac: AhoCorasick,
    /// Parallel vec: entries[pattern_id] gives the category
    categories: Vec<PiiCategory>,
}

/// A compiled whitelist: just needs to know positions, no categories.
pub struct WhitelistSet {
    ac: AhoCorasick,
}

/// Lowercase `text` while keeping every byte offset identical to the input.
///
/// `str::to_lowercase` can change the UTF-8 length of some chars (e.g. U+2126
/// OHM SIGN: 3 bytes -> 2 bytes), which shifts every offset after them. Matches
/// found in the lowercased copy are applied to the original text, so the two
/// must stay aligned byte for byte: chars whose lowercase has a different
/// UTF-8 length are left unchanged.
pub(crate) fn lowercase_same_offsets(text: &str) -> String {
    if text.is_ascii() {
        return text.to_ascii_lowercase();
    }
    let mut out = String::with_capacity(text.len());
    for ch in text.chars() {
        let mut lower = ch.to_lowercase();
        match (lower.next(), lower.next()) {
            (Some(l), None) if l.len_utf8() == ch.len_utf8() => out.push(l),
            _ => out.push(ch),
        }
    }
    debug_assert_eq!(out.len(), text.len());
    out
}

impl KeywordSet {
    /// Build from (word, category) pairs.
    /// Words are lowercased for case-insensitive matching.
    pub fn build(words: Vec<(String, PiiCategory)>) -> Option<Self> {
        if words.is_empty() {
            return None;
        }
        let patterns: Vec<String> = words.iter().map(|(w, _)| lowercase_same_offsets(w)).collect();
        let categories: Vec<PiiCategory> = words.into_iter().map(|(_, c)| c).collect();

        let ac = AhoCorasickBuilder::new()
            .match_kind(MatchKind::LeftmostLongest)
            .ascii_case_insensitive(true)
            .build(&patterns)
            .expect("Failed to build Aho-Corasick automaton");

        Some(KeywordSet { ac, categories })
    }

    /// Find all keyword matches in text, checking word boundaries.
    pub fn find_spans(&self, text: &str) -> Vec<Span> {
        let mut spans = Vec::new();
        let text_lower = lowercase_same_offsets(text);
        let text_bytes = text_lower.as_bytes();

        for mat in self.ac.find_iter(&text_lower) {
            let start = mat.start();
            let end = mat.end();

            // Check word boundaries
            if !is_word_boundary(text_bytes, start, end) {
                continue;
            }

            let cat = self.categories[mat.pattern().as_usize()].clone();
            spans.push(Span::new(start, end, cat));
        }
        spans
    }
}

impl WhitelistSet {
    /// Build from a list of words to protect.
    pub fn build(words: Vec<String>) -> Option<Self> {
        if words.is_empty() {
            return None;
        }
        let patterns: Vec<String> = words.iter().map(|w| lowercase_same_offsets(w)).collect();
        let ac = AhoCorasickBuilder::new()
            .match_kind(MatchKind::LeftmostLongest)
            .ascii_case_insensitive(true)
            .build(&patterns)
            .expect("Failed to build whitelist Aho-Corasick automaton");

        Some(WhitelistSet { ac })
    }

    /// Return spans of whitelisted words found in text.
    pub fn find_protected_spans(&self, text: &str) -> Vec<(usize, usize)> {
        let text_lower = lowercase_same_offsets(text);
        let text_bytes = text_lower.as_bytes();
        let mut result = Vec::new();

        for mat in self.ac.find_iter(&text_lower) {
            if is_word_boundary(text_bytes, mat.start(), mat.end()) {
                result.push((mat.start(), mat.end()));
            }
        }
        result
    }
}

/// Check that a match is at word boundaries (not inside a larger word).
fn is_word_boundary(text: &[u8], start: usize, end: usize) -> bool {
    let before_ok = start == 0 || !is_word_char(text[start - 1]);
    let after_ok = end >= text.len() || !is_word_char(text[end]);
    before_ok && after_ok
}

fn is_word_char(b: u8) -> bool {
    b.is_ascii_alphanumeric() || b == b'_' || b == b'-' || b == b'\''
}

/// Parse a keyword file: one word per line, skip empty lines and comments (#).
pub fn parse_keyword_file(content: &str) -> Vec<String> {
    content
        .lines()
        .map(|l| l.trim())
        .filter(|l| !l.is_empty() && !l.starts_with('#'))
        .map(|l| l.to_string())
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_keyword_matching() {
        let words = vec![
            ("Jean".to_string(), PiiCategory::Person),
            ("Marie".to_string(), PiiCategory::Person),
        ];
        let ks = KeywordSet::build(words).unwrap();
        let spans = ks.find_spans("Bonjour Jean et Marie");
        assert_eq!(spans.len(), 2);
    }

    #[test]
    fn test_word_boundary() {
        let words = vec![("Jean".to_string(), PiiCategory::Person)];
        let ks = KeywordSet::build(words).unwrap();
        // "Jeanne" should NOT match "Jean" due to word boundary
        let spans = ks.find_spans("Bonjour Jeanne");
        assert_eq!(spans.len(), 0);
    }

    #[test]
    fn test_whitelist() {
        let ws = WhitelistSet::build(vec!["Parkinson".to_string()]).unwrap();
        let protected = ws.find_protected_spans("Maladie de Parkinson");
        assert_eq!(protected.len(), 1);
        assert_eq!(protected[0], (11, 20));
    }

    #[test]
    fn test_parse_keyword_file() {
        let content = "Jean\n# comment\nMarie\n\nPierre\n";
        let words = parse_keyword_file(content);
        assert_eq!(words, vec!["Jean", "Marie", "Pierre"]);
    }

    #[test]
    fn test_lowercase_same_offsets() {
        assert_eq!(lowercase_same_offsets("Dr MARTIN"), "dr martin");
        assert_eq!(lowercase_same_offsets("HÉLÈNE à Besançon"), "hélène à besançon");
        // Chars whose lowercase has another UTF-8 length are kept as is.
        assert_eq!(lowercase_same_offsets("586 \u{2126} É"), "586 \u{2126} é");
        assert_eq!(lowercase_same_offsets("\u{130}STANBUL"), "\u{130}stanbul");
    }

    #[test]
    fn test_offsets_after_length_changing_char() {
        let ks = KeywordSet::build(vec![("Hélène".to_string(), PiiCategory::Person)]).unwrap();
        let text = "586 \u{2126} Dr HÉLÈNE";
        let spans = ks.find_spans(text);
        assert_eq!(spans.len(), 1);
        assert_eq!(&text[spans[0].start..spans[0].end], "HÉLÈNE");

        let ws = WhitelistSet::build(vec!["Parkinson".to_string()]).unwrap();
        let text = "\u{130} Parkinson";
        let protected = ws.find_protected_spans(text);
        assert_eq!(protected.len(), 1);
        assert_eq!(&text[protected[0].0..protected[0].1], "Parkinson");
    }

    #[test]
    fn test_case_insensitive() {
        let words = vec![("jean".to_string(), PiiCategory::Person)];
        let ks = KeywordSet::build(words).unwrap();
        let spans = ks.find_spans("Bonjour JEAN et jean");
        assert_eq!(spans.len(), 2);
    }
}
