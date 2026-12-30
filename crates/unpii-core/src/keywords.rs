use aho_corasick::{AhoCorasick, AhoCorasickBuilder, MatchKind};
use crate::category::PiiCategory;
use crate::span::Span;
use std::collections::HashSet;

/// A compiled keyword set for blacklist or whitelist matching.
pub struct KeywordSet {
    ac: AhoCorasick,
    /// Parallel vec: entries[pattern_id] gives the category
    categories: Vec<PiiCategory>,
    /// Parallel vec: true when the keyword is also an ordinary word of the
    /// language ("bonne", "passage"), so a capital letter at the start of a
    /// sentence does not make it a proper noun.
    common: Vec<bool>,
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
    /// Words are lowercased for case-insensitive matching. `common_words`
    /// (lowercase) are the keywords that are also ordinary words.
    pub fn build(words: Vec<(String, PiiCategory)>, common_words: &HashSet<String>) -> Option<Self> {
        if words.is_empty() {
            return None;
        }
        let patterns: Vec<String> = words.iter().map(|(w, _)| lowercase_same_offsets(w)).collect();
        let common: Vec<bool> = patterns.iter().map(|p| common_words.contains(p)).collect();
        let categories: Vec<PiiCategory> = words.into_iter().map(|(_, c)| c).collect();

        let ac = AhoCorasickBuilder::new()
            .match_kind(MatchKind::LeftmostLongest)
            .ascii_case_insensitive(true)
            .build(&patterns)
            .expect("Failed to build Aho-Corasick automaton");

        Some(KeywordSet { ac, categories, common })
    }

    /// Find all keyword matches in text, checking word boundaries.
    ///
    /// In paranoid mode the match is case-insensitive. Otherwise a keyword is a
    /// proper noun only when written with a capital letter ("Dupont", "DUPONT",
    /// not "dupont"), and a keyword that is also an ordinary word is skipped at
    /// the start of a sentence, where every word is capitalized.
    pub fn find_spans(&self, text: &str, paranoid: bool) -> Vec<Span> {
        let mut spans = Vec::new();
        let text_lower = lowercase_same_offsets(text);

        for mat in self.ac.find_iter(&text_lower) {
            let start = mat.start();
            let end = mat.end();

            // Check word boundaries; a keyword that is one part of a hyphenated
            // word (MARTIN in MARTIN-DUPONT) masks the whole word.
            let Some((start, end)) = hyphenated_word_span(&text_lower, start, end) else {
                continue;
            };

            if !paranoid {
                if !starts_uppercase(&text[mat.start()..]) && !starts_uppercase(&text[start..]) {
                    continue;
                }
                if self.common[mat.pattern().as_usize()] && is_sentence_start(text, start) {
                    continue;
                }
            }

            let cat = self.categories[mat.pattern().as_usize()].clone();
            // Paranoid: a known name takes the capitalized words that follow it
            // ("Yolann Metivier", "Roger B."). The name alone is kept as its own
            // span: when the whitelist rejects the extended one ("Marie-Louise
            // Bouchard", Bouchard being a medical eponym), the name stays masked.
            if paranoid && cat == PiiCategory::Person {
                let extended = extend_right_over_names(text, end, 2);
                if extended > end {
                    spans.push(Span::new(start, extended, cat.clone()));
                }
            }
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
        let mut result = Vec::new();

        for mat in self.ac.find_iter(&text_lower) {
            // `-` separates words here too, so that "Charcot" protects "Charcot-Marie-Tooth".
            if is_word_boundary(&text_lower, mat.start(), mat.end()) {
                result.push((mat.start(), mat.end()));
            }
        }
        result
    }
}

/// Check that a match is at word boundaries (not inside a larger word).
/// A hyphen counts as a boundary: "martin" is a word of "martin-dupont".
/// Accented letters are letters: "paule" is not a word of "épaule".
/// An elided article is not part of the word: "Anita" is a word of "d'Anita".
pub(crate) fn is_word_boundary(text: &str, start: usize, end: usize) -> bool {
    let before_ok = text[..start].chars().next_back().map_or(true, |c| !is_word_char(c))
        || follows_elision(&text[..start]);
    let after_ok = text[end..].chars().next().map_or(true, |c| !is_word_char(c));
    before_ok && after_ok
}

/// Word-boundary check for blacklist keywords, where `-` also separates words.
///
/// Returns `None` when `start..end` is inside a larger word. Otherwise returns
/// the span extended over the letter-only parts joined to it by hyphens:
/// `martin` in `martin-dupont` gives the whole `martin-dupont`.
fn hyphenated_word_span(text: &str, start: usize, end: usize) -> Option<(usize, usize)> {
    if !is_word_boundary(text, start, end) {
        return None;
    }

    // Extend right over "-letters" groups.
    let mut new_end = end;
    while let Some(rest) = text[new_end..].strip_prefix('-') {
        let letters: usize = rest
            .chars()
            .take_while(|c| c.is_alphabetic())
            .map(char::len_utf8)
            .sum();
        if letters == 0 {
            break;
        }
        new_end += 1 + letters;
    }

    // Extend left over "letters-" groups.
    let mut new_start = start;
    while let Some(rest) = text[..new_start].strip_suffix('-') {
        let letters: usize = rest
            .chars()
            .rev()
            .take_while(|c| c.is_alphabetic())
            .map(char::len_utf8)
            .sum();
        if letters == 0 {
            break;
        }
        new_start -= 1 + letters;
    }

    Some((new_start, new_end))
}

/// True when `before` ends with a one-letter elision: "d'", "l'", "qu'" is not one.
fn follows_elision(before: &str) -> bool {
    let mut chars = before.chars().rev();
    chars.next() == Some('\'')
        && chars.next().is_some_and(char::is_alphabetic)
        && chars.next().map_or(true, |c| !is_word_char(c))
}

fn is_name_char(c: char) -> bool {
    c.is_alphabetic() || c == '-' || c == '\'' || c == '’'
}

/// Extend `end` over up to `max_words` following capitalized words or initials,
/// separated by spaces on the same line: "Yolann| Metivier", "Roger| B.".
pub(crate) fn extend_right_over_names(text: &str, mut end: usize, max_words: usize) -> usize {
    for _ in 0..max_words {
        let rest = &text[end..];
        let blanks = rest.len() - rest.trim_start_matches([' ', '\t']).len();
        if blanks == 0 {
            break;
        }
        let word = &rest[blanks..];
        if !starts_uppercase(word) {
            break;
        }
        let len: usize = word.chars().take_while(|c| is_name_char(*c)).map(char::len_utf8).sum();
        let letters = word[..len].chars().count();
        if letters >= 2 {
            end += blanks + len;
        } else if word[len..].starts_with('.') {
            end += blanks + len + 1;
        } else {
            break;
        }
    }
    end
}

/// Extend `start` over the all-uppercase word before it, separated by spaces
/// on the same line: "SCHUTZ |Sacha", "LE-GALL |Marie". At least two letters,
/// and the word must not be the end of a longer one ("A12ZZYX").
pub(crate) fn extend_left_over_uppercase_name(text: &str, start: usize) -> usize {
    let before = text[..start].trim_end_matches([' ', '\t']);
    if before.len() == start {
        return start;
    }
    let len: usize = before.chars().rev().take_while(|c| is_name_char(*c)).map(char::len_utf8).sum();
    let word = &before[before.len() - len..];
    let letters = word.chars().filter(|c| c.is_alphabetic()).count();
    let all_uppercase = word.chars().all(|c| !c.is_alphabetic() || c.is_uppercase());
    let starts_word = before[..before.len() - len].chars().next_back().map_or(true, |c| !is_word_char(c));
    if letters >= 2 && all_uppercase && starts_uppercase(word) && starts_word {
        before.len() - len
    } else {
        start
    }
}

fn starts_uppercase(text: &str) -> bool {
    text.chars().next().is_some_and(char::is_uppercase)
}

/// True when the word at `pos` opens a sentence or a line: nothing before it,
/// or the previous visible character ends a sentence or introduces a list item.
fn is_sentence_start(text: &str, pos: usize) -> bool {
    let is_blank = |c: char| c == ' ' || c == '\t' || c == '\u{a0}';
    let before = text[..pos].trim_end_matches(is_blank);
    match before.chars().next_back() {
        None => true,
        Some('.' | '!' | '?' | ':' | ';' | '\n' | '\r') => true,
        // Bullet at the start of a line: "- Passage IDE"
        Some(c @ ('-' | '*' | '•' | '–' | '—')) => {
            let line = before[..before.len() - c.len_utf8()].trim_end_matches(is_blank);
            line.chars().next_back().map_or(true, |c| c == '\n' || c == '\r')
        }
        Some(_) => false,
    }
}

fn is_word_char(c: char) -> bool {
    c.is_alphanumeric() || c == '_' || c == '\''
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
        let ks = KeywordSet::build(words, &HashSet::new()).unwrap();
        let spans = ks.find_spans("Bonjour Jean et Marie", false);
        assert_eq!(spans.len(), 2);
    }

    #[test]
    fn test_word_boundary() {
        let words = vec![("Jean".to_string(), PiiCategory::Person)];
        let ks = KeywordSet::build(words, &HashSet::new()).unwrap();
        // "Jeanne" should NOT match "Jean" due to word boundary
        let spans = ks.find_spans("Bonjour Jeanne", false);
        assert_eq!(spans.len(), 0);
    }

    #[test]
    fn test_keyword_in_hyphenated_word_masks_whole_word() {
        let ks = KeywordSet::build(vec![("Martin".to_string(), PiiCategory::Person)], &HashSet::new()).unwrap();
        for (text, expected) in [
            ("vu MARTIN-DUPONT ce jour", "MARTIN-DUPONT"),
            ("vu Dupont-Martin ce jour", "Dupont-Martin"),
            ("vu Lévy-Martin-Dupont ce jour", "Lévy-Martin-Dupont"),
            ("vu Martin-12 ce jour", "Martin"),
            ("vu Martin- ce jour", "Martin"),
        ] {
            let spans = ks.find_spans(text, false);
            assert_eq!(spans.len(), 1, "{text}");
            assert_eq!(&text[spans[0].start..spans[0].end], expected);
        }
        // Still not matched inside a larger word.
        assert!(ks.find_spans("Martinez et Saint-Martine", false).is_empty());
    }

    #[test]
    fn test_accented_letter_is_not_a_boundary() {
        let ks = KeywordSet::build(vec![("Paule".to_string(), PiiCategory::Person)], &HashSet::new()).unwrap();
        assert!(ks.find_spans("douleur de l'épaule", false).is_empty());
        assert!(ks.find_spans("Pauleé", false).is_empty());
        assert_eq!(ks.find_spans("vu « Paule »", false).len(), 1);
    }

    #[test]
    fn test_whitelist() {
        let ws = WhitelistSet::build(vec!["Parkinson".to_string()]).unwrap();
        let protected = ws.find_protected_spans("Maladie de Parkinson");
        assert_eq!(protected.len(), 1);
        assert_eq!(protected[0], (11, 20));
    }

    #[test]
    fn test_whitelist_word_inside_hyphenated_word() {
        let ws = WhitelistSet::build(vec!["Charcot".to_string()]).unwrap();
        assert_eq!(ws.find_protected_spans("Charcot-Marie-Tooth"), vec![(0, 7)]);
        assert!(ws.find_protected_spans("Charcotin").is_empty());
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
        let ks = KeywordSet::build(vec![("Hélène".to_string(), PiiCategory::Person)], &HashSet::new()).unwrap();
        let text = "586 \u{2126} Dr HÉLÈNE";
        let spans = ks.find_spans(text, false);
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
        let ks = KeywordSet::build(words, &HashSet::new()).unwrap();
        let spans = ks.find_spans("Bonjour JEAN et jean", true);
        assert_eq!(spans.len(), 2);
    }

    #[test]
    fn test_elided_article_is_a_boundary() {
        let ks = KeywordSet::build(vec![("Anita".to_string(), PiiCategory::Person)], &HashSet::new()).unwrap();
        let text = "hospitalisation d'Anita ce jour";
        let spans = ks.find_spans(text, false);
        assert_eq!(spans.len(), 1);
        assert_eq!(&text[spans[0].start..spans[0].end], "Anita");
        assert!(ks.find_spans("vu aujourd'Anita", false).is_empty());
    }

    #[test]
    fn test_paranoid_name_takes_capitalized_neighbours() {
        let ks = KeywordSet::build(vec![("Roger".to_string(), PiiCategory::Person)], &HashSet::new()).unwrap();
        for (text, expected) in [
            ("vu Roger Zzyx ce jour", "Roger Zzyx"),
            ("vu Roger B. ce jour", "Roger B."),
            ("vu Roger ce jour", "Roger"),
            ("vu Roger\nConclusion", "Roger"),
        ] {
            // The extended span comes first, then the name alone (kept for the
            // case where the whitelist rejects the extension).
            let spans = ks.find_spans(text, true);
            let found: Vec<&str> = spans.iter().map(|s| &text[s.start..s.end]).collect();
            assert_eq!(found[0], expected, "{text}");
            assert_eq!(*found.last().unwrap(), "Roger", "{text}");
            assert_eq!(found.len(), if expected == "Roger" { 1 } else { 2 }, "{text}");
        }
        // In standard the keyword match is the word alone: the engine extends it.
        let text = "vu Roger Zzyx ce jour";
        let spans = ks.find_spans(text, false);
        assert_eq!(&text[spans[0].start..spans[0].end], "Roger");
    }

    #[test]
    fn test_standard_needs_a_capital_letter() {
        let ks = KeywordSet::build(vec![("jean".to_string(), PiiCategory::Person)], &HashSet::new()).unwrap();
        let text = "vu JEAN, Jean et jean";
        let spans = ks.find_spans(text, false);
        let found: Vec<&str> = spans.iter().map(|s| &text[s.start..s.end]).collect();
        assert_eq!(found, ["JEAN", "Jean"]);
    }

    #[test]
    fn test_common_word_is_skipped_at_sentence_start() {
        let common: HashSet<String> = ["bonne".to_string()].into();
        let words = vec![
            ("Bonne".to_string(), PiiCategory::Person),
            ("Dupont".to_string(), PiiCategory::Person),
        ];
        let ks = KeywordSet::build(words, &common).unwrap();
        for text in ["Bonne évolution", "Apyrétique. Bonne évolution", "Suites :\n- Bonne évolution", "Conclusion : Bonne évolution"] {
            assert!(ks.find_spans(text, false).is_empty(), "{text}");
            assert_eq!(ks.find_spans(text, true).len(), 1, "{text}");
        }
        // A capital letter inside a sentence is a proper noun.
        assert_eq!(ks.find_spans("vue par Bonne ce jour", false).len(), 1);
        assert_eq!(ks.find_spans("suivi - Bonne ce jour", false).len(), 1);
        // A keyword that is not an ordinary word is kept at sentence start.
        assert_eq!(ks.find_spans("Dupont est sorti.", false).len(), 1);
    }
}
