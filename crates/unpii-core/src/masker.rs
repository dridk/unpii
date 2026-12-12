use crate::category::PiiCategory;
use crate::span::Span;
use std::collections::HashMap;

#[derive(Debug, Clone, PartialEq)]
pub enum MaskMode {
    Stars,
    Placeholder,
}

impl MaskMode {
    pub fn from_str(s: &str) -> Self {
        match s {
            "stars" | "*" => MaskMode::Stars,
            _ => MaskMode::Placeholder,
        }
    }
}

impl Default for MaskMode {
    fn default() -> Self {
        MaskMode::Placeholder
    }
}

/// Apply masking to text given resolved (non-overlapping, sorted) spans.
///
/// A span whose category is in `replacements` is replaced by that text, the
/// others follow `mode`. Neighbouring spans of a replaced category separated
/// only by spaces get a single replacement ("Jean Dupont" in two spans gives
/// "Dupont", not "Dupont Dupont").
pub fn apply_mask(
    text: &str,
    spans: &[Span],
    mode: &MaskMode,
    replacements: &HashMap<PiiCategory, String>,
) -> String {
    let mut result = String::with_capacity(text.len());
    let mut pos = 0;
    let mut i = 0;

    while i < spans.len() {
        let span = &spans[i];
        let replacement = replacements.get(&span.category);
        let mut end = span.end;
        if replacement.is_some() {
            while let Some(next) = spans.get(i + 1) {
                if next.category != span.category || !is_blank(&text[end..next.start]) {
                    break;
                }
                end = next.end;
                i += 1;
            }
        }

        result.push_str(&text[pos..span.start]);
        match (replacement, mode) {
            (Some(replacement), _) => result.push_str(replacement),
            (None, MaskMode::Stars) => result.push_str("*****"),
            (None, MaskMode::Placeholder) => result.push_str(span.category.placeholder()),
        }
        pos = end;
        i += 1;
    }

    result.push_str(&text[pos..]);
    result
}

/// Only spaces or tabs (or nothing): the two spans are on the same line.
fn is_blank(gap: &str) -> bool {
    gap.chars().all(|c| c == ' ' || c == '\t' || c == '\u{a0}')
}

#[cfg(test)]
mod tests {
    use super::*;

    fn none() -> HashMap<PiiCategory, String> {
        HashMap::new()
    }

    fn with(pairs: &[(PiiCategory, &str)]) -> HashMap<PiiCategory, String> {
        pairs.iter().map(|(c, s)| (c.clone(), s.to_string())).collect()
    }

    #[test]
    fn test_placeholder_mask() {
        let spans = vec![Span::new(0, 4, PiiCategory::Person)];
        let result = apply_mask("Jean Dupont", &spans, &MaskMode::Placeholder, &none());
        assert_eq!(result, "<PERSON> Dupont");
    }

    #[test]
    fn test_stars_mask() {
        let spans = vec![Span::new(0, 4, PiiCategory::Person)];
        let result = apply_mask("Jean Dupont", &spans, &MaskMode::Stars, &none());
        assert_eq!(result, "***** Dupont");
    }

    #[test]
    fn test_multiple_spans() {
        let spans = vec![
            Span::new(0, 4, PiiCategory::Person),
            Span::new(5, 11, PiiCategory::Person),
        ];
        let result = apply_mask("Jean Dupont est ici", &spans, &MaskMode::Placeholder, &none());
        assert_eq!(result, "<PERSON> <PERSON> est ici");
    }

    #[test]
    fn replacement_takes_over_the_mode_for_its_category_only() {
        // "Dr Martin à Lyon"
        let text = "Dr Martin à Lyon";
        let spans = vec![
            Span::new(3, 9, PiiCategory::Person),
            Span::new(13, 17, PiiCategory::Location),
        ];
        let repl = with(&[(PiiCategory::Person, "Dupont")]);
        assert_eq!(apply_mask(text, &spans, &MaskMode::Placeholder, &repl), "Dr Dupont à <LOCATION>");
        assert_eq!(apply_mask(text, &spans, &MaskMode::Stars, &repl), "Dr Dupont à *****");
    }

    #[test]
    fn neighbouring_replaced_spans_get_one_replacement() {
        let spans = vec![
            Span::new(0, 4, PiiCategory::Person),
            Span::new(5, 11, PiiCategory::Person),
            Span::new(13, 17, PiiCategory::Person),
        ];
        let repl = with(&[(PiiCategory::Person, "Dupont")]);
        let result = apply_mask("Jean Martin \tPaul est ici", &spans, &MaskMode::Placeholder, &repl);
        assert_eq!(result, "Dupont est ici");
    }

    #[test]
    fn no_merge_across_a_newline_a_comma_or_another_category() {
        let repl = with(&[(PiiCategory::Person, "Dupont"), (PiiCategory::Location, "Paris")]);
        let spans = vec![
            Span::new(0, 4, PiiCategory::Person),
            Span::new(5, 9, PiiCategory::Person),
            Span::new(11, 15, PiiCategory::Person),
            Span::new(16, 20, PiiCategory::Location),
        ];
        let result = apply_mask("Jean\nPaul, Anne Lyon", &spans, &MaskMode::Placeholder, &repl);
        assert_eq!(result, "Dupont\nDupont, Dupont Paris");
    }

    #[test]
    fn custom_category_and_empty_replacement() {
        let pii = PiiCategory::Custom("PII".to_string());
        let spans = vec![Span::new(0, 3, pii.clone()), Span::new(4, 7, PiiCategory::Person)];
        let repl = with(&[(pii, "X"), (PiiCategory::Person, "")]);
        assert_eq!(apply_mask("abc def ghi", &spans, &MaskMode::Placeholder, &repl), "X  ghi");
    }

    #[test]
    fn text_around_multibyte_characters_is_kept() {
        let text = "é Zoé à l’hôpital";
        let start = text.find("Zoé").unwrap();
        let spans = vec![Span::new(start, start + "Zoé".len(), PiiCategory::Person)];
        let repl = with(&[(PiiCategory::Person, "Dupont")]);
        assert_eq!(apply_mask(text, &spans, &MaskMode::Placeholder, &repl), "é Dupont à l’hôpital");
    }
}
