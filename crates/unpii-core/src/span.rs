use crate::category::PiiCategory;

#[derive(Debug, Clone)]
pub struct Span {
    pub start: usize,
    pub end: usize,
    pub category: PiiCategory,
}

impl Span {
    pub fn new(start: usize, end: usize, category: PiiCategory) -> Self {
        Self { start, end, category }
    }

    pub fn len(&self) -> usize {
        self.end - self.start
    }
}

/// Merge overlapping spans: the result covers every detected character.
///
/// Two spans that overlap become one span over their union, with the category
/// of the longest (same length: the more specific category, lower priority
/// value). A detection is never dropped because a neighbour started earlier:
/// "M. Gérard" and "Gérard Fernandes" give "M. Gérard Fernandes".
pub fn resolve_overlaps(spans: &mut Vec<Span>) -> Vec<Span> {
    if spans.is_empty() {
        return Vec::new();
    }

    // Sort by: start asc, length desc, priority asc (more specific wins)
    spans.sort_by(|a, b| {
        a.start
            .cmp(&b.start)
            .then(b.len().cmp(&a.len()))
            .then(a.category.priority().cmp(&b.category.priority()))
    });

    // (merged span, length and priority of the span that gave its category)
    let mut result: Vec<(Span, usize, u8)> = Vec::new();
    for span in spans.drain(..) {
        let (len, priority) = (span.len(), span.category.priority());
        if let Some((last, best_len, best_priority)) = result.last_mut() {
            if span.start < last.end {
                if len > *best_len || (len == *best_len && priority < *best_priority) {
                    last.category = span.category;
                    *best_len = len;
                    *best_priority = priority;
                }
                last.end = last.end.max(span.end);
                continue;
            }
        }
        result.push((span, len, priority));
    }
    result.into_iter().map(|(span, _, _)| span).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_no_overlap() {
        let mut spans = vec![
            Span::new(0, 5, PiiCategory::Person),
            Span::new(10, 15, PiiCategory::Email),
        ];
        let resolved = resolve_overlaps(&mut spans);
        assert_eq!(resolved.len(), 2);
    }

    #[test]
    fn test_overlap_keeps_longest() {
        let mut spans = vec![
            Span::new(0, 10, PiiCategory::Person),
            Span::new(5, 8, PiiCategory::Email),
        ];
        let resolved = resolve_overlaps(&mut spans);
        assert_eq!(resolved.len(), 1);
        assert_eq!(resolved[0].end, 10);
    }

    #[test]
    fn test_partial_overlap_is_merged() {
        let mut spans = vec![
            Span::new(0, 9, PiiCategory::Email),
            Span::new(3, 19, PiiCategory::Person),
        ];
        let resolved = resolve_overlaps(&mut spans);
        assert_eq!(resolved.len(), 1);
        assert_eq!((resolved[0].start, resolved[0].end), (0, 19));
        assert_eq!(resolved[0].category, PiiCategory::Person);
    }

    #[test]
    fn test_same_extent_person_beats_location() {
        for order in [[PiiCategory::Person, PiiCategory::Location], [PiiCategory::Location, PiiCategory::Person]] {
            let mut spans: Vec<Span> = order.into_iter().map(|c| Span::new(0, 5, c)).collect();
            let resolved = resolve_overlaps(&mut spans);
            assert_eq!(resolved.len(), 1);
            assert_eq!(resolved[0].category, PiiCategory::Person);
        }
    }
}
