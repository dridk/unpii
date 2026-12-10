use serde::{Deserialize, Serialize};
use std::fmt;

#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
pub enum PiiCategory {
    Person,
    Email,
    Date,
    BirthDate,
    Location,
    Phone,
    ZipCode,
    Ssn,
    Iban,
    Custom(String),
}

impl PiiCategory {
    pub fn placeholder(&self) -> &str {
        match self {
            PiiCategory::Person => "<PERSON>",
            PiiCategory::Email => "<EMAIL>",
            PiiCategory::Date => "<DATE>",
            PiiCategory::BirthDate => "<BIRTH_DATE>",
            PiiCategory::Location => "<LOCATION>",
            PiiCategory::Phone => "<PHONE>",
            PiiCategory::ZipCode => "<ZIP_CODE>",
            PiiCategory::Ssn => "<SSN>",
            PiiCategory::Iban => "<IBAN>",
            PiiCategory::Custom(s) => {
                // We leak a string here but it's only called for static labels
                // In practice, custom categories are few and long-lived
                Box::leak(format!("<{}>", s).into_boxed_str())
            }
        }
    }

    /// Bare label, as written in rules.yaml ("PERSON", "BIRTH_DATE", "URL").
    pub fn label(&self) -> String {
        match self {
            PiiCategory::Custom(s) => s.clone(),
            other => other.placeholder().trim_matches(|c| c == '<' || c == '>').to_string(),
        }
    }

    /// Priority for overlap resolution: lower = higher priority.
    /// More specific categories (BIRTHDATE) beat generic ones (DATE).
    pub fn priority(&self) -> u8 {
        match self {
            PiiCategory::BirthDate => 0,
            PiiCategory::Ssn => 1,
            PiiCategory::Iban => 1,
            PiiCategory::Email => 1,
            PiiCategory::Phone => 1,
            // Person beats Location: many words are both a name and a city
            // (Paris, Albert, François...), the choice must not depend on load order.
            PiiCategory::Person => 2,
            PiiCategory::Location => 3,
            PiiCategory::ZipCode => 3,
            PiiCategory::Date => 4,
            PiiCategory::Custom(_) => 5,
        }
    }

    pub fn from_label(label: &str) -> PiiCategory {
        match label.to_uppercase().as_str() {
            "PERSON" => PiiCategory::Person,
            "EMAIL" => PiiCategory::Email,
            "DATE" => PiiCategory::Date,
            "BIRTH_DATE" => PiiCategory::BirthDate,
            "LOCATION" => PiiCategory::Location,
            "PHONE" => PiiCategory::Phone,
            "ZIP_CODE" => PiiCategory::ZipCode,
            "SSN" => PiiCategory::Ssn,
            "IBAN" => PiiCategory::Iban,
            other => PiiCategory::Custom(other.to_string()),
        }
    }
}

impl fmt::Display for PiiCategory {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.placeholder())
    }
}
