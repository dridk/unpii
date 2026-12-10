"""Tests for language selection (`lang=`)."""

import pytest

import unpii

TEXT = "Dr Martin, john.doe@example.org, +44 20 7946 0958, March 12, 2024"
EN = "Dr <PERSON>, <EMAIL>, <PHONE>, <DATE>"


def test_languages():
    assert unpii.languages() == ["fr", "en"]


def test_groups_default_is_french():
    assert unpii.groups() == unpii.groups("fr")
    assert "PERSON" in unpii.groups()


def test_groups_per_language():
    assert unpii.groups("en") == [
        "BIRTH_DATE", "DATE", "EMAIL", "IBAN", "LOCATION", "PERSON", "PHONE", "URL",
    ]
    assert set(unpii.groups("en")) < set(unpii.groups("fr"))


def test_default_language_is_french():
    assert unpii.anonymize(TEXT) == unpii.anonymize(TEXT, lang="fr")
    assert "Dr <PERSON>" in unpii.anonymize(TEXT)


def test_anonymize_english():
    assert unpii.anonymize(TEXT, lang="en") == EN
    assert unpii.anonymize(TEXT, lang="EN") == EN


def test_find_spans_english():
    spans = unpii.find_spans(TEXT, lang="en")
    assert [s.category for s in spans] == ["PERSON", "EMAIL", "PHONE", "DATE"]
    assert TEXT[spans[0].start:spans[0].end] == "Martin"


def test_anonymize_batch_english():
    assert unpii.anonymize_batch([TEXT, None], lang="en") == [EN, None]


def test_options_still_apply_with_lang():
    out = unpii.anonymize(TEXT, lang="en", ignore_groups=["PHONE", "PERSON"], mask=["doe"])
    assert out == "Dr Martin, <EMAIL>, +44 20 7946 0958, <DATE>"
    out = unpii.anonymize("project Zorglub, " + TEXT, lang="en", ignore_groups=["PHONE"], mask=["Zorglub"])
    assert out == "project <PII>, Dr <PERSON>, <EMAIL>, +44 20 7946 0958, <DATE>"


def test_english_iban_and_us_dates():
    text = "IBAN GB29 NWBK 6016 1331 9268 19, seen 03/25/2024 and 2024-03-25, call (415) 555-2671"
    assert unpii.anonymize(text, lang="en") == "IBAN <IBAN>, seen <DATE> and <DATE>, call <PHONE>"


def test_english_url_is_paranoid_only():
    text = "see https://example.org/a?b=1"
    assert unpii.anonymize(text, lang="en") == text
    assert unpii.anonymize(text, lang="en", mode="paranoid") == "see <URL>"


def en(text, **kwargs):
    return unpii.anonymize(text, lang="en", **kwargs)


class TestEnglishPerson:
    @pytest.mark.parametrize("text, expected", [
        ("Seen by Dr. Smith today", "Seen by Dr. <PERSON> today"),
        ("Seen by Dr Mary-Ann O'Brien today", "Seen by Dr <PERSON> today"),
        ("Mrs Jane Doe was admitted", "Mrs <PERSON> was admitted"),
        ("Referred by Prof. J. R. Hartley.", "Referred by Prof. <PERSON>."),
        ("Mr. Smith and Ms Jones", "Mr. <PERSON> and Ms <PERSON>"),
        ("Doctor Strange reviewed it", "Doctor <PERSON> reviewed it"),
    ])
    def test_title(self, text, expected):
        assert en(text) == expected

    @pytest.mark.parametrize("text", [
        "MS relapse last year",          # multiple sclerosis, not "Ms"
        "MR Imaging of the knee",        # magnetic resonance, not "Mr"
        "the dr said to rest",
        "Mr smith",                      # no capital: not taken as a name
        "I miss Paris in the spring",
    ])
    def test_title_false_positives(self, text):
        assert en(text) == text

    @pytest.mark.parametrize("text, expected", [
        ("Name: John Smith", "Name: <PERSON>"),
        ("Patient: Smith, John", "Patient: <PERSON>"),
        ("Patient Name: John A. Smith\nnext line", "Patient Name: <PERSON>\nnext line"),
        ("Name: John Smith DOB: 01/02/1980", "Name: <PERSON> DOB: <BIRTH_DATE>"),
        ("Last Name: Smith First Name: John", "Last Name: <PERSON> First Name: <PERSON>"),
        ("First Name: John Last Name: Smith", "First Name: <PERSON> Last Name: <PERSON>"),
        ("Surname: O'Neil  Age: 45", "Surname: <PERSON>  Age: 45"),
        ("MRN: 12 | Name: Jane Doe | Sex: F", "MRN: 12 | Name: <PERSON> | Sex: F"),
    ])
    def test_labelled_field(self, text, expected):
        assert en(text) == expected

    @pytest.mark.parametrize("text", [
        "Name: unknown",
        "Drug name: Aspirin",
        "Patient: stable overnight",
    ])
    def test_labelled_field_false_positives(self, text):
        assert en(text) == text

    def test_uppercase_surname_comma_firstname_is_paranoid(self):
        text = "seen with SMITH, John yesterday"
        assert en(text) == text
        assert en(text, mode="paranoid") == "seen with <PERSON> yesterday"


class TestEnglishLocation:
    @pytest.mark.parametrize("text, expected", [
        ("lives at 123 Main Street with family", "lives at <LOCATION> with family"),
        ("lives at 221B Baker St.", "lives at <LOCATION>"),
        ("Address: 1600 Pennsylvania Avenue NW, Washington, DC 20500",
         "Address: <LOCATION>"),
        ("45 West 21st Street, Apt 4B, New York, NY 10010 since May",
         "<LOCATION> since May"),
        ("12 Oak Tree Lane, Springfield, IL", "<LOCATION>"),
        ("moved to Springfield, IL 62704 last year", "moved to <LOCATION> last year"),
        ("mail to P.O. Box 1234 please", "mail to <LOCATION> please"),
        ("mail to PO Box 77", "mail to <LOCATION>"),
        ("at 5 West Way. Next visit", "at <LOCATION>. Next visit"),
        ("123 MAIN STREET", "<LOCATION>"),
        # "Dr" and "Ct" only count as street types inside a full address
        ("12 Oak Dr, Salem, OR 97301", "<LOCATION>"),
    ])
    def test_address(self, text, expected):
        assert en(text) == expected

    @pytest.mark.parametrize("text", [
        "took 3 steps along the road",
        "2 tablets twice a day",
        "walked 500 m on the street",
        "Glucose 110 mg/dl, BP 120/80",
        "seen in Clinic B, Room 12",
        "Vitamin D 1000 Units Dr. to review",
        "3 Chest CT scans",
        "2 Head Ct done",
    ])
    def test_address_false_positives(self, text):
        assert en(text) == text

    def test_street_without_number_is_paranoid(self):
        text = "lives on Baker Street near the park"
        assert en(text) == text
        assert en(text, mode="paranoid") == "lives on <LOCATION> near the park"


class TestEnglishBirthDate:
    @pytest.mark.parametrize("text, expected", [
        ("DOB: 01/02/1980", "DOB: <BIRTH_DATE>"),
        ("D.O.B. 1980-02-01", "D.O.B. <BIRTH_DATE>"),
        ("dob 1/2/80", "dob <BIRTH_DATE>"),
        ("Date of Birth: March 12, 1975", "Date of Birth: <BIRTH_DATE>"),
        ("Date of birth - 12 March 1975", "Date of birth - <BIRTH_DATE>"),
        ("Birthdate: 12th of Mar 1975", "Birthdate: <BIRTH_DATE>"),
        ("born on 03/12/1975 in Ohio", "born on <BIRTH_DATE> in Ohio"),
        ("She was born July 4th, 1990.", "She was born <BIRTH_DATE>."),
    ])
    def test_birth_date(self, text, expected):
        assert en(text) == expected

    def test_other_dates_stay_plain_dates(self):
        assert en("born healthy, seen 03/12/2024") == "born healthy, seen <DATE>"
        assert en("DOB unknown, seen 03/12/2024") == "DOB unknown, seen <DATE>"

    def test_ignore_birth_date_falls_back_to_date(self):
        assert en("DOB: 01/02/1980", ignore_groups=["BIRTH_DATE"]) == "DOB: <DATE>"


@pytest.mark.parametrize("call", [
    lambda: unpii.anonymize(TEXT, lang="xx"),
    lambda: unpii.find_spans(TEXT, lang="xx"),
    lambda: unpii.anonymize_batch([TEXT], lang="xx"),
    lambda: unpii.groups("xx"),
])
def test_unknown_language(call):
    with pytest.raises(ValueError, match=r'unknown language "xx" \(available: fr, en\)'):
        call()


def test_dataframe_english():
    pl = pytest.importorskip("polars")
    df = pl.DataFrame({"text": [TEXT, None]})
    assert unpii.anonymize_dataframe(df, "text", lang="en")["text"].to_list() == [EN, None]
    assert unpii.anonymize_series(df["text"], lang="en").to_list() == [EN, None]
    assert unpii.anonymize_dataframe(df, "text")["text"].to_list()[0] == unpii.anonymize(TEXT)
