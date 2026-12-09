"""Tests for unpii regex patterns — dates, birthdate, email, spans."""

import unpii
import pytest


def spans(text, mode="standard"):
    return [(text[s.start:s.end], s.category) for s in unpii.find_spans(text, mode=mode)]


def categories(text, mode="standard"):
    return [s.category for s in unpii.find_spans(text, mode=mode)]


# ── EMAIL ────────────────────────────────────────────────────────────────────


class TestEmail:
    def test_simple_email(self):
        assert spans("contact: user@gmail.com ok") == [("user@gmail.com", "EMAIL")]

    def test_email_with_dots(self):
        assert spans("a.b.c@test.fr") == [("a.b.c@test.fr", "EMAIL")]

    def test_single_char_local(self):
        assert spans("B@tutanota.com") == [("B@tutanota.com", "EMAIL")]

    def test_dots_before_email_not_captured(self):
        """Dots before local part should not be included."""
        result = spans("...B@tutanota.com end")
        assert len(result) == 1
        assert result[0][0] == "B@tutanota.com"

    def test_email_paranoid(self):
        assert "EMAIL" in categories("foo@bar", mode="paranoid")


# ── URL ──────────────────────────────────────────────────────────────────────


class TestUrl:
    def test_https(self):
        assert spans("voir https://example.com/page fin", mode="paranoid") == [
            ("https://example.com/page", "URL")
        ]

    def test_http(self):
        assert spans("lien http://test.fr/doc.pdf ici", mode="paranoid") == [
            ("http://test.fr/doc.pdf", "URL")
        ]

    def test_not_in_standard(self):
        assert spans("voir https://example.com fin") == []


# ── LOCATION ─────────────────────────────────────────────────────────────────


class TestLocation:
    def test_standard_with_number(self):
        assert spans("12 rue de la Paix") == [("12 rue de la Paix", "LOCATION")]

    def test_paranoid_without_number(self):
        assert spans("Rue Perronnière", mode="paranoid") == [("Rue Perronnière", "LOCATION")]

    def test_paranoid_chemin(self):
        assert spans("Chemin de Piscop", mode="paranoid") == [("Chemin de Piscop", "LOCATION")]

    def test_paranoid_boulevard(self):
        assert spans("Boulevard Saint-Germain", mode="paranoid") == [("Boulevard Saint-Germain", "LOCATION")]

    def test_no_number_not_in_standard(self):
        """Without a number, should not match in standard mode."""
        assert spans("Rue Perronnière") == []


# ── PHONE ────────────────────────────────────────────────────────────────────


class TestPhone:
    def test_fr_standard(self):
        assert spans("tel: 06 12 34 56 78") == [("06 12 34 56 78", "PHONE")]

    def test_fr_plus33(self):
        assert spans("tel: +33 6 12 34 56 78") == [("+33 6 12 34 56 78", "PHONE")]

    def test_international_paranoid(self):
        assert spans("+15-210.298-5684", mode="paranoid") == [("+15-210.298-5684", "PHONE")]

    def test_international_paranoid_2(self):
        assert spans("call +87 56 422-8133 now", mode="paranoid") == [("+87 56 422-8133", "PHONE")]

    def test_international_paranoid_3(self):
        assert spans("num +33 63.728-6394 fin", mode="paranoid") == [("+33 63.728-6394", "PHONE")]

    def test_short_no_match_paranoid(self):
        """Too few digits should not match."""
        assert spans("+3 123", mode="paranoid") == []

    def test_international_not_in_standard(self):
        """International format should not match in standard mode."""
        assert spans("+87 56 422-8133") == []


# ── DATE ─────────────────────────────────────────────────────────────────────


class TestDate:
    def test_dd_mm_yyyy(self):
        assert spans("le 12/03/1980 ok") == [("12/03/1980", "DATE")]

    def test_dd_mm_yy(self):
        assert spans("le 12/03/80 ok") == [("12/03/80", "DATE")]

    def test_literal_month(self):
        assert spans("le 8 juillet 2020 fin") == [("8 juillet 2020", "DATE")]

    def test_ordinal_day(self):
        assert spans("le 23e avril 1948 fin") == [("23e avril 1948", "DATE")]

    def test_month_day_comma_year(self):
        assert spans("le septembre 29, 2000 fin") == [("septembre 29, 2000", "DATE")]

    def test_month_ordinal_day_comma_year(self):
        assert spans("le mars 11e, 1965 fin") == [("mars 11e, 1965", "DATE")]

    def test_month_slash_yy(self):
        assert spans("en juin/47 ok") == [("juin/47", "DATE")]

    def test_month_slash_yy_long(self):
        assert spans("en novembre/70 ok") == [("novembre/70", "DATE")]

    def test_iso_date(self):
        assert spans("date 2020-03-20 fin") == [("2020-03-20", "DATE")]

    def test_iso_timestamp(self):
        assert spans("date 2002-07-25T00:00:00 fin") == [("2002-07-25T00:00:00", "DATE")]

    def test_month_year(self):
        assert spans("en février 2020 ok") == [("février 2020", "DATE")]

    def test_day_month_no_year(self):
        assert spans("le 20 mars prochain") == [("20 mars", "DATE")]


# ── BIRTHDATE ────────────────────────────────────────────────────────────────


class TestBirthdate:
    """BIRTHDATE and DATE overlap — both categories are acceptable."""

    def test_nee_le_dd_mm_yyyy(self):
        result = spans("née le 12/03/1980 ok")
        assert result[0][0] == "12/03/1980"
        assert result[0][1] in ("BIRTH_DATE", "DATE")

    def test_ne_le_literal_month(self):
        result = spans("né le 3 janvier 2020 fin")
        assert result[0][0] == "3 janvier 2020"

    def test_ne_le_ordinal(self):
        result = spans("né le 23e avril 1948 fin")
        assert result[0][0] == "23e avril 1948"

    def test_ne_le_month_first(self):
        result = spans("née le septembre 29, 2000 fin")
        assert result[0][0] == "septembre 29, 2000"

    def test_ne_le_month_slash_yy(self):
        result = spans("né le juin/47 fin")
        assert result[0][0] == "juin/47"

    def test_ne_le_iso_timestamp(self):
        result = spans("née le 2002-07-25T00:00:00 fin")
        assert result[0][0] == "2002-07-25T00:00:00"

    def test_date_de_naissance_dd_mm_yyyy(self):
        result = spans("Date de naissance: 05/05/1959 fin")
        assert result[0][0] == "05/05/1959"

    def test_date_de_naissance_literal(self):
        result = spans("Date de naissance: mars 11e, 1965 fin")
        assert result[0][0] == "mars 11e, 1965"

    def test_date_de_naissance_month_slash(self):
        result = spans("Date de naissance: décembre/04 fin")
        assert result[0][0] == "décembre/04"

    def test_date_de_naissance_iso(self):
        result = spans("Date de naissance: 2002-07-25T00:00:00 fin")
        assert result[0][0] == "2002-07-25T00:00:00"


# ── CHAR OFFSETS (UTF-8 correctness) ─────────────────────────────────────────


class TestCharOffsets:
    def test_accent_before_email(self):
        text = "né test@x.com fin"
        result = unpii.find_spans(text)
        assert len(result) == 1
        s = result[0]
        assert text[s.start:s.end] == "test@x.com"

    def test_multiple_accents(self):
        text = "éàü le 12/03/2020 fin"
        result = unpii.find_spans(text)
        assert len(result) == 1
        s = result[0]
        assert text[s.start:s.end] == "12/03/2020"

    def test_emoji_offset(self):
        text = "hello 😀 user@test.com fin"
        result = unpii.find_spans(text)
        assert len(result) == 1
        s = result[0]
        assert text[s.start:s.end] == "user@test.com"


# ── Offsets after a char whose lowercase changes UTF-8 length ────────────────


class TestCaseOffsets:
    """U+2126 OHM SIGN is 3 bytes, its lowercase is 2: masks must not shift."""

    def test_ohm_sign_does_not_shift_mask(self):
        assert unpii.anonymize("586 \u2126 Dr Hélène Martin") == "586 \u2126 Dr <PERSON>"

    def test_ohm_sign_does_not_panic(self):
        assert unpii.anonymize("\u2126\u2126 é Besançon") == "\u2126\u2126 é <LOCATION>"

    def test_dotted_capital_i_does_not_panic(self):
        assert unpii.anonymize("\u0130 Besançon") == "\u0130 <LOCATION>"

    def test_ohm_sign_before_custom_mask_word(self):
        assert unpii.anonymize("\u2126 é", mask=["é"]) == "\u2126 <PII>"

    def test_batch_with_ohm_sign(self):
        out = unpii.anonymize_batch(["Dr Martin", "586 \u2126 \u2126 é Besançon"])
        assert out[1] == "586 \u2126 \u2126 é <LOCATION>"


# ── Words present in both the names and the cities lists ─────────────────────


class TestPersonBeatsLocation:
    def test_word_in_names_and_cities_is_person(self):
        assert unpii.anonymize("vu à Paris") == "vu à <PERSON>"
        assert unpii.anonymize("M. François") == "M. <PERSON>"

    def test_city_only_stays_location(self):
        assert unpii.anonymize("vu à Besançon") == "vu à <LOCATION>"


# ── Labelled fields: "NOM : xxx", "PRENOM : xxx" (issue #10) ─────────────────


class TestLabelledName:
    @pytest.mark.parametrize("text,expected", [
        ("NOM : TRUCMUCHE", "NOM : <PERSON>"),
        ("Nom: TRUC-TRIC", "Nom: <PERSON>"),
        ("Nom de naissance : Trucmuche", "Nom de naissance : <PERSON>"),
        ("Nom d'usage : Le Goff", "Nom d'usage : <PERSON>"),
        ("Nom : de la Fontaine", "Nom : <PERSON>"),
        ("PRENOM : Zoé", "PRENOM : <PERSON>"),
        ("Prénoms : Jean Pierre", "Prénoms : <PERSON>"),
        ("Nom/Prénom : TRUCMUCHE Zoé", "Nom/Prénom : <PERSON>"),
    ])
    def test_value_is_masked(self, text, expected):
        assert unpii.anonymize(text) == expected

    def test_stops_before_next_label_on_same_line(self):
        assert unpii.anonymize("NOM : TRUCMUCHE PRENOM : Zoé Sexe : F") == "NOM : <PERSON> PRENOM : <PERSON> Sexe : F"

    def test_value_on_next_line_is_not_taken(self):
        assert unpii.anonymize("Nom :\nPrénom : Zoé") == "Nom :\nPrénom : <PERSON>"

    @pytest.mark.parametrize("text", [
        "Nom : non renseigné",
        "Nom du service : Cardiologie",
        "surnom : Toto",
        "Le nom : il est inconnu",
    ])
    def test_not_a_name_field(self, text):
        assert unpii.anonymize(text) == text


# ── Birth date labels without "le": "Née : ...", "DDN : ..." (issue #10) ─────


class TestBirthDateLabels:
    @pytest.mark.parametrize("text", [
        "Née: 12/03/1985",
        "Né : 12/03/1985",
        "Né(e) le : 12/03/1985",
        "née: 12 mars 1985",
        "DDN : 12/03/1985",
        "DDN 12/03/1985",
    ])
    def test_is_birth_date(self, text):
        assert categories(text) == ["BIRTH_DATE"]

    def test_plain_date_stays_date(self):
        assert categories("examen le 12/03/2020") == ["DATE"]


# ── Hyphenated upper-case surname + first name (issue #11) ───────────────────


class TestCompoundSurname:
    @pytest.mark.parametrize("text,expected", [
        ("TRUC-TRIC Léa, interne", "<PERSON>, interne"),
        ("Patient : TRUC-TRIC Léa", "Patient : <PERSON>"),
        ("vu par TRUCMUCHE-BIDULE Anne-Lise ce jour", "vu par <PERSON> ce jour"),
    ])
    def test_compound_surname_then_first_name(self, text, expected):
        assert unpii.anonymize(text) == expected

    @pytest.mark.parametrize("text", [
        "PET-SCAN Les résultats sont normaux",
        "IRM-TDM Conclusion",
        "THORACO-ABDOMINAL le 3",
        "TRUC-TRIC interne",
    ])
    def test_not_a_name(self, text):
        assert unpii.anonymize(text) == text


# ── Paranoid: 3-letter first name after an upper-case surname (issue #11) ────


class TestShortFirstNameParanoid:
    @pytest.mark.parametrize("text,expected", [
        ("DUPONT Léa, interne", "<PERSON>, interne"),
        ("TRUCMUCHE Zoé", "<PERSON>"),
        ("TRUCMUCHE Eva-Lou", "<PERSON>"),
    ])
    def test_masked_in_paranoid(self, text, expected):
        assert unpii.anonymize(text, mode="paranoid") == expected

    def test_standard_unchanged(self):
        # "Eva" is kept out of names.txt (EVA = pain scale), so only paranoid masks it.
        assert unpii.anonymize("TRUCMUCHE Eva") == "TRUCMUCHE Eva"
        assert unpii.anonymize("TRUCMUCHE Eva", mode="paranoid") == "<PERSON>"

    @pytest.mark.parametrize("text", [
        "TRUCMUCHE Le patient",
        "CONCLUSION Les examens sont normaux",
        "TRAITEMENT Une cure",
        "SCANNER Pas de lésion",
    ])
    def test_short_common_word_not_taken(self, text):
        assert unpii.anonymize(text, mode="paranoid") == text


# ── Keyword that is one part of a hyphenated word (issue #11) ────────────────


class TestHyphenatedKeyword:
    @pytest.mark.parametrize("text,expected", [
        ("vu MARTIN-TRUCMUCHE ce jour", "vu <PERSON> ce jour"),
        ("vu Trucmuche-Martin ce jour", "vu <PERSON> ce jour"),
        ("vu Marie-Trucmuche ce jour", "vu <PERSON> ce jour"),
    ])
    def test_whole_word_is_masked(self, text, expected):
        assert unpii.anonymize(text) == expected

    @pytest.mark.parametrize("text", [
        "maladie de Charcot-Marie-Tooth",
        "syndrome de Guillain-Barré",
        "ataxie de Louis-Bar",
        "douleur sacro-iliaque et gastro-entérite",
        "suivi cardio-vasculaire en post-opératoire",
    ])
    def test_medical_terms_untouched(self, text):
        assert unpii.anonymize(text) == text


# ── Short first names added by hand to names.txt ─────────────────────────────


class TestShortFirstNames:
    @pytest.mark.parametrize("text,expected", [
        ("vu avec Jean ce jour", "vu avec <PERSON> ce jour"),
        ("vu avec Paul ce jour", "vu avec <PERSON> ce jour"),
        ("vu avec Léa ce jour", "vu avec <PERSON> ce jour"),
        ("vu avec LEA ce jour", "vu avec <PERSON> ce jour"),
        ("TRUC Léa, interne", "TRUC <PERSON>, interne"),
        ("vu Jean-Trucmuche ce jour", "vu <PERSON> ce jour"),
    ])
    def test_masked(self, text, expected):
        assert unpii.anonymize(text) == expected

    def test_not_inside_a_word(self):
        text = "des jeans, une épaule et Cléa"
        assert unpii.anonymize(text) == text


# ── Accented letters are letters for word boundaries ─────────────────────────


class TestAccentedWordBoundary:
    @pytest.mark.parametrize("text", [
        "douleur de l'épaule droite",   # "paule" is a first name
        "des jeans, une épaule et Cléa",
    ])
    def test_keyword_inside_accented_word_not_masked(self, text):
        assert unpii.anonymize(text) == text

    def test_custom_mask_word_inside_accented_word_not_masked(self):
        assert unpii.anonymize("épaule", mask=["paule"]) == "épaule"
        assert unpii.anonymize("vu Paule.", mask=["paule"]) == "vu <PERSON>."


# ── More short first names, excluding common words and acronyms ──────────────


class TestMoreShortFirstNames:
    @pytest.mark.parametrize("name", ["Luc", "Emma", "HUGO", "Anne", "Yves", "Zoé", "Théo", "Inès", "Loïc"])
    def test_more_short_names_masked(self, name):
        assert unpii.anonymize(f"vu avec {name} ce jour") == "vu avec <PERSON> ce jour"

    @pytest.mark.parametrize("text", [
        "EVA 3/10 au repos",
        "vomissements marc de café",
        "dose max 3 g par jour",
        "iris et pupille normaux",
        "taches rose pâle",
        "selon les lois en vigueur",
        "sous MAE depuis 2 ans",
    ])
    def test_common_words_and_acronyms_not_masked(self, text):
        assert unpii.anonymize(text) == text
