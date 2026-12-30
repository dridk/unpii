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
        assert unpii.mask("586 \u2126 Dr Hélène Martin") == "586 \u2126 Dr <PERSON>"

    def test_ohm_sign_does_not_panic(self):
        assert unpii.mask("\u2126\u2126 é Besançon") == "\u2126\u2126 é <LOCATION>"

    def test_dotted_capital_i_does_not_panic(self):
        assert unpii.mask("\u0130 Besançon") == "\u0130 <LOCATION>"

    def test_ohm_sign_before_custom_mask_word(self):
        assert unpii.mask("\u2126 é", extra=["é"]) == "\u2126 <PII>"

    def test_batch_with_ohm_sign(self):
        out = unpii.mask_batch(["Dr Martin", "586 \u2126 \u2126 é Besançon"])
        assert out[1] == "586 \u2126 \u2126 é <LOCATION>"


# ── Words present in both the names and the cities lists ─────────────────────


class TestPersonBeatsLocation:
    def test_word_in_names_and_cities_is_person(self):
        assert unpii.mask("vu à Nancy") == "vu à <PERSON>"
        assert unpii.mask("M. François") == "M. <PERSON>"

    def test_city_only_stays_location(self):
        assert unpii.mask("vu à Besançon") == "vu à <LOCATION>"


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
        assert unpii.mask(text) == expected

    def test_stops_before_next_label_on_same_line(self):
        assert unpii.mask("NOM : TRUCMUCHE PRENOM : Zoé Sexe : F") == "NOM : <PERSON> PRENOM : <PERSON> Sexe : F"

    def test_value_on_next_line_is_not_taken(self):
        assert unpii.mask("Nom :\nPrénom : Zoé") == "Nom :\nPrénom : <PERSON>"

    @pytest.mark.parametrize("text", [
        "Nom : non renseigné",
        "Nom du service : Cardiologie",
        "surnom : Toto",
        "Le nom : il est inconnu",
    ])
    def test_not_a_name_field(self, text):
        assert unpii.mask(text) == text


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
        assert unpii.mask(text) == expected

    @pytest.mark.parametrize("text", [
        "PET-SCAN Les résultats sont normaux",
        "IRM-TDM Conclusion",
        "THORACO-ABDOMINAL le 3",
        "TRUC-TRIC interne",
    ])
    def test_not_a_name(self, text):
        assert unpii.mask(text) == text


# ── Paranoid: 3-letter first name after an upper-case surname (issue #11) ────


class TestShortFirstNameParanoid:
    @pytest.mark.parametrize("text,expected", [
        ("DUPONT Léa, interne", "<PERSON>, interne"),
        ("TRUCMUCHE Zoé", "<PERSON>"),
        ("TRUCMUCHE Eva-Lou", "<PERSON>"),
    ])
    def test_masked_in_paranoid(self, text, expected):
        assert unpii.mask(text, mode="paranoid") == expected

    @pytest.mark.parametrize("text,expected", [
        ("Bob SCHUTZ", "<PERSON>"),
        ("Léa DUPONT, interne", "<PERSON>, interne"),
        ("vu par Tom TRUCMUCHE ce jour", "vu par <PERSON> ce jour"),
        ("Eva-Lou TRUC-MUCHE", "<PERSON>"),
    ])
    def test_first_name_before_surname(self, text, expected):
        assert unpii.mask(text, mode="paranoid") == expected

    @pytest.mark.parametrize("text", [
        "Les EXAMENS sont normaux",
        "Pas DE lésion",
        "EVA DOULEUR à 3",
        "Bob HTA",
        "Bob Schutz",
    ])
    def test_short_word_before_capitals_not_taken(self, text):
        assert unpii.mask(text, mode="paranoid") == text

    def test_standard_unchanged(self):
        # "Eva" is kept out of names.txt (EVA = pain scale), so only paranoid masks it.
        assert unpii.mask("TRUCMUCHE Eva") == "TRUCMUCHE Eva"
        assert unpii.mask("TRUCMUCHE Eva", mode="paranoid") == "<PERSON>"

    @pytest.mark.parametrize("text", [
        "TRUCMUCHE Le patient",
        "CONCLUSION Les examens sont normaux",
        "TRAITEMENT Une cure",
        "SCANNER Pas de lésion",
    ])
    def test_short_common_word_not_taken(self, text):
        assert unpii.mask(text, mode="paranoid") == text


# ── Keyword that is one part of a hyphenated word (issue #11) ────────────────


class TestHyphenatedKeyword:
    @pytest.mark.parametrize("text,expected", [
        ("vu MARTIN-TRUCMUCHE ce jour", "vu <PERSON> ce jour"),
        ("vu Trucmuche-Martin ce jour", "vu <PERSON> ce jour"),
        ("vu Marie-Trucmuche ce jour", "vu <PERSON> ce jour"),
    ])
    def test_whole_word_is_masked(self, text, expected):
        assert unpii.mask(text) == expected

    @pytest.mark.parametrize("text", [
        "maladie de Charcot-Marie-Tooth",
        "syndrome de Guillain-Barré",
        "ataxie de Louis-Bar",
        "douleur sacro-iliaque et gastro-entérite",
        "suivi cardio-vasculaire en post-opératoire",
    ])
    def test_medical_terms_untouched(self, text):
        assert unpii.mask(text) == text


# ── Short first names added by hand to names.txt ─────────────────────────────


class TestShortFirstNames:
    @pytest.mark.parametrize("text,expected", [
        ("vu avec Jean ce jour", "vu avec <PERSON> ce jour"),
        ("vu avec Paul ce jour", "vu avec <PERSON> ce jour"),
        ("vu avec Léa ce jour", "vu avec <PERSON> ce jour"),
        ("vu avec LEA ce jour", "vu avec <PERSON> ce jour"),
        ("Truc Léa, interne", "Truc <PERSON>, interne"),
        ("vu Jean-Trucmuche ce jour", "vu <PERSON> ce jour"),
    ])
    def test_masked(self, text, expected):
        assert unpii.mask(text) == expected

    def test_not_inside_a_word(self):
        text = "des jeans, une épaule et Cléa"
        assert unpii.mask(text) == text


# ── Accented letters are letters for word boundaries ─────────────────────────


class TestAccentedWordBoundary:
    @pytest.mark.parametrize("text", [
        "douleur de l'épaule droite",   # "paule" is a first name
        "des jeans, une épaule et Cléa",
    ])
    def test_keyword_inside_accented_word_not_masked(self, text):
        assert unpii.mask(text) == text

    def test_custom_mask_word_inside_accented_word_not_masked(self):
        assert unpii.mask("épaule", extra=["paule"]) == "épaule"
        assert unpii.mask("vu Paule.", extra=["paule"]) == "vu <PERSON>."


# ── More short first names, excluding common words and acronyms ──────────────


class TestMoreShortFirstNames:
    @pytest.mark.parametrize("name", ["Luc", "Emma", "HUGO", "Anne", "Yves", "Zoé", "Théo", "Inès", "Loïc"])
    def test_more_short_names_masked(self, name):
        assert unpii.mask(f"vu avec {name} ce jour") == "vu avec <PERSON> ce jour"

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
        assert unpii.mask(text) == text


# ── Keyword lists: capital letter and ordinary words ─────────────────────────


class TestListCase:
    def test_lowercase_list_word_is_not_masked_in_standard(self):
        assert unpii.mask("bonne évolution, passage IDE") == "bonne évolution, passage IDE"
        assert unpii.mask("vu martin à besançon") == "vu martin à besançon"

    def test_lowercase_list_word_is_masked_in_paranoid(self):
        assert unpii.mask("vu martin à besançon", mode="paranoid") == "vu <PERSON> à <LOCATION>"

    @pytest.mark.parametrize("text", ["vu Martin à Besançon", "vu MARTIN à BESANÇON"])
    def test_capitalized_list_word_is_masked(self, text):
        assert unpii.mask(text) == "vu <PERSON> à <LOCATION>"

    @pytest.mark.parametrize("text", [
        "Bonne évolution sous traitement",
        "Apyrétique. Bonne évolution",
        "Suites :\n- Passage IDE 1x/jour",
        "Conclusion : Bonne évolution",
    ])
    def test_ordinary_word_is_not_masked_at_sentence_start(self, text):
        assert unpii.mask(text) == text
        assert unpii.mask(text, mode="paranoid") != text

    def test_ordinary_word_is_masked_inside_a_sentence(self):
        assert unpii.mask("vue par Claire ce jour") == "vue par <PERSON> ce jour"

    def test_name_that_is_not_an_ordinary_word_is_masked_at_sentence_start(self):
        assert unpii.mask("Martin est sorti. Besançon est loin.") == "<PERSON> est sorti. <LOCATION> est loin."

    def test_title_rule_ignores_the_ordinary_word_list(self):
        assert unpii.mask("Mme Bonne est sortie") == "Mme <PERSON> est sortie"

    def test_countries(self):
        assert unpii.mask("originaire du Portugal, vit en Sierra Leone") == "originaire du <LOCATION>, vit en <LOCATION>"

    def test_medical_eponym_is_protected(self):
        text = "syndrome de Stevens-Johnson, drain de Redon"
        assert unpii.mask(text) == text


# ── PERSON: titles ───────────────────────────────────────────────────────────


class TestTitles:
    @pytest.mark.parametrize("text,expected", [
        ("M. Dupond est sorti", "M. <PERSON> est sorti"),
        ("M.Dupond est sorti", "M.<PERSON> est sorti"),
        ("Mme De Vitry d'Avaucourt ne présente pas", "Mme <PERSON> ne présente pas"),
        ("M. Brito da Silva est sorti", "M. <PERSON> est sorti"),
        ("L'enfant Gabriel Bensaidane, 13 ans", "L'enfant <PERSON>, 13 ans"),
        ("Mme A. Zzyx a été vue", "Mme <PERSON> a été vue"),
        ("Mme A Zzyx a été vue", "Mme <PERSON> a été vue"),
        ("Dr J P Zzyx", "Dr <PERSON>"),
        ("M. A Zzyx est sorti", "M. <PERSON> est sorti"),
        ("Docteure Zzyx a vu le patient", "Docteure <PERSON> a vu le patient"),
        ("la Professeure Zzyx", "la Professeure <PERSON>"),
        ("Mademoiselle Zzyx est sortie", "Mademoiselle <PERSON> est sortie"),
    ])
    def test_masked(self, text, expected):
        assert unpii.mask(text) == expected

    @pytest.mark.parametrize("text", ["docteure zzyx", "professeure zzyx", "mademoiselle zzyx"])
    def test_feminine_titles_in_paranoid(self, text):
        assert "zzyx" not in unpii.mask(text, mode="paranoid")

    @pytest.mark.parametrize("text,expected", [
        ("Interne Bob SCHUTZ", "Interne <PERSON>"),
        ("Interne SCHUTZ Bob", "Interne <PERSON>"),
        ("Interne : Bob SCHUTZ", "Interne : <PERSON>"),
        ("Dr Zzyx, Interne Bob Schutz", "Dr <PERSON>, Interne <PERSON>"),
        ("vu par l'interne Bob Schutz ce jour", "vu par l'interne <PERSON> ce jour"),
        ("Signé :\n  Interne Bob de Zzyx\n", "Signé :\n  Interne <PERSON>\n"),
    ])
    def test_interne_signature(self, text, expected):
        assert unpii.mask(text) == expected
        # Paranoid may take "Interne" as well (Titlecase MAJUSCULE), never less.
        assert unpii.mask(text, mode="paranoid") in (expected, expected.replace("Interne <PERSON>", "<PERSON>"))

    @pytest.mark.parametrize("text", [
        "Service de Médecine Interne Hôpital Zzyx",
        "Franck, Interne des Hôpitaux",
        "Interne en Neurologie",
        "Interne Présent ce jour",
        "Interne : Oui",
    ])
    def test_interne_without_a_name(self, text):
        after = text.index("Interne")
        assert [s for s in unpii.find_spans(text) if s.category == "PERSON" and s.start > after] == []

    @pytest.mark.parametrize("text", ["Mme A a été vue", "vu par le Dr B ce jour", "Dr A\nZzyx"])
    def test_initial_without_a_name_is_not_masked(self, text):
        assert unpii.mask(text) == text

    def test_name_stops_at_end_of_line(self):
        assert unpii.mask("Dr Zzyx\n\nContrôle NFS") == "Dr <PERSON>\n\nContrôle NFS"

    def test_m_without_dot_is_paranoid_only(self):
        text = "Sexe : M Poids : 70 kg"
        assert unpii.mask(text) == text
        assert spans("vu M Zzyx ce jour", mode="paranoid") == [("Zzyx", "PERSON")]

    def test_patient_followed_by_one_capitalized_word_is_not_a_name(self):
        text = "Le patient Présente une douleur"
        assert unpii.mask(text) == text


# ── Dates without a year, years alone ────────────────────────────────────────


class TestShortDates:
    @pytest.mark.parametrize("text,expected", [
        ("revu le 18/07 en consultation", ["18/07"]),
        ("traité du 10/11 au 15/11", ["10/11", "15/11"]),
        ("traité du 20 au 27/07", ["20 au 27/07"]),
        ("hospitalisé du 1er au 23 juillet 2025.", ["1er au 23 juillet 2025"]),
        ("du 10 au 18/06/2025 pour", ["10 au 18/06/2025"]),
        ("du 10/05 au 13/05/2021", ["10/05", "13/05/2021"]),
        ("du 3 au 5 ème jour", []),
        ("- 04/06 : CRP 80", ["04/06"]),
        ("opéré en 2018", ["2018"]),
        ("suivi depuis 2012, revu fin 2023", ["2012", "2023"]),
        ("PTH gauche (2010)", ["2010"]),
        ("- 2017 : accouchement", ["2017"]),
        ("stent en 10/2010", ["10/2010"]),
        ("revu en octobre puis début août", ["octobre", "août"]),
    ])
    def test_standard(self, text, expected):
        assert spans(text) == [(e, "DATE") for e in expected]

    @pytest.mark.parametrize("text", [
        "EN à 8/10",
        "Apgar 10/10",
        "au 1/3 supérieur",
        "BNP 2000 pg/ml",
        "poids 1950 g",
        "VMP 7.5-11.2",
        "pH 7.21/7.28",
    ])
    def test_not_a_date_in_standard(self, text):
        assert spans(text) == []

    def test_bare_forms_are_paranoid(self):
        assert spans("Biologie 19/08 normale", mode="paranoid") == [("19/08", "DATE")]
        assert spans("Hystérectomie 2018", mode="paranoid") == [("2018", "DATE")]

    def test_full_date_is_one_span(self):
        assert spans("revu le 18/07/2024") == [("18/07/2024", "DATE")]

    def test_birth_date_needs_the_word_ne(self):
        assert categories("en Médecine interne le 14/03/2025") == ["DATE"]
        assert categories("transit spontané le 23/10/2024") == ["DATE"]
        assert categories("né le 14/03/1950") == ["BIRTH_DATE"]


# ── ZIP_CODE ─────────────────────────────────────────────────────────────────


class TestZipCode:
    def test_zip_and_city(self):
        assert spans("29200 Brest") == [("29200 Brest", "ZIP_CODE")]

    @pytest.mark.parametrize("text", ["Innohep 14000 UI par jour", "risque < 1/10000\n\nSuivi échographique"])
    def test_dose_is_not_a_zip_code(self, text):
        assert "ZIP_CODE" not in categories(text)


# ── Paranoid: every name, whatever it costs ──────────────────────────────────


class TestParanoidNames:
    @pytest.mark.parametrize("text,hidden", [
        ("vu par le docteur zzyx ce jour", "zzyx"),
        ("Madame Huguette Le coz, 80 ans", "coz"),
        ("Signataire : Dr Anna Gomez aparicio.", "aparicio"),
        ("Monsieur B. est sorti", "B."),
        ("Je vois ce jour Roger Zzyx, 67 ans", "Zzyx"),
        ("Conclusion : Roger B., 85 ans", "B."),
        ("Le patient M. Roger Zzyx, 65 ans", "Zzyx"),
    ])
    def test_name_is_masked(self, text, hidden):
        assert hidden not in unpii.mask(text, mode="paranoid")

    def test_known_name_after_elided_article(self):
        assert unpii.mask("hospitalisation d'Anita ce jour") == "hospitalisation d'<PERSON> ce jour"

    def test_overlapping_detections_are_merged(self):
        text = "Le patient M. Roger Zzyx, 65 ans"
        covered = [text[s.start:s.end] for s in unpii.find_spans(text, mode="paranoid")]
        assert any("Roger Zzyx" in c for c in covered)


class TestNameTakesNextWord:
    """Standard: a known name takes the capitalized words that follow it."""

    @pytest.mark.parametrize("text,expected", [
        ("Interne : Adrien Zzyx", "Adrien Zzyx"),
        ("Patient : Bernard Zzyx, sexe masculin", "Bernard Zzyx"),
        ("Enfant : Sabine De Zzyx, née en mars", "Sabine De Zzyx"),
        ("vu par Adrien ce jour", "Adrien"),
        ("vu par Adrien. Bilan normal", "Adrien"),
        ("Interne : Adrien\nZzyx", "Adrien"),
    ])
    def test_extends_on_the_same_line(self, text, expected):
        found = [text[s.start:s.end] for s in unpii.find_spans(text) if s.category == "PERSON"]
        assert found == [expected]

    def test_whitelisted_word_is_not_taken(self):
        text = "vu par Adrien Parkinson ce jour"
        assert unpii.mask(text) == "vu par <PERSON> Parkinson ce jour"

    def test_other_group_keeps_its_span(self):
        text = "originaire du Sierra Leone, arrivé en 2024"
        assert [s.category for s in unpii.find_spans(text) if text[s.start:s.end] == "Sierra Leone"] == ["LOCATION"]


class TestNameTakesPreviousUppercaseWord:
    """Standard: a known name takes the all-uppercase word before it (`NOM Prénom`)."""

    @pytest.mark.parametrize("text,expected", [
        ("ZZYX Adrien", "ZZYX Adrien"),
        ("vu par ZZYX Adrien ce jour", "ZZYX Adrien"),
        ("ZZYX-QWXZ Adrien", "ZZYX-QWXZ Adrien"),
        ("ZZYX ADRIEN", "ADRIEN"),
        ("ZZYX Adrien Qwxz", "ZZYX Adrien Qwxz"),
        ("Zzyx Adrien", "Adrien"),
        ("ZZYX\nAdrien", "Adrien"),
        ("ZZYX, Adrien", "Adrien"),
        ("ZZYX : Adrien", "Adrien"),
        ("X Adrien", "Adrien"),
        ("A12ZZYX Adrien", "Adrien"),
    ])
    def test_extends_on_the_same_line(self, text, expected):
        found = [text[s.start:s.end] for s in unpii.find_spans(text) if s.category == "PERSON"]
        assert found == [expected]

    def test_whitelisted_word_is_not_taken(self):
        assert unpii.mask("PARKINSON Adrien") == "PARKINSON <PERSON>"

    def test_other_group_keeps_its_span(self):
        text = "BREST Adrien"
        assert [(s.category, text[s.start:s.end]) for s in unpii.find_spans(text)] == [
            ("LOCATION", "BREST"), ("PERSON", "Adrien")]


class TestLabelledIdentifier:
    @pytest.mark.parametrize("text,expected", [
        ("IPP : 47199736 / IEP : 249572", "IPP : <NUMBER> / IEP : <NUMBER>"),
        ("IPP 47199736", "IPP <NUMBER>"),
        ("NIP: 4512", "NIP: <NUMBER>"),
        ("RPPS : 10003456789", "RPPS : <NUMBER>"),
        ("N° de séjour : 929674662", "N° de séjour : <NUMBER>"),
        ("N° dossier : 438188636", "N° dossier : <NUMBER>"),
        ("Numéro de dossier 438188636", "Numéro de dossier <NUMBER>"),
        ("Séjour n° : 475123456", "Séjour n° : <NUMBER>"),
        ("Dossier : 115278688 | Venue : 20451234", "Dossier : <NUMBER> | Venue : <NUMBER>"),
        ("N° de venue (IEP) : 123456789", "N° de venue (IEP) : <NUMBER>"),
    ])
    def test_masked(self, text, expected):
        assert unpii.mask(text) == expected
        assert unpii.mask(text, mode="paranoid") == expected

    @pytest.mark.parametrize("text", [
        "Dossier 1234567 à revoir",
        "Séjour de 12345 minutes",
        "Dossier : 12",
        "nip 4512",
        "CRP : 12345",
    ])
    def test_not_an_identifier(self, text):
        assert unpii.mask(text) == text


class TestLabelledPerson:
    @pytest.mark.parametrize("text,expected", [
        ("Patient : Noël Zzyx, sexe masculin", "Patient : <PERSON>, sexe masculin"),
        ("Patiente : ZZYX Qwert", "Patiente : <PERSON>"),
        ("Concerne : Bob de Zzyx, né en 2013", "Concerne : <PERSON>, né en <DATE>"),
        ("Personne de confiance : Zzyx Qwert (fille)", "Personne de confiance : <PERSON> (fille)"),
        ("Personne à prévenir : Zzyx Qwert", "Personne à prévenir : <PERSON>"),
        ("Médecin traitant : Zzyx Qwert", "Médecin traitant : <PERSON>"),
        ("Signataire : Zzyx Qwert.", "Signataire : <PERSON>."),
        ("Dicté par Zzyx Qwert", "Dicté par <PERSON>"),
        ("Validé par : Zzyx Qwert", "Validé par : <PERSON>"),
        ("Signé électroniquement par ZZYX Qwert le 12/03/2024", "Signé électroniquement par <PERSON> le <DATE>"),
    ])
    def test_masked(self, text, expected):
        assert unpii.mask(text) == expected

    @pytest.mark.parametrize("text,expected", [
        # A title keeps its own rule: the title itself is not masked.
        ("Signataire : Dr Zzyx Qwert.", "Signataire : Dr <PERSON>."),
        ("Chef de service : Pr Zzyx", "Chef de service : Pr <PERSON>"),
        ("Validé par le Dr Zzyx Qwert", "Validé par le Dr <PERSON>"),
    ])
    def test_title_is_kept(self, text, expected):
        assert unpii.mask(text) == expected

    @pytest.mark.parametrize("text", [
        "Patient : Autonome",
        "Patient : Oui",
        "Patiente : vit seule",
        "Médecin traitant : Non déclaré",
        "Patient : Zzyx\nQwert",
        "validé par l'évaluation oncogériatrique",
        "signalé par le patient",
    ])
    def test_no_name(self, text):
        assert unpii.mask(text) == text


class TestSignatureBlock:
    @pytest.mark.parametrize("text,expected", [
        ("Zzyx Qwert, Interne des Hôpitaux", "<PERSON>, Interne des Hôpitaux"),
        ("\nZzyx Qwert\nInterne des Hôpitaux", "\n<PERSON>\nInterne des Hôpitaux"),
        ("  Zzyx QWERT\n  Praticien Hospitalier", "  <PERSON>\n  Praticien Hospitalier"),
        ("Bob de Zzyx, Chef de clinique", "<PERSON>, Chef de clinique"),
        ("Zzyx Qwert, Médecin traitant\n", "<PERSON>, Médecin traitant\n"),
        ("Zzyx Qwert\nDocteur junior", "<PERSON>\nDocteur junior"),
        ("Zzyx Qwert, PH", "<PERSON>, PH"),
    ])
    def test_masked(self, text, expected):
        assert unpii.mask(text) == expected

    @pytest.mark.parametrize("text", [
        "Compte Rendu\nMédecin traitant : non déclaré",
        "Zzyx, Interne des Hôpitaux",
        "Médecine Interne\nInterne : oui",
        "Service Qwert\n\nInterne des Hôpitaux",
        "Zzyx Qwert, Internet",
        "Zzyx Qwert, PHARMACIE",
    ])
    def test_not_a_signature(self, text):
        assert unpii.mask(text) == text


class TestLabelledPhone:
    @pytest.mark.parametrize("text,expected", [
        ("Tél : 00 10 60 12 84", "Tél : <PHONE>"),
        ("tél : 00.37.62.86.96", "tél : <PHONE>"),
        ("Tél. : 0010601284", "Tél. : <PHONE>"),
        ("Téléphone : 00 15 08 04 45\nIPP", "Téléphone : <PHONE>\nIPP"),
        ("Tél portable : 99 15 08 04 45", "Tél portable : <PHONE>"),
        ("Fax 00-15-08-04-45", "Fax <PHONE>"),
        ("Portable : 00 15 08 04 45", "Portable : <PHONE>"),
    ])
    def test_masked(self, text, expected):
        assert unpii.mask(text) == expected

    @pytest.mark.parametrize("text", [
        "Tél : 12 34",
        "Téléconsultation : 00 10 60 12 84",
        "Portable de 10 20 30 40 50 mg",
    ])
    def test_not_a_phone(self, text):
        assert unpii.mask(text) == text


class TestAddressBeforeZipCode:
    @pytest.mark.parametrize("text,expected", [
        ("Adresse : 59 Fournirue, 76170 Touffreville", "Adresse : <LOCATION>, <ZIP_CODE>"),
        ("Adresse : Lieu-dit Kerzzyx, 29470 Plouzzyx", "Adresse : <LOCATION>, <ZIP_CODE>"),
        ("Adresse : 4 lotissement les Zzyx\n36120 Qwert", "Adresse : <LOCATION>\n<ZIP_CODE>"),
        ("Adresse postale : Kerzzyx 29470 Plouzzyx", "Adresse postale : <LOCATION> <ZIP_CODE>"),
        ("83 petite rue Zzyx\n57950 Qwert", "<LOCATION>\n<ZIP_CODE>"),
        ("Médecin traitant, 41 rte de Zzyx, 75011 Qwert", "Médecin traitant, <LOCATION>, <ZIP_CODE>"),
        ("11 bis montée du Zzyx\n54320 Qwert", "<LOCATION>\n<ZIP_CODE>"),
    ])
    def test_masked(self, text, expected):
        assert unpii.mask(text) == expected

    @pytest.mark.parametrize("text", [
        "Adresse : inconnue",
        "Adressé par son médecin, 29200 patients",
        "Créatinine 83 umol\n12000 plaquettes",
        "pendant 3 jours, 15000 UI",
    ])
    def test_not_an_address(self, text):
        assert unpii.mask(text) == text


class TestTitleVariants:
    @pytest.mark.parametrize("text,expected", [
        ("M Schutz", "M <PERSON>"),
        ("Vu M Schutz ce jour", "Vu M <PERSON> ce jour"),
        ("Mle Boby", "Mle <PERSON>"),
        ("Mle. Boby", "Mle. <PERSON>"),
        ("Mme le Cornu", "Mme <PERSON>"),
        ("Mme Le Cornu", "Mme <PERSON>"),
        ("Mr le CATANBA GUIERMO", "Mr <PERSON>"),
        ("M. le Goff", "M. <PERSON>"),
        ("Mme de la Tour", "Mme <PERSON>"),
        ("Mme l'Hostis", "Mme <PERSON>"),
        ("Mme van der Zzyx", "Mme <PERSON>"),
    ])
    def test_masked(self, text, expected):
        assert unpii.mask(text) == expected

    def test_melle(self):
        assert "Boby" not in unpii.mask("Melle Boby")

    @pytest.mark.parametrize("text", [
        "Sexe : M Poids : 70 kg",
        "M. le chef de service",
        "Mme la patiente",
        "IgG, A, M normales",
    ])
    def test_not_a_name(self, text):
        assert unpii.mask(text) == text


class TestParanoidInitialAndUppercaseName:
    @pytest.mark.parametrize("text,expected", [
        ("S. SCHUTZ", "<PERSON>"),
        ("B CABON", "<PERSON>"),
        ("Vu par S. SCHUTZ et B CABON", "Vu par <PERSON> et <PERSON>"),
        ("SCHUTZ S.", "<PERSON>"),
        ("CABON B", "<PERSON>"),
        ("Vu par SCHUTZ S. et CABON B ce jour", "Vu par <PERSON> et <PERSON> ce jour"),
    ])
    def test_masked_in_paranoid(self, text, expected):
        assert unpii.mask(text, mode="paranoid") == expected

    @pytest.mark.parametrize("text", ["S. SCHUTZ", "B CABON", "SCHUTZ S.", "CABON B", "E. COLI", "HEPATITE B ANTIGENE"])
    def test_untouched_in_standard(self, text):
        assert unpii.mask(text) == text


class TestParanoidIsASupersetOfStandard:
    """Every character masked in standard is masked in paranoid."""

    @pytest.mark.parametrize("text", [
        "Marie-Louise Bouchard",
        "Signataire : Marie-Louise Bouchard",
        "3 Ryan Avenue, San Antonio Northwest Los Angeles",
        "Interne : Adrien Leclerc",
        "PRENOM : Zoé Sexe : F",
        "Vu par Jean Parkinson ce jour",
        "Mme le Cornu, née le 12/03/1950 à Brest, tél 06 12 34 56 78",
    ])
    def test_superset(self, text):
        def masked(mode):
            return {i for s in unpii.find_spans(text, mode=mode) for i in range(s.start, s.end)}

        assert masked("standard") <= masked("paranoid")

    def test_name_before_a_whitelisted_word(self):
        assert unpii.mask("Marie-Louise Bouchard", mode="paranoid") == "<PERSON> Bouchard"


# ── Labeled fields, addresses anchored by a zip code, DD-MM after a date word ─


class TestRoleLabel:
    @pytest.mark.parametrize("text,name", [
        ("Interne : Luc Zzyx", "Luc Zzyx"),
        ("Patiente : Mme Nicole Le Goff, née en 1950", "Nicole Le Goff"),
        ("Personne de confiance : Zoé Zzyx (fille)", "Zoé Zzyx"),
        ("Sage-femme : Zzyx Qwert", "Zzyx Qwert"),
        ("Médecin : Zzyx Qwert", "Zzyx Qwert"),
    ])
    def test_masked(self, text, name):
        assert (name, "PERSON") in spans(text)

    @pytest.mark.parametrize("text", [
        "Préparation du patient : Moviprep",
        "naissance enfant : Féminin 2835 g",
    ])
    def test_one_word_is_not_a_name(self, text):
        assert "PERSON" not in categories(text)


class TestPhoneLabel:
    @pytest.mark.parametrize("text", ["Tél : 00 68 53 53 43", "Téléphone 00.68.53.53.43", "Fax: 0068535343"])
    def test_labeled_number(self, text):
        assert categories(text) == ["PHONE"]

    def test_unlabeled_number_with_unknown_prefix(self):
        assert "PHONE" not in categories("dossier 00 68 53 53 43")


class TestAddress:
    @pytest.mark.parametrize("text,street", [
        ("Adresse : 59 Fournirue, 76170 Lillebonne", "59 Fournirue"),
        ("80 lotissement la Vigie\n68200 Mulhouse", "80 lotissement la Vigie"),
        ("habite 12 cité des Fleurs", "12 cité des Fleurs"),
    ])
    def test_street_is_masked(self, text, street):
        assert any(street in found and label == "LOCATION" for found, label in spans(text))

    def test_number_glued_to_a_letter_is_not_an_address(self):
        assert "LOCATION" not in categories("à partir de J7, passage à un rythme régulier")

    def test_lab_values_before_a_number_are_not_an_address(self):
        assert "LOCATION" not in categories("pl 342, leuco 10300 G/L")

    @pytest.mark.parametrize("text", ["76600 Le Havre", "17000 La Rochelle", "93260 Les Lilas", "94240 L'Haÿ-les-Roses"])
    def test_zip_and_city_with_article(self, text):
        assert spans(text) == [(text, "ZIP_CODE")]


class TestDatesInContext:
    def test_day_month_with_a_dash_after_a_date_word(self):
        assert spans("hospitalisé du 01-09 au 09-09-25") == [("01-09", "DATE"), ("09-09-25", "DATE")]

    @pytest.mark.parametrize("text", ["VMP 7.5-11.2", "dose de 10-12 mg", "Apgar 09-10"])
    def test_not_a_date_in_standard(self, text):
        assert spans(text) == []


class TestListNameTakesNextWord:
    @pytest.mark.parametrize("text,expected", [
        ("Je vois ce jour Nicole Zzyx, 67 ans", "Je vois ce jour <PERSON>, 67 ans"),
        ("vu avec Nicole ce jour", "vu avec <PERSON> ce jour"),
        ("PRENOM : Zoé Sexe : F", "PRENOM : <PERSON> Sexe : F"),
        ("vit en Sierra Leone", "vit en <LOCATION>"),
    ])
    def test_standard(self, text, expected):
        assert unpii.mask(text) == expected


class TestAbbreviatedMonths:
    @pytest.mark.parametrize("text,expected", [
        ("vu le 3 janv. 2020 en consultation", "3 janv. 2020"),
        ("vu le 3 janv 2020", "3 janv 2020"),
        ("opéré le 1er sept 2021", "1er sept 2021"),
        ("scanner de déc. 2019", "déc. 2019"),
        ("contrôle le 12 fév", "12 fév"),
        ("le 14 juil. 2022", "14 juil. 2022"),
        ("Oct. 2018 : pose de stent", "Oct. 2018"),
        ("revu fin nov pour contrôle", "nov"),
        ("depuis sept. sous traitement", "sept."),
    ])
    def test_date(self, text, expected):
        assert spans(text) == [(expected, "DATE")]

    def test_birth_date(self):
        assert spans("né le 3 avr. 1948") == [("3 avr. 1948", "BIRTH_DATE")]

    @pytest.mark.parametrize("text", [
        "depuis sept ans",
        "en sept jours",
        "OCT 2020 : épaisseur maculaire normale",
        "3 octets",
        "2 novices",
    ])
    def test_not_a_date(self, text):
        assert spans(text) == []


class TestFullNir:
    @pytest.mark.parametrize("text", [
        "2 55 08 2A 123 456 12",   # Corse
        "255082B12345612",
        "1 85 20 78 006 084 36",   # mois fictif (20-42, 50-99)
        "185507800608436",
        "785057800608436",         # NIR provisoire (3, 4, 7, 8)
        "8 85 05 78 006 084 36",
        "1 85 05 78 006 084 36",
        "1850578006084",
    ])
    def test_nir(self, text):
        assert spans(f"NIR : {text} fin") == [(text, "SSN")]

    @pytest.mark.parametrize("text", [
        "1 85 13 78 006 084 36",   # mois 13-19 : invalide
        "585057800608436",         # 5, 6, 9 : pas un NIR
        "78505780060843",          # provisoire : 15 chiffres exactement
    ])
    def test_not_a_nir(self, text):
        assert "SSN" not in categories(f"NIR : {text} fin")


class TestMarriedName:
    @pytest.mark.parametrize("text,expected", [
        ("Mme Zzyxa ep. Qwrtz, 67 ans", "Mme <PERSON>, 67 ans"),
        ("Mme ZZYXA EP. QWRTZ Abcde", "Mme <PERSON>"),
        ("Madame Zzyxa épouse Qwrtz", "Madame <PERSON>"),
        ("Patiente : Zzyxa ep. Qwrtz", "Patiente : <PERSON>"),
        ("Nom : ZZYXA ep. QWRTZ", "Nom : <PERSON>"),
    ])
    @pytest.mark.parametrize("mode", ["standard", "paranoid"])
    def test_ep(self, text, expected, mode):
        assert unpii.mask(text, mode=mode) == expected


class TestReferent:
    @pytest.mark.parametrize("text,expected", [
        ("Référent : ZZYXA Abcde", "Référent : <PERSON>"),
        ("Médecin référent : Dr Abcde Zzyxa", "Médecin référent : Dr <PERSON>"),
        ("Référente : Abcde Zzyxa", "Référente : <PERSON>"),
    ])
    def test_role_label(self, text, expected):
        assert unpii.mask(text) == expected
