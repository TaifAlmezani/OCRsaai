"""Normalization rules used by the vote."""
from ocrsaai.textnorm import normalize, script_of

STRICT = {"keep_tashkeel": True, "strict_punct": True, "strip_tatweel": True,
          "presentation_forms_to_base": True, "strip_invisible": True}


def test_tatweel_removed():
    assert normalize("الذكــاء", STRICT) == "الذكاء"


def test_tashkeel_kept_and_compared():
    assert normalize("الموجّه", STRICT) != normalize("الموجه", STRICT)
    assert normalize("الموجه", {**STRICT, "keep_tashkeel": False}) == normalize("الموجّه", {**STRICT, "keep_tashkeel": False})


def test_presentation_forms_to_base():
    assert normalize("ﻻ", STRICT) == "لا"


def test_invisible_marks_removed():
    assert normalize("‫وكلاء‬‏", STRICT) == "وكلاء"


def test_never_merged_letters_and_digits():
    for a, b in [("أ", "ا"), ("إ", "ا"), ("ي", "ى"), ("ة", "ه"), ("٣", "3")]:
        assert normalize(a, STRICT) != normalize(b, STRICT)


def test_strict_punct():
    assert normalize("،", STRICT) != normalize(",", STRICT)
    assert normalize("“a”", STRICT) != normalize('"a"', STRICT)
    loose = {**STRICT, "strict_punct": False}
    assert normalize("“a” – b،", loose) == normalize('"a" - b,', loose)


def test_whitespace():
    assert normalize("  a   b \t c ", STRICT) == "a b c"


def test_script_of():
    assert script_of("وكلاء") == "ar"
    assert script_of("Agents") == "en"
    assert script_of("وكلاء (RAG)") == "mixed"
    assert script_of("21") == "other"
