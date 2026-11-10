"""Vote rules: tatweel and a trailing newline are ignored, punctuation is strict, output with
only symbols counts as no text, and one failed box fails the page."""
from ocrsaai.vote import compare, has_text, vote_page

V = {"keep_tashkeel": True, "strict_punct": True, "strip_tatweel": True,
     "presentation_forms_to_base": True, "strip_invisible": True, "max_len_ratio": 3.0}


def test_has_text():
    assert has_text("وكلاء") and has_text("7") and has_text("AI")
    assert not has_text("") and not has_text("•") and not has_text(" _ * ◃ ")


def test_compare_text():
    assert compare("الذكاء", "الذكــاء", V, "B") is None
    assert compare("الذكاء", "الذكاء\n", V, "B") is None
    assert compare("الذكاء", "الذكاء\nالاصطناعي", V, "B") == "multiline_B"
    assert compare("الذكاء", None, V, "B") == "error_B"
    assert compare("ab", "ab" * 20, V, "C") == "hallucination_C"
    assert compare("التوكيلي", "التوكيلى", V, "C") == "disagree_C"
    assert compare("أمثلة:", "أمثلة", V, "C") == "disagree_C"


def test_compare_no_text_unanimity():
    assert compare("", "", V, "B") is None
    assert compare("•", "", V, "B") is None
    assert compare("", "O", V, "B") == "text_vs_notext_B"
    assert compare("Q", "", V, "C") == "text_vs_notext_C"


def test_vote_page_all_or_nothing():
    lines = [{"idx": 0, "kind": "det1", "a_text": "سطر", "b_text": "سطر"},
             {"idx": 1, "kind": "det2", "a_text": "", "b_text": ""},
             {"idx": 2, "kind": "det1", "a_text": "ثاني", "b_text": "ثانى"}]
    reason, detail = vote_page(lines, V, "B", "b_text")
    assert reason == "disagree_B" and "box 2" in detail
    lines[2]["b_text"] = "ثاني"
    assert vote_page(lines, V, "B", "b_text") == (None, None)
