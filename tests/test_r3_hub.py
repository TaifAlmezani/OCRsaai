from ocrsaai.tables import r3_hub


def test_a_grid_without_text_counts_as_empty():
    assert r3_hub.empty(None)
    assert r3_hub.empty({"cells": [{"r": 0, "c": 0, "text": " "}]})
    assert not r3_hub.empty({"cells": [{"r": 0, "c": 0, "text": ""}, {"r": 0, "c": 1, "text": "x"}]})


def test_table_state_names_who_stands_behind_the_label():
    t = {"status": "machine_confirmed"}
    assert r3_hub.table_state(t, {"by": "T"}, {}) == "saved by T"
    assert r3_hub.table_state(t, None, {"machine": {"why": "PDF grid agrees"}}) == "machine-confirmed: PDF grid agrees"
    assert r3_hub.table_state({"status": "needs_review"}, None, {"machine": {"why": "no Gemini grid"}}) == \
        "not confirmed: no Gemini grid"
