import json

from ocrsaai.tables import r3_hf_push


def row(i, split="train", method="model+machine_check", source="gastat (General Authority)"):
    return {"id": f"R3_{i}", "image": f"images/R3_{i}.png", "text": "<table dir=\"rtl\"></table>", "language": "ar",
            "source": source, "licence": "GASTAT Use Policy", "split": split, "capture": "digital",
            "doc_type": "table_page", "label_method": method, "labeller": "machine", "checked_by": None,
            "tables": [{"dir": "rtl"}, {"dir": "ltr"}], "machine_checks": ["table 1: page check: verified"]}


def test_record_keeps_every_field_of_the_row(tmp_path):
    (tmp_path / "images").mkdir()
    (tmp_path / "images" / "R3_1.png").write_bytes(b"png")
    rec = r3_hf_push.record(row(1), tmp_path)
    assert rec["image"]["bytes"] == b"png" and rec["source_name"] == "gastat" and rec["checked_by"] == ""
    meta = json.loads(rec["meta"])
    assert meta["tables"][1]["dir"] == "ltr" and meta["machine_checks"] == ["table 1: page check: verified"]
    assert "image" not in meta and "text" not in meta


def test_card_counts_rows_tables_and_names_the_unchecked_rows():
    rows = [row(1), row(2, "eval", "model+person"), row(3, source="sama (Saudi Central Bank)")]
    text = r3_hf_push.card("OCRData/tables_r3", rows)
    assert "3 rows holding 6 tables" in text
    assert "| eval | 1 |" in text and "| train | 2 |" in text
    assert "| model+machine_check | 2 |" in text and "| sama | 1 |" in text
    assert "split: eval, path: data/eval-*.parquet" in text and "no person looked at the row" in text


def test_one_split_puts_every_row_in_train_and_keeps_the_request_split(tmp_path):
    r = r3_hf_push.one_split(row(2, "eval"))
    assert r["split"] == "train" and r["request_split"] == "eval"
    (tmp_path / "images").mkdir()
    (tmp_path / "images" / "R3_2.png").write_bytes(b"png")
    assert json.loads(r3_hf_push.record(r, tmp_path)["meta"])["request_split"] == "eval"
