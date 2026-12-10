"""Exports person-saved tables as the R3 delivery of the data request (DATA_REQUEST v6.2, 1.5 and R3).

  python -m ocrsaai.tables.r3_export --batches batch1 [batch2 ...] --out <dir> [--people <yaml>]
                                     [--dry-run-allow-unchecked] [--photos none|replace|add]

Writes into <dir>:
  r3_tables.jsonl     one row per table, the fields of request 1.5 plus group_name, page_image, table_box_in_page,
                      source_doc_type, has_spans, header_rows, mirror_layout (final.mirror: label columns on both
                      sides, the bilingual mirror layout, saved by the review page; false when not saved), styled
                      (final.styled: the style kinds the person ticked in the review page, a list of strings, empty
                      when none or not saved)
  images/<id>.png     the table cut from the page image at full resolution and turned upright (as export.py)
  pages/<page>.png    the page each table comes from
  hashes.jsonl        id, sha256 of the table image file, 64-bit dHash (16 hex digits) for the overlap check
  export_report.md    counts, and every table left out with its reason

The label is r3_format.to_html of r3_format.delivered(final): the R3 label rules (tatweel dropped, a percent value
number first) are applied on export, whatever the review page stored; the tables entry, languages and the other
fields are worked out from that same grid. A batch named twice in --batches is read once.

Which tables go out: status reviewed and final.by is a name in the people file (a person saved it in the review
page). The people file (YAML, default DATA_ROOT/tables/r3/people.yaml, read by read_people) maps the names of the
people who check tables to ids, e.g. "T: L01", and is the only list of people: a name that is not in it is not a
person, whether a rule, a model or a reviewer nobody added. The review page uses the same file. Tables accepted by
a rule (status auto_ok), not finished, skipped, or saved by a name the people file does not know are left out and
counted by reason. The rows carry ids only. labeller = id of final.by; checked_by = id of final.checked_by (the
second checker, written later by the review page) or null. A table whose labeller and checker are the same person
is left out.

split_of(group): about 25% of the groups are eval, drawn per group with seed 20261206 (request 1.6), so a group's
side does not depend on which other groups exist. Every group's side is kept in DATA_ROOT/tables/r3/splits.json,
read first and only ever added to, so a group keeps its side forever. An eval table without a second checker is
left out ("eval, waiting for the second check"). --dry-run-allow-unchecked exports those with checked_by null for
rehearsals; the report then says on its first line that the output must not be delivered.

group_of(rec) gives the group and a readable name (JSONL fields group and group_name). A GASTAT group is the
publication series, because the bulletins of one series share a template: "gastat:s_" + the first 10 hex digits
of the sha1 of the series string in DATA_ROOT/doc9_gastat/manifest.jsonl (matched on the PDF path), named by the
series; a GASTAT PDF that is not in the manifest or has no series keeps "gastat:<pdf stem>". An Umm Al-Qura group
is the gazette issue, "ummalqura:<pdf stem>", named "issue <pdf stem>". Any other source gets
"<source>:<pdf stem>". language is "ar"; languages is
["ar", "en"] or ["ar", "fr"] when the table has at least 3 Latin words and they are at least 10% of the words with
letters (a word is a run without spaces; Latin = two or more Latin letters, Arabic = any Arabic letter). The Latin
words are French ("fr") when more of them are French markers than English markers, else English: a French marker is
a word with a French accented letter (é è ê ë à â î ï ô û ù ü ç œ) or a French function word (le, la, les, des, du,
de, et, au, aux, une, pour, par, sur, dans, l'..., d'...), an English marker an English function word (the, of,
and, in, for, to, by, from, at, on, per). This reads a table's headers well when they hold a few function words or
accents; a French table of bare nouns with no accent ("Total", "Population") is taken as English. The tables.db
files are opened read-only.

Machine-confirmed tables (structure rule r3v2 and decide.accept.machine_confirmed, T's decision of 10 Dec 2026: a
table the machines confirm counts as approved): a table with status machine_confirmed goes out only when the batch's
config.yaml sets r3_export.machine_confirmed: true, and only while no person has edited it in the review page without
accepting it (that edit would be lost). Its label is the grid the review page shows for it (r3_review.shown_grid of the
decided grid). The row says honestly that no person checked it: labeller "machine" (MACHINE_LABELLER), checked_by
null, label_method "model+machine_check" (MACHINE_METHOD). The request (1.5) lists only person, pdf_text_layer+
person_order, renderer and model+person, and says a model label without a person check is not accepted, so none of
its values is true for such a row; this value is not in its list and r3_check reports it as such (T to agree with the
requester). The row has one more field, machine_checks: what confirmed it, as short strings (the structure rule's
checks, for example "page check: verified" and "column order: 12 rows in order", then "PDF numbers: 310 of 312 number
cells match the text layer" when the row check ran). On the eval side (request 1.6: two people) such a row goes out
only with r3_export.machine_eval true (tables.yaml default true, T's decision of 10 Dec); otherwise it is left out
("eval, machine-confirmed, waits for a person"). A person-checked eval row without a second person goes out only
with r3_export.person_eval_one_check true (default false: the request's rule; open for T). With none of these
settings in a batch's config.yaml (batch 1, 2 and the earlier R3 exports) the output is the same as before.

--photos (default none: no photo is read, the output is the same as without the option) uses the phone photos of
printed pages that r3_photos.py accepted (DATA_ROOT/tables/<batch>/photos/photos.jsonl, status accepted, after
the person's overrides). A photo carries the label of its table, so it goes out only when its table goes out.
replace: a table with an accepted photo is delivered as the photo instead of the digital crop: same id, image
images/<id>.jpg (the photo crop), capture "phone_photo", conditions (the list, may be empty), source with
"; phone photo of the printed page" appended; with several photos the first by photo file name. add: the digital
row stays and every accepted photo is a second row "R3_<table id>_ph<i>" in the same way. Every other field is the
table's own, plus view ({"kind": "full"}, or {"kind": "partial", "rows": [r0, r1], "cols": [c0, c1], "of":
[n_rows, n_cols]}, 0-based and inclusive) and turned_upright_deg (the clockwise turn applied to the photo to make
the crop upright). A partial view carries the label cut to its whole rows and columns (r3_format.view: header rows
only when inside the view, spans kept whole, caption dropped); it is left out, and counted in the report, when the
saved label's grid differs from the grid seen at intake or the view would cut a merged cell. replace uses only
full views. A photo crop was turned upright with the table's rotation at intake time; when tables.rotation changed
since, the crop is turned by the difference on export.

--augmented <folder> (default off) adds the images r3_augment wrote there: an augmented row goes out only when its
source row (a digital table row, or a photo row with --photos add) goes out in this export and is on the train side;
it carries the source row's label and fields, with its own id, image, capture (the source's capture with
simulated_photo true for a digital source, phone_photo with the photo's conditions for a photo source),
augmented true, augmented_from (the source row id) and augment (seed, copy, transforms and their values, matrix,
text_px, blur_px, fidelity). r3_check counts these rows apart from the R3 minimums.
"""
from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import random
import re
import shutil
import sqlite3
from collections import Counter
from datetime import date
from pathlib import Path

import cv2
import yaml

from . import r3_format
from .common import DATA, local, to_data_rel

R3 = DATA / "tables" / "r3"
SPLITS = R3 / "splits.json"
PEOPLE = R3 / "people.yaml"
MANIFEST = DATA / "doc9_gastat" / "manifest.jsonl"
SEED = 20261206
EVAL_SHARE = 0.25
ROT = {90: cv2.ROTATE_90_COUNTERCLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_CLOCKWISE}
LICENCE = {
    "gastat": "GASTAT Use Policy 1.2.2: reuse with credit, changes marked, not official GASTAT statistics "
              "(https://www.stats.gov.sa/ar/use-policy)",
    "ummalqura": "Umm Al-Qura site terms with written approval of 2026-11-25: personal, non-commercial use; "
                 "not the official text",
    "sama": "Used with written permission from the Saudi Central Bank (SAMA), December 2026; not an official copy of "
            "SAMA statistics",
    "journals": "CC BY, per article: each row names the article (authors, title, journal, year, licence, URL)",
    "joradp": "Algerian Ordinance 03-05 of 19 July 2003, art. 11: laws, regulations and official decisions are not "
              "protected by copyright. Source: Official Journal of the Algerian Republic (joradp.dz); not the "
              "official text",
}
DOC_TYPE = {"gastat": "statistical_bulletin", "ummalqura": "official_gazette", "sama": "statistical_bulletin",
            "journals": "journal_article", "joradp": "official_gazette"}
MACHINE_METHOD = "model+machine_check"
MACHINE_LABELLER = "machine"
REHEARSAL = "REHEARSAL ONLY: eval rows without a second check were let through (--dry-run-allow-unchecked). " \
            "This output must not be delivered."
LATIN = re.compile(r"[A-Za-zÀ-ÿœŒ].*[A-Za-zÀ-ÿœŒ]")
FRENCH_LETTER = re.compile(r"[éèêëàâîïôûùüçœ]", re.I)
FRENCH_WORDS = {"le", "la", "les", "des", "du", "de", "et", "au", "aux", "une", "pour", "par", "sur", "dans"}
ENGLISH_WORDS = {"the", "of", "and", "in", "for", "to", "by", "from", "at", "on", "per"}
ARABIC = re.compile(r"[؀-ۿݐ-ݿﭐ-﷿ﹰ-﻿]")


def draw(group: str) -> str:
    return "eval" if random.Random(f"{SEED}:{group}").random() < EVAL_SHARE else "train"


def split_of(group: str, registry: Path | None = None, record: bool = True) -> str:
    """The side of a group: the registry's answer when it has one, else the draw, added to the registry
    (default: SPLITS as it is at call time)."""
    registry = registry or SPLITS
    registry.parent.mkdir(parents=True, exist_ok=True)
    with open(registry.with_suffix(".lock"), "w") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        reg = json.loads(registry.read_text()) if registry.exists() else \
            {"seed": SEED, "eval_share": EVAL_SHARE, "rule": 'random.Random(f"{seed}:{group}").random() < eval_share',
             "groups": {}}
        if group in reg["groups"]:
            return reg["groups"][group]["split"]
        side = draw(group)
        if record:
            reg["groups"][group] = {"split": side, "added": date.today().isoformat()}
            tmp = registry.with_suffix(".tmp")
            tmp.write_text(json.dumps(reg, ensure_ascii=False, indent=1))
            tmp.replace(registry)
        return side


_series: dict[str, dict[str, str]] = {}


def gastat_series(manifest: Path) -> dict[str, str]:
    """Data-root-relative PDF path -> series, read once per manifest file."""
    key = str(manifest)
    if key not in _series:
        out = {}
        if manifest.exists():
            for line in open(manifest, encoding="utf-8"):
                r = json.loads(line)
                if r.get("file") and r.get("series"):
                    out[to_data_rel(str(manifest.parent / r["file"]))] = r["series"]
        _series[key] = out
    return _series[key]


def group_of(rec: dict) -> tuple[str, str]:
    stem = Path(rec["pdf"]).stem
    if rec["source"] == "gastat":
        series = gastat_series(MANIFEST).get(to_data_rel(rec["pdf"]))
        if series:
            return "gastat:s_" + hashlib.sha1(series.encode("utf-8")).hexdigest()[:10], series
        return f"gastat:{stem}", stem
    if rec["source"] == "ummalqura":
        return f"ummalqura:{stem}", f"issue {stem}"
    return f"{rec['source']}:{stem}", stem


def dhash(img) -> str:
    g = cv2.resize(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), (9, 8), interpolation=cv2.INTER_AREA)
    bits = (g[:, 1:] > g[:, :-1]).flatten()
    return f"{int(''.join('1' if b else '0' for b in bits), 2):016x}"


def languages(g: dict) -> list[str] | None:
    words = " ".join([str(g.get("caption") or "")] + [" ".join(r3_format.cell_lines(c)) for c in g["cells"]]).split()
    latin = [w for w in words if LATIN.search(w)]
    arabic = sum(1 for w in words if ARABIC.search(w))
    if len(latin) < 3 or len(latin) < 0.1 * (len(latin) + arabic):
        return None
    bare = [re.sub(r"[^\w']", "", w.lower()) for w in latin]
    fr = sum(1 for w, b in zip(latin, bare) if FRENCH_LETTER.search(w) or b in FRENCH_WORDS or
             re.match(r"[ld]'\w", b))
    en = sum(1 for b in bare if b in ENGLISH_WORDS)
    return ["ar", "fr"] if fr > en else ["ar", "en"]


def source_text(rec: dict, k: int, page_image: str) -> str:
    src = rec.get("src") or {}
    name = rec["source"] + (f" ({src['source_name']})" if src.get("source_name") else "")
    parts = [name, f"PDF {Path(rec['pdf']).name}", f"page {rec['page']}", f"table {k + 1} on the page",
             f"page image {page_image}"]
    if src.get("page_url"):
        parts.append(f"page URL {src['page_url']}")
    return "; ".join(parts)


def batch_settings(batch: str) -> dict:
    """r3_export settings of a batch: tables.yaml, then the batch's config.yaml (common.load_cfg, nothing written)."""
    from .common import load_cfg
    cfg = load_cfg(batch, save=False)
    return {"machine_confirmed": False, "machine_eval": True, "person_eval_one_check": False, "rows": "table",
            "page_text_check": True, "page_text_min_found": 0.5, "page_text_unsettled": "hold",
            **(cfg.get("r3_export") or {}),
            "pagetext_prompt": (cfg.get("pagetext") or {}).get("prompt_version") or "p1"}


def machine_checks(decided: dict) -> list[str]:
    out = [str(x) for x in ((decided.get("machine") or {}).get("checks") or [])]
    cnt = ((decided.get("pdf_rows") or {}).get("counts") or {}) if (decided.get("pdf_rows") or {}).get("ran") else {}
    if cnt.get("number_cells"):
        good = cnt.get("match", 0) + cnt.get("digits_match", 0)
        out.append(f"PDF numbers: {good} of {cnt['number_cells']} number cells match the text layer")
    return out


def why_out(t: sqlite3.Row, final: dict | None, people: dict, machine_ok: bool = False) -> str | None:
    if t["status"] == "machine_confirmed":
        if not machine_ok:
            return "machine-confirmed, the batch does not deliver machine-confirmed tables"
        if final and final.get("edited_by"):
            return "machine-confirmed, edited in the review page but not accepted"
        return None
    if t["status"] == "auto_ok":
        return "accepted by a rule"
    if t["status"] in ("skipped", "not_table"):
        return "skipped or not a table"
    if t["status"] != "reviewed" or not final:
        return f"not finished (status {t['status']})"
    by = str(final.get("by") or "")
    if by not in people:
        return f"saved by a name not in the people file ({by or 'none'})"
    return None


def approval(db: sqlite3.Connection, t: sqlite3.Row, rec: dict, people: dict, bset: dict, allow_unchecked: bool,
             record: bool = True) -> dict:
    """Whether one table goes out, and with which label: {reason (None when it goes out), grid, machine, decided,
    labeller, checked_by, group, group_name, split}. record=False reads the split registry without adding to it."""
    final = json.loads(t["final"]) if t["final"] else None
    machine = t["status"] == "machine_confirmed"
    out = {"reason": why_out(t, final, people, bool(bset["machine_confirmed"])), "grid": final, "machine": machine,
           "decided": {}, "labeller": None, "checked_by": None, "group": None, "group_name": None, "split": None}
    if out["reason"] is not None:
        return out
    if rec["source"] not in LICENCE:
        raise SystemExit(f"{t['id']}: no licence known for source {rec['source']!r}")
    if rec["source"] == "journals" and not (rec.get("src") or {}).get("licence"):
        out["reason"] = "no licence recorded for the article"
        return out
    group, group_name = group_of(rec)
    split = split_of(group, record=record)
    out.update(group=group, group_name=group_name, split=split)
    if machine:
        res = {r["source"]: json.loads(r["data"]) if r["data"] else {} for r in db.execute(
            "SELECT source, data FROM results WHERE tbl=? AND source IN ('decided', 'inventory')", (t["id"],))}
        from .r3_review import shown_grid
        grid = shown_grid(None, res.get("decided") or {}, res.get("inventory") or {})
        out.update(grid=grid, decided=res.get("decided") or {}, labeller=MACHINE_LABELLER)
        if not grid or not grid.get("cells"):
            out["reason"] = "machine-confirmed, but no decided grid"
        elif split == "eval" and not bset["machine_eval"] and not allow_unchecked:
            out["reason"] = "eval, machine-confirmed, waits for a person"
        return out
    labeller = people[str(final["by"])]
    checker_name = final.get("checked_by")
    checked_by = people.get(str(checker_name)) if checker_name else None
    out.update(labeller=labeller, checked_by=checked_by)
    if checker_name and checked_by is None:
        out["reason"] = f"second checker not in the people file ({checker_name})"
    elif checked_by is not None and checked_by == labeller:
        out["reason"] = "labeller and checker are the same person"
    elif split == "eval" and checked_by is None and not allow_unchecked and not bset["person_eval_one_check"]:
        out["reason"] = "eval, waiting for the second check"
    return out


def read_people(path: Path | str) -> dict[str, str]:
    """Name saved in the database -> id written in the delivery."""
    return {str(k): str(v) for k, v in (yaml.safe_load(open(path)) or {}).items()}


def accepted_photos(photos: Path) -> dict[str, list[dict]]:
    """Table id -> its accepted photo rows, first by photo file name."""
    out: dict[str, list[dict]] = {}
    path = photos / "photos.jsonl"
    if not path.exists():
        return out
    for line in open(path, encoding="utf-8"):
        if line.strip():
            r = json.loads(line)
            if r.get("status") == "accepted" and r.get("table") and r.get("crop"):
                out.setdefault(r["table"], []).append(r)
    for v in out.values():
        v.sort(key=lambda r: (r["photo"], r["crop"]))
    return out


def photo_view(grid: dict, ph: dict) -> tuple[dict | None, str | None]:
    """The label a photo row carries: the table's label for a full view; for a partial view the label cut to the
    view's rows and columns (r3_format.view), or None with the reason when the label's grid has changed since
    intake or the view cuts a merged cell."""
    v = ph.get("view") or {"kind": "full"}
    if v["kind"] == "full":
        return grid, None
    if v.get("grid_sig") != r3_format.grid_sig(grid):
        return None, "partial photo view: the label's grid changed since intake"
    sub = r3_format.view(grid, v["rows"][0], v["rows"][1], v["cols"][0], v["cols"][1])
    return (sub, None) if sub else (None, "partial photo view cuts a merged cell")


def photo_row(row: dict, rid: str, ph: dict, label: dict | None = None) -> dict:
    """The row of a photo of the table whose row is row. label: the grid of a partial view (None: the table's)."""
    new = {}
    for k, v in row.items():
        new[k] = {"id": rid, "image": f"images/{rid}.jpg", "source": f"{v}; phone photo of the printed page",
                  "capture": "phone_photo"}.get(k, v)
        if k == "capture":
            new["conditions"] = [str(c) for c in ph.get("conditions") or []]
    v = ph.get("view") or {"kind": "full"}
    if label is not None:
        lab = r3_format.delivered(label)
        meta = r3_format.table_meta(lab)
        new["text"] = r3_format.to_html(lab)
        new["tables"] = [{k: meta[k] for k in ("dir", "row_header", "totals_row")}]
        new["has_spans"], new["header_rows"] = meta["has_spans"], meta["header_rows"]
        langs = languages(lab)
        if langs:
            new["languages"] = langs
        else:
            new.pop("languages", None)
    new["view"] = {"kind": v["kind"]} if v["kind"] == "full" else {
        "kind": "partial", "rows": [v["rows"][0], v["rows"][1]], "cols": [v["cols"][0], v["cols"][1]],
        "of": [v["n_rows"], v["n_cols"]]}
    if ph.get("turned_upright_deg") is not None:
        new["turned_upright_deg"] = ph["turned_upright_deg"]
    return new


def augmented_rows(folder: Path, rows: list[dict], out: Path) -> tuple[list[dict], Counter]:
    """Rows for the augmented images of folder/augmented.jsonl whose source row is among rows and on the train
    side: the source row's fields (so its label, or its photo's partial-view label) with the augmented row's id,
    image (copied to out/images), capture, conditions or simulated_photo, and augmented, augmented_from and
    augment. Also the count of augmented rows left out by reason."""
    by_id = {r["id"]: r for r in rows}
    got, left = [], Counter()
    path = folder / "augmented.jsonl"
    for line in (open(path, encoding="utf-8") if path.is_file() else []):
        if not line.strip():
            continue
        ag = json.loads(line)
        src = by_id.get(ag.get("augmented_from"))
        if src is None:
            left["its source row is not delivered"] += 1
            continue
        if src["split"] != "train" or ag.get("split") != "train":
            left["its source row is not on the train side"] += 1
            continue
        if not (folder / ag["image"]).is_file():
            left["image file missing"] += 1
            continue
        row = {k: v for k, v in src.items() if k not in ("conditions", "simulated_photo")}
        row.update({"id": ag["id"], "image": f"images/{Path(ag['image']).name}",
                    "source": f"{src['source']}; augmented copy", "capture": ag["capture"]})
        if ag["capture"] == "phone_photo":
            row["conditions"] = [str(c) for c in ag.get("conditions") or []]
        else:
            row["simulated_photo"] = True
        row.update({"augmented": True, "augmented_from": ag["augmented_from"], "augment": ag.get("augment")})
        shutil.copyfile(folder / ag["image"], out / row["image"])
        got.append(row)
    return got, left


def credit_of(src: dict) -> dict:
    """The CC BY credit of a journal article, from the page's source tags (r3_pick.file_tags)."""
    return {"authors": src.get("authors") or "", "title": src.get("title") or "", "journal": src.get("journal") or "",
            "year": str(src.get("date") or ""), "licence": src.get("licence") or "",
            "url": src.get("page_url") or src.get("source_url") or ""}


def licence_of(source: str, src: dict | None = None) -> str:
    """The licence line of a row. A journal row (src given) names its own article and licence."""
    if source == "journals" and src is not None:
        c = credit_of(src)
        return (f"{c['licence']}: {c['authors']}, \"{c['title']}\", {c['journal']} ({c['year']}), {c['url']}. "
                "Re-rendered and labelled for OCR training (changed from the original)")
    return LICENCE.get(source, f"unknown: no licence recorded for source {source}")


def crop_of(t: sqlite3.Row, p: sqlite3.Row):
    """The table cut from its page image at full resolution and turned upright."""
    img = cv2.imread(str(local(p["image"])))
    if img is None:
        raise SystemExit(f"{t['id']}: cannot read the page image {p['image']}")
    x0, y0, x1, y1 = json.loads(t["box"])
    crop = img[y0:y1, x0:x1]
    if t["rotation"] in ROT:
        crop = cv2.rotate(crop, ROT[t["rotation"]])
    return crop


def row_of(t: sqlite3.Row, rec: dict, grid: dict, group: str, group_name: str, split: str, labeller: str | None,
           checked_by: str | None, label_method: str = "model+person") -> dict:
    """The delivery row of a table whose label is grid (as saved by the review page)."""
    page_image = f"pages/{t['page']}.png"
    rid = "R3_" + t["id"]
    label = r3_format.delivered(grid)
    meta = r3_format.table_meta(label)
    row = {"id": rid, "image": f"images/{rid}.png", "text": r3_format.to_html(label), "language": "ar"}
    langs = languages(label)
    if langs:
        row["languages"] = langs
    row.update({
        "source": source_text(rec, t["k"], page_image), "licence": licence_of(rec["source"], rec.get("src") or {}),
        **({"credit": credit_of(rec.get("src") or {})} if rec["source"] == "journals" else {}),
        "labeller": labeller, "checked_by": checked_by, "label_method": label_method,
        "group": group, "group_name": group_name, "split": split,
        "capture": "scan" if rec.get("scan") else "digital",
        "doc_type": "table_crop",
        "tables": [{k: meta[k] for k in ("dir", "row_header", "totals_row")}],
        "page_image": page_image, "table_box_in_page": json.loads(t["box"]),
        "source_doc_type": DOC_TYPE.get(rec["source"], "unknown"), "has_spans": meta["has_spans"],
        "header_rows": meta["header_rows"], "mirror_layout": bool(grid.get("mirror")),
        "styled": [str(x) for x in grid.get("styled") or [] if isinstance(x, str)]})
    return row


def main(argv: list[str] | None = None, db_paths: dict[str, Path] | None = None) -> dict:
    """db_paths: batch -> tables.db to read in place of DATA_ROOT/tables/<batch>/tables.db (r3_collect reads its
    backup copies). Returns the counts of the report."""
    ap = argparse.ArgumentParser()
    ap.add_argument("--batches", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--people", default=str(PEOPLE))
    ap.add_argument("--dry-run-allow-unchecked", action="store_true")
    ap.add_argument("--photos", choices=["none", "replace", "add"], default="none")
    ap.add_argument("--rows", choices=["table", "page"], default=None,
                    help="one row per table crop or per full page (default: the batches' r3_export.rows)")
    ap.add_argument("--augmented", help="folder written by r3_augment (augmented.jsonl, images/)")
    a = ap.parse_args(argv)
    if a.rows is None:
        modes = {batch_settings(b)["rows"] for b in dict.fromkeys(a.batches)}
        if len(modes) > 1:
            raise SystemExit(f"the batches set different r3_export.rows ({sorted(modes)}); export them apart or "
                             "pass --rows")
        a.rows = modes.pop()
    if a.rows not in ("table", "page"):
        raise SystemExit(f"r3_export.rows is {a.rows!r}: table or page")
    if a.rows == "page":
        from .r3_pagerow import export_pages
        return export_pages(a, db_paths)
    people = read_people(a.people)
    out = Path(a.out)
    if out.exists() and any(out.iterdir()) and not (out / "r3_tables.jsonl").exists():
        raise SystemExit(f"{out} is not empty and holds no earlier R3 export")
    for d in ("images", "pages"):
        (out / d).mkdir(parents=True, exist_ok=True)
    rows, hashes, left, seen = [], [], Counter(), Counter()
    left_ids: dict[str, list[str]] = {}
    n_photo, n_partial, no_file, photo_left, n_machine = 0, 0, [], Counter(), Counter()
    any_machine = False
    for batch in dict.fromkeys(a.batches):
        path = (db_paths or {}).get(batch) or DATA / "tables" / batch / "tables.db"
        if not path.exists():
            raise SystemExit(f"no tables.db for {batch}: {path}")
        bset = batch_settings(batch)
        any_machine = any_machine or bool(bset["machine_confirmed"])
        db = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
        db.row_factory = sqlite3.Row
        phdir = DATA / "tables" / batch / "photos"
        shots = accepted_photos(phdir) if a.photos != "none" else {}
        for t in db.execute("SELECT * FROM tables ORDER BY id"):
            seen[batch] += 1
            p = db.execute("SELECT * FROM pages WHERE id=?", (t["page"],)).fetchone()
            rec = json.loads(p["rec"])
            ap = approval(db, t, rec, people, bset, a.dry_run_allow_unchecked)
            reason, machine, split = ap["reason"], ap["machine"], ap["split"]
            if reason:
                left[reason] += 1
                left_ids.setdefault(reason, []).append(t["id"])
                continue
            rid = "R3_" + t["id"]
            crop = crop_of(t, p)
            row = row_of(t, rec, ap["grid"], ap["group"], ap["group_name"], split, ap["labeller"], ap["checked_by"],
                         MACHINE_METHOD if machine else "model+person")
            if machine:
                row["machine_checks"] = machine_checks(ap["decided"])
                n_machine[split] += 1
            page_image = row["page_image"]
            if not (out / page_image).exists():
                shutil.copyfile(local(p["image"]), out / page_image)
            shot = []
            for ph in shots.get(t["id"], []):
                if (phdir / ph["crop"]).is_file():
                    shot.append(ph)
                else:
                    no_file.append(ph["crop"])
            labels = []
            for ph in shot:
                lab, why = photo_view(ap["grid"], ph)
                if why:
                    photo_left[why] += 1
                else:
                    labels.append((ph, lab))
            if a.photos == "replace":
                labels = [x for x in labels if (x[0].get("view") or {"kind": "full"})["kind"] == "full"][:1]
            if not (a.photos == "replace" and labels):
                ip = out / "images" / f"{rid}.png"
                cv2.imwrite(str(ip), crop)
                hashes.append({"id": rid, "sha256": hashlib.sha256(ip.read_bytes()).hexdigest(),
                               "dhash": dhash(crop)})
                rows.append(row)
            for ph, lab in labels:
                prid = rid if a.photos == "replace" else "R3_" + Path(ph["crop"]).stem
                pp = out / "images" / f"{prid}.jpg"
                turn = (t["rotation"] - ph.get("rotation", t["rotation"])) % 360
                if turn in ROT:
                    cv2.imwrite(str(pp), cv2.rotate(cv2.imread(str(phdir / ph["crop"])), ROT[turn]),
                                [cv2.IMWRITE_JPEG_QUALITY, 92])
                else:
                    shutil.copyfile(phdir / ph["crop"], pp)
                hashes.append({"id": prid, "sha256": hashlib.sha256(pp.read_bytes()).hexdigest(),
                               "dhash": dhash(cv2.imread(str(pp)))})
                rows.append(photo_row(row, prid, ph, None if lab is ap["grid"] else lab))
                n_photo += 1
                n_partial += (ph.get("view") or {}).get("kind") == "partial"
        db.close()
    aug_rows, aug_left = augmented_rows(Path(a.augmented), rows, out) if a.augmented else ([], Counter())
    for r in aug_rows:
        p = out / r["image"]
        hashes.append({"id": r["id"], "sha256": hashlib.sha256(p.read_bytes()).hexdigest(),
                       "dhash": dhash(cv2.imread(str(p)))})
    rows += aug_rows
    keep = {Path(r["image"]).name for r in rows} | {Path(r["page_image"]).name for r in rows}
    for d in ("images", "pages"):
        for f in (out / d).iterdir():
            if f.name not in keep:
                f.unlink()
    with open(out / "r3_tables.jsonl", "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    with open(out / "hashes.jsonl", "w", encoding="utf-8") as f:
        for h in hashes:
            f.write(json.dumps(h) + "\n")
    rep = [REHEARSAL, ""] if a.dry_run_allow_unchecked else []
    by_split = Counter(r["split"] for r in rows)
    rep += [f"# R3 export: {', '.join(dict.fromkeys(a.batches))}", "",
            f"Tables in the databases: {sum(seen.values())} ({', '.join(f'{b} {n}' for b, n in seen.items())})",
            f"Exported: {len(rows)} (train {by_split['train']}, eval {by_split['eval']}; "
            f"eval without a second check {sum(1 for r in rows if r['split'] == 'eval' and not r['checked_by'])})"]
    if any_machine:
        mrows = Counter(r["split"] for r in rows if r.get("label_method") == MACHINE_METHOD)
        rep += [f"Machine-confirmed, no person (label_method {MACHINE_METHOD}): tables train {n_machine['train']}, "
                f"eval {n_machine['eval']}; rows with their photo and augmented copies train {mrows['train']}, eval "
                f"{mrows['eval']}. Person-checked rows: train {by_split['train'] - mrows['train']}, eval "
                f"{by_split['eval'] - mrows['eval']}."]
    rep += [f"Left out: {sum(left.values())}", "", "| Left out because | Tables |", "|---|---|"]
    rep += [f"| {k} | {v} |" for k, v in left.most_common()]
    rep += ["", f"People file: {a.people}", f"Split registry: {SPLITS}", ""]
    if a.photos != "none":
        rep += [f"Phone photos (--photos {a.photos}): {n_photo} photo rows "
                + ("delivered in place of the digital crop" if a.photos == "replace" else "added to the digital rows")
                + f" ({n_partial} of them partial views)"
                + f"; accepted photos whose crop file is missing: {len(no_file)}", ""]
        rep += [f"- photo not delivered, {k}: {v}" for k, v in photo_left.most_common()] + (
            [""] if photo_left else [])
        rep += [f"- missing: {c}" for c in no_file] + ([""] if no_file else [])
    if a.augmented:
        rep += [f"Augmented rows (--augmented {a.augmented}): {len(aug_rows)}, train only, not counted in the R3 "
                "minimums by r3_check", ""]
        rep += [f"- augmented row not delivered, {k}: {v}" for k, v in aug_left.most_common()] + (
            [""] if aug_left else [])
    for k, ids in left_ids.items():
        if k.startswith(("eval", "saved by", "second checker", "labeller")):
            rep += [f"## {k}", ""] + [f"- {i}" for i in ids] + [""]
    (out / "export_report.md").write_text("\n".join(rep) + "\n")
    print("\n".join(rep))
    return {"seen": dict(seen), "exported": len(rows), "by_split": dict(by_split), "left": dict(left),
            "photo_rows": n_photo, "machine": dict(n_machine), "photo_partial": n_partial,
            "photo_left": dict(photo_left), "augmented_rows": len(aug_rows), "augmented_left": dict(aug_left)}


if __name__ == "__main__":
    main()
