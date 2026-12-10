"""Page text of an R3 page row checked against the PDF text layer (T's decision of 10 Dec 2026; free, no model, no
person). Runs from r3_pagerow.build_page on a page whose text outside the tables is Gemini's draft (pagetext, no
pagetext_final), when the batch's r3_export.page_text_check is true (tables.yaml: true; only page rows use it, so
table-crop rows and batch 1 and 2 never see it). The stored draft is never changed: the check works on the draft's
Markdown at export time and the row carries the result (page_text_check).

Two things are compared, line by line: the digit system of each number (Arabic-Indic or Latin) and the hamza forms
(أ إ آ ا ؤ ئ ء) of each Arabic word that holds one of them.

PDF side: the words of the text layer over the whole page (pdfnumbers.read_words: a rotated page, a page with no text
layer or a layer of glyph codes gives none; a scan has none), minus every word whose centre lies inside a table or
figure box of the draft's marks. Words are grouped into printed lines (cellboxes.text_lines, strict). Arabic text of
these layers is often stored back to front, in presentation forms, with ligatures, tatweel and broken word gaps, so a
PDF word is read as NFKC (presentation forms to base letters, lam-alef split), with diacritics, tatweel and invisible
marks dropped, and also back to front (raw text reversed then NFKC, and NFKC reversed with each alef-lam pair that a
split ligature left in the wrong order tried both ways). Two neighbouring words of a line joined are read the same
way (a word the layer broke in two). A PDF word with an unmapped glyph (U+FFFD, a private-use code, "(cid:") gives no
Arabic reading at all: its letter runs are pieces of other words (Umm Al-Qura: "ناصر" stored as "رس\ufffdان" gave
a false "ان"). Which of forward or back to front is used is decided once per page: the one
under which more of the page's Arabic words are found. Numbers are compared by their digits, sorted (order-free: some
layers store numbers or date parts back to front), and their script.

Matching: a word's skeleton is its letters with all seven hamza forms folded into one; a model word and a PDF word
are the same word when their skeletons are equal. A model line is paired with the PDF line(s) that hold most of its
skeletons and numbers, when that is at least half of them and at least two (one for a one-item line); several PDF
lines with the same best share are all kept. An item of the model line is "found" when a paired PDF line holds it.
For a found item the PDF forms are the spellings (letters) or scripts that the paired lines give for it:
  - the model's form is among them: nothing to do;
  - one PDF form, another than the model's: a hamza word is corrected to the PDF spelling (only the hamza letters
    change; the model's diacritics stay); a Latin number is written in Arabic-Indic digits when the layer has
    Arabic-Indic digits (a layer that stores Arabic-Indic codes prints them);
  - not settled by the layer: a model number in Arabic-Indic digits whose PDF number is Latin (these PDFs often
    store Latin digit codes that the font draws as Arabic-Indic: checked on GASTAT and Umm Al-Qura page images, and
    noted in pdfnumbers.py), and a PDF spelling that holds the same hamza letters as the model's in other places of
    the word (the layer's order around lam-alef ligatures is not sure: Umm Al-Qura printed "إلا", the layer read
    back to front gives "الإ"). r3_export.page_text_unsettled says what happens: hold (default; the page is held
    back) or keep (the model's text stays, counted in not_settled);
  - several PDF forms and none is the model's: the word cannot be aligned with confidence; the page is held back.
The page is also held back when its text has something to compare and the layer gives no words (scan, rotated, no
layer, glyph codes, unreadable), and when fewer than r3_export.page_text_min_found (default 0.5) of its items are
found (the layer does not cover the text). Every hold reason starts with "page text check: ".

check(markdown, marks, words, why, settings) is the pure part (tests feed it words); run(rec, prow, markdown, marks,
settings) reads the layer first. Both give {"markdown" (corrected), "reasons", "record"}: record is what the row
carries as page_text_check: layer ("ok" or why not), direction, items (numbers and hamza words compared), found,
corrected (list of {"line", "before", "after", "what"}), not_settled (the differences the layer cannot settle).

Checked on page images (r3b1, r3p1, 10 Dec): the layer's spelling was the printed one for اكتوبر, المنشآة, فاكثر,
الآتية, أولية, اعمال, للتامينات, الأقتصاديه and الأول, where Gemini had written another hamza form.
"""
from __future__ import annotations

import itertools
import json
import re
import unicodedata

from ocrsaai.textnorm import INVISIBLE, TASHKEEL

from .pdftext import NUM

HAMZA = "أإآاؤئء"
FOLD = str.maketrans({c: "ا" for c in HAMZA})
ARABIC_RUN = re.compile("[ء-غف-يٱ-ۓً-ٰٟـ]+")
LETTER = re.compile("[ء-غف-يٱ-ۓ]")
AR_DIGIT = re.compile("[٠-٩۰-۹]")
LATIN_DIGIT = re.compile("[0-9]")
TO_ARABIC = str.maketrans("0123456789", "٠١٢٣٤٥٦٧٨٩")
DIGIT_OF = str.maketrans("٠١٢٣٤٥٦٧٨٩۰۱۲۳۴۵۶۷۸۹", "01234567890123456789")
ALEF_LAM = re.compile("([اأإآ])ل")
BROKEN = re.compile("[\uFFFD\uE000-\uF8FF]|\\(cid:")
DEFAULTS = {"page_text_check": True, "page_text_min_found": 0.5, "page_text_unsettled": "hold"}
PREFIX = "page text check: "


def letters(s: str) -> str:
    """NFKC, then diacritics, tatweel and invisible marks dropped."""
    return TASHKEEL.sub("", INVISIBLE.sub("", unicodedata.normalize("NFKC", s))).replace("ـ", "")


def skeleton(form: str) -> str:
    return form.translate(FOLD)


def runs(s: str) -> list[str]:
    """The Arabic letter runs of an already normalised text."""
    return [m.group(0) for m in ARABIC_RUN.finditer(s) if len(m.group(0)) >= 2]


def swaps(s: str) -> list[str]:
    """s with each alef-lam pair turned to lam-alef or not, all combinations (at most 8)."""
    at = [m.start() for m in ALEF_LAM.finditer(s)][:3]
    out = []
    for pick in itertools.product((False, True), repeat=len(at)):
        t = list(s)
        for i, on in zip(at, pick):
            if on:
                t[i], t[i + 1] = t[i + 1], t[i]
        out.append("".join(t))
    return out


def readings(raw: str, back: bool) -> list[str]:
    """The Arabic runs a PDF word can stand for, forward or back to front; none for a word with an unmapped glyph."""
    if BROKEN.search(raw):
        return []
    if not back:
        return runs(letters(raw))
    out = []
    for s in {letters(raw[::-1]), letters(raw)[::-1]}:
        for t in swaps(s):
            out += runs(t)
    return out


def script(tok: str) -> str:
    return "arabic" if AR_DIGIT.search(tok) else "latin"


def num_key(tok: str) -> str:
    return "".join(sorted(re.sub(r"\D", "", tok.translate(DIGIT_OF))))


def pdf_lines(words: list[dict], back: bool) -> list[dict]:
    """Per printed line: Arabic skeleton -> set of spellings, number key -> set of scripts."""
    from .cellboxes import text_lines
    out = []
    for L in text_lines(words, strict=True):
        ws = sorted(L["words"], key=lambda w: w["x0"])
        texts = [w["text"] for w in ws] + [a["text"] + b["text"] for a, b in zip(ws, ws[1:])] + \
                [b["text"] + a["text"] for a, b in zip(ws, ws[1:])]
        ar: dict[str, set] = {}
        for t in texts:
            for f in readings(t, back):
                ar.setdefault(skeleton(f), set()).add(f)
        nums: dict[str, set] = {}
        for w in ws:
            for m in NUM.finditer(unicodedata.normalize("NFKC", w["text"])):
                if num_key(m.group(0)):
                    nums.setdefault(num_key(m.group(0)), set()).add(script(m.group(0)))
        out.append({"ar": ar, "nums": nums})
    return out


def model_items(line: str) -> list[dict]:
    """Numbers and Arabic words of a model line: {kind, start, end, text, key, form}. Every Arabic word is an item
    for pairing lines; only words with a hamza form are compared."""
    items = []
    for m in NUM.finditer(line):
        if num_key(m.group(0)):
            items.append({"kind": "num", "start": m.start(), "end": m.end(), "text": m.group(0),
                          "key": num_key(m.group(0)), "form": script(m.group(0))})
    for m in ARABIC_RUN.finditer(line):
        f = letters(m.group(0))
        if len(f) >= 2 and f == TASHKEEL.sub("", m.group(0)).replace("ـ", ""):
            items.append({"kind": "ar", "start": m.start(), "end": m.end(), "text": m.group(0), "key": skeleton(f),
                          "form": f, "hamza": any(c in HAMZA for c in f)})
    return items


def has(pl: dict, it: dict) -> bool:
    return it["key"] in (pl["nums"] if it["kind"] == "num" else pl["ar"])


def pair(items: list[dict], lines: list[dict]) -> list[dict]:
    """The PDF lines paired with a model line (see the doc), or []."""
    keys = {(it["kind"], it["key"]) for it in items}
    if not keys:
        return []
    by_key = {k: next(it for it in items if (it["kind"], it["key"]) == k) for k in keys}
    score = [sum(has(pl, by_key[k]) for k in keys) for pl in lines]
    best = max(score, default=0)
    if best < min(2, len(keys)) or best < 0.5 * len(keys):
        return []
    return [pl for pl, s in zip(lines, score) if s == best]


def corrected_word(text: str, form: str) -> str:
    """The model's word with its hamza letters taken from the PDF spelling form (same skeleton)."""
    out, i = [], 0
    for ch in text:
        if TASHKEEL.match(ch) or ch == "ـ":
            out.append(ch)
            continue
        out.append(form[i] if ch in HAMZA else ch)
        i += 1
    return "".join(out)


def content_lines(markdown: str) -> list[tuple[int, str]]:
    from .r3_pagetext import MARK
    return [(i, ln) for i, ln in enumerate(markdown.splitlines())
            if ln.strip() and not MARK.fullmatch(ln.strip()) and not ln.strip().startswith("<img")]


def inside(w: dict, b) -> bool:
    x, y = (w["x0"] + w["x1"]) / 2, (w["top"] + w["bottom"]) / 2
    return b[0] <= x <= b[2] and b[1] <= y <= b[3]


def check(markdown: str, marks: dict, words: list[dict], why: str, st: dict) -> dict:
    lines = content_lines(markdown)
    todo = [(i, ln, model_items(ln)) for i, ln in lines]
    n_items = sum(1 for _, _, its in todo for it in its if it["kind"] == "num" or it["hamza"])
    rec = {"layer": why or "ok", "direction": None, "items": n_items, "found": 0, "corrected": [], "not_settled": 0}
    res = {"markdown": markdown, "reasons": [], "record": rec}
    if not n_items:
        return res
    if why:
        res["reasons"].append(PREFIX + f"the PDF text layer cannot be used ({why})")
        return res
    boxes = [m["box"] for k, m in marks.items() if k != "size"]
    out = [w for w in words if not any(inside(w, b) for b in boxes)]
    found_by = {}
    for back in (False, True):
        pls = pdf_lines(out, back)
        allar = set().union(*(pl["ar"] for pl in pls)) if pls else set()
        found_by[back] = (sum(1 for _, _, its in todo for it in its if it["kind"] == "ar" and it["key"] in allar),
                          pls)
    back = found_by[True][0] > found_by[False][0]
    rec["direction"] = "back to front" if back else "forward"
    pls = found_by[back][1]
    new = markdown.splitlines()
    unsure, unsettled = [], []
    for i, ln, its in todo:
        cands = pair(its, pls)
        edits = []
        for it in its:
            if it["kind"] == "ar" and not it["hamza"]:
                continue
            forms = set().union(*((pl["nums"] if it["kind"] == "num" else pl["ar"]).get(it["key"], set())
                                  for pl in cands)) if cands else set()
            if not forms:
                continue
            rec["found"] += 1
            if it["form"] in forms:
                continue
            if it["kind"] == "num":
                if forms == {"arabic"}:
                    edits.append((it, it["text"].translate(TO_ARABIC), "digits: Arabic-Indic in the PDF"))
                else:
                    unsettled.append(("digits", it["text"]))
            elif len(forms) == 1:
                f = next(iter(forms))
                if sorted(c for c in f if c in HAMZA) == sorted(c for c in it["form"] if c in HAMZA):
                    unsettled.append(("hamza", it["text"]))
                else:
                    edits.append((it, corrected_word(it["text"], f), "hamza"))
            else:
                unsure.append(it["text"])
        if edits:
            edits.sort(key=lambda e: e[0]["start"])
            s = ln
            for it, after, _ in sorted(edits, key=lambda e: -e[0]["start"]):
                s = s[:it["start"]] + after + s[it["end"]:]
            new[i] = s
            rec["corrected"].append({"line": i, "before": ln, "after": s,
                                     "what": [f"{what}: {it['text']} -> {after}" for it, after, what in edits]})
    if rec["corrected"]:
        res["markdown"] = "\n".join(new)
    if rec["found"] < st["page_text_min_found"] * n_items:
        res["reasons"].append(PREFIX + f"only {rec['found']} of {n_items} numbers and hamza words found in the PDF "
                              "text layer")
    if unsure:
        res["reasons"].append(PREFIX + f"cannot align with confidence: {', '.join(unsure[:5])}")
    rec["not_settled"] = len(unsettled)
    if unsettled and st["page_text_unsettled"] != "keep":
        dig = [t for k, t in unsettled if k == "digits"]
        ham = [t for k, t in unsettled if k == "hamza"]
        if dig:
            res["reasons"].append(PREFIX + "Arabic-Indic digits in the page text, Latin in the PDF text layer (not "
                                  f"settled by the layer): {', '.join(dig[:5])}")
        if ham:
            res["reasons"].append(PREFIX + "hamza in another place of the word in the PDF text layer (not settled by "
                                  f"the layer): {', '.join(ham[:5])}")
    return res


def run(rec: dict, prow, markdown: str, marks: dict, st: dict) -> dict:
    """check() with the page's text layer read from its PDF."""
    from .common import local
    from .pdfnumbers import read_words
    if not any(it["kind"] == "num" or it["hamza"] for _, ln in content_lines(markdown) for it in model_items(ln)):
        return check(markdown, marks, [], "", st)
    if rec.get("scan"):
        return check(markdown, marks, [], "scan", st)
    W, H = json.loads(prow["size"]) if prow["size"] else marks.get("size") or (None, None)
    if not W:
        return check(markdown, marks, [], "no page size", st)
    try:
        words, why = read_words(str(local(rec["pdf"])), rec["page"], [0, 0, W, H], (W, H))
    except Exception as e:
        words, why = [], f"text layer unreadable: {str(e)[:80]}"
    if not why and not words:
        why = "no text layer"
    return check(markdown, marks, words, why, st)
