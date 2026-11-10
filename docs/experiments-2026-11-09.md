# Arabic OCR Labeling: Experiment Report

OCRsaai project, 9 November 2026

## 1. Purpose

This report covers the first experiments on one real document: which models to use as voters, how
often they agree, and how many pages survive the voting.

Test document: `Agentic_AI_090725.V.pdf`, 82 A4 pages, mostly Arabic with English terms and four pages of
English references. All models ran locally on one RTX 5080 (16 GB) through vLLM.

## 2. Pipeline

1. **Ingest.** Each PDF page is rendered at 200 DPI. Duplicate pages are removed.
2. **Detect.** PP-OCRv5 server detection finds the text lines. A second detector (PP-OCRv5 mobile) finds
   text the first one missed; those boxes are voted on as well. PP-DocLayout gives paragraphs and reading order.
3. **Read.** Each line box is cropped and sent to the voter models.
4. **Vote.** Readings are compared after a light normalization (Unicode NFC, Arabic presentation forms to
   base letters, tatweel and invisible marks removed). Tashkeel, punctuation, ي/ى, hamza forms and digit
   style must match exactly. A box that all voters read as empty (an icon or decoration) is ignored.
5. **Page rule.** If any box on a page fails the vote, the whole page is dropped. Every saved page is
   therefore fully labeled.
6. **Save.** Accepted pages are uploaded to a private Hugging Face dataset.

Two vote rules were tested:

- **Unanimous:** all three voters must give the same reading.
- **Majority (2 of 3):** voters A and B read every box. If they agree, the box passes. If not, voter C
  reads it, and the box passes with the reading C agrees with. If C agrees with neither, the box fails.

## 3. Measures

- **Line agreement:** share of the 2,471 detected boxes on which two models give the same normalized reading
  (both empty also counts as agreement).
- **Line pass rate:** share of boxes that pass the vote rule.
- **Page yield:** pages where every box passes, out of the 78 pages that contain text
  (the other 4 pages are blank and always kept).

## 4. Data preparation

- 82 pages ingested. The perceptual-hash duplicate check flagged page 79 (English references) as a copy of
  page 52 (Arabic text with a photo); their hashes differ by only 4 bits. A pixel comparison was added: a
  hash match now counts only if fewer than 1% of pixels differ at 256 px width. Different pages differ
  by 15–34%, a recompressed copy of the same page by 0%.
- Detection took 9 seconds for all 82 pages: 2,389 line boxes from the main detector, 82 extra boxes
  from the second detector (39 pages), and 4 blank pages (2, 3, 80, 81).

## 5. Experiment 1: first voter set, unanimous rule

Voters: Nuqta-Arabic-OCR-4B (A), dots.ocr (B), Qwen3-VL-8B (C).

| Agreement | Lines |
|---|---|
| Nuqta = dots.ocr | 55% |
| Nuqta = Qwen3-VL | 57% |
| dots.ocr = Qwen3-VL | 45% |
| All three | 40% |
| Page yield | 2 / 78 (pages 17 and 37, image pages with 1–3 lines) |

Disagreements between Nuqta and dots.ocr:

| Type | Lines |
|---|---|
| Different letters | 561 |
| Output continues past the line (repetition, Chinese characters) | 292 |
| Punctuation or spacing only | 95 |
| Tashkeel only | 79 |
| Text vs. no text | 68 |
| Markdown added (`#`, trailing `|`) | 22 |

Relaxing the normalization did not change the page yield:

| Variant | 3 voters, lines | 3 voters, pages | Nuqta + Qwen3-VL only, lines | pages |
|---|---|---|---|---|
| Strict | 40% | 2 / 78 | 57% | 2 / 78 |
| Tanween order unified, Markdown stripped | 42% | 2 / 78 | 58% | 2 / 78 |
| Tashkeel ignored | 44% | 2 / 78 | 61% | 2 / 78 |

We kept the strict rules.

## 6. Experiment 2: model comparison

Every model read all 2,471 boxes with the same crops. Models that answer in HTML (Qari, Chandra 2,
Surya 2) had their tags removed before comparison. Since there is no ground truth yet, the table uses
agreement with Nuqta-4B and AIN-7B, the two strongest models, as a proxy.

| Model | Size | License | Arabic support (model card) | = Nuqta-4B | = AIN-7B |
|---|---|---|---|---|---|
| Nuqta-Arabic-OCR-4B | 4.7B | Apache-2.0 | Yes (Arabic OCR model) | – | 74% |
| Nuqta-Arabic-OCR-0.8B | 0.9B | Apache-2.0 | Yes | 79% | 71% |
| AIN-7B | 8.3B, FP8 | MIT | Yes (Arabic–English) | 74% | – |
| Qwen3.5-9B | 9.7B, FP8 | Apache-2.0 | General multilingual | 63% | 59% |
| Qwen3-VL-8B | 8B, FP8 | Apache-2.0 | General multilingual | 57% | 54% |
| dots.ocr | 3B | MIT | Multilingual | 55% | n/a |
| Chandra OCR 2 | 5.3B | OpenRAIL-M (revenue limit) | Yes (90+ languages) | 55% | 53% |
| Qari-OCR v0.3 | 2.2B | Apache-2.0 | Yes (Arabic only) | 48% | 47% |
| PaddleOCR-VL-1.6 | 0.9B | Apache-2.0 | Yes (109 languages) | 46% | 44% |
| Qwen2-VL-7B | 8.3B, FP8 | Apache-2.0 | Yes (listed) | 40% | 39% |
| Falcon-OCR | 0.27B | Apache-2.0 | Not mentioned | 20% | 19% |
| GLM-OCR | 1.3B | MIT | Not listed | 19% | 18% |
| Surya OCR 2 | 0.7B | OpenRAIL-M (revenue limit) | Yes (91 languages) | 6% | 7% |

Notes on individual models:

- **Nuqta-0.8B** is a smaller version of Nuqta-4B trained on the same data. Its high agreement is
  expected, and it is not used as an independent voter.
- **dots.ocr** often continues writing after the line ends and adds Markdown.
- **Qari** wraps text in HTML, repeats words and sometimes inserts Cyrillic letters.
- **PaddleOCR-VL** drops characters (م, %), skips words and uses Latin commas.
- **GLM-OCR** reads English well but produces fluent, wrong Arabic.
- **Surya 2** adds a stray word ("نالة") at the start of 621 lines or returns fragments. Surya is designed to run
  through its own library, which preprocesses images; a plain request may underrate it.
- **Chandra 2** reads Arabic well but adds tashkeel that is not printed (for example يُنْبَنَى for يُبنى)
  and wraps every answer in HTML layout tags. The first run used a length limit that cut off 270 answers;
  the numbers here are from a second run with a 1,024-token limit (32 answers still cut off).
- **Falcon-OCR** reads English well and some Arabic, but makes frequent letter and number errors on
  Arabic, adds Markdown headings and sometimes outputs long runs of dots. Its end-of-answer token
  (`<|end_of_query|>`) was removed before comparison.

Pairwise agreement (lines):

| | Nuqta-4B | AIN-7B | Nuqta-0.8B | Qwen3.5-9B | Qwen3-VL-8B | Qari | PaddleOCR-VL |
|---|---|---|---|---|---|---|---|
| Nuqta-4B | – | 74% | 79% | 63% | 57% | 48% | 46% |
| AIN-7B | 74% | – | 71% | 59% | 54% | 47% | 44% |
| Nuqta-0.8B | 79% | 71% | – | 60% | 53% | 46% | 44% |
| Qwen3.5-9B | 63% | 59% | 60% | – | 51% | 41% | 42% |
| Qwen3-VL-8B | 57% | 54% | 53% | 51% | – | 37% | 39% |
| Qari | 48% | 47% | 46% | 41% | 37% | – | 33% |
| PaddleOCR-VL | 46% | 44% | 44% | 42% | 39% | 33% | – |

## 7. Experiment 3: voter combinations, unanimous rule

All three-model combinations were scored (Nuqta-0.8B excluded). Top results:

| Voters | All three agree (lines) | Page yield |
|---|---|---|
| Nuqta-4B + AIN-7B + Qwen3.5-9B | 55% | 2 / 78 |
| Nuqta-4B + AIN-7B + Qwen3-VL-8B | 50% | 2 / 78 |
| Nuqta-4B + AIN-7B + dots.ocr | 48% | 2 / 78 |
| Nuqta-4B + Qwen3.5-9B + Qwen3-VL-8B | 45% | 2 / 78 |
| Nuqta-4B + dots.ocr + Qwen3-VL-8B (first set) | 40% | 2 / 78 |

The voters were changed to Nuqta-4B (A), AIN-7B (B) and Qwen3.5-9B (C). Line agreement rose from 40% to 55%,
but the page yield stayed at 2 of 78: with about 30 lines per page, at least one disagreement is almost certain.

Full run with the new voters (unanimous rule):

| Stage | Pages in | Passed |
|---|---|---|
| Nuqta vs. AIN | 78 | 5 |
| Nuqta vs. Qwen3.5-9B | 5 | 2 |
| Saved | | 6 (4 blank + pages 17 and 37) |

On pages 6, 7 and 9, Nuqta and AIN agreed on every box (14, 13 and 42 boxes); Qwen3.5-9B disagreed on 2–3 boxes per page.

## 8. Experiment 4: manual check of disagreements

Line images were compared with the model outputs. For ي/ى, each line was checked against a 600 DPI
render and the PDF text layer, and confirmed by hand. A first pass done on small 200 DPI crops
misread dotted ي as ى, because the dots disappear when the line image is scaled down; those
results were discarded.

**Sample 1:** 12 lines where the first voter set disagreed. Approximately correct: Nuqta 8, dots.ocr 4, Qwen3-VL 3.

**Sample 2:** 14 random lines where AIN and Nuqta disagreed. Correct: Nuqta 6, AIN 4, neither 3, unclear 1.

| What the page shows | Nuqta-4B | AIN-7B |
|---|---|---|
| Word-final ي ("الاصطناعي", "التوكيلي", "في", "الذاتي"), 4 lines | correct | writes ى |
| "الحوسبية", "لإنجاز" | correct | wrong |
| "https://un-" | drops the hyphen | correct |
| "المؤسسية :" (space before colon) | removes the space | correct |
| Gear icon, dot icon | outputs "ملاحظة", "م" | empty (correct) |
| Single line of text (page 57) | adds half a sentence | writes "الذى" and a bullet symbol |

Findings:

- No model is reliably correct. Nuqta is more accurate on letters and on ي, but sometimes adds text that is
  not in the box and reads icons as letters. AIN often writes word-final ي as ى; it is better on spacing,
  hyphens and icons.
- The document uses dotted ي in the words checked. ى appears only where it belongs (على، إلى، مستوى).
- ي/ى disagreements are mostly AIN errors, not ambiguity in the document.

## 9. Experiment 5: majority rule (2 of 3)

The majority rule was scored on the stored outputs of all models. Results for the best combinations:

| Voters (A, B, C) | A = B | C agrees with A | C agrees with B | Line pass rate | Page yield |
|---|---|---|---|---|---|
| AIN-7B, Nuqta-4B, Qwen3.5-9B | 74% | 4% | 8% | **87%** | **8 / 78** |
| AIN-7B, Nuqta-4B, Qwen3-VL-8B | 74% | 4% | 7% | 86% | 7 / 78 |
| AIN-7B, Nuqta-4B, Chandra OCR 2 | 74% | 4% | 6% | 84% | 7 / 78 |
| AIN-7B, Nuqta-4B, PaddleOCR-VL | 74% | 2% | 5% | 82% | 6 / 78 |
| AIN-7B, Nuqta-4B, Qari | 74% | 3% | 4% | 81% | 5 / 78 |
| AIN-7B, Nuqta-4B, Qwen2-VL-7B | 74% | 3% | 4% | 81% | 7 / 78 |
| AIN-7B, Nuqta-4B, GLM-OCR | 74% | 2% | 2% | 79% | 6 / 78 |
| AIN-7B, Nuqta-4B, Falcon-OCR | 74% | 1% | 1% | 77% | 6 / 78 |
| AIN-7B, Nuqta-4B, Surya OCR 2 | 74% | 1% | 1% | 76% | 6 / 78 |

With AIN-7B and Nuqta-4B as A and B, voter C only reads the 26% of lines they disagree on.

Line outcomes with AIN-7B, Nuqta-4B and Qwen3.5-9B (2,471 lines):

| Outcome | Lines |
|---|---|
| AIN = Nuqta | 1,836 |
| Qwen3.5-9B agrees with AIN | 107 |
| Qwen3.5-9B agrees with Nuqta | 206 |
| Fails | 322 |

Pages that pass: 6 (14 boxes), 7 (13), 8 (43), 9 (42), 11 (5), 17 (3), 37 (1) and 48 (16).
Unlike the unanimous rule, this includes four full text pages.

Failed boxes per page for the other 70 pages:

| Failed boxes | 1 | 2 | 3 | 4 | 5 | 6 | 7–9 | 10+ |
|---|---|---|---|---|---|---|---|---|
| Pages | 6 | 13 | 11 | 11 | 10 | 6 | 7 | 6 |

The majority rule accepts a line when two models agree and the third does not. If two models make the
same mistake (for example both write ى for a printed ي), the error is accepted, so the manual QA sample
matters more under this rule.

## 10. Examples

Examples are taken from the full run with the unanimous rule (A = Nuqta-4B, B = AIN-7B, C = Qwen3.5-9B).
Box colors: green, all voters agree; red, voters disagree; gray, all voters read no text (ignored);
blue, not read by C because the page already failed at B.

### 10.1 Blank page (page 2): saved

<img src="samples/p02.jpg" width="300">

No detector found text. The page is kept as a "no text" example.

### 10.2 Image page (page 17): saved

<img src="samples/p17.jpg" width="300">

Three boxes ("AI", "Agent", "17"), read the same by all voters. Pages with very few lines are the only
text pages that passed under the unanimous rule.

### 10.3 Table of contents (page 9): dropped at C, passes under majority

<img src="samples/p09.jpg" width="460">

| Box | Line | Nuqta | AIN | Qwen3.5-9B | Correct reading |
|---|---|---|---|---|---|
| 17 | <img src="samples/p09_box17.jpg" width="320"> | سابعاً: خارطة طريق لتبني الذكاء الاصطناعي التوكيلي | same as Nuqta | سابعا: خارطة طريق **لبنى** الذكاء الاصطناعي التوكيلي | Nuqta/AIN |
| 41 | <img src="samples/p09_box41.jpg" width="320"> | الذكاء الاصطناعي التوكيلي تقنياته وتطبيقاته الوطنية | same as Nuqta | …**تقنيات**… | Nuqta/AIN |

Nuqta and AIN agreed on all 42 boxes. The page fails the unanimous rule because of Qwen3.5-9B and
passes the majority rule.

### 10.4 Page 6: dropped at C, passes under majority

<img src="samples/p06.jpg" width="460">

| Box | Line | Nuqta and AIN | Qwen3.5-9B | Correct reading |
|---|---|---|---|---|
| 3 | <img src="samples/p06_box3.jpg" width="320"> | …المهارات أولًا… | …المهارات أولاً… | Same on screen; only the tanween/alef order differs |
| 6 | <img src="samples/p06_box6.jpg" width="320"> | …القطاعات **ذوات** | …القطاعات **ذات** | Nuqta/AIN |
| 10 | <img src="samples/p06_box10.jpg" width="320"> | …المستمر **وتعظيم** القيمة… | …المستمر **وتعميم** القيمة… | Nuqta/AIN |

### 10.5 Page 7 (image page): dropped at C, passes under majority

<img src="samples/p07.jpg" width="460">

| Box | Line | Nuqta | AIN | Qwen3.5-9B | Correct reading |
|---|---|---|---|---|---|
| 6 | <img src="samples/p07_box6.jpg" width="200"> | AD | AD | ad | Nuqta/AIN |
| 9 | <img src="samples/p07_box9.jpg" width="80"> | (empty) | +++ | ✧･ﾟ: \*✧･ﾟ:\* ﾉ\*･ﾟ… | Icon. "+++" has no letter or digit, so it counts as empty; Qwen's output contains a Japanese character, which counts as text |
| 12 | <img src="samples/p07_box12.jpg" width="120"> | Q | Q | q | Nuqta/AIN |

### 10.6 Dense Arabic page (page 4): dropped at B (35 boxes, 11 failed)

<img src="samples/p04.jpg" width="460">

| Box | Line | Nuqta | AIN | Correct reading |
|---|---|---|---|---|
| 2 | <img src="samples/p04_box2.jpg" width="320"> | …من (1.3) مليار دولار عام 2023م إلى (3.8) مليارات دولار | …من (3.8) مليارات دولار 2023م إلى (1.3) مليار دولار عام | Nuqta. AIN reversed the order of the numbers |
| 13 | <img src="samples/p04_box13.jpg" width="240"> | (Language Models - LLMs). | (LLMs Language Models -). | Nuqta. AIN reordered the words |
| 16, 30 | <img src="samples/p04_box16.jpg" width="320"> | (Al Agent) | (AI Agent) | AIN. Nuqta reads capital I as lowercase l |
| 18 | <img src="samples/p04_box18.jpg" width="320"> | ذكى قادر… | ذكي قادر… | AIN |
| 22 | <img src="samples/p04_box22.jpg" width="320"> | …والاجتماعي… العالمي | …والاجتماعى… العالمى | Nuqta |
| 3 | <img src="samples/p04_box3.jpg" width="320"> | حلولًا | حلولاً | Same on screen (tanween order) |

Both models make errors on different lines, mostly ي/ى. On a 35-line page at least one mismatch is very likely.

### 10.7 English references (page 76): dropped at B (39 boxes, 7 failed)

<img src="samples/p76.jpg" width="460">

| Box | Line | Nuqta | AIN | Correct reading |
|---|---|---|---|---|
| 16 | <img src="samples/p76_box16.jpg" width="320"> | …An Executive Playbook | …An Executive Play- | AIN. Nuqta completed a word that is cut at the line end |
| 26 | <img src="samples/p76_box26.jpg" width="320"> | https://www.linkedin.com/report/… | com/report/… | AIN. Nuqta added text from the previous line |
| 29 | <img src="samples/p76_box29.jpg" width="320"> | …/report/agnosticic-ai- | …/report/agentic-ai- | AIN |
| 30 | <img src="samples/p76_box30.jpg" width="120"> | (2024). | THORNS (2024). | Nuqta. AIN read part of the line above |
| 9 | <img src="samples/p76_box9.jpg" width="320"> | Artificial Intilligence (Al) | Artificial Intelligence (AI) | AIN |

Nuqta is weaker on English and tends to complete or correct words. AIN sometimes picks up fragments of
neighboring lines that fall inside the box.

### 10.8 Icon read as a letter (page 11): dropped at B (5 boxes, 1 failed)

<img src="samples/p11.jpg" width="460">

| Box | Line | Nuqta | AIN | Correct reading |
|---|---|---|---|---|
| 3 | <img src="samples/p11_box3.jpg" width="120"> | M | ... | AIN. The box is an icon |

An icon is ignored only if every voter reads no text. Nuqta read "M", so the box fails. Under the
majority rule this page passes, because Qwen3.5-9B also read no text.

## 11. Summary of results

| Setup | Line pass rate | Page yield |
|---|---|---|
| Nuqta + dots.ocr + Qwen3-VL, unanimous | 40% | 2 / 78 |
| Nuqta + AIN + Qwen3.5-9B, unanimous | 55% | 2 / 78 |
| AIN + Nuqta + Qwen3.5-9B, majority | 87% | 8 / 78 |

Main sources of disagreement in this document:

| Pattern | Pages | Effect |
|---|---|---|
| ي vs. ى | 4, 13, 50, 64, 74 | Largest source of disagreement; mostly AIN writing word-final ي as ى |
| Tanween order (اً vs. ًا) | 4, 6 | Same on screen, fails under strict comparison |
| Model completes or adds text | 7, 11, 76 | Nuqta on English and icons; Qwen3.5-9B on icons |
| Text from neighboring lines inside the box | 76 | Mostly AIN |
| Letter case (AI/Al, AD/ad) | 4, 7, 76 | Breaks exact match on English |
| Many lines per page | 4, 9, 76 | One failed box drops the page |

## 12. Decisions and next steps

| Item | Status |
|---|---|
| Voters | Nuqta-4B, AIN-7B, Qwen3.5-9B |
| Vote rule | Majority rule under evaluation; pipeline still uses the unanimous rule |
| Tanween order | Kept strict |
| Page rule | Whole page; a page with any failed box is dropped |
| Duplicates | Hash match confirmed by pixel comparison |
| Gemini 2.5 Pro, 2.5 Flash, 3.5 Flash | Not tested yet (cloud API, needs a key) |
