# Arabic OCR Labeling: Google Models as Voters

OCRsaai project, 10 November 2026

## 1. Purpose

This report covers the second set of experiments on the same document: Google models as the third
voter, how close they are to Nuqta-4B and AIN-7B, and how many lines and pages pass with them.

Test document: `Agentic_AI_090725.V.pdf`, 82 A4 pages, 2,471 detected boxes on 78 text pages (the same
boxes as in the 9 November report). The Google models ran through the OpenRouter API, so every line
crop was sent to OpenRouter and Google. Nuqta-4B and AIN-7B readings are the stored ones from
9 November.

## 2. Setup

1. **Same inputs.** Every model got the same line crops as the local models (4 px padding, height at
   least 64 px) and the general prompt: "Transcribe the text in this image exactly as written,
   including diacritics and punctuation. Output only the text. If there is no text, output nothing."
2. **Settings.** Temperature 0, a 2,048-token limit, reasoning effort "low". Gemma 4 was also run with
   reasoning turned off (see Experiment 6).
3. **Vote.** The same normalization and rules as in the 9 November report. The scoring script
   reproduces that report's numbers (Nuqta = AIN 74%; majority rule with Qwen3.5-9B 87% and 8 / 78).

The majority rule is the one described in the 9 November report: A = AIN-7B and B = Nuqta-4B read
every box; if they agree the box passes, otherwise it passes with the reading that C agrees with,
and it fails if C agrees with neither.

## 3. Measures

- **Line agreement, line pass rate, page yield:** as in the 9 November report.
- **Cost:** the USD amount OpenRouter reports for each request, summed.
- **PDF text layer check:** the document is a digital PDF, so the text inside each box can be read
  from the PDF itself. This is used as the reference for ي/ى only. It is not used for other letters,
  because the text layer stores لا and the alef after ال in a different order and splits some tashkeel.

## 4. Experiment 6: screening on 20 boxes

Nine Google models with image input read 20 boxes spread evenly over the document. The table counts
answers equal to Nuqta-4B and to AIN-7B after normalization; with 20 boxes the counts only separate
good from bad models.

| Model | Price per 1M tokens (in / out) | Cost, 20 boxes | Answered | = Nuqta | = AIN | Main problem |
|---|---|---|---|---|---|---|
| gemini-4-argon | $2.00 / $10.00 | $0.050 | 20 | 15 | 13 | Small differences only: o for O, a stray mark after one URL, superscript digits |
| gemma-4-26b-a4b-it, reasoning off | $0.08 / $0.10 | $0.001 | 20 | 13 | 12 | Misspells التوكيلي on 3 lines; drops one word |
| gemma-4-31b-it, reasoning off | $0.20 / $0.40 | $0.001 | 20 | 12 | 10 | Spelling errors on 3 lines; moves words in 1 line; answers "There is no text in the image." for one empty box |
| gemini-3.1-pro-preview | $2.00 / $12.00 | $0.074 | 20 | 12 | 10 | Changes word order or drops the start of long Arabic lines (4 lines); adds a word from the line above; repeated one sentence until the token limit |
| gemini-3.5-flash | $1.50 / $9.00 | $0.120 | 20 | 10 | 9 | Changes word order on 4 long lines; adds bullet symbols |
| gemini-3.8-flash | $0.83 / $4.13 | $0.049 | 20 | 10 | 10 | One line in reversed word order; one answer is its own reasoning in English; one starts with "النص المكتوب في الصورة هو:" |
| gemini-3.5-flash-lite | $0.30 / $2.50 | $0.008 | 20 | 9 | 8 | Drops or reorders words on 9 of 20 lines |
| gemini-2.5-pro | $1.25 / $10.00 | $0.078 | 17 | 8 | 8 | Adds full tashkeel to 2 lines; one wrong word (تنتج for تتيح); no answer on 3 icon boxes |
| gemini-2.5-flash | $0.30 / $2.50 | $0.016 | 17 | 5 | 5 | Adds full tashkeel to 2 lines; writes التوليدي for التوكيلي on 2 lines; no answer on 3 icon boxes |

With reasoning effort "low", both Gemma 4 models returned empty answers on lines with text (31B on 2,
26B on 4) and wrote the word "empty" for 3 icon boxes. With reasoning off they answered every text
line and cost about a fifth as much, so the full runs use reasoning off. Gemini 2.5 Flash and Pro returned "Provider
returned an empty response" for the 3 icon boxes.

gemini-4-argon, gemma-4-31b-it and gemma-4-26b-a4b-it went to the full run. The other six models were
not run on all boxes.

## 5. Experiment 7: full run, agreement

All 2,471 boxes, the same scoring as Experiment 2 of the 9 November report.

| Model | Size | License | Arabic support (model card) | = Nuqta-4B | = AIN-7B | Cost, 2,471 boxes |
|---|---|---|---|---|---|---|
| gemini-4-argon | Not published | Google API terms | Not mentioned | **80%** | **81%** | $6.02 |
| gemma-4-31b-it | 31.3B | Apache-2.0 | General multilingual (35+ languages) | 66% | 63% | $0.11 |
| gemma-4-26b-a4b-it | 25.8B, 3.8B active | Apache-2.0 | General multilingual (35+ languages) | 59% | 57% | $0.08 |
| AIN-7B (local, for reference) | 8.3B, FP8 | MIT | Yes | 74% | – | – |
| Qwen3.5-9B (local, for reference) | 9.7B, FP8 | Apache-2.0 | General multilingual | 63% | 59% | – |

Pairwise agreement (lines):

| | Nuqta-4B | AIN-7B | gemini-4-argon | gemma-4-31b | gemma-4-26b | Qwen3.5-9B |
|---|---|---|---|---|---|---|
| Nuqta-4B | – | 74% | 80% | 66% | 59% | 63% |
| AIN-7B | 74% | – | 81% | 63% | 57% | 59% |
| gemini-4-argon | 80% | 81% | – | 69% | 61% | 64% |
| gemma-4-31b | 66% | 63% | 69% | – | 61% | 57% |
| gemma-4-26b | 59% | 57% | 61% | 61% | – | 53% |
| Qwen3.5-9B | 63% | 59% | 64% | 57% | 53% | – |

gemini-4-argon is the first model that agrees with Nuqta-4B and with AIN-7B more often than the two
agree with each other. The Gemma 4 models are close to Qwen3.5-9B.

Lines where Nuqta-4B and AIN-7B agree but the third model reads something else:

| Difference | gemini-4-argon | gemma-4-31b | Qwen3.5-9B |
|---|---|---|---|
| Different letters or words | 16 | 150 | 348 |
| Only ي/ى | 16 | 64 | 8 |
| Superscript digits or other look-alike forms | 14 | 23 | 0 |
| Tashkeel only | 8 | 123 | 82 |
| Punctuation or symbols only | 8 | 9 | 19 |
| Text vs. no text | 5 | 39 | 19 |
| Spacing only | 3 | 1 | 4 |
| **Total** | **70** | **409** | **480** |

gemini-4-argon writes footnote numbers as superscript digits (العالمي⁵⁸) where Nuqta and AIN write
plain digits (العالمي58). The page prints them as superscripts. The normalization treats ⁵⁸ and 58 as
different text.

## 6. Experiment 8: majority rule with Google models as C

A = AIN-7B, B = Nuqta-4B, C = each Google model, scored on the stored outputs.

| Voters (A, B, C) | A = B | C agrees with A | C agrees with B | Line pass rate | Page yield |
|---|---|---|---|---|---|
| AIN-7B, Nuqta-4B, gemini-4-argon | 74% | 9% | 9% | **92%** | **12 / 78** |
| AIN-7B, Nuqta-4B, gemma-4-31b | 74% | 5% | 8% | 87% | 9 / 78 |
| AIN-7B, Nuqta-4B, Qwen3.5-9B (current C) | 74% | 4% | 8% | 87% | 8 / 78 |
| AIN-7B, Nuqta-4B, gemma-4-26b | 74% | 5% | 7% | 86% | 9 / 78 |

Line outcomes with gemini-4-argon as C (2,471 lines):

| Outcome | Lines |
|---|---|
| AIN = Nuqta | 1,836 |
| gemini-4-argon agrees with AIN | 229 |
| gemini-4-argon agrees with Nuqta | 220 |
| Fails | 186 |

Pages that pass: 6 (14 boxes), 7 (13), 8 (43), 9 (42), 13 (53), 17 (3), 19 (21), 24 (32), 37 (1),
40 (32), 48 (16) and 50 (17). Page 11, which passes with Qwen3.5-9B, fails with gemini-4-argon.

Failed boxes per page for the other 66 pages:

| Failed boxes | 1 | 2 | 3 | 4 | 5 | 6 | 7–9 | 10+ |
|---|---|---|---|---|---|---|---|---|
| Pages | 17 | 21 | 12 | 8 | 5 | 1 | 0 | 2 |

With Qwen3.5-9B, 6 pages failed on one box; with gemini-4-argon, 17 do.

Under the unanimous rule (Nuqta-4B, AIN-7B, gemini-4-argon) 71% of lines pass and the page yield is
3 / 78 (pages 9, 17 and 37). Every other trio with a Google model stays at 2 / 78.

## 7. Experiment 9: ي/ى in the lines that C decides

Under the majority rule, C only matters on the 635 lines where AIN and Nuqta disagree. On 163 of them
the only difference is ي/ى, and on 141 of those AIN is the one writing ى. In the 9 November report the
document was checked by hand: it prints dotted ي in these words.

| C | C agrees with AIN | C agrees with Nuqta | Neither | Passing pages that hold a line where C agreed with AIN |
|---|---|---|---|---|
| gemini-4-argon | 97 | 34 | 32 | 3 of 12 (pages 13, 24, 40) |
| gemma-4-31b | 35 | 51 | 77 | 2 of 9 (pages 40, 48) |
| gemma-4-26b | 18 | 48 | 97 | 0 of 9 |
| Qwen3.5-9B | 8 | 69 | 86 | 0 of 8 |

The PDF text layer was checked for every word that differs on these lines:

| C | Lines where C agreed with AIN | PDF has ي | PDF has ى |
|---|---|---|---|
| gemini-4-argon | 97 | 97 | 0 |
| gemma-4-31b | 35 | 34 | 0 (1 not decided) |
| gemma-4-26b | 18 | 17 | 0 (1 not decided) |
| Qwen3.5-9B | 8 | 8 | 0 |

**On all 97 lines where gemini-4-argon sided with AIN on ي/ى, the page prints ي.** Under the majority
rule these 97 lines would be saved with a wrong ى. gemini-4-argon tends to write word-final ى the way
AIN does, so the two make the same mistake and the vote cannot catch it. Of its 12 passing pages, 9
have no such line, one more than Qwen3.5-9B (8, none of them with such a line).

**Manual check:** 20 random lines where gemini-4-argon decided between AIN and Nuqta, compared with a
600 DPI render and the PDF text layer.

| Result for the reading gemini-4-argon picked | Lines |
|---|---|
| Correct | 10 |
| Wrong: ى where the page prints ي | 6 |
| Words correct, but the printed bullet symbol (■, ◃) is left out | 2 |
| Unclear (tanween order أولاً / أولًا; a kasra inside a low-resolution embedded image) | 2 |

The correct picks include icons and a flag read as text by one model, a logo ("automaise") and a word
AIN left out (Section 8.2).

## 8. Examples

Line crops are rendered from the PDF at 300 DPI so the dots of ي stay visible.

### 8.1 Page 13: passes under majority with gemini-4-argon, but holds wrong ى labels

<img src="samples/or_p13.jpg" width="460">

Box colors: green, AIN and Nuqta agree; blue, gemini-4-argon agrees with one of them; red, the box
fails; gray, all three read no text. All 53 boxes pass. Of the 15 blue boxes, 5 (29, 34, 35, 36, 41)
take a reading with ى where the page prints ي, for example الاصطناعى، التقليدية التى، وهى.

### 8.2 Lines decided by gemini-4-argon

| Page, box | Line | Nuqta | AIN | gemini-4-argon | Correct reading |
|---|---|---|---|---|---|
| 63, 15 | <img src="samples/or_p63_box15.jpg" width="320"> | الاصطناعي التوكيلي في أتمتة التقارير… | الاصطناعى التوكيلى فى أتمتة التقارير… | same as AIN | Nuqta. The page prints ي |
| 59, 22 | <img src="samples/or_p59_box22.jpg" width="320"> | …تحدياً أمام تبني الذكاء الاصطناعي التوكيلي، إذ إن | …تحدياً أمام تبني الاصطناعي التوكيلي، إذ إن | same as Nuqta | Nuqta. AIN left out الذكاء |
| 25, 17 | <img src="samples/or_p25_box17.jpg" width="120"> | (empty) | China | (empty) | Nuqta. The box is a flag |
| 36, 43 | <img src="samples/or_p36_box43.jpg" width="120"> | automatise | automaise | same as AIN | AIN. The logo is spelled "automaise" |

### 8.3 Superscript footnote numbers (page 67, box 13): fails the unanimous rule

| Page, box | Line | Nuqta and AIN | gemini-4-argon | Correct reading |
|---|---|---|---|---|
| 67, 13 | <img src="samples/or_p67_box13.jpg" width="320"> | …الاقتصادي العالمي58، يتوقع… | …الاقتصادي العالمي⁵⁸، يتوقع… | gemini-4-argon. 58 is printed as a superscript |

The normalization counts the two readings as different text, so the line fails the unanimous rule.

### 8.4 Models dropped after screening

| Page, box | Line | Model | Reading | Correct reading |
|---|---|---|---|---|
| 65, 8 | <img src="samples/or_p65_box8.jpg" width="320"> | gemini-3.8-flash | .⁵³المهام تلك بكل للقيام الحلول هذه من كبيرة… | The words are in reverse order. gemini-4-argon reads this line exactly |
| 49, 9 | <img src="samples/or_p49_box9.jpg" width="320"> | gemini-3.8-flash | Wait, does it connect? Yes, it's connected at the bottom!… | The answer is the model's own reasoning |
| 54, 11 | <img src="samples/or_p54_box11.jpg" width="320"> | gemini-2.5-pro | وَيَتَوَقَّعُ الْمُنْتَدَى الِاقْتِصَادِيُّ الْعَالَمِيُّ… | Full tashkeel added; the page has a damma on one word only |
| 27, 60 | <img src="samples/or_p27_box60.jpg" width="320"> | gemini-3.1-pro | بينما تتيح شركات مثل… لبناء وكلاء الإنتاجية أو التطبيقات السحابية، | The start of the line was moved to the end |

On page 65, box 8, gemini-3.1-pro repeated one sentence until the token limit. On page 49, box 9, the
page prints للضمان (a typo in the document): Nuqta, AIN and gemini-4-argon copy it, and five other
model runs correct it to لضمان. On page 54, box 11, gemini-2.5-flash wrote التوليدي for التوكيلي.

## 9. Summary of results

| Setup | Line pass rate | Page yield | Cost, 2,471 boxes |
|---|---|---|---|
| Nuqta + AIN + Qwen3.5-9B, unanimous | 55% | 2 / 78 | local |
| Nuqta + AIN + gemini-4-argon, unanimous | 71% | 3 / 78 | $6.02 |
| AIN + Nuqta + Qwen3.5-9B, majority | 87% | 8 / 78 | local |
| AIN + Nuqta + gemma-4-31b, majority | 87% | 9 / 78 (2 with a wrong ى line) | $0.11 |
| AIN + Nuqta + gemini-4-argon, majority | 92% | 12 / 78 (3 with a wrong ى line) | $6.02 |

Findings:

1. gemini-4-argon reads this document better than any model tested so far, by agreement with
   Nuqta-4B and AIN-7B.
2. As voter C under the majority rule it raises the page yield from 8 to 12 pages, but part of the
   gain comes from agreeing with AIN on ى where the page prints ي (97 lines, 3 pages).
3. The Gemma 4 models are at the level of Qwen3.5-9B. They have open weights, but they do not fit on
   16 GB at FP8 and were not run locally.
4. Gemini 2.5 adds tashkeel that is not printed; Gemini 3.x changes the order of words in Arabic lines.
5. At $0.0024 per box, gemini-4-argon would cost about $2,400 per million boxes.

## 10. Decisions and next steps

| Item | Status |
|---|---|
| Voters | Unchanged: Nuqta-4B, AIN-7B, Qwen3.5-9B |
| Vote rule | Unchanged: unanimous; majority rule still under evaluation |
| gemini-4-argon as voter C | Open. Cloud API (crops leave the machine), $0.0024 per box, and Google's API terms limit using its output to develop competing models |
| ي/ى errors shared by AIN and the third voter | Open. They pass the majority rule unnoticed |
| Superscript digits (⁵⁸ vs. 58) | Open. Strict now; NFKC would make them equal |
| Gemma 4 locally | Not tested. Needs 4-bit quantization to fit 16 GB |
| Gemini 2.5 Pro, 2.5 Flash, 3.x | Tested on 20 boxes; not used further |
