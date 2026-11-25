# Experiments

Scripts behind [docs/experiments-2026-11-09.md](../docs/experiments-2026-11-09.md) and
[docs/experiments-2026-11-10.md](../docs/experiments-2026-11-10.md). They read the pipeline's state
(`DATA_ROOT/state.db`) and never change page states.

| File | What it does |
|---|---|
| `core.sh` | Runs one of these Python scripts inside the core container |
| `read_all_boxes.py` | Reads every detected box with one model, saves `DATA_ROOT/reports/diag_<name>.json` |
| `run_models.sh` | Serves each local model on port 8004 and runs `read_all_boxes.py` with it |
| `run_gemini.sh` | Same for Gemini models through Google's API (needs `GEMINI_API_KEY` in `.env`) |
| `read_openrouter.py` | Same for models on OpenRouter (needs `OPENROUTER_API_KEY` in `.env`), with cost per run |
| `analyze.py` | Agreement tables, unanimous and majority rule scores, ي/ى and screening tables |
| `check_yaa_pdf.py` | Checks ي/ى against the PDF text layer on the lines a third model decides |
| `make_samples.py` | Example pages with colored boxes and line crops for `docs/samples/` (9 November) |
| `make_samples_openrouter.py` | Line crops and the page image for the 10 November report |
| `build_pdf.py` | Builds the PDF version of a report |
| `sample_pages.py` | Picks N random pages from a folder of PDFs and saves them as images for ingest |
| `judge_openrouter.py` | VLM judge on OpenRouter for lines where Nuqta-4B and AIN-7B disagree; flags lines it reads differently from both |
| `review_judge.py` | Review page for the judged and flagged lines (http://127.0.0.1:7860) |
| `share_review.sh` | Shares the review page through ngrok, several test folders in one queue |
| `export_hf.py` | Builds the V1 Hugging Face Parquet from copies of the test databases |
| `failure_analysis.py` | Types of differences between Nuqta-4B, AIN-7B and the judge in V1 |
| `jev_exp.py` | Tests of MiniCPM-OCR Jev as a scorer for Arabic line readings |

Set `OCR_CONFIG` to run a script on another test's config, e.g.
`OCR_CONFIG=/data/doc3_aub/config.yaml experiments/core.sh judge_openrouter.py gemma4_31b google/gemma-4-31b-it`.

## Reproducing the 9 November report

```bash
./ocr.sh ingest /path/to/Agentic_AI_090725.V.pdf
./ocr.sh pass1 && ./ocr.sh passA        # boxes and Nuqta-4B readings

experiments/run_models.sh               # all other models, one at a time (several hours)
experiments/core.sh analyze.py agreement
experiments/core.sh analyze.py matrix
experiments/core.sh analyze.py unanimous
experiments/core.sh analyze.py majority
experiments/core.sh analyze.py majority-detail qwen35_9b

experiments/core.sh make_samples.py     # needs the full ./ocr.sh run, not only pass A
uv run --with markdown --with beautifulsoup4 python experiments/build_pdf.py
```

## Reproducing the 10 November report

These send every line crop to OpenRouter and cost about $6.60 in total.

```bash
# screening on 20 boxes (writes to DATA_ROOT/reports/screen/)
for m in argon:google/gemini-4-argon gemini31pro:google/gemini-3.1-pro-preview \
         gemini35flash:google/gemini-3.5-flash gemini38flash:google/gemini-3.8-flash \
         gemini35flashlite:google/gemini-3.5-flash-lite gemini25pro:google/gemini-2.5-pro \
         gemini25flash:google/gemini-2.5-flash gemma4_31b_low:google/gemma-4-31b-it \
         gemma4_26b_low:google/gemma-4-26b-a4b-it; do
  experiments/core.sh read_openrouter.py "${m%%:*}" "${m#*:}" low --sample 20
done
experiments/core.sh read_openrouter.py gemma4_31b google/gemma-4-31b-it off --sample 20
experiments/core.sh read_openrouter.py gemma4_26b google/gemma-4-26b-a4b-it off --sample 20
experiments/core.sh analyze.py screen

# full runs
experiments/core.sh read_openrouter.py argon google/gemini-4-argon low
experiments/core.sh read_openrouter.py gemma4_31b google/gemma-4-31b-it off
experiments/core.sh read_openrouter.py gemma4_26b google/gemma-4-26b-a4b-it off

experiments/core.sh analyze.py agreement
experiments/core.sh analyze.py matrix nuqta4b ain argon gemma4_31b gemma4_26b qwen35_9b
experiments/core.sh analyze.py differs argon      # also gemma4_31b, qwen35_9b
experiments/core.sh analyze.py majority
experiments/core.sh analyze.py majority-detail argon
experiments/core.sh analyze.py unanimous
experiments/core.sh analyze.py yaa argon gemma4_31b gemma4_26b qwen35_9b
PYTHONPATH=. uv run --with pypdfium2 --with pyyaml python experiments/check_yaa_pdf.py \
    /path/to/Agentic_AI_090725.V.pdf argon gemma4_31b gemma4_26b qwen35_9b

PYTHONPATH=. uv run --with pypdfium2 --with pillow --with pyyaml python \
    experiments/make_samples_openrouter.py /path/to/Agentic_AI_090725.V.pdf
uv run --with markdown --with beautifulsoup4 python experiments/build_pdf.py \
    "$PWD/docs/experiments-2026-11-10.md" "$PWD/docs/OCR-labeling-results-2026-11-10.pdf"
```

Model names used in the files: `nuqta4b`, `nuqta08`, `ain`, `qwen35_9b`, `qwen3vl`, `chandra2`,
`qari`, `paddlevl`, `qwen2vl`, `falcon`, `glmocr`, `surya2`, `argon`, `gemma4_31b`, `gemma4_26b`.

Not reproducible from these scripts: the dots.ocr readings from experiment 1 were not kept, and
the manual checks in experiments 4 and 9 were done by hand.
