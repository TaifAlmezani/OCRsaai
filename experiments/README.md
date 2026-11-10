# Experiments

Scripts behind [docs/experiments-2026-11-09.md](../docs/experiments-2026-11-09.md). They read the
pipeline's state (`DATA_ROOT/state.db`) and never change page states.

| File | What it does |
|---|---|
| `core.sh` | Runs one of these Python scripts inside the core container |
| `read_all_boxes.py` | Reads every detected box with one model, saves `DATA_ROOT/reports/diag_<name>.json` |
| `run_models.sh` | Serves each local model on port 8004 and runs `read_all_boxes.py` with it |
| `run_gemini.sh` | Same for Gemini models through Google's API (needs `GEMINI_API_KEY` in `.env`) |
| `analyze.py` | Agreement tables, unanimous and majority rule scores |
| `make_samples.py` | Example pages with colored boxes and line crops for `docs/samples/` |
| `build_pdf.py` | Builds the PDF version of the report |

## Reproducing the report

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

Model names used in the files: `nuqta4b`, `nuqta08`, `ain`, `qwen35_9b`, `qwen3vl`, `chandra2`,
`qari`, `paddlevl`, `qwen2vl`, `falcon`, `glmocr`, `surya2`.

Not reproducible from these scripts: the dots.ocr readings from experiment 1 were not kept, and
the manual checks in experiment 4 were done by hand.
