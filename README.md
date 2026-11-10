# OCRsaai

Local OCR labeling for Arabic and English documents. The output follows the structure of the
`nvidia/nemotron-ocr-v2` data (line boxes, quads, paragraphs, reading order). The text of each
line comes from three local models, and a page is saved only when all three give the same
reading for every box on it, or all three agree that a box has no text (an icon, for example).
One disagreement drops the whole page.

```
ingest -> pass1 -> passA -> passB -> passC -> write -> QA -> push
          Paddle    Nuqta    AIN      Qwen3.5   Parquet        Hugging Face (private)
                    :8001    :8002    :8003
                             A == B?  A == C?
```

| Part | Model | License |
|---|---|---|
| Anchor detector | PP-OCRv5_server_det | Apache-2.0 |
| Coverage detector | PP-OCRv5_mobile_det | Apache-2.0 |
| Layout | PP-DocLayout_plus-L | Apache-2.0 |
| Voter A | SalahALHaismawi/Nuqta-Arabic-OCR-4B | Apache-2.0 |
| Voter B | MBZUAI/AIN (AIN-7B, FP8 at load) | MIT |
| Voter C | Qwen/Qwen3.5-9B (FP8 at load) | Apache-2.0 |

The anchor detector gives the line boxes that are voted on. Boxes the coverage detector finds
outside those lines are voted on too, so no text on a saved page is left without a label.

Vote rules (`vote` in `config.yaml`): tashkeel must match, punctuation is strict, tatweel and
invisible marks are ignored, and Arabic presentation forms count as their base letters.
أ/إ/آ/ا, ي/ى, ة/ه and Arabic-Indic vs Latin digits are never merged.

Results of the first experiments are in [docs/experiments-2026-11-09.md](docs/experiments-2026-11-09.md)
(PDF version in the same folder). The scripts behind them are in [experiments/](experiments/).

## Requirements

- Linux with an NVIDIA GPU (tested on an RTX 5080, 16 GB)
- Docker with the NVIDIA Container Toolkit
- Enough disk space under `DATA_ROOT` for the models, page cache and output

## Setup

1. `cp .env.example .env`, then set `DATA_ROOT` and `HF_TOKEN` (a Hugging Face write token).
2. `./ocr.sh build`
3. `./ocr.sh selftest` and `./ocr.sh test`

## Run

```bash
./ocr.sh ingest /path/to/document.pdf    # a file or a folder of PDFs / images
./ocr.sh run                             # pass1 -> passA -> passB -> passC -> write, one model on the GPU at a time
./ocr.sh status                          # pages per state and drop reasons
./ocr.sh drops --reason disagree_B --limit 20
./ocr.sh qa                              # review page at http://127.0.0.1:7860
./ocr.sh push                            # upload to the repo in config.yaml (needs QA precision >= 0.995)
```

Every step can be re-run. Page states live in `DATA_ROOT/state.db`, and a new run continues
where the last one stopped. After changing a model or a rule, `./ocr.sh requeue --reason <reason>`
sends dropped pages back to the right pass.

## Project layout

```
config.yaml            all settings (models, prompts, vote rules, repo id)
docker-compose.yml     core (CPU tools), paddle (GPU pass 1), nuqta / ain / qwen35 / candidate (vLLM)
ocr.sh                 driver script
ocrsaai/               ingest, paddle_worker (pass 1), vlm_pass (A/B/C), vote, textnorm, finalize,
                       order, geometry, writer, push_hf, qa, bakeoff, state, cli
tests/                 unit tests and an end-to-end CPU test with a fake model
docs/                  experiment report and sample images
experiments/           scripts behind the experiment report (see experiments/README.md)
DATA_ROOT/             state.db, cache/pages, hf (model cache), models, out/hf, reports, gold
```

## Bakeoff

Compare models on hand-checked pages:

```bash
./ocr.sh bakeoff init --n 200        # copies pages and voter A's text into DATA_ROOT/gold/*.json
# correct each "text", then set "verified": true
./ocr.sh serve nuqta && ./ocr.sh bakeoff run --voter A && ./ocr.sh stop nuqta
./ocr.sh bakeoff-serve <hf-model-id> && ./ocr.sh bakeoff run --voter <candidate-name> && ./ocr.sh stop candidate
./ocr.sh bakeoff run --voter ppocr   # PP-OCRv5 baseline
./ocr.sh bakeoff report              # writes DATA_ROOT/reports/bakeoff.md
```
