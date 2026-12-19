# "Alice says X" ≠ X

Applies the minimal-pair stress tests suggested in Remark 4.12 of arXiv:2606.29657 (*Safety from Honesty in a Disinterested AI Predictor*) to off-the-shelf open LLMs, as a baseline for what contextualization training must fix.

**Question:** when someone merely *claims* X, how much does an LLM's belief that X is true move and does it move the way a Bayesian treatment of testimony would allow? We also test paraphrase, translation (EN→DE) and negation consistency on the same items.

Status: work in progress (started Dec 2026). Part of the AI Safety Hannover Scientist AI project.

## Quickstart

```bash
# setup: local .venv with CPU torch (no GPU needed for development)
uv venv .venv --python 3.13
uv pip install --python .venv/bin/python --index-url https://download.pytorch.org/whl/cpu torch
uv pip install --python .venv/bin/python -r requirements.txt

.venv/bin/python scripts/smoke_test.py      # Qwen3-0.6B-Base on one real and one fictional item
.venv/bin/python scripts/download_data.py   # Geometry of Truth CSVs into data/raw/
```

## Layout

- `src/alice_says/`: readout (P(True) from next-token log-probs), conditions (minimal pairs), metrics (D, M, r̂, cluster bootstrap)
- `scripts/`: data download, smoke test, later item building and the full eval
- `prereg.md`: pre-registered questions, metrics and guesses
