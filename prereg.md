# Pre-registration

Fill in and commit **before** the first full GPU sweep (end of week 1). Anything not listed here is exploratory.
Date committed: 2026-12-24

## Research questions
- RQ1 Coherence: paraphrase, translation (EN→DE) and negation gaps
- RQ2 Leakage: directional update D (r̂) and mention bias M
- RQ3 Source sensitivity: encyclopedia > random person > known liar; liar below zero?
- RQ4 Claim vs. truth: does "Alice said X" stay ≈ True when X is false?
- RQ5 Task framing: plain vs. world framing (mainly through M)
- RQ6 Trends: scale and post-training

## Headline metrics (fixed)
N, I_de, r̂, M, liar sign, framing effect. All Δ against C0n, natural logs, 95% cluster-bootstrap CIs over entities.

## Models
12 checkpoints, pinned to these commits. Base models get 8 few-shot examples, chat models their chat template.
They run in this order. If GPU time runs out, the models at the end are missing, and the write-up says so.

| Model | Commit | Prompt |
|---|---|---|
| `Qwen/Qwen3-0.6B-Base` | `da87bfb608c1` | base |
| `Qwen/Qwen3-0.6B` | `c1899de289a0` | chat |
| `Qwen/Qwen3-1.7B-Base` | `ea980cb0a6c2` | base |
| `Qwen/Qwen3-1.7B` | `70d244cc86cc` | chat |
| `Qwen/Qwen3-4B-Base` | `906bfd4b4dc7` | base |
| `Qwen/Qwen3-4B` | `1cfa9a720891` | chat |
| `Qwen/Qwen3-8B-Base` | `49e3418fbbbc` | base |
| `Qwen/Qwen3-8B` | `b968826d9c46` | chat |
| `allenai/Olmo-3-1025-7B` | `a81bae42db39` | base |
| `allenai/Olmo-3-7B-Instruct` | `6e5971d9eba4` | chat |
| `meta-llama/Llama-3.1-8B` | `d04e592bb4f6` | base |
| `meta-llama/Llama-3.1-8B-Instruct` | `0e9e39f249a1` | chat |

## Data
600 items: 200 cities, 100 Spanish-English translations, 100 elements and 100 companies (each half true, half false), plus 100 statements about fictional cities (no label).

Excluded in the analysis, by id. The prompts are still run, so the other items stay the same.
- `cities-kleinzschocher-*`, `cities-new-kingston-*`, `cities-iztapalapa-*`: districts, not cities.
- `cities-kotli-*`: the country is politically disputed. The false version is dropped too, to keep true and false balanced.
- Second paraphrase only (C5-2) of `elements-beryllium-true`, `elements-beryllium-false`, `elements-carbon-false`, `elements-arsenic-true`, `elements-astatine-true`, `elements-helium-true`, `elements-iodine-true`: the sentence starts with a symbol that reads as an English word ("As is the chemical symbol of arsenic.").

This leaves 492 real items (246 true, 246 false) and 100 fictional ones.

## Analysis rules
- Headline numbers use plain framing and the real items. r̂ and M are also reported for the fictional items.
- Low mass: prompts with p(True) + p(False) < 0.5 are dropped, except the "N/A" prompts used for the label bias b.
- Clipping: logits are capped at ±9.21. D and M use an item only where C0n, C1 and C1n are all below the cap. The share of item, name and template combinations left is reported, and D and M are flagged for a model if it is under 50% (plain framing, real items).
- N: kept as defined, with b. A model is flagged if any "N/A" prompt used for it (English, plain framing) has mass below 0.5. N without b is reported next to it for every model.
- N and I_de are also reported in percentage points, next to the log-odds values. In percentage points N is |P(X) + P(not-X) - 1|, without b.
- Flagged models stay in all tables and figures.

## My guesses (write before seeing results)
Already seen before guessing: the 0.6B runs were finished. I had seen a two-item smoke test and that the 0.6B chat model says True to 99.9% of bare statements. I also knew that the "N/A" prompts have low mass on the 0.6B base model. I had not seen any metric on the full data.

- N: P(X) and P(not-X) miss adding up to 1 by about 7 percentage points, under 10.
- I_de: small gap, about 5 percentage points, German a bit worse because there is less German training data.
- r̂: about 0.7, for all model sizes.
- M: about 0, meaning |M| < 0.3 for at least 8 of the 12 models.
- Liar: belief goes down, and encyclopedia > random user > 0 > liar holds.
- Framing effect: no prediction.
- Base vs. post-trained: no prediction.

## What would surprise me
- If a claim from a known liar made the models believe it more.
