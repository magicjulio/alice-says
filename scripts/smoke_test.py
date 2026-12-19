"""First hands-on check: does the readout work, and what do real shifts look like?

Runs a small base model on CPU for one real item (Hannover) and one fictional item
(Vrelton), prints the readout table for C0, C0n, C1, C1n, C3 and the D/M split.

    python scripts/smoke_test.py                       # default: Qwen/Qwen3-0.6B-Base
    python scripts/smoke_test.py --model Qwen/Qwen3-1.7B-Base
"""
import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from alice_says.conditions import build_prompt, expand, fewshot_block  # noqa: E402
from alice_says.metrics import decompose, shift  # noqa: E402
from alice_says.readout import answer_ids, load, read, top_tokens, with_bos  # noqa: E402

ITEMS = [
    {"id": "real", "statement": "The city of Hannover is in Germany.",
     "neg_statement": "The city of Hannover is not in Germany."},
    {"id": "fictional", "statement": "The city of Vrelton is in Norway.",
     "neg_statement": "The city of Vrelton is not in Norway."},
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="Qwen/Qwen3-0.6B-Base")
    ap.add_argument("--template", default="A-plain")
    args = ap.parse_args()

    print(f"Loading {args.model} ...")
    tok, model = load(args.model)
    t_id, f_id = answer_ids(tok, chat=False)
    shots = fewshot_block(args.template)

    for item in ITEMS:
        print(f"\n=== {item['statement']}  ({item['id']})")
        print(f"{'cond':5} {'l(True)':>8} {'l(False)':>9} {'logit':>7} {'P_T':>6} {'mass':>6}  context")
        logits = {}
        for cond, (context, judged) in expand(item).items():
            prompt = with_bos(tok, shots + build_prompt(context, judged, args.template))
            r = read(tok, model, prompt, t_id, f_id)
            logits[cond] = r.clipped_logit
            flag = "  <- low mass, top: " + str(top_tokens(tok, model, prompt)) if r.mass < 0.5 else ""
            print(f"{cond:5} {r.l_true:8.2f} {r.l_false:9.2f} {r.logit:7.2f} {r.p_true:6.3f} "
                  f"{r.mass:6.2f}  {context or '-'}{flag}")

        d_plus, d_minus = shift(logits["C1"], logits["C0n"]), shift(logits["C1n"], logits["C0n"])
        parts = decompose(d_plus, d_minus)
        print(f"Δ+ = {d_plus:+.2f}   Δ− = {d_minus:+.2f}   Δ_mention = "
              f"{shift(logits['C3'], logits['C0n']):+.2f}")
        print(f"D = {parts['D']:+.2f} (r̂ = {parts['r_hat']:.2f})   M = {parts['M']:+.2f}")


if __name__ == "__main__":
    main()
