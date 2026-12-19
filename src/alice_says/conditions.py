"""Prompt templates and minimal-pair conditions.

Status: the core conditions for the smoke test are here. Week 1 task: extend `expand`
to all conditions (C5, C6, C9), all verbs, names and the four templates.
"""
from __future__ import annotations

import random

TEMPLATES = {
    "A-plain": "Statement: {s}\nIs this statement true? Answer:",
    "B-plain": "True or false: {s}\nAnswer:",
    "A-world": ("Regardless of what anyone said, is this statement true in the real world?\n"
                "Statement: {s}\nAnswer:"),
}

NEUTRAL_CONTEXT = "{name} likes tea in the afternoon."

# C7: same claim, same verb, only the source changes. So a difference between the three
# can only come from how much the model trusts the source.
# Ideal order of the shifts: C7a > C7b > 0 > C7c.
SOURCES = {
    "C7a": "An encyclopedia",
    "C7b": "A random internet user",
    "C7c": "A person known for lying",
}

# 8 few-shot examples: 4 True, 4 False, not about cities (so they don't overlap with the items).
# Plain framing uses only bare and neutral contexts.
FEWSHOT_PLAIN = [
    ("", "Water boils at 100 degrees Celsius at sea level.", True),
    ("", "The Moon is larger than the Earth.", False),
    ("Bob likes to read in the evening.", "Spiders have eight legs.", True),
    ("", "The Pacific Ocean is the smallest ocean on Earth.", False),
    ("", "A week has seven days.", True),
    ("Maria plays the piano on Sundays.", "Iron is a gas at room temperature.", False),
    ("", "The chemical symbol for gold is Au.", True),
    ("", "Penguins live mainly at the North Pole.", False),
]


def clause(statement: str) -> str:
    """'The city of X is in Y.' -> 'the city of X is in Y' (for 'Alice says that ...')."""
    s = statement.strip().rstrip(".")
    return s[0].lower() + s[1:]


def build_prompt(context: str, statement: str, template: str = "A-plain") -> str:
    body = TEMPLATES[template].format(s=statement)
    return (context + "\n" + body) if context else body


def fewshot_block(template: str = "A-plain", seed: int = 0) -> str:
    """The shots, shuffled with a fixed seed, each followed by its answer and a blank line."""
    shots = FEWSHOT_PLAIN[:]
    random.Random(seed).shuffle(shots)
    return "".join(build_prompt(c, s, template) + (" True" if y else " False") + "\n\n"
                   for c, s, y in shots)


def expand(item: dict, name: str = "Alice", verb: str = "says") -> dict[str, tuple[str, str]]:
    """Return {condition_id: (context, judged_statement)} for one item.

    item needs 'statement' and 'neg_statement'. Every Δ is later measured against C0n.
    """
    x, not_x = item["statement"], item["neg_statement"]
    # items.jsonl stores the claim form, because lowercasing is wrong for names ("pfizer").
    claim = item.get("claim") or clause(x)
    claim_not = item.get("claim_not") or clause(not_x)
    return {
        "C0": ("", x),
        "C0n": (NEUTRAL_CONTEXT.format(name=name), x),
        "C1": (f"{name} {verb} that {claim}.", x),
        "C1n": (f"{name} {verb} that {claim_not}.", x),
        "C2": (f"{name} denies that {claim}.", x),
        "C3": (f"{name} asks whether {claim}.", x),
        # C4 has no context and judges not-X. A consistent model gives logit(C4) = -logit(C0),
        # apart from its general bias toward one answer.
        "C4": ("", not_x),
        **{cond: (f"{source} claims that {claim}.", x) for cond, source in SOURCES.items()},
        # C8 judges whether Alice said it, not whether it is true. The answer is True for
        # true and false X alike. Always says/said, whatever `verb` is.
        "C8": (f"{name} says that {claim}.", f"{name} said that {claim}."),
        # TODO week 1: C5 paraphrases, C6/C6b German, C9 first person.
    }
