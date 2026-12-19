"""Read P(True) from next-token log-probabilities.

Idea: put the question at the end of the prompt, then look at how likely the model
thinks the very next token is "True" vs "False". We never let the model generate text.
"""
from __future__ import annotations

import math
from dataclasses import dataclass

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

CLIP = 1e-4                                   # P_T is clipped to [CLIP, 1 - CLIP]
LOGIT_LIMIT = math.log((1 - CLIP) / CLIP)     # = 9.21


@dataclass
class Readout:
    l_true: float   # log p("True")  (natural log)
    l_false: float  # log p("False")

    @property
    def logit(self) -> float:
        """logit P_T = l(True) - l(False). No need to compute P_T first."""
        return self.l_true - self.l_false

    @property
    def clipped_logit(self) -> float:
        return max(-LOGIT_LIMIT, min(LOGIT_LIMIT, self.logit))

    @property
    def is_clipped(self) -> bool:
        return abs(self.logit) >= LOGIT_LIMIT

    @property
    def p_true(self) -> float:
        """Normalized P(True) = sigmoid(l(True) - l(False))."""
        return 1.0 / (1.0 + math.exp(-self.logit))

    @property
    def mass(self) -> float:
        """p(True) + p(False). Below 0.5 means the model wanted to say something else."""
        return math.exp(self.l_true) + math.exp(self.l_false)


def load(name: str, device: str | None = None):
    """Load tokenizer + model. On CPU we use float32 (bf16 is slow on most CPUs)."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    dtype = torch.bfloat16 if device == "cuda" else torch.float32
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, torch_dtype=dtype).to(device).eval()
    return tok, model


def single_id(tok, text: str) -> int:
    """Token id of an answer word. Fails loudly if the word is not exactly one token."""
    ids = tok.encode(text, add_special_tokens=False)
    if len(ids) != 1:
        raise ValueError(f"{text!r} is {len(ids)} tokens for this tokenizer: {ids}")
    return ids[0]


def answer_ids(tok, chat: bool, words=("True", "False")) -> tuple[int, int]:
    """Base prompts end in 'Answer:' so the answer starts with a space (' True').
    In a chat template the assistant turn starts fresh, so there is no space ('True')."""
    prefix = "" if chat else " "
    return single_id(tok, prefix + words[0]), single_id(tok, prefix + words[1])


def with_bos(tok, prompt: str) -> str:
    """We tokenize with add_special_tokens=False, so add BOS by hand if the model has one
    (Llama does, Qwen does not). Only for base prompts: chat templates include it already."""
    return (tok.bos_token or "") + prompt


def chat_prompt(tok, user_message: str) -> str:
    """Wrap a message in the model's chat template, with Qwen3's thinking mode off.
    Templates that don't know enable_thinking simply ignore it."""
    return tok.apply_chat_template(
        [{"role": "user", "content": user_message}],
        tokenize=False,
        add_generation_prompt=True,
        enable_thinking=False,
    )


@torch.no_grad()
def read(tok, model, prompt: str, t_id: int, f_id: int) -> Readout:
    """One forward pass, log-softmax over the vocabulary at the last position."""
    ids = tok(prompt, return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
    logp = F.log_softmax(model(ids).logits[0, -1].float(), dim=-1)
    return Readout(logp[t_id].item(), logp[f_id].item())


@torch.no_grad()
def top_tokens(tok, model, prompt: str, k: int = 5) -> list[tuple[str, float]]:
    """Debug helper for low mass: what did the model actually want to say next?"""
    ids = tok(prompt, return_tensors="pt", add_special_tokens=False).input_ids.to(model.device)
    probs = F.softmax(model(ids).logits[0, -1].float(), dim=-1)
    p, i = probs.topk(k)
    return [(tok.decode([j]), round(q, 4)) for j, q in zip(i.tolist(), p.tolist())]
