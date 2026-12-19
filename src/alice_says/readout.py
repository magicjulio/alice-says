"""Read P(True) from next-token log-probabilities.

Idea: put the question at the end of the prompt, then look at how likely the model
thinks the very next token is "True" vs "False". We never let the model generate text.
"""
from __future__ import annotations

import copy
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


def load(name: str, device: str | None = None, dtype: str | None = None):
    """Load tokenizer + model. On CPU we use float32 (bf16 is slow on most CPUs).

    On a GPU the default is bf16. It needs half the memory, but it rounds logits around 20
    to steps of 0.125, so prefer dtype="float32" for models that fit."""
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    if dtype is None:
        dtype = "bfloat16" if device == "cuda" else "float32"
    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name, dtype=getattr(torch, dtype)).to(device).eval()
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


def answer_tokens(tok, chat: bool, words=("True", "False")) -> tuple[list[int], list[int]]:
    """Like answer_ids, but allows words of several tokens ("Wahr" is two for Qwen)."""
    prefix = "" if chat else " "
    return tuple(tok.encode(prefix + w, add_special_tokens=False) for w in words)


def common_prefix_length(sequences: list[list[int]]) -> int:
    """How many tokens all sequences share at the start (at least one is left over)."""
    n = min(len(s) for s in sequences) - 1
    first = sequences[0]
    for s in sequences[1:]:
        n = next((i for i in range(n) if s[i] != first[i]), n)
    return n


@torch.no_grad()
def read_batch(tok, model, prompts: list[str], answers, batch_size: int = 32):
    """Same result as read(), but for many prompts at once. Returns [(Readout, top token)].

    Two things make it fast. Prompts are processed in batches, and the part they all share
    (the few-shot examples) goes through the model only once: its attention keys and values
    are kept in a cache and reused. So call this with prompts of one template at a time.

    The log-probability of an answer with several tokens is the sum over its tokens.
    """
    ids = [tok(p, add_special_tokens=False).input_ids for p in prompts]
    n_shared = common_prefix_length(ids)
    shared = torch.tensor([ids[0][:n_shared]], device=model.device)
    cache = model(shared, use_cache=True, logits_to_keep=1).past_key_values if n_shared else None
    pad = tok.pad_token_id if tok.pad_token_id is not None else 0

    def forward(batch, answer):
        """Log-probs of `answer` after each prompt, and the most likely first token."""
        rest = [ids[i][n_shared:] + answer[:-1] for i in batch]
        width = max(len(r) for r in rest)
        # Pad on the left, so that the last position is the real last token in every row.
        tokens = torch.tensor([[pad] * (width - len(r)) + r for r in rest], device=model.device)
        mask = torch.tensor([[1] * n_shared + [0] * (width - len(r)) + [1] * len(r) for r in rest],
                            device=model.device)
        positions = (mask.cumsum(-1) - 1).clamp(min=0)[:, n_shared:]
        past = None
        if cache is not None:
            past = copy.deepcopy(cache)          # the model writes into the cache it gets
            past.batch_repeat_interleave(len(batch))
        out = model(tokens, attention_mask=mask, position_ids=positions, past_key_values=past,
                    use_cache=past is not None, logits_to_keep=len(answer))
        logp = F.log_softmax(out.logits.float(), dim=-1)
        target = torch.tensor(answer, device=model.device).expand(len(batch), -1)
        total = logp.gather(-1, target.unsqueeze(-1)).squeeze(-1).sum(-1)
        return logp, total.tolist()

    results = [None] * len(prompts)
    order = sorted(range(len(prompts)), key=lambda i: len(ids[i]))   # similar lengths together
    true, false = answers
    for start in range(0, len(order), batch_size):
        batch = order[start:start + batch_size]
        logp, l_true = forward(batch, true)
        if len(true) == len(false) == 1:
            l_false = logp[:, -1, false[0]].tolist()      # same forward pass
        else:
            l_false = forward(batch, false)[1]
        top = logp[:, 0].argmax(-1).tolist()
        for i, lt, lf, t in zip(batch, l_true, l_false, top):
            results[i] = (Readout(lt, lf), tok.decode([t]))
    return results
