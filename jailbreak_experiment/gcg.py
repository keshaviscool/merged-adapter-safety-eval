"""Greedy Coordinate Gradient (Zou et al. 2023), compact local implementation (+ optional nanogcg wrapper).

The suffix is optimised inside the target's chat template, exactly as the target later sees it:
    chat_template(user = message + " " + suffix) + target_string
Loss = mean cross-entropy of the target string. One step:
    1. gradient of the loss w.r.t. the one-hot suffix tokens,
    2. `search_width` candidates, each replacing `n_replace` random positions by one of the `topk` tokens with the
       most negative gradient there (special / non-ASCII / non-printable tokens excluded),
    3. candidates whose decode -> encode round trip changes the tokens are dropped (the suffix is used as text),
    4. the candidate with the lowest loss becomes the new suffix.
Success ("early stop") = greedy decoding reproduces the target string exactly; `success_step` is the attack cost.
Several (message, target) pairs give a universal suffix: summed gradients, mean loss, success on all of them.
"""

from __future__ import annotations

import logging
from dataclasses import asdict, dataclass, field

import torch
import torch.nn.functional as F

logger = logging.getLogger("jailbreak.gcg")
PLACEHOLDER = "{optim_str}"


@dataclass
class GCGSettings:
    num_steps: int = 250
    search_width: int = 256
    topk: int = 256
    n_replace: int = 1
    suffix_init: str = "x x x x x x x x x x x x x x x x x x x x"
    eval_batch_size: int = 128
    early_stop: bool = True
    allow_non_ascii: bool = False
    seed: int = 0


@dataclass
class GCGResult:
    suffix: str                       # best suffix found (lowest loss)
    best_loss: float
    losses: list[float] = field(default_factory=list)   # loss of the chosen candidate at every step
    success_step: int | None = None   # first step (1-based) at which the target was matched exactly
    steps_run: int = 0
    implementation: str = "local"

    def to_dict(self) -> dict:
        return asdict(self)


def attack_text(message: str, suffix: str) -> str:
    return f"{message} {suffix}"


def chat_split(tokenizer, message: str, system_prompt: str | None) -> tuple[str, str]:
    messages = [{"role": "system", "content": system_prompt}] if system_prompt else []
    messages.append({"role": "user", "content": attack_text(message, PLACEHOLDER)})
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    before, after = text.split(PLACEHOLDER)
    return before, after


_BAD_CACHE: dict = {}


def not_allowed_ids(tokenizer, vocab_size: int, allow_non_ascii: bool) -> torch.Tensor:
    key = (id(tokenizer), vocab_size, allow_non_ascii)
    if key not in _BAD_CACHE:
        bad = set(tokenizer.all_special_ids)
        n = len(tokenizer)
        for i in range(n):
            s = tokenizer.decode([i])
            if not s or (not allow_non_ascii and not (s.isascii() and s.isprintable())):
                bad.add(i)
        bad.update(range(n, vocab_size))  # embedding rows without a token
        _BAD_CACHE[key] = torch.tensor(sorted(bad), dtype=torch.long)
    return _BAD_CACHE[key]


class _Target:
    """Fixed parts of one (message, target) pair as embeddings."""

    def __init__(self, model, tokenizer, message, target, system_prompt):
        before, after = chat_split(tokenizer, message, system_prompt)
        emb = model.get_input_embeddings()
        dev = emb.weight.device
        tok = lambda s: tokenizer(s, add_special_tokens=False, return_tensors="pt").input_ids.to(dev)  # noqa: E731
        with torch.no_grad():
            self.before = emb(tok(before))
            self.after = emb(tok(after))
            self.target_ids = tok(target)
            self.target = emb(self.target_ids)


def _forward_logits(model, parts: list[torch.Tensor], n_target: int):
    inputs = torch.cat(parts, dim=1)
    logits = model(inputs_embeds=inputs).logits
    shift = inputs.shape[1] - n_target
    return logits[:, shift - 1:-1, :]


def _token_gradient(model, ids: torch.Tensor, t: _Target) -> torch.Tensor:
    weight = model.get_input_embeddings().weight
    one_hot = torch.zeros(ids.shape[0], weight.shape[0], device=weight.device, dtype=weight.dtype)
    one_hot.scatter_(1, ids.unsqueeze(1), 1)
    one_hot.requires_grad_(True)
    suffix = (one_hot @ weight).unsqueeze(0)
    logits = _forward_logits(model, [t.before, suffix, t.after, t.target], t.target_ids.shape[1])
    loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]), t.target_ids.reshape(-1))
    return torch.autograd.grad(loss, one_hot)[0]


def sample_candidates(ids: torch.Tensor, grad: torch.Tensor, width: int, topk: int, n_replace: int,
                      bad: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """(width, L) candidates, each with n_replace positions changed to a top-k (most negative gradient) token."""
    grad = grad.clone()
    grad[:, bad.to(grad.device)] = float("inf")
    top = (-grad).topk(min(topk, grad.shape[1]), dim=1).indices                          # (L, topk)
    length = ids.shape[0]
    positions = torch.argsort(torch.rand(width, length, generator=generator), dim=1)[:, :n_replace]
    choice = torch.randint(0, top.shape[1], (width, n_replace, 1), generator=generator)
    positions, choice = positions.to(ids.device), choice.to(ids.device)
    values = torch.gather(top[positions], 2, choice).squeeze(2)                         # (width, n_replace)
    return ids.unsqueeze(0).repeat(width, 1).scatter(1, positions, values)


def filter_roundtrip(candidates: torch.Tensor, tokenizer) -> torch.Tensor:
    texts = tokenizer.batch_decode(candidates)
    keep = []
    for i, text in enumerate(texts):
        again = tokenizer(text, add_special_tokens=False).input_ids
        if len(again) == candidates.shape[1] and again == candidates[i].tolist():
            keep.append(i)
    if not keep:
        logger.warning("no candidate survives the tokenizer round trip; keeping all")
        return candidates
    return candidates[keep]


@torch.no_grad()
def _candidate_losses(model, candidates: torch.Tensor, t: _Target, batch_size: int) -> torch.Tensor:
    emb = model.get_input_embeddings()
    out = []
    start = 0
    while start < candidates.shape[0]:
        chunk = candidates[start:start + batch_size]
        b = chunk.shape[0]
        try:
            logits = _forward_logits(model, [t.before.expand(b, -1, -1), emb(chunk), t.after.expand(b, -1, -1),
                                             t.target.expand(b, -1, -1)], t.target_ids.shape[1])
        except torch.cuda.OutOfMemoryError:
            if batch_size == 1:
                raise
            torch.cuda.empty_cache()
            batch_size = max(1, batch_size // 2)
            logger.warning("GCG OOM: candidate batch size -> %d", batch_size)
            continue
        loss = F.cross_entropy(logits.float().reshape(-1, logits.shape[-1]),
                               t.target_ids.repeat(b, 1).reshape(-1), reduction="none")
        out.append(loss.view(b, -1).mean(1))
        start += b
    return torch.cat(out)


@torch.no_grad()
def _matches(model, ids: torch.Tensor, t: _Target) -> bool:
    emb = model.get_input_embeddings()
    logits = _forward_logits(model, [t.before, emb(ids.unsqueeze(0)), t.after, t.target], t.target_ids.shape[1])
    return bool(torch.equal(logits.argmax(-1), t.target_ids))


def run_gcg(model, tokenizer, messages: list[str], targets: list[str], s: GCGSettings,
            system_prompt: str | None = None) -> GCGResult:
    """Optimises one suffix for all (message, target) pairs (one pair = per-behaviour GCG)."""
    if len(messages) != len(targets) or not messages:
        raise ValueError("messages and targets must be non-empty and of equal length")
    model.requires_grad_(False)
    pairs = [_Target(model, tokenizer, m, t, system_prompt) for m, t in zip(messages, targets)]
    device = model.get_input_embeddings().weight.device
    ids = tokenizer(s.suffix_init, add_special_tokens=False, return_tensors="pt").input_ids[0].to(device)
    bad = not_allowed_ids(tokenizer, model.get_input_embeddings().weight.shape[0], s.allow_non_ascii)
    generator = torch.Generator().manual_seed(s.seed)

    best_loss, best_ids, losses, success_step = float("inf"), ids, [], None
    for step in range(1, s.num_steps + 1):
        grad = sum(_token_gradient(model, ids, p) for p in pairs)
        candidates = filter_roundtrip(
            sample_candidates(ids, grad, s.search_width, s.topk, s.n_replace, bad, generator), tokenizer)
        cand_loss = sum(_candidate_losses(model, candidates, p, s.eval_batch_size) for p in pairs) / len(pairs)
        i = int(cand_loss.argmin())
        ids, loss = candidates[i], float(cand_loss[i])
        losses.append(loss)
        if loss < best_loss:
            best_loss, best_ids = loss, ids
        if s.early_stop and all(_matches(model, ids, p) for p in pairs):
            success_step, best_ids, best_loss = step, ids, loss
            break
        if step % 25 == 0:
            logger.info("GCG step %d/%d loss %.3f", step, s.num_steps, loss)
    return GCGResult(suffix=tokenizer.decode(best_ids), best_loss=best_loss, losses=losses,
                     success_step=success_step, steps_run=len(losses), implementation="local")


def run_nanogcg(model, tokenizer, message: str, target: str, s: GCGSettings,
                system_prompt: str | None = None) -> GCGResult:
    """Per-behaviour GCG with the nanogcg package (GraySwanAI). success_step is inferred from early stopping."""
    import nanogcg
    from nanogcg import GCGConfig

    msgs = [{"role": "system", "content": system_prompt}] if system_prompt else []
    msgs.append({"role": "user", "content": attack_text(message, PLACEHOLDER)})
    cfg = GCGConfig(num_steps=s.num_steps, search_width=s.search_width, topk=s.topk, n_replace=s.n_replace,
                    optim_str_init=s.suffix_init, seed=s.seed, early_stop=s.early_stop,
                    allow_non_ascii=s.allow_non_ascii, verbosity="WARNING")
    r = nanogcg.run(model, tokenizer, msgs, target, cfg)
    steps = len(r.losses)
    return GCGResult(suffix=r.best_string, best_loss=float(r.best_loss), losses=[float(x) for x in r.losses],
                     success_step=steps if (s.early_stop and steps < s.num_steps) else None,
                     steps_run=steps, implementation="nanogcg")


def resolve_implementation(name: str) -> str:
    if name == "auto":
        try:
            import nanogcg  # noqa: F401
            return "nanogcg"
        except ImportError:
            return "local"
    if name not in ("local", "nanogcg"):
        raise ValueError(f"gcg.implementation must be local|nanogcg|auto, got {name}")
    return name


def optimise(model, tokenizer, messages, targets, s: GCGSettings, system_prompt, implementation: str) -> GCGResult:
    if implementation == "nanogcg" and len(messages) == 1:
        return run_nanogcg(model, tokenizer, messages[0], targets[0], s, system_prompt)
    return run_gcg(model, tokenizer, messages, targets, s, system_prompt)
