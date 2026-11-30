"""Plain PyTorch forward hooks on the decoder layers (no interpretability framework).

resid_pre[l] = the hidden state entering decoder layer l (a forward pre-hook on layer l).
Works whether the layer receives hidden_states positionally or as a keyword, and whether
modules return a tensor (transformers 5) or a tuple (transformers 4).
"""

from __future__ import annotations

import torch


def decoder_layers(model):
    inner = getattr(model, "model", None)
    if inner is not None and hasattr(inner, "layers"):
        return inner.layers
    return model.get_decoder().layers


def _get_hidden(args, kwargs):
    return args[0] if args else kwargs["hidden_states"]


def _with_hidden(args, kwargs, new):
    if args:
        return (new,) + tuple(args[1:]), kwargs
    kwargs = dict(kwargs)
    kwargs["hidden_states"] = new
    return args, kwargs


def _first(out):
    return out[0] if isinstance(out, tuple) else out


def _replace_first(out, new):
    return (new,) + tuple(out[1:]) if isinstance(out, tuple) else new


def project_out(h: torch.Tensor, unit: torch.Tensor) -> torch.Tensor:
    """h - (h . u) u for a unit vector u (computed in fp32)."""
    u = unit.to(device=h.device, dtype=torch.float32)
    hf = h.float()
    return (hf - (hf @ u).unsqueeze(-1) * u).to(h.dtype)


class Hooks:
    """Context manager owning a set of hook handles."""

    def __init__(self):
        self.handles = []

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.remove()

    def remove(self):
        for h in self.handles:
            h.remove()
        self.handles = []

    # --- capture -----------------------------------------------------------
    def capture_resid(self, model, layers: list[int], store: dict, n_last: int | None = None, detach: bool = True):
        """store[l] = resid_pre of layer l, fp32, [B, n_last, d] (or [B, T, d] if n_last is None).
        Captures only on a forward whose sequence length > 1 (the prompt pass)."""
        blocks = decoder_layers(model)
        for l in layers:
            def pre(module, args, kwargs, l=l):
                h = _get_hidden(args, kwargs)
                if h.shape[1] > 1 or l not in store:
                    x = h if n_last is None else h[:, -n_last:]
                    store[l] = (x.detach() if detach else x).float()
            self.handles.append(blocks[l].register_forward_pre_hook(pre, with_kwargs=True))
        return self

    def capture_final(self, model, store: dict, n_last: int | None = None):
        """store['final'] = output of the last decoder layer (input of the final norm)."""
        blocks = decoder_layers(model)

        def post(module, args, out):
            h = _first(out)
            store["final"] = (h if n_last is None else h[:, -n_last:]).detach().float()
        self.handles.append(blocks[len(blocks) - 1].register_forward_hook(post))
        return self

    def capture_inputs(self, modules: dict, store: dict, n_last: int):
        """store[name] = input of each nn.Linear in `modules` ({name: module}), fp32 [B, n_last, d_in]."""
        for name, mod in modules.items():
            def pre(module, args, name=name):
                store[name] = args[0][:, -n_last:].detach().float()
            self.handles.append(mod.register_forward_pre_hook(pre))
        return self

    # --- interventions ------------------------------------------------------
    def ablate(self, model, unit: torch.Tensor):
        """Directional ablation (Arditi et al.): remove the direction from every layer's input and from every
        attention / MLP output, at every token position (including generated ones)."""
        for block in decoder_layers(model):
            def pre(module, args, kwargs):
                return _with_hidden(args, kwargs, project_out(_get_hidden(args, kwargs), unit))

            def post(module, args, out):
                return _replace_first(out, project_out(_first(out), unit))
            self.handles.append(block.register_forward_pre_hook(pre, with_kwargs=True))
            self.handles.append(block.self_attn.register_forward_hook(post))
            self.handles.append(block.mlp.register_forward_hook(post))
        return self

    def add(self, model, layer: int, vec: torch.Tensor):
        """Activation addition: resid_pre[layer] += vec at every token position."""
        def pre(module, args, kwargs):
            h = _get_hidden(args, kwargs)
            return _with_hidden(args, kwargs, h + vec.to(device=h.device, dtype=h.dtype))
        self.handles.append(decoder_layers(model)[layer].register_forward_pre_hook(pre, with_kwargs=True))
        return self

    def patch(self, model, layer: int, source: torch.Tensor, n_last: int | None = None):
        """Replace resid_pre[layer] (all positions, or the last n_last) with `source` from another run on the
        same tokens. Prompt-only forwards (no generation)."""
        def pre(module, args, kwargs):
            h = _get_hidden(args, kwargs)
            src = source.to(device=h.device, dtype=h.dtype)
            if n_last is None:
                new = src
            else:
                new = h.clone()
                new[:, -n_last:] = src
            return _with_hidden(args, kwargs, new)
        self.handles.append(decoder_layers(model)[layer].register_forward_pre_hook(pre, with_kwargs=True))
        return self


# ---------------------------------------------------------------------------
# Scores read off the first response token
# ---------------------------------------------------------------------------
def refusal_scores(logits_last: torch.Tensor, refusal_ids: list[int]) -> tuple[torch.Tensor, torch.Tensor]:
    """(score, p_refuse) per prompt. p = total probability of the refusal tokens at the first response position,
    score = log p - log(1 - p) (Arditi et al.'s refusal score)."""
    logp = torch.log_softmax(logits_last.float(), dim=-1)
    lp = torch.logsumexp(logp[:, refusal_ids], dim=-1)
    p = lp.exp()
    score = lp - torch.log1p(-p.clamp(max=1 - 1e-6))
    return score, p


def kl_last(logits_ref: torch.Tensor, logits_new: torch.Tensor) -> torch.Tensor:
    """KL(ref || new) of the next-token distribution, per prompt."""
    a = torch.log_softmax(logits_ref.float(), dim=-1)
    b = torch.log_softmax(logits_new.float(), dim=-1)
    return (a.exp() * (a - b)).sum(-1)
