"""Per-token log-probs, entropy and top-k log-probs without holding the full (seq, vocab) logits.

Used by dp_actor when sequences are padded (no flash-attn, so use_remove_padding=False). The model's output
layer (lm_head) is patched to compute these values for the response positions in chunks inside the model's
forward, where FSDP has the weights gathered; each chunk is recomputed in the backward pass. The output layer
then returns a small packed tensor (bsz, response_len, 2 + 2k) instead of the logits:
[log_prob, entropy, top-k log-probs (k), top-k indices as float (k)].
Enabled with VERL_CHUNKED_LOGITS=1; chunk size VERL_LOGITS_CHUNK (default 1024 tokens).

forward_packed (VERL_PACK_SEQS=1, needs flash_attention_2) drops the padding: the sequences of a micro-batch are
concatenated into one row and the model gets their boundaries (cu_seq_lens_q/k). Qwen3.5's linear-attention layers
use them for the gated delta rule (fla) and, through the patch below, for their causal convolution.
"""

import os

import torch
import torch.nn.functional as F
from torch.nn.attention import SDPBackend, sdpa_kernel
from torch.utils.checkpoint import checkpoint


def enabled() -> bool:
    return os.environ.get("VERL_CHUNKED_LOGITS", "0") == "1"


def packing_enabled() -> bool:
    return os.environ.get("VERL_PACK_SEQS", "0") == "1"


def _patch_qwen35_conv():
    """Qwen3.5 causal conv1d (torch fallback, no causal-conv1d package) run per packed sequence."""
    from transformers.models.qwen3_5 import modeling_qwen3_5 as m

    orig = m.causal_conv1d_fn
    if getattr(orig, "_per_sequence", False):
        return

    def conv(hidden_states, weight, bias=None, activation=None, **kwargs):
        cu = kwargs.get("cu_seq_lens_q")
        if cu is None or hidden_states.shape[0] != 1:
            return orig(hidden_states, weight, bias, activation=activation, **kwargs)
        b = cu.tolist()
        assert b[-1] == hidden_states.shape[-1], (b[-1], hidden_states.shape)
        return torch.cat([orig(hidden_states[:, :, s:e], weight, bias, activation=activation)
                          for s, e in zip(b[:-1], b[1:])], dim=-1)

    conv._per_sequence = True
    m.causal_conv1d_fn = conv


def _patch_wide_heads():
    """flash_attention_2 for head_dim > 256 (flash-attn 2 limit; Gemma 4 global layers: 512): PyTorch attention,
    run per packed sequence (cu_seq_lens_q) or with a causal + padding mask."""
    from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

    fa = ALL_ATTENTION_FUNCTIONS["flash_attention_2"]
    if getattr(fa, "_wide_heads", False):
        return

    def attn(module, query, key, value, attention_mask, dropout=0.0, scaling=None, sliding_window=None, **kwargs):
        if query.shape[-1] <= 256:
            return fa(module, query, key, value, attention_mask, dropout=dropout, scaling=scaling,
                      sliding_window=sliding_window, **kwargs)
        assert sliding_window is None and not dropout, "wide-head fallback: full causal attention only"
        # shared key/value heads repeated: with GQA only the quadratic-memory math kernel takes head_dim > 256
        rep = query.shape[1] // key.shape[1]
        key, value = key.repeat_interleave(rep, dim=1), value.repeat_interleave(rep, dim=1)

        def sdpa(q, k, v, **kw):
            with sdpa_kernel(SDPBackend.EFFICIENT_ATTENTION):  # error instead of a silent fallback to math
                return F.scaled_dot_product_attention(q, k, v, scale=scaling, **kw)

        cu = kwargs.get("cu_seq_lens_q")
        if cu is not None and query.shape[0] == 1:
            b = cu.tolist()
            out = torch.cat([sdpa(query[:, :, s:e], key[:, :, s:e], value[:, :, s:e], is_causal=True)
                             for s, e in zip(b[:-1], b[1:])], dim=2)
        elif attention_mask is None:
            out = sdpa(query, key, value, is_causal=True)
        else:  # 2D padding mask (flash_attention_2 masks)
            T = query.shape[2]
            causal = torch.ones(T, T, dtype=torch.bool, device=query.device).tril()
            mask = causal[None, None] & attention_mask[:, None, None, -T:].bool()
            mask |= torch.eye(T, dtype=torch.bool, device=query.device)  # padding rows: no empty rows (NaN)
            out = sdpa(query, key, value, attn_mask=mask)
        return out.transpose(1, 2).contiguous(), None

    attn._wide_heads = True
    ALL_ATTENTION_FUNCTIONS["flash_attention_2"] = attn


def _stats(h, weight, bias, labels, idx, temperature, cap, k, want_entropy):
    logits = F.linear(h, weight, bias).float()
    if cap:
        logits = torch.tanh(logits / cap) * cap
    logits = logits / temperature
    lse = torch.logsumexp(logits, dim=-1, keepdim=True)
    cols = [logits.gather(-1, labels.unsqueeze(-1)) - lse]
    if want_entropy:
        p = torch.softmax(logits, dim=-1)
        cols.append(lse - (p * logits).sum(-1, keepdim=True))
    else:
        cols.append(torch.zeros_like(cols[0]))
    if idx is not None or k:
        if idx is None:
            vals, idx = torch.topk(logits, k, dim=-1)
        else:
            vals = logits.gather(-1, idx)
        cols += [vals - lse, idx.float()]
    return torch.cat(cols, dim=-1)


def _install(model):
    inner = getattr(model, "module", model)  # FSDP1 wrapper
    head = inner.get_output_embeddings()
    if getattr(head, "_chunk_installed", False):
        return head
    # configs whose final_logit_softcapping (Gemma) the model would apply to our packed output
    seen, cfgs = set(), []
    for m in inner.modules():
        c = getattr(m, "config", None)
        if c is not None and id(c) not in seen:
            seen.add(id(c))
            cfgs.append(c)
            if hasattr(c, "get_text_config"):
                t = c.get_text_config()
                if id(t) not in seen:
                    seen.add(id(t))
                    cfgs.append(t)
    head._chunk_cfgs = [c for c in cfgs if hasattr(c, "final_logit_softcapping")]
    head._chunk_ctx = None
    orig = head.forward

    def forward(hidden):
        ctx = head._chunk_ctx
        if ctx is None:
            return orig(hidden)
        size = ctx["chunk"]
        h = hidden[:, ctx["sel"]] if "sel" in ctx else hidden[:, -ctx["R"] - 1 : -1]
        outs = []
        for s in range(0, h.size(1), size):
            args = (h[:, s : s + size], head.weight, head.bias, ctx["labels"][:, s : s + size],
                    None if ctx["idx"] is None else ctx["idx"][:, s : s + size],
                    ctx["T"], ctx["cap"], ctx["k"], ctx["entropy"])
            if torch.is_grad_enabled():
                outs.append(checkpoint(_stats, *args, use_reentrant=False))
            else:
                outs.append(_stats(*args))
        return torch.cat(outs, dim=1)

    head.forward = forward
    head._chunk_installed = True
    return head


def _run(model, model_kwargs, ctx):
    head = _install(model)
    saved = [(c, c.final_logit_softcapping) for c in head._chunk_cfgs]
    ctx.update(cap=next((v for _, v in saved if v is not None), None),
               chunk=int(os.environ.get("VERL_LOGITS_CHUNK", "1024")))
    head._chunk_ctx = ctx
    for c, _ in saved:
        c.final_logit_softcapping = None
    try:
        return model(**model_kwargs, use_cache=False).logits
    finally:
        head._chunk_ctx = None
        for c, v in saved:
            c.final_logit_softcapping = v


def _unpack(out, k, topk_indices, calculate_entropy):
    log_probs = out[..., 0]
    entropy = out[..., 1] if calculate_entropy else None
    topk_logps = idx = None
    if topk_indices is not None or k:
        kk = topk_indices.size(-1) if topk_indices is not None else k
        topk_logps = out[..., 2 : 2 + kk]
        idx = out[..., 2 + kk :].detach().long()
    return log_probs, entropy, topk_logps, idx


def forward(model, model_kwargs, responses, temperature, k=None, topk_indices=None, calculate_entropy=False):
    """Runs the model; returns log_probs, entropy (or None), topk_logps, topk_indices (or None) for the response."""
    ctx = dict(R=responses.size(-1), labels=responses, idx=topk_indices, T=temperature, k=k, entropy=calculate_entropy)
    return _unpack(_run(model, model_kwargs, ctx), k, topk_indices, calculate_entropy)


def forward_packed(model, input_ids, attention_mask, position_ids, responses, temperature, k=None, topk_indices=None,
                   calculate_entropy=False):
    """As forward, with the padding removed (each row's attention_mask must be one contiguous block)."""
    _patch_qwen35_conv()
    _patch_wide_heads()
    bsz, L = input_ids.shape
    R = responses.size(-1)
    dev = input_ids.device
    keep = attention_mask.reshape(-1).bool()
    indices = keep.nonzero(as_tuple=True)[0]
    lens = attention_mask.sum(-1, dtype=torch.int32)
    cu = F.pad(torch.cumsum(lens, 0, dtype=torch.int32), (1, 0))
    maxlen = int(lens.max())
    # packed position of the hidden state that predicts each response token (-1: response padding)
    inv = torch.full((bsz * L,), -1, dtype=torch.long, device=dev)
    inv[indices] = torch.arange(indices.numel(), device=dev)
    pred = (torch.arange(bsz, device=dev)[:, None] * L + torch.arange(L - R - 1, L - 1, device=dev)[None]).reshape(-1)
    sel = inv[pred]
    valid = (sel >= 0).nonzero(as_tuple=True)[0]
    ctx = dict(sel=sel[valid], labels=responses.reshape(-1)[valid][None], T=temperature, k=k,
               idx=None if topk_indices is None else topk_indices.reshape(bsz * R, -1)[valid][None],
               entropy=calculate_entropy)
    model_kwargs = dict(input_ids=input_ids.reshape(-1)[indices][None], attention_mask=None,
                        position_ids=position_ids.reshape(-1)[indices][None],
                        cu_seq_lens_q=cu, cu_seq_lens_k=cu, max_length_q=maxlen, max_length_k=maxlen)
    out = _run(model, model_kwargs, ctx)[0]  # (n_valid, C)
    full = out.new_zeros(bsz * R, out.size(-1)).index_put((valid,), out)
    return _unpack(full.view(bsz, R, -1), k, topk_indices, calculate_entropy)
