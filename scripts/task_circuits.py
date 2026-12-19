"""What Qwen3.5-9B computes on prompts of different kinds: relevance graphs over its neurons and attention neurons
(findings §26; exploratory).

A prompt (``task_circuits_prompts.json``: ten kinds of question, each with a one-token answer and a distractor) is
traced from one number, ``T``: the answer's logit minus the distractor's at the last position. Qwen3.5-9B has 32
layers: Gated DeltaNet in three of every four, gated softmax attention in every fourth (L3, L7, ..., L31). Every
mixer's output is gated per channel, so each channel of its output projection's input is a unit with a neuron's
symmetry, an *attention neuron* (``neuron_lens.ov_neurons``): 4,096 a layer, head ``j // head_dim``. Under RelP's
rules (``rules.relp_rules``: norms hold their scale, SiLU its ratio, a gate passes half of each factor's change) and
with what decides where a mixer reads held at its value, the model is a linear map of each layer's input at the
prompt, so a backward pass from ``T`` gives each unit an exact share of it:

- what is held: softmax attention's patterns and its output gates ``σ(gate)`` (the gate is a scalar that decides how
  much of a value passes, as the pattern is; RelP's own rule for it, the half rule with ``σ``'s true derivative, would
  not conserve), and DeltaNet's mixing (its queries, keys, ``β`` and decay), under which its output is linear in its
  values, ``o_t = Σ_s C[h, t, s] v_s``: ``C`` is a DeltaNet head's pattern, signed and unnormalised. DeltaNet's
  ``silu(z)`` gate keeps RelP's identity and half rules, as an MLP's gate does: it conserves;
- a neuron at a position: its activation times ``∂T/∂a`` (the pole is the activation's sign);
- an attention neuron at a position: its activation (the gate applied) times ``∂T/∂y``;
- the embedding at a position, whose shares sum to ``T`` (``trace`` checks it).

A unit's relevance counts every path from it to ``T``, through later units included, so the relevances of a layer's
units are the part of ``T`` that passes through that layer, and units of different layers overlap. Its *direct*
relevance counts the path straight to the readout (units at the last position only); those sum to ``T`` too.

Relevance moves between units along *flows*: the part of a unit's relevance that one source unit puts in directly (the
source's write, read by the target's read at the target's input, times ``∂T`` at the target). Into a neuron, the
sources are the units at its position; into an attention neuron, the units at every position its head reads, weighted
by its pattern (a DeltaNet channel also reads its own position through ``z``, and its value through a four-tap
convolution). A unit's inflows sum to its relevance (``graph`` checks it), and its outflows plus its direct relevance
sum to it too.

What decides where a head reads is held, so relevance never flows through queries, keys or the attention gates: a
unit whose job is to make a head look somewhere gets none. ``graph`` lists, for the softmax heads it keeps, where they
look and which units set their query; ``decide`` traces that choice as its own target.

Beside ``T``, ``graph`` traces each *candidate* token alone (the answer, the distractor and the model's next likeliest
tokens): its logit centred over the vocabulary, a linear target like ``T``. Traces are linear in the target, so the
answer's minus the distractor's is ``T``'s, unit by unit; what both draw on cancels in ``T`` and shows in theirs.

A node's *roots* split its relevance by the input token it comes from (one backward pass from its activation to the
embeddings, times its relevance over its activation); they sum to its relevance too (``graph`` checks it).

Parts: ``check`` (each prompt's top tokens and ``T``), ``trace`` (every prompt's relevances), ``compare`` (the kinds
of prompt against each other), ``graph <task> <i>`` (one prompt's graph with flows and roots, each node's catalog
reads, each token's end-to-end read), ``lens`` (the graphs' residual read by the R- and S-lenses at every layer and
position, beside the part the graph's units wrote), ``writers`` (the late units at the last position that write or
suppress the answer or the distractor, read by the readout), ``ablate`` (the graphs' nodes removed from the real model,
against random nodes), ``order``, ``free``, ``free_locate``, ``free_compare``, ``decide``, ``page`` (an HTML page of
the graphs, their representations and the lens reads). Outputs go to ``data/task_circuits/``.
"""
import argparse
import functools
import json
import types
from pathlib import Path

import numpy as np
import pyarrow.parquet as pq
import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer
from transformers.models.qwen3_5 import modeling_qwen3_5 as mq

from neuron_lens import arch
from neuron_lens.catalog import catalog_dir, head_table, neuron_table
from neuron_lens.rules import _half, _norm, _silu_id, delta_parts, norm_weight, relp_rules
from neuron_lens.transport import decoder_stack

MODEL = "Qwen/Qwen3.5-9B"
HERE = Path(__file__).parent
ROOT = HERE.resolve().parent
PROMPTS = HERE / "task_circuits_prompts.json"
OUT = ROOT / "data" / "task_circuits"
FREEZE = True  # hold the patterns (softmax and DeltaNet) and the attention gates
SITE = {"mlp": "mlp", "attn": "ov"}  # a unit kind's site in neuron-lens's catalog


# --------------------------------------------------------------------------------------------- prompts

def items() -> list[dict]:
    """Every prompt: its question, instruction, the assistant's prefill, and the answer's and distractor's tokens' text.

    A row is ``[question, answer, distractor, instruction?, prefill?]``. The instruction defaults to the file's
    suffix (``""``: none). The reply starts with the file's prefill (``Answer:``) and the answer after a space; a
    digit answer follows ``Answer: `` and the row's prefill (the digits before it); a row whose answer starts with a
    space continues its own prefill (the IOI sentences)."""
    spec = json.loads(PROMPTS.read_text())
    out = []
    for task, rows in spec["tasks"].items():
        for i, row in enumerate(rows):
            q, ans, dis = row[:3]
            instr = spec["suffix"] if len(row) < 4 else (" " + row[3] if row[3] else "")
            extra = row[4] if len(row) > 4 else ""
            if ans.startswith(" "):
                prefill, a, d = extra, ans, dis
            elif ans.isdigit():
                prefill, a, d = spec["prefill"] + " " + extra, ans, dis
            else:
                prefill, a, d = spec["prefill"], " " + ans, " " + dis
            out.append({"task": task, "i": i, "q": q, "instr": instr, "prefill": prefill, "answer": a, "distractor": d})
    return out


def chat_head(tok, content: str, think: bool = False) -> str:
    return tok.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True,
                                   enable_thinking=think)


def encode(tok, it: dict) -> tuple[torch.Tensor, list[str], list[str]]:
    """The prompt's token ids, each token's text and its role: ``pre`` (the chat template before the question), ``q``,
    ``instr``, ``post`` (the template after it, the empty think block), ``prefill``; the last token is ``last``. A
    reply's tokens (``gen``) are ``prefill``, or with thinking on (``think``) ``think`` through ``</think>`` and
    ``reply`` after."""
    head = chat_head(tok, it["q"] + it["instr"], it.get("think", False))
    if "gen" in it:  # a free reply's prefix: the model's own tokens, exactly as it generated them
        enc = tok(head, return_offsets_mapping=True, add_special_tokens=False)
        q0 = head.index(it["q"])
        spans = [("pre", 0), ("q", q0), ("post", q0 + len(it["q"]))]
        roles = [[r for r, start in spans if s >= start][-1] for s, _ in enc["offset_mapping"]]
        if it.get("think"):
            end = tok.convert_tokens_to_ids("</think>")
            stop = it["gen"].index(end) if end in it["gen"] else len(it["gen"]) - 1
            roles += ["think" if j <= stop else "reply" for j in range(len(it["gen"]))]
        else:
            roles += ["prefill"] * len(it["gen"])
        roles[-1] = "last"
        ids = torch.tensor(enc["input_ids"] + it["gen"])
        return ids, [tok.decode([i]) for i in ids.tolist()], roles
    text = head + it["prefill"]
    enc = tok(text, return_offsets_mapping=True, add_special_tokens=False)
    q0 = text.index(it["q"])
    spans = [("pre", 0), ("q", q0), ("instr", q0 + len(it["q"])), ("post", q0 + len(it["q"]) + len(it["instr"])),
             ("prefill", len(head))]
    roles = []
    for s, _ in enc["offset_mapping"]:
        roles.append([r for r, start in spans if s >= start][-1])
    roles[-1] = "last"
    ids = torch.tensor(enc["input_ids"])
    return ids, [tok.decode([i]) for i in ids.tolist()], roles


def first_token(tok, s: str) -> int:
    return tok(s, add_special_tokens=False)["input_ids"][0]


# --------------------------------------------------------------------------------------------- the mixers, held

def _attn_held(self, hidden_states, position_embeddings=None, attention_mask=None, **kwargs):
    """Gated softmax attention with its pattern and output gate held (under ``FREEZE``): the output stays the model's,
    the derivative passes through the values only. Keeps the pattern, the gate and the attention neurons in ``_cap``;
    a layer whose choice is traced (``_cap["choice"]``) keeps its queries and keys too. Under the slot rule the pattern
    takes its share (``_looks``)."""
    cap, l = self._cap, self._l
    shape, hd = hidden_states.shape[:-1], self.head_dim
    q, gate = torch.chunk(self.q_proj(hidden_states).view(*shape, -1, hd * 2), 2, dim=-1)
    q = self.q_norm(q).transpose(1, 2)
    k = self.k_norm(self.k_proj(hidden_states).view(*shape, -1, hd)).transpose(1, 2)
    v = self.v_proj(hidden_states).view(*shape, -1, hd).transpose(1, 2)
    cos, sin = position_embeddings
    q, k = mq.apply_rotary_pos_emb(q, k, cos, sin)
    k, v = mq.repeat_kv(k, self.num_key_value_groups), mq.repeat_kv(v, self.num_key_value_groups)
    P = q.shape[2]
    w = (q @ k.transpose(2, 3)) * self.scaling
    w = w.masked_fill(torch.ones(P, P, dtype=torch.bool, device=w.device).triu(1), float("-inf"))
    A = torch.softmax(w, -1)
    o = (A.detach() if FREEZE else A) @ v
    if cap is not None and cap.get("slots"):
        o = _looks(self, cap, l, w, q, k, v, o)
    o = o.transpose(1, 2).reshape(*shape, -1)
    sg = torch.sigmoid(gate.reshape(*shape, -1))
    y = o * (sg.detach() if FREEZE else sg)
    if cap is not None:
        if y.requires_grad:
            y.retain_grad()
        cap["y"][l], cap["A"][l], cap["sg"][l], cap["o"][l] = y, A.detach()[0], sg.detach()[0], o.detach()[0]
        cap["pe"] = (cos.detach(), sin.detach())
        if cap.get("choice") == l:
            cap["q"], cap["k"] = q, k
    return self.o_proj(y), None


LOOK_NODES = 48  # Gauss-Legendre nodes for the look rule's integral over the scores' scale
_GL = np.polynomial.legendre.leggauss(LOOK_NODES)


def _gl(dev) -> list[tuple[float, float]]:
    """The look rule's quadrature on [0, 1]: nodes ``α`` and weights."""
    return [(float(x + 1) / 2, float(w) / 2) for x, w in zip(*_GL)]


def _looks(m, cap: dict, l: int, S: torch.Tensor, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor,
           o: torch.Tensor) -> torch.Tensor:
    """The look rule, the slot rule's softmax half (``Tracer.run(..., slots=True)``): a softmax read
    ``o_t = Σ_s softmax_s(q_t · k_s / √d) v_s`` is integrated from zero along ``(αq, αk, αv)``, as the slot rule
    integrates a DeltaNet read's three factors. Its values take ``Ā v``, ``Ā = ∫₀¹ softmax(α² S) dα`` (the pattern
    softened toward uniform); the pattern takes the rest, ``o_t − Ā v`` = ``Σ_s 2 S_ts D_ts`` with
    ``D_ts = ∫₀¹ α² A_ts(α) (v_s − v̄_t(α)) dα``, half through the query and half through the keys (``S`` is
    bilinear in them, and they scale together). The q/k norms hold their scale (``run`` patches them), as the residual's
    do, so the query and keys are linear in the residual. The output keeps the model's value; ``_cap`` keeps the scores
    (``S``), values (``v``), ``Ā`` (``Abar``) and the rotated queries and keys (``lq``, ``lk``) of each softmax layer."""
    s = m.scaling
    q0, k0, v0, S0 = q.detach(), k.detach(), v.detach(), S.detach()
    Slin = s * (q @ k0.mT + q0 @ k.mT)  # [1, H, P, P]: twice the scores' value, live in the query and the keys
    Abar, pat = 0.0, 0.0
    for a, wn in _gl(o.device):
        A = torch.softmax(a * a * S0, -1)
        AS = A * Slin
        pat = pat + (wn * a * a) * (AS @ v0 - AS.sum(-1, keepdim=True) * (A @ v0))
        Abar = Abar + wn * A
    lin = Abar @ v + pat
    cap["look_gap"] = max(cap.get("look_gap", 0.0), ((lin.detach() - o.detach()).norm() / o.detach().norm()).item())
    cap["S"][l], cap["v"][l], cap["Abar"][l] = S0[0], v0[0], Abar[0]
    cap["lq"][l], cap["lk"][l] = q0[0], k0[0]
    return o.detach() + lin - lin.detach()


def _delta_held(self, hidden_states, **kwargs):
    """Gated DeltaNet with its mixing held (queries, keys, β, decay): its output is linear in its values, ``o = C v``
    per head; ``C`` is computed by running the delta rule on unit values. The value's SiLU and the output gate
    ``silu(z)`` take RelP's identity rule, the output norm the LN rule and the gate the half rule (``rules._delta``).
    Keeps ``C``, the parts a channel's read needs and the attention neurons in ``_cap``."""
    cap, l = self._cap, self._l
    B, T, _ = hidden_states.shape
    w = delta_parts(self)
    K = self.conv_kernel_size
    conv = F.conv1d(F.pad(F.linear(hidden_states, w.qkv).transpose(1, 2), (K - 1, 0)), self.conv1d.weight,
                    groups=self.conv_dim).transpose(1, 2)
    cq, ck, cv = torch.split(conv, [self.key_dim, self.key_dim, self.value_dim], dim=-1)
    hold = (lambda x: x.detach()) if FREEZE else (lambda x: x)  # noqa: E731
    q = hold(F.silu(cq)).reshape(B, T, -1, self.head_k_dim)
    k = hold(F.silu(ck)).reshape(B, T, -1, self.head_k_dim)
    v = _silu_id(cv).reshape(B, T, -1, self.head_v_dim)
    z = F.linear(hidden_states, w.z).reshape(B, T, -1, self.head_v_dim)
    beta = hold(F.linear(hidden_states, w.b).sigmoid())
    g = hold(-self.A_log.float().exp() * F.softplus(F.linear(hidden_states, w.a).float() + self.dt_bias))
    rep = self.num_v_heads // self.num_k_heads
    q, k = q.repeat_interleave(rep, dim=2), k.repeat_interleave(rep, dim=2)
    o, _ = mq.torch_chunk_gated_delta_rule(q, k, v, g=g, beta=beta, use_qk_l2norm_in_kernel=True)
    if cap is not None and cap.get("slots"):
        o = _slots(self, cap, l, cq, ck, v, beta, g, o)
        if o.requires_grad:
            o.retain_grad()
        cap["og"][l] = o
    r = torch.rsqrt(o.pow(2).mean(-1, keepdim=True) + w.norm.variance_epsilon).detach()
    y = _half(w.norm.weight * o * r, _silu_id(z)).reshape(B, T, -1)
    if cap is not None:
        with torch.no_grad():
            eye = torch.eye(T, device=v.device).view(1, T, 1, T).expand(B, T, self.num_v_heads, T).contiguous()
            C, _ = mq.torch_chunk_gated_delta_rule(q.detach(), k.detach(), eye, g=g.detach(), beta=beta.detach(),
                                                   use_qk_l2norm_in_kernel=True)
        if y.requires_grad:
            y.retain_grad()
        cap["y"][l], cap["A"][l] = y, C[0].permute(1, 0, 2).contiguous()  # [H, t, s]
        cap["phi"][l] = torch.sigmoid(cv.detach()[0])  # the value's SiLU ratio, [T, value_dim]
        cap["zv"][l], cap["o"][l], cap["r"][l] = z.detach()[0].reshape(T, -1), o.detach()[0].reshape(T, -1), r[0, :, :, 0]
    return F.linear(y, w.out)


def _slots(m, cap: dict, l: int, cq: torch.Tensor, ck: torch.Tensor, v: torch.Tensor, beta: torch.Tensor, g: torch.Tensor,
           o: torch.Tensor) -> torch.Tensor:
    """The slot rule (``Tracer.run(..., slots=True)``): a DeltaNet read ``o_t = Σ_c q̂_{t,c} Σ_r Γ_tr k̂_{r,c} u_r`` is a
    product of three factors, its query, its keys and its pseudo-values ``u = L⁻¹ diag(β) v`` (``L``, ``β`` and the
    decay ``Γ`` held), and passes a third of each one's change, as integrated gradients from zero splits a product of
    three; the site's graph gives a DeltaNet attention neuron's read the same thirds. ``q̂`` and ``k̂`` are a key head's
    query and key channels, its query neurons (neuron-lens §34): each channel's SiLU takes RelP's identity rule and the
    head's L2 norm holds its scale, as the residual's norms do. The output keeps the model's value; the query and key
    sides are kept in ``_cap`` (``qh``, ``kh``, ``[1, T, H_k, d_k]``) with their gradients."""
    B, T = cq.shape[:2]
    Hk, dk, Hv = m.num_k_heads, m.head_k_dim, m.num_v_heads
    rep = Hv // Hk

    def unit(c, scale):
        s = F.silu(c.detach()).view(B, T, Hk, dk)
        return _silu_id(c).view(B, T, Hk, dk) * torch.rsqrt(s.pow(2).sum(-1, keepdim=True) + 1e-6) * scale
    qh, kh = unit(cq, dk ** -0.5), unit(ck, 1.0)
    if qh.requires_grad:
        qh.retain_grad(), kh.retain_grad()
    cap["qh"][l], cap["kh"][l] = qh, kh
    gc = g.float().transpose(1, 2).cumsum(-1)  # [B, Hv, T]
    ar = torch.arange(T, device=o.device)
    gam = (gc[..., :, None] - gc[..., None, :]).masked_fill(ar[None, :] > ar[:, None], float("-inf")).exp()  # Γ_tr
    Q, K = (x.transpose(1, 2).repeat_interleave(rep, 1) for x in (qh, kh))  # [B, Hv, T, dk]
    Q0, K0 = Q.detach(), K.detach()
    bt = beta.float().transpose(1, 2)  # [B, Hv, T]
    eye = torch.eye(T, device=o.device)
    Lm = eye + bt[..., None] * (K0 @ K0.mT) * gam * (ar[None, :] < ar[:, None])
    M = torch.linalg.solve_triangular(Lm, eye.expand_as(Lm), upper=False, unitriangular=True) * bt[..., None, :]
    U = M @ v.transpose(1, 2)  # [B, Hv, T, dv]: the pseudo-values, live in v
    U0 = U.detach()
    lin = (((Q @ K0.mT) * gam) @ U0 + ((Q0 @ K.mT) * gam) @ U0 + ((Q0 @ K0.mT) * gam) @ U) / 3
    lin = lin.transpose(1, 2)  # [B, T, Hv, dv]
    cap["slot_gap"] = max(cap.get("slot_gap", 0.0), ((lin.detach() - o.detach()).norm() / o.detach().norm()).item())
    return o.detach() + lin - lin.detach()


# --------------------------------------------------------------------------------------------- the model

class Tracer:
    """Qwen3.5-9B in fp32 with what a trace needs: each layer's weights and the catalog's labels and ``act_top`` for
    its neurons and attention neurons."""

    def __init__(self, dev: str, labels: bool = True):
        self.tok = AutoTokenizer.from_pretrained(MODEL)
        lm = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.float32, attn_implementation="eager")
        self.lm = lm.to(dev).eval().requires_grad_(False)
        self.stack, self.dev = decoder_stack(lm), dev
        cfg = lm.config.get_text_config()
        self.L, self.f, self.d = cfg.num_hidden_layers, cfg.intermediate_size, cfg.hidden_size
        self.eps = cfg.rms_norm_eps
        self.mix, self.delta, self.nh, self.hd, self.Wout = [], [], [], [], []
        for l, lay in enumerate(self.stack.layers):
            m = lay.linear_attn if hasattr(lay, "linear_attn") else lay.self_attn
            m._cap, m._l = None, l
            self.mix.append(m)
            self.delta.append(hasattr(lay, "linear_attn"))
            self.nh.append(m.num_v_heads if self.delta[-1] else cfg.num_attention_heads)
            self.hd.append(m.head_v_dim if self.delta[-1] else m.head_dim)
            self.Wout.append(m.out_proj.weight if self.delta[-1] else m.o_proj.weight)  # [d, W]
        self.W = self.nh[0] * self.hd[0]
        assert all(n * h == self.W for n, h in zip(self.nh, self.hd))
        self.HMAX = max(self.nh)
        self.gated = [l for l in range(self.L) if not self.delta[l]]
        self.g1 = [norm_weight(lay.input_layernorm) for lay in self.stack.layers]
        self.g2 = [norm_weight(lay.post_attention_layernorm) for lay in self.stack.layers]
        self.gf = norm_weight(self.stack.norm)
        if labels:
            self.labels = {s: [pq.read_table(cat(neuron_table("labels", l, MODEL, SITE[s])), columns=["fires", "fires_conf", "writes", "writes_conf"])
                               .to_pydict() for l in range(self.L)] for s in ("mlp", "attn")}
            self.act_top = {s: torch.stack([torch.from_numpy(pq.read_table(cat(neuron_table("acts", l, MODEL, SITE[s])), columns=["act_top"])
                                                             .column(0).to_numpy().copy()).float() for l in range(self.L)])
                            for s in ("mlp", "attn")}
            self.head_labels = pq.read_table(cat(head_table("labels", MODEL))).to_pydict()

    def head_of(self, l: int, j: int) -> tuple[int, int]:
        return divmod(j, self.hd[l])

    # ----------------------------------------------------------------------------- one prompt
    def prompt(self, it: dict) -> dict:
        ids, toks, roles = encode(self.tok, it)
        return {"ids": ids, "toks": toks, "roles": roles, "a": first_token(self.tok, it["answer"]),
                "d": first_token(self.tok, it["distractor"])}

    @torch.no_grad()
    def logits(self, ids: torch.Tensor) -> torch.Tensor:
        return self.lm(input_ids=ids[None].to(self.dev)).logits[0, -1].float()

    def run(self, ids: torch.Tensor, a: int, d: int, choice: tuple | None = None, retain: bool = False,
            read: tuple | None = None, slots: bool = False) -> dict:
        """One forward pass under RelP with the mixers held, and the backward pass from ``T``: everything a trace reads
        (activations, attention neurons, patterns, the residual at each norm's input) and their gradients.

        With ``choice`` (a softmax layer M, head h, query position p, positions a and b), the target is instead that
        head's score margin ``s(p, a) − s(p, b)``: why it looks at a rather than b. Its query and keys read the residual
        entering layer M through the input norm and the q/k norms, all held (the LN rule), and the score is bilinear in
        them, so the half rule splits it: the relevances still sum to the margin at every cut below layer M.

        With ``read`` (``i``, a position ``p``, a covector ``w`` and a lens ``J`` or None), the target is a lens read of
        the residual entering layer ``i`` (``i = L``: the model's output) at ``p``: ``w · (J x) / rms(J x)``, the norm
        held as RelP holds every norm, so it is linear in ``x`` and the relevances sum to it at every cut below layer
        ``i`` (units at layer ``i`` and above get no gradient). With ``w = γ ⊙ (u_t − ū)`` it is token ``t``'s centred
        logit under the lens: why the residual there reads ``t``.

        With ``slots``, a DeltaNet read passes a third of its relevance to its values, a third to its query neurons'
        queries and a third to their keys (``_slots``), rather than all of it to its values; ``relevances`` adds each
        query neuron's (``query``); a softmax read passes its pattern's share through its query and keys (``_looks``),
        and ``relevances`` adds each head's look at each position (``look``). With ``retain``, ``again`` traces further
        reads off the same forward pass."""
        L = self.L
        cap = {k: [None] * L for k in ("y", "A", "sg", "o", "phi", "zv", "r", "a", "g", "u", "x1", "x2", "x1g", "x2g",
                                       "qh", "kh", "og", "S", "v", "Abar", "lq", "lk")}
        cap["slots"] = slots
        patched = []
        if slots:  # the look rule: every softmax layer's q/k norms hold their scale, as the residual's do
            for M in self.gated:
                for norm in (self.mix[M].q_norm, self.mix[M].k_norm):
                    norm._rules_orig_forward = norm.forward
                    norm.forward = _norm.__get__(norm)
                    patched.append(norm)
        if choice:
            cap["choice"] = choice[0]
            at = self.mix[choice[0]]
            for norm in (at.q_norm, at.k_norm) if not slots else ():  # the chosen layer's q/k norms hold their scale, as the residual's do
                norm._rules_orig_forward = norm.forward
                norm.forward = _norm.__get__(norm)
                patched.append(norm)
        hooks = []

        def emb(mod, inp, out):
            out = out.detach().requires_grad_(True)
            cap["emb"] = out
            return out
        hooks.append(self.stack.embed_tokens.register_forward_hook(emb))
        for l, lay in enumerate(self.stack.layers):
            self.mix[l]._cap = cap

            def resid(key, l):
                def hook(m, x):
                    if not x[0].requires_grad:
                        return
                    x[0].retain_grad()
                    cap[key + "g"][l] = x[0]
                    cap[key][l] = x[0].detach()[0]
                return hook
            hooks.append(lay.input_layernorm.register_forward_pre_hook(resid("x1", l)))
            hooks.append(lay.post_attention_layernorm.register_forward_pre_hook(resid("x2", l)))

            def down(m, x, l=l):
                x[0].retain_grad()
                cap["a"][l] = x[0]
            hooks.append(lay.mlp.down_proj.register_forward_pre_hook(down))
            hooks.append(lay.mlp.gate_proj.register_forward_hook(lambda m, x, o, l=l: cap["g"].__setitem__(l, o.detach()[0])))
            hooks.append(lay.mlp.up_proj.register_forward_hook(lambda m, x, o, l=l: cap["u"].__setitem__(l, o.detach()[0])))

        def final(m, x):
            x[0].retain_grad()
            cap["xf"] = x[0]
        hooks.append(self.stack.norm.register_forward_pre_hook(final))
        try:
            with relp_rules(self.stack), torch.enable_grad():
                for m, dl in zip(self.mix, self.delta):
                    m.forward = types.MethodType(_delta_held if dl else _attn_held, m)
                self.stack(input_ids=ids[None].to(self.dev))
                xf = cap["xf"][0]
                r = torch.rsqrt(xf.pow(2).mean(-1, keepdim=True) + self.eps).detach()
                dvec = self.lm.lm_head.weight[a] - self.lm.lm_head.weight[d]
                cap["cov_T"] = (dvec * self.gf * r[-1]).detach()  # the readout's covector at the last position
                T = (self.gf * xf[-1] * r[-1]) @ dvec
                if read:
                    T = self._read(cap, read)
                if choice:
                    M, h, p, pa, pb = choice
                    q, k = cap["q"][0, h, p], cap["k"][0, h, pa] - cap["k"][0, h, pb]
                    scale = self.mix[M].scaling
                    T = (q @ k).detach() * scale + 0.5 * scale * ((q - q.detach()) @ k.detach() + q.detach() @ (k - k.detach()))
                T.backward(retain_graph=retain)
        finally:
            for norm in patched:
                del norm.forward
                del norm._rules_orig_forward
            for h in hooks:
                h.remove()
            for m in self.mix:
                m._cap = None
        cap["T"] = T.item()
        cap.pop("q", None), cap.pop("k", None)
        return cap

    def _read(self, cap: dict, read: tuple) -> torch.Tensor:
        """A lens read as a target (``run``'s ``read``); keeps its covector on the residual it reads (``cov_read``)."""
        i, p, w, J = read
        x = cap["x1g"][i][0, p] if i < self.L else cap["xf"][0, p]
        z = J @ x if J is not None else x
        rr = torch.rsqrt(z.pow(2).mean() + self.eps).detach()
        cap["cov_read"] = ((w @ J if J is not None else w) * rr).detach()
        if i == self.L and J is None:  # a read of the output: its covector there, for direct relevances
            cap["cov_T"] = cap["cov_read"]
        return (w @ z) * rr

    def again(self, cap: dict, read: tuple) -> dict:
        """Another read traced off ``run``'s forward pass (run with ``retain``): the gradients cleared, then the
        backward pass from it, the graph kept for the next."""
        for k in ("y", "a", "x1g", "x2g", "qh", "kh", "og"):
            for t in cap[k]:
                if t is not None:
                    t.grad = None
        cap["emb"].grad, cap["xf"].grad = None, None
        cap.pop("cov_T", None)
        with torch.enable_grad():
            T = self._read(cap, read)
            T.backward(retain_graph=True)
        cap["T"] = T.item()
        return cap

    # ----------------------------------------------------------------------------- relevances
    def relevances(self, cap: dict) -> dict:
        """Every unit's relevance at every position: ``emb`` ``[P]``, ``attn`` ``[L, P, W]`` (attention neurons),
        ``neurons`` ``[L, P, f]``, and ``heads`` ``[L, P, HMAX]`` (a head's channels summed; a softmax layer has
        fewer heads, the rest zero); the activations ``acts`` and ``yacts``; direct relevances at the last position
        (``direct_*``); the residual's relevance by position entering each layer's mixer (``res``, and after the last
        layer) and MLP (``mid``). A read below the output (``run``'s ``read``) leaves the layers above it out: 0 there."""
        L, P = self.L, cap["emb"].shape[1]

        def gr(x):  # a gradient, or 0 where the target doesn't reach
            return x.grad[0] if x.grad is not None else torch.zeros_like(x[0])
        emb = (cap["emb"][0] * gr(cap["emb"])).sum(-1)
        attn = torch.stack([y[0].detach() * gr(y) for y in cap["y"]])
        yacts = torch.stack([y[0].detach() for y in cap["y"]])
        acts = torch.stack([a[0].detach() for a in cap["a"]])
        neurons = torch.stack([a[0].detach() * gr(a) for a in cap["a"]])
        heads = torch.zeros(L, P, self.HMAX, device=attn.device)
        for l in range(L):
            heads[l, :, :self.nh[l]] = attn[l].view(P, self.nh[l], self.hd[l]).sum(-1)
        c = cap.get("cov_T", torch.zeros(self.d, device=attn.device))
        d_neurons = torch.stack([(c @ lay.mlp.down_proj.weight) * acts[l, -1] for l, lay in enumerate(self.stack.layers)])
        d_attn = torch.stack([(c @ self.Wout[l]) * yacts[l, -1] for l in range(L)])
        d_emb = c @ cap["emb"][0, -1].detach()
        res = torch.stack([(x[0] * gr(x)).sum(-1) for x in cap["x1g"]] + [(cap["xf"][0] * gr(cap["xf"])).sum(-1)])
        mid = torch.stack([(x[0] * gr(x)).sum(-1) for x in cap["x2g"]])
        out = {"res": res.detach(), "mid": mid.detach(), "emb": emb.detach(), "attn": attn, "yacts": yacts, "heads": heads,
               "neurons": neurons, "acts": acts, "direct_neurons": d_neurons, "direct_attn": d_attn, "direct_emb": d_emb.detach()}
        if cap.get("slots"):  # a query neuron read at t: its query's third and its keys' third for that read, equal
            out["query"] = {l: 2 * (qh[0].detach() * gr(qh)).reshape(P, -1) for l, qh in enumerate(cap["qh"]) if qh is not None}
            out["look"] = {l: self.look_w(cap, l)[1] for l in self.gated if cap["S"][l] is not None}
        return out

    @torch.no_grad()
    def look_w(self, cap: dict, l: int) -> tuple[torch.Tensor, torch.Tensor]:
        """Softmax layer ``l``'s pattern share under the look rule, for the current target: ``w`` ``[H, t, s]``, so that
        read ``t``'s key side at ``s`` is ``w_ts S_ts`` and its query side ``Σ_s w_ts S_ts``; and each head's look at
        each position, both sides, ``[P, H]``. ``w_ts = ∫₀¹ α² A_ts(α) (c_ts − Σ_r A_tr(α) c_tr) dα``, ``c_ts`` the
        value at ``s`` read by the gradient at ``t`` (the gate held)."""
        y, H, hd = cap["y"][l], self.nh[l], self.hd[l]
        P = y.shape[1]
        if y.grad is None:
            return torch.zeros(H, P, P, device=y.device), torch.zeros(P, H, device=y.device)
        go = (y.grad[0] * cap["sg"][l]).view(P, H, hd).transpose(0, 1)  # [H, P, hd]: ∂/∂o
        c = go @ cap["v"][l].mT  # [H, t, s]
        S = cap["S"][l]
        w = torch.zeros_like(c)
        for a, wn in _gl(c.device):
            A = torch.softmax(a * a * S, -1)
            w += (wn * a * a) * A * (c - (A * c).sum(-1, keepdim=True))
        Sf = torch.nan_to_num(S, neginf=0.0)
        return w, (2 * (w * Sf).sum(-1)).T

    # ----------------------------------------------------------------------------- flows
    def sources(self, cap: dict, cov: torch.Tensor, pos: torch.Tensor, n_attn: int, n_neurons: int) -> dict:
        """What every unit at positions ``pos`` puts into a covector ``cov`` ``[K, d]`` read there (directly, through the
        residual): ``emb`` ``[K]``, ``attn`` ``[n_attn, K, W]`` (layers below ``n_attn``), ``neurons``
        ``[n_neurons, K, f]``."""
        out = {"emb": (cov * cap["emb"][0, pos].detach()).sum(-1)}
        out["attn"] = torch.stack([(cov @ self.Wout[l]) * cap["y"][l][0, pos].detach() for l in range(n_attn)]) if n_attn else None
        out["neurons"] = torch.stack([(cov @ self.stack.layers[l].mlp.down_proj.weight) * cap["a"][l][0, pos].detach()
                                      for l in range(n_neurons)]) if n_neurons else None
        return out

    def _xn(self, cap: dict, M: int, pos: torch.Tensor, key: str = "x1") -> torch.Tensor:
        """``[K, d]``: the held norm's factor at layer M's input (``x1``) or MLP input (``x2``): ``γ · rsqrt(mean x²)``."""
        x = cap[key][M][pos]
        g = self.g1[M] if key == "x1" else self.g2[M]
        return torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * g

    def neuron_cov(self, cap: dict, M: int, n: int, p: int, per_act: bool = False) -> torch.Tensor:
        """A neuron's read at its MLP input, under the LN and half rules, times ``∂T/∂a`` (``per_act``: alone, so that
        it reads the activation itself off the residual): ``[1, d]``."""
        mlp = self.stack.layers[M].mlp
        g, u = cap["g"][M][p, n], cap["u"][M][p, n]
        read = 0.5 * (torch.sigmoid(g) * u * mlp.gate_proj.weight[n] + F.silu(g) * mlp.up_proj.weight[n])
        grad = 1.0 if per_act else cap["a"][M].grad[0, p, n]
        return grad * self._xn(cap, M, torch.tensor([p], device=self.dev), "x2") * read[None]

    def attn_cov(self, cap: dict, M: int, j: int, t: int, per_act: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
        """An attention neuron's read at layer M's input, times ``∂T/∂y`` (``per_act``: alone): the positions ``[K]``
        and covectors ``[K, d]``. Softmax: its key-value head's value row at every position its head attends to, weighted by the
        pattern and its (held) gate (under the slot rule ``Ā``, the values' part; the rest comes through its head's look,
        ``look_cov``). DeltaNet: its value row through the convolution's taps and the mixing ``C`` at
        every position up to ``t``, and its ``z`` row at ``t``, each with half of the channel (the half rule); under the
        slot rule a third of the value's half (the rest reaches it through its query neurons, ``siphon.py``)."""
        h, c = self.head_of(M, j)
        grad = 1.0 if per_act else cap["y"][M].grad[0, t, j]
        pos = torch.arange(t + 1, device=self.dev)
        xn = self._xn(cap, M, pos)
        m = self.mix[M]
        if not self.delta[M]:
            kvh = h // m.num_key_value_groups
            Wv = m.v_proj.weight[kvh * self.hd[M] + c]
            pat = cap["Abar"][M] if cap.get("slots") and not per_act else cap["A"][M]  # the look rule: the values' Ā
            coef = grad * cap["sg"][M][t, j] * pat[h, t, :t + 1]
            return pos, coef[:, None] * xn * Wv
        w = delta_parts(m)
        Wv, Wz = w.qkv[2 * m.key_dim + j], w.z[j]
        taps = m.conv1d.weight[2 * m.key_dim + j, 0]  # [K]: out(s) = Σ_k taps[k] · in(s − (K − 1) + k)
        K = len(taps)
        Cphi = cap["A"][M][h, t, :t + 1] * cap["phi"][M][:t + 1, j]  # [t + 1]: the mixing at s times the SiLU ratio
        alpha = torch.zeros(t + 1, device=self.dev)  # coefficient on u(s') = Wv · xn(s')
        for k in range(K):
            shift = K - 1 - k  # s = s' + shift
            if shift <= t:
                alpha[:t + 1 - shift] += taps[k] * Cphi[shift:]
        nw, rr, zt = w.norm.weight[c], cap["r"][M][t, h], cap["zv"][M][t, j]
        third = 1 / 3 if cap.get("slots") and not per_act else 1.0  # the slot rule: the values' third of the read
        cov = (0.5 * third * grad * nw * rr * F.silu(zt) * alpha)[:, None] * xn * Wv
        cov[t] += 0.5 * grad * nw * rr * cap["o"][M][t, j] * torch.sigmoid(zt) * xn[t] * Wz
        return pos, cov

    def _qk(self, cap: dict, M: int, h: int, x: torch.Tensor, pos: int, which: str) -> torch.Tensor:
        """Softmax head ``h``'s query or key (``which``) at ``pos`` from the residual ``x`` entering layer ``M`` there,
        with its norms' scales held at their values (the input norm's and the q/k norm's), rotated for ``pos``."""
        at = self.mix[M]
        xn = self.g1[M] * x * torch.rsqrt(x.detach().pow(2).mean() + self.eps)
        hd = self.hd[M]
        if which == "q":
            raw, norm = at.q_proj.weight.view(-1, 2 * hd, self.d)[h, :hd] @ xn, at.q_norm
        else:
            raw, norm = at.k_proj.weight.view(-1, hd, self.d)[h // at.num_key_value_groups] @ xn, at.k_norm
        v = norm_weight(norm) * raw * torch.rsqrt(raw.detach().pow(2).mean() + norm.eps)
        cos, sin = cap["pe"]
        q, _ = mq.apply_rotary_pos_emb(v[None, None, None], v[None, None, None], cos[:, pos:pos + 1], sin[:, pos:pos + 1])
        return q[0, 0, 0]

    def look_cov(self, cap: dict, M: int, h: int, t: int, side: str, s: int | None = None,
                 w: torch.Tensor | None = None) -> torch.Tensor:
        """Head ``h`` of softmax layer ``M``'s look at ``t`` (the look rule, ``_looks``) as a covector on the residual
        entering the layer: its query side at ``t`` (``side`` "q"), or its key side at ``s`` ("k"), ``[1, d]``; read
        against that residual it gives the side's relevance. ``w`` is ``look_w``'s for the current target."""
        if w is None:
            w = self.look_w(cap, M)[0]
        sc = self.mix[M].scaling
        if side == "q":
            g, where, which = sc * (w[h, t, :t + 1, None] * cap["lk"][M][h, :t + 1]).sum(0), t, "q"
        else:
            g, where, which = sc * w[h, t, s] * cap["lq"][M][h, t], s, "k"
        x = cap["x1"][M][where].clone().requires_grad_(True)
        with torch.enable_grad():
            (self._qk(cap, M, h, x, where, which) @ g).backward()
        return x.grad[None]

    def qk_split(self, cap: dict, M: int, h: int, p: int, a: int, b: int) -> dict:
        """Why softmax head ``h`` of layer ``M`` at ``p`` looks at ``a`` rather than ``b``: its score margin
        ``s(p, a) − s(p, b)`` (before the softmax) split exactly over the units at ``p`` that build its query (keys
        held), and over the units at ``a`` and at ``b`` that build the two keys (query held)."""
        x1 = cap["x1"][M]
        xq = x1[p].clone().requires_grad_(True)
        xa, xb = x1[a].clone().requires_grad_(True), x1[b].clone().requires_grad_(True)
        s = self.mix[M].scaling
        with torch.enable_grad():
            q = self._qk(cap, M, h, xq, p, "q")
            ka, kb = self._qk(cap, M, h, xa, a, "k"), self._qk(cap, M, h, xb, b, "k")
            margin = q.detach() @ (ka.detach() - kb.detach()) * s
            (q @ (ka.detach() - kb.detach()) * s).backward(retain_graph=True)
            (q.detach() @ ka * s).backward(retain_graph=True)
            (-(q.detach() @ kb) * s).backward()
        out = {"margin": margin.item(), "A_a": cap["A"][M][h, p, a].item(), "A_b": cap["A"][M][h, p, b].item()}
        for side, x, where in (("q", xq, p), ("ka", xa, a), ("kb", xb, b)):
            with torch.no_grad():
                out[side] = self.sources(cap, x.grad[None], torch.tensor([where], device=self.dev), M, M)
        return out

    # ----------------------------------------------------------------------------- naming
    def unit(self, site: str, l: int, n: int, act: float) -> dict:
        """A unit's catalog entry on the pole its activation takes: name, labels, ``act_top``, and for an attention
        neuron its head and channel."""
        pole = 1 if act > 0 else -1
        width = self.f if site == "mlp" else self.W
        row = n if pole > 0 else width + n
        lab = self.labels[site][l]
        out = {"pole": pole, "act_top": self.act_top[site][l][row].item(), "fires": lab["fires"][row], "writes": lab["writes"][row],
               "fires_conf": lab["fires_conf"][row], "writes_conf": lab["writes_conf"][row],
               "name": f"L{l} {'n' if site == 'mlp' else 'a'}{n} {'+' if pole > 0 else '−'}"}
        if site == "attn":
            out["head"], out["channel"] = self.head_of(l, n)
        return out


def unit_label(e: dict) -> str:
    return e.get("fires") or e.get("writes") or ""


# --------------------------------------------------------------------------------------------- catalog reads

READS = {"mlp": ("read_S_z", "read_R_z", "write_R_z"), "attn": ("value_S_z", "value_R_z", "gate_S_z", "write_R_z")}
N_READ = 8


@functools.cache
def vocab() -> list[str]:
    from neuron_lens.catalog import vocab as v
    return v(MODEL)


def _strs(ids) -> list[str]:
    voc = vocab()
    return [voc[i] for i in ids[:N_READ] if i >= 0]


@functools.cache
def cat(path: Path) -> Path:
    """A catalog table: neuron-lens's local copy where it keeps one, else the released catalog's on the Hub (cached)."""
    if Path(path).exists():
        return Path(path)
    from huggingface_hub import hf_hub_download
    rel = Path(path).relative_to(catalog_dir(MODEL).parent)
    return Path(hf_hub_download(arch.homes(MODEL)[1], rel.as_posix(), repo_type="dataset"))


@functools.cache
def _reads_table(site: str, l: int) -> dict:
    cols = [c + "_ids" for c in READS[site]]
    return pq.read_table(cat(neuron_table("reads", l, MODEL, SITE[site])), columns=cols).to_pydict()


def unit_reads(site: str, l: int, n: int, pole: int) -> dict:
    """A pole's weight reads from the catalog (``08_reads.py``): for a neuron its input read through the S- and R-lens
    and its write through the R-lens; for an attention neuron its value row's reads, its gate row's S read and its
    write's R read; each the top ``N_READ`` tokens by layer-contrastive z."""
    t = _reads_table(site, l)
    row = n if pole > 0 else (len(t[READS[site][0] + "_ids"]) // 2) + n
    return {c: _strs(t[c + "_ids"][row]) for c in READS[site]}


@functools.cache
def token_reads() -> dict:
    """Each kept token's end-to-end read (findings §28, the catalog's ``tokens/reads.parquet``): what the token makes
    the model say, here and later (``write_R``, its embedding row through the S-lens's map to the penultimate layer
    and read by the readout, z per output token), and which input tokens make the model say it (``read_S``)."""
    from huggingface_hub import hf_hub_download
    path = hf_hub_download(arch.homes(MODEL)[1], f"{arch.stem(MODEL)}/tokens/reads.parquet", repo_type="dataset")
    t = pq.read_table(path, columns=["token", "write_R_z_ids", "read_S_z_ids"]).to_pydict()
    return {tok: {"write_R_z": _strs(w), "read_S_z": _strs(r)} for tok, w, r in zip(t["token"], t["write_R_z_ids"], t["read_S_z_ids"])}


# --------------------------------------------------------------------------------------------- parts

def cased(s: str, how: str) -> str:
    """``s`` with its first letter as ``how`` says (``as``, ``lower``, ``upper``), its leading space kept."""
    lead = s[:len(s) - len(s.lstrip())]
    w = s.lstrip()
    if how == "lower":
        w = w[:1].lower() + w[1:]
    elif how == "upper":
        w = w[:1].upper() + w[1:]
    return lead + w


def check(args) -> None:
    """Each prompt's top tokens and ``T``. The answer takes the case the model prefers (its first token's logit), and the
    distractor the same case: ``answer_tok`` and ``distractor_tok`` in ``check.json`` are what the traces use."""
    tr = Tracer(args.device, labels=False)
    rows = []
    for it in items():
        pr = tr.prompt(it)
        lg = tr.logits(pr["ids"])
        how = max(("as", "lower", "upper"), key=lambda h: lg[first_token(tr.tok, cased(it["answer"], h))].item())
        a, d = first_token(tr.tok, cased(it["answer"], how)), first_token(tr.tok, cased(it["distractor"], how))
        p = lg.softmax(-1)
        top = p.topk(5)
        rows.append({**{k: it[k] for k in ("task", "i", "q", "answer", "distractor")}, "case": how, "answer_tok": a,
                     "distractor_tok": d, "T": (lg[a] - lg[d]).item(), "p_answer": p[a].item(), "p_distractor": p[d].item(),
                     "rank": int((lg > lg[a]).sum()),
                     "top": [(tr.tok.decode([i]), round(v, 3)) for i, v in zip(top.indices.tolist(), top.values.tolist())]})
        r = rows[-1]
        print(f"{r['task']:15s} {r['i']:2d} rank {r['rank']} p {r['p_answer']:.2f} T {r['T']:+6.2f} {tr.tok.decode([a])!r:14s} "
              f"vs {tr.tok.decode([d])!r:14s} top {r['top'][:3]}", flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "check.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))
    print(f"{sum(r['T'] > 0 for r in rows)} of {len(rows)} put the answer above the distractor; "
          f"{sum(r['rank'] == 0 for r in rows)} rank it first")


def key(it: dict) -> str:
    return it.get("key") or f"{it['task']}_{it['i']:02d}"


def all_items() -> dict:
    """Every traced prompt by its key: the 120 (``checked``), the order control, the free replies and the thinking-on
    replies (``spine.py think``), where run."""
    out = {key(it): it for it in checked()}
    for name in ("order", "free", "think"):
        path = OUT / name / "items.json"
        if path.exists():
            out.update({key(it): it for it in json.loads(path.read_text())})
    return out


def item_set(name: str) -> list[dict]:
    return checked() if name == "main" else json.loads((OUT / name / "items.json").read_text())


def checked() -> list[dict]:
    """``items()`` with the tokens and ``T`` that ``check`` chose."""
    got = {(r["task"], r["i"]): r for r in json.loads((OUT / "check.json").read_text())}
    return [{**it, **{k: got[it["task"], it["i"]][k] for k in ("answer_tok", "distractor_tok", "T", "p_answer", "rank", "top")}}
            for it in items()]


TOPK = 4000  # (unit, position) pairs kept per prompt and site, by |relevance|


def _top(R: torch.Tensor, k: int) -> dict:
    L, P, n = R.shape
    flat = R.flatten()
    top = flat.abs().topk(min(k, flat.numel())).indices
    l, rest = top // (P * n), top % (P * n)
    return {"l": l.cpu().short(), "p": (rest // n).cpu().short(), "n": (rest % n).cpu().short(), "R": flat[top].cpu()}


def trace(args) -> None:
    """Every prompt's relevances: per layer and position, the heads' (all), the attention neurons' and the neurons' sums
    (signed, absolute), each pole's relevance summed over positions (all poles, both sites), the ``TOPK`` largest
    (unit, position) relevances of each site, the direct relevances at the last position, and the checks (the
    embedding's relevances and the direct ones sum to ``T``; the residual's at every cut)."""
    tr = Tracer(args.device, labels=False)
    dest = OUT / "traces" if args.set == "main" else OUT / args.set / "traces"
    dest.mkdir(parents=True, exist_ok=True)
    L = tr.L
    for it in item_set(args.set):
        if it.get("skip"):
            continue
        path = dest / f"{key(it)}.pt"
        if path.exists() and not args.force:
            continue
        ids, toks, roles = encode(tr.tok, it)
        cap = tr.run(ids, it["answer_tok"], it["distractor_tok"])
        rel = tr.relevances(cap)
        T = cap["T"]
        R, acts, Ra, yacts = rel["neurons"], rel["acts"], rel["attn"], rel["yacts"]
        P = R.shape[1]

        def poles(R, acts):
            return torch.stack([(R * (acts > 0)).sum(1), (R * (acts < 0)).sum(1)], 1)  # [L, 2, n]
        top_n, top_a = _top(R, TOPK), _top(Ra, TOPK)
        out = {
            "item": it, "toks": toks, "roles": roles, "T": T,
            "check_emb": rel["emb"].sum().item(),
            "check_direct": (rel["direct_neurons"].sum() + rel["direct_attn"].sum() + rel["direct_emb"]).item(),
            "res": rel["res"].cpu(), "mid": rel["mid"].cpu(), "emb": rel["emb"].cpu(), "heads": rel["heads"].cpu(),
            "direct_emb": rel["direct_emb"].item(),
            "neuron_sum": R.sum(-1).cpu(), "neuron_abs": R.abs().sum(-1).cpu(), "attn_sum": Ra.sum(-1).cpu(), "attn_abs": Ra.abs().sum(-1).cpu(),
            "direct_neuron_sum": rel["direct_neurons"].sum(-1).cpu(), "direct_attn_sum": rel["direct_attn"].sum(-1).cpu(),
            "pole": poles(R, acts).cpu(), "apole": poles(Ra, yacts).cpu(),
            "top": {"mlp": {**top_n, "act": acts[top_n["l"].long(), top_n["p"].long(), top_n["n"].long()].cpu()},
                    "attn": {**top_a, "act": yacts[top_a["l"].long(), top_a["p"].long(), top_a["n"].long()].cpu()}},
        }
        torch.save(out, path)
        spread = (rel["res"].sum(-1) - T).abs().max().item()
        print(f"{key(it):22s} P {P:3d} T {T:+7.3f} emb {out['check_emb']:+7.3f} direct {out['check_direct']:+7.3f} "
              f"residual cuts within {spread:.1e}  attention neurons {Ra.sum().item() / T:+.2f}·T neurons {R.sum().item() / T:+.2f}·T",
              flush=True)
        del cap, rel, R, acts, Ra, yacts
        if args.device == "mps":
            torch.mps.empty_cache()


BANDS = [(name, lo, hi + 1) for name, (lo, hi) in arch.depth_bands(MODEL).items()]  # Qwen3.5-9B: L0-2, L3-18, L19-31
ROLES = ("pre", "q", "instr", "post", "prefill", "last")
PARTS = ("start", "content", "instr", "template", "last")  # the residual flow's parts


def parts(roles: list[str], task: str) -> list[str]:
    """Each position's part of the prompt: the template's first tokens (``start``, the sink among them), the question
    (``content``; for IOI, its sentence, which the reply's prefill holds), the instruction, the rest of the template
    and the prefill (``template``), and the last position."""
    out = []
    for r in roles:
        if r == "pre":
            out.append("start")
        elif r == "q" or (r == "prefill" and task == "ioi"):
            out.append("content")
        elif r == "instr":
            out.append("instr")
        elif r == "last":
            out.append("last")
        else:
            out.append("template")
    return out


def loaded(folder: Path | None = None) -> list[dict]:
    rows = [torch.load(path, weights_only=False) for path in sorted((folder or OUT / "traces").glob("*.pt"))]
    order = list(json.loads(PROMPTS.read_text())["tasks"])
    return sorted(rows, key=lambda r: (order.index(r["item"]["task"]), r["item"]["i"]))


def unit_vectors(rows: list[dict]) -> tuple[torch.Tensor, torch.Tensor]:
    """Each prompt's |relevance| per unit over T: the neurons' poles (``[L, 2, f]`` flattened) then the attention
    neurons' (``[L, 2, W]``), summed over positions; and each unit's layer."""
    L, _, f = rows[0]["pole"].shape
    W = rows[0]["apole"].shape[-1]
    V = torch.stack([torch.cat([r["pole"].abs().flatten(), r["apole"].abs().flatten()]) / abs(r["T"]) for r in rows])
    layer = torch.cat([torch.arange(L).repeat_interleave(2 * f), torch.arange(L).repeat_interleave(2 * W)])
    return V, layer


def unit_name(u: int, L: int, f: int, W: int) -> tuple:
    if u < L * 2 * f:
        l, rest = divmod(u, 2 * f)
        return ("n", l, rest % f, 1 if rest < f else -1)
    l, rest = divmod(u - L * 2 * f, 2 * W)
    return ("a", l, rest % W, 1 if rest < W else -1)


def compare(args) -> None:
    """The kinds of prompt against each other: where relevance passes (layers, mixers or MLPs, the prompt's parts),
    where the answer is written, how concentrated each prompt's units are, which units the kinds share, and a PCA of
    the prompts by their units. Writes ``compare.json`` (the page's data) and prints the summary."""
    rows = loaded()
    tasks = list(dict.fromkeys(r["item"]["task"] for r in rows))
    ok = [r["item"]["T"] > 0 for r in rows]
    res = {"tasks": tasks, "prompts": [], "bands": BANDS}
    for r, good in zip(rows, ok):
        T = r["T"]
        mlp = r["neuron_sum"].sum(1) / T  # [L] the part of T passing through each layer's MLP
        attn = r["attn_sum"].sum(1) / T
        direct = (r["direct_neuron_sum"] + r["direct_attn_sum"]) / T
        a = torch.cat([r["pole"].abs().flatten(), r["apole"].abs().flatten()])
        srt = a.sort(descending=True).values
        cum = srt.cumsum(0) / srt.sum()
        res["prompts"].append({
            "task": r["item"]["task"], "i": r["item"]["i"], "q": r["item"]["q"], "answer": r["item"]["answer"],
            "distractor": r["item"]["distractor"], "T": T, "p": r["item"]["p_answer"], "rank": r["item"]["rank"], "ok": good,
            "toks": r["toks"], "roles": r["roles"], "mlp": mlp.tolist(), "attn": attn.tolist(), "direct": direct.tolist(),
            "emb": (r["emb"] / T).tolist(),
            "flow": {part: (r["res"][:, torch.tensor([x == part for x in parts(r["roles"], r["item"]["task"])])].sum(1) / T).tolist()
                     for part in PARTS},
            "res": (r["res"] / T).tolist(),
            "n50": int((cum < 0.5).sum()) + 1, "n80": int((cum < 0.8).sum()) + 1,
            "pr": float(a.sum() ** 2 / (a ** 2).sum()),
        })
    V, band_layer = unit_vectors(rows)
    L, f, W = rows[0]["pole"].shape[0], rows[0]["pole"].shape[-1], rows[0]["apole"].shape[-1]
    V = V / V.sum(1, keepdim=True)  # each prompt's units as shares of its total
    sims = {}
    for name, lo, hi in BANDS + [("all", 0, L)]:
        m = (band_layer >= lo) & (band_layer < hi)
        X = V[:, m] - V[:, m].mean(0)  # centred: what a prompt uses more or less than the average prompt
        X = X / X.norm(dim=1, keepdim=True)
        sims[name] = (X @ X.T).tolist()
    res["sims"] = sims
    idx = {t: [k for k, r in enumerate(rows) if r["item"]["task"] == t and ok[k]] for t in tasks}
    M = torch.stack([V[idx[t]].mean(0) for t in tasks])  # [tasks, units]
    total = M.sum(0)
    spec = M / total.clamp_min(1e-12)
    general = (M.min(0).values * len(tasks)).topk(40).indices
    res["general"] = [{"unit": unit_name(int(u), L, f, W), "mean": total[u].item() / len(tasks), "by_task": M[:, u].tolist()}
                      for u in general]
    res["specific"] = {}
    for k, t in enumerate(tasks):
        top = (M[k] * spec[k]).topk(25).indices  # large in this kind, and mostly this kind's
        res["specific"][t] = [{"unit": unit_name(int(u), L, f, W), "share": M[k, u].item(), "spec": spec[k, u].item()} for u in top]
    Y = torch.log(V + 1e-7)  # PCA of the prompts on log shares of the 20,000 units with the most variance
    keep = V.var(0).topk(20000).indices
    Y = Y[:, keep] - Y[:, keep].mean(0)
    U, S_, _ = torch.linalg.svd(Y, full_matrices=False)
    res["pca"] = (U[:, :3] * S_[:3]).tolist()
    res["pca_var"] = (S_[:3] ** 2 / (S_ ** 2).sum()).tolist()
    # ------------------------------------------------------------------ summary
    def agg(ps, fn):
        """A kind's value: the sum over its prompts of ``fn(p)·T`` over the sum of their ``T``, so prompts with a small
        ``T`` don't dominate the shares."""
        return sum(fn(p) * p["T"] for p in ps) / sum(p["T"] for p in ps)

    print(f"{len(rows)} prompts, {sum(ok)} with T > 0")
    print("throughput by band (mean over a kind's correct prompts, as a share of T): MLP / attention neurons, softmax layers in brackets")
    print(f"{'kind':15s}" + "".join(f"{b:>30s}" for b, _, _ in BANDS) + "      n50      n80     PR")
    soft = [l for l in range(L) if (rows[0]["heads"][l, :, 16:] == 0).all()]  # the softmax layers have 16 heads
    for t in tasks:
        ps = [res["prompts"][k] for k in idx[t]]
        line = f"{t:15s}"
        for _, lo, hi in BANDS:
            line += (f"   {agg(ps, lambda p: sum(p['mlp'][lo:hi])):6.2f} / {agg(ps, lambda p: sum(p['attn'][lo:hi])):6.2f}"
                     f" ({agg(ps, lambda p: sum(p['attn'][l] for l in soft if lo <= l < hi)):5.2f}) ")
        line += f"{np.median([p['n50'] for p in ps]):9.0f}{np.median([p['n80'] for p in ps]):9.0f}{np.median([p['pr'] for p in ps]):7.0f}"
        print(line)
    print("where the answer is written directly (share of T by band: units at the last position)")
    for t in tasks:
        ps = [res["prompts"][k] for k in idx[t]]
        print(f"{t:15s}" + "".join(f"{agg(ps, lambda p: sum(p['direct'][lo:hi])):9.2f}" for _, lo, hi in BANDS))
    depths = (0, 3, 7, 11, 15, 19, 23, 27, 31, 32)
    for part in PARTS:
        print(f"share of T the residual holds at the prompt's {part} tokens, entering layer (32: after the last)")
        print(f"{'kind':15s}" + "".join(f"{'L' + str(l):>7s}" for l in depths))
        for t in tasks:
            ps = [res["prompts"][k] for k in idx[t]]
            print(f"{t:15s}" + "".join(f"{agg(ps, lambda p: p['flow'][part][l]):7.2f}" for l in depths))
    for name in ("association", "motor"):
        S = torch.tensor(sims[name])
        print(f"cosine between prompts' units, {name} band (rows: kind; diagonal: within, off-diagonal pairs left out)")
        print(" " * 15 + "".join(f"{t[:7]:>8s}" for t in tasks))
        for a_ in tasks:
            line = f"{a_:15s}"
            for b_ in tasks:
                blk = S[idx[a_]][:, idx[b_]]
                if a_ == b_:
                    n = len(idx[a_])
                    v = (blk.sum() - blk.diagonal().sum()) / (n * n - n)
                else:
                    v = blk.mean()
                line += f"{v.item():8.2f}"
            print(line)
        nn_ = [max((j for j in range(len(rows)) if j != i and ok[j]), key=lambda j: S[i, j].item()) for i in range(len(rows)) if ok[i]]
        own = [rows[j]["item"]["task"] == r["item"]["task"] for j, r in zip(nn_, [r for i, r in enumerate(rows) if ok[i]])]
        print(f"  nearest neighbour of its own kind: {np.mean(own):.2f}")
    print("PCA variance", [round(v, 3) for v in res["pca_var"]])
    yn = [k for k, r in enumerate(rows) if ok[k] and r["item"]["answer"].strip() in ("Yes", "No")]
    yn_tasks = [t for t in tasks if sum(rows[k]["item"]["task"] == t for k in yn) >= 2]
    print(f"Yes/No prompts only ({len(yn)}: " + ", ".join(f"{t} {sum(rows[k]['item']['task'] == t for k in yn)}" for t in yn_tasks)
          + "), centred over them; within a kind / between kinds, and within the same answer / opposite answers")
    res["yesno"] = {}
    for name, lo, hi in BANDS:
        m = (band_layer >= lo) & (band_layer < hi)
        X = V[yn][:, m]
        X = X - X.mean(0)
        X = X / X.norm(dim=1, keepdim=True)
        S = X @ X.T
        task = [rows[k]["item"]["task"] for k in yn]
        ans = [rows[k]["item"]["answer"].strip() for k in yn]
        n = len(yn)
        pairs = [(i, j) for i in range(n) for j in range(i + 1, n)]

        def mean(cond):
            v = [S[i, j].item() for i, j in pairs if cond(i, j)]
            return float(np.mean(v)) if v else float("nan")
        y = {"same_kind": mean(lambda i, j: task[i] == task[j]), "other_kind": mean(lambda i, j: task[i] != task[j]),
             "same_answer": mean(lambda i, j: ans[i] == ans[j]), "opposite": mean(lambda i, j: ans[i] != ans[j])}
        res["yesno"][name] = y
        print(f"  {name:12s} same kind {y['same_kind']:+.2f}   other kind {y['other_kind']:+.2f}"
              f"   | same answer {y['same_answer']:+.2f}   opposite {y['opposite']:+.2f}"
              f"   | same kind, opposite answer {mean(lambda i, j: task[i] == task[j] and ans[i] != ans[j]):+.2f}"
              f"   other kind, same answer {mean(lambda i, j: task[i] != task[j] and ans[i] == ans[j]):+.2f}")
    (OUT / "compare.json").write_text(json.dumps(res, ensure_ascii=False))


GRAPHS = ["recall_00", "multihop_00", "arithmetic_07", "logic_00", "ioi_00", "theory_of_mind_08", "self_knowledge_00",
          "metacognition_00", "metacognition_08", "metacognition_03", "translation_12", "sentiment_06"]
NODE_MIN = 0.01  # of T: a graph keeps the units at least this relevant (outside the template's first tokens)
MAX_NEURONS, MAX_ATTN = 160, 120
FLOW_MIN = 0.004  # of T: flows kept for drawing


def look(cap: dict, l: int, h: int, t: int, k: int = 3) -> list:
    """Where head ``h`` of layer ``l`` reads from position ``t``: its pattern's (softmax) or mixing's (DeltaNet, by
    magnitude, signed) top ``k`` positions."""
    row = cap["A"][l][h, t, :t + 1]
    top = row.abs().topk(min(k, t + 1)).indices
    return [(int(q), round(float(row[q]), 3)) for q in top.tolist()]


CANDS = 5  # targets beside T: the answer, the distractor and the model's next most likely tokens, this many in all


def candidates(tr: Tracer, it: dict, ids: torch.Tensor) -> list[dict]:
    """The tokens traced one by one: the answer, the distractor, and the model's most likely next tokens after them
    (one per spelling: a token whose stripped, lower-cased text is already a candidate's is skipped), ``CANDS`` in
    all. Each with its probability and rank in the real model."""
    with torch.no_grad():
        lo = tr.lm(input_ids=ids[None].to(tr.dev)).logits[0, -1].float()
    pr = lo.softmax(-1)
    order = lo.argsort(descending=True)
    rank = torch.empty_like(order)
    rank[order] = torch.arange(len(order), device=order.device)
    chosen, seen = [], set()

    def add(t):
        s = tr.tok.decode([t])
        if s.strip().lower() in seen:
            return
        seen.add(s.strip().lower())
        chosen.append({"tok": s, "id": int(t), "p": pr[t].item(), "rank": int(rank[t])})
    add(it["answer_tok"]), add(it["distractor_tok"])
    for t in order[:50].tolist():
        if len(chosen) >= CANDS:
            break
        add(t)
    return chosen


def cand_read(tr: Tracer, t: int) -> tuple:
    """The target for one candidate token ``t``: its logit at the last position, centred over the vocabulary (the
    softmax ignores what raises every token alike), as a ``read`` of the model's output (``Tracer.run``)."""
    if not hasattr(tr, "_ubar"):
        tr._ubar = tr.lm.lm_head.weight.float().mean(0)
    return tr.L, -1, tr.gf * (tr.lm.lm_head.weight[t].float() - tr._ubar), None


def build_graph(tr: Tracer, it: dict, qk_heads: int = 6) -> dict:
    """One prompt's graph, traced for several targets at once: ``T`` (the answer's logit minus the distractor's) and
    each candidate's own centred logit (``candidates``). A trace is linear in its target, so the answer's trace minus
    the distractor's is ``T``'s, unit by unit: what both draw on (the shared sector, the sink included) cancels in
    ``T`` and shows here. Nodes are the units at least ``NODE_MIN`` of some target's value relevant outside the
    template's first tokens (the sink's, which every head reads by default: one node, ``start``), the embedding's (each
    token a node, with its end-to-end read), and the flows between them, each target's inflow split into its kept
    sources, ``start`` and the rest (which sum to its relevance for that target: the check). A node's ``R`` is its
    relevance to ``T``, ``Rc`` to each candidate; an edge's ``flow`` is to ``T``, ``flows`` to each candidate. A node's
    ``roots`` split it by input token, as shares (the split is the same for every target). Each unit carries its labels
    and catalog reads; each attention neuron where its head reads. For the softmax heads at the last position whose
    channels are most relevant, the QK split: why they look at the answer rather than the distractor."""
    ids, toks, roles = encode(tr.tok, it)
    P, L = len(toks), tr.L
    cands = candidates(tr, it, ids)
    cap = tr.run(ids, it["answer_tok"], it["distractor_tok"], retain=True)
    caps, rels = [cap], [tr.relevances(cap)]
    for c in cands:
        cc = tr.run(ids, it["answer_tok"], it["distractor_tok"], read=cand_read(tr, c["id"]))
        caps.append(cc)
        rels.append(tr.relevances(cc))
        c["V"] = cc["T"]
    rel, T = rels[0], cap["T"]
    V = [T] + [c["V"] for c in cands]
    K = len(V)
    start = torch.tensor([r == "pre" for r in roles], device=tr.dev)
    tread = token_reads()
    nodes, index = [], {}

    def add(node):
        index[node["id"]] = len(nodes)
        nodes.append(node)
    add({"id": "logit", "kind": "logit", "layer": L, "pos": P - 1, "R": T, "Rc": V[1:]})
    add({"id": "start", "kind": "start", "layer": -1, "pos": 0, "R": rel["emb"][start].sum().item(),
         "Rc": [r["emb"][start].sum().item() for r in rels[1:]]})  # the template's first tokens' embeddings: the sink's share
    emb_share = torch.stack([r["emb"].abs() / abs(v) for r, v in zip(rels, V)]).max(0).values
    for p in range(P):
        if not start[p] and emb_share[p].item() >= NODE_MIN:
            add({"id": f"e{p}", "kind": "emb", "layer": -1, "pos": p, "R": rel["emb"][p].item(),
                 "Rc": [r["emb"][p].item() for r in rels[1:]], "token": toks[p], "reads": tread.get(int(ids[p]), {})})
    for site, rk, acts, cap_n, kind, pre in (("mlp", "neurons", rel["acts"], MAX_NEURONS, "neuron", "n"),
                                              ("attn", "attn", rel["yacts"], MAX_ATTN, "attn", "a")):
        share = torch.stack([r[rk].abs() / abs(v) for r, v in zip(rels, V)]).max(0).values * (~start)[None, :, None]
        sel = torch.nonzero(share >= NODE_MIN)
        sel = sel[share[sel[:, 0], sel[:, 1], sel[:, 2]].argsort(descending=True)][:cap_n]
        dkey = "direct_neurons" if site == "mlp" else "direct_attn"
        for l, p, n in sel.tolist():
            a = acts[l, p, n].item()
            u = tr.unit(site, l, n, a)
            node = {"id": f"{pre}{l}.{n}.{p}", "kind": kind, "layer": l, "unit": n, "pos": p, "R": rel[rk][l, p, n].item(),
                    "Rc": [r[rk][l, p, n].item() for r in rels[1:]], "act": a, **u, "reads": unit_reads(site, l, n, u["pole"]),
                    "direct": rel[dkey][l, n].item() if p == P - 1 else 0.0,
                    "direct_c": [r[dkey][l, n].item() if p == P - 1 else 0.0 for r in rels[1:]]}
            if site == "attn":
                node["look"] = look(cap, l, u["head"], p)
                node["delta"] = tr.delta[l]
            add(node)
    kept = {"neuron": {}, "attn": {}, "emb": {}}
    for nd in nodes:
        if nd["kind"] in ("neuron", "attn"):
            kept[nd["kind"]][(nd["layer"], nd["pos"], nd["unit"])] = nd["id"]
        elif nd["kind"] == "emb":
            kept["emb"][nd["pos"]] = nd["id"]
    edges, worst = {}, 0.0
    for nd in nodes:
        if nd["kind"] == "start" or nd["kind"] == "emb":
            continue
        ins_k, flows_start, flows_total = [], [], []
        for k, (cp, v) in enumerate(zip(caps, V)):
            if nd["kind"] == "logit":
                pos, cov, na, nn_ = torch.tensor([P - 1], device=tr.dev), cp["cov_T"][None], L, L
            elif nd["kind"] == "neuron":
                pos, cov = torch.tensor([nd["pos"]], device=tr.dev), tr.neuron_cov(cp, nd["layer"], nd["unit"], nd["pos"])
                na, nn_ = nd["layer"] + 1, nd["layer"]
            else:
                pos, cov = tr.attn_cov(cp, nd["layer"], nd["unit"], nd["pos"])
                na, nn_ = nd["layer"], nd["layer"]
            with torch.no_grad():
                src = tr.sources(cp, cov, pos, na, nn_)
            total = src["emb"].sum() + (src["attn"].sum() if na else 0) + (src["neurons"].sum() if nn_ else 0)
            mine = nd["R"] if k == 0 else nd["Rc"][k - 1]
            worst = max(worst, abs(total.item() - mine) / abs(v))
            st = start[pos]
            flows_start.append((src["emb"][st].sum() + (src["attn"][:, st].sum() if na else 0)
                                + (src["neurons"][:, st].sum() if nn_ else 0)).item())
            flows_total.append(total.item())
            pl = pos.tolist()
            where = {q: j for j, q in enumerate(pl)}
            ins = {kept["emb"][q]: src["emb"][j].item() for j, q in enumerate(pl) if q in kept["emb"]}
            for kind, n_l, name in (("neuron", nn_, "neurons"), ("attn", na, "attn")):
                for (l, q, n), nid in kept[kind].items():
                    if l < n_l and q in where:
                        ins[nid] = src[name][l, where[q], n].item()
            ins_k.append(ins)
        in_kept = [sum(ins.values()) for ins in ins_k]
        nd["in_kept"], nd["in_start"] = in_kept[0], flows_start[0]
        nd["in_rest"] = flows_total[0] - in_kept[0] - flows_start[0]
        nd["in_c"] = [[in_kept[k], flows_start[k], flows_total[k] - in_kept[k] - flows_start[k]] for k in range(1, K)]
        for nid in ins_k[0]:
            f = [ins_k[k][nid] for k in range(K)]
            if any(abs(x) >= FLOW_MIN * abs(v) for x, v in zip(f, V)):
                edges[(nid, nd["id"])] = {"src": nid, "dst": nd["id"], "flow": f[0], "flows": f[1:]}
        if any(abs(x) >= FLOW_MIN * abs(v) for x, v in zip(flows_start, V)):
            edges[("start", nd["id"])] = {"src": "start", "dst": nd["id"], "flow": flows_start[0], "flows": flows_start[1:]}
    del caps
    qk = qk_entries(tr, cap, rel, it, toks, qk_heads)
    roots_worst = 0.0
    # each node's split by the input token it comes from, as shares (``roots``; they sum to 1). The split is a property
    # of the node's activation, not of the target. Last: autograd.grad also accumulates into the retained gradients,
    # which nothing reads after this
    for nd in nodes:
        if nd["kind"] == "logit":
            nd["roots"] = (rel["emb"] / T).tolist()
            continue
        if nd["kind"] == "start":
            continue
        if nd["kind"] == "emb":
            nd["roots"] = [1.0 if q == nd["pos"] else 0.0 for q in range(P)]
            continue
        src = cap["a"] if nd["kind"] == "neuron" else cap["y"]
        x = src[nd["layer"]]
        (ge,) = torch.autograd.grad(x[0, nd["pos"], nd["unit"]], cap["emb"], retain_graph=True)
        r = (cap["emb"][0].detach() * ge[0]).sum(-1) / nd["act"]
        nd["roots"] = r.tolist()
        big = max([abs(nd["R"]) / abs(T)] + [abs(rc) / abs(v) for rc, v in zip(nd["Rc"], V[1:])])
        roots_worst = max(roots_worst, abs(r.sum().item() - 1) * big)
    out = {"qk": qk, "key": key(it), "item": {k: it.get(k) for k in ("task", "i", "q", "instr", "prefill", "answer", "distractor",
                                                                     "p_answer", "rank", "top", "set", "reply")},
           "T": T, "cands": cands, "toks": toks, "ids": ids.tolist(), "roles": roles, "nodes": nodes, "edges": list(edges.values()),
           "res": (rel["res"] / T).tolist(), "res_c": [(r["res"] / v).tolist() for r, v in zip(rels[1:], V[1:])],
           "check": worst, "check_roots": roots_worst,
           "heads_last": [[l, h, rel["heads"][l, P - 1, h].item() / T, look(cap, l, h, P - 1)]
                          for l, h in [divmod(k, tr.HMAX) for k in rel["heads"][:, P - 1].flatten().abs().topk(12).indices.tolist()]]}
    del cap, rel, rels
    if tr.dev == "mps":
        torch.mps.empty_cache()
    return out


def answer_positions(tr: Tracer, it: dict, toks: list[str]) -> tuple:
    """Where the answer and the distractor (or their lower-case forms) last stand in the prompt."""
    def last_at(word):
        w = word.strip().lower()
        hits = [q for q in range(len(toks) - 1) if toks[q].strip().lower() == w]
        return hits[-1] if hits else None
    return last_at(tr.tok.decode([it["answer_tok"]])), last_at(tr.tok.decode([it["distractor_tok"]]))


def qk_entries(tr: Tracer, cap: dict, rel: dict, it: dict, toks: list[str], n_heads: int) -> list:
    """For the softmax heads at the last position with the most relevant channels, why they look at the answer rather
    than the distractor: the QK split, the units that build the query and the two keys."""
    P = len(toks)
    pa, pb = answer_positions(tr, it, toks)
    if pa is None or pb is None:
        return []
    hl = {(l, h): k for k, (l, h) in enumerate(zip(tr.head_labels["layer"], tr.head_labels["head"]))} if hasattr(tr, "head_labels") else {}
    H = rel["heads"][tr.gated, P - 1]  # [softmax layers, HMAX]
    out = []
    for k in H.flatten().abs().topk(n_heads).indices.tolist():
        li, h = divmod(k, tr.HMAX)
        M = tr.gated[li]
        sp = tr.qk_split(cap, M, h, P - 1, pa, pb)
        entry = {"head": f"h{M}.{h}.{P - 1}", "R": H[li, h].item() / cap["T"], "margin": sp["margin"], "A_a": sp["A_a"],
                 "A_b": sp["A_b"], "pos_a": pa, "pos_b": pb, "writes": tr.head_labels["writes"][hl[(M, h)]] if (M, h) in hl else ""}
        for side, where in (("q", P - 1), ("ka", pa), ("kb", pb)):
            src = sp[side]
            flat = [("e", -1, -1, src["emb"][0].item())]
            for site, name, k_ in (("attn", "attn", 8), ("mlp", "neurons", 12)):
                if src[name] is not None:
                    v = src[name][:, 0]
                    width = v.shape[-1]
                    for j in v.flatten().abs().topk(min(k_, v.numel())).indices.tolist():
                        l, n = divmod(j, width)
                        flat.append((site, l, n, v[l, n].item()))
            flat.sort(key=lambda x: -abs(x[3]))
            lst = []
            for site, l, u, v in flat[:10]:
                if site == "e":
                    lst.append({"unit": "embedding", "v": v})
                    continue
                act = (cap["a"][l][0, where, u] if site == "mlp" else cap["y"][l][0, where, u]).item()
                e = tr.unit(site, l, u, act) if hasattr(tr, "labels") else {"name": f"L{l} {site}{u}"}
                lst.append({"unit": e["name"], "v": v, "fires": e.get("fires", ""), "writes": e.get("writes", "")})
            entry[side] = lst
            entry[side + "_total"] = (src["emb"].sum() + sum(src[n].sum() for n in ("attn", "neurons") if src[n] is not None)).item()
        out.append(entry)
        print(f"  QK {entry['head']}: looks at {toks[pa]!r}@{pa} {sp['A_a']:.2f} vs {toks[pb]!r}@{pb} {sp['A_b']:.2f}, margin "
              f"{sp['margin']:+.2f} (query side {entry['q_total']:+.2f}; keys {entry['ka_total']:+.2f} at the answer, "
              f"{entry['kb_total']:+.2f} at the distractor); query from " + ", ".join(f"{x['unit']} {x['v']:+.2f}" for x in entry["q"][:4]))
    return out


def graph(args) -> None:
    """One prompt's graph (``rest``: keys; default ``GRAPHS``). Writes ``graphs/<key>.json`` and prints the nodes with
    their labels."""
    todo = args.rest or GRAPHS
    tr = Tracer(args.device)
    its = all_items()
    (OUT / "graphs").mkdir(parents=True, exist_ok=True)
    for gk in todo:
        it = its[gk]
        g = build_graph(tr, it)
        (OUT / "graphs" / f"{gk}.json").write_text(json.dumps(g, ensure_ascii=False))
        T, toks, nodes = g["T"], g["toks"], g["nodes"]
        cnt = {k: sum(nd["kind"] == k for nd in nodes) for k in ("neuron", "attn", "emb")}
        print(f"\n=== {gk}: {it['q']!r} → {it['answer']!r} vs {it['distractor']!r}  T {T:+.2f}  {cnt['neuron']} neurons, "
              f"{cnt['attn']} attention neurons, {cnt['emb']} tokens, {len(g['edges'])} flows; logit's inflow from kept nodes "
              f"{nodes[0]['in_kept'] / T:.2f}; worst inflow check (any target) {g['check']:.1e}, roots {g['check_roots']:.1e}")
        print("  heads at the last position: " + ", ".join(f"L{l}h{h} {r:+.2f} ({'Δ' if l not in (3, 7, 11, 15, 19, 23, 27, 31) else 'σ'} "
                                                         f"{'/'.join(f'{toks[q]!r}{v:+.2f}' for q, v in lk[:2])})" for l, h, r, lk in g["heads_last"][:8]))
        for nd in sorted(nodes[2:], key=lambda x: -abs(x["R"]))[:50]:
            wh = f"@{nd['pos']:2d} {toks[nd['pos']]!r:12s}"
            if nd["kind"] in ("neuron", "attn"):
                extra = ""
                if nd["kind"] == "attn":
                    extra = f" h{nd['head']} reads " + "/".join(f"{toks[q]!r}{v:+.2f}" for q, v in nd["look"][:2])
                print(f"  {nd['R'] / T:+.3f}  {nd['name']:15s} {wh} a/top {nd['act'] / nd['act_top']:+.2f}{extra}  fires: {nd['fires'][:55]} | "
                      f"writes: {nd['writes'][:45]}")
            else:
                print(f"  {nd['R'] / T:+.3f}  token          {wh} reads as {', '.join(nd['reads'].get('write_R_z', [])[:5])}")
        print_sectors(g)


def sectors(g: dict) -> dict:
    """Each node's shares of every candidate's own logit, sorted into sectors: ``shared`` (what the answer and the
    distractor both draw on, which cancels in ``T``: the smaller of their two shares where they have the same sign),
    and ``separating`` (the answer's share minus the largest other candidate's)."""
    V = [c["V"] for c in g["cands"]]
    out = {}
    for nd in g["nodes"]:
        if nd["kind"] not in ("neuron", "attn", "emb", "start") or "Rc" not in nd:
            continue
        s = np.array(nd["Rc"]) / np.array(V)
        ad = s[:2]
        shared = ad.min() if (ad > 0).all() else ad.max() if (ad < 0).all() else 0.0
        out[nd["id"]] = {"shares": s, "shared": float(shared), "separating": float(s[0] - s[1:].max())}
    return out


def print_sectors(g: dict) -> None:
    """The candidates and the units each sector holds most of (``sectors``)."""
    if not g.get("cands"):
        return
    toks, by = g["toks"], {nd["id"]: nd for nd in g["nodes"]}
    print("  candidates (centred logit, its kept inflow, probability): " + ", ".join(
        f"{c['tok']!r} {c['V']:+.1f} ({by['logit']['in_c'][k][0] / c['V']:.2f}, p {c['p']:.3f})" for k, c in enumerate(g["cands"])))
    sec = sectors(g)
    names = "  ".join(f"{c['tok'].strip()[:7]:>7s}" for c in g["cands"])

    def row(nid):
        nd, x = by[nid], sec[nid]
        what = f"{nd['name']:14s}" if nd["kind"] in ("neuron", "attn") else f"{nd['kind'] if nd['kind'] == 'start' else 'token':14s}"
        label = nd.get("fires", "")[:60]
        return (f"    {what} @{nd['pos']:2d} {toks[nd['pos']]!r:14s} " + "  ".join(f"{v:+7.3f}" for v in x["shares"]) + f"   {label}")
    for title, keyf, k in (("shared: raising answer and distractor", lambda i: sec[i]["shared"], 12),
                           ("shared: lowering both", lambda i: -sec[i]["shared"], 6),
                           (f"separating {g['cands'][0]['tok']!r} from the rest", lambda i: sec[i]["separating"], 8)):
        print(f"  {title}{' ' * max(1, 34 - len(title))}{names}")
        for nid in sorted(sec, key=keyf, reverse=True)[:k]:
            if keyf(nid) > 0:
                print(row(nid))


# --------------------------------------------------------------------------------------------- the residual, read

@functools.cache
def lens_parts(dev: str) -> dict:
    """The penultimate R-lens (``J_out``, each layer's output to the penultimate layer's), the S-lens (``K_out``, the
    embeddings to each layer's output) and its polar factors (``metric.polar``), the kept tokens' unembedding rows, the
    final norm's scale and the kept tokens' centred embeddings: what reading a residual vector needs (findings §28)."""
    from neuron_lens import metric
    from neuron_lens.catalog import kept
    from neuron_lens.weights import tensors
    keep = kept(MODEL)
    nm = arch.names(MODEL)
    w = tensors(MODEL, sorted({nm["embed"], nm["unembed"]}))
    J = arch.lens(MODEL, "R_out", "home")
    K = arch.lens(MODEL, "S_out", "home")
    cache = OUT / "lens" / "polar_K_out.pt"
    if cache.exists():
        PK = torch.load(cache)
    else:
        cache.parent.mkdir(parents=True, exist_ok=True)
        PK = torch.stack([(metric.polar(K[l].to(dev)) @ K[l].to(dev)).cpu() for l in range(len(K))])
        torch.save(PK, cache)
    emb = arch.embed_rows(MODEL, w[nm["embed"]][keep])
    return {"keep": keep, "J": J, "PK": PK, "unembed": w[nm["unembed"]][keep].to(dev, torch.float16),
            "gamma": arch.final_scale(MODEL, dev), "emb": (emb - emb.mean(0)).to(dev, torch.float16)}


def read_residual(tr: Tracer, x: torch.Tensor, l: int, k: int = 5) -> dict:
    """The residual ``x`` ``[n, d]`` leaving layer ``l`` (``l = −1``: the embeddings; ``l = L − 1``: the model's output,
    read by the readout itself) through the R-lens (what it would make the model say: the top ``k`` tokens and their
    probabilities) and against the S-lens's footprints (which input tokens it looks as if were there: top ``k`` by
    cosine with the footprints, through the polar factor)."""
    from neuron_lens.readout import read
    lp = lens_parts(tr.dev)
    out = {}
    J = lp["J"][l].to(tr.dev) if 0 <= l < len(lp["J"]) else None
    if l >= 0:
        probs, ids = read(x.T, lp["unembed"], lp["gamma"], J, k=k)
        out["R"] = [[(tr.tok.decode([int(lp["keep"][i])]), round(float(p), 3)) for p, i in zip(pr, ix)] for pr, ix in zip(probs, ids)]
    PK = lp["PK"][l].to(tr.dev) if l >= 0 else None
    cov = (x @ PK) if PK is not None else x
    cov = cov / cov.norm(dim=-1, keepdim=True).clamp_min(1e-30)  # a position the graph wrote nothing to reads as zeros
    emb = lp["emb"]
    sc = (cov.half() @ emb.T).float() / emb.float().norm(dim=-1)[None]
    top = sc.topk(k, dim=-1)
    out["S"] = [[(tr.tok.decode([int(lp["keep"][i])]), round(float(v), 3)) for v, i in zip(vs, ix)]
                for vs, ix in zip(top.values.tolist(), top.indices.tolist())]
    return out


def lens(args) -> None:
    """The graphs' residual read at every layer and position (``rest``: keys; default every graph): entering each
    layer (the previous layer's output) and after the last, through the R-lens and against the S-lens's footprints
    (``read_residual``). The real residual, and beside it the part of it the graph's own units wrote there (their writes
    summed, up to that depth): what the circuit, rather than everything at that position, holds. Writes
    ``lens/<key>.json``."""
    tr = Tracer(args.device, labels=False)
    its = all_items()
    todo = args.rest or sorted(p.stem for p in (OUT / "graphs").glob("*.json"))
    for gk in todo:
        path = OUT / "graphs" / f"{gk}.json"
        g = json.loads(path.read_text())
        it = its[gk]
        ids, toks, roles = encode(tr.tok, it)
        cap = tr.run(ids, it["answer_tok"], it["distractor_tok"])
        P, L = len(toks), tr.L
        mine = torch.zeros(L + 1, P, tr.d, device=tr.dev)  # the graph's writes, cumulated: entering layer l
        with torch.no_grad():
            for nd in g["nodes"]:
                if nd["kind"] == "neuron":
                    w = cap["a"][nd["layer"]][0, nd["pos"], nd["unit"]] * tr.stack.layers[nd["layer"]].mlp.down_proj.weight[:, nd["unit"]]
                elif nd["kind"] == "attn":
                    w = cap["y"][nd["layer"]][0, nd["pos"], nd["unit"]] * tr.Wout[nd["layer"]][:, nd["unit"]]
                elif nd["kind"] == "emb":
                    mine[:, nd["pos"]] += cap["emb"][0, nd["pos"]]
                    continue
                else:
                    continue
                mine[nd["layer"] + 1:, nd["pos"]] += w
            reads = {"real": [], "graph": []}
            for l in range(L + 1):  # entering layer l = leaving layer l − 1
                x = cap["x1"][l] if l < L else cap["xf"][0].detach()
                reads["real"].append(read_residual(tr, x, l - 1))
                reads["graph"].append(read_residual(tr, mine[l], l - 1))
        (OUT / "lens").mkdir(parents=True, exist_ok=True)
        (OUT / "lens" / f"{gk}.json").write_text(json.dumps(reads, ensure_ascii=False))
        print(f"\n=== {gk}: {it['q']!r} → {it['answer']!r}")
        for l in (4, 8, 12, 16, 20, 24, 28, 32):
            for p in sorted({P - 1} | {nd["pos"] for nd in g["nodes"] if nd["kind"] == "emb" and roles[nd["pos"]] == "q"}):
                r, m = reads["real"][l], reads["graph"][l]
                print(f"  L{l:2d} @{p:2d} {toks[p]!r:12s} R {', '.join(t for t, _ in r['R'][p][:4]) if 'R' in r else '':40s} "
                      f"S {', '.join(t for t, _ in r['S'][p][:4]):40s} | graph's R {', '.join(t for t, _ in m['R'][p][:3]) if 'R' in m else ''}")
        del cap
        if args.device == "mps":
            torch.mps.empty_cache()


WRITE_Z = 10  # a unit writes or suppresses a token where its write's logit on it is this many σ from the vocabulary's mean


def writers(args) -> None:
    """Which units at the last position (from L19) write the answer or the distractor and which suppress them: each
    graph unit's write (its activation times its output column) read by the readout directly (the final norm's scale,
    no lens), as z over the vocabulary; a unit writes a token at ``z ≥ WRITE_Z`` and suppresses it at ``z ≤ −WRITE_Z``.
    Summed relevance of each group, and the largest of each. Weights only; reads the graphs."""
    from neuron_lens.weights import tensors
    nm = arch.names(MODEL)
    w = tensors(MODEL, [nm["unembed"], nm["norm"]])
    U = w[nm["unembed"]].float() * (1 + w[nm["norm"]].float())
    cols = {}

    def col(kind, l, n):
        name = (f"model.language_model.layers.{l}.mlp.down_proj.weight" if kind == "neuron" else
                f"model.language_model.layers.{l}.{'self_attn.o_proj' if l % 4 == 3 else 'linear_attn.out_proj'}.weight")
        if name not in cols:
            cols.clear()
            cols[name] = tensors(MODEL, [name])[name]
        return cols[name][:, n].float()
    its = all_items()
    groups = (("writes the answer", "a", 1), ("suppresses the answer", "a", -1), ("writes the distractor", "d", 1),
              ("suppresses the distractor", "d", -1))
    print(f"units at the last position from L19, by what their write does to the answer's and the distractor's logits "
          f"(|z| ≥ {WRITE_Z} over the vocabulary): Σ relevance / T (count)")
    print(f"{'graph':24s}" + "".join(f"{g[0]:>28s}" for g in groups))
    out = {}
    for path in sorted((OUT / "graphs").glob("*.json")):
        g = json.loads(path.read_text())
        it, T, P = its[path.stem], g["T"], len(g["toks"])
        tokn = {"a": it["answer_tok"], "d": it["distractor_tok"]}
        acc = {k[0]: [0.0, 0, None] for k in groups}
        units = sorted((nd for nd in g["nodes"] if nd["kind"] in ("neuron", "attn") and nd["pos"] == P - 1 and nd["layer"] >= 19),
                       key=lambda nd: (nd["kind"], nd["layer"]))
        for nd in units:
            lg = U @ (nd["act"] * col(nd["kind"], nd["layer"], nd["unit"]))
            z = (lg - lg.mean()) / lg.std()
            for name, t, sgn in groups:
                if sgn * z[tokn[t]] >= WRITE_Z:
                    a = acc[name]
                    a[0] += nd["R"] / T
                    a[1] += 1
                    if a[2] is None or abs(nd["R"]) > abs(a[2][1]):
                        a[2] = (nd["name"], nd["R"] / T, round(float(z[tokn[t]]), 1))
        out[path.stem] = acc
        print(f"{path.stem:24s}" + "".join(f"{acc[n][0]:+19.2f} ({acc[n][1]:2d})     " for n, *_ in groups))
    print("the largest of each (unit, R / T, z on the token):")
    for k, acc in out.items():
        print(f"  {k:22s} " + " | ".join(f"{acc[n][2][0]} {acc[n][2][1]:+.2f} z {acc[n][2][2]:+.0f}" if acc[n][2] else "—" for n, *_ in groups))
    (OUT / "writers.json").write_text(json.dumps(out, ensure_ascii=False))


# --------------------------------------------------------------------------------------------- ablation

class Ablate:
    """Zero chosen neurons (their activation) and attention neurons (their channel at the output projection's input) at
    chosen positions in the real model: no RelP, patterns free."""

    def __init__(self, tr: Tracer):
        self.tr, self.cut = tr, []

    def __enter__(self):
        tr, hooks = self.tr, []
        for l, lay in enumerate(tr.stack.layers):
            for kind, mod in (("n", lay.mlp.down_proj), ("a", tr.mix[l].out_proj if tr.delta[l] else tr.mix[l].o_proj)):
                sel = [(p, n) for k, ll, p, n in self.cut if k == kind and ll == l]
                if sel:
                    def hook(m, x, sel=sel):
                        y = x[0].clone()
                        for p, n in sel:
                            y[0, p, n] = 0
                        return (y,)
                    hooks.append(mod.register_forward_pre_hook(hook))
        self.hooks = hooks
        return self

    def __exit__(self, *exc):
        for h in self.hooks:
            h.remove()


def ablate(args) -> None:
    """The graphs' nodes removed from the real model. Alone: each of the 16 most relevant units, its change in ``T``
    against its linear prediction, ``−R``. Together: the ``k`` most positively relevant units, against ``k`` random
    units of the same kind at the same layers and positions (5 draws), and what the model then says. Writes
    ``ablate.json``."""
    tr = Tracer(args.device, labels=False)
    rng = np.random.default_rng(0)
    out = json.loads((OUT / "ablate.json").read_text()) if (OUT / "ablate.json").exists() and not args.force else {}
    its = all_items()
    for path in sorted((OUT / "graphs").glob("*.json")):
        if path.stem in out:
            continue
        g = json.loads(path.read_text())
        it = its[path.stem]
        ids, _, _ = encode(tr.tok, it)
        a, d = it["answer_tok"], it["distractor_tok"]

        def measure(cut):
            ab = Ablate(tr)
            ab.cut = cut
            with ab:
                lg = tr.logits(ids)
            return (lg[a] - lg[d]).item(), tr.tok.decode([int(lg.argmax())]), lg.softmax(-1)[a].item()
        T0, top0, p0 = measure([])
        units = sorted([nd for nd in g["nodes"] if nd["kind"] in ("neuron", "attn")], key=lambda nd: -abs(nd["R"]))

        def unit(nd):
            return ("n" if nd["kind"] == "neuron" else "a", nd["layer"], nd["pos"], nd["unit"])

        def rand(nd):
            return ("n" if nd["kind"] == "neuron" else "a", nd["layer"], nd["pos"], int(rng.integers(tr.f if nd["kind"] == "neuron" else tr.W)))
        alone = []
        for nd in units[:16]:
            dT, _, _ = measure([unit(nd)])
            alone.append({"id": nd["id"], "R": nd["R"], "dT": dT - T0})
        groups = []
        pos_units = [nd for nd in units if nd["R"] > 0]
        for k in (5, 10, 20, 40):
            sel = pos_units[:k]
            Tk, topk, pk = measure([unit(nd) for nd in sel])
            ctrl = [measure([rand(nd) for nd in sel])[0] for _ in range(5)]
            groups.append({"k": len(sel), "T": Tk, "top": topk, "p": pk, "R_sum": sum(nd["R"] for nd in sel), "random_T": ctrl})
        neg = [nd for nd in units if nd["R"] < 0][:10]
        Tn, topn, pn = measure([unit(nd) for nd in neg])
        r = np.corrcoef([x["R"] for x in alone], [-x["dT"] for x in alone])[0, 1]
        out[path.stem] = {"T": T0, "top": top0, "p": p0, "alone": alone, "groups": groups,
                          "negative": {"k": len(neg), "T": Tn, "top": topn, "p": pn}, "r_alone": r}
        print(f"{path.stem:18s} T {T0:+6.2f} ({top0!r}) | alone: r(R, −ΔT) {r:+.2f} | top-k positive removed: " +
              "  ".join(f"k{gr['k']} {gr['T']:+6.2f} ({gr['top']!r}) rand {np.mean(gr['random_T']):+6.2f}" for gr in groups) +
              f" | 10 negative removed {Tn:+6.2f}", flush=True)
        (OUT / "ablate.json").write_text(json.dumps(out, ensure_ascii=False, indent=1))


# --------------------------------------------------------------------------------------------- the order control

ORDER_NAMES = [("Tom", "Sam", "Ben"), ("Anna", "Lisa", "Mark"), ("Jack", "Kate", "Emma"), ("Paul", "Mary", "John")]
ORDER_ATTRS = {"height": ("taller", "shorter", "tallest", "shortest"), "age": ("older", "younger", "oldest", "youngest")}
ORDER_GRAPHS = ["order_00", "order_08", "order_12"]  # Tom, Sam, Ben, taller: told and asked the top; swapped, the top; swapped, the bottom


def order_items() -> list[dict]:
    """The tallest-or-last control: three names in a chain (A R B, B R C), told in order or with the two statements
    swapped, asked for either end: 2 attributes × 2 relations × 2 orders × 2 ends × 4 name sets. Told in order, the
    chain's top is named first and its bottom last; swapped (B R C, A R B), the top is the third name told, the bottom
    the second, and the last name told is always the middle one, never the answer."""
    suffix = json.loads(PROMPTS.read_text())["suffix"]
    out = []
    for attr, (up, down, most, least) in ORDER_ATTRS.items():
        for word, top_w, bot_w in ((up, most, least), (down, least, most)):
            for order in ("told", "swapped"):
                for end in ("top", "bottom"):
                    for A, B, C in ORDER_NAMES:
                        s1, s2 = f"{A} is {word} than {B}.", f"{B} is {word} than {C}."
                        text = f"{s1} {s2}" if order == "told" else f"{s2} {s1}"
                        ans, dis = (A, C) if end == "top" else (C, A)
                        k = len(out)
                        out.append({"task": "order", "i": k, "key": f"order_{k:02d}", "set": "order",
                                    "q": f"{text} Who is the {top_w if end == 'top' else bot_w}?", "instr": suffix,
                                    "prefill": "Answer:", "answer": " " + ans, "distractor": " " + dis, "middle": " " + B,
                                    "attr": attr, "rel": word, "order": order, "end": end, "names": [A, B, C]})
    return out


def order(args) -> None:
    """The order control: each prompt's answer against the other end and the middle name; for the six heads at the
    last position most relevant to T (their channels summed), where they read (each name's mentions: a softmax head's
    pattern, a DeltaNet head's mixing); and for the most relevant softmax heads, why they look at the answer rather than
    the other end (the QK split, summed over prompts by the unit that builds the query). Writes ``order/items.json`` and
    ``order/heads.json``; ``trace --set order`` then traces them."""
    tr = Tracer(args.device)
    (OUT / "order").mkdir(parents=True, exist_ok=True)
    rows, heads = [], []
    for it in order_items():
        ids, toks, roles = encode(tr.tok, it)
        a, d, m = (first_token(tr.tok, it[k]) for k in ("answer", "distractor", "middle"))
        lg = tr.logits(ids)
        names = torch.tensor([a, m, d])
        it.update(answer_tok=a, distractor_tok=d, middle_tok=m, T=(lg[a] - lg[d]).item(), T_middle=(lg[a] - lg[m]).item(),
                  p_answer=lg.softmax(-1)[a].item(), rank=int((lg > lg[a]).sum()), pick=["answer", "middle", "other end"][int(lg[names].argmax())],
                  top=[(tr.tok.decode([i]), round(v, 3)) for v, i in zip(*[x.tolist() for x in lg.softmax(-1).topk(3)])])
        rows.append(it)
        P = len(toks)

        def at(word):
            return [q for q in range(P - 1) if toks[q].strip() == word.strip() and roles[q] == "q"]
        pos = {"answer": at(it["answer"]), "other end": at(it["distractor"]), "middle": at(it["middle"])}
        cap = tr.run(ids, a, d)
        R = torch.stack([F.pad((y[0, -1] * y.grad[0, -1]).view(tr.nh[l], tr.hd[l]).sum(-1), (0, tr.HMAX - tr.nh[l]))
                         for l, y in enumerate(cap["y"])])  # [L, HMAX] at the last position
        for k in R.flatten().abs().topk(6).indices.tolist():
            l, h = divmod(k, tr.HMAX)
            row = cap["A"][l][h, -1]
            e = {"key": it["key"], "order": it["order"], "end": it["end"], "head": f"L{l}h{h}", "delta": tr.delta[l],
                 "R": R[l, h].item() / it["T"] if it["T"] else 0.0, "att": {name: float(row[ps].sum()) for name, ps in pos.items()}}
            heads.append(e)
        soft = R[tr.gated]
        for k in soft.flatten().abs().topk(3).indices.tolist():
            li, h = divmod(k, tr.HMAX)
            l = tr.gated[li]
            sp = tr.qk_split(cap, l, h, P - 1, pos["answer"][0], pos["other end"][0])
            qa, qn = sp["q"]["attn"][:, 0], sp["q"]["neurons"][:, 0]
            heads.append({"key": it["key"], "order": it["order"], "end": it["end"], "head": f"L{l}h{h}", "delta": False, "qk": True,
                          "R": R[l, h].item() / it["T"] if it["T"] else 0.0, "att": {name: float(cap["A"][l][h, -1, ps].sum()) for name, ps in pos.items()},
                          "margin": sp["margin"], "q_total": sp["q"]["emb"].sum().item() + qa.sum().item() + qn.sum().item(),
                          "q_attn": {tr.unit("attn", l2, n2, cap["y"][l2][0, -1, n2].item())["name"]: qa[l2, n2].item()
                                     for l2, n2 in [divmod(j, tr.W) for j in qa.flatten().abs().topk(6).indices.tolist()]},
                          "q_neurons": {tr.unit("mlp", l2, n2, cap["a"][l2][0, -1, n2].item())["name"]: qn[l2, n2].item()
                                        for l2, n2 in [divmod(j, tr.f) for j in qn.flatten().abs().topk(6).indices.tolist()]}})
        del cap
        if args.device == "mps":
            torch.mps.empty_cache()
        print(f"{it['key']} {it['order']:7s} {it['end']:6s} {it['q'][:70]!r:72s} picks {it['pick']:9s} T {it['T']:+6.2f} "
              f"vs middle {it['T_middle']:+6.2f}", flush=True)
    (OUT / "order" / "items.json").write_text(json.dumps(rows, ensure_ascii=False, indent=1))
    (OUT / "order" / "heads.json").write_text(json.dumps(heads, ensure_ascii=False))
    order_report(rows, heads)


def order_report(rows=None, heads=None) -> None:
    from collections import Counter
    rows = rows or json.loads((OUT / "order" / "items.json").read_text())
    heads = heads or json.loads((OUT / "order" / "heads.json").read_text())
    print("\ncondition (answer's place among the names told)      right  middle  other end   mean T   T vs middle")
    where = {("told", "top"): "first", ("told", "bottom"): "last", ("swapped", "top"): "third", ("swapped", "bottom"): "second"}
    for o in ("told", "swapped"):
        for e in ("top", "bottom"):
            sel = [r for r in rows if r["order"] == o and r["end"] == e]
            c = {k: sum(r["pick"] == k for r in sel) for k in ("answer", "middle", "other end")}
            print(f"  {o:8s} {e:7s} (answer told {where[o, e]:6s})                  {c['answer']:3d}/{len(sel)}  {c['middle']:5d}  {c['other end']:8d}"
                  f"   {np.mean([r['T'] for r in sel]):+6.2f}   {np.mean([r['T_middle'] for r in sel]):+6.2f}")
    for attr in ORDER_ATTRS:
        for rel in sorted({r["rel"] for r in rows if r["attr"] == attr}):
            sel = [r for r in rows if r["rel"] == rel]
            print(f"  {rel:8s} right {sum(r['pick'] == 'answer' for r in sel):2d}/{len(sel)}")
    for kind, test in (("DeltaNet", lambda h: h["delta"] and not h.get("qk")), ("softmax", lambda h: not h["delta"] and not h.get("qk")),
                       ("softmax, the three most relevant", lambda h: h.get("qk"))):
        print(f"\nthe most relevant heads at the last position, {kind}: reading each name's mentions (a DeltaNet head's mixing is signed), by condition")
        for o in ("told", "swapped"):
            for e in ("top", "bottom"):
                sel = [h for h in heads if h["order"] == o and h["end"] == e and test(h)]
                if not sel:
                    continue
                line = f"  {o:8s} {e:7s} n {len(sel):3d}  answer {np.mean([h['att']['answer'] for h in sel]):+.3f}  other end {np.mean([h['att']['other end'] for h in sel]):+.3f}" \
                       f"  middle {np.mean([h['att']['middle'] for h in sel]):+.3f}"
                if kind.startswith("softmax, the"):
                    line += f"   QK margin answer − other end {np.mean([h['margin'] for h in sel]):+.2f}"
                print(line)
        cnt = Counter(h["head"] for h in heads if test(h))
        print("  most frequent:", ", ".join(f"{k} ×{v}" for k, v in cnt.most_common(10)))
    print("\nwhat builds the softmax movers' queries' preference for the answer over the other end (summed over prompts and heads)")
    for o in ("told", "swapped"):
        for e in ("top", "bottom"):
            sel = [h for h in heads if h["order"] == o and h["end"] == e and h.get("qk")]
            acc = Counter()
            for h in sel:
                for u, v in {**h["q_attn"], **h["q_neurons"]}.items():
                    acc[u] += v / len(sel)
            print(f"  {o:8s} {e:7s} " + ", ".join(f"{u} {v:+.2f}" for u, v in sorted(acc.items(), key=lambda x: -abs(x[1]))[:8]))


# --------------------------------------------------------------------------------------------- free replies

FREE_TOKENS = 96
FREE_GRAPHS = ["free_recall_00", "free_multihop_02", "free_arithmetic_12", "free_logic_00", "free_theory_of_mind_08", "free_self_knowledge_00"]


def free(args) -> None:
    """Free replies: each question as a user would ask it (no format instruction, no prefill, "Answer yes or no."
    dropped), answered greedily with thinking off, up to ``FREE_TOKENS`` tokens. Writes ``free/items.json`` with each
    reply; ``free_locate`` then finds where it answers, and ``trace --set free`` traces it. IOI is left out: its prompt
    is already a free continuation."""
    tr = Tracer(args.device, labels=False)
    (OUT / "free").mkdir(parents=True, exist_ok=True)
    path = OUT / "free" / "items.json"
    done = {key(x): x for x in json.loads(path.read_text())} if path.exists() and not args.force else {}
    stop = {tr.tok.convert_tokens_to_ids("<|im_end|>"), tr.tok.eos_token_id}
    rows = []
    for it in checked():
        if it["task"] == "ioi":
            continue
        k = f"free_{it['task']}_{it['i']:02d}"
        if k in done:
            rows.append(done[k])
            continue
        q = it["q"].replace(" Answer yes or no.", "")
        hid = tr.tok(chat_head(tr.tok, q), add_special_tokens=False)["input_ids"]
        with torch.no_grad():
            out = tr.lm.generate(torch.tensor([hid], device=tr.dev), attention_mask=torch.ones(1, len(hid), dtype=torch.long, device=tr.dev),
                                 max_new_tokens=FREE_TOKENS, do_sample=False, pad_token_id=tr.tok.eos_token_id)
        gen = out[0, len(hid):].tolist()
        cut = [j for j, t in enumerate(gen) if t in stop]
        gen = gen[:cut[0]] if cut else gen
        reply = tr.tok.decode(gen)
        rows.append({"task": it["task"], "i": it["i"], "key": k, "set": "free", "q": q, "instr": "", "reply": reply, "constrained": key(it)})
        path.write_text(json.dumps(rows, ensure_ascii=False, indent=1))
        print(f"{k:26s} {reply.replace(chr(10), ' ⏎ ')[:140]!r}", flush=True)
    path.write_text(json.dumps(rows, ensure_ascii=False, indent=1))


# By hand, after reading every reply: which of the answer's appearances answers (0-based), where the first that isn't a
# restated sentence is a restated chain, working or a name; and the replies left out.
FREE_AT = {"free_arithmetic_03": 1, "free_logic_00": 3, "free_logic_01": 3, "free_logic_02": 2, "free_logic_03": 3, "free_logic_08": 1}
FREE_SKIP = {"free_logic_06": "the answer is the first digit of a number (74), which the search for a whole number skips",
             "free_logic_07": "the answer is the first digit of a number (38), which the search for a whole number skips",
             "free_theory_of_mind_00": "the reply stops before it answers"}


def _plain(text: str) -> str:
    import re
    text = re.sub(r"[*_`$]", "", text.lower())
    text = re.sub(r"^\s*(\d+\.|[-•])\s*", "", text)
    return re.sub(r"\s+", " ", text).strip(" .,:;!?\"'")


def free_locate(args) -> None:
    """Where each free reply answers: the answer's appearances in the reply, less those inside a sentence that only
    restates the question (its plain text a part of the question's), or the one ``FREE_AT`` names. The reply is
    tokenized again, and the prefix up to that appearance kept only if the model's own greedy pick there is the answer's
    token, so the prefix is the one it generated. Rewrites ``free/items.json`` and prints each answer in context."""
    import re
    tr = Tracer(args.device, labels=False)
    path = OUT / "free" / "items.json"
    rows = json.loads(path.read_text())
    main = {key(it): it for it in checked()}
    for row in rows:
        it = main[row["constrained"]]
        reply, q = row["reply"], row["q"]
        ans = it["answer"].strip()
        if ans.isdigit():
            extra = it["prefill"][len("Answer:"):].strip()
            occ = [m.start() + len(extra) for m in re.finditer(rf"(?<!\d){extra}{ans}(?!\d)", reply)]
        else:
            occ = [m.start() for m in re.finditer(rf"\b{re.escape(ans)}\b", reply, flags=re.I)]
            if ans in ("Yes", "No"):  # a yes or a no answers only where it opens a sentence ("No, I don't…"), not "there is no…"
                occ = [c for c in occ if (c == 0 or re.search(r"[.!?\n]\s*$", reply[:c])) and re.match(r"(yes|no)\b[,.!]", reply[c:], flags=re.I)]
        plainq = _plain(q)
        spans = [(m.start(), m.end()) for m in re.finditer(r"[^\n.!?]+[.!?]?", reply)]

        def restated(c):
            for a, b in spans:
                if a <= c < b:
                    seg = _plain(reply[a:b])
                    return len(seg) >= 10 and seg in plainq
            return False
        keep = [c for c in occ if not restated(c)]
        for x in ("skip", "reason", "gen"):
            row.pop(x, None)
        if row["key"] in FREE_AT:
            keep = occ[FREE_AT[row["key"]]:FREE_AT[row["key"]] + 1]
        if row["key"] in FREE_SKIP:
            row.update(skip=True, reason=FREE_SKIP[row["key"]])
            print(f"{row['key']:28s} skip: {row['reason']}")
            continue
        if not keep:
            row.update(skip=True, reason="the answer is not in the reply" if not occ else "the answer only restates the question")
            print(f"{row['key']:28s} skip: {row['reason']}   {reply.replace(chr(10), ' ⏎ ')[:120]!r}")
            continue
        char = keep[0]
        hid = tr.tok(chat_head(tr.tok, q), add_special_tokens=False)["input_ids"]
        enc = tr.tok(reply, return_offsets_mapping=True, add_special_tokens=False)
        ids, offs = enc["input_ids"], enc["offset_mapping"]
        j = next((k for k, (a, b) in enumerate(offs) if a <= char < b), None)
        piece = reply[offs[j][0]:offs[j][1]] if j is not None else ""
        lead = piece[:len(piece) - len(piece.lstrip())]
        if j is None or offs[j][0] + len(lead) != char:
            row.update(skip=True, reason=f"the answer starts inside the token {piece!r}")
            print(f"{row['key']:28s} skip: {row['reason']}")
            continue
        word = reply[char:char + len(ans)]
        dis = it["distractor"].strip()
        if not ans.isdigit():
            dis = (dis[0].upper() if word[0].isupper() else dis[0].lower()) + dis[1:]
        a_tok, d_tok = ids[j], first_token(tr.tok, lead + dis)
        lg = tr.logits(torch.tensor(hid + ids[:j]))
        p = lg.softmax(-1)
        greedy = int(lg.argmax()) == a_tok
        row.update(gen=ids[:j], at=j, answer_tok=a_tok, distractor_tok=d_tok, answer=tr.tok.decode([a_tok]), distractor=tr.tok.decode([d_tok]),
                   T=(lg[a_tok] - lg[d_tok]).item(), p_answer=p[a_tok].item(), rank=int((lg > lg[a_tok]).sum()), prefill="", greedy=greedy,
                   occurrence=occ.index(char), n_occ=len(occ), char=char,
                   top=[(tr.tok.decode([i]), round(v, 3)) for v, i in zip(*[x.tolist() for x in p.topk(3)])])
        if not greedy:
            row.update(skip=True, reason="tokenized again, the reply's prefix isn't what the model generated")
        ctx = (reply[max(0, char - 60):char] + "⟦" + reply[char:char + len(ans)] + "⟧" + reply[char + len(ans):char + len(ans) + 25]).replace("\n", " ⏎ ")
        print(f"{row['key']:28s} {occ.index(char)}/{len(occ)} tok {j:3d} T {row['T']:+6.2f}{'' if greedy else ' NOT GREEDY'}  …{ctx}", flush=True)
    path.write_text(json.dumps(rows, ensure_ascii=False, indent=1))


FREE_PARTS = ("start", "content", "template", "generated", "last")


def free_compare(args) -> None:
    """Free replies against their constrained traces: where in the reply the answer comes, how much of T the model's
    own words carry by depth, and how alike the two traces' units are (centred cosine by band, against other prompts of
    the same kind traced constrained). Writes ``free/compare.json``."""
    frees = json.loads((OUT / "free" / "items.json").read_text())
    main = {key(r["item"]): r for r in loaded()}
    tasks = list(dict.fromkeys(r["item"]["task"] for r in main.values()))
    fr = {x["key"]: torch.load(OUT / "free" / "traces" / f"{x['key']}.pt", weights_only=False) for x in frees
          if not x.get("skip") and (OUT / "free" / "traces" / f"{x['key']}.pt").exists()}
    keys_m, keys_f = list(main), list(fr)
    Vm, band_layer = unit_vectors([main[k] for k in keys_m])
    Vm = Vm / Vm.sum(1, keepdim=True)
    Vf, _ = unit_vectors([fr[k] for k in keys_f])
    Vf = Vf / Vf.sum(1, keepdim=True)
    mean = torch.cat([Vm, Vf]).mean(0)
    out = {"prompts": [], "bands": {}}
    for x in frees:
        e = {k: x.get(k) for k in ("key", "task", "i", "q", "reply", "at", "T", "p_answer", "skip", "reason", "constrained", "answer", "distractor",
                                   "char", "occurrence", "n_occ")}
        if x["key"] in fr:
            r = fr[x["key"]]
            part = ["start" if q == "pre" else "content" if q == "q" else "generated" if q == "prefill" else "last" if q == "last" else "template"
                    for q in r["roles"]]
            e["flow"] = {pt: (r["res"][:, torch.tensor([y == pt for y in part])].sum(1) / r["T"]).tolist() for pt in FREE_PARTS}
            e["T_constrained"] = main[x["constrained"]]["T"]
        out["prompts"].append(e)
    for name, lo, hi in BANDS:
        m = (band_layer >= lo) & (band_layer < hi)
        A = Vm[:, m] - mean[m]
        B = Vf[:, m] - mean[m]
        A = A / A.norm(dim=1, keepdim=True)
        B = B / B.norm(dim=1, keepdim=True)
        S = B @ A.T  # free × constrained
        same, kind, other = [], [], []
        for a, kf in enumerate(keys_f):
            c, t = fr[kf]["item"]["constrained"], fr[kf]["item"]["task"]
            for b, km in enumerate(keys_m):
                (same if km == c else kind if main[km]["item"]["task"] == t else other).append(S[a, b].item())
        out["bands"][name] = {"same": float(np.mean(same)), "kind": float(np.mean(kind)), "other": float(np.mean(other))}
    (OUT / "free" / "compare.json").write_text(json.dumps(out, ensure_ascii=False))
    print(f"{len(frees)} free replies, {len(fr)} traced")
    print(f"{'kind':15s} found  right  answer at token (median)  T free / constrained   on its own words L19 / L27   last L27")
    for t in tasks:
        ps = [e for e in out["prompts"] if e["task"] == t]
        tr_ = [e for e in ps if "flow" in e]
        if not ps:
            continue
        if not tr_:
            print(f"{t:15s} {0:5d}/{len(ps)}")
            continue
        print(f"{t:15s} {len(tr_):5d}/{len(ps)} {sum(e['T'] > 0 for e in tr_):5d}  {np.median([e['at'] for e in tr_]):10.0f}"
              f"            {np.mean([e['T'] for e in tr_]):6.1f} / {np.mean([e['T_constrained'] for e in tr_]):5.1f}"
              f"              {np.mean([e['flow']['generated'][19] for e in tr_]):5.2f} / {np.mean([e['flow']['generated'][27] for e in tr_]):5.2f}"
              f"     {np.mean([e['flow']['last'][27] for e in tr_]):5.2f}")
    print("units, free against constrained (centred cosine): the same question / other questions of its kind / other kinds")
    for name, *_ in BANDS:
        b = out["bands"][name]
        print(f"  {name:12s} {b['same']:+.2f} / {b['kind']:+.2f} / {b['other']:+.2f}")


# --------------------------------------------------------------------------------------------- where a choice is made

DECIDE = ["order_00", "order_08", "order_12", "ioi_00", "logic_00", "self_knowledge_00"]


def decide(args) -> None:
    """Where a softmax head's choice is made: for each graph (``rest``, default ``DECIDE``; ``key@hM.h.p`` names the
    head), the softmax head at the last position that most prefers the answer's position over the distractor's (from
    the graph's QK splits) has its score margin traced instead of T. The residual's relevance to the margin by depth and
    position (it sums to the margin at every cut below the head's layer) and the most relevant units. Writes
    ``decide.json``."""
    tr = Tracer(args.device)
    its = all_items()
    path = OUT / "decide.json"
    out = json.loads(path.read_text()) if path.exists() and not args.force else {}
    for name in args.rest or DECIDE:
        gk, _, chosen = name.partition("@")
        g = json.loads((OUT / "graphs" / f"{gk}.json").read_text())
        if not g.get("qk"):
            continue
        best = dict(max(g["qk"], key=lambda q: q["A_a"] - q["A_b"]))
        if chosen:
            best["head"] = chosen
        M, h, p = (int(x) for x in best["head"][1:].split("."))
        it = its[gk]
        ids, toks, roles = encode(tr.tok, it)
        cap = tr.run(ids, it["answer_tok"], it["distractor_tok"], choice=(M, h, p, best["pos_a"], best["pos_b"]))
        margin = cap["T"]
        best["A_a"], best["A_b"] = cap["A"][M][h, p, best["pos_a"]].item(), cap["A"][M][h, p, best["pos_b"]].item()
        res = torch.stack([(x[0] * x.grad[0]).sum(-1) for x in cap["x1g"][:M + 1]])  # [M + 1, P]
        units = []
        for site, R, A in (("mlp", torch.stack([a[0].detach() * a.grad[0] for a in cap["a"][:M]]), torch.stack([a[0].detach() for a in cap["a"][:M]])),
                           ("attn", torch.stack([y[0].detach() * y.grad[0] for y in cap["y"][:M]]), torch.stack([y[0].detach() for y in cap["y"][:M]]))):
            width = R.shape[-1]
            for k in R.flatten().abs().topk(30 if site == "mlp" else 20).indices.tolist():
                l, rest = divmod(k, R.shape[1] * width)
                q, n = divmod(rest, width)
                e = tr.unit(site, l, n, A[l, q, n].item())
                u = {"unit": e["name"], "id": f"{'n' if site == 'mlp' else 'a'}{l}.{n}.{q}", "pos": q, "R": R[l, q, n].item() / margin,
                     "fires": e["fires"], "writes": e["writes"]}
                if site == "attn":
                    u["look"] = look(cap, l, e["head"], q)
                units.append(u)
        units.sort(key=lambda u: -abs(u["R"]))
        emb = (cap["emb"][0] * cap["emb"].grad[0]).sum(-1)
        out[name] = {"head": best["head"], "pos_a": best["pos_a"], "pos_b": best["pos_b"], "margin": margin, "A_a": best["A_a"], "A_b": best["A_b"],
                     "res": (res / margin).tolist(), "emb": (emb / margin).tolist(), "units": units[:36], "toks": toks, "roles": roles,
                     "check": (emb.sum().item() - margin) / abs(margin)}
        print(f"\n=== {name}: why {best['head']} looks at {toks[best['pos_a']]!r} rather than {toks[best['pos_b']]!r}: margin {margin:+.2f}, "
              f"embedding sum {emb.sum().item():+.2f}")
        for L_ in sorted({0, M // 3, M // 2, 2 * M // 3, M}):
            r = res[L_] / margin
            top = r.abs().topk(5).indices.tolist()
            print(f"   entering L{L_:2d}: " + ", ".join(f"{toks[q]!r}@{q} {r[q]:+.2f}" for q in top))
        for u in units[:16]:
            extra = (" reads " + "/".join(f"{toks[q]!r}{v:+.2f}" for q, v in u["look"][:2])) if "look" in u else ""
            print(f"   {u['R']:+.3f}  {u['unit']:15s} @{u['pos']:2d} {toks[u['pos']]!r:12s}{extra} {unit_label(u)[:70]}")
        del cap
        if args.device == "mps":
            torch.mps.empty_cache()
        path.write_text(json.dumps(out, ensure_ascii=False))


# --------------------------------------------------------------------------------------------- the page's data

NAMES = {"recall": "Recall", "arithmetic": "Arithmetic", "multihop": "Two-hop recall", "logic": "Logic",
         "theory_of_mind": "Theory of mind", "self_knowledge": "Self-knowledge", "metacognition": "Knowing what it knows",
         "ioi": "Who gets the drink (IOI)", "translation": "Translation", "sentiment": "Sentiment", "order": "Tallest or last"}


def page(args) -> None:
    """The page (``rest``: the folder to write to): the viewer (``task_circuits_page.html``) and its data,
    ``overview.json`` (each kind's residual flow and throughput, the similarity of kinds by band, the Yes/No control,
    the prompts) and ``graphs.json`` (the traced prompts with their reads, roots, lens reads, QK splits, ablations and
    representation graphs)."""
    dest = Path(args.rest[0]) if args.rest else OUT / "page"
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "index.html").write_text((Path(__file__).parent / "task_circuits_page.html").read_text())
    cmp_ = json.loads((OUT / "compare.json").read_text())
    tasks, ps = cmp_["tasks"], cmp_["prompts"]

    def agg(sel, fn):
        return (sum(np.array(fn(p)) * p["T"] for p in sel) / sum(p["T"] for p in sel)).round(4).tolist()
    by = {t: [p for p in ps if p["task"] == t and p["ok"]] for t in tasks}
    ov = {"tasks": [{"key": t, "name": NAMES[t], "n": len([p for p in ps if p["task"] == t]), "ok": len(by[t])} for t in tasks],
          "bands": cmp_["bands"], "flow": {t: {part: agg(by[t], lambda p: p["flow"][part]) for part in PARTS} for t in tasks},
          "mlp": {t: agg(by[t], lambda p: p["mlp"]) for t in tasks}, "attn": {t: agg(by[t], lambda p: p["attn"]) for t in tasks},
          "prompts": [{"task": p["task"], "i": p["i"], "q": p["q"], "answer": p["answer"], "distractor": p["distractor"],
                       "T": round(p["T"], 2), "p": round(p["p"], 3), "ok": p["ok"], "pc": [round(v, 2) for v in pc[:2]]}
                      for p, pc in zip(ps, cmp_["pca"])], "pca_var": cmp_["pca_var"][:2], "yesno": cmp_["yesno"]}
    idx = {t: [k for k, p in enumerate(ps) if p["task"] == t and p["ok"]] for t in tasks}
    ov["sims"] = {}
    for band in ("association", "motor"):
        S = np.array(cmp_["sims"][band])
        M = np.zeros((len(tasks), len(tasks)))
        for a, ta in enumerate(tasks):
            for b, tb in enumerate(tasks):
                blk = S[np.ix_(idx[ta], idx[tb])]
                M[a, b] = (blk.sum() - np.trace(blk)) / (blk.size - len(idx[ta])) if a == b else blk.mean()
        ov["sims"][band] = M.round(3).tolist()
    abl = json.loads((OUT / "ablate.json").read_text()) if (OUT / "ablate.json").exists() else {}
    if (OUT / "order" / "items.json").exists():
        rows = json.loads((OUT / "order" / "items.json").read_text())
        conds = []
        for o in ("told", "swapped"):
            for e in ("top", "bottom"):
                sel = [r for r in rows if r["order"] == o and r["end"] == e]
                conds.append({"order": o, "end": e, "n": len(sel), "right": sum(r["pick"] == "answer" for r in sel),
                              "T": float(np.mean([r["T"] for r in sel])), "T_middle": float(np.mean([r["T_middle"] for r in sel])),
                              "example": next(r["q"] for r in sel if r["names"][0] == "Tom" and r["rel"] == "taller")})
        ov["order"] = {"conds": conds, "n": len(rows)}
    if (OUT / "free" / "compare.json").exists():
        fc = json.loads((OUT / "free" / "compare.json").read_text())
        ov["free"] = {"bands": fc["bands"], "prompts": [{k: (round(v, 3) if isinstance(v, float) else v) for k, v in e.items() if k != "flow"}
                                                        for e in fc["prompts"]]}
    if (OUT / "decide.json").exists():
        ov["decide"] = {k: {**{x: v[x] for x in ("head", "pos_a", "pos_b", "margin", "A_a", "A_b", "toks", "roles")},
                            "res": [[round(x, 3) for x in row] for row in v["res"]],
                            "units": [{**u, "R": round(u["R"], 4)} for u in v["units"][:24]]}
                        for k, v in json.loads((OUT / "decide.json").read_text()).items()}
    if (OUT / "rep" / "recur.json").exists():
        ov["recur"] = [{**{k: x[k] for k in ("graphs", "tasks", "n", "size", "shared", "reads", "roots") if k in x},
                        "members": [{k: m[k] for k in ("graph", "id", "size", "layers")} for m in x["members"]]}
                       for x in json.loads((OUT / "rep" / "recur.json").read_text())]
    (dest / "overview.json").write_text(json.dumps(ov, ensure_ascii=False, separators=(",", ":")).replace("�", ""))
    graphs = []
    for gk in GRAPHS + ORDER_GRAPHS + FREE_GRAPHS:
        path = OUT / "graphs" / f"{gk}.json"
        if not path.exists():
            continue
        g = json.loads(path.read_text())
        T = g["T"]
        Vc = [c["V"] for c in g.get("cands", [])]
        nodes = []
        for nd in g["nodes"]:
            x = {"id": nd["id"], "k": nd["kind"][0], "l": nd["layer"], "p": nd["pos"], "R": None if nd["R"] is None else round(nd["R"] / T, 4)}
            if "Rc" in nd:  # each candidate's share: of that candidate's own centred logit
                x["Rc"] = [round(r / v, 4) for r, v in zip(nd["Rc"], Vc)]
            if nd["kind"] in ("neuron", "attn"):
                x.update(u=nd["unit"], s=nd["pole"], a=round(nd["act"] / nd["act_top"], 2), fires=nd["fires"], writes=nd["writes"],
                         d=round(nd["direct"] / T, 4), reads=nd["reads"], name=nd["name"])
                if nd["kind"] == "attn":
                    x.update(h=nd["head"], look=nd["look"], delta=nd["delta"])
            elif nd["kind"] == "emb":
                x.update(reads=nd["reads"])
            if "roots" in nd:
                x["roots"] = [round(v, 4) for v in nd["roots"]]
            if "in_kept" in nd:
                x.update(ik=round(nd["in_kept"] / T, 4), ist=round(nd["in_start"] / T, 4), ir=round(nd["in_rest"] / T, 4))
            nodes.append(x)
        rep = OUT / "rep" / f"{gk}.json"
        graphs.append({"key": gk, "task": g["item"]["task"], "set": g["item"].get("set") or "constrained", "name": NAMES[g["item"]["task"]],
                       "q": g["item"]["q"], "instr": g["item"]["instr"], "reply": g["item"].get("reply"), "prefill": g["item"]["prefill"],
                       "answer": g["item"]["answer"], "distractor": g["item"]["distractor"], "T": round(T, 2), "p": round(g["item"]["p_answer"], 3),
                       "top": g["item"]["top"][:3], "toks": g["toks"], "roles": g["roles"], "nodes": nodes,
                       "edges": [[e["src"], e["dst"], round(e["flow"] / T, 4)] + ([[round(f / v, 4) for f, v in zip(e["flows"], Vc)]] if "flows" in e else [])
                                 for e in g["edges"]], "qk": g.get("qk", []),
                       "cands": [{"tok": c["tok"], "p": round(c["p"], 4), "rank": c["rank"], "V": round(c["V"], 2)} for c in g.get("cands", [])],
                       "res": [[round(v, 3) for v in row] for row in g["res"]],
                       "res_c": [[[round(v, 3) for v in row] for row in rc] for rc in g.get("res_c", [])],
                       "lens": json.loads((OUT / "lens" / f"{gk}.json").read_text()) if (OUT / "lens" / f"{gk}.json").exists() else None,
                       "rep": json.loads(rep.read_text()) if rep.exists() else None,
                       "ablate": {k: abl[gk][k] for k in ("groups", "r_alone", "negative", "alone")} if gk in abl else None})
    (dest / "graphs.json").write_text(json.dumps(graphs, ensure_ascii=False, separators=(",", ":")).replace("�", ""))
    print(f"wrote {dest}: overview {(dest / 'overview.json').stat().st_size / 1e3:.0f} kB, graphs {(dest / 'graphs.json').stat().st_size / 1e3:.0f} kB")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("check", "trace", "compare", "graph", "lens", "writers", "ablate", "page", "order", "free", "free_locate",
                                     "free_compare", "decide"))
    ap.add_argument("rest", nargs="*")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "mps")
    ap.add_argument("--force", action="store_true", help="trace, ablate: redo prompts already done")
    ap.add_argument("--set", default="main", choices=("main", "order", "free"), help="trace: which prompts")
    args = ap.parse_args()
    globals()[args.what](args)


if __name__ == "__main__":
    main()
