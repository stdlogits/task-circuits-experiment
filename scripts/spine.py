"""The residual as the spine of Qwen3.5-9B (exploratory): what it says at every layer and position, through the R- and
S-lens, and which units make it say that.

The residual entering layer ``i`` at a position (cut ``i``; cut 0 is the embedding, cut ``L`` the model's output) is
the sum of what has been written there: the token's embedding and the write of every earlier unit at that position (a
neuron's activation times its down-projection column, an attention neuron's times its output-projection column). A
lens read of it, with the norm's scale held at its value, is linear in it, so it splits exactly over those writes:

- R (what the residual would make the model say): token ``t``'s centred logit, ``(u_t − ū) · γ ⊙ J x · rsqrt(mean
  (J x)²)``, ``J`` the R-lens from the previous layer's output to the penultimate layer's, the readout itself at the
  output (and no read of the embedding);
- S (which input tokens the residual looks as if were there): its cosine with ``t``'s centred embedding through the
  S-lens's polar factor, ``(x Π) · ê_t / |x Π|`` (``Π`` the identity at the embedding).

From one cut to the next a read changes by what the layer wrote, read at the new cut, and by *drift*: what was already
there, read again by the next cut's lens and norm. At every layer and position ``spine`` records the reads, what the
layer's mixer and MLP wrote (each read alone at the new cut), and its *events* (the tokens near the top of either cut
whose read rose or fell most), each split into drift, mixer, MLP, the units that wrote most of it and the heads (a
head's channels summed; where it looks from the position, its pattern). For the units
that write most, it splits what they read: the activation over the embedding and the earlier writes at the positions
they read (``Tracer.neuron_cov``/``attn_cov`` per activation: their own nonlinearity under RelP's identity and half
rules, the norms and what decides where a mixer reads held), exact as well.

Nothing here is traced from the answer: the spine is what the model holds, whether or not the answer uses it.
Parts: ``run [keys]`` writes ``data/task_circuits/spine/<key>.json`` and prints a report; ``page`` writes the
viewer and its data beside the circuits page.
"""
import argparse
import json
import sys
from pathlib import Path

import torch
import torch.nn.functional as F
from neuron_lens import query_neurons as qn
from neuron_lens.rules import delta_parts

sys.path.insert(0, str(Path(__file__).parent))
import task_circuits as tc  # noqa: E402

OUT = tc.OUT / "spine"
TOP = 8  # tokens kept per read
TOPN = 30  # a cell's events are chosen among each cut's top this many tokens
UP, DOWN = 6, 3  # events a cell keeps: rises and falls
UNITS = 6  # units kept per event
SPLIT_EVENTS, SPLIT_UNITS = {"R": 3, "S": 2}, 2  # whose reads are split: the top units of each cell's top events
HEADS = 4  # heads kept per event, by their channels' summed part of it
SRC_POS = 2  # an attention neuron's sources are split at this many of the positions it reads most
SRC = 8  # sources kept per read
JOB_ROWS = 1024  # covectors split over their sources in one pass
SLOTS, WRITERS = 3, 3  # a DeltaNet attention neuron's top query neurons, and each one's top writers
DEFAULT = ["recall_00", "order_00"]
THINK_TOKENS = 512  # a thinking-on reply's tokens, at most


def uid(site: str, l: int, n: int) -> str:
    return f"{'a' if site == 'attn' else 'n'}{l}.{n}"


class Lens:
    """The R- and S-lens as linear reads of a cut, their norms held per position."""

    def __init__(self, tr: tc.Tracer):
        lp = tc.lens_parts(tr.dev)
        self.tr, self.keep = tr, lp["keep"]
        self.J = [j.to(tr.dev) for j in lp["J"]]  # J[l]: layer l's output to the penultimate layer's; l = 0..L−2
        self.PK = lp["PK"]  # [L, d, d] on the CPU: moved per layer
        U = lp["unembed"].float()
        self.U = (U - U.mean(0))  # [V, d] centred
        self.g = lp["gamma"].float()
        E = lp["emb"].float()
        self.E = E / E.norm(dim=-1, keepdim=True)  # [V, d] centred, unit rows
        self.Uh, self.Eh = self.U.half(), self.E.half()
        self._pk = {}
        self.names = None

    def name(self, i: int) -> str:
        if self.names is None:
            self.names = [self.tr.tok.decode([int(k)]) for k in self.keep]
        return self.names[i]

    def pk(self, i: int) -> torch.Tensor | None:
        """S at cut i: the polar-factored S-lens of layer i − 1's output (None at the embedding)."""
        if i == 0:
            return None
        if i not in self._pk:  # the two cuts a layer reads, kept on the device
            self._pk = {k: v for k, v in self._pk.items() if k in (i - 1, i + 1)}
            self._pk[i] = self.PK[i - 1].to(self.tr.dev).float()
        return self._pk[i]

    def r_map(self, i: int, v: torch.Tensor) -> torch.Tensor:
        """``[n, d]``: R's linear part at cut i, before the norm (J, or the readout's identity at the output)."""
        L = self.tr.L
        return v @ self.J[i - 1].T if i < L else v

    def s_map(self, i: int, v: torch.Tensor) -> torch.Tensor:
        P = self.pk(i)
        return v if P is None else v @ P

    def scale(self, kind: str, i: int, x: torch.Tensor) -> torch.Tensor:
        """``[P]``: the held norm of cut i's read: R's rsqrt(mean (J x)²), S's 1/|x Π|."""
        if kind == "R":
            z = self.r_map(i, x)
            return torch.rsqrt(z.pow(2).mean(-1) + self.tr.eps)
        return 1 / self.s_map(i, x).norm(dim=-1).clamp_min(1e-30)

    def scores(self, kind: str, i: int, v: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        """``[n, V]``: the read of vectors ``v`` ``[n, d]`` at cut i, scaled by ``s`` ``[n]`` (the cut's held norm)."""
        if kind == "R":
            z = self.r_map(i, v) * self.g * s[:, None]
            return (z.half() @ self.Uh.T).float()
        return ((self.s_map(i, v) * s[:, None]).half() @ self.Eh.T).float()

    def covector(self, kind: str, i: int, t: torch.Tensor, s: torch.Tensor) -> torch.Tensor:
        """``[n, d]``: the covector reading token ``t[k]`` at cut i, position k's norm ``s[k]`` held, in fp32."""
        if kind == "R":
            c = self.U[t] * self.g
            if i < self.tr.L:
                c = c @ self.J[i - 1]
            return c * s[:, None]
        c = self.E[t]
        P = self.pk(i)
        if P is not None:
            c = c @ P.T
        return c * s[:, None]


def top_tokens(lens: Lens, z: torch.Tensor, k: int, prob: bool = False) -> list:
    v, ix = z.topk(k)
    if prob:
        v = (v - z.logsumexp(-1)).exp()
    return [[lens.name(int(i)), round(float(a), 3)] for a, i in zip(v.tolist(), ix.tolist())]


@torch.no_grad()
def spine(tr: tc.Tracer, lens: Lens, it: dict) -> dict:
    ids, toks, roles = tc.encode(tr.tok, it)
    cap = tr.run(ids, it["answer_tok"], it["distractor_tok"])
    L, P = tr.L, len(toks)
    X = [cap["emb"][0].detach()] + [cap["x1"][i] for i in range(1, L)] + [cap["xf"][0].detach()]
    mix = [cap["y"][l][0].detach() @ tr.Wout[l].T for l in range(L)]
    mlp = [cap["a"][l][0].detach() @ tr.stack.layers[l].mlp.down_proj.weight.T for l in range(L)]
    worst = max(((X[l] + mix[l] + mlp[l] - X[l + 1]).norm(dim=-1) / X[l + 1].norm(dim=-1)).max().item() for l in range(L))
    out = {"key": tc.key(it), "q": it["q"] + it["instr"], "answer": it["answer"], "toks": toks, "roles": roles, "L": L,
           "cuts": [], "layers": [], "units": {}, "check": {"writes": worst}}
    pos = torch.arange(P, device=tr.dev)
    S = {k: [lens.scale(k, i, X[i]) if (k == "S" or i > 0) else None for i in range(L + 1)] for k in "RS"}
    Z = {k: [lens.scores(k, i, X[i], S[k][i]) if S[k][i] is not None else None for i in range(L + 1)] for k in "RS"}
    for i in range(L + 1):
        out["cuts"].append({"R": [top_tokens(lens, Z["R"][i][p], TOP, prob=True) for p in range(P)] if i else None,
                            "S": [top_tokens(lens, Z["S"][i][p], TOP) for p in range(P)]})
    seen, chosen, head_seen, err = {}, {}, set(), {"R": 0.0, "S": 0.0}
    for l in range(L):
        cells = [{} for _ in range(P)]
        i = l + 1
        for k in "RS":
            zn, zo = Z[k][i], Z[k][l]
            for part, w in (("mix", mix[l]), ("mlp", mlp[l])):  # what the layer's mixer and MLP wrote, read alone
                zw = lens.scores(k, i, w, S[k][i])
                for p in range(P):
                    cells[p].setdefault("w" + k, {})[part] = top_tokens(lens, zw[p], 5) + [
                        [a, -b] for a, b in top_tokens(lens, -zw[p], 3)]
            if zo is not None and k == "R":
                lpn, lpo = zn.log_softmax(-1), zo.log_softmax(-1)
                kl = (lpn.exp() * (lpn - lpo)).sum(-1)
            for p in range(P):
                cand = zn[p].topk(TOPN).indices
                if zo is not None:
                    cand = torch.unique(torch.cat([cand, zo[p].topk(TOPN).indices]))
                d = zn[p, cand] - (zo[p, cand] if zo is not None else 0)
                o = d.argsort(descending=True)
                ev = [int(cand[j]) for j in o[:UP] if d[j] > 0] + [int(cand[j]) for j in o.flip(0)[:DOWN] if d[j] < 0]
                if zo is not None and k == "R":
                    cells[p]["kl"] = round(float(kl[p]), 4)
                if k == "S":
                    a, b = zn[p], (zo[p] if zo is not None else zn[p])
                    cells[p]["shift"] = round(1 - float((a @ b) / (a.norm() * b.norm())), 4)
                if not ev:
                    cells[p]["ev" + k] = []
                    continue
                t = torch.tensor(ev, device=tr.dev)
                sp = S[k][i][p].expand(len(ev))
                cn = lens.covector(k, i, t, sp)
                drift = cn @ X[l][p]
                if S[k][l] is not None:
                    drift = drift - lens.covector(k, l, t, S[k][l][p].expand(len(ev))) @ X[l][p]
                ca = (cn @ tr.Wout[l]) * cap["y"][l][0, p].detach()  # [E, W]
                cm = (cn @ tr.stack.layers[l].mlp.down_proj.weight) * cap["a"][l][0, p].detach()  # [E, f]
                total = drift + ca.sum(-1) + cm.sum(-1)
                want = cn @ X[i][p]  # the change read in fp32, straight from the two cuts
                if S[k][l] is not None:
                    want = want - lens.covector(k, l, t, S[k][l][p].expand(len(ev))) @ X[l][p]
                err[k] = max(err[k], (total - want).abs().max().item() / (want.abs().max().item() + 1e-9))
                evs = []
                for e, tt in enumerate(ev):
                    both = torch.cat([ca[e], cm[e]])
                    top = both.abs().topk(UNITS).indices.tolist()
                    units = []
                    for r, j in enumerate(top):
                        site, n = ("attn", j) if j < tr.W else ("mlp", j - tr.W)
                        act = (cap["y"][l][0, p, n] if site == "attn" else cap["a"][l][0, p, n]).item()
                        u = uid(site, l, n) + ("+" if act > 0 else "-")
                        units.append([u, round(both[j].item(), 4)])
                        seen[site, l, n, p] = u
                        if r < SPLIT_UNITS and e < SPLIT_EVENTS[k]:
                            chosen[site, l, n, p] = u
                    hc = ca[e].view(tr.nh[l], tr.hd[l]).sum(-1)  # the mixer's part by head: its channels summed
                    heads = []
                    for h in hc.abs().topk(HEADS).indices.tolist():
                        heads.append([f"h{l}.{h}", round(hc[h].item(), 4)])
                        head_seen.add((l, h, p))
                    evs.append({"t": lens.name(tt), "d": round(float(total[e]), 4), "at": round(float(zn[p, tt]), 3),
                                "drift": round(float(drift[e]), 4), "mix": round(float(ca[e].sum()), 4),
                                "mlp": round(float(cm[e].sum()), 4), "units": units, "heads": heads})
                cells[p]["ev" + k] = evs
        out["layers"].append(cells)
        if tr.dev == "mps":
            torch.mps.empty_cache()
    out["check"]["R"], out["check"]["S"] = err["R"], err["S"]
    splits, worst = split_reads(tr, cap, chosen, seen)
    out["check"].update(worst)
    for (site, l, n, p), u in seen.items():
        if u in out["units"]:
            continue
        info = tr.unit(site, l, n, 1 if u.endswith("+") else -1)
        info.update(tc.unit_reads(site, l, n, info["pole"]))
        info.pop("pole")
        out["units"][u] = info
    out["splits"] = splits
    hl = {(l, h): k for k, (l, h) in enumerate(zip(tr.head_labels["layer"], tr.head_labels["head"]))}
    out["heads"] = {}
    for l, h, p in sorted(head_seen):  # where each head looks from p: its pattern (DeltaNet's signed, as |C| shares)
        A = cap["A"][l][h, p, :p + 1]
        w = A / A.abs().sum().clamp_min(1e-30)
        top = w.abs().topk(min(5, p + 1)).indices.tolist()
        k = hl.get((l, h))
        out["heads"][f"h{l}.{h}@{p}"] = {"by_pos": [[q, round(w[q].item(), 4)] for q in top]}
        if f"h{l}.{h}" not in out["units"] and k is not None:
            out["units"][f"h{l}.{h}"] = {f: tr.head_labels[f][k] for f in ("fires", "attends", "writes")}
    return out


def _srcs(cap: dict, src: dict, at: torch.Tensor, act: float, seen: dict) -> list:
    """The top ``SRC`` of ``Tracer.sources``' parts at positions ``at``, as ``[unit | "emb", position, share of act]``;
    adds the units to ``seen``."""
    rows = [("emb", 0, 0, int(at[k]), src["emb"][k].item()) for k in range(len(at))]
    for kind, ten in (("attn", src["attn"]), ("mlp", src["neurons"])):
        if ten is None:
            continue
        _, K, w = ten.shape
        vals = ten.reshape(-1)
        for j in vals.abs().topk(min(SRC, vals.numel())).indices.tolist():
            rows.append((kind, j // (K * w), j % w, int(at[(j // w) % K]), vals[j].item()))
    out = []
    for kind, sl, sn, sp, v in sorted(rows, key=lambda r: -abs(r[4]))[:SRC]:
        if kind == "emb":
            out.append(["emb", sp, round(v / act, 4)])
            continue
        a2 = (cap["y"][sl][0, sp, sn] if kind == "attn" else cap["a"][sl][0, sp, sn]).item()
        name = uid(kind, sl, sn) + ("+" if a2 > 0 else "-")
        seen.setdefault((kind, sl, sn, sp), name)
        out.append([name, sp, round(v / act, 4)])
    return out


def qk_cov(tr: tc.Tracer, cap: dict, un: qn.Unrolled, l: int, side: str, n: int, t: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Query neuron ``n`` of DeltaNet layer ``l``, its query (``side`` "q", ``q̂``) or key ("k", ``k̂``) at ``t``, as a
    covector on the residual entering the layer at the positions its convolution reads: ``[K]`` and ``[K, d]``. The SiLU
    takes RelP's identity rule (its ratio held), the head's L2 norm and the input norm are held; the parts sum to the
    side's value."""
    m = tr.mix[l]
    w = delta_parts(m)
    row = n if side == "q" else m.key_dim + n
    taps = m.conv1d.weight[row, 0]  # out(t) = Σ_k taps[k] · in(t − (K − 1) + k)
    K = len(taps)
    pos = torch.arange(max(0, t - K + 1), t + 1, device=tr.dev)
    c = un.c[0, t]
    head = slice(row - row % m.head_k_dim, row - row % m.head_k_dim + m.head_k_dim)
    norm = torch.rsqrt(F.silu(c[head]).pow(2).sum() + 1e-6) * (m.head_k_dim ** -0.5 if side == "q" else 1.0)
    phi = F.silu(c[row]) / c[row] if c[row].abs() > 1e-12 else c.new_tensor(0.5)  # SiLU's ratio, ½ at 0
    coef = taps[K - len(pos):] * phi * norm
    return pos, coef[:, None] * tr._xn(cap, l, pos) * w.qkv[row]


def split_reads(tr: tc.Tracer, cap: dict, chosen: dict, seen: dict) -> tuple[dict, dict]:
    """What the ``chosen`` units read: each one's activation split over the embedding and the earlier writes it reads
    (shares of the activation, the top ``SRC``), and for an attention neuron over the positions it reads (``by_pos``:
    its read of the residual at each, which the sources there sum to). Neurons at one position are batched; an
    attention neuron's sources are split at its ``SRC_POS`` most-read positions.

    A DeltaNet attention neuron's read also splits over its key head's query neurons (``slots``, findings §34 of
    neuron-lens): ``q̂_{p,c} S_p[c, j]`` with the gate and the output norm held, each slot's part over the positions that
    wrote it, ``q̂_{p,c} Γ_pr k̂_{r,c} u_r[j]`` (``u`` the pseudo-values: what ``r`` wrote that the memory didn't already
    predict). Each slot's query at ``p`` and its key at its top writer split over what they read too (``qk``).

    Two exact splits of one read, which needn't agree: ``by_pos`` gives each position's value as the mixing weighs it,
    ``slots`` each position's write to the memory, the part of its value the memory didn't already predict, so a
    position can carry much of a read in one and little in the other.

    Adds the sources to ``seen``; returns the splits and the worst gaps between a value and the sum of its parts."""
    dev, out, worst = tr.dev, {}, {"reads": 0.0, "slots": 0.0, "qk": 0.0}

    groups = {}
    for (site, l, n, p), u in chosen.items():
        if site == "mlp":
            groups.setdefault((l, p), []).append((n, u))
    for (l, p), ns in groups.items():
        cov = torch.cat([tr.neuron_cov(cap, l, n, p, per_act=True) for n, _ in ns])
        at = torch.full((len(ns),), p, device=dev)
        src = tr.sources(cap, cov, at, l + 1, l)
        for k, (n, u) in enumerate(ns):
            one = {"emb": src["emb"][k:k + 1], "attn": src["attn"][:, k:k + 1], "neurons": src["neurons"][:, k:k + 1]
                   if src["neurons"] is not None else None}
            act = cap["a"][l][0, p, n].item()
            tot = sum(t.sum().item() for t in one.values() if t is not None)
            worst["reads"] = max(worst["reads"], abs(tot - act) / (abs(act) + 1e-6))
            out[f"{u}@{p}"] = {"act": round(act, 4), "src": _srcs(cap, one, at[:1], act, seen), "by_pos": [[p, 1.0]]}
    unr, jobs = {}, []  # jobs: reads at a layer's input to split over sources, batched by layer below
    for (site, l, n, p), u in sorted(chosen.items()):
        if site != "attn":
            continue
        at, cov = tr.attn_cov(cap, l, n, p, per_act=True)
        act = cap["y"][l][0, p, n].item()
        read = (cov * cap["x1"][l][at]).sum(-1)  # its read of the residual at each position it reads
        worst["reads"] = max(worst["reads"], abs(read.sum().item() - act) / (abs(act) + 1e-6))
        bp = read.abs().topk(min(5, len(at))).indices
        top = bp[:SRC_POS]
        rec = {"act": round(act, 4), "by_pos": [[int(at[k]), round(read[k].item() / act, 4)] for k in bp.tolist()]}
        jobs.append((l, cov[top], at[top], act, rec))
        if tr.delta[l]:
            if l not in unr:
                unr = {}
                with torch.no_grad():
                    P = cap["x1"][l].shape[0]
                    xin = cap["x1"][l] * tr._xn(cap, l, torch.arange(P, device=dev))
                    unr[l] = qn.unrolled(tr.mix[l], xin[None].float())
            un = unr[l]
            dv = un.u.shape[-1]
            v, jj = divmod(n, dv)
            hk = v // un.rep
            tp = torch.tensor([p], device=dev)
            terms = qn.attn_split(un, 0, tp, torch.tensor([n], device=dev))[0]  # [dk]
            worst["slots"] = max(worst["slots"], abs(terms.sum().item() - act) / (abs(act) + 1e-6))
            slots = []
            for c in terms.abs().topk(SLOTS).indices.tolist():
                qn_id = hk * un.dk + c
                coef, _ = qn.read_parts(un, 0, tp, torch.tensor([qn_id], device=dev))
                wt = coef[0, v] * un.u[0, v, :, jj] * un.gate[0, p, v, jj]  # [T]: each writer's term in this read
                qv = un.q[0, p, qn_id].item()
                name = f"q{l}.{qn_id}" + ("+" if qv > 0 else "-")
                writers = []
                for r in wt.abs().topk(min(WRITERS, p + 1)).indices.tolist():
                    writers.append([r, round(wt[r].item() / act, 4), round(un.k[0, r, qn_id].item(), 3)])
                qk = {}
                for side, t in (("q", p), ("k", writers[0][0])):
                    pos, qc = qk_cov(tr, cap, un, l, side, qn_id, t)
                    val = (un.q if side == "q" else un.k)[0, t, qn_id].item()
                    got = (qc * cap["x1"][l][pos]).sum().item()
                    worst["qk"] = max(worst["qk"], abs(got - val) / (abs(val) + 1e-6))
                    qk[side] = {"at": t, "val": round(val, 4)}
                    jobs.append((l, qc, pos, val, qk[side]))
                slots.append({"q": name, "share": round(terms[c].item() / act, 4), "qv": round(qv, 4),
                              "writers": writers, "qk": qk})
            rec["slots"] = slots
        out[f"{u}@{p}"] = rec
    by_l = {}
    for j in jobs:
        by_l.setdefault(j[0], []).append(j)
    for l, js in by_l.items():  # each layer's reads in chunks of about JOB_ROWS covectors, one pass over the sources
        k = 0
        while k < len(js):
            chunk, rows = [], 0
            while k < len(js) and (not chunk or rows + len(js[k][2]) <= JOB_ROWS):
                chunk.append(js[k]); rows += len(js[k][2]); k += 1
            src = tr.sources(cap, torch.cat([c[1] for c in chunk]), torch.cat([c[2] for c in chunk]), l, l)
            a = 0
            for _, cov, pos, val, rec in chunk:
                b = a + len(pos)
                one = {"emb": src["emb"][a:b], "attn": src["attn"][:, a:b] if src["attn"] is not None else None,
                       "neurons": src["neurons"][:, a:b] if src["neurons"] is not None else None}
                rec["src"] = _srcs(cap, one, pos, val, seen)
                a = b
            del src
        if dev == "mps":
            torch.mps.empty_cache()
    return out, worst


def report(sp: dict, positions: list[int] | None = None) -> None:
    toks, roles, L = sp["toks"], sp["roles"], sp["L"]
    P = len(toks)
    ps = positions or [p for p in range(P) if roles[p] in ("q", "last")]
    print(f"\n=== {sp['key']}: {sp['q']!r} → {sp['answer']!r}   check: writes {sp['check']['writes']:.1e}, "
          f"R {sp['check']['R']:.1e}, S {sp['check']['S']:.1e}, reads {sp['check']['reads']:.1e}")
    for p in ps:
        print(f"\n  @{p} {toks[p]!r} ({roles[p]})")
        for l in range(L):
            c = sp["layers"][l][p]
            R = ", ".join(t for t, _ in sp["cuts"][l + 1]["R"][p][:4])
            S = ", ".join(t for t, _ in sp["cuts"][l + 1]["S"][p][:4])
            ev = c["evR"][:2]
            evs = "; ".join(f"{e['t']!r} {e['d']:+.2f} (drift {e['drift']:+.1f} mix {e['mix']:+.1f} mlp {e['mlp']:+.1f}: "
                            f"{' '.join(u for u, _ in e['units'][:2])})" for e in ev)
            print(f"   L{l:2d} kl {c.get('kl', 0):5.2f}  R {R[:44]:44s} S {S[:40]:40s} | {evs}")


def run(args) -> None:
    tr = tc.Tracer(args.device)
    lens = Lens(tr)
    its = tc.all_items()
    OUT.mkdir(parents=True, exist_ok=True)
    for k in args.keys or DEFAULT:
        sp = spine(tr, lens, its[k])
        (OUT / f"{k}.json").write_text(json.dumps(sp, ensure_ascii=False, separators=(",", ":")))
        report(sp)


def page(args) -> None:
    """The viewer (``spine_page.html``) and its data, beside the circuits page: ``page/spine.html``, a file a spine
    (``page/spine_<key>.json``) and their index, ``page/spines.json``: every spine written so far, or ``keys`` in order."""
    keys = args.keys or sorted(p.stem for p in OUT.glob("*.json"))
    rows = [json.loads((OUT / f"{k}.json").read_text()) for k in keys]
    for sp in rows:  # the viewer's units: labels, and the catalog's first reads for those whose reads are split
        split = {k.split("@")[0] for k in sp["splits"]}  # (a missing confidence is NaN: dropped)
        sp["units"] = {u: {k: (v[:6] if isinstance(v, list) else v) for k, v in info.items()
                           if k in ("fires", "writes", "head", "channel", "attends") or (isinstance(v, list) and (u in split or u[0] == "q"))}
                       for u, info in sp["units"].items()}
        for cells in sp["layers"]:  # the viewer reads heads through their patterns only
            for c in cells:
                for e in c["evR"] + c["evS"]:
                    e.pop("heads", None)
    dst = tc.OUT / "page"
    dst.mkdir(parents=True, exist_ok=True)
    for old in dst.glob("spine_*.json"):
        old.unlink()
    index = []
    for sp in rows:  # each spine in parts under the artifact's file limit, loaded when picked; the index first
        sp["trim"] = _fit(sp)
        parts = [{k: v for k, v in sp.items() if k not in ("splits", "units", "heads")}, {"units": sp["units"]},
                 {"heads": sp["heads"]}]
        items = list(sp["splits"].items())
        per = max(1, -(-len(_dump(dict(items))) // PART_BYTES))
        parts += [{"splits": dict(items[j::per])} for j in range(per)]
        files = []
        for j, part in enumerate(parts):
            f = f"spine_{sp['key']}_{j}.json"
            text = _dump(part)
            assert len(text.encode()) < 32 * 2 ** 20, f"{f}: {len(text.encode()) / 1e6:.1f} MB"
            (dst / f).write_text(text)
            files.append(f)
        index.append({"key": sp["key"], "q": sp["q"], "files": files})
    (dst / "spines.json").write_text(json.dumps(index, ensure_ascii=False, separators=(",", ":")))
    (dst / "spine.html").write_text((Path(__file__).parent / "spine_page.html").read_text())
    print(f"{len(rows)} spines → {dst / 'spine.html'}")


PART_BYTES = 24_000_000  # a viewer data file's size, at most about


def _dump(x) -> str:
    return json.dumps(x, ensure_ascii=False, separators=(",", ":"))


def _fit(sp: dict) -> dict | None:
    """Trims a long spine's events until its cells fit one file: fewer rises, falls and units an event (the run's
    order kept, largest first). Returns what was kept, or None if nothing was trimmed."""
    for up, down, units in ((UP, DOWN, UNITS), (4, 2, 4), (3, 2, 3), (2, 1, 2)):
        for cells in sp["layers"]:
            for c in cells:
                for k in ("evR", "evS"):
                    ev = c[k]
                    c[k] = [e for e in ev if e["d"] > 0][:up] + [e for e in ev if e["d"] <= 0][:down]
                    for e in c[k]:
                        e["units"] = e["units"][:units]
        if len(_dump(sp["layers"]).encode()) < PART_BYTES:
            return None if (up, down, units) == (UP, DOWN, UNITS) else {"rises": up, "falls": down, "units": units}
    raise ValueError(f"{sp['key']}: cells too large for one file even trimmed")


def think(args) -> None:
    """Thinking-on replies to the spine's prompts (the same question and instruction, the chat template's thinking
    on), greedy, up to ``THINK_TOKENS`` tokens: ``think/items.json`` beside the circuits' items, each prompt's key
    prefixed ``think_``, its reply's tokens as ``gen`` (``tc.encode`` reads them as the model wrote them)."""
    tr = tc.Tracer(args.device, labels=False)
    its = tc.all_items()
    path = tc.OUT / "think" / "items.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = {r["key"]: r for r in json.loads(path.read_text())} if path.exists() else {}
    stop = {tr.tok.convert_tokens_to_ids("<|im_end|>"), tr.tok.eos_token_id}
    for k in args.keys or DEFAULT:
        it = its[k]
        hid = tr.tok(tc.chat_head(tr.tok, it["q"] + it["instr"], think=True), add_special_tokens=False)["input_ids"]
        with torch.no_grad():
            out = tr.lm.generate(torch.tensor([hid], device=tr.dev), attention_mask=torch.ones(1, len(hid), dtype=torch.long, device=tr.dev),
                                 max_new_tokens=THINK_TOKENS, do_sample=False, pad_token_id=tr.tok.eos_token_id)
        gen = out[0, len(hid):].tolist()
        cut = [j for j, t in enumerate(gen) if t in stop]
        gen = gen[:cut[0]] if cut else gen
        rows[f"think_{k}"] = {**{f: it[f] for f in ("task", "i", "q", "instr", "answer", "distractor", "answer_tok",
                                                     "distractor_tok")},
                              "key": f"think_{k}", "set": "think", "think": True, "prefill": "", "gen": gen}
        path.write_text(json.dumps(list(rows.values()), ensure_ascii=False, indent=1))
        print(f"think_{k} ({len(gen)} tokens): {tr.tok.decode(gen)!r}", flush=True)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("part", choices=["run", "page", "think"])
    ap.add_argument("keys", nargs="*")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "mps")
    args = ap.parse_args()
    {"run": run, "page": page, "think": think}[args.part](args)


if __name__ == "__main__":
    main()
