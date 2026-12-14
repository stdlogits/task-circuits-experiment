"""The siphonophore (exploratory): a circuit for each change in what the residual says, strung along the residual.

The spine (``spine.py``) shows what the residual says at every layer and position (the R-lens read) and who wrote each
change, but a change's writers are only its last step: a read can arrive early, carried by units whose labels say
nothing of it, and the units that name it fire later. Here each change is traced back as a circuit of its own. A
position's *readout* at a cut is its top R-lens token; where it changes to a token that then holds (``HOLD`` cuts, or
to the output), that read, the token's centred logit under the lens at that cut and position (``Tracer.run``'s
``read``), is a target: a *zooid*. Its trace runs under RelP with the slot rule (``Tracer.run(..., slots=True)``:
a DeltaNet read passes a third of its relevance to its values and a third each to its query neurons' queries and keys),
off one forward pass for all of a prompt's zooids (``Tracer.again``), and conserves: the residual's relevances sum to
the read at every cut below it.

The colony's stem is the circuit as traced before, from ``T`` (the answer's logit minus the distractor's, which cancels
what both draw on, the copied name included): the positions whose residual carries at least ``STEM_MIN`` of it at
some cut. ``T`` is the first zooid; every readout change outside the template's first tokens is one, on the stem or
not (a read the answer barely uses, like the question's own words, still has an origin). Each zooid keeps its
``UNITS`` most relevant units outside the template's first tokens (neurons, attention neurons, query neurons and the
embedding's tokens; the first tokens' part is ``start``), the flows between them and into the read (each node's inflow
split into kept sources, ``start`` and the rest, which sum to its relevance: the check), and its residual's relevance
at every cut and position (``res``, as shares of the read): where the read comes from. Beside them, each cell's top R- and S-lens reads (``cuts``)
and each input token's end-to-end read (``tokens``, findings §28).

A query neuron is one channel ``c`` of a DeltaNet key head (neuron-lens §34), a node at the position ``t`` that reads
it: its relevance there is its query's third and, for that read, its keys' third (equal), and it passes
``⅔ q̂_{t,c} S_t[c, j]`` of attention neuron ``j``'s read gradient to it. Its query reads the residual at ``t`` through
its convolution, its key the residual at each position ``r`` that wrote it, weighted by what ``r`` wrote there that the
read takes, ``⅓ q̂_{t,c} Γ_tr k̂_{r,c} u_r · ∂/∂o_t``.

Parts: ``run [keys]`` writes ``data/task_circuits/siphon/<key>.json`` and prints a report; ``margin [key heads]``
traces softmax heads' choices between the answer and the distractor under the same rules; ``page`` writes the viewer
(``siphon_page.html``) and its data beside the circuits page.
"""
import argparse
import functools
import json
import sys
from pathlib import Path

import pyarrow.parquet as pq
import torch
from neuron_lens import query_neurons as qn
from neuron_lens.catalog import neuron_table

sys.path.insert(0, str(Path(__file__).parent))
import spine  # noqa: E402
import task_circuits as tc  # noqa: E402

OUT = tc.OUT / "siphon"
STEM_MIN = 0.05  # of the answer's read: a position is on the stem where its residual carries this much at some cut
HOLD = 2  # a readout change counts where the new top token holds this many cuts (or to the output)
UNITS, MAIN_UNITS = 14, 28  # units a zooid keeps (the answer's: more), by |relevance|
UNIT_MIN = 0.02  # of the zooid's read: the least a kept unit carries
FLOW_MIN = 0.01  # of the zooid's read: flows kept
WRITERS = 8  # a query neuron's key side is split at this many of the positions that wrote it, the rest summed
CELL = 6  # each cell's top reads kept for the page
MAX_ZOOIDS = 400  # per prompt, T's first and then by cut
DEFAULT = ["order_00", "recall_00"]


@functools.cache
def query_labels(l: int) -> dict:
    return pq.read_table(tc.cat(neuron_table("labels", l, tc.MODEL, "query")),
                         columns=["key", "key_conf", "query", "query_conf", "writes", "writes_conf"]).to_pydict()


@functools.cache
def query_reads(l: int) -> dict:
    cols = ["k_read_S_z_ids", "q_read_S_z_ids"]
    return pq.read_table(tc.cat(neuron_table("reads", l, tc.MODEL, "query")), columns=cols).to_pydict()


def query_info(tr: tc.Tracer, l: int, c: int, pole: int) -> dict:
    """A query neuron's catalog entry on a pole: its key, query and writes labels, its head and channel, its key's and
    query's S reads."""
    lab = query_labels(l)
    W = len(lab["key"]) // 2
    row = c if pole > 0 else W + c
    rd = query_reads(l)
    dk = tr.mix[l].head_k_dim
    return {"key": lab["key"][row], "query": lab["query"][row], "writes": lab["writes"][row],
            "key_S": tc._strs(rd["k_read_S_z_ids"][row]), "query_S": tc._strs(rd["q_read_S_z_ids"][row]),
            "head": c // dk, "channel": c % dk}


class Colony:
    """One prompt's forward pass under the slot rule, held for its zooids' traces."""

    def __init__(self, tr: tc.Tracer, lens: spine.Lens, it: dict):
        self.tr, self.lens, self.it = tr, lens, it
        self.ids, self.toks, self.roles = tc.encode(tr.tok, it)
        self.P, self.L = len(self.toks), tr.L
        self.pre = torch.tensor([r == "pre" for r in self.roles], device=tr.dev)
        k = (lens.keep == it["answer_tok"]).nonzero()
        assert len(k), "the answer is outside the lens's vocabulary"
        self.answer = int(k[0, 0])
        cap = tr.run(self.ids, it["answer_tok"], it["distractor_tok"], retain=True, slots=True)
        self.cap = cap
        X = [cap["emb"][0].detach()] + [cap["x1"][i] for i in range(1, self.L)] + [cap["xf"][0].detach()]
        self.X = X
        with torch.no_grad():
            self.S = [lens.scale("R", i, X[i]) if i else None for i in range(self.L + 1)]
            self.top = [None] + [lens.scores("R", i, X[i], self.S[i]).argmax(-1).tolist() for i in range(1, self.L + 1)]
        self.un = {}
        self.units = {}
        self.gap = 0.0  # the worst gap between a query neuron's side and its covectors' sources

    def unrolled(self, l: int) -> qn.Unrolled:
        if l not in self.un:
            tr, cap = self.tr, self.cap
            with torch.no_grad():
                xin = cap["x1"][l] * tr._xn(cap, l, torch.arange(self.P, device=tr.dev))
                self.un[l] = qn.unrolled(tr.mix[l], xin[None].float())
        return self.un[l]

    def read(self, i: int, p: int, t: int) -> tuple:
        lens = self.lens
        return i, p, lens.U[t] * lens.g, lens.J[i - 1] if i < self.L else None

    # ----------------------------------------------------------------------------- targets
    def zooid_targets(self, res_main: torch.Tensor) -> tuple[list[int], list[tuple]]:
        """The stem's positions (``res_main``: ``T``'s residual relevance as shares) and their readout changes,
        ``(i, p, t)``."""
        share = res_main.abs().amax(0)
        stem = [p for p in range(self.P) if (share[p] >= STEM_MIN and not self.pre[p]) or p == self.P - 1]
        out, seen = [], set()
        for i in range(2, self.L + 1):
            for p in range(self.P):
                if self.pre[p]:
                    continue
                t = self.top[i][p]
                if t == self.top[i - 1][p] or (p, t) in seen:
                    continue
                if i < self.L and any(self.top[j][p] != t for j in range(i, min(self.L, i + HOLD - 1) + 1)):
                    continue
                seen.add((p, t))
                out.append((i, p, t))
        return stem, out[:MAX_ZOOIDS - 1]

    # ----------------------------------------------------------------------------- units
    def unit(self, kind: str, l: int, n: int, p: int) -> str:
        """A node's id, with its record in ``units`` (labels, catalog reads, and what it wrote here)."""
        tr, cap, lens = self.tr, self.cap, self.lens
        if kind == "query":
            un = self.unrolled(l)
            qv = un.q[0, p, n].item()
            nid = f"q{l}.{n}{'+' if qv > 0 else '-'}@{p}"
            if nid not in self.units:
                self.units[nid] = {"kind": "query", "layer": l, "index": n, "pos": p, "pole": 1 if qv > 0 else -1,
                                   "act": round(qv, 4), **query_info(tr, l, n, 1 if qv > 0 else -1)}
            return nid
        if kind == "look":
            nid = f"l{l}.{n}@{p}"
            if nid not in self.units:
                row, soft = cap["A"][l][n, p, :p + 1], cap["Abar"][l][n, p, :p + 1]
                top = row.topk(min(4, p + 1))
                self.units[nid] = {"kind": "look", "layer": l, "index": n, "head": n, "pos": p, "pole": 1,
                                   "looks": [[int(j), round(a, 4), round(soft[j].item(), 4)] for a, j in zip(top.values.tolist(), top.indices.tolist())]}
            return nid
        site = "mlp" if kind == "neuron" else "attn"
        act = (cap["a"][l][0, p, n] if kind == "neuron" else cap["y"][l][0, p, n]).item()
        nid = f"{spine.uid(site, l, n)}{'+' if act > 0 else '-'}@{p}"
        if nid not in self.units:
            info = tr.unit(site, l, n, act)
            info.update(tc.unit_reads(site, l, n, info["pole"]))
            col = tr.stack.layers[l].mlp.down_proj.weight[:, n] if kind == "neuron" else tr.Wout[l][:, n]
            with torch.no_grad():
                z = lens.scores("R", l + 1, (act * col)[None], self.S[l + 1][p:p + 1])[0]
            wrote = spine.top_tokens(lens, z, 4) + [[a, -b] for a, b in spine.top_tokens(lens, -z, 2)]
            self.units[nid] = {"kind": kind, "layer": l, "index": n, "pos": p, "pole": info.pop("pole"), "act": round(act, 4),
                               **{k: v for k, v in info.items() if k not in ("name", "act_top", "fires_conf", "writes_conf")},
                               "wrote": [[t, round(v, 3)] for t, v in wrote]}
            if kind == "attn":
                self.units[nid]["delta"] = tr.delta[l]
        return nid

    # ----------------------------------------------------------------------------- one zooid
    def zooid(self, i: int, p: int, t: int | None, n_units: int) -> dict:
        """The read of lens token ``t`` at cut ``i`` and position ``p`` traced (``t`` None: ``T``, the answer's logit
        minus the distractor's at the output)."""
        tr, cap, L, P = self.tr, self.cap, self.L, self.P
        if t is None:
            W = tr.lm.lm_head.weight
            tr.again(cap, (L, P - 1, tr.gf * (W[self.it["answer_tok"]] - W[self.it["distractor_tok"]]), None))
        else:
            tr.again(cap, self.read(i, p, t))
        V = cap["T"]
        rel = tr.relevances(cap)
        keep = ~self.pre
        cands = []  # (|share|, kind, l, n, pos)
        for kind, R in (("neuron", rel["neurons"]), ("attn", rel["attn"])):
            Rm = (R * keep[None, :, None]).abs()
            top = Rm.flatten().topk(n_units)
            for v, j in zip(top.values.tolist(), top.indices.tolist()):
                l, rest = divmod(j, P * R.shape[-1])
                q, n = divmod(rest, R.shape[-1])
                cands.append((v, kind, l, n, q))
        for l, R in rel["query"].items():
            Rm = (R * keep[:, None]).abs()
            top = Rm.flatten().topk(min(n_units, Rm.numel()))
            for v, j in zip(top.values.tolist(), top.indices.tolist()):
                q, n = divmod(j, R.shape[-1])
                cands.append((v, "query", l, n, q))
        for l, R in rel["look"].items():
            Rm = (R * keep[:, None]).abs()
            top = Rm.flatten().topk(min(n_units, Rm.numel()))
            for v, j in zip(top.values.tolist(), top.indices.tolist()):
                q, n = divmod(j, R.shape[-1])
                cands.append((v, "look", l, n, q))
        for q in range(P):
            if keep[q]:
                cands.append((abs(rel["emb"][q].item()), "emb", -1, 0, q))
        cands.sort(key=lambda c: -c[0])
        chosen = [c for c in cands if c[0] >= UNIT_MIN * abs(V)][:n_units]
        nodes, val = {}, {}
        for _, kind, l, n, q in chosen:
            if kind == "emb":
                nid = f"e@{q}"
                val[nid] = rel["emb"][q].item()
            else:
                nid = self.unit(kind, l, n, q)
                val[nid] = (rel["neurons"][l, q, n] if kind == "neuron" else rel["attn"][l, q, n] if kind == "attn"
                            else rel["look"][l][q, n] if kind == "look" else rel["query"][l][q, n]).item()
            nodes[nid] = (kind, l, n, q)
        target = f"r{i}.{t}@{p}" if t is not None else "T"
        res = rel["res"] / V
        prob = (torch.softmax(self.lens.scores("R", i, self.X[i][p:p + 1], self.S[i][p:p + 1])[0], -1)[t].item() if t is not None
                else None)
        out = {"id": target, "i": i, "p": p, "val": round(V, 4), "prob": prob and round(prob, 4),
               "tok": self.lens.name(t) if t is not None else f"{self.it['answer']} − {self.it['distractor']}",
               "start": round(rel["emb"][self.pre].sum().item() / V, 4), "res": [[round(x, 3) for x in row] for row in res.tolist()],
               "nodes": [[nid, round(val[nid] / V, 4)] for nid in nodes]}
        edges, worst, ins = [], 0.0, {}
        self.w = {}  # the look rule's pattern share for this target, by softmax layer
        for nid in [target] + [k for k, v in nodes.items() if v[0] != "emb"]:
            flows, total = self.inflows(nid, nodes, i, p, rel)
            want = V if nid == target else val[nid]
            worst = max(worst, abs(total - want) / abs(V))
            start = flows.pop("start", 0.0)
            kept = sum(flows.values())
            ins[nid] = [round(kept / V, 4), round(start / V, 4), round((total - kept - start) / V, 4)]
            for src, f in flows.items():
                if abs(f) >= FLOW_MIN * abs(V):
                    edges.append([src, nid, round(f / V, 4)])
        out["edges"], out["ins"], out["check"] = edges, ins, worst
        out["res_check"] = max(abs(rel["res"][c].sum().item() - V) for c in range(i + 1)) / abs(V)
        return out

    def _split(self, src: dict, pos: torch.Tensor, nodes: dict, na: int, nn_: int, flows: dict) -> float:
        """Adds ``Tracer.sources``' parts that are kept nodes to ``flows`` (the first tokens' to ``start``); returns the
        total."""
        pl = pos.tolist()
        st = self.pre[pos]
        total = src["emb"].sum().item() + (src["attn"].sum().item() if na else 0.0) + (src["neurons"].sum().item() if nn_ else 0.0)
        flows["start"] = flows.get("start", 0.0) + (src["emb"][st].sum() + (src["attn"][:, st].sum() if na else 0)
                                                    + (src["neurons"][:, st].sum() if nn_ else 0)).item()
        where = {}
        for k, q in enumerate(pl):
            where.setdefault(q, []).append(k)
        for nid, (kind, l, n, q) in nodes.items():
            if q not in where:
                continue
            ks = where[q]
            if kind == "emb":
                f = src["emb"][ks].sum().item()
            elif kind == "neuron" and l < nn_:
                f = src["neurons"][l, ks, n].sum().item()
            elif kind == "attn" and l < na:
                f = src["attn"][l, ks, n].sum().item()
            else:
                continue
            flows[nid] = flows.get(nid, 0.0) + f
        return total

    @torch.no_grad()
    def inflows(self, nid: str, nodes: dict, i: int, p: int, rel: dict) -> tuple[dict, float]:
        """A node's inflows from the kept nodes (and ``start``), and its whole inflow."""
        tr, cap = self.tr, self.cap
        dev = tr.dev
        flows = {}
        if nid[0] in "rT":
            pos = torch.tensor([p], device=dev)
            src = tr.sources(cap, cap["cov_read"][None], pos, i, i)
            return flows, self._split(src, pos, nodes, i, i, flows)
        kind, l, n, t = nodes[nid]
        if kind == "neuron":
            pos = torch.tensor([t], device=dev)
            src = tr.sources(cap, tr.neuron_cov(cap, l, n, t), pos, l + 1, l)
            return flows, self._split(src, pos, nodes, l + 1, l, flows)
        if kind == "attn":
            pos, cov = tr.attn_cov(cap, l, n, t)
            total = self._split(tr.sources(cap, cov, pos, l, l), pos, nodes, l, l, flows)
            if tr.delta[l]:  # the read's other two thirds, through its key head's query neurons
                un = self.unrolled(l)
                dv = un.u.shape[-1]
                v, jj = divmod(n, dv)
                h = v // un.rep
                tp = torch.tensor([t], device=dev)
                terms = qn.attn_split(un, 0, tp, torch.tensor([n], device=dev))[0]  # [dk]: q̂ S gate
                G = cap["og"][l].grad[0, t, v, jj]
                f = 2 / 3 * terms / un.gate[0, t, v, jj] * G
                total += f.sum().item()
                for c in range(un.dk):
                    qid = h * un.dk + c
                    for k2, (kd, l2, n2, t2) in nodes.items():
                        if kd == "query" and l2 == l and n2 == qid and t2 == t:
                            flows[k2] = f[c].item()
            else:  # the read's pattern share, through its head's look at t
                h, c = tr.head_of(l, n)
                go = cap["y"][l].grad[0, t, n] * cap["sg"][l][t, n]
                f = (go * (cap["o"][l][t, n] - (cap["Abar"][l][h, t] @ cap["v"][l][h, :, c]))).item()
                total += f
                lid = f"l{l}.{h}@{t}"
                if lid in nodes:
                    flows[lid] = f
            return flows, total
        if kind == "look":  # a softmax head's look at t: its query at t, its keys where it looks, for this read
            if l not in self.w:
                self.w[l] = tr.look_w(cap, l)[0]
            w = self.w[l]
            Sf = torch.nan_to_num(cap["S"][l][n, t, :t + 1], neginf=0.0)
            part = w[n, t, :t + 1] * Sf  # each key's side; the query's side is their sum
            pos = torch.tensor([t], device=dev)
            total = self._split(tr.sources(cap, tr.look_cov(cap, l, n, t, "q", w=w), pos, l, l), pos, nodes, l, l, flows)
            self.gap = max(self.gap, abs(total - part.sum().item()) / abs(cap["T"]))
            top = part.abs().topk(min(WRITERS, t + 1)).indices.tolist()
            done = 0.0
            for r in top:
                pr = torch.tensor([r], device=dev)
                done += self._split(tr.sources(cap, tr.look_cov(cap, l, n, t, "k", r, w=w), pr, l, l), pr, nodes, l, l, flows)
            self.gap = max(self.gap, abs(done - part[top].sum().item()) / abs(cap["T"]))
            return flows, total + part.sum().item()  # the keys past the top WRITERS are in the rest
        # a query neuron: its query at t, its keys at the positions that wrote it, for this read
        un = self.unrolled(l)
        h, ch = divmod(n, un.dk)
        gq = cap["qh"][l].grad[0, t, h, ch]
        pos, cov = spine.qk_cov(tr, cap, un, l, "q", n, t)
        total = self._split(tr.sources(cap, cov * gq, pos, l, l), pos, nodes, l, l, flows)
        self.gap = max(self.gap, abs(total - (un.q[0, t, n] * gq).item()) / abs(cap["T"]))
        G = cap["og"][l].grad[0]  # [T, Hv, dv]
        vs = torch.arange(h * un.rep, (h + 1) * un.rep, device=dev)
        gam = (un.gc[0, vs, t][:, None] - un.gc[0, vs, :t + 1]).exp()  # [rep, t + 1]: Γ_tr
        uG = torch.einsum("vrj,vj->vr", un.u[0, vs, :t + 1], G[t, vs])  # [rep, t + 1]
        w = (gam * uG).sum(0) * un.q[0, t, n] / 3  # [t + 1]
        part = w * un.k[0, :t + 1, n]  # each writer's key side of this read
        total_k = part.sum().item()
        top = part.abs().topk(min(WRITERS, t + 1)).indices.tolist()
        done = 0.0
        for r in top:
            pr, cr = spine.qk_cov(tr, cap, un, l, "k", n, r)
            done += self._split(tr.sources(cap, cr * w[r], pr, l, l), pr, nodes, l, l, flows)
        self.gap = max(self.gap, abs(done - part[top].sum().item()) / abs(cap["T"]))
        return flows, total + total_k  # the writers past the top WRITERS are in the rest


def colony(tr: tc.Tracer, lens: spine.Lens, it: dict) -> dict:
    col = Colony(tr, lens, it)
    first = col.zooid(col.L, col.P - 1, None, MAIN_UNITS)
    res_main = torch.tensor(first["res"])
    stem, targets = col.zooid_targets(res_main)
    zooids = [first]
    for i, p, t in targets:
        zooids.append(col.zooid(i, p, t, UNITS))
        if tr.dev == "mps":
            torch.mps.empty_cache()
    hl = {(l, h): k for k, (l, h) in enumerate(zip(tr.head_labels["layer"], tr.head_labels["head"]))}
    for u in col.units.values():  # the heads of the attention neurons kept, with their labels
        if u["kind"] in ("attn", "look"):
            k = hl.get((u["layer"], u["head"]))
            if k is not None:
                u["head_attends"] = tr.head_labels["attends"][k]
    with torch.no_grad():  # what each cell says (R, with probabilities) and looks like (S), for the page's hover
        cuts = []
        for i in range(col.L + 1):
            sS = lens.scale("S", i, col.X[i])
            zS = lens.scores("S", i, col.X[i], sS)
            zR = lens.scores("R", i, col.X[i], col.S[i]) if i else None
            cuts.append({"R": [spine.top_tokens(lens, zR[p], CELL, prob=True) for p in range(col.P)] if i else None,
                         "S": [spine.top_tokens(lens, zS[p], CELL) for p in range(col.P)]})
    tread = tc.token_reads()
    return {"key": tc.key(it), "q": it["q"] + it["instr"], "answer": it["answer"], "toks": col.toks, "roles": col.roles,
            "L": col.L, "stem": stem, "zooids": zooids, "units": col.units, "cuts": cuts,
            "tokens": [{k: v[:8] for k, v in tread.get(int(t), {}).items()} for t in col.ids.tolist()],
            "check": {"flows": max(z["check"] for z in zooids), "res": max(z["res_check"] for z in zooids),
                      "slots": col.cap.get("slot_gap", 0.0), "looks": col.cap.get("look_gap", 0.0), "sides": col.gap}}


def report(sc: dict) -> None:
    toks = sc["toks"]
    print(f"\n=== {sc['key']}: {sc['q']!r} → {sc['answer']!r}  stem {[f'{p} {toks[p]!r}' for p in sc['stem']]}")
    print(f"    checks: flows {sc['check']['flows']:.1e}, residual {sc['check']['res']:.1e}, slot rule {sc['check']['slots']:.1e}, "
          f"look rule {sc['check']['looks']:.1e}, query and look sides {sc['check']['sides']:.1e}")
    for z in sc["zooids"]:
        print(f"\n  {z['tok']!r} at cut {z['i']} @{z['p']} {toks[z['p']]!r}: read {z['val']:.2f}{f" (p {z['prob']:.2f})" if z['prob'] is not None else ''}, start {z['start']:+.2f}")
        for nid, s in z["nodes"][:8]:
            u = sc["units"].get(nid, {})
            lab = u.get("fires") or u.get("key") or ""
            if nid.startswith("e@"):
                lab = f"token {toks[int(nid[2:])]!r}"
            elif u.get("kind") == "query":
                lab = f"key: {u['key']} / query: {u['query']}"
            elif u.get("kind") == "look":
                lab = "looks at " + ", ".join(f"{toks[j]!r}@{j} {a:.2f}" for j, a, _ in u["looks"][:3])
            print(f"     {s:+.2f}  {nid:18s} {lab[:90]}")


def run(args) -> None:
    tr = tc.Tracer(args.device)
    lens = spine.Lens(tr)
    its = tc.all_items()
    OUT.mkdir(parents=True, exist_ok=True)
    for k in args.keys or DEFAULT:
        sc = colony(tr, lens, its[k])
        (OUT / f"{k}.json").write_text(json.dumps(sc, ensure_ascii=False, separators=(",", ":")))
        report(sc)


MARGINS = {"order_00": ["27.1", "27.4", "27.5", "23.0", "23.9", "23.14", "19.15"],
           "order_08": ["27.1", "27.4", "27.5"], "order_04": ["27.1", "27.4", "27.5", "23.0", "23.9", "23.14", "19.15"]}


def margin(args) -> None:
    """Why a softmax head at the last position looks at the answer's first mention rather than the distractor's: its
    score margin ``s(p, a) − s(p, b)`` traced as a target (``Tracer.run``'s ``choice``, the half rule on the bilinear
    score) under the slot and look rules, so the choice recurses through the looks below it. Arguments: a key, then
    heads as ``layer.head`` (default ``MARGINS``). Prints where the margin sits on the residual at a few cuts and its
    most relevant units and looks below the head's layer."""
    tr = tc.Tracer(args.device)
    its = {**tc.all_items(), **{it["key"]: it for it in tc.order_items()}}
    todo = [(args.keys[0], args.keys[1:])] if args.keys else list(MARGINS.items())
    for key, heads in todo:
        it = its[key]
        ids, toks, _ = tc.encode(tr.tok, it)
        a, d = tc.first_token(tr.tok, it["answer"]), tc.first_token(tr.tok, it["distractor"])
        P = len(toks)
        at = [next(i for i, t in enumerate(toks) if t.strip() == w.strip()) for w in (it["answer"], it["distractor"])]
        print(f"\n=== {key}: {it['q']!r} → {it['answer']!r} (at {at[0]}) against {it['distractor']!r} (at {at[1]})")
        for M, h in (map(int, x.split(".")) for x in heads or MARGINS[key]):
            cap = tr.run(ids, a, d, choice=(M, h, P - 1, *at), slots=True)
            rel = tr.relevances(cap)
            V, res = cap["T"], rel["res"]
            gap = max(abs(res[c].sum().item() - V) for c in range(M + 1)) / abs(V)
            A = cap["A"][M][h, P - 1]
            print(f"\n  L{M}h{h} at {toks[-1]!r}: margin {V:+.3f}, attention {A[at[0]]:.2f} on the answer, {A[at[1]]:.2f} on the "
                  f"distractor; residual gap {gap:.1e}")
            for c in sorted({0, 4, 8, 12, M - 4, M}):
                top = res[c].abs().topk(9).indices.tolist()
                print(f"    cut {c:2}: " + "  ".join(f"{toks[q]!r}@{q} {res[c, q] / V:+.2f}" for q in top))
            cands = []
            for kind, R in (("n", rel["neurons"]), ("a", rel["attn"])):
                flat = R[:M].flatten()
                for j in flat.abs().topk(10).indices.tolist():
                    l, r = divmod(j, P * R.shape[-1])
                    q, n = divmod(r, R.shape[-1])
                    cands.append((flat[j].item(), kind, l, n, q))
            for l, R in rel["look"].items():
                if l < M:
                    cands += [(R[q, n].item(), "look", l, n, q) for q in range(P) for n in range(R.shape[1])]
            for v, kind, l, n, q in sorted(cands, key=lambda c: -abs(c[0]))[:8]:
                if kind == "look":
                    row = cap["A"][l][n, q, :q + 1]
                    top = row.topk(3)
                    lab = "looks at " + ", ".join(f"{toks[j]!r}@{j} {x:.2f}" for x, j in zip(top.values.tolist(), top.indices.tolist()))
                    name = f"L{l}h{n} look"
                else:
                    act = (cap["a"][l][0, q, n] if kind == "n" else cap["y"][l][0, q, n]).item()
                    lab = tr.unit("mlp" if kind == "n" else "attn", l, n, act).get("fires", "")[:85]
                    name = f"L{l}{kind}{n}"
                print(f"     {v / V:+.3f}  {name:14s} at {q} {toks[q]!r}: {lab}")
            if tr.dev == "mps":
                torch.mps.empty_cache()


def page(args) -> None:
    """The viewer (``siphon_page.html``) and its data, beside the circuits page: ``page/siphon.html``, a file a colony
    (``page/siphon_<key>.json``) and their index, ``page/siphons.json``."""
    keys = args.keys or sorted(p.stem for p in OUT.glob("*.json"))
    dst = tc.OUT / "page"
    dst.mkdir(parents=True, exist_ok=True)
    for old in dst.glob("siphon_*.json"):
        old.unlink()
    index = []
    for k in keys:
        sc = json.loads((OUT / f"{k}.json").read_text())
        f = f"siphon_{k}.json"
        text = spine._dump(sc)
        assert len(text.encode()) < 32 * 2 ** 20, f"{f}: {len(text.encode()) / 1e6:.1f} MB"
        (dst / f).write_text(text)
        index.append({"key": k, "file": f})
    (dst / "siphons.json").write_text(spine._dump(index))
    (dst / "siphon.html").write_text((Path(__file__).parent / "siphon_page.html").read_text())
    print(f"{len(index)} colonies → {dst / 'siphon.html'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("part", choices=["run", "margin", "page"])
    ap.add_argument("keys", nargs="*")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "mps")
    args = ap.parse_args()
    {"run": run, "margin": margin, "page": page}[args.part](args)


if __name__ == "__main__":
    main()
