"""Representation graphs (findings §26): a prompt's unit graph (``task_circuits.py graph``) merged into the
representations its units write, after Vogel's adaptive representation model, where a representation is anything
readable or writable in the residual that changes what the model does and a neuron is a reader-writer between
representations.

Each node of a unit graph writes a vector into the residual: a neuron its activation times its down-projection column,
an attention neuron its activation times its output-projection column, a token its embedding row. Each write is read
two ways, in frames shared across layers:

- ``R``: carried by the R-lens (``J_out``) to the penultimate layer's output and read by the readout: what it makes the
  model say. Two writes are compared by cosine in the readout's metric (``metric.readout_gram``, the centred
  unembedding's Gram), so two writes that move the same logits the same way are the same here. A token's embedding is
  carried by the S-lens (``K_out``) to the penultimate layer (findings §28).
- ``S``: read against the S-lens's footprints through its polar factor (``x @ polar(K) @ K``): which input tokens it
  looks as if were there, compared by cosine in the centred embeddings' Gram. A token is its own embedding.

Two units' writes are the *same* representation where both frames agree (``same = min(cos_R, cos_S)``, at least
``SAME``), *related* where the less similar frame still reaches ``RELATED``. A representation is a cluster of same
writes (average linkage, so every pair agrees on the whole); it may span layers and positions. Tokens are roots: each
token is its own node (one token at several positions, one node), compared with the units' writes in the S frame only,
since the S-lens's carry of an embedding to the penultimate layer is dominated by a direction every token shares. Its causal edges are the unit
graph's flows summed between clusters: an edge A → B is the part of the relevance of B's writers that A's writers put in
(signed, as the flows are), and the writers of B are the reader-writers that link them. Flow between writes of one
cluster is that representation carried along (by attention, or rewritten by a later layer); flow between clusters is a
representation turned into another.

Roots: each node's relevance split by the input token it comes from (``graph``'s exact ``roots``, one backward pass
from the node's activation to the embeddings), summed by part of the prompt: the question's tokens, the template's
(the chat template, the instruction and the prefill, which every prompt of a kind shares), and the template's first
tokens (``start``, where the attention sink is). A representation rooted in the template is *inherent* in Vogel's sense
(the start of the text makes it), one rooted in the question *dependent*. Each representation also carries what its
write lowers most through the readout (``R_low``), which names the late units that suppress a token.

Parts: ``build [keys]`` (each graph's representations, edges and roots, written to ``rep/<key>.json``, with a page of
them printed), ``recur`` (representations matched across the graphs by the same rule: which recur, and across which
kinds), ``sims [key]`` (the distribution of the two similarities, to choose ``SAME`` and ``RELATED`` by)."""
import argparse
import functools
import json
import os

import numpy as np
import torch
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

import task_circuits as tc
from neuron_lens.estimator import lenses
from neuron_lens.models import projections
from neuron_lens.models.weights import tensors
from neuron_lens.units.readout import read, transport

OUT = tc.OUT / "rep"
SAME, RELATED = 0.4, 0.2
DEV = os.environ.get("REP_DEVICE") or ("cuda" if torch.cuda.is_available() else "mps" if torch.backends.mps.is_available() else "cpu")


@functools.cache
def parts() -> dict:
    """The lenses, the readout's and the embeddings' Grams (cached on disk) and the token rows a node's reads need."""
    lp = tc.lens_parts(DEV)
    path = tc.OUT / "lens" / "grams.pt"
    if path.exists():
        grams = torch.load(path)
    else:
        def gram(rows):
            G = torch.zeros(rows.shape[1], rows.shape[1], device=DEV)
            for s in range(0, len(rows), 16384):
                r = rows[s:s + 16384].float()
                G += r.T @ r
            return G.cpu()
        U = lp["unembed"].float() * lp["gamma"]
        U = U - U.mean(0)
        grams = {"R": gram(U), "S": gram(lp["emb"])}
        torch.save(grams, path)
        del U
    K = lenses.conditioned_lens(tc.MODEL, "S_out", "home", device=DEV)
    L = len(K)
    return {**lp, "GR": grams["R"].to(DEV), "GS": grams["S"].to(DEV), "K_pen": K[L - 2].to(DEV).float(), "L": L}


@functools.cache
def columns(name: str) -> torch.Tensor:
    return tensors(tc.MODEL, [name])[name]


def write_column(kind: str, l: int, n: int) -> torch.Tensor:
    if kind == "neuron":
        return columns(f"model.language_model.layers.{l}.mlp.down_proj.weight")[:, n]
    for name in (f"model.language_model.layers.{l}.linear_attn.out_proj.weight", f"model.language_model.layers.{l}.self_attn.o_proj.weight"):
        try:
            return columns(name)[:, n]
        except KeyError:
            continue
    raise KeyError(l)


@functools.cache
def embeddings() -> torch.Tensor:
    nm = projections.names(tc.MODEL)
    E = tensors(tc.MODEL, [nm["embed"]])[nm["embed"]]
    keep = parts()["keep"]
    return projections.embed_rows(tc.MODEL, E), projections.embed_rows(tc.MODEL, E[keep]).float().mean(0)


def frames(g: dict) -> tuple[list[str], torch.Tensor, torch.Tensor]:
    """Each written node's id and its write in the R frame ``[n, d]`` (the penultimate layer's output) and the S frame
    ``[n, d]`` (a covector on the embeddings)."""
    p = parts()
    E, mean = embeddings()
    ids, vR, vS = [], [], []
    for nd in g["nodes"]:
        if nd["kind"] in ("neuron", "attn"):
            w = (nd["act"] * write_column(nd["kind"], nd["layer"], nd["unit"]).float()).to(DEV)
            l = nd["layer"]
            r = transport(w[:, None], p["J"][l].to(DEV).float())[:, 0] if l < len(p["J"]) else w
            s = w @ p["PK"][l].to(DEV).float()
        elif nd["kind"] == "emb":
            e = (E[g["ids"][nd["pos"]]].float() - mean).to(DEV)
            r, s = p["K_pen"] @ e, e
        else:
            continue
        ids.append(nd["id"])
        vR.append(r)
        vS.append(s)
    return ids, torch.stack(vR), torch.stack(vS)


def cosines(V: torch.Tensor, G: torch.Tensor) -> torch.Tensor:
    M = V @ G
    n = (M * V).sum(-1).clamp_min(1e-30).sqrt()
    return (M @ V.T) / n[:, None] / n[None, :]


def reads(vR: torch.Tensor, vS: torch.Tensor, k: int = 6) -> dict:
    """A write's top tokens: through the readout (``R``, probabilities) and against the embeddings (``S``, cosine)."""
    p = parts()
    probs, ix = read(vR.T.contiguous(), p["unembed"], p["gamma"], None, k=k)
    _, lo = read(-vR.T.contiguous(), p["unembed"], p["gamma"], None, k=k)  # what it lowers most (the readout is odd)
    sc = (vS / vS.norm(dim=-1, keepdim=True)).half() @ p["emb"].T
    sc = sc.float() / p["emb"].float().norm(dim=-1)[None]
    top = sc.topk(k, dim=-1)
    dec = tc.vocab()
    keep = p["keep"]
    return [{"R": [(dec[int(keep[i])], round(float(q), 3)) for q, i in zip(pr, ii)],
             "R_low": [dec[int(keep[i])] for i in il],
             "S": [(dec[int(keep[i])], round(float(v), 3)) for v, i in zip(vs, ii2)]}
            for pr, ii, il, vs, ii2 in zip(probs.tolist(), ix.tolist(), lo.tolist(), top.values.tolist(), top.indices.tolist())]


def sims(args) -> None:
    for gk in args.rest or tc.GRAPHS[:3]:
        g = json.loads((tc.OUT / "graphs" / f"{gk}.json").read_text())
        ids, vR, vS = frames(g)
        cR, cS = cosines(vR, parts()["GR"]), cosines(vS, parts()["GS"])
        iu = torch.triu_indices(len(ids), len(ids), 1)
        a, b = cR[iu[0], iu[1]].cpu().numpy(), cS[iu[0], iu[1]].cpu().numpy()
        same = np.minimum(a, b)
        print(f"{gk}: {len(ids)} writes; pairs' cos_R quantiles " + " ".join(f"{q:.2f}" for q in np.quantile(a, [.5, .9, .99, .999])) +
              "; cos_S " + " ".join(f"{q:.2f}" for q in np.quantile(b, [.5, .9, .99, .999])) + f"; corr {np.corrcoef(a, b)[0, 1]:.2f}")
        print("  pairs with min(cos_R, cos_S) above: " + "  ".join(f"{t}: {(same >= t).sum()}" for t in (0.2, 0.3, 0.4, 0.5, 0.6, 0.7)))
        byid = {nd["id"]: nd for nd in g["nodes"]}
        order = np.argsort(-same)
        rd = reads(vR, vS, 4)
        for t in (0.7, 0.5, 0.35, 0.25):
            sel = [k for k in order if same[k] < t + 0.05 and same[k] >= t][:4]
            for k in sel:
                i, j = int(iu[0, k]), int(iu[1, k])
                print(f"  same {same[k]:.2f} (R {a[k]:+.2f} S {b[k]:+.2f}): {_name(byid[ids[i]], g)} [{_r(rd[i])}]  ~  {_name(byid[ids[j]], g)} [{_r(rd[j])}]")


def _name(nd: dict, g: dict) -> str:
    where = f"@{nd['pos']}{g['toks'][nd['pos']]!r}"
    return f"token{where}" if nd["kind"] == "emb" else f"{nd['name']}{where}"


def _r(rd: dict, n: int = 3) -> str:
    return ",".join(t for t, _ in rd["R"][:n]) + " | " + ",".join(t for t, _ in rd["S"][:n])


def cluster(cR: torch.Tensor, cS: torch.Tensor) -> np.ndarray:
    same = torch.minimum(cR, cS).cpu().double().numpy()
    D = np.clip(1 - same, 0, 2)
    np.fill_diagonal(D, 0)
    Z = linkage(squareform(D, checks=False), "average")
    return fcluster(Z, 1 - SAME, "distance") - 1


ROOTS = ("question", "template", "start")


def roots(g: dict) -> dict:
    """Each node's relevance by where in the prompt it comes from, as shares of its own (``graph``'s exact ``roots``,
    which sum to it): the question's tokens, the template's (the chat template, instruction and prefill, which every
    prompt of a kind shares), and the template's first tokens (``start``, the sink among them)."""
    part = tc.parts(g["roles"], g["item"]["task"])
    where = np.array([ROOTS.index("question") if x == "content" else ROOTS.index("start") if x == "start" else ROOTS.index("template")
                      for x in part])
    out = {}
    for nd in g["nodes"]:
        if "roots" not in nd or nd["kind"] == "start":
            continue
        r = np.array(nd["roots"])  # shares: they sum to 1
        out[nd["id"]] = (np.bincount(where, weights=r, minlength=3), r)
    return out


def build_one(gk: str, verbose: bool = True) -> dict:
    g = json.loads((tc.OUT / "graphs" / f"{gk}.json").read_text())
    T = g["T"]
    ids, vR, vS = frames(g)
    p = parts()
    cR, cS = cosines(vR, p["GR"]), cosines(vS, p["GS"])
    byid = {nd["id"]: nd for nd in g["nodes"]}
    units = [k for k, i in enumerate(ids) if byid[i]["kind"] != "emb"]
    lab = np.zeros(len(ids), dtype=int)
    lab[units] = cluster(cR[units][:, units], cS[units][:, units])
    tok_rep = {}
    for k, i in enumerate(ids):
        if byid[i]["kind"] == "emb":
            tid = g["ids"][byid[i]["pos"]]
            lab[k] = tok_rep.setdefault(tid, lab[units].max() + 1 + len(tok_rep))
    rt = roots(g)
    col = {i: int(c) for i, c in zip(ids, lab)}
    reps = []
    for c in range(lab.max() + 1):
        mem = [k for k in range(len(ids)) if lab[k] == c]
        reps.append({"id": f"r{c}", "members": [ids[k] for k in mem]})
    # a representation's write: its members' writes summed (each already carries its activation's sign and size)
    RV = torch.stack([vR[[ids.index(m) for m in r["members"]]].sum(0) for r in reps])
    SV = torch.stack([vS[[ids.index(m) for m in r["members"]]].sum(0) for r in reps])
    rd = reads(RV, SV)
    Vc = [c["V"] for c in g.get("cands", [])]

    def weight(m):  # a node's largest share of any target: what a representation's roots are weighted by
        nd = byid[m]
        return max([abs(nd["R"]) / abs(T)] + [abs(x) / abs(v) for x, v in zip(nd.get("Rc", []), Vc)])
    for r, x in zip(reps, rd):
        r["reads"] = x
        r["size"] = sum(abs(byid[m]["R"]) for m in r["members"]) / abs(T)
        # each candidate's own trace (task_circuits.build_graph): the representation's size and signed share of that
        # candidate's centred logit, and its sector (task_circuits.sectors, on the summed shares)
        r["size_c"] = [sum(abs(byid[m]["Rc"][k]) for m in r["members"]) / abs(v) for k, v in enumerate(Vc)]
        r["Rc"] = [sum(byid[m]["Rc"][k] for m in r["members"]) / v for k, v in enumerate(Vc)]
        r["R"] = sum(byid[m]["R"] for m in r["members"]) / T
        if len(Vc) >= 2:
            sa, sd = r["Rc"][0], r["Rc"][1]
            r["shared"] = min(sa, sd) if sa > 0 and sd > 0 else max(sa, sd) if sa < 0 and sd < 0 else 0.0
            r["separating"] = sa - max(r["Rc"][1:])
        r["layers"] = sorted({byid[m]["layer"] for m in r["members"]})
        r["pos"] = sorted({byid[m]["pos"] for m in r["members"]})
        r["kinds"] = {k: sum(byid[m]["kind"] == k for m in r["members"]) for k in ("emb", "neuron", "attn")}
        w = np.array([weight(m) for m in r["members"]])
        r["roots"] = (sum(rt[m][0] * weight(m) for m in r["members"]) / w.sum()).tolist()
        bytok = sum(rt[m][1] * weight(m) for m in r["members"]) / w.sum()
        r["root_toks"] = [(int(q), round(float(bytok[q]), 3)) for q in np.argsort(-np.abs(bytok))[:4]]
    # edges: flows summed between representations (and into the logit, from start)
    E = {}
    internal = between = 0.0
    for e in g["edges"]:
        s = col.get(e["src"], e["src"])
        d = col.get(e["dst"], e["dst"])
        s = f"r{s}" if isinstance(s, int) else s
        d = f"r{d}" if isinstance(d, int) else d
        fc = [f / v for f, v in zip(e.get("flows", []), Vc)]
        if s == d:
            internal += abs(e["flow"])
            reps[int(s[1:])].setdefault("carried", 0.0)
            reps[int(s[1:])]["carried"] += e["flow"] / T
            continue
        between += abs(e["flow"])
        x = E.setdefault((s, d), {"flow": 0.0, "flows": [0.0] * len(Vc), "via": {}})
        x["flow"] += e["flow"] / T
        x["flows"] = [a + b for a, b in zip(x["flows"], fc)]
        if e["dst"] in byid and byid[e["dst"]]["kind"] in ("neuron", "attn"):
            x["via"][byid[e["dst"]]["name"]] = x["via"].get(byid[e["dst"]]["name"], 0.0) + e["flow"] / T
    edges = [{"src": s, "dst": d, "flow": x["flow"], "flows": x["flows"], "via": sorted(x["via"].items(), key=lambda kv: -abs(kv[1]))[:4]}
             for (s, d), x in E.items()]
    # related: representation pairs whose writes are similar but not the same (mean over member pairs)
    related = []
    S, Ss = torch.minimum(cR, cS).cpu().numpy(), cS.cpu().numpy()
    for a in range(len(reps)):
        for b in range(a + 1, len(reps)):
            ia, ib = [ids.index(m) for m in reps[a]["members"]], [ids.index(m) for m in reps[b]["members"]]
            tok = reps[a]["kinds"]["emb"] or reps[b]["kinds"]["emb"]
            if reps[a]["kinds"]["emb"] and reps[b]["kinds"]["emb"]:
                continue
            v = float((Ss if tok else S)[np.ix_(ia, ib)].mean())
            if abs(v) >= RELATED:
                related.append({"a": reps[a]["id"], "b": reps[b]["id"], "same": v, "frame": "S" if tok else "RS"})
    out = {"key": gk, "T": T, "cands": [c["tok"] for c in g.get("cands", [])], "n_units": len(ids), "n_reps": len(reps), "reps": reps, "edges": edges, "related": related,
           "flow_internal": internal / (internal + between), "logit_in": sum(e["flow"] for e in edges if e["dst"] == "logit")}
    if verbose:
        report(out, g)
    return out, RV.cpu(), SV.cpu()


def report(rep: dict, g: dict) -> None:
    it, toks = g["item"], g["toks"]
    print(f"\n=== {rep['key']}: {it['q']!r} → {it['answer']!r} vs {it['distractor']!r}  T {rep['T']:+.2f}: {rep['n_units']} writes → "
          f"{rep['n_reps']} representations; {rep['flow_internal']:.0%} of |flow| within one; into the logit {rep['logit_in']:+.2f}")
    big = sorted(rep["reps"], key=lambda r: -r["size"])
    for r in big[:24]:
        k = r["kinds"]
        mem = f"{k['emb']}t {k['neuron']}n {k['attn']}a"
        pos = ",".join(repr(toks[p]) for p in r["pos"][:4]) + ("…" if len(r["pos"]) > 4 else "")
        ro = r["roots"]
        print(f"  {r['id']:4s} size {r['size']:5.2f}  {mem:11s} L{r['layers'][0]}–{r['layers'][-1]:<2d} at {pos:28s} "
              f"roots q {ro[0]:+.2f} tmpl {ro[1]:+.2f} start {ro[2]:+.2f} (" + " ".join(f"{toks[q]!r}{v:+.2f}" for q, v in r["root_toks"][:3]) + ")\n"
              f"        R {', '.join(t for t, _ in r['reads']['R'][:6])}   lowers {', '.join(r['reads']['R_low'][:4])}   |   S {', '.join(t for t, _ in r['reads']['S'][:6])}")
    if rep.get("cands"):
        print(f"  by candidate ({', '.join(repr(c) for c in rep['cands'])}; shares of each one's centred logit):")
        for title, keyf in (("shared by answer and distractor", lambda r: r.get("shared", 0)), ("lowering both", lambda r: -r.get("shared", 0)),
                            ("separating the answer", lambda r: r.get("separating", 0))):
            print(f"   {title}:")
            for r in sorted(rep["reps"], key=keyf, reverse=True)[:6]:
                if keyf(r) <= 0:
                    continue
                k = r["kinds"]
                what = f"tok {toks[r['pos'][0]]!r}" if k["emb"] else f"{k['neuron']}n {k['attn']}a L{r['layers'][0]}–{r['layers'][-1]}"
                print(f"    {r['id']:5s} {what:22s} " + " ".join(f"{v:+.3f}" for v in r["Rc"]) +
                      f"   R {', '.join(t for t, _ in r['reads']['R'][:4])}   lowers {', '.join(r['reads']['R_low'][:3])}   S {', '.join(t for t, _ in r['reads']['S'][:4])}")
    name = {r["id"]: (("tok " + repr(g["toks"][r["pos"][0]])) if r["kinds"]["emb"] else ",".join(t.strip() or repr(t) for t, _ in r["reads"]["R"][:2]))
            for r in rep["reps"]}
    name.update(logit="LOGIT", start="start")
    print("  related (not the same; tokens in the S frame):")
    for x in sorted(rep["related"], key=lambda x: -abs(x["same"]))[:12]:
        print(f"    {x['a']:5s} {name[x['a']][:18]:18s} ~ {x['b']:5s} {name[x['b']][:18]:18s} {x['same']:+.2f} ({x['frame']})")
    print("  edges (|flow| ≥ 0.03 of T), via the target's reader-writers:")
    for e in sorted(rep["edges"], key=lambda e: -abs(e["flow"])):
        if abs(e["flow"]) < 0.03:
            break
        print(f"    {e['src']:5s} {name[e['src']][:18]:18s} → {e['dst']:5s} {name[e['dst']][:18]:18s} {e['flow']:+.2f}  via "
              + ", ".join(f"{u} {v:+.2f}" for u, v in e["via"][:3]))


def build(args) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for gk in args.rest or [p.stem for p in sorted((tc.OUT / "graphs").glob("*.json"))]:
        rep, RV, SV = build_one(gk)
        (OUT / f"{gk}.json").write_text(json.dumps(rep, ensure_ascii=False))
        torch.save({"R": RV, "S": SV}, OUT / f"{gk}.pt")


REP_MIN = 0.03  # of T: representations matched across graphs


def recur(args) -> None:
    """The graphs' representations (units', at least ``REP_MIN`` of T or of a candidate's own logit) matched across graphs by the same rule as within
    one (average linkage on ``min(cos_R, cos_S)`` of their writes, at least ``SAME``): those found in more than one
    graph, with the kinds of prompt they come from, their reads and roots. Writes ``rep/recur.json``."""
    p = parts()
    rows, RVs, SVs = [], [], []
    for path in sorted(OUT.glob("*.json")):
        if path.stem == "recur":
            continue
        rep = json.loads(path.read_text())
        V = torch.load(OUT / f"{path.stem}.pt")
        task = json.loads((tc.OUT / "graphs" / f"{path.stem}.json").read_text())["item"]["task"]
        for k, r in enumerate(rep["reps"]):
            size = max([r["size"]] + r.get("size_c", []))
            if r["kinds"]["emb"] or size < REP_MIN:
                continue
            rows.append({"graph": path.stem, "task": task, "id": r["id"], "size": size, "shared": r.get("shared", 0.0), "R": r["reads"]["R"][:4],
                         "S": r["reads"]["S"][:4], "roots": r["roots"], "layers": r["layers"]})
            RVs.append(V["R"][k])
            SVs.append(V["S"][k])
    RV, SV = torch.stack(RVs).to(DEV), torch.stack(SVs).to(DEV)
    lab = cluster(cosines(RV, p["GR"]), cosines(SV, p["GS"]))
    groups = []
    for c in range(lab.max() + 1):
        mem = [rows[k] for k in range(len(rows)) if lab[k] == c]
        graphs = sorted({m["graph"] for m in mem})
        if len(graphs) < 2:
            continue
        rd = reads(RV[lab == c].sum(0, keepdim=True), SV[lab == c].sum(0, keepdim=True))[0]
        groups.append({"graphs": graphs, "tasks": sorted({m["task"] for m in mem}), "n": len(mem), "size": sum(m["size"] for m in mem),
                       "shared": sum(m["shared"] for m in mem),
                       "reads": rd, "members": mem,
                       "roots": np.average([m["roots"] for m in mem], axis=0, weights=[m["size"] for m in mem]).tolist()})
    groups.sort(key=lambda x: (-len(x["graphs"]), -x["size"]))
    (OUT / "recur.json").write_text(json.dumps(groups, ensure_ascii=False))
    print(f"{len(rows)} representations of at least {REP_MIN} of T in {len({r['graph'] for r in rows})} graphs; "
          f"{len(groups)} recur, holding {sum(x['n'] for x in groups)} of them")
    for x in groups[:40]:
        ro = x["roots"]
        print(f"  {len(x['graphs']):2d} graphs ({', '.join(x['tasks'])}) size {x['size']:5.2f}  roots q {ro[0]:+.2f} tmpl {ro[1]:+.2f} start {ro[2]:+.2f}  "
              f"L{min(min(m['layers']) for m in x['members'])}–{max(max(m['layers']) for m in x['members'])}\n"
              f"      R {', '.join(t for t, _ in x['reads']['R'][:6])}   lowers {', '.join(x['reads']['R_low'][:4])}   |   S {', '.join(t for t, _ in x['reads']['S'][:6])}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=("build", "sims", "recur"))
    ap.add_argument("rest", nargs="*")
    args = ap.parse_args()
    globals()[args.what](args)


if __name__ == "__main__":
    main()
