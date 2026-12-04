# AGENTS.md

Notes for coding agents and contributors. [README.md](README.md) is the overview and [docs/findings.md](docs/findings.md)
the results (§26); read the findings before making a claim about a circuit.

## Boundaries

- A standalone repository (`stdlogits/task-circuits-experiment`), checked out beside a checkout of neuron-lens (its
  sibling directory, `../neuron-lens`). It depends on the [neuron-lens](https://github.com/stdlogits/neuron-lens) package for
  RelP's rules, the decoder stack and the catalog (`neuron_lens.catalog`, from that checkout's local copy), never on its
  scripts. Do not import other experiments or read their runtime artifacts.
- §26 keeps neuron-lens's global section number: its code, figures and Hub cards cite "findings §N", and its findings
  index says the section lives here. A new result folds into §26 or takes the next free number of that index, never a
  reused one. Findings record what was measured (setup, results with controls, limits), without dates, run costs or
  earlier versions.
- One path for relevance: `task_circuits.py`'s trace (RelP with the attention patterns held, `FREEZE`), checked by its
  conservation (the residual's relevances sum to `T` at every layer). `blind_subspace.py` and the exploratory scripts in
  `data/task_circuits/` import it rather than re-deriving it.
- Compact results in `data/summary/`; everything else under `data/` is ignored, including the exploratory scripts in
  `data/task_circuits/` (`fen.py`, `dark/`).
- README, docs and comments name people only by the credit handles, and no hosts, machines or local paths: the
  repository may be published.

## Runtime

Scripts run from the repository root, on Qwen3-8B in fp32 (`--device`: CUDA, else MPS). One GPU process per GPU; on a
shared machine a job you didn't start isn't yours to stop or run beside. `trace` and `ablate` skip prompts already done
unless `--force`. The summaries are the parts' printed output, redirected to `data/summary/task_circuits_<part>.log` or
`blind_subspace_<part>.log`.
