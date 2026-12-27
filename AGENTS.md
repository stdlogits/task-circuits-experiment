# AGENTS.md

Context for working in `stdlogits/task-circuits-experiment`. [README.md](README.md) gives the overview and
[docs/findings.md](docs/findings.md) records the results (§26).

## Layout and dependencies

- Standalone repository checked out alongside `neuron-lens`. It relies on `relp` (`relp.conservative`, `relp.adapters`,
  `relp.rules`, `relp.ops`) for Euler-conserving prompt-level tracing, `rslens` for residual metrics and polar factors,
  and the reorganized `neuron-lens` package (`neuron_lens.data.catalog`, `neuron_lens.models.{arch,weights}`,
  `neuron_lens.units.{qk,readout}`) for model metadata, catalog tables, and readouts.
- §26 matches `neuron-lens`'s global findings index, where code, figures, and Hub cards cite "findings §N". New results
  fold into §26 or take the next unused index number. Findings document measured setups, controls, and limits without
  dates, run costs, or earlier-version logs.
- `scripts/task_circuits.py` provides the shared `Tracer` built on `relp.conservative.begin_trace` (`freeze_routing` and
  `slots` modes), with conservation checks confirming that residual relevances sum to `T` at every cut and graph inflows
  and roots sum to each node's relevance. `scripts/blind_subspace.py`, `scripts/rep_graph.py`, `scripts/siphon.py`, and
  `scripts/spine.py` import `task_circuits` directly.
- Compact summaries live in `data/summary/`; other runtime artifacts under `data/` are gitignored.
- Public docs and comments credit `a9lim` and `treetowntree` without hostnames, machines, or local paths.

## Runtime

Scripts run from the repository root on Qwen3.5-9B in fp32 (`--device`: CUDA, else MPS). `trace` and `ablate` skip
prompts whose outputs already exist unless `--force` is passed. Printed summaries are redirected to
`data/summary/task_circuits_<part>.log` or `blind_subspace_<part>.log`.
