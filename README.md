# task-circuits-experiment

What Qwen3-8B computes on questions of different kinds. 120 questions of ten kinds are traced exactly, from the
answer's margin over a distractor back through every neuron and attention head, under RelP's rules with the attention
patterns held and no replacement model: the graphs, where the strongest heads look and which units set that, what
removing the top units does, and the readout's weakest directions, which attention reads and the output can't. Built on
[neuron-lens](https://github.com/stdlogits/neuron-lens): its RelP rules and decoder stack, and its catalog's labels to
name the units. Exploratory.

The findings are [docs/findings.md](docs/findings.md), under the section number neuron-lens's findings cite (§26). Read
them before making a claim.

## Findings

**26. Ten kinds of question, traced.** 120 questions of ten kinds (recall, arithmetic, two-hop recall, logic, theory of
mind, self-knowledge, knowing what it knows, IOI, translation, sentiment) were traced exactly from the answer's margin
over a distractor back through Qwen3-8B's neurons and heads, without a replacement model. The graphs recover known
circuits (IOI's name movers and S-inhibition head, two-hop recall resolving its bridge at the landmark), and removing
their top units flips the answers where random units don't. The middle layers sort questions by kind and the late ones
by their answer. The choice among candidates travels largely in directions the output readout can't see: attention's
queries and keys read them at 2-12 times chance, and swapping that 5% of the residual between two names makes the model
answer the other name, where a random 5% never does. Exploratory
([§26](docs/findings.md#26-circuits-by-task-ten-kinds-of-question-traced)).

## Layout

- `scripts/task_circuits.py` (§26): the prompts (`task_circuits_prompts.json`) checked, traced, compared by kind and
  graphed with their flows; the graphs' units ablated in the real model; the chain prompts told in and out of order
  (`order`); free replies (`free`, `free_compare`, `free_locate`); where a head looks and which units set it (`decide`);
  and an HTML page of the results (`page`).
- `scripts/blind_subspace.py` (§26): the readout's weakest directions, `N`: which weights read them (`reads`), which units
  write them (`legibility`), and what swapping or patching them does (`swap`, `identity`). It reads
  `task_circuits.py`'s outputs.
- `data/summary/`: the parts' printed results. Traces, graphs and the page go to `data/task_circuits/` and are not
  tracked; so are the exploratory scripts beside them (`fen.py`, `dark/`), which import `task_circuits` and run from the
  repository's root.

## Running

Python 3.12 or later, with a [neuron-lens](https://github.com/stdlogits/neuron-lens) checkout beside this one, installed
editable, and in it a local copy of Qwen3-8B's catalog (`data/catalog/qwen3-8b/`, from the
[`stdlogits/neuron-lens`](https://huggingface.co/datasets/stdlogits/neuron-lens) dataset) for the units' labels and
reads.

```bash
uv pip install -e ../neuron-lens
uv pip install -r pyproject.toml
```

Scripts run from this repository's root, on Qwen3-8B in fp32 (`--device`, CUDA, else MPS). The summaries are their
printed output.

```bash
python scripts/task_circuits.py check          # each prompt's top tokens and T
python scripts/task_circuits.py trace          # every prompt's relevances (--set order|free for the other prompt sets)
python scripts/task_circuits.py compare        # the kinds against each other
python scripts/task_circuits.py graph <task> <i>
python scripts/task_circuits.py ablate         # then order, free, free_compare, free_locate, decide, page
python scripts/blind_subspace.py reads         # then legibility, swap, identity
```

The module docstrings say what each part computes.

## Depends on

- The `neuron_lens` package: RelP's propagation rules (`neuron_lens.rules`), the decoder stack (`neuron_lens.transport`)
  and the catalog's tables: labels and `act_top` name the graphs' units, and `blind_subspace.py legibility` reads
  `null_share`, `vocab_kurt` and `write_R_z_val` from the reads table, the last of which moves when neuron-lens refits
  its R-lens. The traces themselves use no lens.
- Qwen3-8B from the Hugging Face Hub.

## Credits

By [@_a9lim](https://x.com/_a9lim) and [@treetowntree](https://x.com/treetowntree), with Claude. The code is
[MIT](LICENSE).
