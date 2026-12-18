# task-circuits-experiment

What Qwen3.5-9B computes on questions of different kinds. 120 questions of ten kinds are traced exactly, from the
answer's margin over a distractor back through every MLP neuron and attention neuron, under RelP's rules with what
decides where a mixer reads held (softmax patterns and gates, DeltaNet's mixing) and no replacement model. The results:
- the graphs, each node named by its catalog labels and reads and split by the input tokens it comes from;
- the residual read by the R- and S-lenses at every layer and position;
- the graphs merged into the representations their units write;
- what removing the top units does, where the softmax heads look and which units set that;
- the readout's weakest directions, which attention reads and the output can't.

Built on [neuron-lens](https://github.com/stdlogits/neuron-lens): its RelP rules, decoder stack and lenses, and its
catalog's labels and reads to name the units. Exploratory.

The findings are [docs/findings.md](docs/findings.md), under the section number neuron-lens's findings cite (§26). Read
them before making a claim. [docs/next.md](docs/next.md) sketches what's next: circuits of the model across
prompts (cumulative and representation circuits), not yet run.

## Findings

**26. Ten kinds of question, traced.** 120 questions of ten kinds (recall, arithmetic, two-hop recall, logic, theory of
mind, self-knowledge, knowing what it knows, IOI, translation, sentiment) were traced exactly through Qwen3.5-9B's
neurons and attention neurons, without a replacement model.
- **Circuits.** The graphs recover readable circuits: France read at its token, carried by a softmax head, and Paris
  written by one neuron. Removing their top units collapses the margin where random units don't.
- **The softmax layers move the answer.** The eight softmax layers move most of the answer to the last position, and
  choose between names. The 24 DeltaNet layers do little of that.
- **Suppression.** The last layers carry units that fire on the token about to be said and suppress it. Together they
  outweigh the units that write it.
- **The residual as spine.** Read at every layer and position without a target, the residual shows what the answer's
  trace leaves out: in the order prompt the template's cells build a plan (logic, comparisons, height, thinking), each
  step with readable writers and reads. With thinking on, the blank tokens between the reasoning's lines hold what the
  next line will say (transitive, 69 tokens before the model writes it), and the answer is there before the first step.
  A DeltaNet attention neuron's read splits over its memory's slots (query neurons), each written at known positions.
- **The siphonophore.** Each change in what a position says is traced back as a circuit of its own, strung along the
  residual beside the answer's. A read's last writers aren't its origin: tallest shows at " the" at L17, carried there
  from the comparison's own " taller" by L3 and named by a mid-layer superlative neuron, before any unit for tallest
  fires. With where a softmax head looks given its share (looks), the order prompt's choice shows as a contest of
  heads at the last position, their keys built at the names and their queries by earlier heads, one chain of them
  (L15, L19, L23, L27h1) following the question word.
- **Candidates traced alone.** Tracing each candidate's own logit, not only the margin between two, shows the sector
  both share and the margin cancels: a category (a capital city, a first name, a sentiment label) with its own writers
  and suppressors, from which item-specific units set the answer apart.
- **Representation graphs.** Merging units into the representations they write (after Vogel's adaptive representation
  model) keeps the steps readable and finds representations that recur across kinds of question, but compresses little.
- **The readout's blind directions.** Softmax attention reads the readout's weakest directions, and they carry part of
  the choice between names, not the names themselves.

Exploratory ([§26](docs/findings.md#26-circuits-by-task-ten-kinds-of-question-traced)).

## Layout

- `scripts/task_circuits.py` (§26): the prompts (`task_circuits_prompts.json`), with these parts:
  - checked, traced and compared by kind;
  - graphed with their flows and roots, for the margin and for each candidate token alone (`graph`);
  - the residual read by both lenses (`lens`);
  - the late units that write or suppress the answer (`writers`);
  - the graphs' units ablated in the real model (`ablate`);
  - the chain prompts told in and out of order (`order`);
  - free replies (`free`, `free_compare`, `free_locate`);
  - where a softmax head looks and which units set it (`decide`);
  - an HTML page of the results (`page`).
- `scripts/spine.py` (§26): the residual read at every layer and position through the R- and S-lens, each read's change
  split over the writes that made it and each top writer's activation over what it read, a DeltaNet attention
  neuron's also over the query neurons it reads through and the positions that wrote them; `think` adds thinking-on
  replies to spine.
- `scripts/siphon.py` (§26): the siphonophore. Every change of a position's top R-lens read is traced back as a target
  of its own (a *zooid*) under the trace's rules, where a mixer reads given its share (`Tracer.run(..., slots=True)`): a
  DeltaNet read split in thirds over its values and its query neurons' queries and keys, a softmax read's pattern
  share passed through its query and keys (a head's *look*), beside `T`'s trace, with every cell's R- and S-lens reads and each
  input token's end-to-end read. Its viewer, `scripts/siphon_page.html`, copied beside the graphs' page by `page`, is a
  zoomable map of the residual as lines down the page with the zooids budding off them, drawn in neuron-lens's marks
  (dots for neurons, tiles for attention neurons, diamonds for query neurons, hollow diamonds for looks, crosses for
  tokens); hover anything for
  its labels and reads, click a read to light its zooid. `margin` traces a softmax head's choice between the answer's
  mention and the distractor's under the same rules.
- `scripts/rep_graph.py` (§26): the graphs merged into representations (`build`), and representations matched across
  graphs (`recur`).
- `scripts/blind_subspace.py` (§26): the readout's weakest directions, `N`:
  - which weights read them (`reads`);
  - which units write them (`legibility`);
  - what swapping or patching them does (`swap`, `identity`).

  It reads `task_circuits.py`'s outputs.
- `data/summary/`: the parts' printed results. Traces, graphs, representations and the page go to `data/task_circuits/`
  and are not tracked; the page's viewer is `scripts/task_circuits_page.html`, copied there by `page`.

## Running

Requirements:
- Python 3.12 or later.
- A [neuron-lens](https://github.com/stdlogits/neuron-lens) checkout beside this one, installed editable. In it, from
  the [`stdlogits/neuron-lens`](https://huggingface.co/datasets/stdlogits/neuron-lens) dataset:
  - a local copy of Qwen3.5-9B's catalog (`data/catalog/qwen3.5-9b/`);
  - its token counts (`data/token_counts-qwen3.5-9b.pt`).

  The lenses and token reads come from the same dataset on demand.

```bash
uv pip install -e ../neuron-lens
uv pip install -r pyproject.toml
```

Scripts run from this repository's root, on Qwen3.5-9B in fp32 (`--device`: CUDA, else MPS; about 40 GB of memory). The
summaries are their printed output.

```bash
python scripts/task_circuits.py check          # each prompt's top tokens and T
python scripts/task_circuits.py trace          # every prompt's relevances (--set order|free for the other prompt sets)
python scripts/task_circuits.py compare        # the kinds against each other
python scripts/task_circuits.py graph <task> <i>
python scripts/task_circuits.py lens           # then writers, ablate, order, free, free_compare, free_locate, decide
python scripts/rep_graph.py build              # then recur
python scripts/spine.py think recall_00 order_00  # thinking-on replies, keyed think_<key>
python scripts/spine.py run recall_00 order_00 think_recall_00 think_order_00
python scripts/siphon.py run recall_00 order_00  # then margin, page
python scripts/task_circuits.py page
python scripts/blind_subspace.py reads         # then legibility, swap, identity
```

The module docstrings say what each part computes.

## Depends on

- The `neuron_lens` package:
  - RelP's propagation rules (`neuron_lens.rules`), the decoder stack (`neuron_lens.transport`) and the lenses
    (`neuron_lens.readout`, `metric`);
  - the catalog's tables: labels and `act_top` name the graphs' units, and the token reads name the tokens.

  `blind_subspace.py legibility` reads `null_share`, `vocab_kurt` and `write_R_z_val` from the reads table; the last of
  these moves when neuron-lens refits its R-lens. The traces themselves use no lens.
- Qwen3.5-9B from the Hugging Face Hub.

## Credits

By [@_a9lim](https://x.com/_a9lim) and [@treetowntree](https://x.com/treetowntree), with Claude. The code is
[MIT](LICENSE).
