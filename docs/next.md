# Next: circuits of the model, not of a moment

An idea, not a result; nothing here is measured yet. Findings stay in [findings.md](findings.md).

A traced circuit is one prompt at one moment. The question is what the model's computation looks like in general:
which units and representations feed which, across many prompts. Three versions, from roads to traffic to meaning.

## 1. Virtual weights: the roads

Edges from the weights alone: a unit's write read by a later unit's read row, attention through each head's OV and QK.
neuron-lens already builds these (the catalog's `edges` table). Its findings §12 marks the limit: on Qwen3-8B an edge's
push ranks an upstream unit's effect well (Spearman 0.87-0.90) but the in-edges name about a tenth of what drives a
pole when it fires; firing together does the rest. So this layer is a map of what could happen, kept beside the others
to show which roads carry traffic.

## 2. Cumulative circuits: the traffic

The traced flows summed over many prompts. The zooids are what make this general: `T`'s trace shows only what serves
the answer, while a colony traces every change in what any position says, so summed over a corpus it is the model's
computation at large rather than one task's. (Related in spirit: global weights scaled by co-activation statistics in
Anthropic's circuit-tracing work; here the traffic would come from exact traces instead.)

- **Positions collapse into roles.** A flow is within a position, or from another position labelled by what is there
  (a name, the question, the template, the token before), so the graph is unit to unit with that label on each edge.
- **Each zooid counts as shares of its own read**, so every read weighs the same.
- **An edge is a distribution, not a number**: how often it carries traffic, how much, with which signs. An edge that
  helps in some prompts and suppresses in others is a finding a signed sum would hide.

## 3. Representation circuits: the meaning

Units mapped onto what they write (`rep_graph.py`'s clusters, matched across prompts by `recur`), and the summed zooid
flows drawn between representations: "superlatives as a class → tallest", "capital + France → capital city → Paris",
each edge carrying the units that do the turning and the prompts it happens in. A neuron that writes two things in two
contexts lands in two nodes, so polysemanticity costs less here than in a unit graph.

With looks (the look rule), the edges come in two kinds:

- **Carry (OV):** a representation moved or turned into another.
- **Steer (QK):** a representation making heads look at another. The order prompt shows one already: name identity at
  the keys, the question word reaching the query through L15h3, L19h15, L23h0 and L27h1.

Aggregated, the steer edges would show what the model's attention is organised around; we know of no one drawing that
layer.

## A first run

- Colonies for all 120 prompts (about 100 zooids each, some 12k traces): a GPU job, not a laptop one.
- Build version 3 with both kinds of edge, version 1's weight edges beside it, and version 2 on the way.
- A viewer in the siphonophore's style: representations as nodes, carry and steer edges drawn apart, each edge opening
  onto its units and the prompts where it fires.

Open questions: how to name a representation that spans many units without collapsing it into one label; whether
role-labelled positions generalise beyond these templates (free text has no roles); how much of a cumulative edge's
spread is real variation and how much is the cluster rule's.
