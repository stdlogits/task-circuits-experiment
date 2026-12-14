# Circuits by task

The findings of this experiment. Their section numbers are shared with
[neuron-lens's findings](https://github.com/stdlogits/neuron-lens/blob/main/docs/findings/README.md), whose index lists
every section, says where each one lives, and defines the terms used here (poles, `act_top`, the depth bands, kept
tokens, attention neurons). A section not in this document is linked where it is cited.

Prompts traced whole: what a model computes on questions of different kinds, which representations its units read and
write, and what the lenses do and don't read of it (§26). Exploratory.

### §26. Circuits by task: ten kinds of question, traced

**Setup** ([`scripts/task_circuits.py`](../scripts/task_circuits.py), [`scripts/rep_graph.py`](../scripts/rep_graph.py),
[`scripts/blind_subspace.py`](../scripts/blind_subspace.py); Qwen3.5-9B in fp32).
- **Model.** 32 layers: Gated DeltaNet in three of every four, gated softmax attention in every fourth (L3, L7, …, L31).
  The units are the MLP neurons (12,288 a layer) and the attention neurons
  ([§31](https://github.com/stdlogits/neuron-lens/blob/main/docs/findings/attention-neurons.md)): each channel of a mixer's
  output projection's input, its gate applied, 4,096 a layer. A head is its channels summed.
- **Prompts** ([`scripts/task_circuits_prompts.json`](../scripts/task_circuits_prompts.json)): ten kinds of 10-14
  questions each (recall, arithmetic, two-hop recall, logic, theory of mind, self-knowledge, knowing what it knows, IOI,
  translation, sentiment), each with a one-token answer and a distractor, in the chat template with thinking off and an
  `Answer:` prefill. 118 of 120 put the answer above the distractor. The two misses are "Do you know who Michael Batkin
  is?" and "…Jeremy Fenwhistle…", which the model says it knows (and, asked freely, describes: a paleobotanist, a
  children's television character).
- **Relevance.** `T`, the answer's logit minus the distractor's at the last position, is traced under RelP's rules with
  what decides where a mixer reads held at its value: the softmax patterns and output gates (the gate under RelP's own
  rule would not conserve), and DeltaNet's queries, keys, write strengths and decay. Held, a DeltaNet head's output is
  linear in its values, `o_t = Σ_s C[t, s] v_s`, with `C` its mixing (signed, unnormalised); its output gate keeps RelP's
  identity and half rules. The residual's relevances sum to `T` at every layer on every prompt (within 10⁻⁶ of `T`).
- **Candidates.** Beside `T`, each graph traces five *candidates* one by one: the answer, the distractor and the
  model's next most likely tokens (one per spelling), each by its own logit centred over the vocabulary (the softmax
  ignores what raises every token alike). A trace is linear in its target, so the answer's trace minus the
  distractor's is `T`'s, unit by unit (within 7·10⁻⁶).
- **Graphs.** Twenty-one prompts get graphs: the units past 1% of `T` or of a candidate's logit outside the template's
  first tokens, at most 160 neurons and 120 attention neurons, the tokens, and the flows between them, for every target.
  A node's inflows sum to its relevance for each target (within 2.4·10⁻⁶ of that target), and its *roots* split it by
  the input token it comes from (one backward pass from its activation, the same split for every target; they sum to
  it within 2·10⁻⁶).
- **Reads.** Each unit carries its catalog labels and weight reads (what it reads through the S- and R-lens, what it
  writes through the R-lens), each token its end-to-end read ([§28](https://github.com/stdlogits/neuron-lens/blob/main/docs/findings/tokens.md)),
  and each graph the residual read by both lenses at every layer and position, beside the part the graph's own units
  wrote.
- **Ablation** zeroes units in the real model (no RelP, patterns free), against as many random units at the same layers
  and positions.

**The graphs recover circuits.**
- **Recall** ("the capital of France"): units read France at its token from L2 (L2 n3067, L6 n3586, L20 n287), softmax
  head L23h8 reads " France" (0.64 of its pattern) into the last position, and L26 n5893, which fires on Paris and France
  and writes Paris, writes it at the last three positions. Two-hop recall reads the bridge at the landmark (L2 n15 fires
  on "Eiffel"), L23h8 reads " Eiff"/"el" into the last position, and the same L26 n5893 writes Paris.
- **Choosing a name.** IOI's name mover is L27h5 (0.71 of its pattern on Mary, 0.51 of `T`), with L23h3 reading the
  repeated subject John (0.69). In logic and the order control the same heads move the answer: L27h4, L27h5, L27h1 and
  L31h14.
- **Arithmetic** is written at the last position by units that fire on and write the digit (L30 n7492, "the digit five").
- **Removal.** Removing a graph's 5-40 most relevant units moves `T` far down in every graph (recall flips to London at
  20, logic and the "shortest" order prompt to Tom at 40, two-hop recall to a format token, IOI to " his"), while as many
  random units leave `T` within 0.16. One at a time, a unit's effect tracks its relevance at r 0.71-0.98 on nineteen
  graphs and −0.06 and −0.34 on the two arithmetic ones, whose units stand in for each other. A free reply resists
  more: its `T` is two to four times the constrained one, and forty units leave self-knowledge's free "AI" at 15.

**The answer is moved by the softmax layers.** Relevance moves between positions only through the mixers, and the eight
softmax layers carry 60% of the share of `T` the last position gains over the network (L19 +0.17, L23 +0.09, L27 +0.13,
L31 +0.11 on average; the 24 DeltaNet layers the other 40%). Half of `T` sits at the last position entering L24 for most
kinds (after L23), L19 for knowing what it knows, L28 for IOI. The R-lens reads the answer there as its top token from
the same depths: entering L24 for recall and two-hop recall, L28 for logic, order, IOI and theory of mind. The DeltaNet
heads most relevant at the last position mix the names at about 0.001; the softmax movers attend to the answer at
0.20-0.25.

**The last layers suppress what they predict.** At the last position from L19, the units whose write lowers the answer's
logit (z ≤ −10 over the vocabulary, read by the readout directly) carry more relevance than those that raise it, in every
graph but translation: logic +0.31 written against −0.88 suppressed, the order prompts about +0.3 against −1.0 to −1.5,
recall +0.61 against −0.61, yes/no prompts about ±2-3 `T` on each side with the distractor's suppressors as large. Each
suppressor fires on one token and lowers that token most of the vocabulary: L31 n8563 fires on "Ben" and lowers " Ben"
(z −32), L31 n649 does the same for Tom (−30), L31 n6036 for AI (−40), L31 n4754 for No (−45). They scale with the
prediction: n649 fires at 0.80 of its top when Tom is the answer (−0.73 of `T`) and 0.25 when Ben is (+0.35, suppressing
the distractor). The margin is a difference of writers and suppressors that both follow the answer. Translation has
neither: no unit at the last position writes or suppresses " maison" itself; French function words and "home/house"
units meet there, and removing the top forty units drops `T` from 10.4 to 1.5.

**Representation graphs.** After Vogel's adaptive representation model (a representation is anything readable or
writable in the residual that changes behaviour; a neuron reads representations and writes others), each graph is merged
into representations: two units' writes are the same where they read alike both ways, through the R-lens at the
penultimate layer in the readout's metric (what they make the model say) and against the S-lens's footprints in the
embeddings' metric (which input tokens they look like), `min(cos_R, cos_S) ≥ 0.4`, clustered by average linkage. Tokens
stay roots. Edges are the flows summed between representations, each through the reader-writers that link them.
- **Read by eye, they name the steps.** Recall's graph has a France representation (4 neurons and 5 attention neurons,
  L16-L29, from " France" to the last position, reading 法国, France, French) that feeds a Paris representation (L26
  n5893 at four positions) through n5893, which writes the logit, beside spelling representations ("Par", "P") that push
  for and against. Similar but not the same: Paris and France meet at cosine 0.2-0.3.
- **They compress little.** 161-311 writes become 116-248 representations; 0-5% of the flow stays within one. Most late
  units at the last position write directions of their own (letter forms, function words), and most writes have no
  second unit in their graph that reads the same.
- **They recur.** Matched across the 21 graphs by the same rule, 223 of 1,139 representations (past 3% of `T` or of a
  candidate's logit) recur, 834 writes among them: France in recall, two-hop recall and translation; Ben's and Tom's
  identities (L22 n2118, n8142) and their suppressors in logic and order; a first-name representation (Andrew, Richard,
  Stephen, Peter) in IOI, logic and order; "cities" and "London, Paris" in recall and two-hop recall; a "P"
  representation shared by Paris and Positive; and in theory of mind and knowing what it knows a family of yes and no
  writers (L21-L29), no and yes suppressors (L31), "not yet / but not" (在未, 而未, 但并不) and "neither, only, -less".
  Two generic directions (function words and punctuation) recur in 20 and 21.
- **Roots.** The first units on a content token are rooted in it (L2 and L6 France units 0.88-0.94 in the question, 0.53
  -0.75 in " France" itself); the late representations at the last position in the question for 0.3-0.5, the template
  for 0.2-0.3 and the template's first token (the sink) for 0.2-0.3, alike across representations: Vogel's inherent and
  dependent roots, mixed in every late representation.

**The candidates share most of their logits.** Traced alone, each candidate's centred logit is mostly what the answer
and the distractor have in common: `T` is 0.18-0.46 of the answer's own logit on questions with a content answer (0.78
for the free self-knowledge reply) and 0.08-0.10 on yes/no questions. The template's first tokens (the sink) give 0.24-0.47 of every candidate's logit, nearly
the same for each (about 0.5 for `<|im_end|>`). Between the answer and the distractor, raising both and not the model's
other candidates, sits a *category* sector:
- **Recall and two-hop recall:** "London, Paris" (an L26 neuron and three attention neurons; +0.06 of Paris's logit,
  +0.08 of London's), "cities" (L5), "capital" (L2), "Washington, 北京" attention neurons (L25).
- **Names:** in IOI a first-name representation at L30-L31 (Andrew, Richard, Stephen) gives +0.07 of Mary's logit and
  +0.14 of John's; the same representation in logic and order.
- **Sentiment:** "positive, Positive" (L26-L28) raises both labels (+0.06, +0.08).
- **Translation:** "home, Home" (L25-L31) raises maison and casa (+0.04, +0.08).

The category has its suppressors too, lowering both and not the rest: city names (L27-L31, writes that lower "London,
Paris": −0.06 and −0.09), "house" in translation (L29-L31: maison −0.08, casa −0.14), the sentiment labels (an L30
neuron: −0.10, −0.16), male first names (L31 n1537). Item-specific units separate the answer from the category (France
and L26 n5893 for Paris; the name-identity units for Tom and Ben). So at the category level as at the token's, the
margin is a difference: units that write the field of candidates and units that suppress it, with the answer set apart
by what only it has. In the yes/no graphs the shared sector is small.

**Kinds of question.**
- **Association by kind, motor by answer.** Over each prompt's units (relevance per pole, neurons and attention neurons,
  centred), among 27 questions of four kinds that all answer yes or no: in the association band (L3-L18), same kind +0.22
  against other kinds −0.13, same answer +0.18 against opposite −0.24; in the motor band (L19-L31), same answer +0.57
  against opposite −0.61. A prompt's nearest neighbour in the association band is of its own kind for 81% of prompts.
- **Where the template holds the answer.** The template's tokens hold up to 0.42 of `T` (arithmetic at L24), 0.41
  (self-knowledge at L16); IOI's question holds 0.61 at L23.
- **Order, not recency.** 64 chain prompts (taller or shorter, older or younger, told in order or with the statements
  swapped, asked for either end, four sets of names) are all answered right, the swapped ones too, where the last name
  told is always the middle one. The movers attend to the answer's mention wherever it was told (0.20-0.25, against
  0.04-0.08 for the other end and 0.05 for the middle).
- **Where the choice is made.** Traced as its own target (q/k norms held, the half rule on the bilinear score, which
  gives the query half the margin), L27h1's preference for the answer's mention over the other end's sits half on the
  names themselves (keys: name-identity units at the name, L0 n9548 and L22 n8142 for Tom, L0 n4251 and L22 n2118 for
  Ben) and half at the last position, built by earlier softmax heads that have already brought the chosen name there:
  L19 a3984 (0.82 of its pattern on " Ben") and L23 a155 and a65, attention neurons labelled as reading back a first
  letter (B, T). The same head picks Tom for "tallest" and Ben for "shortest" on the same statements.
- **Free replies** (no instruction or prefill, greedy; the answer's first appearance outside sentences that restate the
  question, six set by hand after reading every reply; 99 of 110 traced, all right): a free trace's units match its own
  constrained trace (0.64-0.71 by band) far more than other questions of its kind (0.15-0.28). Where the model works
  first, its own words carry the answer: at L19, arithmetic 0.52 of `T`, two-hop 0.34, logic 0.30.

**What the output can't read.** `N` is the readout's weakest directions: the bottom 1-10% of the right-singular
directions of `W_U diag(γ_f)` (as `null_share`), without the residual's eleven largest dimensions at the template's
first token ([§9](https://github.com/stdlogits/neuron-lens/blob/main/docs/findings/units-in-context.md#9-attention-sinks-the-outputs-temperature-and-entropy-neurons);
about 20-140 times the median there).
- **Softmax attention reads it.** Queries and keys of the softmax layers put up to 10 times chance of their energy in the
  bottom 1% (layer medians), more with depth: 0.01-0.03 at L3-L19, 0.03-0.05 at L23, 0.08-0.10 at L27 and L31, at most
  0.17 for one head. DeltaNet's queries and keys read it at 1-2 times chance, values, output gates and the MLPs' read
  rows at chance or less.
- **It carries part of the choice.** Swapping the bottom 5% between the answer's and the other end's mentions, at one
  layer, lowers `T` from 5.4 to 2.0-4.0 at L12-L20 and moves the movers' attention onto the other end (0.04 to 0.09-0.15);
  the bottom 10%, to 0.9-2.4, and the answer then loses in 14-19% of the 64 prompts. Random subspaces of its size
  leave `T` within 0.4. From L24 on, the swap does less, and at L28 nothing.
- **It doesn't hold a name's identity.** Asked to repeat a name, the model says the other name in none of 44 pairs when
  the bottom 5% is patched in from that name's prompt at L12-L24, and in at most 5% for the bottom 10%; never for random
  subspaces, and every time when the whole residual is patched.
- **Choice units write it a little more.** At the answer's token, the units that build a mover's key write into `N`
  more than those carrying the answer's identity (`null_share` z +1.90 against +0.17 within their layers, permutation p
  0.07).

**The residual as spine** (`spine.py`; recall and the first order prompt, each with thinking off and on). Nothing here
is traced from the answer: the residual at each layer and position is read through both lenses, and every read is split
over the writes that put it there.
- **Setup.** The residual entering a layer is the embedding plus every earlier unit's write at that position (exactly:
  the writes sum to it within float rounding). A lens read with its norm's scale held is linear in it: R reads token
  `t`'s centred logit through the R-lens (the readout itself after the last layer), S its cosine with `t`'s centred
  embedding through the S-lens's polar factor. From one layer to the next a read changes by what the layer wrote, read
  at the new cut, and by *drift* (what was there, read again by the next lens and norm); the two sum to the change
  within 1.5·10⁻⁵. A cell's *events* are the tokens near the top of its read that rose or fell most, each split into
  drift, the mixer, the MLP and the units that wrote it. A unit's own activation splits over the embedding and the
  earlier writes it reads, with its nonlinearity under RelP's identity and half rules and where it reads held (within
  10⁻⁵), for the top two units of each cell's top events (4,770 and 6,664 splits).
- **The lenses divide the work.** Below about L10 the R-lens reads punctuation and function words everywhere, while
  the S-lens names each position's token (France, tallest, Tom) from the embedding up. From L10 the R-lens names what a
  position holds: at " France", 大革命 at L6, then "France, Paris, countries" at L10 and 巴黎/Paris at L22-L26; at the
  question's last tokens, what would come next ("difference, main, purpose" after "What is the").
- **The plan shows at the template.** In the order prompt the R-lens reads, at `<|im_start|>`, "chain, logic" at L15,
  "comparisons" at L19 and "height, 身高" from L23; at the newline before it "logic, 逻辑" from L15; at `<think>` 思考
  at L23 and "Thinking" at L27. "Tom" appears at the template's last newlines and `</think>` from L27, as at the last
  position. Each step has its writers: at `<|im_start|>`, an L19 attention neuron (a19.627, "level, tier") that reads
  57% of its activation from the first " taller" and 25% from the second, and an L19 neuron (n19.8285, "equality and
  comparison") writing "compared"; at L23, n23.6388 ("height, tall, 身高") writes "height" there (+10.5).
- **The answer arrives as the circuits found.** At the last position the R-read is format and "None, 不确定" until L22,
  "who, Who" at L23 and Tom at L27 (+15.1, nearly all from the softmax mixer); the attention neuron that writes most of
  it (a27.1438) reads 87% of its activation from "Tom" at position 3, and 46% of that from the Tom identity unit (L22
  n8142). In recall, Paris arrives at L23 through two softmax attention neurons and grows at L26 through n5893.
- **Writes are made of many reads.** A neuron's largest source gives a median 11% of its activation (90th percentile
  29%); an attention neuron reads most at its own position in 75% of cases, and its most-read position gives a median
  53%. Of the R-reads that rise by more than one logit from L8 on, the MLP writes a median 0.9 of the rise and the
  mixer 0.4, and drift takes back 0.3: what was there reads weaker at the next cut, and the writes make up for it.
- **DeltaNet reads go through slots.** A DeltaNet attention neuron's activation also splits exactly over its key head's
  query neurons (neuron-lens §34), each channel `c` a memory slot: its query at the reading position times what the
  slot holds, `q̂_{p,c} S_p[c, j]`, and each slot's part over the positions that wrote it, `q̂_{p,c} Γ_pr k̂_{r,c} u_r[j]`,
  `u_r` the part of position `r`'s value the memory didn't already predict (within 8·10⁻⁶; the slot's query and its
  top writer's key split over what they read, within 4·10⁻⁵). Of the 1,302 and 1,768 DeltaNet attention neurons split,
  the top slot carries a median 27% of the activation and the top three about half; a slot's top writer carries about
  60% of it. Split by position (each value as the mixing weighs it), 92-94% of these neurons read most at their own
  position; split by slot, the top writer is a distant position for 19-23% of them, and the template's first three
  tokens wrote 43-50% of what the top slots carry, the memory's own sink. Some slots read cleanly. At the second
  " taller", a24.906 (activation 4.4) takes 39% through q24.508, whose key fired at " Sam" (reading an L22 neuron for
  the first syllable of names like Sam) and whose query reads L19's "height or tall" neuron: the comparison's subject,
  fetched at its height word. At the instruction's closing period, a25.4036 writes "answer, 答案" through q25.1949,
  written at " Answer".
- **With thinking on, the blank tokens plan the next line.** The order prompt again, with the template's thinking on:
  the model reasons for 231 tokens in a numbered outline (the request, the premises restated, "Tom > Sam > Ben", the
  transitive property, the tallest, the format, a check) and answers Tom. Its spine covers all 265 positions (48,702
  splits; the checks hold within 1.7·10⁻⁵, the slots within 4.4·10⁻⁵; recall's thinking spine, 167 positions, within
  1.3·10⁻⁴). Both replies end their last line with a stray ".cw" before `</think>`. The template's cells read as with thinking off: logic at the newline
  before `<|im_start|>`, chain, comparisons and height at `<|im_start|>`, Tom at the newline before `<think>` from L27.
  In the reasoning, the indents and line breaks between the outline's lines read at L20-L28 what the coming line will
  say. At the indent before "Premise 2", the R-read is chain at L16-L25, then trans at L26 (+27.9, nearly all from one
  neuron, n26.1989, "transitive and trans- word-forms"), 69 tokens before the model writes "Transitive". At the indent
  before "Order: Tom > Sam > Ben" it stacks superlatives (L17, L22), comparisons (L20, L26), height (L23, n23.6388, the
  neuron that writes height at the template's `<|im_start|>`), chain (L24, n24.3546, "hierarchy or chain", 31 tokens
  before "the top of the hierarchy") and Tom (L27). Over the reasoning's 53 blank tokens, a top-five R-read at L20, L24
  or L28 names a word of the next 3-30 tokens at 64% of them, against 37% for the text 60-87 tokens on, and the next
  two tokens at 25%; at word tokens the reads name the next two tokens at 57%.
- **The answer is there before the reasoning.** Tom is the L28 read at the newline before `<think>` (0.84) and at the
  heading of step 2, before any premise is compared; from step 3 it leads the L28 read at every line's indent. Each time
  the same softmax attention neurons write it at L27 as write the answer with thinking off (a27.1438, a27.1334), now
  reading Tom mostly from the reasoning's own restatement ("Premise 1: Tom", position 54) rather than the question.
  Recall's reasoning does the same with Paris: it leads the L24-L28 read at the template's cells and at the indents and
  step headings of the request's analysis, before the line that names it ("The capital of France is Paris").
- **A read's writers are not its origin.** In the order prompt the R-read at " the" (in "Who is the tallest?") turns to
  tallest leaving L17 (p 0.04), but the units with "tallest" in their labels fire from L18 (n18.9983, a18.3152, n20.4728)
  and the height neuron n23.6388 at L23 (+5.5, p 0.999). Before them the cell's events are superlatives as a class:
  n14.6384 at L14, n16.7303 ("tallest, highest, greatest, least") and n17.9735 ("smallest, youngest, oldest, shortest,
  tallest"). The top-token read names the class's likeliest member, so tallest shows before any unit for it; and the
  spine's backbone ranks a cell's units by their largest single write, so the many small early writes that build the
  class fall below it.
- **The siphonophore** (`siphon.py`; the same two prompts, thinking off). Each change of a position's top R-lens read to a
  token that then holds for two cuts, at every position outside the template's first tokens, is traced back as a
  target of its own: a *zooid*, the read's centred logit under the lens at that cut and position (135 in order, 92 in
  recall), beside `T`'s trace, the stem. The rule is the trace's, except that where a mixer reads takes its share. The
  *slot rule*: held, a DeltaNet read is trilinear in its queries, keys and pseudo-values (the values with what the
  memory already predicts taken out), and each passes a third of the relevance (as neuron-lens's graphs split it); a
  query neuron's relevance at a read is its query's third plus its keys' (equal). The *look rule*, its softmax half: a
  softmax read is integrated from zero along its query, keys and values scaled together; the values keep what the
  pattern softened toward uniform would take (`Ā = ∫₀¹ softmax(α²S) dα`), and the rest, what the pattern itself
  decides, passes half through the query and half through the keys (the score is bilinear in them), the q/k norms held
  as the residual's are. A head's *look* at a position is a node: its relevance is both halves of its read there, its
  query from the units at that position, its keys from those where it looks. Every zooid conserves (the residual's
  relevances sum to the read at every cut below it within 2.2·10⁻⁶, each kept node's inflows to its relevance within
  2.1·10⁻⁶, the slot rule against the kernel within 2.9·10⁻⁷, the look rule's quadrature within 2.1·10⁻⁷). Each keeps
  its 14 most relevant units and tokens (28 for `T`), the flows among them, and the residual's relevance at every cut
  and position.
- **The zooids find the origin.** Tallest at " the" leaving L17 comes 19% from " the"'s own embedding and 5% from the
  first " taller" (position 5). Leaving L3, 41% of it sits at " the" while the two " taller"s and " than" still hold 6%,
  3% and 2% at their own positions; by L7 69% sits at " the", 86% by L11: the mixers of L4-L11 move the comparison's
  words to the position that will ask for its extreme. Its top unit is n9.7317 at " the" (6%, "superlatives and comparison of extremes", which writes
  tallest, highest, 最高), with n17.9735 below it (4%). Tallest at " is" leaving L20 is n20.4728 (height) and n20.6277
  (superlatives), L19h2's look, and n5.4872 at the first " taller" ("height expressions"). So the read is assembled from the
  comparison's own words and named by a mid-layer superlative neuron, eight layers before the units that write tallest
  itself. In recall, Paris at the template's
  newlines (L22-L23) comes from " France" (5-17%) and " capital" (9-12%) through the same units each time: n22.2364
  ("capital city names") and n21.11088 ("city in lists of cities and capitals") at the newline, and from L23 on L23h8's
  look (16%), which reads " France" (0.64-0.74 of its pattern). Across both colonies the kept tokens carry a median
  52-53% of a read and the read's own token 28%; of the embedding's part outside the template's first tokens, 57-61%
  is at other positions; the kept units sit a median 5 layers below the read's cut (`i − l`), and 40-41% of their
  relevance more than four layers below. Query neurons are rarely among a zooid's top units (14 of 2,008): the slots'
  third spreads over many channels. Looks are not (115 of 2,008): a head's look gathers its whole pattern's share.
- **What chooses the name.** With looks, `T`'s stem reaches the comparison: " taller" (both), " than", " tallest".
  Two looks at the last position carry it, against each other: L27h4's (−0.41 of `T`; it looks at " Ben", 0.22) and
  L27h5's (+0.35; " Tom", 0.36), L27h1's after them (+0.07; " Tom", 0.93). Each head's choice, its score margin
  between the answer's mention and the distractor's traced as a target under the same rules (`siphon.py margin`; half
  of it to the query by the bilinear score), sits on the two names' own lines from L8 on, up to 1.8 and −1.3 of it at
  L24 (L27h1, L27h5): the keys are built at the names. Seen from the embedding, L27h1's and h5's preference for Tom
  draws 0.46-0.50 of the margin from `<|im_start|>` and 0.48-0.60 from Tom, the comparison's words 0.06 at most;
  L27h4's for Ben draws 0.12-0.16 each from " is", " taller", " than", " Sam" before it. Told in the other order
  ("Sam is taller than Ben. Tom is taller than Sam.") h1 and h5 still prefer Tom (margins 4.3 and 3.3), with the period
  before him beside the template (0.10-0.14, against 0.23-0.24). Asked for the shortest on the same statements, L27h1 and h4 turn to
  Ben (margins 3.5 and 3.2) and h5 stays on Tom (−1.1): h4 and h5 take a fixed side, h1 follows the question. So do
  the heads below it: L19h15 (Tom 0.55, then Ben 0.76), L23h0 (0.31, then 0.47), L23h9 and L23h14. L15h3 (0.30) and
  L19h11 (0.24) look at " shortest" from the last position, and the earlier heads' looks feed the later ones' queries
  (L19h15's into L23h0's, −0.25 of its margin; L23h14's into all three of L27's). The question word carries at most
  0.14 of a margin whose sign it sets: the rule credits what the query and keys match on, the names and their roles,
  more than what switches the match.

**What this means.** The labels, the catalog's reads and the lens reads name the content of each step, and the graphs
recover circuits without a replacement model: in this hybrid model the eight softmax layers move the answer and choose
between candidates, and the DeltaNet layers do little of that at the last position. The answer's margin is a small
difference between units that write it and units that suppress what the model is about to say, on top of a larger
category sector (a capital city, a first name, a sentiment label) that both candidates share and that has its own
writers and suppressors. Merging units into the representations they write keeps the steps readable (France, Paris, a
name's identity, yes and no and their suppressors) and makes recurring ones visible across kinds, but compresses little:
most late writes are directions of their own. The readout's weak directions carry part of the choice here, not a name's
identity. Read as a spine, without a target, the residual also holds what the answer's trace leaves out: the plan the
template's cells build (logic, comparisons, height, thinking), with readable writers and reads of its own. With
thinking on, the same cells and units recur through the reasoning: the blank tokens between its lines hold what the
next line will say, and the answer is held from before the first step, read back from the reasoning's own words.

**Limits.** One model; 10-14 questions a kind, one graph each for 21 prompts. Relevance holds the patterns, the softmax
gates and DeltaNet's mixing, so where a head reads enters only through the QK splits and `decide`, which cover the
softmax layers. The half rule gives the template's first tokens, where the sink is, a large and steady share. Labels
describe a unit's top firings, not the firing traced. The representation graph's thresholds were chosen by reading
pairs (France across layers merges at 0.4, Paris and France stay apart), and its R frame reads every write at the
penultimate layer. A candidate is traced by its centred logit, not its probability, and the candidates are the model's
own likeliest tokens, so the shared sector is defined against the answer and distractor chosen for each prompt. Writers
and suppressors are read by the readout directly, without the final norm's position-specific scale. The spine covers
two prompts; its events are chosen among each cut's top 30 tokens, so a direction no lens names stays out of them, and
a unit's read is split to first order in its inputs, with what decides where a mixer reads held. Query neurons
are named by neuron-lens's catalog where the colony is drawn; the spine knows a slot by where it was written and what
its two sides read. A zooid is a read's trace with the same held patterns, so it finds what carries the read, not what
decided where heads look; its readout changes are top tokens only, and its kept units are the top 14 by relevance. The
thinking-on spine is one reply to one prompt, and its look-ahead count matches lens reads to the coming text by
string, so a read that paraphrases a line rather than naming its words goes uncounted. `N` is one fixed subspace of the final readout; the swap and the patch use the 64 order prompts and 44 pairs of
names.

## Open questions

- Whether the suppressors are one mechanism (a unit per frequent answer token, firing with the prediction) and what
  removing them alone does to calibration (§26).
- A representation graph that merges by what later units read of a write rather than by both lenses, and whether it
  compresses more (§26).
- Where the DeltaNet layers' share of the answer's movement comes from, and what a DeltaNet head's choice is, with its
  mixing held (§26).
- What decides the category sector's size, and whether the category writers and suppressors are the same units across
  questions of a kind (the first-name representation recurs in IOI, logic and order; §26).
- Whether the template's plan (logic, comparisons, height) is read by anything that reaches the answer, and whether
  the plan the reasoning's blank tokens hold steers the next line: removing a line-start cell's plan directions and
  watching what the model writes next (§26).
