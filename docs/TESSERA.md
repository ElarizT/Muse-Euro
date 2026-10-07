# Tessera — a model that thinks by settling

*Design document and proof of concept · October 2026*

> **In one sentence.** An LLM thinks by running a huge network once per token, and it
> "thinks longer" by talking to itself. Tessera thinks by running **one tiny rule over and
> over on a workspace of discrete cells until nothing changes**. It spends compute only
> where the state is still changing and **knows exactly when it has finished**. Knowledge
> lives in a separate memory, so the rule can stay small.

The name: a *tessera* is one tile of a mosaic. A Tessera workspace is a mosaic of small
discrete tiles. Each tile repeatedly looks at its neighbours and updates itself, until the
whole picture is consistent.

---

## Contents

1. [What is structurally wrong with LLMs](#1-what-is-structurally-wrong-with-llms)
2. [The idea](#2-the-idea)
3. [Design principles](#3-design-principles)
4. [Architecture](#4-architecture)
5. [Inference: settling](#5-inference-settling)
6. [Training](#6-training)
7. [Why it should generalize better](#7-why-it-should-generalize-better)
8. [Proof-of-concept experiments](#8-proof-of-concept-experiments)
9. [Real-world benchmarks](#9-real-world-benchmarks)
10. [From proof of concept to a general model](#10-from-proof-of-concept-to-a-general-model)
11. [Limitations, risks and open problems](#11-limitations-risks-and-open-problems)
12. [Relation to prior work](#12-relation-to-prior-work)

---

## 1. What is structurally wrong with LLMs

LLMs are remarkable, but much of their cost and brittleness comes from the architecture,
not from too little scale. Seven "taxes" are paid on every problem:

| # | Tax | What happens in a transformer LLM | Consequence |
|---|-----|-----------------------------------|-------------|
| 1 | **Fixed depth** | Every token gets the same L layers, whether it is "the" or the crux of a proof. | Easy tokens waste compute. Hard ones cannot get more within a forward pass. Fixed-depth, log-precision transformers sit in the circuit class TC⁰ (Merrill & Sabharwal, 2023), so inherently sequential problems cannot be solved in one pass. |
| 2 | **Thinking out loud** | Extra computation comes from emitting chain-of-thought tokens. Each "thought" is squeezed through one token (≤ ~17 bits) and costs a full forward pass (≈ 2 × params FLOPs). | For a 100B-parameter model that is ~2·10¹¹ FLOPs per ≤ 17 bits of intermediate state. Reasoning is serialized, slow and expensive. |
| 3 | **All knowledge, every step** | Facts are stored diffusely in dense weights, about 2 bits of knowledge per parameter (Allen-Zhu & Li, 2024), and all of them are engaged for every token. | Knowledge forces model size, and every arithmetic step pays for the whole encyclopedia. MoE softens this but does not separate facts from skills. |
| 4 | **Open-loop generation** | Tokens are committed left to right and never revised. | Errors compound with length. An early slip derails everything after it, and there is no native notion of "check and fix". |
| 5 | **Quadratic context** | Every token attends to every previous token. The KV cache stores every token at every layer. | Cost grows with context length, whether or not the context matters. |
| 6 | **Frozen after training** | Knowledge changes need retraining or retrieval add-ons. In-context learning is transient. | Stale facts; expensive updates. |
| 7 | **Weak algorithmic bias** | Absolute or relative positions, no weight sharing across depth, continuous states. | Models learn pattern-matched approximations of algorithms that break outside the training distribution. Multi-digit arithmetic and long dependency chains degrade with length (Dziri et al., 2023; Zhou et al., 2024). |

The usual fix for all of these is *more scale*. Tessera instead changes the computational
model.

---

## 2. The idea

```
            static input codes  x                      discrete workspace  s
         ┌────┬────┬────┬────┬────┬────┐           ┌────┬────┬────┬────┬────┬────┐
         │ x1 │ x2 │ x3 │ x4 │ x5 │ x6 │           │ s1 │ s2 │ s3 │ s4 │ s5 │ s6 │
         └────┴────┴────┴────┴────┴────┘           └────┴────┴────┴────┴────┴────┘
                         │                                   ▲          │
                         └──────────► rule R (one tiny MLP, ─┘          │
                                       shared by every cell             │
                                       and every step)  ◄───────────────┘
                                                        repeat until nothing changes
```

Each cell (a *tessera*) holds a short **binary code**. At every step, each cell that needs
it looks at its neighbourhood and computes its next code with the **same small rule**:

```
s_i ← Q( R_θ( x_N(i), s_N(i) ) )        N(i) = neighbourhood of cell i
```

The neighbourhood can be adjacent cells (a line for text, a grid for boards and images), cells
reached through **content-addressed links** (pointers inferred from the input, e.g. "where is
this variable defined?"), or entries in a **knowledge memory**.

Thinking continues until the workspace stops producing anything new. In the simplest case it
stops changing at all, and because the state is discrete that end point is *exact*: the next
step would reproduce the workspace bit for bit. A cell whose neighbourhood did not change
cannot change either, so after the first step only cells next to a change are recomputed.
Work spreads through the workspace like ripples and stops when the surface is still.

---

## 3. Design principles

1. **Decouple how long you think from how big you are.** Depth is chosen at run time by
   the problem (the number of settling steps), not fixed by the architecture.
2. **Think in a discrete latent workspace, not in tokens.** Every cell updates in parallel
   at every step: thousands of bits of intermediate state per step instead of ~17 bits per
   forward pass. The state is discrete, so it is exact, comparable and replayable.
3. **Stop when nothing new can happen, and know it.** An exact fixed point, or exact
   cycles (global or region by region) on which the answer is constant, is a
   *certificate* that further thinking cannot change the answer. No learned halting
   heuristic is needed.
4. **Spend compute only where information is changing.** Event-driven ("ripple")
   execution is *exactly* equivalent to updating everything, and its cost is proportional
   to the number of state changes.
5. **Keep knowledge out of the rule.** Facts live in a large, sparse, editable memory, and
   skills live in the small rule.
6. **Answers are equilibria, not sequences.** Any part of the answer can be revised until
   the whole workspace is consistent. Nothing is committed early.
7. **Locality, weight sharing and input injection are inductive biases for algorithms;
   discreteness makes them checkable.** A rule that cannot see absolute position or
   problem size can only represent size-independent procedures. What it learns on small
   problems is what it runs on large ones. With a finite alphabet, the configurations it
   relies on can be enumerated and verified.

---

## 4. Architecture

### 4.1 Cells and state

A workspace is a set of N cells. Cell *i* has

* a **static input code** `x_i`: a digit pair, a maze square, a statement, a byte patch, …
  It is embedded once as `E[x_i] ∈ ℝ^w` and re-injected at every step. This is the
  "recall" that keeps long runs anchored to the problem.
* a **state** `s_i ∈ {−1,+1}^D`: a D-bit code (D = 8–16 in the prototype, 256–1024
  proposed at scale).

### 4.2 The rule (the only "deep" component)

For every cell scheduled at step *t*:

```
u_j   = E[x_j] + W_s · s_j                              cell features
z_i   = MLP( concat_{j ∈ N(i)} u_j )  ∈ ℝ^D              one small MLP, shared everywhere
s_i' = sign(z_i)                                         discrete update
```

* **Discrete codes** use `sign` in the forward pass and the derivative of `tanh` in the
  backward pass (a straight-through estimator). They are trained with a
  *continuous-to-discrete curriculum* (§6.3): learn with `tanh` states, then blend into
  `sign` before any checkpoint is selected. **Inference is always exactly discrete.**
* **Optional write gate.** A variant emits an extra binary gate `g_i` per cell and updates
  `s_i' = g_i · sign(z_i) + (1 − g_i) · s_i`, which makes *keeping* the state the default.
  With a *cost* on opened gates, compute becomes sparsest, but the experiments show the
  price: rare missed updates (§8.2.5). The addition model that was selected, on
  in-distribution error rate, uses the gate *without* a write cost. The program and maze
  models use no gate; they rely on deep stability supervision and exact, region-wise
  cycle detection instead.
* The rule has no positional input, so it cannot know where it is or how big the problem
  is.

### 4.3 Topologies and links

The neighbourhood function `N(i)` is the only task-specific choice:

| Topology | Neighbourhood | Used for |
|----------|---------------|----------|
| Line | i−1, i, i+1 | sequences, digits, text patches |
| Grid | 3 × 3 window | boards, mazes, images |
| Pointer | i and the cell(s) it links to | references, variables, coreference, retrieval |
| Registers (proposed) | i and a few global cells it subscribes to | global summaries |

**Links: infer the graph once, then think on it.** Pointer links come from content
addressing. Cell *i* emits a query, every cell exposes a key, and the link goes to the best
match: `ptr(i) = argmax_j ⟨W q_i, W k_j⟩`. Keys are computed from the static input (what a
cell *says*), and queries may depend on the state (what the cell is *currently trying to
find*). Static keys mean the link index is built once per problem, for example with an
approximate-nearest-neighbour structure. Recomputing one cell's link is then local work,
which keeps execution event-driven. In the prototype, queries are static too. The forward
pass always follows the hard (argmax) link; soft attention supplies only the gradient.
Where names are discrete symbols, as in code, citations or entity names, links should be
resolved by **exact (hashed) lookup**, keeping learned similarity for genuinely fuzzy
matches. §8.3 shows that the learned matcher, not the reasoning, is what breaks first at
scale.

### 4.4 Readout

Each cell's answer is read from its own state and input: `y_i = MLP_out([s_i, E[x_i]])`.
A small readout over a finite state is itself a finite table.

### 4.5 The Library: knowledge outside the rule (proposed for scale)

Facts go in a **product-key memory** (Lample et al., 2019) with K slots. A cell's query is
split into two halves, each matched against √K sub-keys. The top-k combinations are scored
and their values mixed. A lookup costs `O(√K · d)` instead of `O(K · d)`, so a billion
slots cost about as much to search as tens of thousands of dense parameters. Lookups are
just another kind of link: a cell that needs a fact reads it, and only that cell pays. The
Library is editable. Inserting or overwriting a slot changes a fact without retraining the
rule, because the rule learned *how to use* facts, not the facts themselves.

### 4.6 Episodic memory for long contexts (proposed)

Long inputs are processed in chunks. When a chunk settles, cells whose gate marks them as
salient write `(key, value)` pairs to an append-only episodic store. Later chunks reach it
through the same content-addressed links. Unlike a KV cache, which keeps every token at
every layer, only settled, salient cells are stored, and each is fetched only by the cells
that ask for it.

### 4.7 Canvas: producing outputs (proposed for text)

To answer, append a **canvas** of blank cells and settle the question and canvas together,
then read the canvas. Long outputs are produced canvas by canvas: settle, commit, append
the next canvas. This is semi-autoregressive, like block-wise masked-diffusion language
models, but every step is a cheap rule application rather than a pass through a deep
network. Inside a canvas, every output position can revise every other until they agree.

### 4.8 A worked example on text (illustrative)

*"The key is in the box. The box is in the attic. Where is the key?"*

1. **Encode.** Byte patches become cells (≈ one per word here). Static links connect the
   two mentions of *box*, because their content keys match. A 2-cell canvas is appended for
   the answer.
2. **Step 1.** Every cell reads its line neighbours. *key* learns "is in → box", and the
   first *box* learns "contains key". The second *box* learns "is in → attic". The canvas
   cells link to *key*, the subject of the question.
3. **Step 2.** The first *box* reads its linked twin and becomes "box is in attic". Only
   the cells next to this change are re-activated.
4. **Step 3.** *key* now reads "my container is in attic". The canvas reads *key* and
   writes "attic".
5. **Step 4.** Nothing changes. The fixed point is certified and the answer is read out.

The work is about a dozen cell updates on a handful of cells: one per hop, plus the cells
that had to notice. Each extra hop in a longer chain costs one more step for the cells on
the chain, not another pass through a large network. Section 8.3 tests exactly this
mechanism (multi-hop resolution through content-addressed links) on programs with
reference chains up to 1,000 deep.

### 4.9 LLM vs. Tessera at a glance

| | Transformer LLM | Tessera |
|---|---|---|
| Unit of computation | one forward pass of all layers per token | one application of a small rule to one cell |
| Depth | fixed (L layers) | set at run time by the problem (steps until quiescence) |
| Intermediate reasoning | emitted tokens (≤ ~17 bits per pass) | discrete workspace (cells × D bits, updated in parallel) |
| When to stop | end-of-sequence token, a learned guess | exact fixed point, or exact cycles (global or per region) with a constant answer: *certified* |
| Work per problem | ∝ parameters × tokens | ∝ state changes (ripple scheduling) |
| Revising earlier output | impossible (left to right) | any cell, any time, until consistent |
| Knowledge | dense weights | sparse, editable Library (proposed) |
| Long context | KV cache of every token at every layer | links into an episodic store of settled cells (proposed) |

### 4.10 Verification and reconsideration (proposed)

The settling certificate says the computation *terminated*, not that it is *right*. A small
verifier head reads the settled workspace and estimates P(correct). It is trained on the
model's own outcomes. When confidence is low, or settling ends without a certificate (a
cycle on which the answer changes, or an exhausted budget), Tessera **reconsiders**. It
re-settles from perturbed initial states or around the least stable region, and keeps the
certified, most confident result. This is search in latent space, with no tokens
generated.

---

## 5. Inference: settling

### 5.1 Ripple scheduling

```
settle(x):
    s ← s0 everywhere;  active ← all cells
    loop:
        for i in active (in parallel):  s'_i ← rule(neighbourhood of i)
        changed ← { i in active : s'_i ≠ s_i };  commit s' for changed cells
        if changed = ∅:                        return s   # exact fixed point
        if s equals the state p ≤ P steps ago:  return s   # exact global cycle (5.2)
        if every changing region repeats itself: return s  # exact local cycles (5.2)
        active ← { j : N(j) ∩ changed ≠ ∅ }                # cells that can see a change
```

**Exactness.** If none of a cell's inputs changed since it was last computed, and it did not
change then, recomputing it would give the same result. So skipping it changes nothing. By
induction over steps, ripple scheduling yields bit-identical trajectories to updating every
cell at every step. The prototype checks this: final states, step counts and periods match
exactly. **Cost:** `U = Σ_t |active_t|` rule applications. This is the amount of thinking
that actually happened, not cells × steps.

### 5.2 Certified halting

A deterministic system on a finite state space eventually becomes periodic. Tessera detects
this exactly:

* **Period 1 (fixed point):** no cell changed. The answer is final. *Certified.*
* **Period p > 1 (cycle):** the workspace equals its state p steps ago, so the future is
  exactly periodic. If the readout is identical at every state of the cycle, the answer
  can never change again. *Certified.* Otherwise the model is *undecided*, which is an honest
  "I don't know".
* **Region-wise periodicity (local certification).** Large workspaces often contain a few
  independent *local* oscillators: cells blinking in bits the readout ignores. The joint
  period of several oscillators is the LCM of their periods, so a global check may never
  see it. Tessera therefore also checks each changing region separately:
  * Let U be the cells that changed in the last P steps, and K = U plus every cell that
    reads one of them.
  * Cells outside K have constant inputs and did not change, so every connected region of
    K evolves autonomously against a constant boundary.
  * If each region's own state equals its state p ≤ P steps ago, every region is exactly
    periodic forever.
  * If the readout is also constant over P steps, the answer is *certified*.

  The argument is induction over steps, using nothing but determinism and locality.
* **Budget exhausted:** uncertified.

A continuous-state network has no such guarantee. Its trajectory can creep indefinitely,
and "has it converged?" is a threshold heuristic.

**Monotone (set-only) states: halting by construction.** Detection can fail. On the
CLRS-30 graphs of §9.1, a free discrete state kept oscillating on large graphs. The periods
were mixed (2 to 14 steps), so the joint period exceeded any practical P, and the dense
graphs formed a single region, so region-wise checks could not split them. A one-line
restriction removes the problem entirely:

```
s' = max(s, q(z))          every bit can be switched on, never off; all bits start off
```

Each cell can now change at most D times (D state bits). Settling therefore reaches an
exact fixed point after at most N·D changing steps. Halting is *guaranteed*, not merely
detected, and in practice it happens within a few steps (§9.1).

The restriction fits the large class of computations that are least fixed points of
monotone operators (Knaster–Tarski):
* reachability: a node, once reached, stays reached;
* shortest paths: distance estimates only decrease, so a bit meaning "distance ≤ θ" only
  ever switches on;
* constraint propagation: a candidate, once eliminated, stays eliminated.

It cannot express a computation that must retract a belief, such as backtracking. Tessera
keeps retraction *outside* the settle: verifier-guided reconsideration (§4.10) clamps a
guess, settles monotonically, and discards the branch if the verifier rejects it. That is
the structure of a classical SAT or CSP solver (propagate to a fixed point, guess,
backtrack), with a learned propagator.

### 5.3 Cost model

For a problem with N cells:

```
Tessera:  FLOPs ≈ U · c_rule + N · c_read (+ lookups · c_lib)       U = Σ_t |active_t|
LLM:      FLOPs ≈ 2 · P_active · (prompt + thinking + answer tokens)  (+ attention)
```

`c_rule` is about `2 × (rule parameters)`. In the prototype that is ~10⁵ FLOPs. For a
proposed 300M-parameter rule it would be ~6·10⁸. U/N, the number of times a cell is
recomputed, is measured in §8. For addition it is about 4 at every length, while the
number of steps grows to 10,000 on the worst case. On 1,000-hop reference chains without
the write gate it grows to ~300, because waiting cells keep recomputing (§8.3).

---

## 6. Training

### 6.1 Unrolled training with random horizons

Sample a problem, embed it, and run the rule for a random horizon T. T is drawn so that it
is always enough for the required information flow, and often much more than enough.
Backpropagate through the last k steps, or all of them for short problems. Steps before the
gradient window run without gradient, so the model learns to make progress from wherever
its own dynamics have got to (cf. the progressive loss of Bansal et al., 2022). Memory is
O(k), not O(T).

### 6.2 Losses: deep stability supervision

Let `t*` be the step by which the needed information *can* have arrived. For example, it is
one step per digit a carry might cross, or one step per reference hop. The horizon T is
sampled from `[t*, ~3·t*]`. Every step of the gradient window with `t ≥ t*` is supervised:

```
L = mean_{t ≥ t*} CE(readout(s_t), y)                 the answer must be there AND stay there
  + λ_settle · mean_{t ≥ t*} (fraction of bits flipped at step t)    towards exact fixed points
  + λ_write  · (mean opened write gates)                               optional compute cost
```

This **deep stability supervision** is what makes settling models *settle*. The first
recipe supervised only the last two steps of horizons up to 1.5·t*. It produced maze
models that were 100% correct at the training horizon, but that kept changing afterwards
and were wrong by the time they stopped. Training at horizons well past `t*`, and requiring
the answer at every one of them, removes that failure. It is the discrete-state analogue
of the "progressive loss" that DeepThinking networks use against overthinking.

Four lessons from the prototype:

* **The write cost is a trade-off, not a free lunch.** It makes compute sparse and
  quiescence exact. Too strong, though, and gates stay shut in rare local configurations:
  a missed carry, settled into a confidently wrong fixed point. A constant write cost
  also eventually dominates the vanishing answer loss and destabilizes training. If it is
  used at all, ramp it up and then decay it.
* **Pointers are discrete too.** Following the hard link in the forward pass, with the
  soft attention used only for the gradient, removed a train/test mismatch. Without it the
  model learned to rely on soft blends of several cells that do not exist at inference.
* **Select checkpoints on in-distribution validation**, scored as exact accuracy plus
  certified-halting rate. Discrete dynamics can have late instabilities, and selection
  must never look at the large test sizes.
* **Learning rate ~1e-3.** At 2e-3, training with straight-through estimators diverged
  in one of two runs.

### 6.3 Train continuous, settle discrete

Discrete states are what give Tessera exact halting, exact ripple execution and an
enumerable rule. They are also the hard part of optimization. From scratch, the discrete
model learned addition easily, but it stalled on mazes and on programs with references. A
continuous twin, the same network with `tanh` states, learned the same tasks within ~1,000
steps.

The fix borrows from quantization-aware training of LLMs. The state is
`(1 − α)·tanh(z) + α·sign(z)` with a straight-through gradient. α = 0 for the first 40% of
training (learn the algorithm), α ramps linearly to 1 by 70% (harden), and α = 1 for the
rest (become exactly discrete). The settle loss switches on when hardening starts.
Checkpoint selection only considers fully discrete weights, and evaluation is always
fully discrete. Training uses continuous states as scaffolding; the model that ships has
only discrete states.

**Solve, then settle.** On mazes, deep stability supervision from the first step stalled
learning. Requiring the answer at every step after `t*` forces premature guesses while the
algorithm is still being discovered. What worked was to supervise only the last steps
during the continuous phase (learn to *solve*), then switch to deep stability supervision
over long horizons when hardening begins (learn to *settle*). Addition and programs trained
either way.

### 6.4 Pretraining for language (proposed)

**Masked settling.** Corrupt 15–50% of the cells in byte-patch spans with a BLANK code,
settle for a random horizon, and predict the corrupted content at the last two steps. This
is the masked-diffusion language-model objective (MDLM, LLaDA), which has reached rough
parity with autoregressive models at the 8B scale. Here an iterated small rule replaces the
deep denoiser, so the number of refinement steps is free at inference.

### 6.5 Curriculum, reinforcement and the Library (proposed)

* **Small-instance curricula.** Algorithmic and reasoning data at *small* sizes (the
  prototype trains on ≤ 10 digits, ≤ 13×13 mazes and ≤ 16 statements). The architecture
  carries the skill to large sizes.
* **Outcome RL.** Reward certified correct answers and subtract a compute cost
  proportional to U.
* **Library learning.** Train the memory jointly during pretraining as sparse trainable
  parameters, as in memory layers. Afterwards, edit facts by writing slots.

---

## 7. Why it should generalize better

**Expressivity.** With T steps on N cells, a line-topology Tessera can represent any radius-1
cellular automaton over its alphabet for T steps, and with pointer links any random-access
procedure. Unbounded steps give Turing-complete expressivity, not TC⁰. Representable is not
learnable, but at least the architecture does not rule the solution out.

**Local-to-global extrapolation.** Call a neighbourhood configuration (inputs and states of a
cell and its neighbours) *exercised* if it occurs in some training run. Suppose the trained
rule agrees with an ideal automaton A\* on every exercised configuration. Suppose also that
a test run of any size only meets exercised configurations. Then, by induction over steps,
the test run coincides with A\*'s run, and the answer is correct **at any size**. Problem
size changes *how many* configurations there are, not *which*. Three ingredients make this
bite:

1. *Locality and weight sharing.* Configurations are small, so small problems can exercise
   them all. One rule is applied everywhere, so nothing can depend on absolute position or
   size.
2. *Input injection.* The problem is re-read at every step, so long runs stay anchored to
   it.
3. *Discreteness.* The configuration set is finite, so the condition above can actually be
   *checked*: by enumerating the configurations a run meets, and the transitions the rule
   applies to them. Exact fixed points also make stability a fact rather than an
   empirical tendency. With continuous states, every run visits new real-valued
   configurations, and nothing certifies them.

What the experiments say about this (§8): ingredients 1 and 2 do most of the work for
*accuracy*. The continuous twin, the same network without the quantizer, extrapolates about
as well as the discrete model on addition and does not drift over 2,000 steps. Prior work
found continuous recurrent reasoners "overthinking" without input injection (Bansal et al.,
2022); with it, we did not observe drift. Discreteness pays off elsewhere: in
*certification*, *exact event-driven execution* and an *enumerable* rule. That is a
narrower claim than this section originally made, and the evidence supports it.

**Self-consistency instead of open-loop decoding.** A fixed point is a workspace in which
every cell is consistent with its neighbourhood under the learned rule. All local
constraints are satisfied at once. Errors do not compound along a generation order, because
there is none.

---

## 8. Proof-of-concept experiments

*All numbers below come from `results/*.json`, produced by the scripts in `experiments/`
on a 4-core CPU. Each model trains in 10–30 minutes. Full tables are in
[`results/RESULTS.md`](../results/RESULTS.md).*

### 8.1 Protocol

* **Train small, test large.** Every model sees only small instances: ≤ 10-digit numbers,
  mazes ≤ 13×13 cells, programs ≤ 16 statements. Testing goes up to 1,000× larger.
* **Same data for everyone.** All models get the same generators and comparable step
  budgets. Transformers get *more* examples (6,000 vs 4,000 batches).
* **Selection never sees the test sizes.** Checkpoints are chosen on in-distribution
  validation only. For addition, three discrete recipes were compared on their per-cell
  error rate over 20,000 *in-distribution* problems (≤ 10 digits). The gated recipe without
  a write cost made zero errors and was selected (§8.2.5).
* **Models.**
  * **Tessera-D:** the discrete model, 52K parameters for addition.
  * **Tessera-C:** its continuous twin, the same network with `tanh` states and no quantizer.
  * **Transformers with RoPE, as in current LLMs:** an encoder that outputs every digit
    at once, a decoder-only *autoregressive* model trained with the LLM recipe (digits
    reversed, the most favourable format), and a set transformer for programs.
  * **A fixed-depth CNN** for mazes.
* **Exact match.** A problem counts only if *every* output digit or cell is right.

### 8.2 Multi-digit addition

![accuracy vs length](../results/figures/addition_accuracy.png)

**8.2.1 Extrapolation.** Exact-match accuracy, random operands:

| digits per number | Tessera-D (52K) | Tessera-C (52K) | encoder transformer (807K) | autoregressive transformer (796K) |
|---|---|---|---|---|
| 10 (training range) | 100% | 100% | 100% | 100% |
| 20 | 100% | 100% | 9.7% | 0% |
| 100 | 100% | 99.7% | 0% | 0% |
| 1,000 | 99.0% | 99.0% | 0% | — |
| 5,000 | 98.3% | 98.3% | — | — |
| 10,000 | 93.3% | — | — | — |
| worst case 999…9 + 1 | 100% at 10,000 digits | 100% at 3,000 digits | 0% at 100 digits | **0% at 10 digits** |

Both transformers are perfect inside the training range and collapse just outside it. The
autoregressive model, trained exactly the way LLMs are, fails even on the
*in-distribution* worst case `9999999999 + 1`. Both settling models carry the skill to
numbers 500–1,000× longer than any they were trained on. Tessera-D does it with a
16-bit-per-digit discrete workspace and a 52K-parameter rule.

**8.2.2 Thinking time follows difficulty.**

![steps vs carry chain](../results/figures/addition_adaptive.png)

The number of settling steps tracks the longest carry chain (the information that must
flow), not the number of digits. Random 10,000-digit problems settle in tens of steps; the
worst case, where the carry crosses every digit, takes 10,004. No one told the model how
long to think.

**8.2.3 Compute.** With ripple scheduling, Tessera-D recomputes each cell about 4 times per
problem, 4.5 on random 10,000-digit numbers, regardless of how many steps the settling
takes. Ripple scheduling reproduced dense settling bit for bit in every check.

![compute](../results/figures/addition_compute.png)

| 1,000-digit problem | FLOPs | correct? |
|---|---|---|
| Tessera-D, ripple scheduling | 3.2·10⁸ | 99.0% |
| Tessera-D, every cell every step | 1.1·10⁹ | same answers |
| encoder transformer, one pass | 3.6·10⁹ | 0% |
| autoregressive transformer (200 digits) | 1.7·10⁹ | 0% |

![ripples](../results/figures/addition_ripples.png)

The figure above shows *where* computation happens: a mark is a cell that changed state.
On random numbers, activity dies out after a few steps everywhere except along carry
chains. On 999…9 + 1, a single front crosses the number.

**8.2.4 Certification, and what it does and does not promise.** Every Tessera-D answer
above came with a certificate. Most instances end in an exact fixed point or a small exact
cycle. At very large sizes, the workspace usually contains a few independent local
oscillators: blinking cells in bits the readout ignores. Their joint period is the LCM of
their periods, which global cycle detection may never see. *Local* certification (§5.2)
resolves this. Each changing region is checked separately, against a boundary that
provably stays constant. On random numbers up to 10,000 digits, 98–100% of instances were
certified, every one of them within 64 steps.
**A certificate proves the computation is over, not that it is right.** The rare errors
Tessera-D makes (a missed carry in roughly one of 10⁵–10⁶ cells) are certified like
everything else. Certification is a termination guarantee; correctness still needs the
verifier of §4.10.

**8.2.5 Discrete vs. continuous: what the quantizer buys, and what it costs.**

* *Accuracy:* no advantage. Tessera-C extrapolates as well as Tessera-D, and with input
  injection it did not drift even when run for 2,000 steps (training horizons ≤ 40).
* *Stopping:* only Tessera-D can *prove* it is done. Tessera-C needs a tolerance and
  stops when changes fall below it; nothing guarantees they stay below it.
* *Event-driven execution:* exact for Tessera-D. For Tessera-C it needs a threshold that
  trades accuracy for work. On 1,000-digit problems, skipping changes below 0.3 cost 6.7
  points of accuracy (93.3%, 4.4 updates per cell). Below 0.1 it was exact again but cost
  5.2 updates per cell, against 4.05 for the discrete model. The continuous model
  has to *tune* that knob; the discrete one has no knob.
* *Training:* discrete states are harder to optimize. That is why the final recipe trains
  continuous first and hardens later (§6.3).
* *Recipes:* the write gate with a write cost made compute sparsest but caused missed
  carries (3.9·10⁻⁵ in-distribution cell error). The gate without a cost made zero errors
  in 130,000 in-distribution cells. The no-gate curriculum recipe made 1.5·10⁻⁵.
  At 5,000 digits these three recipes score 62.5%, 95% and 80%, and cost 2.8, 4.3 and 5.2
  updates per cell. Accuracy at length follows the in-distribution error rate, roughly
  `(1 − ε)^digits`, which is why it is the right selection criterion.

**8.2.6 Is the learned rule a readable program?** The rule is *finite*. On training-sized
problems it uses 266 distinct state codes, so its behaviour can be enumerated exactly.
It is not yet *compact*. The next state depends on exact digit pairs, not just digit sums.
About 97,000 distinct transitions were observed, and a lookup table built only from
training-sized runs does not cover longer numbers. The rule is enumerable and checkable,
but not yet human-readable. State-minimization and description-length penalties are the
obvious next step.

### 8.3 Programs that refer to each other by name

Each statement is `v_j = op(v_ref, c) mod 10` with op ∈ {+, −, ×}, or a constant. Statements
are shuffled and names are random, so every reference must be resolved by *content*. This
is the core of multi-hop reasoning in context: "where was this defined, and what is it
worth?"

| programs | statements | Tessera-D, learned name matching | Tessera-D, exact name lookup | Tessera-C | set transformer (1.2M) |
|---|---|---|---|---|---|
| training mix | 16 | 100% | 100% | 100% | 73% |
| training mix | 256 | 77.5% | 100% | 75.5% | 0% |
| training mix | 1,024 | 1.5% | 97% | — | 0% |
| training mix | 4,096 | — | 95% | — | — |
| one chain, + and − only | 16 (15 hops) | 100% | 100% | — | — |
| one chain, + and − only | 256 (255 hops) | — | 98.5% | — | — |
| one chain, + and − only | 1,024 (1,023 hops) | — | **91%** | — | — |
| one chain, + and − only | 4,096 (4,095 hops) | — | 75% | — | — |

* **Depth is the hard part for transformers: the fixed-depth tax, measured.** Per variable,
  the 6-layer set transformer is 93–100% accurate up to dependency depth 4 and 85% at
  depth 5. From depth 6 on it collapses to ~40%, roughly one layer per hop. So even *at
  training size* it gets only 9% of 15-hop chains right. Tessera is ~99.7% accurate at every
  depth (table P2 in `results/RESULTS.md`).
* **Tessera's settling extrapolates by two orders of magnitude.** Trained on chains of at
  most 15 hops, Tessera-D resolves 1,023-hop chains, where every hop carries information,
  91% of the time. It settles in about one step per hop (1,126 steps on average).
* **The continuous twin behaves the same.** With the same learned name matcher it scores
  100% at 16 statements and 75.5% at 256. The ceiling comes from name matching, not from
  the state type.
* **The remaining failures are mostly naming, not reasoning.** With learned name
  matching, link accuracy falls from 99.94% (64 statements) to 99.27% (1,024). A
  1,024-statement program has ~7 wrong links on average, which is enough to break almost
  every program. The *same trained rule* given exact links is right 97% of the time. In
  a full system, discrete names should be resolved by exact (hashed) lookup, with learned
  similarity reserved for fuzzy matches. That is a design lesson in its own right (§4.3).
* **Absorbing operations are shortcuts, and the model finds them.** On the mixed and deep
  distributions, settling takes far fewer steps than the nominal reference depth. A
  statement `x · 0` is known without its reference, so the chain is cut there. Settling is
  even faster than the depth that remains after cutting at every `· 0` (89 vs. 124 steps
  for 1,024-statement chains), while every answer stays correct. That is only possible if
  *partial* information also propagates. For example, `· 2` makes a value even whatever
  its input, and a following `· 5` then yields 0. We did not probe the states to confirm
  this mechanism. The + and −-only chains have no shortcuts at all, which is why they are
  the real test of depth.
* **Compute caveat.** Without the write gate, cells that are still waiting for
  information keep recomputing. On 1,023-hop chains that is ~300 updates per cell instead
  of a handful. The write gate fixes this, at the accuracy cost seen in §8.2.5. Getting
  both is open work.

### 8.4 Mazes

Perfect mazes on k×k rooms; the task is to mark the unique start→goal path, and every cell
must be right. Training uses grids of at most 13×13. The model is the same Tessera
architecture on a 3×3 grid topology, with 42K parameters, trained with the
continuous-to-discrete curriculum and solve-then-settle (§6.3).

![maze accuracy](../results/figures/maze_accuracy.png)

![maze settling](../results/figures/maze_settling.png)

| grid (cells) | 9×9 | 13×13 | 17×17 | 25×25 | 33×33 | 49×49 | 65×65 |
|---|---|---|---|---|---|---|---|
| **Tessera-D** (42K) | 100% | 100% | 100% | 100% | 100% | 100% | **100%** |
| certified | 100% | 100% | 100% | 100% | 100% | 96% | 88% |
| Tessera-C (continuous twin) | 100% | 100% | 100% | 98.4% | 98.4% | — | — |
| 20-layer CNN (416K) | 100% | 93% | 19% | 0% | 0% | 0% | 0% |
| Tessera-D settling steps (mean) | 19 | 36 | 56 | 108 | 174 | 454 | 1,018 |
| dead-end-filling steps (reference clock) | 12 | 28 | 47 | 95 | 157 | 329 | 545 |
| ripple updates per cell | 8.6 | 10.9 | 12.9 | 17.4 | 22.0 | 39.9 | 76.4 |

* **Every maze up to 65×65 is solved exactly**, 25× the training area, by a 42K-parameter
  rule. The fixed-depth CNN has 10× more parameters but is bounded by its receptive field.
  It degrades just past its training sizes and solves nothing from 25×25 on.
* **The continuous twin is close but not perfect here.** It solves 98.4% at 25×25 and 33×33
  (evaluated up to 33×33 only), and its tolerance-based stopping triggers in 89–98% of
  runs. The discrete model is exact at every size.
* **The model seems to have found dead-end filling.** Settling time tracks the classical
  dead-end-filling clock (1.1–1.9× it), and the frames above show dead ends being ruled
  out from their tips inward until only the path remains.
* **Certification at the largest sizes.** 96% and 88% of instances were certified within
  the step budget at 49×49 and 65×65. The rest were *also correct*, but did not reach an
  exactly periodic state in time. Uncertified does not mean wrong; it means unproven.
* **Compute.** Ripple scheduling does 13× fewer cell updates than dense settling at
  65×65. Per-cell work still grows with maze size, because without a write gate, cells
  waiting for distant information keep recomputing (as in §8.3).

### 8.5 What the experiments establish, and what they do not

Established, at small scale:
1. A ~50K-parameter rule that *settles* learns algorithms from small instances and runs
   them on instances 25–1,000× larger: 1,000× the digits, 64–256× the statements, 25× the
   maze area. Transformers with 15–25× more parameters, trained on the same data the way
   LLMs are trained, fail just outside their training range.
2. Thinking time adapts to the information that must flow: carry chains, reference
   depth.
3. In discrete mode, settling is exactly certifiable and exactly event-driven: about 4
   rule applications per cell for addition, whatever the number of steps.
4. Multi-hop reasoning through content-addressed links extends from 15 to over 1,000 hops.
5. The same architecture on a 2-D grid solves every maze up to 65×65 after training on
   ≤ 13×13, while a 10× larger fixed-depth CNN fails beyond 17×17.

Not established:
* that settling helps language: on enwik8 at equal compute, Tessera's cell rule beats a
  transformer, but iterating one shared rule does not pay for itself (§9.3). Inside text,
  a settling core follows reference chains without written steps only when trained with
  each step's value, does not extrapolate far, and loses to chain of thought (§9.3, round
  3). Nothing has been tested at scale (§10, Stage 2);
* that accuracy and certified halting come together on public benchmarks: on CLRS-30,
  free-state Tessera matches an oracle-step MPNN on average but rarely certifies, while
  monotone Tessera always certifies but trails by 8 points (§9.1);
* that discreteness helps *accuracy*: it does not here, its benefits are certification
  and exact sparsity;
* that certificates mean correctness: they mean termination;
* compact, human-readable rules: the rules are finite and checkable, not yet small.

---

## 9. Real-world benchmarks

*The tasks of §8 were generated by us. This section tests Tessera on public benchmarks,
each chosen to probe a different claim. Everything runs on the same 4-core CPU; numbers come
from `results/clrs_*.json`, `results/sudoku_*.json`, `results/lm_*.json`,
`results/lm2_*.json` and `results/lm3_*.json`, and full tables are in
[`results/BENCHMARKS.md`](../results/BENCHMARKS.md).*

| Benchmark | Claim it probes | Data |
|---|---|---|
| **CLRS-30** graph algorithms (DeepMind) | Learned algorithms generalize out of distribution, *without being told how long to run* | Official sampler; official 64-node test split, regenerated from the official generator and seed |
| **Sudoku**, tdoku collections (the sources of Sudoku-Extreme) | Hard constraint reasoning from 1,000 examples | Forum-hardest, Magictour, 17-clue and Kaggle collections |
| **Penn Treebank** characters, then **enwik8** bytes | Can a settling model model language at equal compute, and which of its parts help? | Mikolov's PTB, read as characters; enwik8 with the standard 90M / 5M / 5M split |
| **Reasoning written as text** inside the enwik8 models | Can settling carry out multi-step reasoning inside a language model, without writing its steps? | Variable chains and addition, generated and mixed into enwik8 windows; tested beyond the training lengths |

### 9.1 CLRS-30: learned algorithms on graphs four to eight times larger

[CLRS-30](https://github.com/google-deepmind/clrs) (Veličković et al., 2022) is the
standard benchmark for neural algorithmic reasoning. Models train on graphs of at most 16
nodes and are scored on 64-node graphs.

**Protocol.**
* **Data.** Ours are generated with DeepMind's own sampler (dm-clrs 2.0.3,
  `experiments/clrs_data.py`). The official test split of an algorithm is defined as
  `build_sampler(alg, num_samples=32, length=64, seed=3)`, so we regenerate it from the
  official generator and seed. This is exactly what the library's dataset builder produces
  for this version; the archived 2021 files may differ in details. We also test on
  128-node graphs (seed 4), which are not part of CLRS-30. Training graphs follow the
  official training script (`clrs/examples/run.py`): sizes 4, 7, 11, 13 and 16, edge
  probability drawn from 0.1–0.9, random node positions.
* **No hints.** Only inputs and outputs are used. CLRS also offers "hints", the algorithm's
  intermediate states. Without hints, Bellman-Ford and Dijkstra have *byte-identical* test
  sets (same graphs, same answers), so we report them as one task.
* **Algorithms.** Eleven of the twelve graph algorithms of CLRS-30. Floyd–Warshall, whose
  output is a pointer per *pair* of nodes, needs edge-level states and is left out.
* **Metric.** The official one: pointer accuracy, mask F1, averaged over outputs.
* **Budget.** One run per model and algorithm, 3,000 steps of 32 graphs (the official
  script uses 10,000).

**Models.** All share one network (107–132K parameters, depending on the output decoders)
and one topology: each node reads its graph neighbours and itself through max-aggregated
messages, as in the CLRS baselines. They differ only in the state and in how long they run:

| Model | State | How long it runs at test time |
|---|---|---|
| **Tessera** | 60 *monotone* bits (§5.2) | Until its certified fixed point. It is never told how long. |
| **Tessera-free** | 60 bits that may also be cleared (write gate) | Until a certified fixed point or cycle, budget 8n steps |
| **MPNN** (CLRS protocol) | 60 continuous values | Exactly the length of the true algorithm's trajectory, an *oracle* the CLRS baselines are given |

We also run the MPNN for 2× and ½× its oracle step count, to see what happens when nobody
tells a fixed-depth model how long to think.

**Results** on the official 64-node test split. The full table, with 128-node graphs and
every step-count variant, is in [`results/BENCHMARKS.md`](../results/BENCHMARKS.md).

| Algorithm | **Tessera, monotone**: score / steps it chose | **Tessera, free bits**: score (certified) | MPNN, told the true step count | the same MPNN at ½× / 2× the steps | Triplet-GMPNN *with hints* (published) |
|---|---|---|---|---|---|
| BFS | 96.1 / 11 | 97.2 (50%) | **99.7** (3 steps) | 76.9 / 98.7 | 99.7 |
| Bellman-Ford | 74.3 / 28 | 81.7 (6%) | **96.1** (6) | 76.5 / 84.3 | 97.4 |
| Dijkstra (same data as Bellman-Ford) | 74.3 / 28 | 81.7 (6%) | **95.6** (65) | 95.6 / 95.6 | 96.1 |
| DAG shortest paths | 88.7 / 11 | 95.8 (38%) | **97.5** (83) | 97.5 / 97.5 | 98.2 |
| MST-Prim | 65.5 / 14 | 71.3 (0%) | **74.0** (65) | 74.0 / 74.1 | 86.4 |
| MST-Kruskal | 88.7 / 16 | **89.8** (28%) | 89.5 (303) | 89.5 / 89.5 | 89.8 |
| Topological sort | 53.0 / 19 | 61.4 (0%) | **76.6** (134) | 76.6 / 76.6 | 87.3 |
| Articulation points | 56.8 / 12 | 65.1 (25%) | **69.6** (355) | 69.2 / 69.8 | 88.3 |
| Bridges | 64.3 / 10 | **91.8** (0%) | 51.2 (355) | 52.5 / 53.1 | 94.0 |
| DFS | 20.6 / 16 | 22.0 (0%) | **24.4** (192) | 24.2 / 24.4 | 47.8 |
| SCC | 42.5 / 11 | 51.8 (19%) | **54.5** (324) | 54.5 / 54.5 | 43.4 |
| *Average, 10 distinct tasks* | 65.1, **100% certified** | 72.8 (17%) | **73.3** | 69.1 / 72.3 | 83.2 |
| *Average at 128 nodes* | 51.6, **100% certified** | 59.0 (7%) | **59.1** | 55.1 / 57.3 | — |

Published numbers come from secondary sources (the paper sites are not reachable from our
build environment), and three of them (DAG shortest paths, articulation points, bridges)
disagreed across sources by up to ~3 points.

![CLRS-30 results](../results/figures/bench_clrs.png)

**What this shows.**

1. **Monotone Tessera decides when it is done, and it is never told.** It reached a
   certified exact fixed point on every one of the 352 official test graphs, and on every
   128-node graph, after 10–28 steps on average (at most 38). That number barely moves
   from 64 to 128 nodes. The MPNN is handed the true algorithm's trajectory length: 3 to
   355 steps at 64 nodes, up to 1,279 at 128.
2. **Free-state Tessera matches the oracle-step baseline on average, without the oracle.**
   It scores 72.8 vs 73.3 at 64 nodes and 59.0 vs 59.1 at 128. It wins on bridges by 40
   points (91.8 vs 51.2; 72.7 vs 16.0 at 128 nodes) and ties on Kruskal. It is within 5
   points on BFS, DAG shortest paths, Prim, articulation points, DFS and SCC, and 14–15
   points behind on Bellman-Ford and topological sort. It is not told a step count, but
   it certifies its halting on only 17% of graphs. On the rest, its answer is read after
   a budget of 8n steps; it was trained to keep its answer stable over long horizons.
3. **Guaranteed halting costs about eight points.** The monotone variant gives up 7.7
   points of average accuracy (65.1 vs 72.8) for a 100% certificate rate and 10× fewer
   steps. It is the right choice when halting must be guaranteed; free bits are the right
   choice when accuracy matters more. A hybrid (§11) should get both.
4. **Without the oracle, fixed depth is fragile.** Bellman-Ford and Dijkstra have
   *identical* test data. The same MPNN architecture scores 96.1 when told Bellman-Ford's
   6 steps, but 76.5 at half that and 84.3 at double. On BFS, half the steps gives 76.9
   instead of 99.7. Its average falls from 73.3 to 69.1 at half the steps.
5. **Where everything breaks.** DFS-family algorithms need a global *order*. No model gets
   above 25% on DFS without hints, and topological sort favours the oracle-step MPNN by
   15 points. Monotone Tessera also stops thinking too early on large sparse graphs: its
   settling time does not grow with the graph, and on articulation points at 128 nodes it
   scores 9.5% against 22% for the MPNN.

### 9.2 Sudoku: hard constraint reasoning from 1,000 examples

Sudoku-Extreme (Wang et al., 2025) is the benchmark on which small recurrent reasoners (HRM,
TRM) beat frontier LLMs, which score 0%. Its Hugging Face release cannot be reached from our
build environment, so we rebuilt the setting from the community collections it was compiled
from, published in the [tdoku](https://github.com/t-dillon/tdoku) benchmark data
(`experiments/sudoku_data.py`):

* **Train:** 1,000 puzzles (the HRM/TRM "1K examples" regime), with validity-preserving
  augmentation (digit relabelling, transposition, band and stack permutations). There are
  two regimes:
  * **mix:** 40% Kaggle, 45% 17-clue, 15% forum-hardest puzzles, mean 25 DFS guesses. This
    matches Sudoku-Extreme's own 1K training set, which mixes easy and hard puzzles
    (mean about 22 backtracks).
  * **hard:** 1,000 puzzles from the enjoysudoku forum's "hardest" list only, mean 149
    guesses. This is our first, harsher regime.
* **Validation:** 1,000 further puzzles of the same regime, used only for checkpoint
  selection.
* **Test:** five disjoint sets, from easy to extreme. A classical solver
  (`tools/sudoku_solver.c`: naked and hidden singles, then depth-first search) labels each
  puzzle and measures its difficulty.

| Test set | puzzles | solved by logic alone (singles) | DFS guesses, mean |
|---|---|---|---|
| Kaggle | 2,000 | 100% | 0 |
| 17-clue | 2,000 | 44% | 5.8 |
| Magictour top-1465 | 1,465 | 0% | 51.9 |
| Forum hardest | 5,000 | 0% | 146.9 |
| Forum hardest, rating 11+ | 2,000 | 0% | 177.5 |

Sudoku-Extreme's test set mixes such sources, with a mean of about 22 backtracks according
to its authors. Our "forum hardest" sets are harder than that average. Numbers are therefore
not directly comparable with HRM's 55% or TRM's 87%, which were also trained for days on
GPUs.

**Models.** Every model gets the same data, augmentation and 4,000 steps of 32 puzzles.
* **Tessera** (212K parameters) uses the Sudoku constraint graph as its topology: each cell
  reads the sums over the other members of its row, column and box. It comes in three
  variants: 32 *free* bits, 32 *monotone* bits, and the continuous twin **Tessera-C**
  (`tanh` state). Tessera-C stops when its state stops changing exactly (in floating
  point).
* **Transformer** (2.2M parameters): a 6-layer encoder from the backbone family of HRM and
  TRM, but without their recursion. It has 81 learned positions.
* **Graph transformer** (2.2M parameters): the same encoder given Tessera's structural
  knowledge. Its position embeddings are built from row, column and box embeddings, and
  each cell attends only to its row, column and box. It is the fair test of *settling*
  versus a *fixed stack of layers* on the same constraint graph.

**Reconsideration (§4.10)** is evaluated separately and labelled as such. It is a
best-first search over the model's own beliefs:
* settle, and if the answer satisfies every rule (the verifier), stop;
* otherwise clamp the least confident cell to one of its three most probable *legal*
  digits and settle again;
* stop after at most 64 settles per puzzle.

The same search runs on both transformers' beliefs.

**Results** with the Sudoku-Extreme-like training mix: % of puzzles solved, 1,000 per test
set, one settle or one forward pass, no search.

| Test set (classical DFS guesses) | **Tessera-C** | Tessera, free bits | Tessera, monotone | Graph transformer | Transformer |
|---|---|---|---|---|---|
| Kaggle (0) | **99.9** | 95.9 | 0.1 | 90.6 | 0.0 |
| 17-clue (5.7) | **47.7** | 0.0 | 0.0 | 0.0 | 0.0 |
| Magictour top-1465 (52) | **6.6** | 0.0 | 0.0 | 0.0 | 0.0 |
| Forum hardest (147) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |
| Forum hardest, rating 11+ (177) | 0.0 | 0.0 | 0.0 | 0.0 | 0.0 |

**With reconsideration**: % solved, and in brackets the settles or forward passes per solved
puzzle. Each model gets the same verifier and at most 64 settles, on the first 100 puzzles
of each set.

| Test set | **Tessera-C** | Tessera, free bits | Tessera, monotone | Graph transformer | Transformer |
|---|---|---|---|---|---|
| Kaggle | **100** (1.0) | 100 (1.3) | 57 (29.8) | 100 (1.3) | 0 |
| 17-clue | **80** (3.7) | 0 | 0 | 0 | 0 |
| Magictour top-1465 | **30** (14.5) | 0 | 0 | 0 | 0 |

![Sudoku results](../results/figures/bench_sudoku.png)

**What this shows.**

1. **Without the structure, a transformer learns nothing at this scale.** The plain
   transformer stayed at the "copy the givens, guess uniformly" loss (13% of blank cells,
   chance is 11%) under both training regimes. A short run at 3× the learning rate, and
   one with row, column and box position embeddings, stayed there too. HRM's authors
   report the same failure for transformers on 1,000 examples.
2. **Settling beats a fixed stack on the same graph.** Given the constraint graph, the
   6-layer graph transformer learns the easy puzzles (90.6%). It solves *none* of the 17-clue
   puzzles, whose propagation chains are longer than six layers. Tessera-C iterates its
   one rule until nothing changes. It solves **47.7%** of them in a single settle, and
   **80%** with reconsideration. It also solves 30% of the Magictour puzzles, which need
   ~52 guesses classically, in under 15 settles each, with a tenth of the parameters.
3. **Thinking time adapts.** Tessera-C settles in 18 steps on Kaggle puzzles and 114 on
   17-clue puzzles.
4. **The stopping signal carries information.** On 17-clue, answers that reached an exact
   fixed point are right 78% of the time, against 48% overall. On the forum-hardest
   puzzles, 65% still reach a fixed point and all of those answers are wrong:
   **termination is not truth** (§11).
5. **At this budget, discreteness costs accuracy on Sudoku.** The free discrete model
   matches the graph transformer on easy puzzles (95.9%) but stops short of 17-clue.
   Monotone bits are the wrong prior altogether: a Sudoku settle must revise beliefs, not
   just accumulate eliminations.
6. **Nothing here solves the forum-hardest puzzles**, which need ~150 guesses classically.
   Trained only on 1,000 of them (the "hard" regime), *every* model solves 0% of every test
   set, even the easy ones. On the forum-hardest test set the free Tessera fills 42% of
   blank cells correctly (83% on Kaggle), the monotone one 34%, the transformer 13%. HRM (55%) and TRM (87%) train for days on GPUs, on a test
   set that averages about 22 backtracks.

### 9.3 Language modelling

The decisive open question (§11) is whether a settling model can model language. We ran three
rounds. The first is a one-hour test on Penn Treebank characters. The second uses enwik8
bytes and longer, compute-matched runs: it redesigns the rule, adds controls, and tests the
Library (§4.5). The third writes reasoning problems into the text and asks whether a
settling core lets the language model solve them without writing out its steps.

#### Round 1: Penn Treebank characters, one hour

We train four models *side by side* on the Penn Treebank as a character stream (Mikolov's
word-level files, so `<unk>` is spelled out and numbers are close to, but not identical with,
the classic PTB-char setup). Each model gets **one CPU core and the same number of
minutes**, and test bits per character are measured with ≥ 128 characters of context. The
models are matched in compute per character (7.4 vs 8.4 MFLOP), not in parameters:

* **Transformer:** a GPT-style decoder (RoPE, pre-LN), 4 layers, d = 256, 3.2M parameters.
* **Tessera-C:** one shared rule iterated T = 4 times, 1.1M parameters. Each character cell
  reads its 4 most recent cells and one causal content-addressed link (attention over
  earlier cells).
* **Tessera-D:** the same, with discrete states (continuous-to-discrete curriculum).
* **Tessera-C without links:** the local window only, as an ablation.

| Model | parameters | MFLOP / character | training steps in 60 min | test BPC |
|---|---|---|---|---|
| Transformer (GPT-style, 4 layers) | 3.19M | 7.4 | 1,563 | 1.595 |
| **Tessera-C** (window + one content-addressed link, T = 4) | 1.11M | 8.4 | 1,637 | **1.579** |
| Tessera-D (the same, discrete state) | 1.11M | 8.4 | 1,501 | 1.632 |
| Tessera-C without links (local window only) | 0.87M | 5.7 | 2,662 | **1.523** |

![PTB character-level training curves](../results/figures/bench_lm.png)

At equal compute and time, Tessera-C slightly beats the transformer with a third of its
parameters, and discreteness costs about 0.05 BPC. But each model sees only 13–22M
characters, and the cheapest, local-only model wins: at 1.5–1.6 BPC all four are still
learning local statistics. Round 1 says a settling model *can* learn text. It cannot say
how it compares once short-range statistics are exhausted.

#### Round 2: enwik8 bytes, three hours, compute-matched

**Protocol.**
* **Data.** enwik8, the first 10⁸ bytes of an English Wikipedia XML dump, with the standard
  90M / 5M / 5M split. It is modelled as raw bytes with a 256-byte context.
* **Training.** Every model trains with one CPU thread, on batches of 32 × 256 bytes, with
  AdamW and a cosine schedule. The 4-layer transformer's 180-minute budget comes to 4,370
  steps: 36M bytes, 0.4 of an epoch. Every later model trains for exactly those 4,370 steps,
  so all of them see the same bytes. The two v3 rules got the same 180 minutes instead
  (4,082 and 4,465 steps). All are matched in compute per byte (7.5 MFLOP) unless a row
  says otherwise.
* **Scoring.** Test bits per byte (BPC) are measured on the first 1M test bytes, with
  ≥ 128 bytes of context. Curves over the number of iterations use the first 200k.
* **Code.** `experiments/exp_lm2.py`; `scripts/run_lm2.sh` reruns everything.

**Step 1: a rule that refines its state instead of replacing it** (30-minute runs).

| Model | parameters | MFLOP / byte | steps in 30 min | test BPC |
|---|---|---|---|---|
| Transformer (4 layers) | 3.29M | 7.5 | 594 | **2.527** |
| v1: the round-1 rule (replaces the state; T = 4) | 1.24M | 8.6 | 690 | 3.891 |
| v2: one residual rule, T = 6, every iteration supervised | 1.12M | 13.5 | 394 | 2.752 |
| v2, last iteration supervised only | 1.12M | 13.5 | 406 | 2.702 |

The round-1 rule *replaced* each cell's state at every step. On enwik8 it stalled at about
3.9 BPC. Version 2 makes the state a residual stream that one shared rule keeps refining:
s ← s + link(LN s) + window(LN s), then s ← s + MLP(LN s). This is a transformer block
whose weights are reused at every iteration, plus Tessera's local window. It learns, but at
1.8× the transformer's compute per byte it gets a third fewer steps, and it trails. Every
later model therefore matches the transformer's compute per byte. Supervising every
iteration ("deep stability supervision", §6.2) costs 0.05 BPC against supervising only the
last one.

**Step 2: what helps, at equal compute.** Every row trains for 4,370 steps (the v3 rules
for the same 180 minutes, 4,082 and 4,465 steps). Iterated models are scored at the depth
that matches the transformer's compute.

| Model | parameters | MFLOP / byte | test BPC (two seeds where shown) |
|---|---|---|---|
| Transformer, 4 layers | 3.29M | 7.5 | 1.846 / 1.845 |
| **Tessera's cell rule, 4 unshared copies** (window + link in every block) | 3.30M | 7.5 | **1.674 / 1.718** |
| Control: transformer, 3 layers | 2.50M | 5.6 | 1.895 |
| Control: Tessera's cell rule, 3 unshared copies | 2.50M | 5.7 | 1.854 / 1.794 |
| v3: **one** rule, applied 4 times | 0.92M | 7.5 | 1.999 |
| v3 trained at a random depth (2–6), run 4 times | 0.92M | 7.5 | 2.006 |
| v4: settle in the middle (encode, shared rule × 2, decode) | 2.50M | 7.5 | 1.864 |
| Transformer + Library | 3.29M + 33.6M lookup | 7.6 | 1.831 |
| v3 random depth + Library, run 4 times | 0.92M + 33.6M lookup | 7.6 | 1.983 |

![enwik8: training curves and adaptive settling](../results/figures/bench_lm2.png)

**What round 2 shows.**

1. **Tessera's cell rule is a much better block for text than a transformer block.** A
   cell reads its neighbourhood through a fixed window and distant cells through
   content-addressed links. Four unshared copies of that rule reach **1.674 and 1.718**
   test BPC over two seeds, against 1.846 and 1.845 for the transformer, at equal
   parameters, compute and data.
   The rule is a transformer block plus a 4-cell causal window, a depthwise convolution.
   The gain agrees with earlier findings that short causal convolutions help language
   models (Primer, So et al., 2021; H3, Fu et al., 2023; canon layers, Allen-Zhu, 2025).
   So this is Tessera's *topology* paying off, not its settling. The fourth copy is worth
   0.08–0.18 BPC over the two seeds; a fourth transformer layer is worth 0.05. Cell-rule
   stacks also vary more between seeds (by 0.04–0.06 BPC) than the transformer does
   (0.001).
2. **Iterating one rule does not pay for itself on text.** Settling trades parameters for
   iterations. On text at this scale, parameters per FLOP are what matter, so the trade
   runs the wrong way.
   * A single rule applied four times (v3, 0.92M parameters) trails the transformer by
     0.15 BPC and its own unshared stack by 0.33. The gap grows slowly with training (0.13
     after one hour, 0.15 after three), as expected for a model limited by parameters
     rather than by compute.
   * Sharing only the middle two of four blocks (v4, the prelude–core–coda layout of
     recurrent-depth LLMs, Geiping et al., 2025) recovers most of that: 1.864, within
     0.02 of the transformer with 24% fewer parameters. But three unshared blocks, with
     v4's parameters and a quarter less compute, reach 1.854 and 1.794 over two seeds.
     The extra shared iteration buys nothing.
3. **Random-depth training makes a rule settle on text.** v3 trained at depth 4 overshoots.
   On the first 200k test bytes it scores 1.920 at four iterations, 1.987 at five and
   2.154 at six. The same rule trained at a random depth of 2–6 costs 0.007 BPC at four
   iterations. It then changes by less than 0.01 from four to six iterations and degrades
   only slowly after that (1.970 at eight), so extra iterations no longer do damage. That is the
   "more steps never hurt" half of prediction 3 (§10), now on text. The other half, that
   extra steps help on harder inputs, does not show up in next-byte prediction. Settle in
   the middle, trained at a random depth of only 1–3, does not settle. Past its training
   range it degrades, and its core's state still changes by more than 20% per iteration.
4. **Per-byte adaptive settling works, but saves little.** Each byte keeps iterating until
   its prediction stops changing (KL(p_t ‖ p_t−1) < ε); later bytes still read its frozen
   state. At equal BPC this needs 5–12% fewer rule applications than running every byte
   for a fixed number of iterations (v2, v3). At this scale most bytes need about the same
   depth.
5. **The Library helps the small rule more than the transformer, but only a little.** A
   33.6M-parameter hashed n-gram memory (4 tables of 2¹⁷ entries for the 2-, 3-, 4- and
   6-grams ending at each byte, as in BLT's hash embeddings) adds parameters with almost
   no multiply-adds. It improves the transformer by 0.015 BPC and the random-depth rule by
   0.023 at four iterations (0.028 at six). The direction matches §4.5: knowledge kept
   outside the rule relieves a small rule more than a large one. But the effect is far
   too small to close the gap.
6. **Samples.** Continuations of the same 256-byte test prompt, an article on relativity
   that ends mid-word (temperature 0.7):

   ```text
   PROMPT (its end)
   …the speed of light.
   
   ==Einstein’s general theory of relativity==
   Einstein’s [[general relativity|general theory]] modifies the disti

   TRANSFORMER, 1.846 BPC
   nctive God from his character.  However, some of the names of the [[Eastern Chinese Adding|euroces]] and [[Greek (phone)|Gallack]] and [[Gaul]] was that they were recognized as the mountain of [[byte (company)|breads]].
   
   In 1952, …

   CELL RULE, 4 UNSHARED COPIES, 1.674 BPC
   nctivity of Isabelline bodies.
   
   ===Norse stations===
   All the [[virus of network]]s are supported by the [[information of colonial relativity]] (which can be both direct to body in the [[zone protocol (company)|zone]]) and …

   ONE RULE APPLIED 4 TIMES, 1.999 BPC
   nction of facilities, and the south of the authorities, and when the partners in the described were said to independent acception around and his some case in the surname of the early 1930s, one the designation of Brathan …
   ```

   All three write Wikipedia markup and English-like phrases. None is coherent; at
   1.7–2.0 BPC, after 0.4 epochs on one CPU core, that is expected.
   `python -m experiments.exp_lm2 --model rules4 --tag _long --generate "Your text"`
   samples from the kept weights.

**What this means for Tessera and language.** Tessera can now model text, and its cell
rule is the best language block we have trained. Its distinctive mechanism, one rule
iterated until it settles, is the wrong trade for next-byte prediction at this scale: it
saves parameters and spends compute, and perplexity rewards the opposite. Settling earns
its keep where a token needs a long computation: propagating constraints, following
links, executing an algorithm (§8, §9.1–9.2). Next-byte prediction on Wikipedia rarely
asks for that. A Tessera language model should therefore be a hybrid:
* unshared cell rules for the bulk of the text;
* a settling core that only the tokens that need long computation enter, with adaptive
  depth;
* knowledge in the Library.

These are runs of 3–37M parameters and 36M training bytes on one CPU core. Whether the
cell rule's advantage survives at scale is untested. Round 3 asks whether a settling core
helps on text that needs reasoning.

#### Round 3: reasoning written as text

Next-byte prediction on Wikipedia rarely needs a long computation. Round 3 writes problems
that do into the enwik8 stream, as plain text, and asks each model to answer them without
writing out any steps.

**Protocol.**
* **Problems.** *Variable chains*: `a=7;x=5;b=a;c=b;y=x;…?c=7`. Each chain is defined in
  program order and three chains are interleaved, so finding `c` takes one lookup per hop.
  Training chains have 1–8 hops, and each problem asks four questions about random
  variables. The test uses two chains of *equal* length (1–12 hops) and asks for the end
  of one of them: neither length nor position gives the answer away, and a guess scores
  50%. A first test, with a long queried chain beside shorter ones, let "the root of the
  longest chain" answer every question of 10+ hops; it was discarded and every run
  re-scored. *Addition*, written least-significant digit first: training numbers have at
  most 8 digits, test numbers up to 16.
* **Training.** Every model is fine-tuned for 4,000 steps from its round-2 enwik8 weights.
  (From scratch, the models were still at about 1% on addition after 750–2,250 steps; logs
  in `results/interrupted/lm3_scratch/`.) Half of each batch is enwik8 windows and half is
  problem windows. Answer bytes weigh 10× in the loss.
* **Scoring.** 200 problems per chain length and per number of digits, exact match under
  greedy decoding. *Cost* counts block applications per problem: the problem's bytes and
  the generated answer bytes, times the blocks each byte goes through. One block
  application is about 1.8 MFLOP for every model here. Text is scored in bits per byte on
  500k enwik8 test bytes.
* **Code.** `experiments/exp_lm3.py`; `scripts/run_lm3.sh` reruns everything, and
  `python -m experiments.probe_lm3` runs the probes in findings 3–5.

**Models** (3.3M parameters; the 8-layer transformer 6.4M, the hybrid 4.1M):
* transformers with 4 and 8 layers (the 8-layer model starts as the 4-layer one with each
  block duplicated, computing the same function);
* the 4-block cell-rule stack of round 2;
* a 4-layer transformer that writes out each step (`?c=b=a=7`): chain of thought;
* the **hybrid**: the cell-rule stack with one shared settling core between its second and
  third blocks, iterated T ∈ {0,…,6} times in training (T = 0 is the plain stack). At test
  time it runs a fixed T, or each byte stops on its own once an iteration changes its state
  by less than ε relative to its norm (at most 32 iterations); later bytes read its final
  state;
* a **value signal** for the 4-layer transformer and for the hybrid: the byte that
  completes each definition (`b=a`) is also trained, through a small extra head, to
  predict that variable's value. This is the information chain of thought writes out, but
  given as a training target. Nothing extra is written at test time.

| Model | chains, 1–8 hops | chains, 10–12 hops | addition, ≤ 8 digits | addition, 9–16 digits | text BPC | cost of a 12-hop chain problem |
|---|---|---|---|---|---|---|
| Transformer, 4 layers | 51% | 52% | 100% | 0% | 1.783 | 424 |
| Transformer, 8 layers | 49% | 51% | 100% | 0% | 1.758 | 848 |
| Cell-rule stack (4 blocks) | 51% | 48% | 100% | 0% | 1.610 | 424 |
| Transformer writing its steps | **100%** | **100%** | 100% | 0% | 1.790 | 520 |
| Transformer + value signal | 48% | 54% | 92% | 0% | 1.840 | 424 |
| Hybrid, 4 iterations (0–8 alike) | 52% | 47% | 100% | 0% | **1.607** | 848 |
| Hybrid + value signal, 0 iterations | 63% | 46% | 94% | 0% | 1.666 | 424 |
| Hybrid + value signal, 2 iterations | 91% | 50% | 99% | 0% | 1.660 | 636 |
| Hybrid + value signal, 4 iterations | 97% | 54% | 99% | 0% | 1.666 | 848 |
| Hybrid + value signal, 8 iterations | 97% | 60% | 99% | 0% | 1.709 | 1,272 |
| Hybrid + value signal, adaptive (ε = 0.1) | 97% | 60% | 99% | 0% | 1.664\* | 771 |

\* First 200k test bytes, where the same model scores 1.667 at 4 fixed iterations. Every
setting, including ε = 0.03 and 0.01, is in [`results/BENCHMARKS.md`](../results/BENCHMARKS.md).

By chain length (accuracy in %, cost in block applications per problem):

| hops | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 10 | 12 |
|---|---|---|---|---|---|---|---|---|---|---|
| Hybrid + value signal, 0 iterations | 98 | 78 | 70 | 53 | 45 | 52 | 53 | 53 | 48 | 44 |
| … 2 iterations | 100 | 100 | 100 | 100 | 98 | 93 | 77 | 61 | 49 | 51 |
| … 8 iterations | 99 | 99 | 100 | 100 | 100 | 97 | 95 | 87 | 66 | 55 |
| … adaptive (ε = 0.1) | 100 | 99 | 100 | 99 | 100 | 97 | 95 | 88 | 67 | 55 |
| … adaptive: iterations at the answer | 3.3 | 4.1 | 4.7 | 5.1 | 5.4 | 5.6 | 5.9 | 6.0 | 5.9 | 5.8 |
| … adaptive: cost | 116 | 175 | 235 | 294 | 354 | 413 | 472 | 532 | 651 | 771 |
| … 8 iterations: cost | 216 | 312 | 408 | 504 | 600 | 696 | 792 | 888 | 1,080 | 1,272 |
| Transformer writing its steps | 99 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 | 100 |
| … cost | 80 | 120 | 160 | 200 | 240 | 280 | 320 | 360 | 440 | 520 |

![Reasoning written as text: accuracy, iterations and cost by chain length](../results/figures/bench_lm3.png)

**What round 3 shows.**

1. **Graded only on final answers, no model learns to follow a single reference.**
   Transformers with 4 and 8 layers, the cell-rule stack, and the hybrid at any depth all
   stay at 45–60% at every chain length. All of them learn direct lookups (`?a=` when
   `a=7`) and addition within the training length.
2. **Chain of thought solves chains, and cheaply.** Writing `?c=b=a=7` puts one hop into
   each written byte. The transformer that does so answers 99–100% at every length up to
   12 hops, beyond its training range, for 11–23% more compute than reading the problem
   alone.
3. **With the value signal, a settling core follows chains without writing steps; a
   transformer does not.** The same signal leaves the transformer at chance. The hybrid
   reaches 97% on 1–8 hops at 4 or 8 iterations, and the iterations do the work: with
   none it answers one hop (98%) and fails from four. A probe of the value head shows how
   far values travel down a chain. At the byte that completes each definition, the
   transformer with the signal knows the value only 2 links from its number. The hybrid
   knows it 4 links away with no core iteration, 7 with one, 8 with two and 10 with four
   (≥ 91%). Without the signal, the hybrid's iterations change nothing.
4. **Past the training length, answers fail before the stored values do.** At 8 iterations,
   definitions 9 and 10 links deep still hold their values (97%, 94%), but a question
   about a variable 10 links deep is answered only 66% of the time. Asking at a given
   depth inside 12-hop chains gives similar numbers: 94% at 4 links, 82% at 8, 67% at 10
   and 54% at 12, against 100%, 87%, 66% and 55% when the whole chain is that long. So the
   depth asked matters far more than the length of the problem. Far beyond its trained 0–6 iterations the core diverges: accuracy on 1–8
   hops is 92% at 16 iterations, 66% at 24 and 18% at 32.
5. **The hybrid chooses its own depth at the answer.** With ε = 0.1 it stays within a
   point of 8 fixed iterations at every chain length, for 54–61% of their compute. At the
   answer it runs 3.3 iterations for one hop and 6.0 for eight, and no more beyond
   (5.8–5.9): 6 is the most it was trained with. Text bytes stop after one iteration
   (1.664 BPC). At the definitions, halting does not track depth: deeper definitions stop
   *earlier* (6.1 iterations three links deep, 3.5 at eleven) and still hold their values.
   Smaller thresholds never settle: ε = 0.03 runs 27 iterations per text byte and
   collapses to 33% on 1–8-hop chains, and ε = 0.01 runs all 32 (18%).
6. **Chain of thought is still better.** It is more accurate from 6 hops on, and it costs
   about two-thirds as much as the adaptive hybrid at every length. The value signal costs
   the hybrid about 0.06 BPC on text (1.607 → 1.666 at 4 iterations); the hybrid stays
   ahead of every transformer (1.758–1.840).
7. **Nobody extends addition.** Every model is at 92–100% up to 8 digits and at 0% from 9.
   Learned from raw text, digit alignment does not generalize in length, for transformers
   or for the cell rule. In §8.2 the alignment was given, and settling carried addition to
   10,000 digits.

**What this means.** Settling gives a language model depth that it can spend inside its
own state, and it decides how much to spend at the answer. With an intermediate training
signal, iterating one shared block follows reference chains that 4 or 8 transformer
layers do not learn to follow, even with the same signal. But it falls short of the §8
models on three counts. It needs that signal, which ordinary text does not supply. It does
not extrapolate: 55–67% at 10–12 hops against 87% at 8. And on this task, writing the
steps out is both more accurate and cheaper. The probes point to the next target: the
values travel further down a chain than the answers can reach, so the readout, not the
propagation, is the first thing to fail beyond the training length.

### 9.4 What the benchmarks say

* **Settling is the right inductive bias when the computation is long.** On Sudoku, with
  the constraint graph given to both, a model that iterates one rule until nothing
  changes solves puzzles a fixed 6-layer stack cannot reach. That is 47.7% vs 0% of
  17-clue puzzles, and 80% vs 0% with reconsideration, with a tenth of the parameters.
* **Certified halting works on a public benchmark, but it needed a new idea.** Free
  discrete states detect halting perfectly on our generated tasks. On CLRS-30's larger
  graphs they oscillate. Monotone states make halting a theorem rather than a hope: 100%
  certified on every official test graph, in 10–28 steps, with no step count supplied.
* **Accuracy and guaranteed halting do not yet come together.** With free bits, Tessera
  matches an MPNN that is *told* the true step count, on average over the ten CLRS graph
  tasks (72.8 vs 73.3). It is 40 points better on bridges and 15 worse on topological
  sort. But it certifies only 17% of its answers. With monotone bits it certifies 100%,
  and gives up 8 points.
* **Discreteness still costs accuracy on Sudoku.** There the continuous twin was far
  stronger than either discrete variant. Discreteness buys certification and exact
  sparsity; at our scale, on that task, it is paid for in accuracy.
* **On text, Tessera's topology helps and its settling does not.** On enwik8, at equal
  compute and data, a stack of Tessera's cell rules (a local window plus a
  content-addressed link in every block) beats a transformer: 1.70 vs 1.85 bits per byte,
  averaged over two seeds. Iterating one shared rule instead trades parameters for compute. Next-byte
  prediction rewards the opposite trade, so the pure settling model trails by 0.15 BPC.
  Sharing only the middle blocks ties the transformer, but no better than not sharing.
  Random-depth training makes the rule settle on text, and per-byte adaptive depth then
  saves 5–12% of the iterations. The one-hour PTB test was too short to show any of this.
* **Inside text, settling adds reasoning depth only with an intermediate signal, and
  writing the steps out is still better.** Graded on final answers alone, no model
  (transformer, cell-rule stack or hybrid) learns to follow a single reference written in
  text. Trained also to predict each definition's value, the hybrid's settling core
  answers 97% of 1–8-hop chains without writing anything, and spends more iterations on
  deeper ones; a transformer given the same signal stays at chance. Past the 8-hop
  training length it falls to 55–67%, while a transformer that writes its steps stays at
  99–100% for two-thirds of the compute.


---

## 10. From proof of concept to a general model

What has been shown is the reasoning core. A model that replaces LLMs also needs language,
knowledge, and long-form generation. A staged plan, with what would count as failure at each
stage:

| Stage | Build | Success looks like | Falsified if |
|-------|-------|--------------------|--------------|
| 0 (this repo) | Reasoning core on algorithmic tasks | Accuracy that holds 25–1,000× beyond training size; certified halting; compute ∝ information flow | Achieved on three generated tasks (§8). On public benchmarks (§9): settling beats fixed depth on Sudoku, and on CLRS-30 Tessera matches an oracle-step MPNN on average, or certifies 100% of its answers, but not yet both. On enwik8 its cell rule beats an equal-compute transformer, but settling does not pay on text. Inside text, a settling core follows 1–8-hop reference chains without written steps only with an intermediate training signal, and chain of thought remains better |
| 1 | **Learned topologies.** Pointer links over raw token or byte sequences for multi-hop QA, program tracing, and long-dependency benchmarks | Accuracy flat in depth and length where transformers decay | Links cannot be learned without hand-specified structure |
| 2 | **Tessera-Text-S:** 50–100M-parameter rule, byte patches, masked-settling pretraining, 1B-slot Library | Matches a transformer of equal training FLOPs on held-out likelihood or infill accuracy, at lower inference FLOPs | Masked settling trails by a widening margin as compute grows |
| 3 | **Reasoning RL + reconsideration** | On math and code benchmarks, accuracy rises with test-time steps; certified answers are far more accurate than uncertified ones | Certificates stop predicting correctness on open-ended tasks |
| 4 | **Scale-out:** ~1B rule, 10¹⁰–10¹¹-slot Library, episodic memory | Frontier-level knowledge from the Library; reasoning from settling; 10–100× fewer inference FLOPs per solved task | Knowledge cannot be factored out of the rule without large losses |

**Falsifiable predictions at scale:**

1. On tasks with an algorithmic core (arithmetic, multi-hop lookup, search, program
   tracing), Tessera's accuracy-versus-size curve stays flat far past its training sizes,
   while LLM curves decay.
2. Inference FLOPs per solved problem scale with the information that must flow (U), not
   with model size × tokens generated.
3. More settling steps at test time help harder instances without retraining. For the
   discrete model, more steps beyond quiescence never hurt.
4. Editing a Library slot changes the dependent answers, and only those.
5. Certified answers are markedly more accurate than uncertified ones, so the certificate is
   a usable confidence signal.

---

## 11. Limitations, risks and open problems

* **Not a language model yet, and settling is not what helps on text.** Our language
  models are small: 3–37M parameters trained on 36M bytes on one CPU core.
  * What helps is the cell rule: on enwik8 a stack of cell rules beats an equal-compute
    transformer by 0.15 bits per byte (two seeds).
  * What does not help is iterating one rule. At equal compute a single shared rule
    trails by 0.15, and the gap widens slowly with training, as the Stage 2 falsifier
    warns. Sharing only the middle blocks ties the transformer but loses to not sharing.
  * Per-byte adaptive depth saves only 5–12% of the iterations.
  * Inside text, settling helps reasoning only with an intermediate training signal that
    ordinary text does not supply. With it, a hybrid answers 97% of 1–8-hop reference
    chains without written steps (a transformer with the same signal: chance), but only
    55–67% at 10–12 hops, and a transformer that writes its steps is more accurate for
    two-thirds of the compute (§9.3, round 3).

  So a language Tessera should be a hybrid: unshared cell rules for text, and a settling
  core entered only by tokens that need long computation (§9.3). Whether masked settling
  matches autoregressive pretraining is still untested.
* **Topology is a prior.** We chose digit alignment, the grid, and content-addressed links.
  For text, links must be learned. Section 8.3 uses a learned name matcher. It is right at
  training sizes, but its error grows with the number of candidates, and it becomes the
  first thing to fail. Learned from raw text in round 3 (§9.3), neither the reference
  links nor the digit alignment extrapolated in length. Learning links that stay exact at scale, or resolving symbols by
  exact lookup, is open work.
* **Discrete optimization is finicky.** From scratch, discrete training learned addition
  but stalled on programs and mazes. At learning rate 2e-3 it diverged in one of two runs,
  and a strong write cost caused late collapses. The continuous-to-discrete curriculum
  (§6.3) made all three tasks train, but it is one more schedule to tune. At scale,
  permanently mixing discrete "committed" channels with continuous "working" channels may
  be the more robust design.
* **Dense global coupling erodes the savings.** If every cell must read every other at every
  step, as in dense attention or global registers, ripple scheduling saves little. Sparse,
  content-addressed links are therefore essential, not optional.
* **Hardware.** GPUs prefer dense batches. Event-driven updates need continuous batching
  of active cells across many problems (as in LLM serving) or dataflow and neuromorphic
  hardware.
* **Interpretability is possible but not automatic.** Discrete states make the learned
  rule *finite*, so it can be enumerated and checked. In our addition model it is not yet
  *compact*: 266 state codes, used redundantly (§8.2.6). State-minimization or
  minimum-description-length regularizers are a natural next step.
* **Certificates certify termination, not truth.** A certificate shows the computation
  stopped. Whether the answer is right is the verifier's job (§4.10). On the hardest Sudoku
  puzzles, 65% of Tessera-C's settles reach an exact fixed point, and every one of those
  answers is wrong (§9.2).
* **Guaranteed halting and accuracy do not yet come together.** Monotone states make
  halting a theorem, but a node can only accumulate facts and has at most D changes to
  spend. On CLRS-30 this cost 8 points of average accuracy against free bits. It also made
  the model stop too early on large sparse graphs. On Sudoku it failed outright, because
  settling there must revise beliefs (§9). The natural next design is a hybrid:
  monotone "committed" bits that carry the answer and certify halting, beside free
  "working" bits that may oscillate as long as the committed part has settled.
* **Training budgets are tiny.** Every benchmark model here trains for minutes to an hour
  on one CPU core: 3,000–4,000 steps, against 10,000 GPU steps for CLRS baselines and days
  of GPU time for HRM and TRM. All comparisons are at equal budgets; absolute numbers would
  rise with compute for every model.

---

## 12. Relation to prior work

Tessera is a synthesis, and it owes a lot to several lines of work:

* **Weight-shared, iterated depth.** Universal Transformers with per-position adaptive
  computation (Dehghani et al., 2019; Graves, 2016), PonderNet (Banino et al., 2021), Deep
  Equilibrium Models (Bai et al., 2019), looped transformers (Giannou et al., 2023; Yang et
  al., 2024; Fan et al., 2024), recurrent-depth LLMs (Geiping et al., 2025), and latent
  chain-of-thought (Coconut; Hao et al., 2024).
* **Recurrent nets that extrapolate algorithms.** The Neural GPU learned binary addition
  and multiplication and generalized far beyond training lengths. It was fragile on highly
  structured inputs such as long carry chains (Kaiser & Sutskever, 2016; Price et al.,
  2016). DeepThinking networks extrapolated prefix sums and mazes from easy to hard and
  introduced recall and the progressive loss against "overthinking" (Schwarzschild et al.,
  2021; Bansal et al., 2022). Abacus embeddings with looped transformers pushed transformer
  addition to ~100 digits from 20-digit training (McLeish et al., 2024).
* **Tiny recursive reasoners.** HRM (Wang et al., 2025) and TRM (Jolicoeur-Martineau, 2025)
  showed that very small recursive networks with deep supervision beat large LLMs on
  Sudoku, mazes and ARC. Recurrent Relational Networks (Palm et al., 2018) iterated message
  passing on the Sudoku constraint graph, the topology Tessera uses in §9.2.
* **Neural algorithmic reasoning.** CLRS-30 (Veličković et al., 2022) and its strongest
  processors, such as Triplet-GMPNN (Ibarz et al., 2022), learn to execute classical
  algorithms. They are usually supervised on the algorithm's intermediate states
  ("hints") and given the true number of steps at test time. Rodionov & Prokhorenkova
  studied training without hints (2023). Their Discrete Neural Algorithmic Reasoning (2025)
  constrains the reasoner to finite, *predefined* discrete states and, with hint
  supervision, reaches perfect and provably correct execution on several CLRS algorithms.
  Tessera's states are discrete too, but they are learned from inputs and outputs alone,
  and the model decides itself when to stop (§9.1).
* **Cellular automata and attractors.** Neural cellular automata (Mordvintsev et al., 2020),
  differentiable logic cellular automata with discrete learned rules (Miotti et al., 2025),
  Hopfield networks and their modern form (Hopfield, 1982; Ramsauer et al., 2021), and
  relaxation labelling, which iterates discrete labels to local consistency (Rosenfeld,
  Hummel & Zucker, 1976).
* **Conditional and event-driven computation.** Mixture-of-Depths (Raposo et al., 2024),
  delta-based sparse CNN inference (Parger et al., 2022), spiking and neuromorphic systems,
  and semi-naive Datalog evaluation, which only re-derives from facts that changed. Ripple
  scheduling is semi-naive evaluation for a learned rule.
* **Memory and non-autoregressive generation.** Product-key memory (Lample et al., 2019),
  memory layers at scale (Berges et al., 2024), Titans (Behrouz et al., 2025), masked
  diffusion LMs (Sahoo et al., 2024; Nie et al., 2025), and byte patches with hashed
  n-gram embeddings (Pagnoni et al., 2024), the form our Library takes in §9.3.
* **Latent reasoning and intermediate supervision.** Chain of thought writes the
  intermediate steps as text (Wei et al., 2022). Supervising intermediate steps can
  make compositional tasks learnable that final answers alone do not teach (Wies et al.,
  2023). Implicit chain of thought distils or gradually removes written steps (Deng et al.,
  2023; Deng, Choi & Shieber, 2024). Transformers trained on final answers compose facts
  latently only weakly (Yang, Gribovskaya et al., 2024; Wang, Yue et al., 2024), as our
  round-3 baselines did. Our value signal supervises an internal state rather than written
  output, and the settling core is what makes use of it (§9.3).
* **Local mixing in language models.** Short causal convolutions next to attention help
  language models: Primer's depthwise convolutions (So et al., 2021), H3's shift operator
  (Fu et al., 2023) and canon layers (Allen-Zhu, 2025). Tessera's cell rule, a fixed local
  window plus content-addressed links, is of this kind. On enwik8 it is what helps (§9.3).

**What is new here, to my knowledge, is the combination below.** Each ingredient has
antecedents above.

1. A *discrete* workspace whose settling is **exactly certifiable**: by fixed points, global
   cycles and *region-wise periodicity*. The region-wise check proves termination even
   when independent local oscillators make the global period astronomically long. There
   is no learned halting head.
2. **Exact event-driven ("ripple") execution** of a learned rule, with cost proportional
   to state changes. About 4 rule applications per digit for addition at any length.
3. **Hard, content-addressed links** ("infer the graph once, then think on it"), and the
   finding that symbolic names should be resolved *exactly*. With exact links, a rule
   trained on ≤ 15 hops follows 1,023-hop chains.
4. A **training recipe for discrete settling models**: deep stability supervision,
   continuous-to-discrete hardening, solve-then-settle, and selection by in-distribution
   per-cell error rate.
5. An honest **ablation of discreteness itself**. It buys certification and exact sparsity,
   not accuracy.
6. **Monotone (set-only) states**, which turn halting from something detected into a
   theorem. On CLRS-30, every official test graph settles to a certified fixed point in
   10–28 steps, with no step count supplied (§5.2, §9.1).

The system-level design (§4.5–4.10) places this core inside a general model; that part is
proposed, not demonstrated.

### References (abridged)

Allen-Zhu (2025) *Physics of Language Models: Part 4.1, Architecture Design and the Magic of
Canon Layers.* · Allen-Zhu & Li (2024) *Physics of Language Models 3.3: Knowledge Capacity
Scaling Laws.* ·
Bai, Kolter & Koltun (2019) *Deep Equilibrium Models.* · Banino et al. (2021) *PonderNet.* ·
Bansal et al. (2022) *End-to-end Algorithm Synthesis with Recurrent Networks: Logical
Extrapolation Without Overthinking.* · Behrouz et al. (2025) *Titans.* · Berges et al. (2024)
*Memory Layers at Scale.* · Dehghani et al. (2019) *Universal Transformers.* · Deng et al.
(2023) *Implicit Chain of Thought Reasoning via Knowledge Distillation.* · Deng, Choi &
Shieber (2024) *From Explicit CoT to Implicit CoT: Learning to Internalize CoT Step by
Step.* · Dziri et al.
(2023) *Faith and Fate.* · Fan et al. (2024) *Looped Transformers for Length Generalization.*
· Geiping et al. (2025) *Scaling up Test-Time Compute with Latent Reasoning: A Recurrent Depth
Approach.* · Giannou et al. (2023) *Looped Transformers as Programmable Computers.* · Graves
(2016) *Adaptive Computation Time.* · Fu et al. (2023) *Hungry Hungry Hippos: Towards Language
Modeling with State Space Models.* · Hao et al. (2024) *Coconut.* · Ibarz et al. (2022) *A Generalist Neural Algorithmic Learner.* · Jolicoeur-Martineau (2025)
*Less is More: Recursive Reasoning with Tiny Networks.* · Kaiser & Sutskever (2016) *Neural
GPUs Learn Algorithms.* · Lample et al. (2019) *Large Memory Layers with Product Keys.* ·
McLeish et al. (2024) *Transformers Can Do Arithmetic with the Right Embeddings.* · Merrill &
Sabharwal (2023) *The Parallelism Tradeoff.* · Miotti et al. (2025) *Differentiable Logic
Cellular Automata.* · Mordvintsev et al. (2020) *Growing Neural Cellular Automata.* · Nie et
al. (2025) *LLaDA.* · Pagnoni et al. (2024) *Byte Latent Transformer.* · Parger et al. (2022)
*DeltaCNN.* · Price, Zaremba & Sutskever (2016) *Extensions and Limitations of the Neural
GPU.* · Ramsauer et al. (2021) *Hopfield Networks is All You Need.* · Palm, Paquet & Winther (2018) *Recurrent Relational Networks.* · Raposo et al. (2024)
*Mixture-of-Depths.* · Rodionov & Prokhorenkova (2023) *Neural Algorithmic Reasoning Without Intermediate
Supervision.* · Rodionov & Prokhorenkova (2025) *Discrete Neural Algorithmic Reasoning.* ·
Rosenfeld, Hummel & Zucker (1976) *Scene Labeling by Relaxation
Operations.* · Sahoo et al. (2024) *MDLM.* · Schwarzschild et al. (2021) *Can You Learn an
Algorithm?* · So et al. (2021) *Primer: Searching for Efficient Transformers for Language
Modeling.* · Tarski (1955) *A Lattice-Theoretical Fixpoint Theorem and its Applications.* ·
Veličković et al. (2022) *The CLRS Algorithmic Reasoning Benchmark.* · Wang, Yue, Su & Sun
(2024) *Grokked Transformers are Implicit Reasoners.* · Wang et al. (2025)
*Hierarchical Reasoning Model.* · Wei et al. (2022) *Chain-of-Thought Prompting Elicits
Reasoning in Large Language Models.* · Wies, Levine & Shashua (2023) *Sub-Task Decomposition
Enables Learning in Sequence to Sequence Tasks.* · Yang et al. (2024) *Looped
Transformers are Better at Learning Learning Algorithms.* · Yang, Gribovskaya, Kassner, Geva
& Riedel (2024) *Do Large Language Models Latently Perform Multi-Hop Reasoning?* · Zhou et
al. (2024) *Transformers Can Achieve Length Generalization But Not Robustly.*
