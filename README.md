# Tessera

**A reasoning architecture that thinks by *settling* instead of by generating tokens.**

An LLM runs a huge network once per token, and "thinks longer" by talking to itself.
Tessera runs **one tiny learned rule, over and over, on a workspace of discrete cells, until
nothing changes**:

- **Depth is decided by the problem, not the architecture.** A harder instance simply
  settles for more steps.
- **Compute goes only where the state is changing.** Event-driven "ripple" execution is
  *exactly* equivalent to updating everything, and costs work ∝ the information that has
  to flow.
- **It knows exactly when it is done.** The state is discrete, so an exact fixed point,
  or exact cycles (globally or region by region) on which the answer is constant,
  *certifies* that more thinking cannot change the answer.
- **Knowledge stays out of the rule.** It belongs in a sparse, editable memory (proposed),
  so the reasoning core can stay tiny.

📄 **Full design document: [`docs/TESSERA.md`](docs/TESSERA.md)** covers why LLMs are
structurally inefficient, the architecture, training, the cost model, the generalization
argument, all results, the roadmap to a general model, and limitations.

## Headline results (CPU prototype, minutes of training per model)

**Addition: trained only on numbers with ≤ 10 digits**

| digits per number | Tessera (52K params) | transformer encoder (807K) | autoregressive transformer, LLM recipe (796K) |
|---|---|---|---|
| 10 (training range) | 100% | 100% | 100% |
| 20 | 100% | 9.7% | 0% |
| 100 | 100% | 0% | 0% |
| 1,000 | 99.0% | 0% | — |
| 10,000 | 93.3% | — | — |
| worst case `999…9 + 1` | **100% at 10,000 digits** | 0% at 100 digits | 0% even at 10 digits |

Tessera's answers come with an exact **termination certificate**: 100% of them up to
2,000 digits, and 98.3% at 5,000 and 10,000. Ripple scheduling recomputes each digit's cell
only ~4 times, so a 10,000-digit sum costs ~3.6·10⁹ FLOPs. The worst case `999…9 + 1` makes
Tessera think for 10,004 steps; random numbers of the same length settle in tens of steps.
A continuous-state twin of the same network (Tessera-C) reaches similar accuracy, as the
caveats below note.

![Addition accuracy vs. number length](results/figures/addition_accuracy.png)

![Where the thinking happens](results/figures/addition_ripples.png)

**Programs whose statements reference each other by name: trained on ≤ 16 statements (≤ 15-hop chains)**

| | 16 statements | 256 | 1,024 | 4,096 |
|---|---|---|---|---|
| Tessera, exact name lookup: mixed programs | 100% | 100% | 97% | 95% |
| Tessera, exact name lookup: one +/− chain (hops = statements − 1) | 100% | 98.5% | **91%** | 75% |
| Tessera, learned name matching: mixed programs | 100% | 77.5% | 1.5% | — |
| set transformer (1.2M): mixed programs | 73% | 0% | 0% | — |

Trained on chains of at most 15 hops, Tessera follows chains of 1,023 hops. The limit at
large sizes is *name matching*, not reasoning: with exact names, the same rule stays at
91–100% up to 1,024 statements.

![Programs: accuracy per hop and long chains](results/figures/programs.png)

**Mazes: mark the start→goal path, trained on ≤ 13×13 grids**

| grid | 13×13 (training max) | 17×17 | 25×25 | 33×33 | 49×49 | 65×65 |
|---|---|---|---|---|---|---|
| Tessera (42K params) | 100% | 100% | 100% | 100% | 100% | **100%** |
| fixed-depth CNN, 20 layers (416K) | 93% | 19% | 0% | 0% | 0% | 0% |

Every maze up to 65×65, 25× the training area, is solved exactly. Settling time tracks the
classical dead-end-filling algorithm, which the rule appears to have rediscovered. At 65×65,
ripple scheduling does 13× fewer cell updates than updating every cell.

![Settling a maze](results/figures/maze_settling.png)

**What the experiments do *not* show** (details in [§8.5](docs/TESSERA.md#85-what-the-experiments-establish-and-what-they-do-not)):

- **Not yet a language model.** Tessera is not yet a replacement for LLMs on open-ended
  text.
- **Discreteness doesn't buy accuracy.** A continuous-state twin of the same network
  extrapolates just as well. Discreteness buys *certified halting* and *exact*
  event-driven compute.
- **Certificates prove termination, not correctness.** Rare errors, about one missed
  carry per 10⁵–10⁶ digits, are certified too.

## Repository

```
tessera/
  core.py                  the model: discrete state (optional write gate), topologies
                           (line / grid / pointer), dense and ripple settling, exact global
                           and region-wise cycle detection, certification, training loss
  tasks.py                 generators: addition, mazes, programs with references
  baselines.py             transformer (RoPE; encoder or causal decoder with KV cache), CNN
experiments/
  exp_addition.py          addition: Tessera-D/-C, transformers, rule extraction, long runs
  exp_addition_ablation.py three discrete recipes compared
  exp_programs.py          programs: Tessera-D/-C, set transformer
  exp_programs_oracle.py   programs with exact name lookup; +/- chains up to 4,095 hops
  exp_maze.py              mazes: Tessera-D/-C, fixed-depth CNN
  make_figures.py          figures -> results/figures/
  make_report.py           tables  -> results/RESULTS.md
results/                   JSON results, logs, figures, RESULTS.md
checkpoints/               trained Tessera weights (transformer weights are not committed)
docs/TESSERA.md            the design document
```

## Reproduce

CPU only (4 cores). Each model trains in 10–40 minutes.

```bash
pip install torch numpy matplotlib
python -m experiments.exp_addition            # Tessera-D (selected recipe), Tessera-C, transformers
python -m experiments.exp_addition --only tessera --write_w 0.05 --const_write --tag _v1  # write-cost recipe
python -m experiments.exp_addition --only tessera --write_w 0 --const_write --deep_sup \
       --harden --no_gate --tag _v5                                                        # no-gate recipe
python -m experiments.exp_addition_ablation   # compares the three recipes
python -m experiments.exp_programs            # Tessera-D, Tessera-C, set transformer
python -m experiments.exp_programs_oracle     # exact name lookup, +/- chains
python -m experiments.exp_maze                # Tessera-D, Tessera-C, CNN
python -m experiments.make_figures && python -m experiments.make_report
```

Model selection never looks at the large test sizes. For addition, the three discrete recipes
were compared on their per-cell error rate over 20,000 *in-distribution* problems.

## Status, honestly

This is a **new architecture with a working core**, validated on algorithmic reasoning
tasks where LLMs are known to be weak. It is **not yet a language model**. Whether
"masked settling" can match autoregressive pretraining on open text is the central open
question. [`docs/TESSERA.md` §10–11](docs/TESSERA.md#10-from-proof-of-concept-to-a-general-model)
lays out the staged plan, the predictions that would falsify the approach, and the known
limitations.
