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
- **It knows exactly when it is done.** The state is discrete, so an exact fixed point (or
  an exact cycle on which the answer is constant) *certifies* that more thinking cannot
  change the answer.
- **Knowledge stays out of the rule.** It belongs in a sparse, editable memory (proposed),
  so the reasoning core can stay tiny.

📄 **Full design document: [`docs/TESSERA.md`](docs/TESSERA.md)** covers why LLMs are
structurally inefficient, the architecture, training, the cost model, the generalization
argument, all results, the roadmap to a general model, and limitations.

<!-- HEADLINE -->

## Repository

```
tessera/
  core.py          the model: discrete gated state, topologies (line / grid / pointer),
                   dense and ripple settling, exact cycle detection, certification, training loss
  tasks.py         problem generators: addition, mazes, programs with references
  baselines.py     transformer (RoPE; encoder or causal decoder with KV cache), fixed-depth CNN
experiments/
  exp_addition.py  Experiment 1 (+ ablations, rule extraction, overthinking test)
  exp_maze.py      Experiment 2
  exp_programs.py  Experiment 3
  make_figures.py  figures -> results/figures/
  make_report.py   tables  -> results/RESULTS.md
results/           JSON results, logs, figures, RESULTS.md
docs/TESSERA.md    the design document
```

## Reproduce

CPU only. Each model trains in minutes on 4 cores.

```bash
pip install torch numpy matplotlib
python -m experiments.exp_addition          # ~1 h including all baselines
python -m experiments.exp_maze              # ~1 h
python -m experiments.exp_programs          # ~40 min
python -m experiments.make_figures && python -m experiments.make_report
```

## Status, honestly

This is a **new architecture with a working core**, validated on algorithmic reasoning
tasks where LLMs are known to be weak. It is **not yet a language model**. Whether
"masked settling" can match autoregressive pretraining on open text is the central open
question. [`docs/TESSERA.md` §9–10](docs/TESSERA.md#9-from-proof-of-concept-to-a-general-model)
lays out the staged plan, the predictions that would falsify the approach, and the known
limitations.
