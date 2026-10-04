"""Experiment 3b: separate the two error sources of the program task.

The trained model resolves names with a learned bilinear match (the "addresser"); its link
accuracy decays slowly with the number of statements. Here the SAME trained rule settles
on exact links (what a hash-based symbolic lookup of a discrete name would give), which
isolates the reasoning core.

Usage: python -m experiments.exp_programs_oracle
"""
from __future__ import annotations

import argparse

import torch

from experiments.common import CKPT, load_json, save_json
from experiments.exp_programs import DISTS, ProgramTessera
from tessera.core import Pointer, certified_answer, settle_reactive
from tessera.tasks import ADD, SUB, program_batch

# every hop carries information (no absorbing "x 0"): effective depth = nominal depth
EXTRA = {"chain_addsub": dict(p_chain=1.0, p_const=0.0, ops=(ADD, SUB))}


@torch.no_grad()
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--threads", type=int, default=4)
    args = ap.parse_args()
    torch.set_num_threads(args.threads)
    m = ProgramTessera(True)
    m.load_state_dict(torch.load(f"{CKPT}/programs_tessera.pt"))
    m.eval()
    out = {"exact_links": {}, "learned_links": {}}
    for links in ("exact_links", "learned_links"):
        for dist, cfg in {**DISTS, **EXTRA}.items():
            if links == "learned_links" and dist in DISTS:
                continue                                       # already in the main results
            out[links][dist] = {}
            for n, samples in ((16, 200), (64, 200), (256, 200), (1024, 100), (4096, 20)):
                torch.manual_seed(n)
                accs, cert, steps, upd, eff = [], [], [], [], []
                left = samples
                while left > 0:
                    B = min(left, max(1, 40_000 // n))
                    left -= B
                    b = program_batch(B, n, **cfg)
                    if links == "exact_links":
                        topo = Pointer(b["ptr"])               # exact symbolic name lookup
                    else:
                        topo, _ = m.topology(b, hard=True)     # the trained learned matcher
                    e = m.embed(b["x"])
                    r = settle_reactive(m, e, topo, 2 * n + 50)
                    pred, c = certified_answer(m, e, topo, r)
                    accs.append((pred == b["y"]).all(-1).float())
                    cert.append(c.float())
                    steps.append(r.steps.float())
                    upd.append(r.updates.float() / n)
                    eff.append(b["eff_depth"].max(-1).values.float())
                out[links][dist][n] = dict(acc=torch.cat(accs).mean().item(),
                                           certified=torch.cat(cert).mean().item(),
                                           steps_mean=torch.cat(steps).mean().item(),
                                           eff_depth_mean=torch.cat(eff).mean().item(),
                                           updates_per_cell=torch.cat(upd).mean().item())
                print(links, dist, n, out[links][dist][n], flush=True)
    r = load_json("programs_tessera.json")
    r.update(out)
    save_json("programs_tessera.json", r)


if __name__ == "__main__":
    main()
