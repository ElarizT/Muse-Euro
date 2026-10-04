"""Ablation over discrete recipes for addition (same architecture, same data, same eval).

  write-cost   : write gate + cost on opened gates (very sparse compute)
  gate         : write gate, no write cost
  final        : no gate, deep stability supervision, continuous->discrete curriculum

Usage: python -m experiments.exp_addition_ablation
"""
from __future__ import annotations

import torch

from experiments.common import CKPT, save_json
from experiments.exp_addition import make_tessera, run_tessera
from tessera.tasks import addition_adversarial, addition_batch

RECIPES = {
    "write-cost (gate + cost 0.05)": ("_v1", True),
    "gate, no write cost (selected)": ("", True),
    "no gate, curriculum + deep supervision": ("_v5", False),
}


@torch.no_grad()
def main():
    torch.set_num_threads(4)
    out = {}
    for name, (tag, gated) in RECIPES.items():
        m = make_tessera(True, gated=gated)
        try:
            m.load_state_dict(torch.load(f"{CKPT}/addition_tessera{tag}.pt"))
        except FileNotFoundError:
            continue
        m.eval()
        res = {}
        for n, samples in ((100, 500), (1000, 200), (5000, 40)):
            torch.manual_seed(1000 + n)
            accs, cert, fixed, upd = [], [], [], []
            left = samples
            while left > 0:
                B = min(left, max(1, 100_000 // (n + 1)))
                left -= B
                x, y = addition_batch(B, n, carry_heavy=0.0)
                pred, c, r = run_tessera(m, x, True, 2 * n + 50)
                accs.append((pred == y).all(-1).float())
                cert.append(c.float())
                fixed.append((r.period == 1).float())
                upd.append(r.updates.float() / (n + 1))
            res[n] = dict(acc=torch.cat(accs).mean().item(), certified=torch.cat(cert).mean().item(),
                          fixed_point=torch.cat(fixed).mean().item(),
                          updates_per_cell=torch.cat(upd).mean().item())
        x, y = addition_adversarial(2, 1000)
        pred, c, r = run_tessera(m, x, True, 2100)
        res["adversarial_1000"] = dict(acc=(pred == y).all(-1).float().mean().item(),
                                       certified=c.float().mean().item(),
                                       updates_per_cell=(r.updates.float() / 1001).mean().item())
        out[name] = res
        print(name, res, flush=True)
    save_json("addition_ablation.json", out)


if __name__ == "__main__":
    main()
