"""CLRS-30 graph-algorithm data, generated with DeepMind's official sampler (dm-clrs 2.0.3).

The official CLRS-30 test split of an algorithm is defined as
    samplers.build_sampler(alg, num_samples=32, length=64, seed=3).next(None)
(clrs/_src/dataset.py), so we regenerate it from the official generator and seed instead of
downloading it (identical to what the library's dataset builder produces for this version;
the archived 2021 files may differ in details). We also
write the official validation set (n=16, seed 2; 256 samples, the first 32 of which are the
official 32), an extra out-of-distribution test at n=128 (seed 4, 32 samples), and a training
pool generated exactly like the official training script (clrs/examples/run.py, Ibarz et al.
2022): graphs of sizes 4, 7, 11, 13 and 16 whose edge probability p is drawn from
{0.1, ..., 0.9} (halved for articulation points, bridges and MST-Kruskal) (seed 1).

Only inputs, outputs and trajectory lengths are kept (we study the no-hint setting). The
trajectory length is what the CLRS-protocol baseline uses as its number of processor steps.

The sampler needs jax + numpy; tensorflow, chex and haiku are NOT needed: we stub the two
symbols the sampler touches. Install with
    pip install --no-deps --target <dir> dm-clrs==2.0.3 && pip install --target <dir> jax absl-py
and run   CLRS_PATH=<dir> python -m experiments.clrs_data [alg ...]
"""
from __future__ import annotations

import os
import sys
import time
import types

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(ROOT, "data_ext", "clrs")

ALGS = ["bfs", "bellman_ford", "dijkstra", "dag_shortest_paths", "mst_prim", "mst_kruskal",
        "topological_sort", "articulation_points", "bridges", "dfs", "strongly_connected_components"]
TRAIN_SIZES = (4, 7, 11, 13, 16)
TRAIN_PER_SIZE = 10_000
SPLITS = {  # name: (n, num_samples, seed)
    "val": (16, 256, 2),
    "test": (64, 32, 3),          # the official CLRS-30 test set
    "test128": (128, 32, 4),      # extra out-of-distribution size (not part of CLRS-30)
}


def import_clrs():
    for p in reversed(os.environ.get("CLRS_PATH", "").split(os.pathsep)):
        if p:
            sys.path.insert(0, p)
    tf = types.ModuleType("tensorflow")
    tf.Tensor = type("Tensor", (), {})
    chex = types.ModuleType("chex")
    chex.Array = np.ndarray
    chex.ArrayTree = object
    chex.__getattr__ = lambda name: (lambda *a, **k: None)   # chex.assert_* become no-ops
    sys.modules.setdefault("tensorflow", tf)
    sys.modules.setdefault("chex", chex)
    import importlib.util
    spec = importlib.util.find_spec("clrs")
    assert spec is not None, "dm-clrs not found: set CLRS_PATH"
    base = list(spec.submodule_search_locations)[0]
    for name, path in (("clrs", base), ("clrs._src", os.path.join(base, "_src"))):
        m = types.ModuleType(name)       # bypass clrs/__init__.py (it imports haiku / models)
        m.__path__ = [path]
        sys.modules[name] = m
    from clrs._src import samplers, specs
    return samplers, specs


def to_arrays(feedback):
    """Sampler feedback -> dict of compact numpy arrays."""
    out = {"lengths": feedback.features.lengths.astype(np.int16)}
    for dp in feedback.features.inputs:
        d = dp.data
        if dp.name == "s":
            out["s"] = d.argmax(-1).astype(np.int16)
        elif dp.name == "adj":
            out["adj"] = d.astype(np.uint8)
        else:
            out[dp.name] = d.astype(np.float32)
    for dp in feedback.outputs:
        d = dp.data
        if dp.type_ == "pointer":
            d = d.astype(np.int16)
        elif dp.type_ == "mask_one":
            d = d.argmax(-1).astype(np.int16)
        else:
            d = d.astype(np.float32)
        out["out_" + dp.name] = d
    return out


def train_p(alg):
    """Edge probabilities used for training graphs by clrs/examples/run.py."""
    p = tuple(0.1 + 0.1 * i for i in range(9))
    if alg in ("articulation_points", "bridges", "mst_kruskal"):
        p = tuple(x / 2 for x in p)
    return p


def sample(samplers, alg, n, num, seed, **kw):
    s, _ = samplers.build_sampler(alg, num_samples=num, length=n, seed=seed, **kw)
    return to_arrays(s.next(None))


def build(alg, samplers, train_only=False):
    os.makedirs(OUT, exist_ok=True)
    t = time.time()
    if not train_only:
        for split, (n, num, seed) in SPLITS.items():      # official distributions (default p)
            np.savez_compressed(os.path.join(OUT, f"{alg}_{split}.npz"), **sample(samplers, alg, n, num, seed))
    for i, n in enumerate(TRAIN_SIZES):
        np.savez_compressed(os.path.join(OUT, f"{alg}_train{n}.npz"),
                            **sample(samplers, alg, n, TRAIN_PER_SIZE, 1 + 1000 * i, p=train_p(alg)))
    print(f"{alg}: {time.time() - t:.0f}s", flush=True)


def load(alg, split):
    with np.load(os.path.join(OUT, f"{alg}_{split}.npz")) as z:
        return {k: z[k] for k in z.files}


if __name__ == "__main__":
    smp, _ = import_clrs()
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    for a in (args or ALGS):
        build(a, smp, train_only="--train_only" in sys.argv)
