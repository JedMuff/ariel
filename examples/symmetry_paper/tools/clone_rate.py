"""
Clone rate of a genome's offspring from random parents: the share of children
whose body equals a parent's (tree edit distance 0 up to turning and mirroring,
as parent_child.py measures it), by operator.

  mutation   one random parent, ops.mutate (make_child without crossover)
  crossover  two random parents, ops.crossover then ops.mutate (as make_child)
  mutate     ops.mutate alone          xover  ops.crossover alone
Only valid children count (genomes.is_valid), as in make_child; invalid draws
are counted separately.

tree_symmetric_fixed:noredraw is the fixed operator without redraws (erased
midline rotations kept as no-ops).

Usage:  uv run python tools/clone_rate.py --genomes tree tree_symmetric tree_symmetric_fixed --n 2000 --workers 40
"""

from __future__ import annotations

import argparse
import random
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import body_distance as bd  # noqa: E402
import genomes  # noqa: E402

OPS = ("mutation", "crossover", "mutate", "xover")


def key(g: dict) -> str:
    return bd.canonical(bd.placements(g))


def one(args: tuple[str, int, int]) -> list[dict]:
    name, seed, n = args
    random.seed(seed)
    rng = np.random.default_rng(seed)
    ops = (genomes._symmetric_fixed_ops(genomes.PROTOCOL.max_modules, redraws=0)  # noqa: SLF001
           if name == "tree_symmetric_fixed:noredraw" else genomes.genome_ops(name))
    parents = [genomes.random_body(ops)[0] for _ in range(20)]
    keys = [key(p) for p in parents]
    rows = []
    for _ in range(n):
        for op in OPS:
            i, j = (int(k) for k in rng.choice(len(parents), size=2, replace=False))
            if op in ("mutation", "mutate"):
                child, refs = ops.mutate(parents[i], rng), [i]
            elif op == "crossover":
                child, refs = ops.mutate(ops.crossover(parents[i], parents[j]), rng), [i, j]
            else:
                child, refs = ops.crossover(parents[i], parents[j]), [i, j]
            valid = genomes.is_valid(child)
            rows.append({"genome": name, "op": op, "valid": valid, "clone": valid and key(child) in {keys[r] for r in refs},
                         "symmetry": genomes.bilateral_symmetry(child), "modules": genomes.module_count(child)})
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--genomes", nargs="+", default=["tree", "tree_symmetric", "tree_symmetric_fixed"])
    ap.add_argument("--n", type=int, default=2000, help="children per operator and genome")
    ap.add_argument("--workers", type=int, default=40)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    per = 50
    jobs = [(g, 1000 + s, per) for g in a.genomes for s in range(a.n // per)]
    with Pool(a.workers) as pool:
        df = pd.DataFrame([r for rows in pool.imap_unordered(one, jobs) for r in rows])
    if a.out:
        df.to_csv(a.out, index=False)
    v = df[df.valid]
    t = v.groupby(["genome", "op"]).clone.mean().unstack().reindex(columns=OPS) * 100
    t["valid %"] = df.groupby("genome").valid.mean() * 100
    print("clone % of valid children (random parents):")
    print(t.round(1).reindex(a.genomes).to_string())
    print("\nmin bilateral symmetry:", v.groupby("genome").symmetry.min().to_dict())
    print("max modules:", v.groupby("genome").modules.max().to_dict())


if __name__ == "__main__":
    main()
