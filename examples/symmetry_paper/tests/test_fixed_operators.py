"""The fixed-operator genomes (config.EXTRA_GENOME_TYPES).

tree_symmetric's symmetrisation erases about half of all changes (Appendix F),
and tree / tree_symmetric's crossover_subtree never recombines (subtree_swap
drops the attaching edge). tree_fixed and tree_symmetric_fixed fix these;
tree and tree_symmetric stay as they were.
"""

import random

import numpy as np
import pytest

import body_distance as bd
import genomes
from config import EXTRA_GENOME_TYPES, PROTOCOL
from ariel.ec.genotypes.tree.operators import (
    crossover_subtree,
    crossover_subtree_attached,
    get_tree_depth,
    random_tree,
)
from ariel.ec.genotypes.tree.symmetry import MirrorAxis, mirror_genome
from ariel.ec.genotypes.tree.tree_genome import TreeGenome
from ariel.ec.genotypes.tree.validation import validate_genome_dict

AXIS = MirrorAxis.Y_ZERO


def key(g: dict) -> str:
    return bd.canonical(bd.placements(g))


def clone_rate(name: str, op: str, n: int, seed: int = 0) -> float:
    """Share of valid children (from random parents) with a parent's body."""
    random.seed(seed)
    rng = np.random.default_rng(seed)
    ops = genomes.genome_ops(name)
    parents = [genomes.random_body(ops)[0] for _ in range(20)]
    keys = [key(p) for p in parents]
    clones = valid = 0
    while valid < n:
        i, j = (int(k) for k in rng.choice(len(parents), size=2, replace=False))
        if op == "mutation":
            child, refs = ops.mutate(parents[i], rng), (i,)
        else:
            child, refs = ops.mutate(ops.crossover(parents[i], parents[j]), rng), (i, j)
        if genomes.is_valid(child):
            valid += 1
            clones += key(child) in {keys[r] for r in refs}
    return clones / n


@pytest.mark.parametrize("op", ["mutation", "crossover"])
def test_symmetric_fixed_clone_rate_near_standard(op):
    """Old Symmetric: ~50% clones; fixed: about Standard's rate (~6%)."""
    n = 300
    old = clone_rate("tree_symmetric", op, n)
    fixed = clone_rate("tree_symmetric_fixed", op, n)
    std = clone_rate("tree_fixed", op, n)
    assert old > 0.35
    assert fixed < 0.15
    assert fixed < std + 0.07


@pytest.mark.parametrize("name", EXTRA_GENOME_TYPES)
def test_fixed_offspring_valid_and_within_limits(name):
    random.seed(2)
    rng = np.random.default_rng(2)
    ops = genomes.genome_ops(name)
    pop = [genomes.random_body(ops)[0] for _ in range(10)]
    for _ in range(6):
        kids = [genomes.make_child(ops, pop, rng) for _ in range(20)]
        for k in kids:
            g = k.genome
            assert genomes.is_valid(g)
            assert genomes.module_count(g) <= PROTOCOL.max_modules
            assert genomes.hinge_count(g) >= PROTOCOL.min_hinges
            assert get_tree_depth(TreeGenome.from_dict(g)) <= PROTOCOL.max_depth
            if name == "tree_symmetric_fixed":
                assert genomes.bilateral_symmetry(g) == 1.0
        pop = sorted(pop + [k.genome for k in kids], key=genomes.module_count)[-10:]


def test_symmetric_fixed_operators_keep_symmetry():
    random.seed(3)
    rng = np.random.default_rng(3)
    ops = genomes.genome_ops("tree_symmetric_fixed")
    pop = [genomes.random_body(ops)[0] for _ in range(10)]
    for _ in range(100):
        a, b = random.sample(pop, 2)
        for g in (ops.mutate(a, rng), ops.crossover(a, b)):
            validate_genome_dict(g)
            assert genomes.bilateral_symmetry(g) == 1.0


def test_random_bodies_unchanged():
    """The fixed genomes draw the same random bodies as their originals."""
    for old, new in (("tree", "tree_fixed"), ("tree_symmetric", "tree_symmetric_fixed")):
        random.seed(4)
        a = [genomes.genome_ops(old).random() for _ in range(5)]
        random.seed(4)
        b = [genomes.genome_ops(new).random() for _ in range(5)]
        assert a == b


def test_symmetric_body_is_its_own_mirror_image():
    random.seed(5)
    ops = genomes.genome_ops("tree_symmetric")
    for _ in range(10):
        g = TreeGenome.from_dict(ops.random())
        m = mirror_genome(g, AXIS)
        assert m.nodes.keys() == g.nodes.keys()
        assert key(m.to_dict()) == key(g.to_dict())
        assert mirror_genome(m, AXIS).to_dict() == g.to_dict()   # an involution


def test_old_crossover_never_recombines():
    """Documents the bug the fixed genomes avoid: crossover_subtree returns the parents."""
    random.seed(6)
    for _ in range(20):
        a, b = random_tree(10), random_tree(10)
        c1, c2 = crossover_subtree(a, b)
        assert (c1.to_dict(), c2.to_dict()) == (a.to_dict(), b.to_dict())


def test_attached_crossover_swaps_connected_subtrees():
    random.seed(7)
    changed = 0
    for _ in range(50):
        a, b = random_tree(10), random_tree(10)
        before = (a.to_dict(), b.to_dict())
        c1, c2 = crossover_subtree_attached(a, b)
        assert (a.to_dict(), b.to_dict()) == before                  # parents untouched
        validate_genome_dict(c1.to_dict())                           # single connected tree
        validate_genome_dict(c2.to_dict())
        assert len(c1.nodes) + len(c2.nodes) <= len(a.nodes) + len(b.nodes)  # terminal-hinge/face pruning only
        changed += key(c1.to_dict()) != key(a.to_dict())
    assert changed >= 40
