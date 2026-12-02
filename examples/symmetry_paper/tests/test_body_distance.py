"""Tree edit distance between bodies, up to turning and mirroring."""

import copy
import random

import numpy as np
import pytest

import body_distance as bd
import genomes
from ariel.ec.genotypes.tree.tree_genome import TreeGenome


def body(*edges):
    """edges: (parent, child, face, child type, child rotation)."""
    nodes = {"0": {"type": "CORE", "rotation": "DEG_0"}}
    out = []
    for parent, child, face, kind, rotation in edges:
        nodes[str(child)] = {"type": kind, "rotation": rotation}
        out.append({"parent": parent, "child": child, "face": face})
    return {"nodes": nodes, "edges": out}


LIMB = (
    (0, 1, "FRONT", "HINGE", "DEG_90"),
    (1, 2, "FRONT", "BRICK", "DEG_45"),
    (2, 3, "RIGHT", "HINGE", "DEG_0"),
    (0, 4, "LEFT", "BRICK", "DEG_0"),
)


def dist(a, b):
    return bd.body_distance(bd.placements(a), bd.placements(b))


def turned(genome):
    out = copy.deepcopy(genome)
    for e in out["edges"]:
        if e["parent"] == 0:
            e["face"] = bd.QUARTER_TURN.get(e["face"], e["face"])
    return out


def mirrored(genome):
    out = copy.deepcopy(genome)
    for e in out["edges"]:
        e["face"] = bd.mirror_face(e["face"], bd.AXIS, is_outer=e["parent"] == 0)
    for n in out["nodes"].values():
        n["rotation"] = bd.mirror_rotation(n["rotation"])
    return out


def test_identical_body_is_zero():
    assert dist(body(*LIMB), body(*LIMB)) == 0


def test_turned_and_mirrored_copies_are_the_same_robot():
    b = body(*LIMB)
    assert dist(b, turned(b)) == 0
    assert dist(b, turned(turned(b))) == 0
    assert dist(b, mirrored(b)) == 0
    assert dist(b, mirrored(turned(b))) == 0
    assert bd.canonical(bd.placements(b)) == bd.canonical(bd.placements(mirrored(turned(b))))


def test_one_edit_each():
    base = body(*LIMB)
    assert dist(base, body(*LIMB, (4, 5, "FRONT", "HINGE", "DEG_0"))) == 1           # leaf added
    assert dist(base, body(*LIMB[:3], (0, 4, "LEFT", "HINGE", "DEG_0"))) == 1        # relabelled
    middle = body((0, 1, "FRONT", "HINGE", "DEG_90"), (1, 9, "FRONT", "BRICK", "DEG_0"), (9, 2, "FRONT", "BRICK", "DEG_45"),
                  (2, 3, "RIGHT", "HINGE", "DEG_0"), (0, 4, "LEFT", "BRICK", "DEG_0"))
    assert dist(base, middle) == 1                                                   # inserted mid-limb


def test_different_size_counts_every_module():
    assert dist(body(*LIMB), body(LIMB[3])) == 3


def test_ties_are_ignored():
    b = body(*LIMB)
    assert dist(b, {**b, "ties": [[1, 3]]}) == 0


@pytest.fixture(scope="module")
def random_bodies():
    random.seed(0)
    np.random.seed(0)
    ops = genomes.genome_ops("tree")
    return [genomes.random_body(ops)[0] for _ in range(12)]


def test_symmetric_and_bound_on_random_bodies(random_bodies):
    trees = [bd.placements(g) for g in random_bodies]
    counts = [bd.type_counts(g) for g in random_bodies]
    n = len(trees)
    d = [[bd.body_distance(trees[i], trees[j]) for j in range(n)] for i in range(n)]
    for i in range(n):
        assert d[i][i] == 0
        for j in range(n):
            assert d[i][j] == d[j][i]
            assert bd.lower_bound(counts[i], counts[j]) <= d[i][j]
    assert len(TreeGenome.from_dict(random_bodies[0]).nodes) == sum(counts[0])
