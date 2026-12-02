"""
Tree edit distance between robot bodies, for finding near-identical morphologies.

A body is the tree of its genome's nodes and edges; ties and GRN values are
ignored, so equal bodies from different genomes compare as equal. Children are
ordered by face, and a node's label is its (type, rotation, face it hangs on).
Zhang-Shasha edit distance counts node insertions, deletions and relabellings
(cost 1 each).

A turned or mirrored copy is the same robot: the distance is the minimum over
the eight placements of each body in turn (the four quarter turns of the core's
in-plane faces, each with and without the left-right mirror image of the whole
body, symmetry.mirror_face and mirror_rotation). gait.cycle_distance is
minimised over yaw and mirroring in the same way. Children are ordered by face,
so turning both bodies is not exactly an isometry: searching both directions
makes the distance symmetric, and the triangle inequality holds approximately.

lower_bound is a cheap bound from the size and the module-type counts: one edit
changes the size by at most one and the type-count L1 distance by at most two.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from functools import cached_property

from ariel.ec.genotypes.tree.symmetry import MirrorAxis, mirror_face, mirror_rotation

AXIS = MirrorAxis.Y_ZERO
FACES = ("FRONT", "BACK", "RIGHT", "LEFT", "TOP", "BOTTOM")
TYPES = ("CORE", "BRICK", "HINGE", "NONE")
ROTATIONS = ("DEG_0", "DEG_45", "DEG_90", "DEG_135", "DEG_180", "DEG_225", "DEG_270", "DEG_315", "DEG_NEG_45", "DEG_NEG_90")
QUARTER_TURN = {"FRONT": "LEFT", "LEFT": "BACK", "BACK": "RIGHT", "RIGHT": "FRONT"}
ROOT_FACE = len(FACES)      # the core hangs on no face


@dataclass(frozen=True)
class Tree:
    """A placement of a body in postorder, as Zhang-Shasha uses it."""

    labels: tuple[int, ...]
    leftmost: tuple[int, ...]   # postorder index of each node's leftmost leaf
    keyroots: tuple[int, ...]

    @cached_property
    def key(self) -> tuple:
        return (self.labels, self.leftmost)


def _label(node_type: str, rotation: str, face: int) -> int:
    return TYPES.index(node_type) * 1000 + ROTATIONS.index(rotation) * 10 + face


def _children(genome: dict) -> dict[int, list[tuple[str, int]]]:
    out: dict[int, list[tuple[str, int]]] = {}
    for e in genome["edges"]:
        out.setdefault(int(e["parent"]), []).append((e["face"], int(e["child"])))
    return out


def _root(genome: dict) -> int:
    children = {int(e["child"]) for e in genome["edges"]}
    return next(int(k) for k in genome["nodes"] if int(k) not in children)


def _placement(genome: dict, turns: int, mirrored: bool) -> Tree:
    children, nodes = _children(genome), genome["nodes"]

    def face_of(face: str, at_core: bool) -> str:
        if at_core:
            for _ in range(turns):
                face = QUARTER_TURN.get(face, face)
        return mirror_face(face, AXIS, is_outer=at_core) if mirrored else face

    labels: list[int] = []
    leftmost: list[int] = []

    def visit(node: int, face: int, is_root: bool) -> int:
        """Append the subtree in postorder; returns its leftmost leaf's index."""
        kids = sorted(((FACES.index(face_of(f, is_root)), c) for f, c in children.get(node, [])))
        first = -1
        for f, c in kids:
            left = visit(c, f, False)
            if first < 0:
                first = left
        rotation = nodes[str(node)]["rotation"]
        labels.append(_label(nodes[str(node)]["type"], mirror_rotation(rotation) if mirrored else rotation, face))
        here = len(labels) - 1
        leftmost.append(first if first >= 0 else here)
        return leftmost[-1]

    visit(_root(genome), ROOT_FACE, True)
    last = {}
    for i, left in enumerate(leftmost):
        last[left] = i
    return Tree(tuple(labels), tuple(leftmost), tuple(sorted(last.values())))


def placements(genome: dict) -> tuple[Tree, ...]:
    """The eight placements of a body."""
    return tuple(_placement(genome, t, m) for t in range(4) for m in (False, True))


def canonical(trees: tuple[Tree, ...]) -> str:
    """A string equal for bodies that are the same up to turning and mirroring."""
    return json.dumps(min(t.key for t in trees))


def type_counts(genome: dict) -> tuple[int, ...]:
    counts = [0] * len(TYPES)
    for node in genome["nodes"].values():
        counts[TYPES.index(node["type"])] += 1
    return tuple(counts)


def lower_bound(a: tuple[int, ...], b: tuple[int, ...]) -> int:
    """A bound on the edit distance from two bodies' type_counts."""
    size = abs(sum(a) - sum(b))
    l1 = sum(abs(x - y) for x, y in zip(a, b))
    return max(size, (l1 + 1) // 2)


def edit_distance(a: Tree, b: Tree) -> int:
    """Zhang-Shasha tree edit distance with unit costs."""
    la, lb = a.labels, b.labels
    ma, mb = a.leftmost, b.leftmost
    tree = [[0] * len(lb) for _ in la]
    for i in a.keyroots:
        for j in b.keyroots:
            ai, bj = ma[i], mb[j]
            rows, cols = i - ai + 2, j - bj + 2
            forest = [[0] * cols for _ in range(rows)]
            for x in range(1, rows):
                forest[x][0] = x
            for y in range(1, cols):
                forest[0][y] = y
            for x in range(1, rows):
                node_a = ai + x - 1
                row, prev = forest[x], forest[x - 1]
                for y in range(1, cols):
                    node_b = bj + y - 1
                    if ma[node_a] == ai and mb[node_b] == bj:
                        d = min(prev[y] + 1, row[y - 1] + 1, prev[y - 1] + (la[node_a] != lb[node_b]))
                        tree[node_a][node_b] = d
                    else:
                        before_a, before_b = ma[node_a] - ai, mb[node_b] - bj
                        d = min(prev[y] + 1, row[y - 1] + 1, forest[before_a][before_b] + tree[node_a][node_b])
                    row[y] = d
    return tree[-1][-1]


def self_mirror_distance(trees: tuple[Tree, ...]) -> int:
    """Edits that make a body mirror-symmetric: the least edit distance between a placement
    and its left-right mirror image, over the four turns (so over the mirror planes
    through the core that follow its faces). 0 for a mirror-symmetric body."""
    return min(edit_distance(trees[2 * t], trees[2 * t + 1]) for t in range(4))


def body_distance(a: tuple[Tree, ...], b: tuple[Tree, ...]) -> int:
    """Edit distance between two bodies up to turning and mirroring."""
    return min(min(edit_distance(a[0], t) for t in b), min(edit_distance(b[0], t) for t in a))
