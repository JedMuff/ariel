"""Genetic operators for tree genomes.

Simple, conservative operators that preserve core node and face constraints.
"""
from __future__ import annotations

import copy
import random
from typing import TYPE_CHECKING, Any, Callable

import networkx as nx

from ariel.body_phenotypes.robogen_lite.config import (
    ALLOWED_FACES,
    ALLOWED_ROTATIONS,
    ModuleType,
    IDX_OF_CORE,
)

from .tree_genome import TreeGenome
from .validation import validate_genome_dict

if TYPE_CHECKING:
    from .symmetry import MirrorAxis


def _fix_terminal_hinges(genome: TreeGenome) -> None:
    """Convert any leaf HINGE node into a BRICK.

    A hinge with no child can rest directly on the ground and exploit
    contact-driven propulsion instead of using its joint. Hinge chains
    (hinge -> hinge -> ... -> brick) are unaffected since only leaf nodes
    are considered.
    """
    parents_with_children = {e["parent"] for e in genome.edges}
    for nid, data in genome.nodes.items():
        if nid == IDX_OF_CORE:
            continue
        if data["type"] == "HINGE" and nid not in parents_with_children:
            data["type"] = "BRICK"


def add_node(genome: TreeGenome, parent: int, face: str, node_id: int, mtype: str, rotation: str) -> None:
    # add node and edge if allowed; caller should ensure face is free
    genome.nodes[node_id] = {"type": mtype, "rotation": rotation}
    genome.edges.append({"parent": parent, "child": node_id, "face": face})


def remove_subtree(genome: TreeGenome, node_id: int) -> None:
    # remove node and all descendants
    g = genome.to_networkx()
    if node_id not in g:
        return
    descendants = list(nx.descendants(g, node_id))
    descendants.append(node_id)
    for d in descendants:
        genome.nodes.pop(d, None)
    genome.edges = [e for e in genome.edges if e["child"] not in descendants and e["parent"] not in descendants]


def get_top_ancestor(genome: TreeGenome, node_id: int) -> int:
    """Return the highest ancestor of ``node_id`` (stop at core or no parent).

    This walks predecessors in the directed graph until reaching a node whose
    parent is the core (IDX_OF_CORE) or there is no parent. Useful for
    selecting a subtree root that contains a full branch rather than a leaf.
    """
    g = genome.to_networkx()
    current = node_id
    # climb while there is a single parent that is not the core
    while True:
        preds = list(g.predecessors(current))
        if not preds:
            break
        parent = preds[0]
        # stop if parent is core 
        if parent == IDX_OF_CORE:
            break
        current = parent
    return current


def subtree_swap(a: TreeGenome, b: TreeGenome, a_node: int, b_node: int) -> None:
    """Swap subtrees rooted at *a_node* and *b_node* between two genomes.

    The subtrees are detached from their original parents and then inserted into
    the opposite genome.  To avoid identifier collisions we remap all node IDs
    in each subtree before reinsertion.  Only internal edges (both parent and
    child in the subtree) are carried across; any external connections are
    discarded.  After the exchange the two genomes are pruned and validated.
    """
    def extract_subtree(genome: TreeGenome, root: int):
        g = genome.to_networkx()
        subnodes = set([root] + list(nx.descendants(g, root)))
        internal_edges = [e for e in genome.edges if e["parent"] in subnodes and e["child"] in subnodes]
        nodes = {n: genome.nodes[n] for n in subnodes}
        return nodes, internal_edges

    def reassign_ids(
        nodes: dict[int, dict[str, str]],
        edges: list[dict[str, Any]],
        existing_ids: set[int],
    ) -> tuple[dict[int, dict[str, str]], list[dict[str, Any]], dict[int, int]]:
        """Return copies of *nodes* and *edges* with fresh identifiers.

        IDs are remapped to the smallest integers greater than any value in
        *existing_ids*.  A mapping dict is also returned but only callers that
        need to translate external references will use it.
        """
        if not nodes:
            return {}, [], {}
        mapping: dict[int, int] = {}
        next_id = max(existing_ids, default=-1) + 1
        for old in sorted(nodes):
            mapping[old] = next_id
            next_id += 1
        new_nodes = {mapping[old]: copy.deepcopy(attr) for old, attr in nodes.items()}
        new_edges: list[dict[str, Any]] = []
        for e in edges:
            # preserve any additional keys (face/rotation/etc.)
            edge_copy = {k: copy.deepcopy(v) for k, v in e.items()}
            edge_copy["parent"] = mapping[e["parent"]]
            edge_copy["child"] = mapping[e["child"]]
            new_edges.append(edge_copy)
        return new_nodes, new_edges, mapping

    a_nodes, a_edges = extract_subtree(a, a_node)
    b_nodes, b_edges = extract_subtree(b, b_node)

    # remove the chosen branches from their parents
    remove_subtree(a, a_node)
    remove_subtree(b, b_node)

    # determine occupied ids after removal
    a_existing = set(a.nodes.keys())
    b_existing = set(b.nodes.keys())

    # reassign identifiers before inserting into the other genome
    b_nodes_new, b_edges_new, _ = reassign_ids(b_nodes, b_edges, a_existing)
    a_nodes_new, a_edges_new, _ = reassign_ids(a_nodes, a_edges, b_existing)

    a.nodes.update(b_nodes_new)
    a.edges.extend(b_edges_new)
    b.nodes.update(a_nodes_new)
    b.edges.extend(a_edges_new)

    # clean up any now-invalid connections and perform final checks
    _prune_invalid_edges(a)
    _prune_invalid_edges(b)
    _fix_terminal_hinges(a)
    _fix_terminal_hinges(b)
    # Note: Validation moved to calling code to allow for temporary invalid states during crossover


# ---------------------------------------------------------------------------
# Additional general operators
# ---------------------------------------------------------------------------

def crossover_subtree(a: TreeGenome, b: TreeGenome) -> tuple[TreeGenome, TreeGenome]:
    """Perform standard GP subtree crossover on tree genomes.

    Two offspring are produced by exchanging randomly chosen subtrees from each parent.
    Unlike one-point crossover on linear genomes, this selects any node (including leaves)
    and swaps the entire subtree rooted at that node. Returns a pair ``(child1, child2)``.
    Parents are left unmodified.
    """
    child1 = copy.deepcopy(a)
    child2 = copy.deepcopy(b)

    def pick_noncore(gen: TreeGenome) -> int | None:
        candidates = [nid for nid in gen.nodes if nid != IDX_OF_CORE]
        return random.choice(candidates) if candidates else None

    n1 = pick_noncore(child1)
    n2 = pick_noncore(child2)
    if n1 is None or n2 is None:
        return child1, child2

    # Standard GP: swap subtrees directly at selected nodes (no ancestor expansion)
    subtree_swap(child1, child2, n1, n2)
    # Validate after crossover
    
    try:
        validate_genome_dict(child1.to_dict())
        validate_genome_dict(child2.to_dict())
    except ValueError:
        # If validation fails, return copies of parents
        return copy.deepcopy(a), copy.deepcopy(b)
    return child1, child2


def subtree_swap_attached(a: TreeGenome, b: TreeGenome, a_node: int, b_node: int) -> None:
    """`subtree_swap` that attaches each inserted subtree where the removed one hung.

    `subtree_swap` carries only a subtree's internal edges across and never
    adds the edge from the old parent to the new subtree root, so the result
    is disconnected, fails validation, and `crossover_subtree` returns copies
    of the parents: it never recombines. Kept unchanged for reproducibility;
    this is the working swap (`crossover_subtree_attached`).
    """
    def attachment(genome: TreeGenome, node: int) -> tuple[int, str]:
        e = next(e for e in genome.edges if e["child"] == node)
        return e["parent"], e["face"]

    def extract(genome: TreeGenome, root: int):
        g = genome.to_networkx()
        subnodes = {root, *nx.descendants(g, root)}
        edges = [copy.deepcopy(e) for e in genome.edges if e["parent"] in subnodes and e["child"] in subnodes]
        return {n: copy.deepcopy(genome.nodes[n]) for n in subnodes}, edges

    def graft(genome: TreeGenome, nodes: dict, edges: list, root: int, parent: int, face: str) -> None:
        next_id = max(genome.nodes, default=-1) + 1
        mapping = {old: next_id + k for k, old in enumerate(sorted(nodes))}
        genome.nodes.update({mapping[n]: attr for n, attr in nodes.items()})
        genome.edges.extend({**e, "parent": mapping[e["parent"]], "child": mapping[e["child"]]} for e in edges)
        genome.edges.append({"parent": parent, "child": mapping[root], "face": face})

    a_at, b_at = attachment(a, a_node), attachment(b, b_node)
    a_sub, b_sub = extract(a, a_node), extract(b, b_node)
    remove_subtree(a, a_node)
    remove_subtree(b, b_node)
    graft(a, *b_sub, b_node, *a_at)
    graft(b, *a_sub, a_node, *b_at)
    for g in (a, b):
        _prune_invalid_edges(g)
        _fix_terminal_hinges(g)


def crossover_subtree_attached(a: TreeGenome, b: TreeGenome) -> tuple[TreeGenome, TreeGenome]:
    """`crossover_subtree` with the working swap (`subtree_swap_attached`):
    a random non-core subtree of each parent changes places. Parents are left
    unmodified; copies of them if a child fails validation."""
    child1, child2 = copy.deepcopy(a), copy.deepcopy(b)
    n1 = [n for n in child1.nodes if n != IDX_OF_CORE]
    n2 = [n for n in child2.nodes if n != IDX_OF_CORE]
    if not n1 or not n2:
        return child1, child2
    subtree_swap_attached(child1, child2, random.choice(n1), random.choice(n2))
    try:
        validate_genome_dict(child1.to_dict())
        validate_genome_dict(child2.to_dict())
    except ValueError:
        return copy.deepcopy(a), copy.deepcopy(b)
    return child1, child2


def crossover_subtree_symmetric(
    a: TreeGenome, b: TreeGenome, axis: MirrorAxis
) -> tuple[TreeGenome, TreeGenome]:
    """Like `crossover_subtree`, but guarantees both children stay symmetric.

    Runs the ordinary (potentially symmetry-breaking) subtree crossover, then
    re-symmetrizes each child about ``axis``. Reuses `crossover_subtree`
    unchanged, so parents are expected to already be symmetric about the same
    axis (as produced by `random_tree_symmetric`/this function/
    `mutate_morph_symmetric`).
    """
    from .symmetry import symmetrize_genome

    child1, child2 = crossover_subtree(a, b)
    return symmetrize_genome(child1, axis), symmetrize_genome(child2, axis)


def mutate_replace_node(genome: TreeGenome) -> None:
    """Point mutation: replace a randomly selected non-core node.

    The node's type and rotation are chosen uniformly at random from the
    allowed options (excluding CORE/NONE).  Any children attached to faces not
    permitted by the new type are deleted along with their subtrees.  The
    genome is validated at the end; invalid mutations are simply no-ops.
    """
    # transactional backup: restore if mutation cannot be validated
    old_nodes = copy.deepcopy(genome.nodes)
    old_edges = copy.deepcopy(genome.edges)

    candidates = [nid for nid in genome.nodes if nid != IDX_OF_CORE]
    if not candidates:
        return

    nid = random.choice(candidates)
    old_type = genome.nodes[nid]["type"]

    # choose a new type different from current; exclude CORE/NONE
    types = [t for t in ModuleType if t not in (ModuleType.CORE, ModuleType.NONE)]
    types = [t for t in types if t.name != old_type]
    if not types:
        return
    new_type = random.choice(types).name

    # choose a rotation allowed for the new type
    rotations = [r.name for r in ALLOWED_ROTATIONS[ModuleType[new_type]]]
    new_rot = random.choice(rotations) if rotations else genome.nodes[nid]["rotation"]

    genome.nodes[nid] = {"type": new_type, "rotation": new_rot}

    # drop any children on now-disallowed faces
    allowed = [f.name for f in ALLOWED_FACES[ModuleType[new_type]]]
    for e in list(genome.edges):
        if e["parent"] == nid and e["face"] not in allowed:
            remove_subtree(genome, e["child"])

    # validate
    try:
        _prune_invalid_edges(genome)
        _fix_terminal_hinges(genome)
        validate_genome_dict(genome.to_dict())
    except ValueError:
        genome.nodes = old_nodes
        genome.edges = old_edges


def mutate_subtree_replacement(genome: TreeGenome, max_modules: int = 10) -> None:
    """Standard GP subtree mutation: replace a random subtree with a newly generated one.

    Selects a random non-core node, removes its entire subtree, and replaces it
    with a new randomly generated subtree. This is the primary mutation operator
    in canonical GP (Koza, 1992).
    """
    def reassign_ids(
        nodes: dict[int, dict[str, str]],
        edges: list[dict[str, Any]],
        existing_ids: set[int],
    ) -> tuple[dict[int, dict[str, str]], list[dict[str, Any]], dict[int, int]]:
        """Return copies of *nodes* and *edges* with fresh identifiers."""
        if not nodes:
            return {}, [], {}
        mapping: dict[int, int] = {}
        next_id = max(existing_ids, default=-1) + 1
        for old in sorted(nodes):
            mapping[old] = next_id
            next_id += 1
        new_nodes = {mapping[old]: copy.deepcopy(attr) for old, attr in nodes.items()}
        new_edges: list[dict[str, Any]] = []
        for e in edges:
            edge_copy = {k: copy.deepcopy(v) for k, v in e.items()}
            edge_copy["parent"] = mapping[e["parent"]]
            edge_copy["child"] = mapping[e["child"]]
            new_edges.append(edge_copy)
        return new_nodes, new_edges, mapping

    # transactional backup: restore if mutation cannot be validated
    old_nodes = copy.deepcopy(genome.nodes)
    old_edges = copy.deepcopy(genome.edges)

    candidates = [nid for nid in genome.nodes if nid != IDX_OF_CORE]
    if not candidates:
        return

    # Select node to replace
    node_id = random.choice(candidates)

    # Find parent and face connection
    parent_id = None
    parent_face = None
    for e in genome.edges:
        if e["child"] == node_id:
            parent_id = e["parent"]
            parent_face = e["face"]
            break

    # Remove the old subtree
    remove_subtree(genome, node_id)

    # Generate new random subtree and attach it
    if parent_id is not None and parent_face is not None:
        # Create a small random subtree (1-3 nodes typically)
        subtree_size = random.randint(1, min(3, max_modules))
        new_subtree = random_tree(subtree_size)

        # The generated subtree has its own core. We graft a single branch under
        # the original parent/face to preserve tree connectivity.
        if IDX_OF_CORE in new_subtree.nodes:
            g_sub = new_subtree.to_networkx()
            core_children = [e["child"] for e in new_subtree.edges if e["parent"] == IDX_OF_CORE]

            if core_children:
                root_child = random.choice(core_children)
                branch_nodes = set([root_child] + list(nx.descendants(g_sub, root_child)))
                branch_node_dict = {n: copy.deepcopy(new_subtree.nodes[n]) for n in branch_nodes}
                branch_edges = [
                    copy.deepcopy(e)
                    for e in new_subtree.edges
                    if e["parent"] in branch_nodes and e["child"] in branch_nodes
                ]

                existing_ids = set(genome.nodes.keys())
                new_nodes, new_edges, mapping = reassign_ids(branch_node_dict, branch_edges, existing_ids)

                genome.nodes.update(new_nodes)
                genome.edges.extend(new_edges)
                genome.edges.append(
                    {
                        "parent": parent_id,
                        "child": mapping[root_child],
                        "face": parent_face,
                    }
                )

    # Clean up and validate
    _prune_invalid_edges(genome)
    _fix_terminal_hinges(genome)
    try:
        validate_genome_dict(genome.to_dict())
    except ValueError:
        genome.nodes = old_nodes
        genome.edges = old_edges


def mutate_shrink(genome: TreeGenome) -> None:
    """Shrink mutation: replace a node and its subtree with a single new leaf node.

    Selects a random non-core node, removes its entire subtree, and replaces it
    with a single new randomly chosen module type. This reduces tree size and
    is part of standard GP mutation operators.
    """
    # transactional backup: restore if mutation cannot be validated
    old_nodes = copy.deepcopy(genome.nodes)
    old_edges = copy.deepcopy(genome.edges)

    candidates = [nid for nid in genome.nodes if nid != IDX_OF_CORE]
    if not candidates:
        return

    node_id = random.choice(candidates)

    # Find parent connection
    parent_id = None
    parent_face = None
    for e in genome.edges:
        if e["child"] == node_id:
            parent_id = e["parent"]
            parent_face = e["face"]
            break

    if parent_id is None:
        return  # Shouldn't happen for valid trees

    # Remove the entire subtree
    remove_subtree(genome, node_id)

    # Replace with a single new node
    types = [t for t in ModuleType if t not in (ModuleType.CORE, ModuleType.NONE)]
    new_type = random.choice(types).name
    rotations = [r.name for r in ALLOWED_ROTATIONS[ModuleType[new_type]]]
    new_rot = random.choice(rotations) if rotations else "DEG_0"

    genome.nodes[node_id] = {"type": new_type, "rotation": new_rot}
    genome.edges.append({"parent": parent_id, "child": node_id, "face": parent_face})

    # Clean up and validate
    _prune_invalid_edges(genome)
    _fix_terminal_hinges(genome)
    try:
        validate_genome_dict(genome.to_dict())
    except ValueError:
        genome.nodes = old_nodes
        genome.edges = old_edges


def mutate_hoist(genome: TreeGenome) -> None:
    """Hoist mutation: replace a parent node with one of its children.

    Selects a random node that has children, then replaces it with one of its
    children, effectively "hoisting" the child up in the tree. This changes
    tree structure without changing size and is part of standard GP operators.
    """
    # transactional backup: restore if mutation cannot be validated
    old_nodes = copy.deepcopy(genome.nodes)
    old_edges = copy.deepcopy(genome.edges)

    # Find nodes that have children
    nodes_with_children = set()
    for e in genome.edges:
        nodes_with_children.add(e["parent"])

    candidates = [nid for nid in nodes_with_children if nid != IDX_OF_CORE]
    if not candidates:
        return

    parent_id = random.choice(candidates)

    # Get all children of this parent
    children = [e["child"] for e in genome.edges if e["parent"] == parent_id]
    if not children:
        return

    # Choose one child to hoist
    child_to_hoist = random.choice(children)

    # Find the parent's parent and face
    grandparent_id = None
    parent_face = None
    for e in genome.edges:
        if e["child"] == parent_id:
            grandparent_id = e["parent"]
            parent_face = e["face"]
            break

    if grandparent_id is None:
        return  # Can't hoist root

    # Remove the parent and all its other children (except the one being hoisted)
    for child in children:
        if child != child_to_hoist:
            remove_subtree(genome, child)

    # Remove the parent node and its edges
    if parent_id in genome.nodes:
        del genome.nodes[parent_id]
    genome.edges = [e for e in genome.edges if e["child"] != parent_id and e["parent"] != parent_id]

    # Connect the hoisted child directly to the grandparent
    genome.edges = [e for e in genome.edges if not (e["parent"] == grandparent_id and e["face"] == parent_face)]
    genome.edges.append({"parent": grandparent_id, "child": child_to_hoist, "face": parent_face})

    # Clean up and validate
    _prune_invalid_edges(genome)
    _fix_terminal_hinges(genome)
    try:
        validate_genome_dict(genome.to_dict())
    except ValueError:
        genome.nodes = old_nodes
        genome.edges = old_edges


def random_tree(max_modules: int, check_collisions: bool = True) -> TreeGenome:
    """Generate a random valid tree genome with up to ``max_modules`` nodes.

    Starts with only the core and iteratively adds a random module on a free
    face until the budget is exhausted or no free faces remain. With
    ``check_collisions``, a module that would overlap the body so far (FCL,
    see `collision.py`) is not added and its face is not tried again.
    """
    g = TreeGenome()
    g.nodes = {IDX_OF_CORE: {"type": "CORE", "rotation": "DEG_0"}}
    g.edges = []
    _grow_random(g, max_modules, check_collisions)
    _fix_terminal_hinges(g)
    return g


def _grow_random(
    g: TreeGenome,
    n_modules: int,
    check_collisions: bool,
    face_filter: Callable[[int, str], bool] | None = None,
) -> None:
    """Add up to ``n_modules`` random modules to ``g`` on free faces (those
    passing ``face_filter``, if given)."""
    from .collision import core_checker, try_place  # local import: avoid cycle

    checker = core_checker(g) if check_collisions else None
    blocked: set[tuple[int, str]] = set()  # faces where a module collided
    next_id = max(g.nodes) + 1
    added = 0
    while added < n_modules:
        # collect available (parent,face) positions
        free = []
        for pid, pdata in g.nodes.items():
            ptype = ModuleType[pdata["type"]]
            allowed_faces = [f.name for f in ALLOWED_FACES[ptype]]
            used = {e["face"] for e in g.edges if e["parent"] == pid}
            for face in allowed_faces:
                if face in used or (pid, face) in blocked:
                    continue
                if face_filter is None or face_filter(pid, face):
                    free.append((pid, face))
        if not free:
            break
        parent, face = random.choice(free)
        # choose random module type/rotation
        types = [t for t in ModuleType if t not in (ModuleType.CORE, ModuleType.NONE)]
        mtype = random.choice(types).name
        rotations = [r.name for r in ALLOWED_ROTATIONS[ModuleType[mtype]]]
        rot = random.choice(rotations) if rotations else "DEG_0"
        if checker is not None and not try_place(checker, next_id, parent, face, mtype, rot):
            blocked.add((parent, face))
            continue
        add_node(g, parent, face, next_id, mtype, rot)
        next_id += 1
        added += 1


def random_tree_symmetric(
    max_modules: int, axis: MirrorAxis, check_collisions: bool = True
) -> TreeGenome:
    """Generate a random tree genome that is bilaterally symmetric about ``axis``.

    Grows a tree exactly like `random_tree`, but only ever attaches new
    modules on the "canonical" side of a mirrored face pair (e.g. never RIGHT
    when growing under a LEFT-rooted arm for the y=0 axis) — midline faces
    and primary-side faces are grown freely. Since mirroring roughly doubles
    the non-midline part of the tree, growth is capped at half the budget so
    the final symmetric tree stays close to ``max_modules`` total nodes
    (matching what `random_tree(max_modules)` produces for non-symmetric
    genomes). Once growth stops, `symmetrize_genome` mirrors the canonical
    half onto the other side.

    With ``check_collisions``, the canonical half is grown with the same
    collision check as `random_tree`; after mirroring, any part that hits
    its mirror image across the plane is removed along with that image.
    """
    from .collision import prune_colliding_subtrees_symmetric
    from .symmetry import MirrorAxis, is_on_midline, is_primary_face, symmetrize_genome

    def branch_is_canonical(pid: int, face: str) -> bool:
        """Whether growing on ``face`` under node ``pid`` stays on the side
        that will be treated as the mirror source (i.e. not pruned/overwritten
        by symmetrize_genome)."""
        is_outer = pid == IDX_OF_CORE
        if is_on_midline(face, axis, is_outer=is_outer):
            return True
        return is_primary_face(face, axis, is_outer=is_outer)

    growth_budget = max(1, max_modules // 2)

    g = TreeGenome()
    g.nodes = {IDX_OF_CORE: {"type": "CORE", "rotation": "DEG_0"}}
    g.edges = []
    _grow_random(g, growth_budget, check_collisions, face_filter=branch_is_canonical)

    _fix_terminal_hinges(g)
    g = symmetrize_genome(g, axis)
    if check_collisions:
        prune_colliding_subtrees_symmetric(g, axis)
    return g


def get_tree_depth(genome: TreeGenome) -> int:
    """Calculate the maximum depth from core to any leaf node."""
    if not genome.nodes:
        return 0

    g = genome.to_networkx()
    if len(g) == 0:
        return 0

    max_depth = 0
    stack = [(IDX_OF_CORE, 0)]  # (node, depth)

    while stack:
        node, depth = stack.pop()
        max_depth = max(max_depth, depth)

        for child in g.successors(node):
            stack.append((child, depth + 1))

    return max_depth


def validate_tree_depth(genome: TreeGenome, max_depth: int) -> bool:
    """Check if tree depth is within the specified limit."""
    return get_tree_depth(genome) <= max_depth


def _prune_invalid_edges(genome: TreeGenome) -> None:
    """Remove any edges that violate face constraints or are duplicated.
    
    This is a safety check that filters out edges where the parent type does
    not allow the specified face, removes duplicate parent-face pairs, and
    drops any edges pointing at nonexistent nodes.  Child subtrees flagged for
    deletion are removed only after the scan to avoid modifying the edge list
    during iteration.
    """
    seen = set()  # (parent, face) tuples
    valid_edges: list[dict[str, Any]] = []
    to_prune: list[int] = []

    # iterate over a snapshot of edges to safely modify genome later
    for e in list(genome.edges):
        parent_id = e["parent"]
        child_id = e["child"]
        # drop edges whose parent or child no longer exist
        if parent_id not in genome.nodes or child_id not in genome.nodes:
            continue
        parent_type = ModuleType[genome.nodes[parent_id]["type"]]
        allowed = [f.name for f in ALLOWED_FACES[parent_type]]
        edge_key = (parent_id, e["face"])

        # Check 1: face must be allowed for parent type
        if e["face"] not in allowed:
            to_prune.append(child_id)
            continue

        # Check 2: face must not already be occupied (no duplicates)
        if edge_key in seen:
            to_prune.append(child_id)
            continue

        seen.add(edge_key)
        valid_edges.append(e)

    # remove any subtrees flagged for pruning
    for cid in set(to_prune):
        remove_subtree(genome, cid)

    # keep only edges that still reference existing nodes after subtree pruning
    genome.edges = [
        e for e in valid_edges if e["parent"] in genome.nodes and e["child"] in genome.nodes
    ]
