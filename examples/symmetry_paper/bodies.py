"""
Body measures, for the morphological space (summarise.py) and the gait
analyses (mechanics.py).

descriptors(genome)      from the genome alone: module, hinge and limb counts,
                         and the Miras et al. (2018) descriptors of
                         ariel.utils.morphological_descriptor (size, joints,
                         limbs, length of limbs, coverage), branching (in the
                         plane: the share of core and bricks with all their
                         in-plane faces used, core 4 and brick 3, as in Miras
                         et al.), and symmetry: this study's mirror share
                         (genomes.py). Two library measures are left out: its
                         symmetry accumulates the plane count inside the loop
                         over the third axis, so it can exceed 1 (1.78 on a GRN
                         body), and its branching asks a brick to fill all five
                         faces, top and bottom included, so it is 0 for almost
                         every body
mirror_asymmetry(genome) how far the body at spawn (hinges at 0) is from its own
                         mirror image about the best vertical plane through the
                         core: mean distance from each module part to the nearest
                         part of the same kind (core, stator, rotor, brick) in the
                         reflected body, over the body's RMS radius; 0 = mirror-
                         symmetric. Independent of the genome, so comparable
                         across all five
body_measures(genome)    from the body at rest after the 3 s settle (world
                         frame: forward -y, lateral x, up z): extent, height,
                         contacts, hinge axes and leg hinges (hinges whose
                         distal part touches the floor)

Moved from legacy/analyse_bodies.py and legacy/phase_shift.py.
"""

from __future__ import annotations

import math

import mujoco
import numpy as np
import pandas as pd

from ariel.ec.genotypes.tree.tree_genome import TreeGenome
from ariel.utils.morphological_descriptor import MorphologicalMeasures

import gait
import genomes
from config import PROTOCOL
from sim import build_world, robot_bodies

DIAG_MAX = 0.9  # a hinge axis is diagonal if no world component reaches this (45 deg rotations)
AXIS_CLASS = ("pitch", "roll", "yaw")  # dominant world axis of the hinge axis: x, y, z


def descriptors(genome: dict) -> dict:
    m = MorphologicalMeasures(TreeGenome.from_dict(genome).to_networkx())

    def safe(f):
        try:
            return float(f())
        except Exception:  # noqa: BLE001 -- some measures are undefined on tiny bodies
            return math.nan

    return {
        **genomes.describe(genome),
        "n_limbs": int(m.num_single_neighbour_modules),
        **{k: safe(lambda k=k: getattr(m, k)) for k in
           ("size", "joints", "limbs", "length_of_limbs", "coverage")},
        "branching": branching_2d(genome),
        # Miras et al. (2018) size; the package's own "size" above is modules / grid-box
        # volume. Coverage, proportion and symmetry from the real geometry: geometry().
        "size_rel": genomes.module_count(genome) / PROTOCOL.max_modules,
    }


SYM_TOL_M = 0.02   # a geom's mirror image must lie this close to a geom of the same size


def geometry(genome: dict) -> dict:
    """The geometric Miras et al. descriptors, adapted to 3D bodies and measured on the
    body as built (at spawn, joints at zero, in the core's frame). The package's grid
    (MorphologicalMeasures) places every child along fixed world directions, ignoring the
    parent's orientation, so its bounding box, coverage and symmetry do not match the real
    body. (Limbs, length of limbs, joints and branching are graph measures whose maxima
    follow the faces a module can attach to, core 4 and brick 3, so they need no change.)

      coverage_box    volume of the module geoms / volume of their 3D bounding box
      proportion      middle / longest side of the 3D bounding box
      height_ratio    vertical extent / longest horizontal side of the bounding box
      symmetry_miras  for the best vertical plane through the core (searched every
                      gait.MORPH_GRID_DEG degrees), the share of geoms off the plane whose
                      mirror image is a geom of the same size (within SYM_TOL_M)"""
    model, data = build_world(genome)
    mujoco.mj_forward(model, data)
    core = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "robot1_core")
    rot, origin = data.xmat[core].reshape(3, 3), data.xpos[core]
    gids = [g for g in range(model.ngeom) if model.body(int(model.geom_bodyid[g])).name.startswith("robot1_")
            and model.geom_type[g] == mujoco.mjtGeom.mjGEOM_BOX]
    centres = (data.geom_xpos[gids] - origin) @ rot
    half = model.geom_size[gids]
    corners = []
    signs = np.array([[sx, sy, sz] for sx in (-1, 1) for sy in (-1, 1) for sz in (-1, 1)])
    for k, g in enumerate(gids):
        local = data.geom_xmat[g].reshape(3, 3)
        corners.append(centres[k] + (signs * half[k]) @ (rot.T @ local).T)
    corners = np.vstack(corners)
    extent = np.ptp(corners, axis=0)
    volume = float((8 * half.prod(axis=1)).sum())
    sides = np.sort(extent)
    return {"coverage_box": min(1.0, volume / float(extent.prod())),
            "proportion": float(sides[1] / sides[2]),
            "height_ratio": float(extent[2] / max(extent[:2])),
            "symmetry_miras": plane_symmetry(centres, half)}


def plane_symmetry(centres: np.ndarray, half: np.ndarray) -> float:
    """Best share, over vertical planes through the origin, of the geoms off the plane
    whose mirror image lies within SYM_TOL_M of a geom of the same size."""
    sizes = np.sort(half, axis=1).round(4)
    same = np.all(sizes[:, None] == sizes[None], axis=-1)
    best = 0.0
    for deg in np.arange(0.0, 180.0, gait.MORPH_GRID_DEG):
        a = np.deg2rad(deg)
        n = np.array([np.cos(a), np.sin(a), 0.0])   # plane normal (horizontal)
        dist = centres @ n
        off = np.abs(dist) > SYM_TOL_M
        if not off.any():   # every part on the plane: mirror symmetric about it
            return 1.0
        mirrored = centres - 2 * dist[:, None] * n
        d = np.linalg.norm(centres[None] - mirrored[:, None], axis=-1)   # [i mirrored, j]
        hit = (np.where(same, d, np.inf) < SYM_TOL_M).any(axis=1)
        best = max(best, float(hit[off].mean()))
    return best


PLANAR_FACES = {"CORE": {"FRONT", "BACK", "LEFT", "RIGHT"}, "BRICK": {"FRONT", "LEFT", "RIGHT"}}


def branching_2d(genome: dict) -> float:
    """Share of the core and bricks whose in-plane faces are all used."""
    used: dict = {}
    for e in genome["edges"]:
        used.setdefault(str(e["parent"]), set()).add(e["face"])
    hubs = [(str(k), n["type"]) for k, n in genome["nodes"].items() if n["type"] in PLANAR_FACES]
    return sum(PLANAR_FACES[t] <= used.get(k, set()) for k, t in hubs) / len(hubs)


def mirror_asymmetry(genome: dict) -> float:
    """See the module docstring. The plane is searched on gait.MORPH_GRID_DEG steps
    over [-90, 90) degrees, with the same type-aware cost it reports."""
    model, data = build_world(genome)
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)
    core = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "robot1_core")
    rot = data.xmat[core].reshape(3, 3)
    parts = robot_bodies(model)
    pos = np.array([rot.T @ (data.xpos[b] - data.xpos[core]) for b in parts])
    kind = np.array([model.body(b).name.rsplit("-", 1)[-1] if b != core else "core" for b in parts])
    radius = float(np.sqrt((pos ** 2).sum(axis=1).mean()))
    if radius == 0:
        return 0.0
    same = kind[:, None] == kind[None, :]
    best = np.inf
    for deg in np.arange(-90.0, 90.0, gait.MORPH_GRID_DEG):
        a = np.deg2rad(deg)
        u = np.array([np.cos(a), np.sin(a)])
        refl = pos.copy()
        refl[:, :2] = 2 * (pos[:, :2] @ u)[:, None] * u - pos[:, :2]
        d = np.linalg.norm(pos[:, None] - refl[None], axis=-1)
        best = min(best, float(np.where(same, d, np.inf).min(axis=1).mean()))
    out = best / radius
    return 0.0 if out < 1e-9 else out  # float noise on exact mirrors


def subtree(model: mujoco.MjModel, root: int) -> set[int]:
    """Bodies of the kinematic subtree from root (MuJoCo orders parents first)."""
    out = {root}
    for b in range(root + 1, model.nbody):
        if model.body_parentid[b] in out:
            out.add(b)
    return out


def hinge_sides(model: mujoco.MjModel, data: mujoco.MjData) -> np.ndarray:
    """Per actuator: 1 (left), -1 (right) or 0 (midline) of its hinge anchor,
    relative to the plane that best mirrors the body's rest pose at spawn."""
    mujoco.mj_resetData(model, data)
    mujoco.mj_forward(model, data)
    core = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "robot1_core")
    rot = data.xmat[core].reshape(3, 3)
    xy = np.array([(rot.T @ (data.xpos[b] - data.xpos[core]))[:2] for b in robot_bodies(model) if b != core])
    angle, _ = gait.morph_plane(xy)
    normal = np.array([-math.sin(angle), math.cos(angle)])
    joints = model.actuator_trnid[:, 0]
    lat = np.array([(rot.T @ (data.xanchor[j] - data.xpos[core]))[:2] @ normal for j in joints])
    return np.where(lat > gait.MIDLINE_TOL, 1, np.where(lat < -gait.MIDLINE_TOL, -1, 0))


def body_measures(genome: dict) -> dict:
    """Rest-pose measures of one body (see the module docstring)."""
    model, data = build_world(genome)
    mujoco.mj_resetData(model, data)
    while data.time < PROTOCOL.settle_s:
        mujoco.mj_step(model, data)

    bodies = robot_bodies(model)
    core = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "robot1_core")
    pos = data.xpos[bodies]
    floor = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
    contacts: dict[int, list[np.ndarray]] = {}
    for c in data.contact[: data.ncon]:
        if floor in (c.geom1, c.geom2):
            other = c.geom2 if c.geom1 == floor else c.geom1
            contacts.setdefault(int(model.geom_bodyid[other]), []).append(c.pos.copy())
    cpos = np.array([p for ps in contacts.values() for p in ps]) if contacts else np.zeros((0, 3))
    mass = float(sum(model.body_mass[b] for b in bodies))

    hinge_rows = []
    for j in model.actuator_trnid[:, 0]:
        sub = subtree(model, int(model.jnt_bodyid[j]))
        feet = [p for b in sub if b in contacts for p in contacts[b]]
        hinge_rows.append({
            "axis": AXIS_CLASS[int(np.argmax(np.abs(data.xaxis[j])))],
            "diag": float(np.abs(data.xaxis[j]).max()) < DIAG_MAX,
            "leg": bool(feet),
            "reach": float(np.mean([np.linalg.norm(p - data.xanchor[j]) for p in feet])) if feet else np.nan,
            "distal_mass": sum(model.body_mass[b] for b in sub) / mass,
        })
    h = pd.DataFrame(hinge_rows, columns=["axis", "diag", "leg", "reach", "distal_mass"])
    legs = h[h["leg"].astype(bool)]
    sides = hinge_sides(model, data)

    out = {
        "hinges_lateral": int((sides != 0).sum()), "hinges_midline": int((sides == 0).sum()),
        "length": float(np.ptp(pos[:, 1])), "width": float(np.ptp(pos[:, 0])), "height": float(np.ptp(pos[:, 2])),
        "core_height": float(data.xpos[core][2]), "mass": mass,
        "n_grounded": len(contacts),
        "contact_len": float(cpos[:, 1].std()) if len(cpos) else 0.0,
        "contact_wid": float(cpos[:, 0].std()) if len(cpos) else 0.0,
        "n_leg": len(legs), "leg_reach": float(legs["reach"].mean()) if len(legs) else 0.0,
        "distal_mass": float(h["distal_mass"].mean()) if len(h) else 0.0,
        "n_diag": int(h["diag"].sum()), "n_leg_diag": int(legs["diag"].sum()),
    }
    out["aspect"] = out["length"] / max(out["length"] + out["width"], 1e-6)
    for a in AXIS_CLASS:
        out[f"n_{a}"] = int((h["axis"] == a).sum())
        out[f"n_leg_{a}"] = int((legs["axis"] == a).sum())
    return out
