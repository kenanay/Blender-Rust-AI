"""Generate 60 Blender Cloth + Wind deformable mesh simulations for Stage 13 (MeshGraphNets).

Uses Blender's real CLOTH physics modifier on a 4x4 grid (16 vertices, 24 edges)
with pinned top-row vertices and a randomized WIND force field.
"""

import json
import math
import os
import random
from pathlib import Path

import bpy


def clear_scene():
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)


def simulate_cloth(sim_idx: int, rng: random.Random, num_frames: int = 52) -> list[dict]:
    clear_scene()
    scene = bpy.context.scene
    fps = 60
    dt = 1.0 / fps
    scene.render.fps = fps
    scene.frame_start = 1
    scene.frame_end = num_frames

    # Create 4x4 cloth grid (x_subdivisions=4, y_subdivisions=4 -> 16 vertices, 24 edges)
    bpy.ops.mesh.primitive_grid_add(
        x_subdivisions=3,
        y_subdivisions=3,
        size=1.6,
        location=(0.0, 0.0, 1.5),
        rotation=(math.pi * 0.5, 0.0, 0.0),
    )
    cloth = bpy.context.active_object
    cloth.name = "ClothFlag"

    # Identify top-row vertices (highest local Y -> highest world Z after X-90deg rotation)
    mesh = cloth.data
    mat_w = cloth.matrix_world
    world_z = [(v.index, (mat_w @ v.co).z) for v in mesh.vertices]
    max_z = max(z for _, z in world_z)
    pinned = sorted([idx for idx, z in world_z if z >= max_z - 0.05])

    # Create Pin vertex group
    vgroup = cloth.vertex_groups.new(name="Pin")
    vgroup.add(pinned, 1.0, "REPLACE")

    # Add real Blender Cloth modifier
    mod = cloth.modifiers.new(name="Cloth", type="CLOTH")
    mod.settings.vertex_group_mass = "Pin"
    mod.settings.quality = 5
    mod.settings.mass = 0.3
    mod.settings.tension_stiffness = 15.0
    mod.settings.bending_stiffness = 0.5
    mod.point_cache.frame_start = 1
    mod.point_cache.frame_end = num_frames

    # Add real Blender Wind force field with randomized strength & direction
    wind_strength = rng.uniform(30.0, 140.0)
    wind_yaw = rng.uniform(-0.75, 0.75)
    wind_pitch = rng.uniform(-0.25, 0.25)
    bpy.ops.object.effector_add(
        type="WIND",
        location=(0.0, -2.5, 1.5),
        rotation=(math.pi * 0.5 + wind_pitch, 0.0, wind_yaw),
    )
    wind_obj = bpy.context.active_object
    wind_obj.field.strength = wind_strength
    wind_obj.field.flow = 1.0

    # Normalized wind vector feature
    w_scale = wind_strength / 100.0
    wind_vec = [
        round(w_scale * math.sin(wind_yaw), 4),
        round(w_scale * math.cos(wind_yaw), 4),
        round(w_scale * math.sin(wind_pitch), 4),
    ]

    edges = [[int(e.vertices[0]), int(e.vertices[1])] for e in mesh.edges]

    depsgraph = bpy.context.evaluated_depsgraph_get()
    raw_positions = []
    for f in range(1, num_frames + 1):
        scene.frame_set(f)
        eval_obj = cloth.evaluated_get(depsgraph)
        eval_mesh = eval_obj.to_mesh()
        mw = eval_obj.matrix_world
        verts = []
        for v in eval_mesh.vertices:
            wp = mw @ v.co
            verts.append([float(wp.x), float(wp.y), float(wp.z)])
        eval_obj.to_mesh_clear()
        raw_positions.append(verts)

    sim_id = f"cloth-{sim_idx:04d}"
    records = []
    for f in range(1, len(raw_positions)):
        prev_p = raw_positions[f - 1]
        curr_p = raw_positions[f]
        vels = [
            [(curr_p[i][k] - prev_p[i][k]) / dt for k in range(3)]
            for i in range(len(curr_p))
        ]
        records.append(
            {
                "sim_id": sim_id,
                "frame": f - 1,
                "dt_s": dt,
                "edges": edges,
                "pinned": pinned,
                "wind": wind_vec,
                "pos": curr_p,
                "vel": vels,
            }
        )
    return records


def main():
    data_root = Path(os.environ.get("DATA_ROOT", "data"))
    num_sims = int(os.environ.get("NUM_SIMS", "60"))
    out_dir = data_root / "raw" / "cloth-v1"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "cloth_stage13_v1.jsonl"

    rng = random.Random(1300)
    total = 0
    with out_path.open("w", encoding="utf-8") as f:
        for sim_idx in range(num_sims):
            for rec in simulate_cloth(sim_idx, rng):
                f.write(json.dumps(rec) + "\n")
                total += 1
            if (sim_idx + 1) % 15 == 0:
                print(f"Generated {sim_idx + 1}/{num_sims} cloth simulations ({total} frames)", flush=True)

    print(f"DONE: {total} cloth mesh frames written to {out_path}", flush=True)


if __name__ == "__main__":
    main()
