"""Generate varied-parameter rigid-body collision dataset for Stage 10 Inverse Physics.

Each simulation varies:
- restitution in [0.25, 0.90]
- friction in [0.10, 0.90]
- gravity_z in [-15.0, -4.0]
- drop height z0 in [1.5, 4.5] and horizontal velocity vx0 in [0.8, 3.0]

Output conforms to Blender-Rust-AI JSONL schema v1.0.
"""

import json
import math
import os
import random
from datetime import datetime
from pathlib import Path

import bpy


def clear_scene():
    bpy.ops.object.select_all(action="SELECT")
    bpy.ops.object.delete(use_global=False)


def run_simulation(sim_idx: int, rng: random.Random, num_frames: int = 90) -> list[dict]:
    clear_scene()
    scene = bpy.context.scene
    fps = 60
    dt = 1.0 / fps
    scene.render.fps = fps
    scene.frame_start = 0
    scene.frame_end = num_frames - 1

    restitution = round(rng.uniform(0.25, 0.90), 4)
    friction = round(rng.uniform(0.10, 0.90), 4)
    gravity_mag = round(rng.uniform(4.0, 15.0), 4)
    grav_z = -gravity_mag
    mass = 1.0
    z0 = rng.uniform(1.5, 4.5)
    vx0 = rng.uniform(0.8, 3.0)
    vy0 = rng.uniform(-0.8, 0.8)

    scene.gravity = (0.0, 0.0, grav_z)
    if scene.rigidbody_world is None:
        bpy.ops.rigidbody.world_add()
    scene.rigidbody_world.time_scale = 1.0
    scene.rigidbody_world.substeps_per_frame = 10
    scene.rigidbody_world.solver_iterations = 10
    scene.rigidbody_world.point_cache.frame_start = 0
    scene.rigidbody_world.point_cache.frame_end = num_frames - 1

    # Ground plane with restitution=1.0 so combined restitution equals sphere restitution
    bpy.ops.mesh.primitive_plane_add(size=40.0, location=(0.0, 0.0, 0.0))
    ground = bpy.context.active_object
    ground.name = "Ground"
    bpy.ops.rigidbody.object_add(type="PASSIVE")
    ground.rigid_body.collision_shape = "MESH"
    ground.rigid_body.friction = friction
    ground.rigid_body.restitution = 1.0

    # Active sphere with initial horizontal velocity via 2-frame kinematic impulse
    bpy.ops.mesh.primitive_uv_sphere_add(radius=0.1, location=(0.0, 0.0, z0))
    sphere = bpy.context.active_object
    sphere.name = "sphere-001"
    bpy.ops.rigidbody.object_add(type="ACTIVE")
    sphere.rigid_body.collision_shape = "SPHERE"
    sphere.rigid_body.mass = mass
    sphere.rigid_body.friction = friction
    sphere.rigid_body.restitution = restitution
    sphere.rigid_body.linear_damping = 0.0
    sphere.rigid_body.angular_damping = 0.0

    # Launch with initial velocity using kinematic frames 0..1 then dynamic from frame 2
    sphere.rigid_body.kinematic = True
    sphere.location = (0.0, 0.0, z0)
    sphere.keyframe_insert(data_path="location", frame=0)
    sphere.rigid_body.keyframe_insert(data_path="kinematic", frame=0)

    sphere.location = (vx0 * dt, vy0 * dt, z0 + 0.5 * grav_z * dt * dt)
    sphere.keyframe_insert(data_path="location", frame=1)
    sphere.rigid_body.kinematic = False
    sphere.rigid_body.keyframe_insert(data_path="kinematic", frame=1)

    sim_id = f"inv-{sim_idx:04d}"
    positions = []
    depsgraph = bpy.context.evaluated_depsgraph_get()
    for frame in range(num_frames):
        scene.frame_set(frame)
        eval_obj = sphere.evaluated_get(depsgraph)
        loc = eval_obj.matrix_world.translation
        positions.append((float(loc.x), float(loc.y), float(loc.z)))

    records = []
    # Skip frame 0-1 kinematic launch; export frames 2..num_frames-1 as 0..num_frames-3
    for idx in range(2, num_frames):
        px, py, pz = positions[idx]
        prev_x, prev_y, prev_z = positions[idx - 1]
        vx = (px - prev_x) / dt
        vy = (py - prev_y) / dt
        vz = (pz - prev_z) / dt
        out_frame = idx - 2
        records.append(
            {
                "schema_version": "1.3.0",
                "simulation_id": sim_id,
                "object_id": "sphere-001",
                "frame": out_frame,
                "time_s": out_frame * dt,
                "dt_s": dt,
                "position_m": [px, py, pz],
                "velocity_m_s": [vx, vy, vz],
                "gravity_m_s2": [0.0, 0.0, grav_z],
                "mass_kg": mass,
                "friction": friction,
                "restitution": restitution,
                "coordinate_system": "Z_UP",
                "source": "blender_rigidbody",
            }
        )
    return records


def main():
    data_root = Path(os.environ.get("DATA_ROOT", "data"))
    run_id = os.environ.get("RUN_ID", f"inverse_{datetime.now().strftime('%Y%m%d_%H%M%S')}")
    num_sims = int(os.environ.get("NUM_SIMS", "120"))
    out_dir = data_root / "raw" / "inverse-v1"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"inverse_{run_id}.jsonl"

    rng = random.Random(2026)
    total = 0
    with out_path.open("w", encoding="utf-8") as f:
        for sim_idx in range(num_sims):
            recs = run_simulation(sim_idx, rng)
            for rec in recs:
                f.write(json.dumps(rec) + "\n")
            total += len(recs)
            if (sim_idx + 1) % 20 == 0:
                print(f"Generated {sim_idx + 1}/{num_sims} simulations ({total} frames)", flush=True)

    print(f"DONE: {total} records written to {out_path}", flush=True)


if __name__ == "__main__":
    main()
